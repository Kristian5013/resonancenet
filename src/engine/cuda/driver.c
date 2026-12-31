// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/card_backend.h"
#include "engine/cuda/api.h"
#include "engine/cuda/ptx.h"

#include <assert.h>

// The cards of the PTX kind, through CUDA.

static struct card_cuda card_cuda;

static const struct card_name card_cuda_names[] = {
    {"cuInit", offsetof(struct card_cuda, init)},
    {"cuDeviceGetCount", offsetof(struct card_cuda, device_count)},
    {"cuDeviceGet", offsetof(struct card_cuda, device)},
    {"cuDeviceGetName", offsetof(struct card_cuda, device_name)},
    {"cuDeviceTotalMem_v2", offsetof(struct card_cuda, device_bytes)},
    {"cuDeviceGetAttribute", offsetof(struct card_cuda, device_attribute)},
    {"cuDeviceGetUuid_v2", offsetof(struct card_cuda, device_id)},
    {"cuCtxCreate_v2", offsetof(struct card_cuda, context_create)},
    {"cuCtxDestroy_v2", offsetof(struct card_cuda, context_destroy)},
    {"cuCtxPushCurrent_v2", offsetof(struct card_cuda, context_push)},
    {"cuCtxPopCurrent_v2", offsetof(struct card_cuda, context_pop)},
    {"cuCtxSynchronize", offsetof(struct card_cuda, context_wait)},
    {"cuModuleLoadDataEx", offsetof(struct card_cuda, module_load)},
    {"cuModuleGetFunction", offsetof(struct card_cuda, module_function)},
    {"cuFuncGetParamCount", offsetof(struct card_cuda, function_parameters)},
    {"cuFuncGetParamInfo", offsetof(struct card_cuda, function_parameter)},
    {"cuMemAlloc_v2", offsetof(struct card_cuda, allocate)},
    {"cuMemFree_v2", offsetof(struct card_cuda, free)},
    {"cuMemcpyHtoD_v2", offsetof(struct card_cuda, write)},
    {"cuMemcpyDtoH_v2", offsetof(struct card_cuda, read)},
    {"cuLaunchKernel", offsetof(struct card_cuda, launch)},
};

static_assert(sizeof(struct card_cuda) ==
              sizeof card_cuda_names / sizeof card_cuda_names[0] * sizeof(void *));

// Starts CUDA and lists its cards, none of which computes on the
// processor.
static void card_cuda_list(struct card_list *list, [[maybe_unused]] bool software)
{
    int devices;

    if (card_cuda.init(0) != 0 || card_cuda.device_count(&devices) != 0) {
        return;
    }
    for (int ordinal = 0; ordinal < devices && list->count < CARD_DEVICES; ordinal++) {
        struct card_device device = {.kind = CARD_PTX};
        int generation;
        int revision;

        // The programs are written for one generation of cards, and the
        // driver runs them on no other.
        if (card_cuda.device(&device.number, ordinal) == 0 &&
            card_cuda.device_attribute(&generation, CARD_CUDA_GENERATION, device.number) == 0 &&
            card_cuda.device_attribute(&revision, CARD_CUDA_REVISION, device.number) == 0 &&
            generation == CARD_GENERATION && revision == CARD_REVISION &&
            card_cuda.device_id(device.id, device.number) == 0) {
            list->devices[list->count++] = device;
        }
    }
}

static bool card_cuda_open(struct card *card, const struct card_device *device)
{
    void *context;
    void *current;

    if (card_cuda.device_name(card->name, (int)CARD_NAME_BYTES, device->number) != 0 ||
        card_cuda.device_bytes(&card->bytes, device->number) != 0 ||
        card_cuda.context_create(&context, 0, device->number) != 0) {
        return false;
    }
    // The driver has made the new context the one that the calls of this
    // thread are for. Each function below does that for the time of its
    // own calls and no longer, so the next of them may come from another
    // thread, and a thread is left as it was found.
    if (card_cuda.context_pop(&current) != 0) {
        card_cuda.context_destroy(context);
        return false;
    }
    card->kind = CARD_PTX;
    card->maker = CARD_NVIDIA;
    card->threads = CARD_THREADS;
    card->context = context;
    return true;
}

static void card_cuda_close(struct card *card)
{
    // A card that is not open has none, and comes here as well.
    if (card->context != nullptr) {
        card_cuda.context_destroy(card->context);
    }
}

// Before the calls of a function to the driver, and after them. A card
// that has failed is not entered.
static bool card_cuda_enter(struct card *card)
{
    return card->failure == 0 && card_check(card, card_cuda.context_push(card->context));
}

static bool card_cuda_leave(struct card *card)
{
    void *context;

    card_check(card, card_cuda.context_pop(&context));
    return card->failure == 0;
}

static bool card_cuda_allocate(struct card *card, struct card_memory *memory, size_t bytes)
{
    uint64_t address;

    if (!card_cuda_enter(card)) {
        return false;
    }
    const int answer = card_cuda.allocate(&address, bytes);

    if (answer != CARD_CUDA_NO_MEMORY) {
        card_check(card, answer);
    }
    if (!card_cuda_leave(card) || answer != 0) {
        return false;
    }
    *memory = (struct card_memory){address, bytes};
    return true;
}

static void card_cuda_free(struct card *card, struct card_memory memory)
{
    if (card_cuda_enter(card)) {
        card_check(card, card_cuda.free(memory.address));
        card_cuda_leave(card);
    }
}

static bool card_cuda_write(struct card *card, struct card_memory to, const void *from,
                            size_t bytes)
{
    if (!card_cuda_enter(card)) {
        return false;
    }
    card_check(card, card_cuda.write(to.address, from, bytes));
    return card_cuda_leave(card);
}

static bool card_cuda_read(struct card *card, void *to, struct card_memory from, size_t bytes)
{
    if (!card_cuda_enter(card)) {
        return false;
    }
    card_check(card, card_cuda.read(to, from.address, bytes));
    return card_cuda_leave(card);
}

// Makes an entry of a program ready. The driver translates the text of
// the program unless the card has an entry of it already. Of a program
// without a text the entry is described, and the driver translates the
// text that ptx.c writes from the description: one for each entry. Null
// if the card fails over it.
static void *card_cuda_prepare(struct card *card, const struct card_program *program,
                               const char *name, size_t threads, size_t parameters)
{
    void *module = nullptr;
    void *function;
    size_t count;

    if (program->ptx == nullptr) {
        // One entry is described at a time, and whoever has the
        // description has the text.
        static char text[CARD_PTX_BYTES];
        const struct card_code *const code = card_code_take(program, name, threads);

        // The entry reads the parameters that it is given, up to the last.
        assert(code->parameters == parameters);
        card_ptx(text, code);
        const int answer = card_cuda.module_load(&module, text, 0, nullptr, nullptr);

        card_code_give();
        if (!card_check(card, answer)) {
            return nullptr;
        }
    } else {
        for (size_t i = 0; i < card->entries_count; i++) {
            if (card->entries[i].program == program) {
                module = card->entries[i].module;
            }
        }
        if (module == nullptr &&
            !card_check(card, card_cuda.module_load(&module, program->ptx, 0, nullptr, nullptr))) {
            return nullptr;
        }
    }
    if (!card_check(card, card_cuda.module_function(&function, module, name)) ||
        !card_check(card, card_cuda.function_parameters(function, &count))) {
        return nullptr;
    }
    // The parameters go to the driver as an array of numbers of 64 bits,
    // of which it takes as many, and as wide ones, as the entry declares.
    assert(count == parameters);
    for (size_t i = 0; i < count; i++) {
        size_t offset;
        size_t bytes;

        if (!card_check(card, card_cuda.function_parameter(function, i, &offset, &bytes))) {
            return nullptr;
        }
        assert(bytes == sizeof(uint64_t));
    }
    card->entries[card->entries_count++] =
        (struct card_entry){program, name, threads, module, function};
    return function;
}

static bool card_cuda_run(struct card *card, const struct card_entry *ready,
                          const struct card_program *program, const char *entry, size_t blocks,
                          size_t threads, const uint64_t *parameters, size_t count)
{
    uint64_t values[CARD_PARAMETERS];
    void *pointers[CARD_PARAMETERS];

    if (!card_cuda_enter(card)) {
        return false;
    }
    void *const function = ready != nullptr
                               ? ready->function
                               : card_cuda_prepare(card, program, entry, threads, count);

    if (function != nullptr) {
        // The driver takes a pointer to each parameter, and not one to a
        // constant.
        for (size_t i = 0; i < count; i++) {
            values[i] = parameters[i];
            pointers[i] = &values[i];
        }
        card_check(card, card_cuda.launch(function, (unsigned)blocks, 1, 1, (unsigned)threads, 1,
                                          1, 0, nullptr, pointers, nullptr));
    }
    return card_cuda_leave(card);
}

static bool card_cuda_wait(struct card *card)
{
    if (!card_cuda_enter(card)) {
        return false;
    }
    card_check(card, card_cuda.context_wait());
    return card_cuda_leave(card);
}

const struct card_backend card_cuda_backend = {
    .library = "libcuda.so.1",
    .names = card_cuda_names,
    .names_count = sizeof card_cuda_names / sizeof card_cuda_names[0],
    .functions = &card_cuda,
    .list = card_cuda_list,
    .open = card_cuda_open,
    .close = card_cuda_close,
    .allocate = card_cuda_allocate,
    .free = card_cuda_free,
    .write = card_cuda_write,
    .read = card_cuda_read,
    .run = card_cuda_run,
    .wait = card_cuda_wait,
};
