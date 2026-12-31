// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/card_backend.h"
#include "engine/vulkan/api.h"
#include "engine/vulkan/spirv.h"

#include <assert.h>
#include <string.h>

// The cards of the SPIR-V kind, through Vulkan.
//
// A card that is open is a device of Vulkan with one queue, which runs
// what it is handed in the order in which it was handed it. What it is
// handed are lists of commands. A list is open from its first command
// until the queue gets it, which is when a program has been added to it or
// when the card is waited for; the copies to the card before that are
// commands of the same list, so they cost no handing over of their own.
// The card has CARD_RUNS lists, which it uses in turn: a list that the
// queue has not finished cannot be written anew, so when all are used the
// queue is waited for.
//
// A piece of memory is a buffer of the device with memory of its own, at
// an address that the device gives it. The programs know a piece by that
// address alone. The driver copies between buffers, so the card keeps for
// each piece which buffer it is, and has one buffer where the processor
// reaches it: bytes go there first and are copied on, or come from there
// last. Bytes on their way to the card stay there until their copy has
// been carried out, each behind the ones before, and the buffer is free
// again when the queue has been waited for.

enum : size_t {
    // The families of queues of a device that are looked at.
    CARD_VULKAN_FAMILIES = 16,
    // The fewest threads that a block has on any card of Vulkan 1.3.
    CARD_VULKAN_THREADS_LEAST = 128,
    // The bytes of the memory that copies pass through.
    CARD_STAGING = (size_t)1 << 24,
};

static struct card_vulkan card_vulkan;

static const struct card_name card_vulkan_names[] = {
    {"vkCreateInstance", offsetof(struct card_vulkan, instance_create)},
    {"vkEnumeratePhysicalDevices", offsetof(struct card_vulkan, devices)},
    {"vkGetPhysicalDeviceProperties", offsetof(struct card_vulkan, device_properties)},
    {"vkGetPhysicalDeviceProperties2", offsetof(struct card_vulkan, device_properties2)},
    {"vkGetPhysicalDeviceFeatures2", offsetof(struct card_vulkan, device_features)},
    {"vkGetPhysicalDeviceQueueFamilyProperties",
     offsetof(struct card_vulkan, device_families)},
    {"vkGetPhysicalDeviceMemoryProperties", offsetof(struct card_vulkan, device_memory)},
    {"vkCreateDevice", offsetof(struct card_vulkan, device_create)},
    {"vkDestroyDevice", offsetof(struct card_vulkan, device_destroy)},
    {"vkGetDeviceQueue", offsetof(struct card_vulkan, device_queue)},
    {"vkDeviceWaitIdle", offsetof(struct card_vulkan, device_wait)},
    {"vkQueueWaitIdle", offsetof(struct card_vulkan, queue_wait)},
    {"vkQueueSubmit", offsetof(struct card_vulkan, queue_submit)},
    {"vkCreateCommandPool", offsetof(struct card_vulkan, pool_create)},
    {"vkDestroyCommandPool", offsetof(struct card_vulkan, pool_destroy)},
    {"vkAllocateCommandBuffers", offsetof(struct card_vulkan, commands_allocate)},
    {"vkBeginCommandBuffer", offsetof(struct card_vulkan, commands_begin)},
    {"vkEndCommandBuffer", offsetof(struct card_vulkan, commands_end)},
    {"vkCreateBuffer", offsetof(struct card_vulkan, buffer_create)},
    {"vkDestroyBuffer", offsetof(struct card_vulkan, buffer_destroy)},
    {"vkGetBufferMemoryRequirements", offsetof(struct card_vulkan, buffer_requirements)},
    {"vkAllocateMemory", offsetof(struct card_vulkan, memory_allocate)},
    {"vkFreeMemory", offsetof(struct card_vulkan, memory_free)},
    {"vkBindBufferMemory", offsetof(struct card_vulkan, buffer_bind)},
    {"vkGetBufferDeviceAddress", offsetof(struct card_vulkan, buffer_address)},
    {"vkMapMemory", offsetof(struct card_vulkan, memory_map)},
    {"vkFlushMappedMemoryRanges", offsetof(struct card_vulkan, memory_flush)},
    {"vkInvalidateMappedMemoryRanges", offsetof(struct card_vulkan, memory_invalidate)},
    {"vkCreateShaderModule", offsetof(struct card_vulkan, module_create)},
    {"vkDestroyShaderModule", offsetof(struct card_vulkan, module_destroy)},
    {"vkCreatePipelineLayout", offsetof(struct card_vulkan, layout_create)},
    {"vkDestroyPipelineLayout", offsetof(struct card_vulkan, layout_destroy)},
    {"vkCreateComputePipelines", offsetof(struct card_vulkan, pipeline_create)},
    {"vkDestroyPipeline", offsetof(struct card_vulkan, pipeline_destroy)},
    {"vkCmdBindPipeline", offsetof(struct card_vulkan, bind)},
    {"vkCmdPushConstants", offsetof(struct card_vulkan, push)},
    {"vkCmdDispatchBase", offsetof(struct card_vulkan, dispatch)},
    {"vkCmdCopyBuffer", offsetof(struct card_vulkan, copy)},
    {"vkCmdPipelineBarrier", offsetof(struct card_vulkan, barrier)},
};

static_assert(sizeof(struct card_vulkan) ==
              sizeof card_vulkan_names / sizeof card_vulkan_names[0] * sizeof(void *));

// One member of what a device says of itself.
static uint32_t card_vulkan_property(const struct card_vulkan_properties *properties, size_t at)
{
    uint32_t value;

    memcpy(&value, properties->bytes + at, sizeof value);
    return value;
}

// The first kind of memory among the allowed ones that is all of `wanted`
// and not kept from the processor's side of the driver. Returns the number
// of kinds if there is none.
static uint32_t card_vulkan_kind(const struct card_vulkan_memory *memory, uint32_t allowed,
                                 uint32_t wanted)
{
    for (uint32_t i = 0; i < memory->types_count; i++) {
        if ((allowed >> i & 1) != 0 &&
            (memory->types[i].flags & (wanted | CARD_VULKAN_MEMORY_PROTECTED)) == wanted) {
            return i;
        }
    }
    return memory->types_count;
}

// Whether a device of Vulkan is a card: one of version 1.3 with what that
// version promises of threads, with the three features, with a queue for
// programs, and not one of the cards that are listed already. What
// computes on the processor is one only if `software` says so. Fills in
// what the card is known by.
static bool card_vulkan_listed(struct card_device *device, const struct card_list *list,
                               bool software)
{
    struct card_vulkan_properties properties;
    struct card_vulkan_features products = {.type = CARD_VULKAN_TYPE_VULKAN_1_3_FEATURES};
    struct card_vulkan_features addresses = {
        .type = CARD_VULKAN_TYPE_VULKAN_1_2_FEATURES,
        .next = &products,
    };
    struct card_vulkan_features features = {
        .type = CARD_VULKAN_TYPE_FEATURES_2,
        .next = &addresses,
    };
    struct card_vulkan_id id = {.type = CARD_VULKAN_TYPE_ID_PROPERTIES};
    struct card_vulkan_properties2 more = {.type = CARD_VULKAN_TYPE_PROPERTIES_2, .next = &id};
    struct card_vulkan_family families[CARD_VULKAN_FAMILIES];
    uint32_t count = CARD_VULKAN_FAMILIES;
    uint64_t step;

    // What the first version of Vulkan has is asked first: of a device
    // that is not of version 1.3 nothing more may be asked.
    card_vulkan.device_properties(device->physical, &properties);
    const uint32_t version = card_vulkan_property(&properties, CARD_VULKAN_AT_API_VERSION);
    const uint32_t kind = card_vulkan_property(&properties, CARD_VULKAN_AT_DEVICE_TYPE);
    const uint32_t most = card_vulkan_property(&properties,
                                               CARD_VULKAN_AT_MAX_COMPUTE_WORK_GROUP_INVOCATIONS);
    const uint32_t along = card_vulkan_property(&properties,
                                                CARD_VULKAN_AT_MAX_COMPUTE_WORK_GROUP_SIZE);

    memcpy(&step, properties.bytes + CARD_VULKAN_AT_NON_COHERENT_ATOM_SIZE, sizeof step);
    if (version >> CARD_VULKAN_VERSION_VARIANT != 0 || version < CARD_VULKAN_VERSION_1_3 ||
        (kind == CARD_VULKAN_DEVICE_TYPE_CPU && !software) ||
        most < CARD_VULKAN_THREADS_LEAST || along < CARD_VULKAN_THREADS_LEAST || step == 0 ||
        CARD_STAGING % step != 0) {
        return false;
    }
    card_vulkan.device_features(device->physical, &features);
    if (features.flags[CARD_VULKAN_SHADER_INT64] == 0 ||
        addresses.flags[CARD_VULKAN_BUFFER_DEVICE_ADDRESS] == 0 ||
        products.flags[CARD_VULKAN_SHADER_INTEGER_DOT_PRODUCT] == 0) {
        return false;
    }
    card_vulkan.device_properties2(device->physical, &more);
    for (size_t i = 0; i < list->count; i++) {
        if (list->devices[i].kind == CARD_PTX &&
            memcmp(list->devices[i].id, id.device, CARD_ID_BYTES) == 0) {
            return false;
        }
    }
    card_vulkan.device_families(device->physical, &count, families);
    for (uint32_t i = 0; i < count; i++) {
        if ((families[i].flags & CARD_VULKAN_QUEUE_COMPUTE) != 0 && families[i].count != 0) {
            device->family = i;
            return true;
        }
    }
    return false;
}

// Starts Vulkan and lists its cards.
static void card_vulkan_list(struct card_list *list, bool software)
{
    static const struct card_vulkan_application application = {
        .type = CARD_VULKAN_TYPE_APPLICATION_INFO,
        .api = CARD_VULKAN_VERSION_1_3,
    };
    static const struct card_vulkan_instance_info info = {
        .type = CARD_VULKAN_TYPE_INSTANCE_CREATE_INFO,
        .application = &application,
    };
    void *instance;
    void *devices[CARD_DEVICES];
    uint32_t count = CARD_DEVICES;

    if (card_vulkan.instance_create(&info, nullptr, &instance) != 0) {
        return;
    }
    const int answer = card_vulkan.devices(instance, &count, devices);

    if (answer != 0 && answer != CARD_VULKAN_INCOMPLETE) {
        return;
    }
    for (uint32_t i = 0; i < count && list->count < CARD_DEVICES; i++) {
        struct card_device device = {.kind = CARD_SPIRV, .physical = devices[i]};

        if (card_vulkan_listed(&device, list, software)) {
            list->devices[list->count++] = device;
        }
    }
}

// A buffer of so many bytes with memory of its own, of a kind that is all
// of `wanted` or, where there is none, all of `otherwise`. Returns what
// the driver answered, which is that there is no memory where the device
// has no such kind or not so much of it. Then nothing is left of the
// buffer.
static int card_vulkan_buffer(struct card *card, void **buffer, void **memory, uint64_t bytes,
                              uint32_t usage, uint32_t wanted, uint32_t otherwise)
{
    const struct card_vulkan_buffer_info info = {
        .type = CARD_VULKAN_TYPE_BUFFER_CREATE_INFO,
        .bytes = bytes,
        .usage = usage,
    };
    const struct card_vulkan_allocate_flags flags = {
        .type = CARD_VULKAN_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = (usage & CARD_VULKAN_USAGE_SHADER_DEVICE_ADDRESS) != 0
                     ? CARD_VULKAN_ALLOCATE_DEVICE_ADDRESS
                     : 0,
    };
    struct card_vulkan_requirements requirements;
    struct card_vulkan_memory kinds;
    int answer = card_vulkan.buffer_create(card->device, &info, nullptr, buffer);

    // What a call was to make is anything at all when the call fails.
    if (answer != 0) {
        *buffer = nullptr;
        *memory = nullptr;
        return answer;
    }
    card_vulkan.buffer_requirements(card->device, *buffer, &requirements);
    card_vulkan.device_memory(card->physical, &kinds);
    uint32_t kind = card_vulkan_kind(&kinds, requirements.types, wanted);

    if (kind == kinds.types_count) {
        kind = card_vulkan_kind(&kinds, requirements.types, otherwise);
    }
    // The driver is not asked for more than all the memory of the kind:
    // that is for the caller to see to.
    if (kind == kinds.types_count ||
        requirements.bytes > kinds.heaps[kinds.types[kind].heap].bytes) {
        answer = CARD_VULKAN_ERROR_OUT_OF_DEVICE_MEMORY;
    } else {
        const struct card_vulkan_allocate_info allocation = {
            .type = CARD_VULKAN_TYPE_MEMORY_ALLOCATE_INFO,
            .next = &flags,
            .bytes = requirements.bytes,
            .memory_type = kind,
        };

        answer = card_vulkan.memory_allocate(card->device, &allocation, nullptr, memory);
        if (answer == 0) {
            answer = card_vulkan.buffer_bind(card->device, *buffer, *memory, 0);
            if (answer != 0) {
                card_vulkan.memory_free(card->device, *memory, nullptr);
            }
        }
    }
    if (answer != 0) {
        card_vulkan.buffer_destroy(card->device, *buffer, nullptr);
        *buffer = nullptr;
        *memory = nullptr;
    }
    return answer;
}

// Destroys all that a card has open, when the device has finished what it
// was handed. What the wait answers changes nothing here.
static void card_vulkan_close(struct card *card)
{
    card_vulkan.device_wait(card->device);
    for (size_t i = 0; i < card->entries_count; i++) {
        card_vulkan.pipeline_destroy(card->device, card->entries[i].function, nullptr);
    }
    for (size_t i = 0; i < card->pieces_count; i++) {
        card_vulkan.buffer_destroy(card->device, card->pieces[i].buffer, nullptr);
        card_vulkan.memory_free(card->device, card->pieces[i].memory, nullptr);
    }
    // Memory that is freed is mapped no longer.
    card_vulkan.buffer_destroy(card->device, card->staging, nullptr);
    card_vulkan.memory_free(card->device, card->staging_memory, nullptr);
    card_vulkan.layout_destroy(card->device, card->layout, nullptr);
    card_vulkan.pool_destroy(card->device, card->pool, nullptr);
    card_vulkan.device_destroy(card->device, nullptr);
}

// Makes what a device that is open works with: its lists of commands, the
// layout of its pipelines, and the memory that the processor reaches. What
// a call was to make is anything at all when the call fails, so that is
// not kept.
static bool card_vulkan_equip(struct card *card, uint32_t family)
{
    const struct card_vulkan_pool_info pool = {
        .type = CARD_VULKAN_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = CARD_VULKAN_POOL_RESET_COMMAND_BUFFER,
        .family = family,
    };
    // The parameters of an entry are constants of its pipeline, and
    // nothing else belongs to the layout of one.
    static const struct card_vulkan_constants constants = {
        .stages = CARD_VULKAN_SHADER_STAGE_COMPUTE,
        .bytes = CARD_PARAMETERS * sizeof(uint64_t),
    };
    static const struct card_vulkan_layout_info layout = {
        .type = CARD_VULKAN_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .constants_count = 1,
        .constants = &constants,
    };

    if (card_vulkan.pool_create(card->device, &pool, nullptr, &card->pool) != 0) {
        card->pool = nullptr;
        return false;
    }
    const struct card_vulkan_commands_info commands = {
        .type = CARD_VULKAN_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .pool = card->pool,
        .count = CARD_RUNS,
    };

    if (card_vulkan.commands_allocate(card->device, &commands, card->commands) != 0) {
        return false;
    }
    if (card_vulkan.layout_create(card->device, &layout, nullptr, &card->layout) != 0) {
        card->layout = nullptr;
        return false;
    }
    return card_vulkan_buffer(card, &card->staging, &card->staging_memory, CARD_STAGING,
                              CARD_VULKAN_USAGE_TRANSFER_SRC | CARD_VULKAN_USAGE_TRANSFER_DST,
                              CARD_VULKAN_MEMORY_HOST_VISIBLE | CARD_VULKAN_MEMORY_HOST_CACHED,
                              CARD_VULKAN_MEMORY_HOST_VISIBLE) == 0 &&
           card_vulkan.memory_map(card->device, card->staging_memory, 0, CARD_VULKAN_WHOLE_SIZE, 0,
                                  &card->staged) == 0;
}

static bool card_vulkan_open(struct card *card, const struct card_device *from)
{
    static const float priority = 1.0f;
    const struct card_vulkan_queue_info queue = {
        .type = CARD_VULKAN_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .family = from->family,
        .count = 1,
        .priorities = &priority,
    };
    struct card_vulkan_features products = {
        .type = CARD_VULKAN_TYPE_VULKAN_1_3_FEATURES,
        .flags[CARD_VULKAN_SHADER_INTEGER_DOT_PRODUCT] = 1,
    };
    struct card_vulkan_features addresses = {
        .type = CARD_VULKAN_TYPE_VULKAN_1_2_FEATURES,
        .next = &products,
        .flags[CARD_VULKAN_BUFFER_DEVICE_ADDRESS] = 1,
    };
    struct card_vulkan_features features = {
        .type = CARD_VULKAN_TYPE_FEATURES_2,
        .next = &addresses,
        .flags[CARD_VULKAN_SHADER_INT64] = 1,
    };
    const struct card_vulkan_device_info info = {
        .type = CARD_VULKAN_TYPE_DEVICE_CREATE_INFO,
        .next = &features,
        .queues_count = 1,
        .queues = &queue,
    };
    struct card_vulkan_largest largest = {.type = CARD_VULKAN_TYPE_MAINTENANCE_4_PROPERTIES};
    struct card_vulkan_properties2 properties = {
        .type = CARD_VULKAN_TYPE_PROPERTIES_2,
        .next = &largest,
    };
    struct card_vulkan_memory kinds;

    card_vulkan.device_properties2(from->physical, &properties);
    card_vulkan.device_memory(from->physical, &kinds);
    for (size_t i = 0; i + 1 < CARD_NAME_BYTES; i++) {
        card->name[i] = (char)properties.properties.bytes[CARD_VULKAN_AT_DEVICE_NAME + i];
        if (card->name[i] == 0) {
            break;
        }
    }
    // The memory of the card is that of the kind that pieces are made of.
    uint32_t kind = card_vulkan_kind(&kinds, UINT32_MAX, CARD_VULKAN_MEMORY_DEVICE_LOCAL);

    if (kind == kinds.types_count) {
        kind = card_vulkan_kind(&kinds, UINT32_MAX, 0);
    }
    if (kind == kinds.types_count) {
        return false;
    }
    card->bytes = kinds.heaps[kinds.types[kind].heap].bytes;
    card->maker = card_vulkan_property(&properties.properties, CARD_VULKAN_AT_VENDOR_ID);
    const uint32_t most = card_vulkan_property(&properties.properties,
                                               CARD_VULKAN_AT_MAX_COMPUTE_WORK_GROUP_INVOCATIONS);
    const uint32_t along = card_vulkan_property(&properties.properties,
                                                CARD_VULKAN_AT_MAX_COMPUTE_WORK_GROUP_SIZE);

    card->threads = most < along ? most : along;
    if (card->threads > CARD_THREADS) {
        card->threads = CARD_THREADS;
    }
    memcpy(&card->staged_step, properties.properties.bytes + CARD_VULKAN_AT_NON_COHERENT_ATOM_SIZE,
           sizeof card->staged_step);
    card->piece_most = largest.bytes;
    card->physical = from->physical;
    if (card_vulkan.device_create(from->physical, &info, nullptr, &card->device) != 0) {
        return false;
    }
    card_vulkan.device_queue(card->device, from->family, 0, &card->queue);
    if (card_vulkan_equip(card, from->family)) {
        card->kind = CARD_SPIRV;
        return true;
    }
    card_vulkan_close(card);
    return false;
}

// Hands the commands that the queue has not yet to it.
static bool card_vulkan_submit(struct card *card)
{
    if (card->failure != 0) {
        return false;
    }
    if (!card->commands_open) {
        return true;
    }
    void *commands = card->commands[card->commands_used - 1];
    const struct card_vulkan_submit submit = {
        .type = CARD_VULKAN_TYPE_SUBMIT_INFO,
        .commands_count = 1,
        .commands = &commands,
    };

    card->commands_open = false;
    return card_check(card, card_vulkan.commands_end(commands)) &&
           card_check(card, card_vulkan.queue_submit(card->queue, 1, &submit, nullptr));
}

// Waits until the card has done all that it was given. Every list of
// commands is free then, and so is the memory that bytes pass through.
static bool card_vulkan_wait(struct card *card)
{
    if (!card_vulkan_submit(card) || !card_check(card, card_vulkan.queue_wait(card->queue))) {
        return false;
    }
    card->commands_used = 0;
    card->staged_used = 0;
    return true;
}

// The list that the next command goes to, or null if the card fails over
// it: the one that is open, or a new one, for which the card is waited for
// when none is free. Whatever the command reads was written before it, by
// a program or by a copy: a command that says so goes first, which Vulkan
// requires where one piece of work reads what another wrote.
static void *card_vulkan_begin(struct card *card)
{
    static const struct card_vulkan_begin_info info = {
        .type = CARD_VULKAN_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = CARD_VULKAN_COMMANDS_ONE_TIME_SUBMIT,
    };
    static const struct card_vulkan_barrier barrier = {
        .type = CARD_VULKAN_TYPE_MEMORY_BARRIER,
        .from = CARD_VULKAN_ACCESS_SHADER_WRITE | CARD_VULKAN_ACCESS_TRANSFER_WRITE,
        .to = CARD_VULKAN_ACCESS_SHADER_READ | CARD_VULKAN_ACCESS_SHADER_WRITE |
              CARD_VULKAN_ACCESS_TRANSFER_READ | CARD_VULKAN_ACCESS_TRANSFER_WRITE,
    };

    if (!card->commands_open) {
        if ((card->commands_used == CARD_RUNS && !card_vulkan_wait(card)) ||
            !card_check(card,
                        card_vulkan.commands_begin(card->commands[card->commands_used], &info))) {
            return nullptr;
        }
        card->commands_used++;
        card->commands_open = true;
    }
    void *const commands = card->commands[card->commands_used - 1];

    card_vulkan.barrier(commands, CARD_VULKAN_STAGE_COMPUTE_SHADER | CARD_VULKAN_STAGE_TRANSFER,
                        CARD_VULKAN_STAGE_COMPUTE_SHADER | CARD_VULKAN_STAGE_TRANSFER, 0, 1,
                        &barrier, 0, nullptr, 0, nullptr);
    return commands;
}

static bool card_vulkan_allocate(struct card *card, struct card_memory *memory, size_t bytes)
{
    struct card_piece piece = {.bytes = bytes};

    if (card->failure != 0 || card->pieces_count == CARD_PIECES || bytes > card->piece_most) {
        return false;
    }
    const int answer = card_vulkan_buffer(
        card, &piece.buffer, &piece.memory, bytes,
        CARD_VULKAN_USAGE_TRANSFER_SRC | CARD_VULKAN_USAGE_TRANSFER_DST |
            CARD_VULKAN_USAGE_STORAGE_BUFFER | CARD_VULKAN_USAGE_SHADER_DEVICE_ADDRESS,
        CARD_VULKAN_MEMORY_DEVICE_LOCAL, 0);

    if (answer == CARD_VULKAN_ERROR_OUT_OF_DEVICE_MEMORY ||
        answer == CARD_VULKAN_ERROR_OUT_OF_HOST_MEMORY || !card_check(card, answer)) {
        return false;
    }
    const struct card_vulkan_address_info info = {
        .type = CARD_VULKAN_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = piece.buffer,
    };

    piece.address = card_vulkan.buffer_address(card->device, &info);
    card->pieces[card->pieces_count++] = piece;
    *memory = (struct card_memory){piece.address, bytes};
    return true;
}

static void card_vulkan_free(struct card *card, struct card_memory memory)
{
    size_t which = 0;

    // A program that was started may still be at work in the piece.
    if (!card_vulkan_wait(card)) {
        return;
    }
    while (which < card->pieces_count && card->pieces[which].address != memory.address) {
        which++;
    }
    assert(which < card->pieces_count && card->pieces[which].bytes == memory.bytes);
    card_vulkan.buffer_destroy(card->device, card->pieces[which].buffer, nullptr);
    card_vulkan.memory_free(card->device, card->pieces[which].memory, nullptr);
    card->pieces[which] = card->pieces[--card->pieces_count];
}

// The piece that a part of the memory of the card lies in.
static const struct card_piece *card_vulkan_piece(const struct card *card,
                                                  struct card_memory memory, size_t bytes)
{
    const struct card_piece *piece = nullptr;

    for (size_t i = 0; i < card->pieces_count && piece == nullptr; i++) {
        const struct card_piece *const one = &card->pieces[i];

        if (memory.address >= one->address && memory.address - one->address <= one->bytes &&
            bytes <= one->bytes - (memory.address - one->address)) {
            piece = one;
        }
    }
    assert(piece != nullptr);
    return piece;
}

// Where `bytes` bytes pass through the memory that the processor reaches:
// behind those of the copies that may be under way, in the whole steps in
// which the driver takes note of bytes there.
static struct card_vulkan_range card_vulkan_through(const struct card *card, size_t bytes)
{
    const uint64_t beyond = bytes % card->staged_step;

    return (struct card_vulkan_range){
        .type = CARD_VULKAN_TYPE_MAPPED_MEMORY_RANGE,
        .memory = card->staging_memory,
        .offset = card->staged_used,
        .bytes = beyond == 0 ? bytes : bytes + (card->staged_step - beyond),
    };
}

// Copies bytes to a part of a piece. They are taken at once, and copied
// when the commands go to the queue: with the next program, or when the
// card is waited for, or when the memory that they pass through is full.
static bool card_vulkan_write(struct card *card, struct card_memory to, const void *from,
                              size_t bytes)
{
    if (card->failure != 0) {
        return false;
    }
    const struct card_piece *const piece = card_vulkan_piece(card, to, bytes);

    for (size_t done = 0; done < bytes;) {
        if (card->staged_used == CARD_STAGING && !card_vulkan_wait(card)) {
            return false;
        }
        // The list comes before the place: the card may be waited for
        // over it, which frees the places.
        void *const commands = card_vulkan_begin(card);

        if (commands == nullptr) {
            return false;
        }
        const size_t room = (size_t)(CARD_STAGING - card->staged_used);
        const size_t some = bytes - done < room ? bytes - done : room;
        const struct card_vulkan_range range = card_vulkan_through(card, some);
        const struct card_vulkan_copy region = {
            .from = range.offset,
            .to = to.address - piece->address + done,
            .bytes = some,
        };

        memcpy((uint8_t *)card->staged + range.offset, (const uint8_t *)from + done, some);
        if (!card_check(card, card_vulkan.memory_flush(card->device, 1, &range))) {
            return false;
        }
        card_vulkan.copy(commands, card->staging, piece->buffer, 1, &region);
        card->staged_used += range.bytes;
        done += some;
    }
    return true;
}

// Copies bytes from a part of a piece, and waits for them.
static bool card_vulkan_read(struct card *card, void *to, struct card_memory from, size_t bytes)
{
    if (card->failure != 0) {
        return false;
    }
    const struct card_piece *const piece = card_vulkan_piece(card, from, bytes);

    for (size_t done = 0; done < bytes;) {
        if (card->staged_used == CARD_STAGING && !card_vulkan_wait(card)) {
            return false;
        }
        void *const commands = card_vulkan_begin(card);

        if (commands == nullptr) {
            return false;
        }
        const size_t room = (size_t)(CARD_STAGING - card->staged_used);
        const size_t some = bytes - done < room ? bytes - done : room;
        const struct card_vulkan_range range = card_vulkan_through(card, some);
        const struct card_vulkan_copy region = {
            .from = from.address - piece->address + done,
            .to = range.offset,
            .bytes = some,
        };

        card_vulkan.copy(commands, piece->buffer, card->staging, 1, &region);
        // The bytes are there when the copy has ended, and the processor
        // sees them when the driver has been asked for them.
        if (!card_vulkan_wait(card) ||
            !card_check(card, card_vulkan.memory_invalidate(card->device, 1, &range))) {
            return false;
        }
        memcpy((uint8_t *)to + done, (const uint8_t *)card->staged + range.offset, some);
        done += some;
    }
    return true;
}

// Makes an entry of a program ready: the entry is described, and the
// driver translates the module that spirv.c writes from the description
// into a pipeline for blocks of so many threads. Null if the card fails
// over it.
static void *card_vulkan_prepare(struct card *card, const struct card_program *program,
                                 const char *name, size_t threads, size_t parameters)
{
    struct card_vulkan_pipeline_info pipeline = {
        .type = CARD_VULKAN_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = CARD_VULKAN_PIPELINE_DISPATCH_BASE,
        .stage = {
            .type = CARD_VULKAN_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = CARD_VULKAN_SHADER_STAGE_COMPUTE,
            .name = "main",
        },
        .layout = card->layout,
    };
    // One entry is described at a time, and whoever has the description
    // has the words.
    static uint32_t words[CARD_SPIRV_WORDS];
    void *made = nullptr;
    const struct card_code *const code = card_code_take(program, name, threads);
    const struct card_vulkan_module_info info = {
        .type = CARD_VULKAN_TYPE_SHADER_MODULE_CREATE_INFO,
        .bytes = card_spirv(words, code) * sizeof words[0],
        .words = words,
    };

    // The entry reads the parameters that it is given, up to the last.
    assert(code->parameters == parameters);
    const int answer = card_vulkan.module_create(card->device, &info, nullptr,
                                                 &pipeline.stage.module);

    card_code_give();
    if (!card_check(card, answer)) {
        return nullptr;
    }
    card_check(card,
               card_vulkan.pipeline_create(card->device, nullptr, 1, &pipeline, nullptr, &made));
    card_vulkan.module_destroy(card->device, pipeline.stage.module, nullptr);
    if (card->failure != 0) {
        return nullptr;
    }
    card->entries[card->entries_count++] =
        (struct card_entry){program, name, threads, nullptr, made};
    return made;
}

static bool card_vulkan_run(struct card *card, const struct card_entry *ready,
                            const struct card_program *program, const char *entry, size_t blocks,
                            size_t threads, const uint64_t *parameters, size_t count)
{
    uint64_t values[CARD_PARAMETERS] = {0};
    const uint32_t rows = (uint32_t)(blocks / CARD_VULKAN_ROW);
    const uint32_t beyond = (uint32_t)(blocks % CARD_VULKAN_ROW);

    if (card->failure != 0) {
        return false;
    }
    void *const pipeline = ready != nullptr
                               ? ready->function
                               : card_vulkan_prepare(card, program, entry, threads, count);

    if (pipeline == nullptr) {
        return false;
    }
    void *const commands = card_vulkan_begin(card);

    if (commands == nullptr) {
        return false;
    }
    for (size_t i = 0; i < count; i++) {
        values[i] = parameters[i];
    }
    card_vulkan.bind(commands, CARD_VULKAN_BIND_POINT_COMPUTE, pipeline);
    card_vulkan.push(commands, card->layout, CARD_VULKAN_SHADER_STAGE_COMPUTE, 0,
                     (uint32_t)sizeof values, values);
    // The whole rows of blocks, and then those of a last row that is not
    // whole.
    if (rows != 0) {
        card_vulkan.dispatch(commands, 0, 0, 0, CARD_VULKAN_ROW, rows, 1);
    }
    if (beyond != 0) {
        card_vulkan.dispatch(commands, 0, rows, 0, beyond, 1, 1);
    }
    return card_vulkan_submit(card);
}

const struct card_backend card_vulkan_backend = {
    .library = "libvulkan.so.1",
    .names = card_vulkan_names,
    .names_count = sizeof card_vulkan_names / sizeof card_vulkan_names[0],
    .functions = &card_vulkan,
    .list = card_vulkan_list,
    .open = card_vulkan_open,
    .close = card_vulkan_close,
    .allocate = card_vulkan_allocate,
    .free = card_vulkan_free,
    .write = card_vulkan_write,
    .read = card_vulkan_read,
    .run = card_vulkan_run,
    .wait = card_vulkan_wait,
};
