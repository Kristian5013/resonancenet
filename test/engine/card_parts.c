// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Tests of the parts of card.c and of its back ends. What they ask of a
// driver, in which order, and what they make of each answer does not show
// on a card whose driver works: there every answer is a good one. So this
// file is card.c and the two back ends with tests after them, and the
// drivers are two that the tests write themselves, one for each kind of
// card: they note every call, look at what it is given, and answer as a
// test tells them to. No card is needed for that, and none is used.
//
// Nor is a library of the machine: where card.c opens the libraries of the
// drivers and finds their functions, it does so here through the two
// functions below, which have what a test says the system has.
#if defined(__linux__)
#include <dlfcn.h>

static void *library_open(const char *name, int flags);
static void *library_function(void *library, const char *name);
#define dlopen library_open
#define dlsym library_function
#endif

// The names that these files offer each other and the rest of the library
// are renamed here, to leave them to the core that the other tests call.
#define card_limit card_parts_limit
#define card_count card_parts_count
#define card_open card_parts_open
#define card_close card_parts_close
#define card_allocate card_parts_allocate
#define card_free card_parts_free
#define card_part card_parts_part
#define card_write card_parts_write
#define card_read card_parts_read
#define card_run card_parts_run
#define card_wait card_parts_wait
#define card_cuda_backend card_parts_cuda_backend
#define card_vulkan_backend card_parts_vulkan_backend
#define card_code_take card_parts_code_take
#define card_code_give card_parts_code_give
#define card_ptx card_parts_ptx
#define card_spirv card_parts_spirv
#define card_code_number card_parts_code_number
#define card_code_do card_parts_code_do
#define card_code_dot card_parts_code_dot
#define card_code_top card_parts_code_top
#define card_code_parameter card_parts_code_parameter
#define card_code_thread card_parts_code_thread
#define card_code_block card_parts_code_block
#define card_code_variable card_parts_code_variable
#define card_code_get card_parts_code_get
#define card_code_set card_parts_code_set
#define card_code_load card_parts_code_load
#define card_code_store card_parts_code_store
#define card_code_shared card_parts_code_shared
#define card_code_shared_load card_parts_code_shared_load
#define card_code_shared_store card_parts_code_shared_store
#define card_code_table card_parts_code_table
#define card_code_table_load card_parts_code_table_load
#define card_code_barrier card_parts_code_barrier
#define card_code_loop card_parts_code_loop
#define card_code_while card_parts_code_while
#define card_code_if card_parts_code_if
#define card_code_end card_parts_code_end

#include "engine/card.c"
#include "engine/card_code.c"
#include "engine/cuda/driver.c"
#include "engine/cuda/ptx.c"
#include "engine/vulkan/driver.c"
#include "engine/vulkan/spirv.c"

// Where the tests know that card.c reaches the libraries, it does: the
// tests of how it starts the drivers are not left out there.
#if defined(__linux__) && defined(__x86_64__) && defined(__LP64__) && !defined(CARD_LIBRARIES)
#error "card.c is to reach the libraries of the drivers on Linux for x86-64"
#endif

#include "crypto/bytes.h"
#include "crypto/keccak.h"
#include "test/check.h"
#include "test/suites.h"

#include <stdio.h>
#include <stdlib.h>

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

enum : size_t {
    // The calls that the log has room for.
    LOG = 1024,
    // The most devices, contexts, modules and functions that the driver of
    // the PTX kind gives out.
    DEVICES = 70,
    CONTEXTS = 4,
    MODULES = 4,
    FUNCTIONS = 40,
    // Of the driver of the SPIR-V kind: the devices that it has and those
    // that it opens, the buffers and their memories, the bytes of a buffer
    // that it keeps, the commands of a list, the pipelines, the runs and
    // the copies that it notes.
    PHYSICALS = 70,
    OPENED = 4,
    BUFFERS = 300,
    STORE = 4096,
    COMMANDS = 64,
    PIPELINES = 40,
    RAN = 16,
    COPIED = 32,
    DIGEST_LEN = 32,
};

// A call that answers with an error: the one of its letter that comes
// after `before` others of that letter.
struct failing {
    char letter;
    size_t before;
    int answer;
};

// What the two drivers of the tests share, and the driver of the PTX kind.
// There a device is known by 100 and its place in the list, and a context,
// a module and a function by the address of a byte of the arrays below.
static struct {
    // A letter for every call, in the order of the calls. Those of the
    // driver of the PTX kind:
    //
    //   i  starts the driver            n  the number of devices
    //   d  a device                     g  an attribute of a device
    //   u  the bytes a device is known by
    //   s  the name of a device         b  the bytes of its memory
    //   c  makes a context              x  destroys one
    //   (  makes a context current      )  ends that
    //   w  waits                        m  loads a module
    //   f  a function of a module       p  the number of its parameters
    //   q  one parameter                l  launches a function
    //   a  allocates                    z  frees
    //   >  copies to the card           <  copies from it
    //
    // Those of the driver of the SPIR-V kind:
    //
    //   I  starts the driver            E  its devices
    //   P  what a device says of itself Q  the same, and more
    //   F  the features of a device     Y  its families of queues
    //   M  its kinds of memory          D  opens a device
    //   X  closes one                   U  the queue of a device
    //   W  waits for a device           V  waits for a queue
    //   S  hands a list to the queue    O  makes a pool of lists
    //   o  destroys one                 C  makes the lists
    //   B  begins a list                N  ends one
    //   R  makes a buffer               r  destroys one
    //   T  what memory a buffer needs   A  allocates memory
    //   Z  frees it                     K  gives a buffer its memory
    //   G  the address of a buffer      H  maps memory
    //   J  notes what was written       j  fetches what is to be read
    //   L  makes a module               k  destroys one
    //   [  makes a layout               ]  destroys one
    //   {  makes a pipeline             }  destroys one
    //
    // and the commands of a list:
    //
    //   |  what is read was written     =  copies
    //   #  the pipeline                 $  the parameters
    //   *  runs blocks
    char log[LOG];
    size_t logged;
    struct failing failing[2];

    // What the driver has: devices with their two numbers, the parameters
    // of every function and their width, and the address of the memory
    // that it allocates next.
    int devices;
    int generations[DEVICES];
    int revisions[DEVICES];
    size_t parameters;
    size_t parameter_bytes;
    uint64_t address;

    // The context that is current, the one that the last call found
    // current which needs one, and whether any call came out of place or
    // was given what it is not to be given: one that needs a context
    // without one, a context made current over another, a parameter asked
    // for out of turn, a structure of Vulkan that is not as Vulkan has it.
    void *current;
    void *used;
    bool misplaced;

    // What the calls were given.
    unsigned started;
    int named;
    int name_bytes;
    int sized;
    unsigned made_flags;
    int made_device;
    size_t made;
    void *destroyed;
    const void *image;
    size_t image_bytes;
    uint8_t image_digest[DIGEST_LEN];
    unsigned options;
    int *option_names;
    void **option_values;
    size_t loaded;
    void *function_module;
    char function_name[32];
    size_t found;
    void *counted;
    size_t asked;
    size_t allocated;
    uint64_t freed;
    uint64_t written_to;
    const void *written_from;
    size_t written;
    void *read_to;
    uint64_t read_from;
    size_t read;
    void *launched;
    unsigned grid[3];
    unsigned block[3];
    unsigned shared;
    void *stream;
    void **extra;
    uint64_t values[CARD_PARAMETERS];
} driver;

static char contexts[CONTEXTS];
static char modules[MODULES];
static char functions[FUNCTIONS];

// Notes a call and returns its answer.
static int note(char letter)
{
    assert(driver.logged + 1 < LOG);
    driver.log[driver.logged++] = letter;
    for (size_t i = 0; i < COUNT(driver.failing); i++) {
        struct failing *const failing = &driver.failing[i];

        if (failing->letter == letter) {
            if (failing->before == 0) {
                failing->letter = 0;
                return failing->answer;
            }
            failing->before--;
        }
    }
    return 0;
}

// The same for a call that needs a context.
static int note_within(char letter)
{
    driver.misplaced |= driver.current == nullptr;
    driver.used = driver.current;
    return note(letter);
}

// Notes whether a call was given what it is to be given.
static void expect(bool right)
{
    driver.misplaced |= !right;
}

static int fake_init(unsigned flags)
{
    driver.started = flags;
    return note('i');
}

static int fake_device_count(int *count)
{
    const int answer = note('n');

    if (answer == 0) {
        *count = driver.devices;
    }
    return answer;
}

static int fake_device(int *device, int ordinal)
{
    const int answer = note('d');

    if (answer == 0) {
        *device = 100 + ordinal;
    }
    return answer;
}

static int fake_device_attribute(int *value, int attribute, int device)
{
    const int answer = note('g');

    if (answer != 0) {
        return answer;
    }
    // The attributes that say which generation a device is of.
    if (attribute == 75) {
        *value = driver.generations[device - 100];
    } else if (attribute == 76) {
        *value = driver.revisions[device - 100];
    } else {
        return 1;
    }
    return 0;
}

// The bytes that a device of the PTX kind is known by: its number in each.
static int fake_device_id(uint8_t *id, int device)
{
    const int answer = note('u');

    if (answer == 0) {
        memset(id, device, 16);
    }
    return answer;
}

static int fake_device_name(char *name, int bytes, int device)
{
    const int answer = note('s');

    if (answer == 0) {
        driver.named = device;
        driver.name_bytes = bytes;
        snprintf(name, (size_t)bytes, "a card of the tests");
    }
    return answer;
}

static int fake_device_bytes(size_t *bytes, int device)
{
    const int answer = note('b');

    if (answer == 0) {
        driver.sized = device;
        *bytes = 1000 * (size_t)device;
    }
    return answer;
}

static int fake_context_create(void **context, unsigned flags, int device)
{
    const int answer = note('c');

    if (answer == 0) {
        assert(driver.made < CONTEXTS);
        driver.misplaced |= driver.current != nullptr;
        driver.made_flags = flags;
        driver.made_device = device;
        // A context is current in the thread that made it.
        *context = &contexts[driver.made++];
        driver.current = *context;
    }
    return answer;
}

static int fake_context_destroy(void *context)
{
    const int answer = note('x');

    if (answer == 0) {
        driver.destroyed = context;
        if (driver.current == context) {
            driver.current = nullptr;
        }
    }
    return answer;
}

static int fake_context_push(void *context)
{
    const int answer = note('(');

    if (answer == 0) {
        driver.misplaced |= driver.current != nullptr;
        driver.current = context;
    }
    return answer;
}

static int fake_context_pop(void **context)
{
    const int answer = note(')');

    if (answer == 0) {
        driver.misplaced |= driver.current == nullptr;
        *context = driver.current;
        driver.current = nullptr;
    }
    return answer;
}

static int fake_context_wait(void)
{
    return note_within('w');
}

static int fake_module_load(void **module, const void *image, unsigned options, int *names,
                            void **values)
{
    const int answer = note_within('m');

    if (answer == 0) {
        assert(driver.loaded < MODULES);
        // The text is noted by its digest: whoever gave it may write
        // another where it lies.
        driver.image = image;
        driver.image_bytes = strlen(image);
        shake256(driver.image_digest, sizeof driver.image_digest, image, driver.image_bytes);
        driver.options = options;
        driver.option_names = names;
        driver.option_values = values;
        *module = &modules[driver.loaded++];
    }
    return answer;
}

static int fake_module_function(void **function, void *module, const char *name)
{
    const int answer = note_within('f');

    if (answer == 0) {
        assert(driver.found < FUNCTIONS && strlen(name) < sizeof driver.function_name);
        driver.function_module = module;
        strcpy(driver.function_name, name);
        *function = &functions[driver.found++];
        driver.asked = 0;
    }
    return answer;
}

static int fake_function_parameters(void *function, size_t *count)
{
    const int answer = note_within('p');

    if (answer == 0) {
        driver.counted = function;
        *count = driver.parameters;
    }
    return answer;
}

static int fake_function_parameter(void *function, size_t index, size_t *offset, size_t *bytes)
{
    const int answer = note_within('q');

    if (answer == 0) {
        driver.misplaced |= function != driver.counted || index != driver.asked;
        driver.asked++;
        // The width first: a call that gave one place for both numbers
        // would be left with the other.
        *bytes = driver.parameter_bytes;
        *offset = index * driver.parameter_bytes;
    }
    return answer;
}

static int fake_allocate(uint64_t *address, size_t bytes)
{
    const int answer = note_within('a');

    if (answer == 0) {
        driver.allocated = bytes;
        *address = driver.address;
    }
    return answer;
}

static int fake_free(uint64_t address)
{
    const int answer = note_within('z');

    if (answer == 0) {
        driver.freed = address;
    }
    return answer;
}

static int fake_write(uint64_t to, const void *from, size_t bytes)
{
    const int answer = note_within('>');

    if (answer == 0) {
        driver.written_to = to;
        driver.written_from = from;
        driver.written = bytes;
    }
    return answer;
}

static int fake_read(void *to, uint64_t from, size_t bytes)
{
    const int answer = note_within('<');

    if (answer == 0) {
        driver.read_to = to;
        driver.read_from = from;
        driver.read = bytes;
        memset(to, 0x33, bytes);
    }
    return answer;
}

static int fake_launch(void *function, unsigned grid_x, unsigned grid_y, unsigned grid_z,
                       unsigned block_x, unsigned block_y, unsigned block_z,
                       unsigned shared_bytes, void *stream, void **parameters, void **extra)
{
    const int answer = note_within('l');

    if (answer == 0) {
        driver.launched = function;
        driver.grid[0] = grid_x;
        driver.grid[1] = grid_y;
        driver.grid[2] = grid_z;
        driver.block[0] = block_x;
        driver.block[1] = block_y;
        driver.block[2] = block_z;
        driver.shared = shared_bytes;
        driver.stream = stream;
        driver.extra = extra;
        // A driver reads as many parameters as the function has, each
        // through its pointer.
        for (size_t i = 0; i < driver.parameters; i++) {
            memcpy(&driver.values[i], parameters[i], sizeof driver.values[i]);
        }
    }
    return answer;
}

// The driver of the SPIR-V kind. Every number of Vulkan is written here as
// the number that it is, and every member of a structure that vulkan/api.h
// does not declare member by member is read and written at the place that
// Vulkan gives it: the tests are to tell if the code has one of them wrong.

// A device of the driver.
struct physical {
    uint32_t version;
    uint32_t maker;
    uint32_t type;
    const char *name;
    // The most threads of a block, and the most along its first dimension.
    uint32_t threads;
    uint32_t along;
    uint64_t step;
    // The three features: numbers of 64 bits, memory by its address, the
    // product of bytes.
    bool wide;
    bool addresses;
    bool products;
    uint8_t id[16];
    uint32_t families;
    uint32_t family_flags[20];
    uint32_t family_queues[20];
    struct card_vulkan_memory memory;
    uint64_t largest;
};

struct memory {
    bool live;
    uint64_t bytes;
    uint32_t type;
    uint32_t flags;
};

// A buffer, with the first of its bytes.
struct buffer {
    bool live;
    uint64_t bytes;
    uint32_t usage;
    struct memory *memory;
    uint8_t store[STORE];
};

// A command of a list.
struct command {
    char kind;
    struct buffer *from;
    struct buffer *to;
    struct card_vulkan_copy region;
    void *pipeline;
    uint32_t first[3];
    uint32_t count[3];
    uint64_t values[CARD_PARAMETERS];
};

// A list of commands: free, being written, written, or with the queue.
enum { LIST_FREE, LIST_OPEN, LIST_ENDED, LIST_HANDED };

struct list {
    int state;
    struct command commands[COMMANDS];
    size_t count;
};

// Blocks that were run, and a copy that was commanded.
struct ran {
    void *pipeline;
    uint32_t first[3];
    uint32_t count[3];
    uint64_t values[CARD_PARAMETERS];
};

struct copied {
    struct buffer *from;
    struct buffer *to;
    struct card_vulkan_copy region;
};

static struct {
    struct physical physicals[PHYSICALS];
    uint32_t physicals_count;
    // The kinds of memory that a buffer may have, and what the bytes of
    // its memory are a multiple of.
    uint32_t allowed;
    uint64_t rounding;

    // The devices that are open: for each the device of the driver that it
    // is, the family of its queue, and its lists.
    size_t opened;
    const struct physical *physical_of[OPENED];
    uint32_t family_of[OPENED];
    struct list lists[OPENED][CARD_RUNS];
    // What is there and not yet destroyed.
    struct buffer buffers[BUFFERS];
    struct memory memories[BUFFERS];
    size_t devices_live;
    size_t pools_live;
    size_t layouts_live;
    size_t modules_live;
    size_t pipelines_made;
    bool pipeline_live[PIPELINES];
    // The memory that is mapped.
    struct memory *mapped;

    // What the calls were given.
    uint32_t chained;
    uint32_t made_family;
    struct card_vulkan_buffer_info buffer;
    struct card_vulkan_allocate_info allocation;
    uint32_t allocation_flags;
    struct buffer *bound;
    struct buffer *destroyed;
    struct card_vulkan_range flushed;
    struct card_vulkan_range fetched;
    uint32_t words[CARD_SPIRV_WORDS];
    size_t words_count;
    void *staged_module;
    struct ran ran[RAN];
    size_t ran_count;
    struct copied copied[COPIED];
    size_t copied_count;
} vulkan;

static char instance;
static char opened[OPENED];
static char queues[OPENED];
static char pools[OPENED];
static char layouts[OPENED];
static char shaders[PIPELINES];
static char pipelines[PIPELINES];
// The memory that the processor reaches, and some bytes behind it that
// nothing is to reach.
static uint8_t staged[CARD_STAGING + 64];
// What a call that fails leaves where it was to give something. Vulkan
// does not say what that is, so here it is something that is of no use.
static char no_use;
static struct buffer no_buffer;
static struct memory no_memory;

// How every structure of Vulkan begins that says what it is.
struct link {
    uint32_t type;
    void *next;
};

// Which of the open devices a device, a queue, a pool, a layout or a list
// belongs to.
static size_t device_at(const void *device)
{
    const size_t at = (size_t)((const char *)device - opened);

    assert(at < vulkan.opened);
    return at;
}

static size_t list_device(const struct list *list)
{
    const size_t at = (size_t)(list - &vulkan.lists[0][0]) / CARD_RUNS;

    assert(at < vulkan.opened);
    return at;
}

// Writes what a device says of itself: its few members at the places that
// Vulkan gives them, and around them bytes that are nothing.
static void describe(const struct physical *of, struct card_vulkan_properties *properties)
{
    const uint32_t along[3] = {of->along, 1, 1};
    const size_t name = strlen(of->name) + 1;

    assert(name <= 256);
    memset(properties->bytes, 0xee, sizeof properties->bytes);
    memcpy(properties->bytes + 0, &of->version, 4);
    memcpy(properties->bytes + 8, &of->maker, 4);
    memcpy(properties->bytes + 16, &of->type, 4);
    memcpy(properties->bytes + 20, of->name, name);
    memcpy(properties->bytes + 528, &of->threads, 4);
    memcpy(properties->bytes + 532, along, 12);
    memcpy(properties->bytes + 792, &of->step, 8);
}

static int vk_instance_create(const struct card_vulkan_instance_info *info,
                              const void *allocator, void **made)
{
    const int answer = note('I');

    expect(info->type == 1 && info->next == nullptr && info->flags == 0 &&
           info->layers_count == 0 && info->extensions_count == 0 && allocator == nullptr);
    // Version 1.3 is what the program says it is written for.
    expect(info->application != nullptr && info->application->type == 0 &&
           info->application->next == nullptr && info->application->api == 4206592);
    if (answer == 0) {
        *made = &instance;
    }
    return answer;
}

static int vk_devices(void *of, uint32_t *count, void **devices)
{
    const int answer = note('E');

    expect(of == &instance && *count == 64 && devices != nullptr);
    if (answer != 0 && answer != 5) {
        return answer;
    }
    const uint32_t given = vulkan.physicals_count < *count ? vulkan.physicals_count : *count;

    for (uint32_t i = 0; i < given; i++) {
        devices[i] = &vulkan.physicals[i];
    }
    *count = given;
    // More devices than were asked for is an answer that is no error.
    return answer != 0 || vulkan.physicals_count > given ? 5 : 0;
}

static void vk_device_properties(void *physical, struct card_vulkan_properties *properties)
{
    note('P');
    describe(physical, properties);
}

static void vk_device_properties2(void *physical, struct card_vulkan_properties2 *properties)
{
    const struct physical *const of = physical;

    note('Q');
    expect(properties->type == 1000059001);
    describe(of, &properties->properties);
    vulkan.chained = 0;
    for (struct link *link = properties->next; link != nullptr; link = link->next) {
        if (link->type == 1000071004) {
            // The bytes that the device is known by.
            memcpy((uint8_t *)link + 16, of->id, 16);
            vulkan.chained |= 1;
        } else if (link->type == 1000413001) {
            // The largest buffer.
            memcpy((uint8_t *)link + 16, &of->largest, 8);
            vulkan.chained |= 2;
        } else {
            expect(false);
        }
    }
}

// Sets all flags of a structure of features but one, which is as the
// device has it. So a flag that is read at the wrong place reads wrong.
static void flags_set(void *structure, size_t flags, size_t at, bool value)
{
    for (size_t i = 0; i < flags; i++) {
        const uint32_t flag = 16 + 4 * i == at ? value : !value;

        memcpy((uint8_t *)structure + 16 + 4 * i, &flag, 4);
    }
}

static void vk_device_features(void *physical, struct card_vulkan_features *features)
{
    const struct physical *const of = physical;
    struct link *const second = features->next;
    struct link *const third = second != nullptr ? second->next : nullptr;

    note('F');
    if (features->type != 1000059000 || second == nullptr || second->type != 51 ||
        third == nullptr || third->type != 53 || third->next != nullptr) {
        expect(false);
        return;
    }
    // The structures have 55, 47 and 15 flags.
    flags_set(features, 55, 176, of->wide);
    flags_set(second, 47, 168, of->addresses);
    flags_set(third, 15, 68, of->products);
}

static void vk_device_families(void *physical, uint32_t *count,
                               struct card_vulkan_family *families)
{
    const struct physical *const of = physical;
    const uint32_t given = of->families < *count ? of->families : *count;

    note('Y');
    expect(*count == 16 && families != nullptr);
    for (uint32_t i = 0; i < given; i++) {
        families[i] = (struct card_vulkan_family){
            .flags = of->family_flags[i],
            .count = of->family_queues[i],
        };
    }
    *count = given;
}

static void vk_device_memory(void *physical, struct card_vulkan_memory *memory)
{
    const struct physical *const of = physical;

    note('M');
    *memory = of->memory;
}

// Whether a structure of features asks for the one flag at the given
// place, and for no other.
static bool flags_ask(const void *structure, size_t flags, size_t at)
{
    bool right = true;

    for (size_t i = 0; i < flags; i++) {
        uint32_t flag;

        memcpy(&flag, (const uint8_t *)structure + 16 + 4 * i, 4);
        right &= flag == (16 + 4 * i == at ? 1 : 0);
    }
    return right;
}

static int vk_device_create(void *physical, const struct card_vulkan_device_info *info,
                            const void *allocator, void **device)
{
    const int answer = note('D');
    const struct link *const first = info->next;
    const struct link *const second = first != nullptr ? first->next : nullptr;
    const struct link *const third = second != nullptr ? second->next : nullptr;

    expect(info->type == 3 && info->flags == 0 && info->queues_count == 1 &&
           info->layers_count == 0 && info->extensions_count == 0 &&
           info->features == nullptr && allocator == nullptr);
    expect(info->queues != nullptr && info->queues->type == 2 && info->queues->next == nullptr &&
           info->queues->flags == 0 && info->queues->count == 1 &&
           info->queues->priorities != nullptr && *info->queues->priorities == 1.0f);
    // The three features, and nothing else.
    expect(first != nullptr && first->type == 1000059000 && flags_ask(first, 55, 176) &&
           second != nullptr && second->type == 51 && flags_ask(second, 47, 168) &&
           third != nullptr && third->type == 53 && flags_ask(third, 15, 68) &&
           third->next == nullptr);
    if (answer == 0) {
        assert(vulkan.opened < OPENED);
        vulkan.physical_of[vulkan.opened] = physical;
        vulkan.family_of[vulkan.opened] = info->queues->family;
        vulkan.made_family = info->queues->family;
        *device = &opened[vulkan.opened++];
        vulkan.devices_live++;
    } else {
        *device = &no_use;
    }
    return answer;
}

static void vk_device_destroy(void *device, const void *allocator)
{
    note('X');
    expect(device_at(device) < vulkan.opened && allocator == nullptr);
    vulkan.devices_live--;
}

static void vk_device_queue(void *device, uint32_t family, uint32_t index, void **queue)
{
    const size_t at = device_at(device);

    note('U');
    expect(family == vulkan.family_of[at] && index == 0);
    *queue = &queues[at];
}

// The queue has done all that it was handed: its lists are free.
static void lists_free(size_t device)
{
    for (size_t i = 0; i < CARD_RUNS; i++) {
        if (vulkan.lists[device][i].state == LIST_HANDED) {
            vulkan.lists[device][i].state = LIST_FREE;
        }
    }
}

static int vk_device_wait(void *device)
{
    const int answer = note('W');

    if (answer == 0) {
        lists_free(device_at(device));
    }
    return answer;
}

static int vk_queue_wait(void *queue)
{
    const int answer = note('V');
    const size_t at = (size_t)((char *)queue - queues);

    assert(at < vulkan.opened);
    if (answer == 0) {
        lists_free(at);
    }
    return answer;
}

// The bytes of a buffer that the driver keeps, and how many they are.
static uint8_t *kept(struct buffer *buffer, uint64_t *room)
{
    if (buffer->memory == vulkan.mapped) {
        *room = CARD_STAGING;
        return staged;
    }
    *room = STORE;
    return buffer->store;
}

// Carries out the commands of a list, in their order.
static void carry_out(const struct list *list)
{
    void *pipeline = nullptr;
    const uint64_t *values = nullptr;

    for (size_t i = 0; i < list->count; i++) {
        const struct command *const command = &list->commands[i];

        if (command->kind == '=') {
            uint64_t from_room;
            uint64_t to_room;
            const uint8_t *const from = kept(command->from, &from_room);
            uint8_t *const to = kept(command->to, &to_room);

            // Bytes beyond those that the driver keeps go nowhere.
            if (command->region.from + command->region.bytes <= from_room &&
                command->region.to + command->region.bytes <= to_room) {
                memmove(to + command->region.to, from + command->region.from,
                        command->region.bytes);
            }
        } else if (command->kind == '#') {
            pipeline = command->pipeline;
        } else if (command->kind == '$') {
            values = command->values;
        } else if (command->kind == '*') {
            assert(vulkan.ran_count < RAN && pipeline != nullptr && values != nullptr);
            struct ran *const ran = &vulkan.ran[vulkan.ran_count++];

            ran->pipeline = pipeline;
            memcpy(ran->first, command->first, sizeof ran->first);
            memcpy(ran->count, command->count, sizeof ran->count);
            memcpy(ran->values, values, sizeof ran->values);
        }
    }
}

static int vk_queue_submit(void *queue, uint32_t count, const struct card_vulkan_submit *submits,
                           void *fence)
{
    const int answer = note('S');
    const size_t at = (size_t)((char *)queue - queues);

    assert(at < vulkan.opened);
    expect(count == 1 && submits->type == 4 && submits->next == nullptr &&
           submits->waits_count == 0 && submits->commands_count == 1 &&
           submits->signals_count == 0 && fence == nullptr);
    struct list *const list = submits->commands[0];

    expect(list_device(list) == at && list->state == LIST_ENDED);
    if (answer == 0) {
        carry_out(list);
        list->state = LIST_HANDED;
    }
    return answer;
}

static int vk_pool_create(void *device, const struct card_vulkan_pool_info *info,
                          const void *allocator, void **pool)
{
    const int answer = note('O');
    const size_t at = device_at(device);

    // Each list of the pool is begun anew by itself.
    expect(info->type == 39 && info->next == nullptr && info->flags == 2 &&
           info->family == vulkan.family_of[at] && allocator == nullptr);
    if (answer == 0) {
        *pool = &pools[at];
        vulkan.pools_live++;
    } else {
        *pool = &no_use;
    }
    return answer;
}

static void vk_pool_destroy(void *device, void *pool, const void *allocator)
{
    note('o');
    expect(allocator == nullptr && (pool == nullptr || pool == &pools[device_at(device)]));
    if (pool != nullptr) {
        vulkan.pools_live--;
    }
}

static int vk_commands_allocate(void *device, const struct card_vulkan_commands_info *info,
                                void **commands)
{
    const int answer = note('C');
    const size_t at = device_at(device);

    expect(info->type == 40 && info->next == nullptr && info->pool == &pools[at] &&
           info->level == 0 && info->count == 8);
    if (answer == 0) {
        for (size_t i = 0; i < CARD_RUNS; i++) {
            commands[i] = &vulkan.lists[at][i];
        }
    }
    return answer;
}

static int vk_commands_begin(void *commands, const struct card_vulkan_begin_info *info)
{
    const int answer = note('B');
    struct list *const list = commands;

    // A list is handed to the queue once, and is not begun while the
    // queue has it.
    expect(info->type == 42 && info->next == nullptr && info->flags == 1 &&
           info->inheritance == nullptr && list->state == LIST_FREE);
    if (answer == 0) {
        list->state = LIST_OPEN;
        list->count = 0;
    }
    return answer;
}

static int vk_commands_end(void *commands)
{
    const int answer = note('N');
    struct list *const list = commands;

    expect(list->state == LIST_OPEN);
    if (answer == 0) {
        list->state = LIST_ENDED;
    }
    return answer;
}

static int vk_buffer_create(void *device, const struct card_vulkan_buffer_info *info,
                            const void *allocator, void **buffer)
{
    const int answer = note('R');

    expect(device_at(device) < vulkan.opened && info->type == 12 && info->next == nullptr &&
           info->flags == 0 && info->sharing == 0 && info->families_count == 0 &&
           allocator == nullptr);
    vulkan.buffer = *info;
    if (answer != 0) {
        *buffer = &no_buffer;
        return answer;
    }
    for (size_t i = 0; i < BUFFERS; i++) {
        if (!vulkan.buffers[i].live) {
            vulkan.buffers[i] = (struct buffer){
                .live = true,
                .bytes = info->bytes,
                .usage = info->usage,
            };
            *buffer = &vulkan.buffers[i];
            return 0;
        }
    }
    assert(false);
    return 0;
}

static void vk_buffer_destroy(void *device, void *buffer, const void *allocator)
{
    struct buffer *const destroyed = buffer;

    note('r');
    expect(device_at(device) < vulkan.opened && allocator == nullptr);
    // No buffer is one that may be destroyed.
    if (destroyed != nullptr) {
        expect(destroyed->live);
        destroyed->live = false;
        vulkan.destroyed = destroyed;
    }
}

// The bytes of the memory that a buffer needs.
static uint64_t needed(const struct buffer *buffer)
{
    return (buffer->bytes + vulkan.rounding - 1) / vulkan.rounding * vulkan.rounding;
}

static void vk_buffer_requirements(void *device, void *buffer,
                                   struct card_vulkan_requirements *requirements)
{
    const struct buffer *const of = buffer;

    note('T');
    expect(device_at(device) < vulkan.opened && of->live);
    *requirements = (struct card_vulkan_requirements){
        .bytes = needed(of),
        .alignment = vulkan.rounding,
        .types = vulkan.allowed,
    };
}

static int vk_memory_allocate(void *device, const struct card_vulkan_allocate_info *info,
                              const void *allocator, void **memory)
{
    const int answer = note('A');
    const struct physical *const of = vulkan.physical_of[device_at(device)];
    const struct card_vulkan_allocate_flags *const flags = info->next;

    expect(info->type == 5 && flags != nullptr && flags->type == 1000060000 &&
           flags->next == nullptr && flags->devices == 0 && allocator == nullptr &&
           info->memory_type < of->memory.types_count);
    vulkan.allocation = *info;
    vulkan.allocation_flags = flags != nullptr ? flags->flags : 77;
    if (answer != 0) {
        *memory = &no_memory;
        return answer;
    }
    for (size_t i = 0; i < BUFFERS; i++) {
        if (!vulkan.memories[i].live) {
            vulkan.memories[i] = (struct memory){
                .live = true,
                .bytes = info->bytes,
                .type = info->memory_type,
                .flags = vulkan.allocation_flags,
            };
            *memory = &vulkan.memories[i];
            return 0;
        }
    }
    assert(false);
    return 0;
}

static void vk_memory_free(void *device, void *memory, const void *allocator)
{
    struct memory *const freed = memory;

    note('Z');
    expect(device_at(device) < vulkan.opened && allocator == nullptr);
    if (freed != nullptr) {
        expect(freed->live);
        freed->live = false;
        if (vulkan.mapped == freed) {
            vulkan.mapped = nullptr;
        }
    }
}

static int vk_buffer_bind(void *device, void *buffer, void *memory, uint64_t offset)
{
    const int answer = note('K');
    struct buffer *const bound = buffer;
    struct memory *const to = memory;

    expect(device_at(device) < vulkan.opened && bound->live && to->live && offset == 0 &&
           to->bytes == needed(bound) && (vulkan.allowed >> to->type & 1) != 0);
    // Memory for a buffer that programs reach by its address is allocated
    // as such.
    expect(to->flags == ((bound->usage & 0x20000) != 0 ? 2 : 0));
    if (answer == 0) {
        bound->memory = to;
        vulkan.bound = bound;
    }
    return answer;
}

// The address of a buffer of the driver: the buffers lie further apart
// than any of them is long.
static uint64_t address_of(const struct buffer *buffer)
{
    return (UINT64_C(1) << 41) * (uint64_t)(1 + (buffer - vulkan.buffers));
}

static uint64_t vk_buffer_address(void *device, const struct card_vulkan_address_info *info)
{
    const struct buffer *const of = info->buffer;

    note('G');
    expect(device_at(device) < vulkan.opened && info->type == 1000244001 &&
           info->next == nullptr && of->live && of->memory != nullptr &&
           (of->usage & 0x20000) != 0);
    return address_of(of);
}

static int vk_memory_map(void *device, void *memory, uint64_t offset, uint64_t bytes,
                         uint32_t flags, void **mapped)
{
    const int answer = note('H');
    const struct physical *const of = vulkan.physical_of[device_at(device)];
    struct memory *const whole = memory;

    // All of the memory, which is of a kind that the processor reaches.
    expect(whole->live && offset == 0 && bytes == UINT64_MAX && flags == 0 &&
           (of->memory.types[whole->type].flags & 2) != 0);
    if (answer == 0) {
        vulkan.mapped = whole;
        *mapped = staged;
    } else {
        *mapped = &no_use;
    }
    return answer;
}

// Whether a range of the mapped memory is one that a driver takes: whole
// steps, within the memory.
static bool range_right(void *device, uint32_t count, const struct card_vulkan_range *ranges)
{
    const uint64_t step = vulkan.physical_of[device_at(device)]->step;

    return count == 1 && ranges->type == 6 && ranges->next == nullptr &&
           ranges->memory == vulkan.mapped && vulkan.mapped != nullptr &&
           ranges->offset % step == 0 && ranges->bytes % step == 0 && ranges->bytes != 0 &&
           ranges->offset <= CARD_STAGING && ranges->bytes <= CARD_STAGING - ranges->offset;
}

static int vk_memory_flush(void *device, uint32_t count, const struct card_vulkan_range *ranges)
{
    const int answer = note('J');

    expect(range_right(device, count, ranges));
    vulkan.flushed = *ranges;
    return answer;
}

static int vk_memory_invalidate(void *device, uint32_t count,
                                const struct card_vulkan_range *ranges)
{
    const int answer = note('j');

    expect(range_right(device, count, ranges));
    vulkan.fetched = *ranges;
    return answer;
}

static int vk_module_create(void *device, const struct card_vulkan_module_info *info,
                            const void *allocator, void **module)
{
    const int answer = note('L');

    expect(device_at(device) < vulkan.opened && info->type == 16 && info->next == nullptr &&
           info->flags == 0 && info->bytes % 4 == 0 && info->bytes / 4 <= CARD_SPIRV_WORDS &&
           allocator == nullptr);
    vulkan.words_count = info->bytes / 4;
    memcpy(vulkan.words, info->words, info->bytes);
    if (answer == 0) {
        *module = &shaders[vulkan.modules_live++];
        vulkan.staged_module = *module;
    } else {
        *module = &no_use;
    }
    return answer;
}

static void vk_module_destroy(void *device, void *module, const void *allocator)
{
    note('k');
    expect(device_at(device) < vulkan.opened && module == vulkan.staged_module &&
           allocator == nullptr);
    vulkan.modules_live--;
}

static int vk_layout_create(void *device, const struct card_vulkan_layout_info *info,
                            const void *allocator, void **layout)
{
    const int answer = note('[');
    const size_t at = device_at(device);

    // The parameters of an entry: 128 bytes for the stage that computes.
    expect(info->type == 30 && info->next == nullptr && info->flags == 0 &&
           info->sets_count == 0 && info->constants_count == 1 && info->constants != nullptr &&
           info->constants->stages == 32 && info->constants->offset == 0 &&
           info->constants->bytes == 128 && allocator == nullptr);
    if (answer == 0) {
        *layout = &layouts[at];
        vulkan.layouts_live++;
    } else {
        *layout = &no_use;
    }
    return answer;
}

static void vk_layout_destroy(void *device, void *layout, const void *allocator)
{
    note(']');
    expect(allocator == nullptr && (layout == nullptr || layout == &layouts[device_at(device)]));
    if (layout != nullptr) {
        vulkan.layouts_live--;
    }
}

static int vk_pipeline_create(void *device, void *cache, uint32_t count,
                              const struct card_vulkan_pipeline_info *infos,
                              const void *allocator, void **made)
{
    const int answer = note('{');
    const size_t at = device_at(device);

    // A pipeline that computes, from the module that was made last, whose
    // blocks are numbered from another number than zero.
    expect(cache == nullptr && count == 1 && infos->type == 29 && infos->next == nullptr &&
           infos->flags == 16 && infos->stage.type == 18 && infos->stage.next == nullptr &&
           infos->stage.flags == 0 && infos->stage.stage == 32 &&
           infos->stage.module == vulkan.staged_module && vulkan.modules_live == 1 &&
           strcmp(infos->stage.name, "main") == 0 && infos->stage.specialization == nullptr &&
           infos->layout == &layouts[at] && infos->base == nullptr && allocator == nullptr);
    if (answer == 0) {
        assert(vulkan.pipelines_made < PIPELINES);
        vulkan.pipeline_live[vulkan.pipelines_made] = true;
        *made = &pipelines[vulkan.pipelines_made++];
    } else {
        *made = &no_use;
    }
    return answer;
}

static void vk_pipeline_destroy(void *device, void *pipeline, const void *allocator)
{
    const size_t at = (size_t)((char *)pipeline - pipelines);

    note('}');
    assert(at < vulkan.pipelines_made);
    expect(device_at(device) < vulkan.opened && vulkan.pipeline_live[at] && allocator == nullptr);
    vulkan.pipeline_live[at] = false;
}

// Adds a command to a list that is being written, and returns it.
static struct command *command_add(void *commands, char kind)
{
    struct list *const list = commands;

    expect(list->state == LIST_OPEN);
    assert(list->count < COMMANDS);
    struct command *const command = &list->commands[list->count++];

    *command = (struct command){.kind = kind};
    return command;
}

// The kind of the command before the last of a list, or zero.
static char command_before(void *commands)
{
    const struct list *const list = commands;

    return list->count >= 2 ? list->commands[list->count - 2].kind : 0;
}

static void vk_barrier(void *commands, uint32_t from_stages, uint32_t to_stages, uint32_t flags,
                       uint32_t count, const struct card_vulkan_barrier *barriers,
                       uint32_t buffers_count, const void *buffers, uint32_t images_count,
                       const void *images)
{
    note('|');
    command_add(commands, '|');
    // What programs and copies wrote, for programs and copies to read and
    // to write.
    expect(from_stages == 0x1800 && to_stages == 0x1800 && flags == 0 && count == 1 &&
           barriers->type == 46 && barriers->next == nullptr && barriers->from == 0x1040 &&
           barriers->to == 0x1860 && buffers_count == 0 && buffers == nullptr &&
           images_count == 0 && images == nullptr);
}

static void vk_copy(void *commands, void *from, void *to, uint32_t count,
                    const struct card_vulkan_copy *regions)
{
    struct command *const command = command_add(commands, '=');

    note('=');
    command->from = from;
    command->to = to;
    command->region = *regions;
    // A copy is told that what it reads was written, and lies within both
    // buffers, each of which is one that copies may read or write.
    expect(count == 1 && command_before(commands) == '|' && command->from->live &&
           command->to->live && (command->from->usage & 1) != 0 &&
           (command->to->usage & 2) != 0 && regions->bytes != 0 &&
           regions->from <= command->from->bytes &&
           regions->bytes <= command->from->bytes - regions->from &&
           regions->to <= command->to->bytes &&
           regions->bytes <= command->to->bytes - regions->to);
    assert(vulkan.copied_count < COPIED);
    vulkan.copied[vulkan.copied_count++] = (struct copied){from, to, *regions};
}

static void vk_bind(void *commands, uint32_t point, void *pipeline)
{
    struct command *const command = command_add(commands, '#');
    const size_t at = (size_t)((char *)pipeline - pipelines);

    note('#');
    command->pipeline = pipeline;
    expect(point == 1 && command_before(commands) == '|' && at < vulkan.pipelines_made &&
           vulkan.pipeline_live[at]);
}

static void vk_push(void *commands, void *layout, uint32_t stages, uint32_t offset,
                    uint32_t bytes, const void *values)
{
    struct command *const command = command_add(commands, '$');

    note('$');
    expect(layout == &layouts[list_device(commands)] && stages == 32 && offset == 0 &&
           bytes == 128 && command_before(commands) == '#');
    memcpy(command->values, values, sizeof command->values);
}

static void vk_dispatch(void *commands, uint32_t first_x, uint32_t first_y, uint32_t first_z,
                        uint32_t count_x, uint32_t count_y, uint32_t count_z)
{
    struct command *const command = command_add(commands, '*');
    const char before = command_before(commands);

    note('*');
    expect(before == '$' || before == '*');
    command->first[0] = first_x;
    command->first[1] = first_y;
    command->first[2] = first_z;
    command->count[0] = count_x;
    command->count[1] = count_y;
    command->count[2] = count_z;
}

// The functions of the two drivers of the tests, as the back ends call
// them.
static const struct card_cuda cuda_driver = {
    .init = fake_init,
    .device_count = fake_device_count,
    .device = fake_device,
    .device_name = fake_device_name,
    .device_bytes = fake_device_bytes,
    .device_attribute = fake_device_attribute,
    .device_id = fake_device_id,
    .context_create = fake_context_create,
    .context_destroy = fake_context_destroy,
    .context_push = fake_context_push,
    .context_pop = fake_context_pop,
    .context_wait = fake_context_wait,
    .module_load = fake_module_load,
    .module_function = fake_module_function,
    .function_parameters = fake_function_parameters,
    .function_parameter = fake_function_parameter,
    .allocate = fake_allocate,
    .free = fake_free,
    .write = fake_write,
    .read = fake_read,
    .launch = fake_launch,
};

static const struct card_vulkan vulkan_driver = {
    .instance_create = vk_instance_create,
    .devices = vk_devices,
    .device_properties = vk_device_properties,
    .device_properties2 = vk_device_properties2,
    .device_features = vk_device_features,
    .device_families = vk_device_families,
    .device_memory = vk_device_memory,
    .device_create = vk_device_create,
    .device_destroy = vk_device_destroy,
    .device_queue = vk_device_queue,
    .device_wait = vk_device_wait,
    .queue_wait = vk_queue_wait,
    .queue_submit = vk_queue_submit,
    .pool_create = vk_pool_create,
    .pool_destroy = vk_pool_destroy,
    .commands_allocate = vk_commands_allocate,
    .commands_begin = vk_commands_begin,
    .commands_end = vk_commands_end,
    .buffer_create = vk_buffer_create,
    .buffer_destroy = vk_buffer_destroy,
    .buffer_requirements = vk_buffer_requirements,
    .memory_allocate = vk_memory_allocate,
    .memory_free = vk_memory_free,
    .buffer_bind = vk_buffer_bind,
    .buffer_address = vk_buffer_address,
    .memory_map = vk_memory_map,
    .memory_flush = vk_memory_flush,
    .memory_invalidate = vk_memory_invalidate,
    .module_create = vk_module_create,
    .module_destroy = vk_module_destroy,
    .layout_create = vk_layout_create,
    .layout_destroy = vk_layout_destroy,
    .pipeline_create = vk_pipeline_create,
    .pipeline_destroy = vk_pipeline_destroy,
    .bind = vk_bind,
    .push = vk_push,
    .dispatch = vk_dispatch,
    .copy = vk_copy,
    .barrier = vk_barrier,
};

#if defined(__linux__)

// The system of the tests. It has the two libraries that card.c asks for,
// or lacks them, and a library has the functions of its driver under the
// names that CUDA and Vulkan have for them. The names are written out here
// once more, each with the place of its function among those above: a
// function that was asked for under the name of another would be found in
// the wrong place.
struct exported {
    const char *name;
    size_t at;
};

static const struct exported cuda_exported[] = {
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

static const struct exported vulkan_exported[] = {
    {"vkCreateInstance", offsetof(struct card_vulkan, instance_create)},
    {"vkEnumeratePhysicalDevices", offsetof(struct card_vulkan, devices)},
    {"vkGetPhysicalDeviceProperties", offsetof(struct card_vulkan, device_properties)},
    {"vkGetPhysicalDeviceProperties2", offsetof(struct card_vulkan, device_properties2)},
    {"vkGetPhysicalDeviceFeatures2", offsetof(struct card_vulkan, device_features)},
    {"vkGetPhysicalDeviceQueueFamilyProperties", offsetof(struct card_vulkan, device_families)},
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

static struct {
    // Whether the system has each library, and the name of a function that
    // its library lacks, or null.
    bool cuda;
    bool vulkan;
    const char *lacking;
    // A letter for every library that was asked for, in the order of the
    // calls: c for the one of CUDA, v for the loader of Vulkan, and ? for
    // any other. And whether anything was asked as card.c is not to ask.
    char asked[8];
    size_t asked_count;
    bool misused;
} libraries;

static char library_cuda;
static char library_vulkan;

[[maybe_unused]] static void *library_open(const char *name, int flags)
{
    const bool of_cuda = strcmp(name, "libcuda.so.1") == 0;
    const bool of_vulkan = strcmp(name, "libvulkan.so.1") == 0;

    assert(libraries.asked_count + 1 < sizeof libraries.asked);
    libraries.asked[libraries.asked_count++] = of_cuda ? 'c' : of_vulkan ? 'v' : '?';
    // Every function is looked for when the library is opened, and none of
    // them is there for the libraries that are opened after it.
    libraries.misused |= flags != (RTLD_NOW | RTLD_LOCAL);
    if (of_cuda && libraries.cuda) {
        return &library_cuda;
    }
    return of_vulkan && libraries.vulkan ? &library_vulkan : nullptr;
}

[[maybe_unused]] static void *library_function(void *library, const char *name)
{
    const bool of_cuda = library == &library_cuda;
    const struct exported *const exported = of_cuda ? cuda_exported : vulkan_exported;
    const size_t count = of_cuda ? COUNT(cuda_exported) : COUNT(vulkan_exported);
    const void *const driver_functions = of_cuda ? (const void *)&cuda_driver : &vulkan_driver;
    void *address = nullptr;

    if (!of_cuda && library != &library_vulkan) {
        libraries.misused = true;
        return nullptr;
    }
    if (libraries.lacking != nullptr && strcmp(name, libraries.lacking) == 0) {
        return nullptr;
    }
    for (size_t i = 0; i < count; i++) {
        if (strcmp(name, exported[i].name) == 0) {
            // The address of a function, as the system hands it out.
            memcpy(&address, (const unsigned char *)driver_functions + exported[i].at,
                   sizeof address);
        }
    }
    return address;
}

#endif

// A device of the driver that is a card: of version 1.3, with all that a
// card has to have, three families of queues of which the last takes
// programs, and six kinds of memory in two heaps. What is kept from the
// processor's side comes before what is not. The kinds are such as tell
// one flag from another, not such as a card has: the first is read fast
// and not reached by the processor, and of those that it reaches one is
// read fast and the other is not.
static void physical_good(struct physical *of, uint8_t id)
{
    *of = (struct physical){
        .version = 4206592 + 7,
        .maker = 0x8086,
        .type = 2,
        .name = "a card of Vulkan",
        .threads = 1536,
        .along = 2048,
        .step = 64,
        .wide = true,
        .addresses = true,
        .products = true,
        .families = 3,
        .family_flags = {1, 4, 3},
        .family_queues = {1, 1, 4},
        .memory = {
            .types_count = 6,
            .types = {{8, 1}, {1 | 32, 0}, {1, 0}, {2 | 4, 1}, {2 | 8 | 32, 1}, {2 | 8, 1}},
            .heaps_count = 2,
            .heaps = {{UINT64_C(8) << 30, 1}, {UINT64_C(64) << 30, 0}},
        },
        .largest = UINT64_C(1) << 40,
    };
    memset(of->id, id, sizeof of->id);
}

// The two drivers as they are when they have just been loaded, in place of
// any others, with two cards of each kind. What a test is to see as given
// is first set to what no call gives.
static void start(void)
{
    memset(&driver, 0, sizeof driver);
    memset(&vulkan, 0, sizeof vulkan);
    driver.parameter_bytes = sizeof(uint64_t);
    driver.address = 0x7000;
    driver.started = 77;
    driver.made_flags = 77;
    driver.options = 77;
    driver.shared = 77;
    driver.stream = &driver;
    driver.extra = &driver.stream;
    card_cuda = cuda_driver;
    card_vulkan = vulkan_driver;
    vulkan.allowed = UINT32_MAX;
    vulkan.rounding = 256;
    vulkan.physicals_count = 2;
    physical_good(&vulkan.physicals[0], 0xa1);
    physical_good(&vulkan.physicals[1], 0xa2);
    memset(staged, 0x5c, sizeof staged);
    card_list.devices[0] = (struct card_device){.kind = CARD_PTX, .number = 21};
    card_list.devices[1] = (struct card_device){.kind = CARD_PTX, .number = 22};
    memset(card_list.devices[0].id, 21, sizeof card_list.devices[0].id);
    memset(card_list.devices[1].id, 22, sizeof card_list.devices[1].id);
    card_list.devices[2] = (struct card_device){
        .kind = CARD_SPIRV,
        .physical = &vulkan.physicals[0],
        .family = 2,
    };
    card_list.devices[3] = (struct card_device){
        .kind = CARD_SPIRV,
        .physical = &vulkan.physicals[1],
        .family = 2,
    };
    card_list.count = 4;
}

// Makes a call fail.
static void fail(char letter, size_t before, int answer)
{
    for (size_t i = 0; i < COUNT(driver.failing); i++) {
        if (driver.failing[i].letter == 0) {
            driver.failing[i] = (struct failing){letter, before, answer};
            return;
        }
    }
    assert(false);
}

// Forgets the calls since the last look.
static void forget(void)
{
    memset(driver.log, 0, sizeof driver.log);
    driver.logged = 0;
    driver.used = nullptr;
}

// Whether the calls since the last look were these, each within the
// context that is expected where it needs one, each given what it is to be
// given, and no context is left current.
static bool logged(const char *calls, const void *context)
{
    const bool same = strcmp(driver.log, calls) == 0 && driver.used == context &&
                      driver.current == nullptr && !driver.misplaced;

    if (strcmp(driver.log, calls) != 0) {
        printf("the calls were %s and not %s\n", driver.log, calls);
    }
    forget();
    return same;
}

// After a call that the driver refused to end a context being current
// with: the context is current still, and these tests go on without it.
static void still_current(const void *context)
{
    CHECK(driver.current == context);
    driver.current = nullptr;
}

// A card of the PTX kind, opened.
static void open_card(struct card *card, size_t index)
{
    CHECK(card_open(card, index));
    CHECK(logged("sbc)", nullptr));
}

// What a card of the SPIR-V kind asks when it is opened, and when it is
// closed with nothing on it.
#define OPENS "QMDUOC[RTMAKH"
#define CLOSES "WrZ]oX"

// A card of the SPIR-V kind, opened.
static void open_built(struct card *card, size_t index)
{
    CHECK(card_open(card, index));
    CHECK(logged(OPENS, nullptr));
}

// Whether the driver of the SPIR-V kind has nothing left of what it made.
static bool nothing_left(void)
{
    bool nothing = vulkan.devices_live == 0 && vulkan.pools_live == 0 &&
                   vulkan.layouts_live == 0 && vulkan.modules_live == 0 &&
                   vulkan.mapped == nullptr;

    for (size_t i = 0; i < BUFFERS; i++) {
        nothing &= !vulkan.buffers[i].live && !vulkan.memories[i].live;
    }
    for (size_t i = 0; i < PIPELINES; i++) {
        nothing &= !vulkan.pipeline_live[i];
    }
    return nothing;
}

// The programs of the tests. In PTX a program is a text, of which the
// driver of the tests reads nothing. Its function describes an entry, and
// notes what it is asked for.
static struct {
    size_t count;
    const char *entry;
    size_t threads;
} built;

// The operations on two numbers, and the comparisons.
static const enum card_op of_numbers[] = {
    CARD_OP_I_ADD,
    CARD_OP_I_SUB,
    CARD_OP_I_MUL,
    CARD_OP_U_DIV,
    CARD_OP_U_MOD,
    CARD_OP_SHIFT_RIGHT_LOGICAL,
    CARD_OP_SHIFT_RIGHT_ARITHMETIC,
    CARD_OP_SHIFT_LEFT_LOGICAL,
    CARD_OP_BITWISE_OR,
    CARD_OP_BITWISE_XOR,
    CARD_OP_BITWISE_AND,
};
static const enum card_op compared[] = {
    CARD_OP_I_EQUAL,
    CARD_OP_I_NOT_EQUAL,
    CARD_OP_U_GREATER_THAN,
    CARD_OP_U_LESS_THAN,
    CARD_OP_S_GREATER_THAN,
    CARD_OP_S_LESS_THAN,
};
// And those that join two values that are true or false.
static const enum card_op joined[] = {
    CARD_OP_LOGICAL_OR,
    CARD_OP_LOGICAL_AND,
    CARD_OP_LOGICAL_NOT_EQUAL,
};

// An entry with every kind of step that an entry is described by.
static void build_every(struct card_code *code)
{
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t in = card_code_parameter(code, 3);
    const uint32_t thread = card_code_thread(code);
    const uint32_t block = card_code_block(code);
    // A number is declared once for each type that it is asked for in.
    const uint32_t five = card_code_number(code, CARD_WORD, 5);
    const uint32_t five_wide = card_code_number(code, CARD_WIDE, 5);
    const uint32_t again = card_code_number(code, CARD_WORD, 5);
    const uint32_t large = card_code_number(code, CARD_WIDE, UINT64_C(0x123456789abcdef0));
    const uint32_t low = card_code_number(code, CARD_WIDE, UINT64_C(0x9abcdef0));
    const uint32_t most = card_code_number(code, CARD_WORD, UINT32_MAX);
    const uint32_t first = card_code_shared(code, 3);
    const uint32_t second = card_code_shared(code, CARD_SHARED / 4 - 3);
    const uint32_t truth = card_code_variable(code, CARD_BOOL);
    const uint32_t word = card_code_variable(code, CARD_WORD);
    const uint32_t wide = card_code_variable(code, CARD_WIDE);
    const uint32_t less = card_code_do(code, CARD_OP_U_LESS_THAN, CARD_BOOL,
                                       (const uint32_t[]){thread, five}, 2);
    const uint32_t more = card_code_do(code, CARD_OP_LOGICAL_NOT, CARD_BOOL, &less, 1);
    const uint32_t chosen = card_code_do(code, CARD_OP_SELECT, CARD_WORD,
                                         (const uint32_t[]){more, block, most}, 3);
    // The operations on two words, each on what the one before made, then
    // the comparisons of that with another word, joined in turn by the
    // operations on what is true or false, and the two ways to widen it.
    uint32_t made = thread;
    uint32_t either = less;

    for (size_t i = 0; i < COUNT(of_numbers); i++) {
        made = card_code_do(code, of_numbers[i], CARD_WORD, (const uint32_t[]){made, five}, 2);
    }
    for (size_t i = 0; i < COUNT(compared); i++) {
        const uint32_t one = card_code_do(code, compared[i], CARD_BOOL,
                                          (const uint32_t[]){made, block}, 2);

        either = card_code_do(code, joined[i % COUNT(joined)], CARD_BOOL,
                              (const uint32_t[]){either, one}, 2);
    }
    const uint32_t wider = card_code_do(code, CARD_OP_U_CONVERT, CARD_WIDE, &made, 1);
    const uint32_t signed_wider = card_code_do(code, CARD_OP_S_CONVERT, CARD_WIDE, &made, 1);

    CHECK(again == five && five_wide != five && large != low);
    card_code_set(code, truth, more);
    card_code_set(code, word, card_code_dot(code, chosen, card_code_top(code, again)));
    card_code_set(code, wide, card_code_load(code, CARD_WIDE, in, five));
    card_code_shared_store(code, first, thread, card_code_load(code, CARD_WORD, in, five_wide));
    card_code_barrier(code);
    card_code_loop(code);
    card_code_while(code, card_code_get(code, CARD_BOOL, truth));
    card_code_if(code, less);
    card_code_loop(code);
    card_code_while(code, more);
    card_code_shared_store(code, second, five, card_code_shared_load(code, first, thread));
    card_code_end(code);
    card_code_end(code);
    card_code_set(code, truth, less);
    card_code_end(code);
    // A condition where a loop was, and a loop where that condition was.
    card_code_if(code, either);
    card_code_set(code, wide, wider);
    card_code_end(code);
    card_code_loop(code);
    card_code_while(code, card_code_get(code, CARD_BOOL, truth));
    card_code_set(code, wide, signed_wider);
    card_code_set(code, truth, less);
    card_code_end(code);
    card_code_store(code, CARD_WORD, out, thread, card_code_get(code, CARD_WORD, word));
    card_code_store(code, CARD_WIDE, out, large,
                    card_code_do(code, CARD_OP_I_ADD, CARD_WIDE,
                                 (const uint32_t[]){card_code_get(code, CARD_WIDE, wide), low},
                                 2));
}

// An entry with the forms that `every` has not, each of which is another
// text in PTX: the operations and the comparisons on wide numbers, a wide
// number made narrower in the two ways, a choice between two values that
// are true or false and one between two wide numbers, shifts by a wide
// number of bits, numbers with their highest bit set, and a shared word
// at an index that is a wide number.
static void build_forms(struct card_code *code)
{
    static const enum card_op shifts[] = {
        CARD_OP_SHIFT_RIGHT_LOGICAL,
        CARD_OP_SHIFT_RIGHT_ARITHMETIC,
        CARD_OP_SHIFT_LEFT_LOGICAL,
    };
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t x = card_code_parameter(code, 1);
    const uint32_t three = card_code_number(code, CARD_WIDE, 3);
    const uint32_t top = card_code_number(code, CARD_WIDE, UINT64_C(0x8000000000000001));
    const uint32_t all = card_code_number(code, CARD_WIDE, UINT64_MAX);
    const uint32_t none = card_code_number(code, CARD_WIDE, 0);
    const uint32_t top_word = card_code_number(code, CARD_WORD, 0x80000001);
    const uint32_t shared = card_code_shared(code, 8);
    uint32_t made = x;

    // The operations are asked for here as spirv.h has them for one value,
    // for two and for three.
    for (size_t i = 0; i < COUNT(of_numbers); i++) {
        made = card_code_two(code, of_numbers[i], CARD_WIDE, made, three);
    }
    const uint32_t narrow = card_code_one(code, CARD_OP_U_CONVERT, CARD_WORD, made);
    const uint32_t narrow_signed = card_code_one(code, CARD_OP_S_CONVERT, CARD_WORD, made);
    const uint32_t less = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, narrow, top_word);
    uint32_t either = card_code_one(code, CARD_OP_LOGICAL_NOT, CARD_BOOL, less);

    for (size_t i = 0; i < COUNT(compared); i++) {
        const uint32_t one = card_code_two(code, compared[i], CARD_BOOL, made,
                                           i % 2 == 0 ? top : all);

        either = card_code_three(code, CARD_OP_SELECT, CARD_BOOL, one, either, less);
    }
    uint32_t shifted = card_code_three(code, CARD_OP_SELECT, CARD_WIDE, either, made, none);
    uint32_t shifted_word = narrow;

    for (size_t i = 0; i < COUNT(shifts); i++) {
        shifted = card_code_two(code, shifts[i], CARD_WIDE, shifted, three);
        shifted_word = card_code_two(code, shifts[i], CARD_WORD, shifted_word, three);
    }
    card_code_shared_store(code, shared, three, shifted_word);
    const uint32_t back = card_code_shared_load(code, shared, three);

    card_code_store(code, CARD_WORD, out, none,
                    card_code_two(code, CARD_OP_I_ADD, CARD_WORD, back, narrow_signed));
    card_code_store(code, CARD_WIDE, out, three, shifted);
}

// A loop with a condition in it, of which what card_backend.h says about
// the steps of an entry is to be seen: where each lies, and what it takes.
// Its first step is a number.
static void build_nested(struct card_code *code)
{
    const uint32_t three = card_code_number(code, CARD_WORD, 3);
    const uint32_t variable = card_code_variable(code, CARD_WORD);

    card_code_set(code, variable, three);
    card_code_loop(code);
    const uint32_t held = card_code_get(code, CARD_WORD, variable);
    const uint32_t less = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, held, three);

    card_code_while(code, less);
    card_code_if(code, less);
    // A number is that of the whole entry, wherever it is first asked
    // for; shared words lie where they are declared, and are known
    // everywhere all the same.
    const uint32_t wide = card_code_number(code, CARD_WIDE, (UINT64_C(256) << 32) + 1);
    const uint32_t shared = card_code_shared(code, 5);

    card_code_shared_store(code, shared, held, three);
    card_code_end(code);
    card_code_barrier(code);
    card_code_end(code);
    // A number that was declared is the same number again, and no step.
    CHECK(card_code_number(code, CARD_WORD, 3) == three);
    CHECK(card_code_number(code, CARD_WIDE, (UINT64_C(256) << 32) + 1) == wide);
}

// As many loops and conditions within each other as may be open at a
// time, a loop and a condition in turn: every loop counts a variable up to
// a number of its own, and the innermost condition stores what the
// variable holds.
static void build_deep(struct card_code *code)
{
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t thread = card_code_thread(code);
    const uint32_t one = card_code_number(code, CARD_WORD, 1);
    const uint32_t count = card_code_variable(code, CARD_WORD);

    card_code_set(code, count, thread);
    for (size_t level = 0; level < CARD_CODE_NEST; level++) {
        if (level % 2 == 0) {
            card_code_loop(code);
        }
        const uint32_t held = card_code_get(code, CARD_WORD, count);
        const uint32_t most = card_code_number(code, CARD_WORD, 16 + level);
        const uint32_t less = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, held, most);

        if (level % 2 == 0) {
            card_code_while(code, less);
            card_code_set(code, count, card_code_two(code, CARD_OP_I_ADD, CARD_WORD, held, one));
        } else {
            card_code_if(code, less);
        }
    }
    card_code_store(code, CARD_WORD, out, thread, card_code_get(code, CARD_WORD, count));
    for (size_t level = 0; level < CARD_CODE_NEST; level++) {
        card_code_end(code);
    }
}

// The words of the tables of the tests: three, and 256 that are made here.
static const uint32_t table_three[3] = {0x80000001, 5, 0xffffffff};

static uint32_t table_word(uint32_t at)
{
    return 0x9e3779b9 * (at + 1);
}

// Tables: one of three words, one of 256 and one of a single word that
// nothing loads. A word of the second is loaded at an index that is a
// word, and one of the first at an index that is a wide number.
static void build_tables(struct card_code *code)
{
    uint32_t many[256];
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t thread = card_code_thread(code);

    for (uint32_t i = 0; i < COUNT(many); i++) {
        many[i] = table_word(i);
    }
    const uint32_t small = card_code_table(code, table_three, COUNT(table_three));
    const uint32_t large = card_code_table(code, many, COUNT(many));

    card_code_table(code, table_three + 1, 1);
    // The words of a table are those that it was declared with, whatever
    // becomes of the array that they were given in.
    memset(many, 0, sizeof many);
    const uint32_t low = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, thread,
                                       card_code_number(code, CARD_WORD, 255));
    const uint32_t a = card_code_table_load(code, large, low);
    const uint32_t b = card_code_table_load(code, small, card_code_number(code, CARD_WIDE, 2));

    card_code_store(code, CARD_WORD, out, thread,
                    card_code_two(code, CARD_OP_BITWISE_XOR, CARD_WORD, a, b));
}

// The largest entries: as many steps as an entry has, of the kind that a
// part of what a back end writes has the least room for.
static void build_most(struct card_code *code, const char *entry)
{
    if (strcmp(entry, "loads") == 0) {
        // Numbers of the memory of the card at an index that is a word:
        // the most words of a function in SPIR-V.
        const uint32_t from = card_code_parameter(code, 0);
        const uint32_t thread = card_code_thread(code);

        while (code->count < CARD_CODE_STEPS) {
            card_code_load(code, CARD_WIDE, from, thread);
        }
    } else if (strcmp(entry, "variables") == 0) {
        while (code->count < CARD_CODE_STEPS) {
            card_code_variable(code, (enum card_type)(code->count % 3));
        }
    } else if (strcmp(entry, "shared") == 0) {
        // Words that are shared, one at a time, as many as a block
        // shares, then tables of a word each, as many as an entry has
        // words of tables, and then wide numbers: the most variables that
        // a module in SPIR-V declares outside its function.
        for (size_t i = 0; i < CARD_SHARED / 4; i++) {
            card_code_shared(code, 1);
        }
        for (uint32_t i = 0; i < CARD_TABLES; i++) {
            const uint32_t word = (UINT32_C(1) << 20) + i;

            card_code_table(code, &word, 1);
        }
        for (uint64_t i = 0; code->count < CARD_CODE_STEPS; i++) {
            card_code_number(code, CARD_WIDE, (UINT64_C(1) << 40) + i);
        }
    } else if (strcmp(entry, "table") == 0) {
        // One table of as many words as the tables of an entry have: the
        // longest instruction of a module, and the longest line of a text.
        static uint32_t words[CARD_TABLES];

        for (uint32_t i = 0; i < CARD_TABLES; i++) {
            words[i] = (UINT32_C(1) << 30) + i;
        }
        card_code_table(code, words, CARD_TABLES);
    } else {
        // Choices between two values that are true or false: the most
        // bytes of a text in PTX.
        const uint32_t thread = card_code_thread(code);
        const uint32_t zero = card_code_number(code, CARD_WORD, 0);
        const uint32_t other = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, thread, zero);
        uint32_t truth = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, thread, zero);

        assert(strcmp(entry, "choices") == 0);
        while (code->count < CARD_CODE_STEPS) {
            truth = card_code_three(code, CARD_OP_SELECT, CARD_BOOL, truth, other, truth);
        }
    }
}

static void build(struct card_code *code, const char *entry, size_t threads)
{
    built.count++;
    built.entry = entry;
    built.threads = threads;
    if (strcmp(entry, "every") == 0) {
        build_every(code);
    } else if (strcmp(entry, "forms") == 0) {
        build_forms(code);
    } else if (strcmp(entry, "nested") == 0) {
        build_nested(code);
    } else if (strcmp(entry, "deep") == 0) {
        build_deep(code);
    } else if (strcmp(entry, "tables") == 0) {
        build_tables(code);
    } else if (strcmp(entry, "three") == 0) {
        // Each parameter by itself: the order in which a compiler
        // computes what a call is given is its own. And neither the first
        // of them first nor the last of them last: an entry has as many
        // as the highest that it reads, in whatever order.
        const uint32_t index = card_code_parameter(code, 1);
        const uint32_t value = card_code_parameter(code, 2);
        const uint32_t to = card_code_parameter(code, 0);

        card_code_store(code, CARD_WIDE, to, index, value);
    } else if (strcmp(entry, "sixteen") == 0) {
        card_code_parameter(code, CARD_PARAMETERS - 1);
    } else if (strcmp(entry, "loads") == 0 || strcmp(entry, "variables") == 0 ||
               strcmp(entry, "shared") == 0 || strcmp(entry, "table") == 0 ||
               strcmp(entry, "choices") == 0) {
        build_most(code, entry);
    }
}

static const char text[] = "a program";
static const struct card_program program = {.ptx = text, .build = build};
// The same text and the same function in another program, and a third
// program.
static const struct card_program other = {.ptx = text, .build = build};
static const struct card_program third = {.ptx = "a third program", .build = build};

// What the two back ends write of an entry of a program, for blocks of so
// many threads: the module in SPIR-V, and the text in PTX. Each returns
// how much it is.
static size_t spirv_of(const struct card_program *of, const char *entry, size_t threads,
                       uint32_t *words)
{
    const size_t count = card_spirv(words, card_code_take(of, entry, threads));

    card_code_give();
    return count;
}

static size_t ptx_of(const struct card_program *of, const char *entry, size_t threads,
                     char *written)
{
    const size_t bytes = card_ptx(written, card_code_take(of, entry, threads));

    card_code_give();
    return bytes;
}

// The digest of the words of a module, each as four bytes, the lowest
// first.
static void check_module(const uint32_t *words, size_t count, const char *hex)
{
    struct keccak sponge;
    uint8_t digest[DIGEST_LEN];
    uint8_t expected[DIGEST_LEN];

    shake256_init(&sponge);
    for (size_t i = 0; i < count; i++) {
        uint8_t bytes[4];

        store32_le(bytes, words[i]);
        keccak_absorb(&sponge, bytes, sizeof bytes);
    }
    keccak_squeeze(&sponge, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, hex) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// The digest of a text.
static void digest_of(uint8_t *digest, const char *bytes, size_t count)
{
    shake256(digest, DIGEST_LEN, (const uint8_t *)bytes, count);
}

// The module of an entry that does nothing, in blocks of seven threads.
// Khronos' validator takes it as one for Vulkan 1.3, and its disassembler
// reads it as what vulkan/spirv.c says an entry declares.
static const uint32_t module_none[] = {
    0x07230203, 0x00010600, 0x00000000, 0x0000001d, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000b, 0x00020011, 0x000014e3, 0x00020011, 0x00001783, 0x00020011, 0x00001782, 0x0006000b,
    0x0000001a, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x000014e4, 0x00000001,
    0x0008000f, 0x00000005, 0x0000001b, 0x6e69616d, 0x00000000, 0x00000008, 0x00000009, 0x0000000c,
    0x00060010, 0x0000001b, 0x00000011, 0x00000007, 0x00000001, 0x00000001, 0x00040047, 0x00000008,
    0x0000000b, 0x0000001b, 0x00040047, 0x00000009, 0x0000000b, 0x0000001a, 0x00030047, 0x0000000a,
    0x00000002, 0x00050048, 0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000a,
    0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000000a, 0x00000002, 0x00000023, 0x00000010,
    0x00050048, 0x0000000a, 0x00000003, 0x00000023, 0x00000018, 0x00050048, 0x0000000a, 0x00000004,
    0x00000023, 0x00000020, 0x00050048, 0x0000000a, 0x00000005, 0x00000023, 0x00000028, 0x00050048,
    0x0000000a, 0x00000006, 0x00000023, 0x00000030, 0x00050048, 0x0000000a, 0x00000007, 0x00000023,
    0x00000038, 0x00050048, 0x0000000a, 0x00000008, 0x00000023, 0x00000040, 0x00050048, 0x0000000a,
    0x00000009, 0x00000023, 0x00000048, 0x00050048, 0x0000000a, 0x0000000a, 0x00000023, 0x00000050,
    0x00050048, 0x0000000a, 0x0000000b, 0x00000023, 0x00000058, 0x00050048, 0x0000000a, 0x0000000c,
    0x00000023, 0x00000060, 0x00050048, 0x0000000a, 0x0000000d, 0x00000023, 0x00000068, 0x00050048,
    0x0000000a, 0x0000000e, 0x00000023, 0x00000070, 0x00050048, 0x0000000a, 0x0000000f, 0x00000023,
    0x00000078, 0x00040047, 0x0000000e, 0x00000006, 0x00000004, 0x00030047, 0x0000000f, 0x00000002,
    0x00050048, 0x0000000f, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000012, 0x00000006,
    0x00000008, 0x00030047, 0x00000013, 0x00000002, 0x00050048, 0x00000013, 0x00000000, 0x00000023,
    0x00000000, 0x00020013, 0x00000001, 0x00020014, 0x00000002, 0x00040015, 0x00000003, 0x00000020,
    0x00000000, 0x00040015, 0x00000004, 0x00000040, 0x00000000, 0x00030021, 0x00000005, 0x00000001,
    0x00040017, 0x00000006, 0x00000003, 0x00000003, 0x00040020, 0x00000007, 0x00000001, 0x00000006,
    0x0004003b, 0x00000007, 0x00000008, 0x00000001, 0x0004003b, 0x00000007, 0x00000009, 0x00000001,
    0x0012001e, 0x0000000a, 0x00000004, 0x00000004, 0x00000004, 0x00000004, 0x00000004, 0x00000004,
    0x00000004, 0x00000004, 0x00000004, 0x00000004, 0x00000004, 0x00000004, 0x00000004, 0x00000004,
    0x00000004, 0x00000004, 0x00040020, 0x0000000b, 0x00000009, 0x0000000a, 0x0004003b, 0x0000000b,
    0x0000000c, 0x00000009, 0x00040020, 0x0000000d, 0x00000009, 0x00000004, 0x0003001d, 0x0000000e,
    0x00000003, 0x0003001e, 0x0000000f, 0x0000000e, 0x00040020, 0x00000010, 0x000014e5, 0x0000000f,
    0x00040020, 0x00000011, 0x000014e5, 0x00000003, 0x0003001d, 0x00000012, 0x00000004, 0x0003001e,
    0x00000013, 0x00000012, 0x00040020, 0x00000014, 0x000014e5, 0x00000013, 0x00040020, 0x00000015,
    0x000014e5, 0x00000004, 0x00040020, 0x00000016, 0x00000004, 0x00000003, 0x00040020, 0x00000017,
    0x00000007, 0x00000002, 0x00040020, 0x00000018, 0x00000007, 0x00000003, 0x00040020, 0x00000019,
    0x00000007, 0x00000004, 0x00050036, 0x00000001, 0x0000001b, 0x00000000, 0x00000005, 0x000200f8,
    0x0000001c, 0x000100fd, 0x00010038,
};

// The modules of other entries were taken by the same validator, and what
// they are made of runs on the cards in card_tests.c. Here they are known
// by their digests: an instruction that changes is to be seen.
static const struct {
    const char *entry;
    size_t threads;
    size_t count;
    const char *digest;
} spirv_entries[] = {
    {"three", 1024, 336, "95bc644edb3c3e21a83a9313530544b8a8532828aa139e1dfbec36ce7f3088ab"},
    {"sixteen", 1, 280, "2aa97521c24ab66cf85ba6dc760e2163c5f2563f33b8c027f55b7c7ac85bdbd8"},
    {"every", 96, 852, "ba1ddfb6e05b9c1b18c71f212e976af8756cbe7b4f157c8ef3d5085a53ca9728"},
    {"forms", 64, 590, "9836cb2dd2803f620a445ef046458a0f5d99a70564de4ef20d815964f0c18b98"},
    {"nested", 8, 368, "f0c6301771448cf5f9199a1d0ee947a131555c029ea25eaa0e78f5b3f56cfd31"},
    {"deep", 1, 630, "edd66160f09605fa61e6c4535c7f3b2a28c49be7de14ac7e7607d79990c2958a"},
    {"tables", 64, 1723, "9e7d1b2dd0247807cf2143489ed992da58c586db144ded2d58361f1795deb095"},
};

// The words of a text in a module: as many as hold its bytes and a zero
// after them, and no word behind those is written.
static void test_text(void)
{
    static const struct {
        const char *text;
        size_t count;
        uint32_t words[3];
    } cases[] = {
        {"", 1, {0}},
        {"a", 1, {0x61}},
        {"abc", 1, {0x00636261}},
        {"abcd", 2, {0x64636261, 0}},
        {"abcdefg", 2, {0x64636261, 0x00676665}},
        {"abcdefgh", 3, {0x64636261, 0x68676665, 0}},
    };

    for (size_t c = 0; c < COUNT(cases); c++) {
        uint32_t words[4] = {0x5c5c5c5c, 0x5c5c5c5c, 0x5c5c5c5c, 0x5c5c5c5c};

        CHECK(card_spirv_text(words, cases[c].text) == cases[c].count);
        for (size_t i = 0; i < COUNT(words); i++) {
            CHECK(words[i] == (i < cases[c].count ? cases[c].words[i] : 0x5c5c5c5c));
        }
    }
}

// An entry as its program described it: the steps that card_backend.h
// names, each with what it takes, in the order of the calls, and what the
// entry was asked for.
static void test_described(void)
{
    // The kind of a step, its type, its operation, how many values it
    // takes, the step that it lies in, and the values.
    static const struct card_code_step three[] = {
        {CARD_CODE_PARAMETER, CARD_WIDE, 0, 1, 0, {1}},
        {CARD_CODE_PARAMETER, CARD_WIDE, 0, 1, 0, {2}},
        {CARD_CODE_PARAMETER, CARD_WIDE, 0, 1, 0, {0}},
        {CARD_CODE_STORE, CARD_WIDE, 0, 3, 0, {3, 1, 2}},
    };
    static const struct card_code_step nested[] = {
        {CARD_CODE_NUMBER, CARD_WORD, 0, 2, 0, {3, 0}},
        {CARD_CODE_VARIABLE, CARD_WORD, 0, 0, 0, {0}},
        {CARD_CODE_SET, CARD_WORD, 0, 2, 0, {2, 1}},
        {CARD_CODE_LOOP, CARD_BOOL, 0, 0, 0, {0}},
        {CARD_CODE_GET, CARD_WORD, 0, 1, 4, {2}},
        {CARD_CODE_DO, CARD_BOOL, CARD_OP_U_LESS_THAN, 2, 4, {5, 1}},
        {CARD_CODE_WHILE, CARD_BOOL, 0, 2, 4, {6, 4}},
        {CARD_CODE_IF, CARD_BOOL, 0, 1, 4, {6}},
        {CARD_CODE_NUMBER, CARD_WIDE, 0, 2, 0, {1, 256}},
        {CARD_CODE_SHARED, CARD_WORD, 0, 1, 8, {5}},
        {CARD_CODE_SHARED_STORE, CARD_WORD, 0, 3, 8, {10, 5, 1}},
        {CARD_CODE_END, CARD_BOOL, 0, 1, 4, {8}},
        {CARD_CODE_BARRIER, CARD_BOOL, 0, 0, 4, {0}},
        {CARD_CODE_END, CARD_BOOL, 0, 1, 0, {4}},
    };
    static const struct card_code_step tables[] = {
        {CARD_CODE_PARAMETER, CARD_WIDE, 0, 1, 0, {0}},
        {CARD_CODE_THREAD, CARD_WORD, 0, 0, 0, {0}},
        {CARD_CODE_TABLE, CARD_WORD, 0, 2, 0, {0, 3}},
        {CARD_CODE_TABLE, CARD_WORD, 0, 2, 0, {3, 256}},
        {CARD_CODE_TABLE, CARD_WORD, 0, 2, 0, {259, 1}},
        {CARD_CODE_NUMBER, CARD_WORD, 0, 2, 0, {255, 0}},
        {CARD_CODE_DO, CARD_WORD, CARD_OP_BITWISE_AND, 2, 0, {2, 6}},
        {CARD_CODE_TABLE_LOAD, CARD_WORD, 0, 2, 0, {4, 7}},
        {CARD_CODE_NUMBER, CARD_WIDE, 0, 2, 0, {2, 0}},
        {CARD_CODE_TABLE_LOAD, CARD_WORD, 0, 2, 0, {3, 9}},
        {CARD_CODE_DO, CARD_WORD, CARD_OP_BITWISE_XOR, 2, 0, {8, 10}},
        {CARD_CODE_STORE, CARD_WORD, 0, 3, 0, {1, 2, 11}},
    };
    static const struct {
        const char *entry;
        size_t threads;
        const struct card_code_step *steps;
        size_t count;
        size_t parameters;
        size_t shared;
        size_t tables;
    } cases[] = {
        {"none", 7, nullptr, 0, 0, 0, 0},
        {"three", 1024, three, COUNT(three), 3, 0, 0},
        {"nested", 1, nested, COUNT(nested), 0, 5, 0},
        {"tables", 64, tables, COUNT(tables), 1, 0, 260},
        {"sixteen", 96, nullptr, 1, CARD_PARAMETERS, 0, 0},
    };

    for (size_t c = 0; c < COUNT(cases); c++) {
        // An entry begins from whatever the one before left.
        memset(&card_code_described, 0xa5, sizeof card_code_described);
        built.count = 0;
        const struct card_code *const code =
            card_code_take(&program, cases[c].entry, cases[c].threads);
        bool same = true;

        CHECK(code == &card_code_described && built.count == 1 &&
              built.entry == cases[c].entry && built.threads == cases[c].threads);
        CHECK(code->entry == cases[c].entry && code->threads == cases[c].threads);
        CHECK(code->count == cases[c].count && code->parameters == cases[c].parameters &&
              code->shared == cases[c].shared && code->nested == 0);
        CHECK(code->tables_count == cases[c].tables);
        // The words of the tables, one table after another, as they were
        // when each was declared.
        for (size_t i = 0; i < cases[c].tables; i++) {
            same &= code->tables[i] ==
                    (i < 3 ? table_three[i] : i < 259 ? table_word((uint32_t)i - 3) : 5);
        }
        for (size_t i = 0; i < cases[c].count && cases[c].steps != nullptr; i++) {
            const struct card_code_step *const step = &code->steps[i];
            const struct card_code_step *const right = &cases[c].steps[i];

            same &= step->kind == right->kind && step->type == right->type &&
                    step->op == right->op && step->count == right->count &&
                    step->within == right->within;
            for (size_t v = 0; v < right->count; v++) {
                same &= step->values[v] == right->values[v];
            }
        }
        CHECK(same);
        card_code_give();
    }
}

// The entries in SPIR-V, word for word.
static void test_spirv(void)
{
    enum : size_t { BEHIND = 64 };
    static uint32_t words[CARD_SPIRV_WORDS + BEHIND];
    bool untouched = true;

    // A module begins from whatever the one before left.
    memset(&card_spirv_written, 0xa5, sizeof card_spirv_written);
    memset(words, 0x5c, sizeof words);
    const size_t none = spirv_of(&program, "none", 7, words);

    CHECK(none == COUNT(module_none));
    for (size_t i = 0; i < none && i < COUNT(module_none); i++) {
        if (words[i] != module_none[i]) {
            printf("word %zu of the module is %#x and not %#x\n", i, words[i], module_none[i]);
            CHECK(false);
            break;
        }
    }
    // The words that say what the module is, and the number above all
    // that it gives out; and no word behind the module is written.
    CHECK(words[0] == 0x07230203 && words[1] == 0x00010600 && words[2] == 0 &&
          words[3] == card_spirv_written.next && words[4] == 0);
    for (size_t i = none; i < COUNT(words); i++) {
        untouched &= words[i] == 0x5c5c5c5c;
    }
    CHECK(untouched);

    for (size_t round = 0; round < 2; round++) {
        for (size_t m = 0; m < COUNT(spirv_entries); m++) {
            const size_t count = spirv_of(&program, spirv_entries[m].entry,
                                          spirv_entries[m].threads, words);

            // An entry that is described again is the same words.
            CHECK(count == spirv_entries[m].count);
            check_module(words, count, spirv_entries[m].digest);
        }
    }
}

// The largest entries, for which the parts of a module and a text have
// just the room, or more: as many words and bytes as the steps come to,
// and nothing written behind them.
static void test_most(void)
{
    enum : size_t { BEHIND = 64 };
    static const struct {
        const char *entry;
        size_t count;
        const char *module;
        size_t bytes;
        const char *text;
    } most[] = {
        {"loads", 245994, "13bc306c69be755bf548965421f827e6d1bf59f48d7edc1cfe14b033c82baf2d",
         637979, "82c55eeabb3769d96262a1ee3be39caecb4115f37a33047c460cafda99255c16"},
        {"variables", 33035, "cc43d44ed35c7db83f94c2349ce602aa3ee9e98a30fe0bd995e43f4272d5811a",
         205, "e01f8b343fa268a8700e3fb06aab4284bd370d8651860d35bb67f38473d2e135"},
        {"shared", 91407, "e2447cc4484afa3dab2632f0733ceb34aced17e0af375b47c1effe54a958e0fa",
         271479, "189e33fd2ad2b35129b6ff8196740f53c63f34542c35ab8ecd023f2922f8e5ae"},
        {"table", 5408, "04932f8a891b35997e238c544f460ceb269ddcec2f27b85129f4637e7dbaa58c",
         12515, "40e79edf2ee8177c6e9b1438748c4768555db3d7ae46ddd3ee67c670ecc9da44"},
        {"choices", 49418, "06895beaafb2deac3e1be93a438e279eba5feac4a8cb0ab0637ba28aa3523918",
         831083, "b683ca08c7e2c76122aa2c1a52306f1526f90dcae3761b5aa4dff90498110a01"},
    };
    static uint32_t words[CARD_SPIRV_WORDS + BEHIND];
    static char written[CARD_PTX_BYTES + BEHIND];
    // The words of the module of an entry that does nothing, of which 105
    // are types and two are the function.
    const size_t none = COUNT(module_none);
    size_t count;
    size_t bytes;

    static_assert(CARD_CODE_STEPS == 8192 && CARD_SHARED / 4 == 4096);
    memset(words, 0x5c, sizeof words);
    // A parameter and the place of a thread, nine words each; the number
    // zero, which is that of the parameter and the index of every chain,
    // four words, and the number eight for the bytes of a wide one, five;
    // and then 30 words for every load.
    count = spirv_of(&program, "loads", 1, words);
    CHECK(card_code_described.count == CARD_CODE_STEPS);
    CHECK(count == none + 9 + 9 + 4 + 5 + 30 * (CARD_CODE_STEPS - 2));
    CHECK(card_spirv_written.count == 30 * CARD_CODE_STEPS - 42 + 2 &&
          card_spirv_written.count <= CARD_SPIRV_FUNCTION);
    CHECK(words[count] == 0x5c5c5c5c && count <= CARD_SPIRV_WORDS);
    // Four words for every variable.
    memset(words, 0x5c, sizeof words);
    count = spirv_of(&program, "variables", 1, words);
    CHECK(count == none + 4 * CARD_CODE_STEPS);
    CHECK(card_spirv_written.variables_count == CARD_SPIRV_VARIABLES);
    CHECK(words[count] == 0x5c5c5c5c);
    // The number one, and an array, a pointer to it and a variable for
    // every word that is shared, with the variable among those that the
    // module names where it starts: 13 words. The same for a table of one
    // word, with that word, the whole of the table and where the variable
    // begins from: 22. And five words for every wide number.
    memset(words, 0x5c, sizeof words);
    count = spirv_of(&program, "shared", 1, words);
    CHECK(count == none + 4 + 13 * (CARD_SHARED / 4) + 22 * CARD_TABLES +
                       5 * (CARD_CODE_STEPS - CARD_SHARED / 4 - CARD_TABLES));
    CHECK(card_spirv_written.globals_count == CARD_SPIRV_GLOBALS &&
          card_spirv_written.types_count <= CARD_SPIRV_TYPES);
    CHECK(words[count] == 0x5c5c5c5c && count <= CARD_SPIRV_WORDS);
    // One table of as many words as the tables of an entry have: how many
    // they are, the array and the pointer to it, four words each; four
    // for each of its words; the whole of it, three words and one for
    // each; and the variable, five words and one where the module starts.
    memset(words, 0x5c, sizeof words);
    count = spirv_of(&program, "table", 1, words);
    CHECK(count == none + 4 + 4 + 4 + 4 * CARD_TABLES + 3 + CARD_TABLES + 5 + 1);
    CHECK(words[count] == 0x5c5c5c5c);
    static_assert(CARD_TABLES == 1024);

    // The longest step of a text is a choice of what is true or false:
    // 86 bytes and the digits of its numbers, three times those of the
    // number that it chooses by and once those of its own, which is 105
    // bytes where the numbers have four digits. The entry has such a
    // step for each number from 5 on, and what comes before them and
    // after is 296 bytes.
    memset(written, 0x5c, sizeof written);
    bytes = ptx_of(&program, "choices", 1, written);
    CHECK(card_code_described.count == CARD_CODE_STEPS);
    CHECK(bytes == 296 + 86 * (CARD_CODE_STEPS - 4) + 3 * 31654 + 31657);
    CHECK(bytes < 105 * CARD_CODE_STEPS + 500 && bytes < CARD_PTX_BYTES);
    CHECK(written[bytes] == 0 && strlen(written) == bytes);
    CHECK(all_bytes((const uint8_t *)written + bytes + 1, BEHIND, 0x5c));
    static_assert(128 * CARD_CODE_STEPS + 12 * CARD_TABLES + 500 + 3000 < CARD_PTX_BYTES);
    // The words that are shared are declared before the entry, 28 bytes
    // and the digits of its number for each; a table of one word of six
    // digits is 45 bytes where its number has four; and a wide number of
    // eleven digits is moved into its register in 31 bytes. What the text
    // has beside those is 202 bytes.
    memset(written, 0x5c, sizeof written);
    bytes = ptx_of(&program, "shared", 1, written);
    CHECK(bytes == 202 + 28 * (CARD_SHARED / 4) + 15277 + 45 * CARD_TABLES +
                       31 * (CARD_CODE_STEPS - CARD_SHARED / 4 - CARD_TABLES));
    CHECK(written[bytes] == 0 && strlen(written) == bytes);
    // A table of the most words: each of them ten bytes and two between
    // it and the next, in a text of 229 bytes beside them.
    memset(written, 0x5c, sizeof written);
    bytes = ptx_of(&program, "table", 1, written);
    CHECK(bytes == 229 + 12 * CARD_TABLES - 2);
    CHECK(written[bytes] == 0 && strlen(written) == bytes);
    CHECK(bytes < 12 * CARD_TABLES + 500);

    // What the four are, to the last word and byte: the modules that the
    // validator took, and the texts that the driver of the RTX 5090
    // translated. Nothing that an entry of so many steps fills to its
    // end has written over what lies behind it.
    for (size_t m = 0; m < COUNT(most); m++) {
        uint8_t digest[DIGEST_LEN];
        uint8_t expected[DIGEST_LEN];

        count = spirv_of(&program, most[m].entry, 1, words);
        CHECK(count == most[m].count);
        check_module(words, count, most[m].module);
        bytes = ptx_of(&program, most[m].entry, 1, written);
        CHECK(bytes == most[m].bytes);
        digest_of(digest, written, bytes);
        CHECK(unhex(expected, sizeof expected, most[m].text) == sizeof expected);
        CHECK_BYTES(digest, expected, sizeof digest);
    }
}

// What the functions that describe an entry refuse. Each case is a use
// that is one too many, or a call that is given what it does not take,
// beside the use and the call that are just not.
enum {
    // So many conditions within each other, and loops; an end without a
    // beginning; the condition of a loop out of place; a loop that ends
    // without one; an entry that ends within a condition.
    MISUSE_CONDITIONS,
    MISUSE_LOOPS,
    MISUSE_END,
    MISUSE_WHILE,
    MISUSE_LOOP_END,
    MISUSE_FINISH,
    // So many words that are shared, at once and after five others, and
    // so many words of a table; a parameter of an index; a word of a
    // value; a number and a variable of a type; and so many steps.
    MISUSE_SHARED,
    MISUSE_SHARED_TWICE,
    MISUSE_TABLE,
    MISUSE_TABLE_TWICE,
    MISUSE_PARAMETER,
    MISUSE_NUMBER,
    MISUSE_NUMBER_TYPE,
    MISUSE_VARIABLE_TYPE,
    MISUSE_STEPS,
    // A value where it is not known, or where it is.
    MISUSE_KNOWN,
    // A function that is given values: an operation, which `amount` names,
    // and each of the others.
    MISUSE_DO,
    MISUSE_DOT,
    MISUSE_TOP,
    MISUSE_GET,
    MISUSE_SET,
    MISUSE_LOAD,
    MISUSE_STORE,
    MISUSE_SHARED_LOAD,
    MISUSE_SHARED_STORE,
    MISUSE_TABLE_LOAD,
    MISUSE_WHILE_ON,
    MISUSE_IF_ON,
};

// A case. The values that a function is given are named by a letter each:
// w a word that the entry declares and W one that it computes, d and D
// wide numbers likewise, t a value that is true or false, v a variable of
// a word, p one of what is true or false, q one of a wide number, s words
// that are shared, T a table, i a word that was computed under a condition
// that has ended, l the number that the entry gives out next, z the number
// zero, which stands for nothing, and b one beyond all numbers. A digit
// names a step that makes nothing: from 0 on a variable that is set, a
// number that is stored, a shared word that is stored, a barrier, where a
// loop begins, its condition, its end, and where a condition begins.
struct misuse {
    int what;
    uint64_t amount;
    enum card_type type;
    const char *values;
};

static const struct misuse *misused;

static void build_misuse(struct card_code *code, const char *entry, size_t threads)
{
    const struct misuse *const misuse = misused;
    const uint32_t word = card_code_number(code, CARD_WORD, 1);
    const uint32_t wide = card_code_number(code, CARD_WIDE, 4096);
    const uint32_t truth = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, word, word);
    const uint32_t computed = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, word, word);
    const uint32_t computed_wide = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, wide, wide);
    const uint32_t variable = card_code_variable(code, CARD_WORD);
    const uint32_t truths = card_code_variable(code, CARD_BOOL);
    const uint32_t wides = card_code_variable(code, CARD_WIDE);
    const uint32_t shared = card_code_shared(code, 4);
    // The words of a table: as many as an entry has of them, and one more.
    static const uint32_t of_table[CARD_TABLES + 1] = {7};
    const uint32_t table = card_code_table(code, of_table, 1);
    uint32_t nothing[8];
    uint32_t values[4] = {0};
    size_t count = 0;

    (void)entry;
    (void)threads;
    card_code_set(code, variable, word);
    nothing[0] = (uint32_t)code->count;
    card_code_store(code, CARD_WORD, wide, word, word);
    nothing[1] = (uint32_t)code->count;
    card_code_shared_store(code, shared, word, word);
    nothing[2] = (uint32_t)code->count;
    card_code_barrier(code);
    nothing[3] = (uint32_t)code->count;
    card_code_loop(code);
    nothing[4] = (uint32_t)code->count;
    card_code_while(code, truth);
    nothing[5] = (uint32_t)code->count;
    card_code_end(code);
    nothing[6] = (uint32_t)code->count;
    card_code_if(code, truth);
    nothing[7] = (uint32_t)code->count;
    const uint32_t inner = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, word, word);

    card_code_end(code);
    for (const char *letter = misuse->values; letter != nullptr && *letter != 0; letter++) {
        assert(count < COUNT(values));
        values[count++] = *letter >= '0' && *letter <= '7' ? nothing[*letter - '0']
                          : *letter == 'w' ? word
                          : *letter == 'W' ? computed
                          : *letter == 'd' ? wide
                          : *letter == 'D' ? computed_wide
                          : *letter == 't' ? truth
                          : *letter == 'v' ? variable
                          : *letter == 'p' ? truths
                          : *letter == 'q' ? wides
                          : *letter == 's' ? shared
                          : *letter == 'T' ? table
                          : *letter == 'i' ? inner
                          : *letter == 'l' ? (uint32_t)code->count + 1
                          : *letter == 'z' ? 0
                                           : UINT32_MAX;
    }
    switch (misuse->what) {
    case MISUSE_CONDITIONS:
        for (uint64_t i = 0; i < misuse->amount; i++) {
            card_code_if(code, truth);
        }
        for (uint64_t i = 0; i < misuse->amount; i++) {
            card_code_end(code);
        }
        break;
    case MISUSE_LOOPS:
        for (uint64_t i = 0; i < misuse->amount; i++) {
            card_code_loop(code);
            card_code_while(code, truth);
        }
        for (uint64_t i = 0; i < misuse->amount; i++) {
            card_code_end(code);
        }
        break;
    case MISUSE_END:
        // An end without a beginning, and one after its own.
        if (misuse->amount != 0) {
            card_code_if(code, truth);
        }
        card_code_end(code);
        break;
    case MISUSE_WHILE:
        // The condition of a loop: outside every loop, in a condition
        // within a loop, once in a loop and twice.
        if (misuse->amount >= 1) {
            card_code_loop(code);
        }
        if (misuse->amount == 1) {
            card_code_if(code, truth);
        }
        card_code_while(code, truth);
        if (misuse->amount == 3) {
            card_code_while(code, truth);
        }
        for (uint64_t i = 0; i < (misuse->amount == 1 ? 2 : 1) && misuse->amount != 0; i++) {
            card_code_end(code);
        }
        break;
    case MISUSE_LOOP_END:
        card_code_loop(code);
        if (misuse->amount != 0) {
            card_code_while(code, truth);
        }
        card_code_end(code);
        break;
    case MISUSE_FINISH:
        for (uint64_t i = 0; i < misuse->amount; i++) {
            card_code_if(code, truth);
        }
        break;
    case MISUSE_SHARED:
        card_code_shared(code, misuse->amount);
        break;
    case MISUSE_SHARED_TWICE:
        card_code_shared(code, 5);
        card_code_shared(code, misuse->amount);
        break;
    case MISUSE_TABLE:
        card_code_table(code, of_table, misuse->amount);
        break;
    case MISUSE_TABLE_TWICE:
        card_code_table(code, of_table, 5);
        card_code_table(code, of_table, misuse->amount);
        break;
    case MISUSE_PARAMETER:
        card_code_parameter(code, misuse->amount);
        break;
    case MISUSE_NUMBER:
        card_code_number(code, CARD_WORD, misuse->amount);
        break;
    case MISUSE_NUMBER_TYPE:
        card_code_number(code, (enum card_type)misuse->amount, 1);
        break;
    case MISUSE_VARIABLE_TYPE:
        card_code_variable(code, (enum card_type)misuse->amount);
        break;
    case MISUSE_STEPS:
        while (code->count < misuse->amount) {
            card_code_barrier(code);
        }
        break;
    case MISUSE_KNOWN: {
        // In a loop: what its condition was computed from is known in
        // what it repeats, and within a condition there; what it repeats
        // is not known after it. What an entry declares under a condition
        // is known after it: a number, a variable, shared words.
        card_code_loop(code);
        const uint32_t held = card_code_get(code, CARD_WORD, variable);
        const uint32_t less = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, held, word);

        card_code_while(code, less);
        const uint32_t more = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, held, word);

        card_code_if(code, less);
        const uint32_t number = card_code_number(code, CARD_WORD, 77);
        const uint32_t late = card_code_variable(code, CARD_WORD);
        const uint32_t words = card_code_shared(code, 2);

        card_code_set(code, variable, more);
        card_code_end(code);
        if (misuse->amount == 1) {
            card_code_set(code, variable, more);
        }
        card_code_end(code);
        if (misuse->amount == 2) {
            card_code_set(code, variable, more);
        } else if (misuse->amount == 3) {
            card_code_set(code, variable, held);
        } else if (misuse->amount == 4) {
            card_code_if(code, less);
            card_code_end(code);
        }
        card_code_set(code, late, number);
        card_code_shared_store(code, words, word, card_code_get(code, CARD_WORD, late));
        break;
    }
    case MISUSE_DO:
        card_code_do(code, (enum card_op)misuse->amount, misuse->type, values, count);
        break;
    case MISUSE_DOT:
        card_code_dot(code, values[0], values[1]);
        break;
    case MISUSE_TOP:
        card_code_top(code, values[0]);
        break;
    case MISUSE_GET:
        card_code_get(code, misuse->type, values[0]);
        break;
    case MISUSE_SET:
        card_code_set(code, values[0], values[1]);
        break;
    case MISUSE_LOAD:
        card_code_load(code, misuse->type, values[0], values[1]);
        break;
    case MISUSE_STORE:
        card_code_store(code, misuse->type, values[0], values[1], values[2]);
        break;
    case MISUSE_SHARED_LOAD:
        card_code_shared_load(code, values[0], values[1]);
        break;
    case MISUSE_SHARED_STORE:
        card_code_shared_store(code, values[0], values[1], values[2]);
        break;
    case MISUSE_TABLE_LOAD:
        card_code_table_load(code, values[0], values[1]);
        break;
    case MISUSE_WHILE_ON:
        card_code_loop(code);
        card_code_while(code, values[0]);
        card_code_end(code);
        break;
    default:
        assert(misuse->what == MISUSE_IF_ON);
        card_code_if(code, values[0]);
        card_code_end(code);
        break;
    }
}

static const struct card_program misuse_program = {.build = build_misuse};

static void run_misuse(void *argument)
{
    misused = argument;
    if (card_code_take(&misuse_program, "misuse", 8) == nullptr) {
        abort();
    }
    card_code_give();
}

static void expect_misuse(struct misuse misuse, bool refused)
{
    if (check_aborts(run_misuse, &misuse) != refused) {
        printf("misuse %d of %llu, type %u, values %s\n", misuse.what,
               (unsigned long long)misuse.amount, (unsigned)misuse.type,
               misuse.values != nullptr ? misuse.values : "");
        CHECK(false);
    }
}

static void test_misused(void)
{
    static const struct {
        struct misuse misuse;
        bool refused;
    } cases[] = {
        {{MISUSE_CONDITIONS, 8, 0, nullptr}, false},
        {{MISUSE_CONDITIONS, 9, 0, nullptr}, true},
        {{MISUSE_LOOPS, 8, 0, nullptr}, false},
        {{MISUSE_LOOPS, 9, 0, nullptr}, true},
        {{MISUSE_END, 1, 0, nullptr}, false},
        {{MISUSE_END, 0, 0, nullptr}, true},
        {{MISUSE_WHILE, 2, 0, nullptr}, false},
        {{MISUSE_WHILE, 0, 0, nullptr}, true},
        {{MISUSE_WHILE, 1, 0, nullptr}, true},
        {{MISUSE_WHILE, 3, 0, nullptr}, true},
        {{MISUSE_LOOP_END, 1, 0, nullptr}, false},
        {{MISUSE_LOOP_END, 0, 0, nullptr}, true},
        {{MISUSE_FINISH, 0, 0, nullptr}, false},
        {{MISUSE_FINISH, 1, 0, nullptr}, true},
        // An entry of these tests has four shared words before the case.
        {{MISUSE_SHARED, 1, 0, nullptr}, false},
        {{MISUSE_SHARED, 0, 0, nullptr}, true},
        {{MISUSE_SHARED, 4092, 0, nullptr}, false},
        {{MISUSE_SHARED, 4093, 0, nullptr}, true},
        {{MISUSE_SHARED, (UINT64_C(1) << 32) + 1, 0, nullptr}, true},
        {{MISUSE_SHARED_TWICE, 4087, 0, nullptr}, false},
        {{MISUSE_SHARED_TWICE, 4088, 0, nullptr}, true},
        {{MISUSE_SHARED_TWICE, 0, 0, nullptr}, true},
        // And one word of a table.
        {{MISUSE_TABLE, 1, 0, nullptr}, false},
        {{MISUSE_TABLE, 0, 0, nullptr}, true},
        {{MISUSE_TABLE, CARD_TABLES - 1, 0, nullptr}, false},
        {{MISUSE_TABLE, CARD_TABLES, 0, nullptr}, true},
        {{MISUSE_TABLE_TWICE, CARD_TABLES - 6, 0, nullptr}, false},
        {{MISUSE_TABLE_TWICE, CARD_TABLES - 5, 0, nullptr}, true},
        {{MISUSE_TABLE_TWICE, 0, 0, nullptr}, true},
        {{MISUSE_PARAMETER, 15, 0, nullptr}, false},
        {{MISUSE_PARAMETER, 16, 0, nullptr}, true},
        {{MISUSE_NUMBER, UINT32_MAX, 0, nullptr}, false},
        {{MISUSE_NUMBER, UINT64_C(1) << 32, 0, nullptr}, true},
        {{MISUSE_NUMBER_TYPE, CARD_WIDE, 0, nullptr}, false},
        {{MISUSE_NUMBER_TYPE, CARD_BOOL, 0, nullptr}, true},
        {{MISUSE_NUMBER_TYPE, 3, 0, nullptr}, true},
        {{MISUSE_VARIABLE_TYPE, CARD_BOOL, 0, nullptr}, false},
        {{MISUSE_VARIABLE_TYPE, CARD_WIDE, 0, nullptr}, false},
        {{MISUSE_VARIABLE_TYPE, 3, 0, nullptr}, true},
        {{MISUSE_STEPS, CARD_CODE_STEPS, 0, nullptr}, false},
        {{MISUSE_STEPS, CARD_CODE_STEPS + 1, 0, nullptr}, true},
        {{MISUSE_KNOWN, 0, 0, nullptr}, false},
        {{MISUSE_KNOWN, 1, 0, nullptr}, false},
        {{MISUSE_KNOWN, 4, 0, nullptr}, true},
        {{MISUSE_KNOWN, 2, 0, nullptr}, true},
        {{MISUSE_KNOWN, 3, 0, nullptr}, true},
        // The other functions that take values.
        {{MISUSE_DOT, 0, 0, "wW"}, false},
        {{MISUSE_DOT, 0, 0, "dw"}, true},
        {{MISUSE_DOT, 0, 0, "wd"}, true},
        {{MISUSE_DOT, 0, 0, "tw"}, true},
        {{MISUSE_DOT, 0, 0, "wi"}, true},
        {{MISUSE_TOP, 0, 0, "W"}, false},
        {{MISUSE_TOP, 0, 0, "d"}, true},
        {{MISUSE_TOP, 0, 0, "t"}, true},
        {{MISUSE_TOP, 0, 0, "v"}, true},
        {{MISUSE_TOP, 0, 0, "s"}, true},
        {{MISUSE_TOP, 0, 0, "0"}, true},
        {{MISUSE_TOP, 0, 0, "1"}, true},
        {{MISUSE_TOP, 0, 0, "2"}, true},
        {{MISUSE_TOP, 0, 0, "3"}, true},
        {{MISUSE_TOP, 0, 0, "4"}, true},
        {{MISUSE_TOP, 0, 0, "5"}, true},
        {{MISUSE_TOP, 0, 0, "6"}, true},
        {{MISUSE_TOP, 0, 0, "7"}, true},
        {{MISUSE_GET, 0, CARD_WORD, "v"}, false},
        {{MISUSE_GET, 0, CARD_BOOL, "p"}, false},
        {{MISUSE_GET, 0, CARD_WIDE, "q"}, false},
        {{MISUSE_GET, 0, CARD_WIDE, "v"}, true},
        {{MISUSE_GET, 0, CARD_WORD, "q"}, true},
        {{MISUSE_GET, 0, CARD_WORD, "w"}, true},
        {{MISUSE_GET, 0, CARD_WORD, "s"}, true},
        {{MISUSE_GET, 0, CARD_WORD, "z"}, true},
        {{MISUSE_GET, 0, CARD_WORD, "l"}, true},
        {{MISUSE_SET, 0, 0, "vW"}, false},
        {{MISUSE_SET, 0, 0, "pt"}, false},
        {{MISUSE_SET, 0, 0, "qd"}, false},
        {{MISUSE_SET, 0, 0, "vd"}, true},
        {{MISUSE_SET, 0, 0, "qw"}, true},
        {{MISUSE_SET, 0, 0, "pw"}, true},
        {{MISUSE_SET, 0, 0, "ww"}, true},
        {{MISUSE_SET, 0, 0, "sw"}, true},
        {{MISUSE_SET, 0, 0, "vv"}, true},
        {{MISUSE_SET, 0, 0, "vi"}, true},
        {{MISUSE_SET, 0, 0, "vl"}, true},
        {{MISUSE_LOAD, 0, CARD_WORD, "dw"}, false},
        {{MISUSE_LOAD, 0, CARD_WIDE, "DD"}, false},
        {{MISUSE_LOAD, 0, CARD_BOOL, "dw"}, true},
        {{MISUSE_LOAD, 0, 3, "dw"}, true},
        {{MISUSE_LOAD, 0, CARD_WORD, "ww"}, true},
        {{MISUSE_LOAD, 0, CARD_WORD, "tw"}, true},
        {{MISUSE_LOAD, 0, CARD_WORD, "qw"}, true},
        {{MISUSE_LOAD, 0, CARD_WORD, "dt"}, true},
        {{MISUSE_LOAD, 0, CARD_WORD, "dv"}, true},
        {{MISUSE_LOAD, 0, CARD_WORD, "di"}, true},
        {{MISUSE_LOAD, 0, CARD_WORD, "db"}, true},
        {{MISUSE_STORE, 0, CARD_WORD, "dwW"}, false},
        {{MISUSE_STORE, 0, CARD_WIDE, "ddD"}, false},
        {{MISUSE_STORE, 0, CARD_BOOL, "dwt"}, true},
        {{MISUSE_STORE, 0, CARD_WORD, "dwd"}, true},
        {{MISUSE_STORE, 0, CARD_WIDE, "dww"}, true},
        {{MISUSE_STORE, 0, CARD_WORD, "wwW"}, true},
        {{MISUSE_STORE, 0, CARD_WORD, "dtW"}, true},
        {{MISUSE_STORE, 0, CARD_WORD, "dwv"}, true},
        {{MISUSE_SHARED_LOAD, 0, 0, "sw"}, false},
        {{MISUSE_SHARED_LOAD, 0, 0, "sd"}, false},
        {{MISUSE_SHARED_LOAD, 0, 0, "ww"}, true},
        {{MISUSE_SHARED_LOAD, 0, 0, "vw"}, true},
        {{MISUSE_SHARED_LOAD, 0, 0, "st"}, true},
        {{MISUSE_SHARED_LOAD, 0, 0, "ss"}, true},
        {{MISUSE_SHARED_LOAD, 0, 0, "Tw"}, true},
        {{MISUSE_TABLE_LOAD, 0, 0, "Tw"}, false},
        {{MISUSE_TABLE_LOAD, 0, 0, "Td"}, false},
        {{MISUSE_TABLE_LOAD, 0, 0, "ww"}, true},
        {{MISUSE_TABLE_LOAD, 0, 0, "sw"}, true},
        {{MISUSE_TABLE_LOAD, 0, 0, "vw"}, true},
        {{MISUSE_TABLE_LOAD, 0, 0, "Tt"}, true},
        {{MISUSE_TABLE_LOAD, 0, 0, "TT"}, true},
        {{MISUSE_TABLE_LOAD, 0, 0, "Ti"}, true},
        {{MISUSE_TOP, 0, 0, "T"}, true},
        {{MISUSE_SHARED_STORE, 0, 0, "swW"}, false},
        {{MISUSE_SHARED_STORE, 0, 0, "sdw"}, false},
        {{MISUSE_SHARED_STORE, 0, 0, "swd"}, true},
        {{MISUSE_SHARED_STORE, 0, 0, "swt"}, true},
        {{MISUSE_SHARED_STORE, 0, 0, "stw"}, true},
        {{MISUSE_SHARED_STORE, 0, 0, "vww"}, true},
        {{MISUSE_WHILE_ON, 0, 0, "t"}, false},
        {{MISUSE_WHILE_ON, 0, 0, "w"}, true},
        {{MISUSE_WHILE_ON, 0, 0, "p"}, true},
        {{MISUSE_IF_ON, 0, 0, "t"}, false},
        {{MISUSE_IF_ON, 0, 0, "d"}, true},
        {{MISUSE_IF_ON, 0, 0, "i"}, true},
        // An operation that there is none of, and values that are none.
        {{MISUSE_DO, CARD_OPS, CARD_WORD, "tww"}, true},
        {{MISUSE_DO, CARD_OP_I_ADD, CARD_WORD, ""}, true},
        {{MISUSE_DO, CARD_OP_I_ADD, CARD_WORD, "wwww"}, true},
        {{MISUSE_DO, CARD_OP_I_ADD, CARD_WORD, "wv"}, true},
        {{MISUSE_DO, CARD_OP_I_ADD, CARD_WORD, "sw"}, true},
        {{MISUSE_DO, CARD_OP_I_ADD, CARD_WORD, "wi"}, true},
        {{MISUSE_DO, CARD_OP_I_ADD, CARD_WORD, "wl"}, true},
        {{MISUSE_DO, CARD_OP_I_ADD, CARD_WORD, "zw"}, true},
        {{MISUSE_DO, CARD_OP_I_ADD, CARD_WORD, "wb"}, true},
    };
    // The operations by their kinds, from the first of a kind to the last,
    // with what each of the kind takes and what it does not.
    static const struct {
        enum card_op first;
        enum card_op last;
        struct {
            enum card_type type;
            const char *values;
            bool refused;
        } cases[14];
    } kinds[] = {
        {CARD_OP_U_CONVERT, CARD_OP_S_CONVERT,
         {{CARD_WIDE, "w", false}, {CARD_WIDE, "W", false}, {CARD_WORD, "d", false},
          {CARD_WORD, "w", true},  {CARD_WIDE, "d", true},  {CARD_WIDE, "t", true},
          {CARD_BOOL, "w", true},  {CARD_WIDE, "ww", true}}},
        {CARD_OP_I_ADD, CARD_OP_BITWISE_AND,
         {{CARD_WORD, "wW", false}, {CARD_WIDE, "dD", false}, {CARD_WORD, "wd", true},
          {CARD_WORD, "dw", true},  {CARD_WIDE, "ww", true},  {CARD_WORD, "dd", true},
          {CARD_BOOL, "tt", true},  {CARD_BOOL, "ww", true},  {CARD_WORD, "tw", true},
          {CARD_WORD, "w", true},   {CARD_WORD, "www", true}}},
        {CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_OP_SHIFT_LEFT_LOGICAL,
         {{CARD_WORD, "ww", false}, {CARD_WORD, "wd", false}, {CARD_WIDE, "dw", false},
          {CARD_WIDE, "dd", false}, {CARD_WORD, "dw", true},  {CARD_WIDE, "wd", true},
          {CARD_WORD, "wt", true},  {CARD_BOOL, "tw", true},  {CARD_WORD, "w", true},
          {CARD_WORD, "www", true}}},
        {CARD_OP_I_EQUAL, CARD_OP_S_LESS_THAN,
         {{CARD_BOOL, "wW", false}, {CARD_BOOL, "dD", false}, {CARD_BOOL, "wd", true},
          {CARD_BOOL, "dw", true},  {CARD_BOOL, "tt", true},  {CARD_WORD, "ww", true},
          {CARD_WIDE, "dd", true},  {CARD_BOOL, "w", true},   {CARD_BOOL, "www", true}}},
        {CARD_OP_LOGICAL_NOT_EQUAL, CARD_OP_LOGICAL_AND,
         {{CARD_BOOL, "tt", false}, {CARD_BOOL, "tw", true}, {CARD_BOOL, "wt", true},
          {CARD_BOOL, "ww", true},  {CARD_WORD, "tt", true}, {CARD_BOOL, "t", true},
          {CARD_BOOL, "ttt", true}}},
        {CARD_OP_LOGICAL_NOT, CARD_OP_LOGICAL_NOT,
         {{CARD_BOOL, "t", false}, {CARD_BOOL, "w", true}, {CARD_WORD, "t", true},
          {CARD_WORD, "w", true},  {CARD_BOOL, "tt", true}}},
        {CARD_OP_SELECT, CARD_OP_SELECT,
         {{CARD_WORD, "twW", false}, {CARD_WIDE, "tdD", false}, {CARD_BOOL, "ttt", false},
          {CARD_WORD, "www", true},  {CARD_WORD, "twd", true},  {CARD_WORD, "tdw", true},
          {CARD_WIDE, "tww", true},  {CARD_BOOL, "tww", true},  {CARD_WORD, "tw", true},
          {CARD_WORD, "t", true}}},
    };
    size_t operations = 0;

    for (size_t c = 0; c < COUNT(cases); c++) {
        expect_misuse(cases[c].misuse, cases[c].refused);
    }
    for (size_t k = 0; k < COUNT(kinds); k++) {
        for (enum card_op op = kinds[k].first; op <= kinds[k].last; op++) {
            for (size_t c = 0; c < COUNT(kinds[k].cases) && kinds[k].cases[c].values != nullptr;
                 c++) {
                expect_misuse((struct misuse){MISUSE_DO, op, kinds[k].cases[c].type,
                                              kinds[k].cases[c].values},
                              kinds[k].cases[c].refused);
            }
            operations++;
        }
    }
    // Every operation is of one of the kinds.
    CHECK(operations == CARD_OPS && CARD_OPS == 24);
}

// An entry is described for blocks of one thread at least and of
// CARD_THREADS at most, by a program that has a function for it.
struct taken {
    const struct card_program *program;
    size_t threads;
};

static void run_taken(void *argument)
{
    const struct taken *const taken = argument;

    if (card_code_take(taken->program, "three", taken->threads) == nullptr) {
        abort();
    }
    card_code_give();
}

static void test_taken(void)
{
    static const struct card_program no_function = {.ptx = text};
    struct taken taken = {&program, 1};

    CHECK(!check_aborts(run_taken, &taken));
    taken.threads = CARD_THREADS;
    CHECK(!check_aborts(run_taken, &taken));
    taken.threads = 0;
    CHECK(check_aborts(run_taken, &taken));
    taken.threads = CARD_THREADS + 1;
    CHECK(check_aborts(run_taken, &taken));
    taken = (struct taken){&no_function, 1};
    CHECK(check_aborts(run_taken, &taken));
}

// The text in PTX of the entry that does nothing: what every text begins
// with, a register of each kind for each number of the description, the
// few that the instructions of a step share, and the end.
static const char text_none[] =
    ".version 8.8\n"
    ".target sm_120a\n"
    ".address_size 64\n"
    ".visible .entry none()\n"
    "{\n"
    ".reg .pred %p<1>;\n"
    ".reg .b32 %w<1>;\n"
    ".reg .b64 %d<1>;\n"
    ".reg .pred %pt, %pu;\n"
    ".reg .b32 %wt, %wu;\n"
    ".reg .b64 %da, %db;\n"
    "ret;\n"
    "}\n";

// The texts of the entries, which the driver of the RTX 5090 translates,
// each by the number of its bytes and their digest: an instruction that
// changes is to be seen. What they are made of runs on the cards in
// card_tests.c, where a card of the PTX kind is given such texts.
static const struct {
    const char *entry;
    size_t threads;
    size_t bytes;
    const char *digest;
} texts[] = {
    {"none", 7, 191, "986e72702cb6f4c1893cf6531688c9047710539d3d579d95a54cb79e3f5e5e10"},
    {"three", 1024, 380, "0797ded979ab61d1031206c7842aaa0c7330bca62349d6688910ffcb90005b0c"},
    {"sixteen", 1, 479, "2e1af54761af3260f0a190d3148f0966719912eb061da6817f9ded1d0568227a"},
    {"every", 96, 2365, "b645da9e4d1b2050780aee3bdeccf9af20ad48f2745f7a826a119aa6273b35e6"},
    {"forms", 64, 2269, "15912c8cee0ce448bac2e035fc839b4bd3a45d45a4375d833dd7002663d650f6"},
    {"nested", 8, 488, "67eb5a25867a6a4a780cdf59af94e215390a40ecdeaff39c176e44960fc40437"},
    {"deep", 1, 1325, "290e9c56a64bb087ecb20e5d3b87bd12d01520d6c3750607814f8a2928f16e1e"},
    {"tables", 64, 3783, "f327bba34dc41d80e7de2be090af038a787973ed0e47fa3d5b31df5b5fccacac"},
};

// What a text is written with: each mark of card_ptx_write() by itself.
// The register of a number is named by the type that the description has
// for it.
static void test_ptx_marks(void)
{
    static const char expected[] =
        "0 9 10 4294967295|0x0 0xf 0x10 0x123456789abcdef0 0x8000000000000000 "
        "0xffffffffffffffff|32 64|%p7 %w123 %d8192|as it is, and $ no mark";
    static struct card_code code;
    char written[2 * sizeof expected];
    struct card_ptx ptx = {.bytes = written, .code = &code};

    memset(written, 0x5c, sizeof written);
    memset(&code, 0xff, sizeof code);
    code.steps[6].type = CARD_BOOL;
    code.steps[122].type = CARD_WORD;
    code.steps[8191].type = CARD_WIDE;
    card_ptx_write(&ptx, "$n $n $n $n|", 0u, 9u, 10u, UINT32_MAX);
    card_ptx_write(&ptx, "$x $x $x $x $x $x|", UINT64_C(0), UINT64_C(15), UINT64_C(16),
                   UINT64_C(0x123456789abcdef0), UINT64_C(1) << 63, UINT64_MAX);
    card_ptx_write(&ptx, "$b $b|", CARD_WORD, CARD_WIDE);
    card_ptx_write(&ptx, "$r $r $r|", 7u, 123u, 8192u);
    card_ptx_write(&ptx, "as it is, and $s", "$ no mark");
    CHECK(ptx.count == sizeof expected - 1 && memcmp(written, expected, ptx.count) == 0);
    CHECK(all_bytes((const uint8_t *)written + ptx.count, sizeof written - ptx.count, 0x5c));
}

// An entry in PTX. The text is as many bytes as card_ptx() returns, with
// a zero after them and nothing written behind that; it has less than 128
// bytes for each step of its description and twelve for each word of its
// tables, beside what it begins and ends with, which is what ptx.h takes
// the room of a text from.
static void test_ptx(void)
{
    enum : size_t { BEHIND = 64 };
    static char written[CARD_PTX_BYTES + BEHIND];

    for (size_t c = 0; c < COUNT(texts); c++) {
        uint8_t digest[DIGEST_LEN];
        uint8_t expected[DIGEST_LEN];

        memset(written, 0x5c, sizeof written);
        const size_t bytes = ptx_of(&program, texts[c].entry, texts[c].threads, written);

        CHECK(bytes == texts[c].bytes && written[bytes] == 0 && strlen(written) == bytes);
        CHECK(all_bytes((const uint8_t *)written + bytes + 1, BEHIND, 0x5c));
        CHECK(bytes < 128 * card_code_described.count + 12 * card_code_described.tables_count +
                          500 + strlen(texts[c].entry));
        digest_of(digest, written, bytes);
        CHECK(unhex(expected, sizeof expected, texts[c].digest) == sizeof expected);
        CHECK_BYTES(digest, expected, sizeof digest);
        if (c == 0) {
            CHECK(bytes == sizeof text_none - 1 && memcmp(written, text_none, bytes) == 0);
        }
    }
}

// What the writing of a text refuses: more bytes than a text has room for
// with the zero at its end, and a mark that is none.
struct written {
    size_t before;
    const char *format;
};

static void run_written(void *argument)
{
    static char bytes[CARD_PTX_BYTES];
    const struct written *const given = argument;
    struct card_ptx ptx = {.bytes = bytes, .count = given->before};

    card_ptx_write(&ptx, given->format, "12345678");
}

static void test_ptx_refused(void)
{
    struct written given = {CARD_PTX_BYTES - 9, "$s"};

    CHECK(!check_aborts(run_written, &given));
    given.before = CARD_PTX_BYTES - 8;
    CHECK(check_aborts(run_written, &given));
    given = (struct written){0, "$s"};
    CHECK(!check_aborts(run_written, &given));
    given.format = "$q";
    CHECK(check_aborts(run_written, &given));
}

#if defined(CARD_LIBRARIES)

// A machine for the start of the drivers: it has both libraries, two
// devices of the PTX kind, and three of Vulkan, of which the second is the
// second of those and the third computes on the processor. No function is
// found yet, and no card is listed.
static void machine(void)
{
    start();
    driver.devices = 2;
    driver.generations[0] = 12;
    driver.generations[1] = 12;
    vulkan.physicals_count = 3;
    physical_good(&vulkan.physicals[1], 101);
    physical_good(&vulkan.physicals[2], 0xa3);
    vulkan.physicals[2].type = 4;
    memset(&libraries, 0, sizeof libraries);
    libraries.cuda = true;
    libraries.vulkan = true;
    memset(&card_cuda, 0, sizeof card_cuda);
    memset(&card_vulkan, 0, sizeof card_vulkan);
    memset(&card_list, 0, sizeof card_list);
}

// What a start comes to: the libraries that were asked for, the calls of
// the two drivers, the cards of the PTX kind, the devices of Vulkan that
// are cards, and whether all functions of each driver were found.
struct started {
    const char *asked;
    const char *calls;
    size_t ptx;
    size_t built[3];
    size_t built_count;
    bool cuda;
    bool vulkan;
};

// The calls that list the two devices of the PTX kind.
#define LISTS "indggudggu"

static bool started_as(const struct started *as)
{
    bool same = strcmp(libraries.asked, as->asked) == 0 && !libraries.misused;

    if (strcmp(libraries.asked, as->asked) != 0) {
        printf("the libraries were %s and not %s\n", libraries.asked, as->asked);
    }
    same &= logged(as->calls, nullptr);
    same &= card_list.count == as->ptx + as->built_count && card_count() == card_list.count;
    for (size_t i = 0; i < as->ptx && same; i++) {
        const struct card_device *const device = &card_list.devices[i];

        same &= device->kind == CARD_PTX && device->number == 100 + (int)i &&
                all_bytes(device->id, 16, (uint8_t)(100 + i));
    }
    for (size_t i = 0; i < as->built_count && same; i++) {
        const struct card_device *const device = &card_list.devices[as->ptx + i];

        same &= device->kind == CARD_SPIRV && device->family == 2 &&
                device->physical == &vulkan.physicals[as->built[i]];
    }
    // Each function lies where its back end calls it.
    same &= (memcmp(&card_cuda, &cuda_driver, sizeof card_cuda) == 0) == as->cuda;
    same &= (memcmp(&card_vulkan, &vulkan_driver, sizeof card_vulkan) == 0) == as->vulkan;
    return same;
}

// Starts the drivers for the given kinds of card, as the first count of
// the cards does.
static void starts(unsigned kinds)
{
    card_limit(kinds);
    card_start();
}

// The drivers are started when the cards are first counted, and once. A
// library is opened for each kind that is listed, and it drives the cards
// of the kind if it is there and has every function: the cards of the PTX
// kind first, and of the devices of Vulkan those that are none of them.
static void test_started(void)
{
    static const struct {
        unsigned kinds;
        bool cuda;
        bool vulkan;
        struct started as;
    } cases[] = {
        // No kind, and each kind by itself.
        {0, true, true, {"", "", 0, {0}, 0, false, false}},
        {CARD_PTX, true, true, {"c", LISTS, 2, {0}, 0, true, false}},
        {CARD_SPIRV, true, true, {"v", "IEPFQYPFQYP", 0, {0, 1}, 2, false, true}},
        // Both: the device that is a card of the PTX kind is not asked for
        // its queues, and is no second card.
        {CARD_PTX | CARD_SPIRV, true, true, {"cv", LISTS "IEPFQYPFQP", 2, {0}, 1, true, true}},
        // What computes on the processor is a card where that is asked
        // for together with the kind.
        {CARD_SPIRV | CARD_SOFTWARE, true, true,
         {"v", "IEPFQYPFQYPFQY", 0, {0, 1, 2}, 3, false, true}},
        {CARD_PTX | CARD_SOFTWARE, true, true, {"c", LISTS, 2, {0}, 0, true, false}},
        {CARD_SOFTWARE, true, true, {"", "", 0, {0}, 0, false, false}},
        {CARD_PTX | CARD_SPIRV | CARD_SOFTWARE, true, true,
         {"cv", LISTS "IEPFQYPFQPFQY", 2, {0, 2}, 2, true, true}},
        // A machine without one of the libraries, and without both.
        {CARD_PTX | CARD_SPIRV, false, true, {"cv", "IEPFQYPFQYP", 0, {0, 1}, 2, false, true}},
        {CARD_PTX | CARD_SPIRV, true, false, {"cv", LISTS, 2, {0}, 0, true, false}},
        {CARD_PTX | CARD_SPIRV, false, false, {"cv", "", 0, {0}, 0, false, false}},
    };
    static const struct started without_cuda = {
        "cv", "IEPFQYPFQYPFQY", 0, {0, 1, 2}, 3, false, true,
    };
    static const struct started without_vulkan = {"cv", LISTS, 2, {0}, 0, true, false};
    static bool counted;

    static_assert(COUNT(cuda_exported) == 21 && COUNT(vulkan_exported) == 39);
    static_assert(COUNT(card_cuda_names) == 21 && COUNT(card_vulkan_names) == 39);
    if (!counted) {
        // The first count of the process, for the kinds that are listed
        // without a word: both, and nothing that computes on the
        // processor.
        machine();
        CHECK(card_count() == 3);
        CHECK(started_as(&cases[3].as));
        counted = true;
    }
    // A later count starts nothing.
    machine();
    card_list.count = 5;
    CHECK(card_count() == 5 && logged("", nullptr) && libraries.asked_count == 0);

    for (size_t c = 0; c < COUNT(cases); c++) {
        machine();
        libraries.cuda = cases[c].cuda;
        libraries.vulkan = cases[c].vulkan;
        starts(cases[c].kinds);
        if (!started_as(&cases[c].as)) {
            printf("case %zu of the starts\n", c);
            CHECK(false);
        }
    }

    // A library that lacks a function drives no card, whichever function
    // it is.
    for (size_t i = 0; i < COUNT(cuda_exported); i++) {
        machine();
        libraries.lacking = cuda_exported[i].name;
        starts(CARD_PTX | CARD_SPIRV | CARD_SOFTWARE);
        CHECK(started_as(&without_cuda));
    }
    for (size_t i = 0; i < COUNT(vulkan_exported); i++) {
        machine();
        libraries.lacking = vulkan_exported[i].name;
        starts(CARD_PTX | CARD_SPIRV | CARD_SOFTWARE);
        CHECK(started_as(&without_vulkan));
    }
}

// Lists the cards of a driver of the PTX kind whose devices are of the
// given generations, and returns whether those of the given places were
// listed, with the given calls.
static bool lists(const char *calls, const size_t *places, size_t count)
{
    bool same = true;

    card_list.count = 0;
    card_cuda_list(&card_list, false);
    same &= logged(calls, nullptr) && card_list.count == count && card_count() == count;
    for (size_t i = 0; i < count && same; i++) {
        const int number = 100 + (int)places[i];

        same &= card_list.devices[i].kind == CARD_PTX && card_list.devices[i].number == number &&
                all_bytes(card_list.devices[i].id, 16, (uint8_t)number);
    }
    return same;
}

// The cards of the PTX kind are the devices of the generation that the
// programs are written for, in the order of the driver, and CARD_DEVICES
// of them at most. A device that the driver does not tell about is none,
// and a driver that does not start has none.
static void test_listed(void)
{
    static const int generations[] = {12, 12, 9, 13, 12, 11};
    static const int revisions[] = {0, 1, 0, 0, 0, 0};
    static const size_t both[] = {0, 4};
    static const size_t last[] = {4};
    static const struct {
        char letter;
        size_t before;
        const char *calls;
        size_t listed;
    } failures[] = {
        {'i', 0, "i", 0},
        {'n', 0, "in", 0},
        {'d', 0, "inddggdggdggdggudgg", 1},
        {'g', 0, "indgdggdggdggdggudgg", 1},
        {'g', 1, "indggdggdggdggdggudgg", 1},
        {'u', 0, "indggudggdggdggdggudgg", 1},
    };

    static_assert(CARD_DEVICES == 64 && DEVICES > 64);
    start();
    driver.devices = COUNT(generations);
    memcpy(driver.generations, generations, sizeof generations);
    memcpy(driver.revisions, revisions, sizeof revisions);
    CHECK(lists("indggudggdggdggdggudgg", both, 2));
    CHECK(driver.started == 0);
    for (size_t c = 0; c < COUNT(failures); c++) {
        fail(failures[c].letter, failures[c].before, 5);
        CHECK(lists(failures[c].calls, last, failures[c].listed));
    }

    // More devices than are counted.
    char calls[LOG] = "in";
    size_t first[CARD_DEVICES];

    driver.devices = DEVICES;
    for (size_t i = 0; i < DEVICES; i++) {
        driver.generations[i] = 12;
        driver.revisions[i] = 0;
    }
    for (size_t i = 0; i < CARD_DEVICES; i++) {
        strcat(calls, "dggu");
        first[i] = i;
    }
    CHECK(lists(calls, first, CARD_DEVICES));
    driver.devices = CARD_DEVICES;
    CHECK(lists(calls, first, CARD_DEVICES));
}

// Lists the cards of the driver of the SPIR-V kind behind the cards that
// are listed, of which there are `before`, and returns whether the devices
// of the given places were listed, each with the family of its queues that
// is given, with the given calls.
static bool lists_built(bool software, const char *calls, size_t before, const size_t *places,
                        const uint32_t *families, size_t count)
{
    bool same = true;

    card_list.count = before;
    card_vulkan_list(&card_list, software);
    same &= logged(calls, nullptr) && card_list.count == before + count &&
            card_count() == before + count;
    for (size_t i = 0; i < count && same; i++) {
        const struct card_device *const device = &card_list.devices[before + i];

        same &= device->kind == CARD_SPIRV && device->physical == &vulkan.physicals[places[i]] &&
                device->family == families[i];
    }
    return same;
}

// The cards of the SPIR-V kind are the devices of version 1.3 that have
// what the programs need, are no card of the PTX kind, and have a queue
// for programs. A device is asked no more once it is known to be none.
static void test_listed_built(void)
{
    static const size_t places[CARD_DEVICES] = {
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
        44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    };
    uint32_t families[CARD_DEVICES];

    for (size_t i = 0; i < CARD_DEVICES; i++) {
        families[i] = 2;
    }
    // Two cards, behind none and behind two of the other kind.
    start();
    CHECK(lists_built(false, "IEPFQYPFQY", 0, places, families, 2));
    CHECK(lists_built(false, "IEPFQYPFQY", 2, places, families, 2));
    CHECK(vulkan.chained == 1);

    // A driver that does not start, and one that does not tell its
    // devices: no cards.
    fail('I', 0, -3);
    CHECK(lists_built(false, "I", 0, places, families, 0));
    fail('E', 0, -3);
    CHECK(lists_built(false, "IE", 1, places, families, 0));
    // More devices than were asked for is no error.
    fail('E', 0, 5);
    CHECK(lists_built(false, "IEPFQYPFQY", 0, places, families, 2));

    // One device, which is none for one reason after another: the calls
    // say how far it was asked.
    static const struct {
        int what;
        const char *calls;
        bool listed;
    } cases[] = {
        {0, "IEPFQY", true},  {1, "IEP", false},     {2, "IEPFQY", true},  {3, "IEP", false},
        {4, "IEP", false},    {5, "IEP", false},     {6, "IEPFQY", true},  {7, "IEP", false},
        {8, "IEPFQY", true},  {9, "IEP", false},     {10, "IEP", false},   {11, "IEPFQY", true},
        {12, "IEPF", false},  {13, "IEPF", false},   {14, "IEPF", false},  {15, "IEPFQ", false},
        {16, "IEPFQY", true}, {17, "IEPFQY", false}, {18, "IEPFQY", true}, {19, "IEPFQY", false},
        {20, "IEPFQY", true}, {21, "IEPFQY", false}, {22, "IEPFQY", true}, {23, "IEP", false},
        {24, "IEPFQY", true}, {25, "IEP", false},    {26, "IEPFQ", false},
    };

    for (size_t c = 0; c < COUNT(cases); c++) {
        struct physical *const of = &vulkan.physicals[0];
        uint32_t family = 2;
        bool software = false;

        start();
        vulkan.physicals_count = 1;
        switch (cases[c].what) {
        case 0:
            // Version 1.3 itself, and a later one.
            of->version = 4206592;
            break;
        case 1:
            of->version = 4206591;
            break;
        case 2:
            of->version = 4210688;
            break;
        case 3:
            // A version of something that is not Vulkan itself.
            of->version = 4206592 | UINT32_C(1) << 29;
            break;
        case 4:
            of->version = 4206592 | UINT32_C(1) << 31;
            break;
        case 5:
            // What computes on the processor, unless that is asked for.
            of->type = 4;
            break;
        case 6:
            of->type = 4;
            software = true;
            break;
        case 7:
            // Fewer threads in a block than every card of version 1.3
            // has, and just as many.
            of->threads = 127;
            break;
        case 8:
            of->threads = 128;
            of->along = 128;
            break;
        case 9:
            of->along = 127;
            break;
        case 10:
            // A step in which mapped memory cannot be noted.
            of->step = 0;
            break;
        case 11:
            of->step = UINT64_C(1) << 24;
            break;
        case 12:
            of->wide = false;
            break;
        case 13:
            of->addresses = false;
            break;
        case 14:
            of->products = false;
            break;
        case 15:
            // A card of the PTX kind that is listed.
            memset(of->id, 21, sizeof of->id);
            break;
        case 16:
            memset(of->id, 21, sizeof of->id);
            of->id[15] = 20;
            break;
        case 17:
            // No family of queues that takes programs, or one without
            // queues.
            of->family_flags[2] = 5;
            break;
        case 18:
            of->family_flags[1] = 2;
            family = 1;
            break;
        case 19:
            of->family_queues[2] = 0;
            break;
        case 20:
            of->family_flags[0] = 2;
            of->family_queues[0] = 1;
            family = 0;
            break;
        case 21:
            // The families that are looked at are sixteen.
            of->families = 17;
            of->family_flags[2] = 1;
            of->family_flags[16] = 2;
            of->family_queues[16] = 1;
            break;
        case 22:
            of->families = 17;
            of->family_flags[2] = 1;
            of->family_flags[15] = 2;
            of->family_queues[15] = 1;
            family = 15;
            break;
        case 23:
            // A step that the memory is not a multiple of.
            of->step = 192;
            break;
        case 24:
            // A version with more than six bits to its first number.
            of->version = 4206592 | UINT32_C(1) << 28;
            break;
        case 25:
            // Another, of which the low half alone would be a step.
            of->step = (UINT64_C(1) << 32) + 64;
            break;
        default:
            // The second card of the PTX kind.
            memset(of->id, 22, sizeof of->id);
            break;
        }
        // The cards before it are two of the PTX kind and one of this
        // kind, which is known by the same bytes as the device. So is what
        // lies behind them, as a card of the PTX kind that is not listed.
        card_list.devices[2] = (struct card_device){.kind = CARD_SPIRV};
        memcpy(card_list.devices[2].id, of->id, sizeof of->id);
        card_list.devices[3] = (struct card_device){.kind = CARD_PTX};
        memcpy(card_list.devices[3].id, of->id, sizeof of->id);
        if (!lists_built(software, cases[c].calls, 3, places, &family, cases[c].listed ? 1 : 0)) {
            printf("case %d of the devices\n", cases[c].what);
            CHECK(false);
        }
    }
    CHECK(card_cuda.device_id == fake_device_id);

    // More devices than are counted, behind none and behind two cards.
    char calls[LOG] = "IE";

    start();
    vulkan.physicals_count = PHYSICALS;
    for (size_t i = 0; i < PHYSICALS; i++) {
        physical_good(&vulkan.physicals[i], (uint8_t)i);
    }
    for (size_t i = 0; i < CARD_DEVICES; i++) {
        strcat(calls, "PFQY");
    }
    static_assert(CARD_DEVICES == 64 && PHYSICALS > 64);
    CHECK(lists_built(false, calls, 0, places, families, CARD_DEVICES));
    calls[2 + 4 * (CARD_DEVICES - 2)] = 0;
    CHECK(lists_built(false, calls, 2, places, families, CARD_DEVICES - 2));
}

#endif

// Opening a card of the PTX kind: its name and its memory are asked for,
// and a context is made, which is not left current. If any of that fails
// nothing is open, and the object is zeros.
static void test_opened(void)
{
    static const char *const calls[] = {"s", "sb", "sbc", "sbc)x"};
    struct card card;

    start();
    memset(&card, 0xa5, sizeof card);
    CHECK(card_open(&card, 1));
    CHECK(logged("sbc)", nullptr));
    CHECK(strcmp(card.name, "a card of the tests") == 0 && card.bytes == 22000);
    CHECK(card.kind == CARD_PTX && card.maker == 0x10de && card.threads == 1024);
    CHECK(driver.named == 22 && driver.name_bytes == 64 && driver.sized == 22);
    CHECK(driver.made_flags == 0 && driver.made_device == 22);
    CHECK(card.context == &contexts[0] && card.failure == 0 && card.entries_count == 0);

    // Closing destroys the context, once.
    card_close(&card);
    CHECK(logged("x", nullptr) && driver.destroyed == &contexts[0]);
    CHECK(all_bytes((const uint8_t *)&card, sizeof card, 0));
    card_close(&card);
    CHECK(logged("", nullptr));

    for (size_t c = 0; c < COUNT(calls); c++) {
        start();
        memset(&card, 0xa5, sizeof card);
        fail("sbc)"[c], 0, 7);
        CHECK(!card_open(&card, 0));
        // A context that was made is destroyed.
        CHECK(driver.destroyed == (c == 3 ? &contexts[0] : nullptr));
        CHECK(logged(calls[c], nullptr));
        CHECK(all_bytes((const uint8_t *)&card, sizeof card, 0));
    }
}

// The functions that enter a card, each as a call that says whether
// anything came of it.
static const struct card_memory piece = {0x5000, 64};

static bool call_allocate(struct card *card)
{
    struct card_memory memory = {5, 5};
    const bool allocated = card_allocate(card, &memory, 64);

    return allocated || memory.address != 0 || memory.bytes != 0;
}

static bool call_free(struct card *card)
{
    card_free(card, piece);
    return false;
}

static bool call_write(struct card *card)
{
    const uint8_t bytes[8] = {0};

    return card_write(card, piece, bytes, sizeof bytes);
}

static bool call_read(struct card *card)
{
    uint8_t bytes[8];

    return card_read(card, bytes, piece, sizeof bytes);
}

static bool call_wait(struct card *card)
{
    return card_wait(card);
}

static const struct {
    char letter;
    bool (*call)(struct card *);
} entering[] = {
    {'a', call_allocate}, {'z', call_free}, {'>', call_write},
    {'<', call_read},     {'w', call_wait},
};

// Whether nothing comes of any function, without a call of a driver.
static bool does_nothing(struct card *card)
{
    const int failure = card->failure;
    struct card_memory memory = {5, 5};
    bool nothing = true;

    for (size_t c = 0; c < COUNT(entering); c++) {
        nothing &= !entering[c].call(card);
    }
    nothing &= !card_allocate(card, &memory, 0) && memory.address == 0 && memory.bytes == 0;
    nothing &= !card_write(card, piece, nullptr, 0);
    nothing &= !card_read(card, nullptr, piece, 0);
    nothing &= !card_run(card, &program, "one", 1, 1, nullptr, 0);
    return nothing && logged("", nullptr) && card->failure == failure;
}

// The memory of a card of the PTX kind, with a driver that works: every
// function makes the context of its card current for its one call, and
// passes on what it was given.
static void test_memory(void)
{
    struct card card;
    struct card second;
    struct card_memory memory = {5, 5};
    uint8_t bytes[80] = {0};

    start();
    open_card(&card, 0);
    open_card(&second, 1);
    CHECK(card.context == &contexts[0] && second.context == &contexts[1]);

    CHECK(card_allocate(&card, &memory, 100));
    CHECK(logged("(a)", card.context));
    CHECK(driver.allocated == 100 && memory.address == 0x7000 && memory.bytes == 100);
    // No bytes take no call.
    CHECK(card_allocate(&card, &memory, 0));
    CHECK(logged("", nullptr) && memory.address == 0 && memory.bytes == 0);
    // The answer of a card that has no room is no failure.
    memory = (struct card_memory){5, 5};
    fail('a', 0, 2);
    CHECK(!card_allocate(&card, &memory, 100));
    CHECK(logged("(a)", card.context) && memory.address == 0 && memory.bytes == 0);
    CHECK(card.failure == 0);

    CHECK(card_write(&second, piece, bytes, 60));
    CHECK(logged("(>)", second.context));
    CHECK(driver.written_to == 0x5000 && driver.written_from == bytes && driver.written == 60);
    CHECK(card_write(&second, piece, nullptr, 0));
    CHECK(logged("", nullptr));

    memset(bytes, 0, sizeof bytes);
    CHECK(card_read(&card, bytes, piece, 60));
    CHECK(logged("(<)", card.context));
    CHECK(driver.read_to == bytes && driver.read_from == 0x5000 && driver.read == 60);
    CHECK(all_bytes(bytes, 60, 0x33) && all_bytes(bytes + 60, 20, 0));
    CHECK(card_read(&card, nullptr, piece, 0));
    CHECK(logged("", nullptr));

    card_free(&second, piece);
    CHECK(logged("(z)", second.context) && driver.freed == 0x5000);
    card_free(&second, (struct card_memory){0x5000, 0});
    CHECK(logged("", nullptr));

    CHECK(card_wait(&card));
    CHECK(logged("(w)", card.context));
    CHECK(card_wait(&second));
    CHECK(logged("(w)", second.context));
    CHECK(card.failure == 0 && second.failure == 0);
}

// A card of the PTX kind fails over any call that the driver answers with
// an error: the one that makes its context current, after which nothing
// else is called; the call that the function is for; and the one that ends
// its context being current. Any answer but zero is an error, the smallest
// too, and the one of a card without room is an error of every call but
// the allocation. The first such answer is kept, and from then on no
// function calls the driver.
static void test_failed(void)
{
    static const int answers[3] = {7, 1, 2};

    for (size_t c = 0; c < COUNT(entering); c++) {
        const char whole[] = {'(', entering[c].letter, ')', 0};
        struct card card;

        for (size_t place = 0; place < 3; place++) {
            start();
            open_card(&card, 0);
            fail(whole[place], 0, answers[place]);
            CHECK(!entering[c].call(&card));
            if (place == 2) {
                still_current(card.context);
            }
            CHECK(logged(place == 0 ? "(" : whole, place == 0 ? nullptr : card.context));
            CHECK(card.failure == answers[place]);
            CHECK(does_nothing(&card));
        }

        start();
        open_card(&card, 0);
        fail(entering[c].letter, 0, 4);
        fail(')', 0, 9);
        CHECK(!entering[c].call(&card));
        CHECK(card.failure == 4);
        still_current(card.context);
        CHECK(logged(whole, card.context));
        CHECK(does_nothing(&card));
    }
}

// Running an entry on a card of the PTX kind. The first run of a program
// loads it, and the first run of an entry finds the entry and asks for its
// parameters; after that the card has the entry ready, and a run is one
// launch. A program is known by its address, an entry by its name and by
// the threads of its blocks.
static void test_run(void)
{
    static const uint64_t first[3] = {11, 22, 33};
    static const uint64_t second[3] = {44, 55, 66};
    static const struct {
        char letter;
        size_t before;
        const char *calls;
        bool launched;
    } failures[] = {
        {'(', 0, "(", false},          {'m', 0, "(m)", false},
        {'f', 0, "(mf)", false},       {'p', 0, "(mfp)", false},
        {'q', 0, "(mfpq)", false},     {'q', 2, "(mfpqqq)", false},
        {'l', 0, "(mfpqqql)", false},  {')', 0, "(mfpqqql)", true},
    };
    char name[] = "one";
    struct card card;

    start();
    open_card(&card, 1);
    driver.parameters = 3;
    CHECK(card_run(&card, &program, "one", 5, 7, first, 3));
    CHECK(logged("(mfpqqql)", card.context));
    CHECK(driver.image == text && driver.options == 0 && driver.option_names == nullptr &&
          driver.option_values == nullptr);
    CHECK(driver.function_module == &modules[0] && strcmp(driver.function_name, "one") == 0);
    CHECK(driver.counted == &functions[0] && driver.asked == 3);
    CHECK(driver.launched == &functions[0]);
    CHECK(driver.grid[0] == 5 && driver.grid[1] == 1 && driver.grid[2] == 1);
    CHECK(driver.block[0] == 7 && driver.block[1] == 1 && driver.block[2] == 1);
    CHECK(driver.shared == 0 && driver.stream == nullptr && driver.extra == nullptr);
    CHECK(memcmp(driver.values, first, sizeof first) == 0);
    CHECK(card.entries_count == 1 && card.entries[0].program == &program &&
          card.entries[0].threads == 7 && card.entries[0].module == &modules[0] &&
          card.entries[0].function == &functions[0]);

    // Again, with the name at another address, and with the most blocks.
    CHECK(card_run(&card, &program, name, CARD_BLOCKS, 7, second, 3));
    CHECK(logged("(l)", card.context));
    CHECK(driver.launched == &functions[0]);
    CHECK(driver.grid[0] == 2147483647 && driver.block[0] == 7);
    CHECK(memcmp(driver.values, second, sizeof second) == 0);
    // In blocks of another size it is another entry, of the module that
    // is loaded.
    CHECK(card_run(&card, &program, "one", 1, CARD_THREADS, second, 3));
    CHECK(logged("(fpqqql)", card.context));
    CHECK(driver.function_module == &modules[0] && driver.launched == &functions[1]);
    CHECK(driver.block[0] == 1024 && card.entries_count == 2 && card.entries[1].threads == 1024);

    // Another entry of the program, and that entry of another program.
    driver.parameters = 0;
    CHECK(card_run(&card, &program, "two", 1, 1, nullptr, 0));
    CHECK(logged("(fpl)", card.context));
    CHECK(driver.function_module == &modules[0] && strcmp(driver.function_name, "two") == 0);
    CHECK(driver.launched == &functions[2]);
    CHECK(card_run(&card, &other, "two", 1, 1, nullptr, 0));
    CHECK(logged("(mfpl)", card.context));
    CHECK(driver.image == text && driver.function_module == &modules[1]);
    CHECK(driver.launched == &functions[3]);
    CHECK(card_run(&card, &other, "one", 1, 1, nullptr, 0));
    CHECK(logged("(fpl)", card.context));
    CHECK(driver.function_module == &modules[1] && driver.launched == &functions[4]);
    CHECK(card.entries_count == 5);

    // Each of the five is ready.
    CHECK(card_run(&card, &program, "two", 1, 1, nullptr, 0));
    CHECK(logged("(l)", card.context) && driver.launched == &functions[2]);
    CHECK(card_run(&card, &other, "two", 1, 1, nullptr, 0));
    CHECK(logged("(l)", card.context) && driver.launched == &functions[3]);
    CHECK(card_run(&card, &other, "one", 1, 1, nullptr, 0));
    CHECK(logged("(l)", card.context) && driver.launched == &functions[4]);
    driver.parameters = 3;
    CHECK(card_run(&card, &program, "one", 1, 7, first, 3));
    CHECK(logged("(l)", card.context) && driver.launched == &functions[0]);
    CHECK(card_run(&card, &program, "one", 1, 1024, first, 3));
    CHECK(logged("(l)", card.context) && driver.launched == &functions[1]);
    CHECK(card.entries_count == 5 && card.failure == 0);

    // What lies behind the entries that a card has is none of them: an
    // entry there is not ready, and its program is not loaded.
    card.entries[5] = (struct card_entry){&third, "six", 1, &modules[3], &functions[19]};
    driver.parameters = 0;
    CHECK(card_run(&card, &third, "six", 1, 1, nullptr, 0));
    CHECK(logged("(mfpl)", card.context));
    CHECK(driver.image == third.ptx && driver.function_module == &modules[2]);
    CHECK(driver.launched == &functions[5] && card.entries_count == 6);

    // As many parameters as an entry takes.
    static const uint64_t sixteen[CARD_PARAMETERS] = {
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
    };

    driver.parameters = CARD_PARAMETERS;
    CHECK(card_run(&card, &program, "sixteen", 1, 1, sixteen, CARD_PARAMETERS));
    CHECK(logged("(fpqqqqqqqqqqqqqqqql)", card.context));
    CHECK(memcmp(driver.values, sixteen, sizeof sixteen) == 0 && card.entries_count == 7);

    // The card fails over each call in turn. An entry is ready once all
    // was asked about it, launched or not.
    for (size_t c = 0; c < COUNT(failures); c++) {
        start();
        open_card(&card, 0);
        driver.parameters = 3;
        fail(failures[c].letter, failures[c].before, 7);
        CHECK(!card_run(&card, &program, "one", 1, 1, first, 3));
        if (failures[c].letter == ')') {
            still_current(card.context);
        }
        CHECK(logged(failures[c].calls, c == 0 ? nullptr : card.context));
        CHECK(card.failure == 7);
        CHECK((driver.launched != nullptr) == failures[c].launched);
        CHECK(card.entries_count == (c >= 6 ? 1 : 0));
        CHECK(does_nothing(&card));
    }
}

// A program without a text of its own on a card of the PTX kind: the
// entry that its function describes is written in PTX, and the driver is
// given that text, another for each entry and for each size of its blocks.
// The function is asked once for an entry, by its name and the threads of
// a block, and the entry is ready from then on.
static void test_run_text(void)
{
    static const struct card_program no_text = {.build = build};
    static const uint64_t first[3] = {11, 22, 33};
    static const uint64_t sixteen[CARD_PARAMETERS] = {
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
    };
    static const struct {
        char letter;
        const char *calls;
    } failures[] = {{'m', "(m)"}, {'f', "(mf)"}, {'p', "(mfp)"}, {'q', "(mfpq)"}};
    static char expected[CARD_PTX_BYTES];
    static uint32_t words[CARD_SPIRV_WORDS];
    uint8_t digest[DIGEST_LEN];
    struct card card;

    start();
    open_card(&card, 1);
    driver.parameters = 3;
    built.count = 0;
    CHECK(card_run(&card, &no_text, "three", 5, 7, first, 3));
    CHECK(logged("(mfpqqql)", card.context));
    CHECK(built.count == 1 && strcmp(built.entry, "three") == 0 && built.threads == 7);
    CHECK(driver.options == 0 && driver.option_names == nullptr &&
          driver.option_values == nullptr);
    CHECK(driver.function_module == &modules[0] && strcmp(driver.function_name, "three") == 0);
    CHECK(driver.launched == &functions[0] && driver.grid[0] == 5 && driver.block[0] == 7);
    CHECK(memcmp(driver.values, first, sizeof first) == 0);
    CHECK(card.entries_count == 1 && card.entries[0].program == &no_text &&
          card.entries[0].threads == 7 && card.entries[0].module == &modules[0]);
    // What the driver was given is the text of that entry as card_ptx()
    // writes it, which asks the function of the program once more.
    const size_t bytes = ptx_of(&no_text, "three", 7, expected);

    CHECK(built.count == 2);
    digest_of(digest, expected, bytes);
    CHECK(driver.image_bytes == bytes);
    CHECK_BYTES(driver.image_digest, digest, sizeof digest);

    // The entry is ready, and nothing is described for it again.
    built.count = 0;
    CHECK(card_run(&card, &no_text, "three", 1, 7, first, 3));
    CHECK(logged("(l)", card.context) && built.count == 0 && driver.launched == &functions[0]);
    // In blocks of another size it is another entry, built for those, and
    // so is another entry of the program: each is a text of its own.
    CHECK(card_run(&card, &no_text, "three", 1, 1024, first, 3));
    CHECK(logged("(mfpqqql)", card.context));
    CHECK(built.count == 1 && built.threads == 1024 && driver.function_module == &modules[1]);
    CHECK(driver.image_bytes == texts[1].bytes);
    CHECK(unhex(digest, sizeof digest, texts[1].digest) == sizeof digest);
    CHECK_BYTES(driver.image_digest, digest, sizeof digest);
    driver.parameters = CARD_PARAMETERS;
    CHECK(card_run(&card, &no_text, "sixteen", 1, 1, sixteen, CARD_PARAMETERS));
    CHECK(logged("(mfpqqqqqqqqqqqqqqqql)", card.context));
    CHECK(built.count == 2 && strcmp(built.entry, "sixteen") == 0 && built.threads == 1);
    CHECK(driver.function_module == &modules[2] && driver.image_bytes == texts[2].bytes);
    CHECK(unhex(digest, sizeof digest, texts[2].digest) == sizeof digest);
    CHECK_BYTES(driver.image_digest, digest, sizeof digest);
    CHECK(memcmp(driver.values, sixteen, sizeof sixteen) == 0);
    CHECK(card.entries_count == 3 && card.entries[2].module == &modules[2] && card.failure == 0);
    // The three are ready, each with its own.
    driver.parameters = 3;
    CHECK(card_run(&card, &no_text, "three", 1, 7, first, 3));
    CHECK(logged("(l)", card.context) && driver.launched == &functions[0]);
    CHECK(card_run(&card, &no_text, "three", 1, 1024, first, 3));
    CHECK(logged("(l)", card.context) && driver.launched == &functions[1]);

    // The card fails over each call in turn, the first of them the one
    // that is given the text. Whoever has an entry described after that
    // is not kept waiting: the description was given back.
    for (size_t c = 0; c < COUNT(failures); c++) {
        start();
        open_card(&card, 0);
        driver.parameters = 3;
        fail(failures[c].letter, 0, 7);
        CHECK(!card_run(&card, &no_text, "three", 1, 1, first, 3));
        CHECK(logged(failures[c].calls, card.context));
        CHECK(card.failure == 7 && driver.launched == nullptr && card.entries_count == 0);
        CHECK(does_nothing(&card));
        CHECK(spirv_of(&no_text, "three", CARD_THREADS, words) == spirv_entries[0].count);
    }
}

// Opening a card of the SPIR-V kind: what the device says of itself is
// read, and a device is opened with the three features and one queue,
// with lists of commands, a layout for the parameters, and memory that the
// processor reaches. If any of that fails nothing is open, nothing is left
// of what was made, and the object is zeros.
static void test_opened_built(void)
{
    static const struct {
        char letter;
        size_t before;
        const char *calls;
    } failures[] = {
        {'D', 0, "QMD"},
        {'O', 0, "QMDUO" CLOSES},
        {'C', 0, "QMDUOC" CLOSES},
        {'[', 0, "QMDUOC[" CLOSES},
        {'R', 0, "QMDUOC[R" CLOSES},
        {'A', 0, "QMDUOC[RTMAr" CLOSES},
        {'K', 0, "QMDUOC[RTMAKZr" CLOSES},
        {'H', 0, OPENS CLOSES},
    };
    struct card card;
    struct physical *const of = &vulkan.physicals[1];

    start();
    of->name = "a card whose name is longer than the sixty-three letters that are kept of it";
    of->maker = 0x1002;
    memset(&card, 0xa5, sizeof card);
    CHECK(card_open(&card, 3));
    CHECK(logged(OPENS, nullptr));
    CHECK(strlen(card.name) == 63 && memcmp(card.name, of->name, 63) == 0);
    CHECK(card.kind == CARD_SPIRV && card.maker == 0x1002 && card.threads == 1024);
    // All the memory of the kind that pieces are made of.
    CHECK(card.bytes == UINT64_C(8) << 30 && card.failure == 0 && card.entries_count == 0);
    CHECK(card.physical == of && card.device == &opened[0] && card.queue == &queues[0] &&
          card.pool == &pools[0] && card.layout == &layouts[0] && card.context == nullptr);
    for (size_t i = 0; i < CARD_RUNS; i++) {
        CHECK(card.commands[i] == &vulkan.lists[0][i]);
    }
    CHECK(card.commands_used == 0 && !card.commands_open && card.pieces_count == 0);
    CHECK(card.staged == staged && card.staged_step == 64 && card.staged_used == 0 &&
          card.piece_most == UINT64_C(1) << 40);
    // The largest buffer was asked for, the queue is of the family that
    // the card was listed with, and the memory that the processor reaches
    // is 16 MiB of the kind that it reads fast, for copies both ways.
    CHECK(vulkan.chained == 2 && vulkan.made_family == 2);
    CHECK(vulkan.buffer.bytes == 16777216 && vulkan.buffer.usage == 3);
    CHECK(vulkan.allocation.bytes == 16777216 && vulkan.allocation.memory_type == 5 &&
          vulkan.allocation_flags == 0);
    CHECK(card.staging == vulkan.bound && card.staging_memory == vulkan.mapped);

    // Closing destroys all of it, once.
    card_close(&card);
    CHECK(logged(CLOSES, nullptr) && nothing_left());
    CHECK(all_bytes((const uint8_t *)&card, sizeof card, 0));
    card_close(&card);
    CHECK(logged("", nullptr));

    for (size_t c = 0; c < COUNT(failures); c++) {
        start();
        memset(&card, 0xa5, sizeof card);
        fail(failures[c].letter, failures[c].before, -3);
        CHECK(!card_open(&card, 2));
        CHECK(logged(failures[c].calls, nullptr) && nothing_left());
        CHECK(all_bytes((const uint8_t *)&card, sizeof card, 0));
    }

    // The threads of a block are as many as the card has in a block and
    // along its first dimension, and CARD_THREADS at most.
    static const uint32_t threads[][3] = {
        {300, 2048, 300}, {1536, 200, 200}, {128, 128, 128}, {1024, 1025, 1024}, {1025, 1024, 1024},
    };

    for (size_t c = 0; c < COUNT(threads); c++) {
        start();
        vulkan.physicals[0].threads = threads[c][0];
        vulkan.physicals[0].along = threads[c][1];
        vulkan.physicals[0].step = 4096;
        open_built(&card, 2);
        CHECK(card.threads == threads[c][2] && card.staged_step == 4096);
        // Of what the device says after its name nothing is kept.
        CHECK(strcmp(card.name, "a card of Vulkan") == 0 &&
              all_bytes((const uint8_t *)card.name + 16, CARD_NAME_BYTES - 16, 0));
        card_close(&card);
        CHECK(logged(CLOSES, nullptr) && nothing_left());
    }

    // The memory that the processor reaches: of the kind that it reaches
    // and reads fast, and where a buffer may not have that, of one that it
    // reaches; never of one that is kept from it. A card without any is
    // not opened.
    static const struct {
        uint32_t allowed;
        uint32_t type;
        const char *calls;
    } kinds[] = {
        {0x3f, 5, OPENS},
        {0x1f, 3, OPENS},
        {0x38, 5, OPENS},
        {0x17, 0, "QMDUOC[RTMr" CLOSES},
        {0x10, 0, "QMDUOC[RTMr" CLOSES},
        {0, 0, "QMDUOC[RTMr" CLOSES},
    };

    for (size_t c = 0; c < COUNT(kinds); c++) {
        const bool opens = strcmp(kinds[c].calls, OPENS) == 0;

        start();
        vulkan.allowed = kinds[c].allowed;
        memset(&card, 0xa5, sizeof card);
        CHECK(card_open(&card, 2) == opens);
        CHECK(logged(kinds[c].calls, nullptr));
        if (opens) {
            CHECK(vulkan.allocation.memory_type == kinds[c].type);
            card_close(&card);
            CHECK(logged(CLOSES, nullptr));
        }
        CHECK(nothing_left() && all_bytes((const uint8_t *)&card, sizeof card, 0));
    }

    // The memory of a card that has no kind on the card itself is that of
    // its first kind, and a card whose kinds are all kept from the
    // processor's side has none.
    start();
    vulkan.physicals[0].memory.types[2].flags = 2;
    vulkan.physicals[0].memory.types[1].flags = 1 | 32;
    open_built(&card, 2);
    CHECK(card.bytes == UINT64_C(64) << 30);
    card_close(&card);
    CHECK(logged(CLOSES, nullptr) && nothing_left());
    start();
    for (size_t i = 0; i < 6; i++) {
        vulkan.physicals[0].memory.types[i].flags |= 32;
    }
    CHECK(!card_open(&card, 2));
    CHECK(logged("QM", nullptr) && nothing_left());
    CHECK(all_bytes((const uint8_t *)&card, sizeof card, 0));
    start();
    vulkan.physicals[0].memory.types_count = 0;
    CHECK(!card_open(&card, 2));
    CHECK(logged("QM", nullptr) && nothing_left());
    // As many kinds as a device has room for, and all of them kept.
    start();
    vulkan.physicals[0].memory.types_count = 32;
    for (size_t i = 0; i < 32; i++) {
        vulkan.physicals[0].memory.types[i].flags = 1 | 32;
        vulkan.physicals[0].memory.types[i].heap = 0;
    }
    CHECK(!card_open(&card, 2));
    CHECK(logged("QM", nullptr) && nothing_left());
}

// A buffer with memory of its own, as card_vulkan_buffer() makes one for
// the pieces and for the memory that the processor reaches. Memory is
// allocated for a program to reach by its address where the buffer is one
// that programs reach so. Where no buffer comes of it nothing is left,
// whatever was there before, and the answer is the driver's, or that of a
// card without room.
static void test_buffers(void)
{
    static const struct {
        char letter;
        const char *calls;
    } failures[] = {{'R', "R"}, {'A', "RTMAr"}, {'K', "RTMAKZr"}};
    static const uint32_t usages[2][2] = {{0x20000 | 1, 2}, {0x20 | 1, 0}};
    struct card card;
    void *buffer;
    void *memory;

    start();
    open_built(&card, 2);
    for (size_t c = 0; c < COUNT(usages); c++) {
        buffer = nullptr;
        memory = nullptr;
        CHECK(card_vulkan_buffer(&card, &buffer, &memory, 100, usages[c][0], 1, 0) == 0);
        CHECK(logged("RTMAK", nullptr) && vulkan.buffer.usage == usages[c][0] &&
              vulkan.allocation_flags == usages[c][1]);
        CHECK(buffer == vulkan.bound && memory == vulkan.bound->memory);
        card_vulkan.buffer_destroy(card.device, buffer, nullptr);
        card_vulkan.memory_free(card.device, memory, nullptr);
        CHECK(logged("rZ", nullptr));
    }
    for (size_t c = 0; c < COUNT(failures); c++) {
        buffer = &no_use;
        memory = &no_use;
        fail(failures[c].letter, 0, -7);
        CHECK(card_vulkan_buffer(&card, &buffer, &memory, 100, 3, 2, 2) == -7);
        CHECK(logged(failures[c].calls, nullptr) && buffer == nullptr && memory == nullptr);
    }
    // No kind of memory that the buffer may have, and less of its kind
    // than it needs.
    buffer = &no_use;
    memory = &no_use;
    vulkan.allowed = 0;
    CHECK(card_vulkan_buffer(&card, &buffer, &memory, 100, 3, 2, 2) == -2);
    CHECK(logged("RTMr", nullptr) && buffer == nullptr && memory == nullptr);
    vulkan.allowed = UINT32_MAX;
    buffer = &no_use;
    memory = &no_use;
    CHECK(card_vulkan_buffer(&card, &buffer, &memory, (UINT64_C(8) << 30) + 1, 3, 1, 0) == -2);
    CHECK(logged("RTMr", nullptr) && buffer == nullptr && memory == nullptr);
    CHECK(card.failure == 0);
    card_close(&card);
    CHECK(logged(CLOSES, nullptr) && nothing_left());
}

// The bytes that the tests copy: byte i of pattern p.
static uint8_t pattern(size_t p, size_t i)
{
    return (uint8_t)(17 * p + 3 * i + (i >> 8) + 1);
}

static void pattern_fill(uint8_t *bytes, size_t p, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        bytes[i] = pattern(p, i);
    }
}

static bool pattern_is(const uint8_t *bytes, size_t p, size_t count)
{
    bool same = true;

    for (size_t i = 0; i < count; i++) {
        same &= bytes[i] == pattern(p, i);
    }
    return same;
}

// The pieces of a card of the SPIR-V kind: each is a buffer with memory of
// its own on the card, at the address that the driver gives it.
static void test_pieces(void)
{
    struct card card;
    struct card_memory memory = {5, 5};
    struct card_memory second;

    start();
    open_built(&card, 2);
    CHECK(card_allocate(&card, &memory, 1000));
    CHECK(logged("RTMAKG", nullptr));
    // A buffer that is copied from and to, and that programs reach by its
    // address; its memory is of the kind on the card that is not kept
    // from the processor's side, as much as the buffer needs.
    CHECK(vulkan.buffer.bytes == 1000 && vulkan.buffer.usage == 0x20023);
    CHECK(vulkan.allocation.bytes == 1024 && vulkan.allocation.memory_type == 2 &&
          vulkan.allocation_flags == 2);
    CHECK(memory.bytes == 1000 && memory.address == address_of(vulkan.bound));
    CHECK(card.pieces_count == 1 && card.pieces[0].address == memory.address &&
          card.pieces[0].bytes == 1000 && card.pieces[0].buffer == vulkan.bound &&
          card.pieces[0].memory == vulkan.bound->memory);
    // No bytes take no call.
    second = memory;
    CHECK(card_allocate(&card, &second, 0));
    CHECK(logged("", nullptr) && second.address == 0 && second.bytes == 0);
    card_free(&card, second);
    CHECK(logged("", nullptr));

    // A second piece, and the first freed: the queue is waited for, and
    // the second is still the piece that it was.
    CHECK(card_allocate(&card, &second, 64));
    CHECK(logged("RTMAKG", nullptr) && card.pieces_count == 2);
    struct buffer *const first_buffer = card.pieces[0].buffer;
    struct buffer *const second_buffer = card.pieces[1].buffer;

    card_free(&card, memory);
    CHECK(logged("VrZ", nullptr) && vulkan.destroyed == first_buffer && !first_buffer->live &&
          !first_buffer->memory->live);
    CHECK(card.pieces_count == 1 && card.pieces[0].buffer == second_buffer &&
          card.pieces[0].address == second.address && second_buffer->live);
    card_free(&card, second);
    CHECK(logged("VrZ", nullptr) && card.pieces_count == 0 && !second_buffer->live);
    CHECK(card.failure == 0);

    // Where a buffer may not have memory on the card, it has other memory.
    vulkan.allowed = 0x3b;
    CHECK(card_allocate(&card, &memory, 64));
    CHECK(logged("RTMAKG", nullptr) && vulkan.allocation.memory_type == 0);
    card_free(&card, memory);
    CHECK(logged("VrZ", nullptr));
    vulkan.allowed = UINT32_MAX;

    // No room: a piece larger than the largest buffer, which takes no
    // call; one whose memory is more than all of its kind; and the answers
    // of a driver that has no memory, beside the card or on it. None of
    // them is a failure, and nothing is left of the piece.
    static const struct {
        char letter;
        int answer;
        const char *calls;
    } full[] = {
        {'R', -1, "R"},      {'R', -2, "R"},           {'A', -1, "RTMAr"},
        {'A', -2, "RTMAr"},  {'K', -1, "RTMAKZr"},     {'K', -2, "RTMAKZr"},
    };

    memory = (struct card_memory){5, 5};
    CHECK(!card_allocate(&card, &memory, (UINT64_C(1) << 40) + 1));
    CHECK(logged("", nullptr) && memory.address == 0 && memory.bytes == 0);
    CHECK(!card_allocate(&card, &memory, (UINT64_C(8) << 30) + 1));
    CHECK(logged("RTMr", nullptr) && card.failure == 0);
    for (size_t c = 0; c < COUNT(full); c++) {
        memory = (struct card_memory){5, 5};
        fail(full[c].letter, 0, full[c].answer);
        CHECK(!card_allocate(&card, &memory, 64));
        CHECK(logged(full[c].calls, nullptr) && memory.address == 0 && memory.bytes == 0);
        CHECK(card.failure == 0 && card.pieces_count == 0);
    }
    // As much as all of the kind, and as much as the largest buffer.
    CHECK(card_allocate(&card, &memory, UINT64_C(8) << 30));
    CHECK(logged("RTMAKG", nullptr));
    card_free(&card, memory);
    CHECK(logged("VrZ", nullptr));
    vulkan.physicals[0].memory.heaps[0].bytes = UINT64_C(1) << 41;
    CHECK(card_allocate(&card, &memory, UINT64_C(1) << 40));
    CHECK(logged("RTMAKG", nullptr));
    card_free(&card, memory);
    CHECK(logged("VrZ", nullptr));

    // As many pieces as a card keeps, and then no more, which is no
    // failure either.
    static struct card_memory pieces[CARD_PIECES];
    bool allocated = true;

    for (size_t i = 0; i < CARD_PIECES; i++) {
        allocated &= card_allocate(&card, &pieces[i], 64 + i);
        allocated &= logged("RTMAKG", nullptr);
    }
    CHECK(allocated && card.pieces_count == CARD_PIECES);
    memory = (struct card_memory){5, 5};
    CHECK(!card_allocate(&card, &memory, 64));
    CHECK(logged("", nullptr) && memory.address == 0 && card.failure == 0);
    // One of the middle is freed, and the last takes its place.
    struct buffer *const middle = card.pieces[100].buffer;

    card_free(&card, pieces[100]);
    CHECK(logged("VrZ", nullptr) && vulkan.destroyed == middle);
    CHECK(card.pieces_count == CARD_PIECES - 1 &&
          card.pieces[100].address == pieces[CARD_PIECES - 1].address &&
          card.pieces[100].bytes == 64 + CARD_PIECES - 1);
    CHECK(card_allocate(&card, &pieces[100], 64));
    CHECK(logged("RTMAKG", nullptr) && card.pieces_count == CARD_PIECES);

    // Closing frees every piece.
    char calls[LOG] = "W";

    for (size_t i = 0; i < CARD_PIECES; i++) {
        strcat(calls, "rZ");
    }
    strcat(calls, "rZ]oX");
    card_close(&card);
    CHECK(logged(calls, nullptr) && nothing_left());
}

// Copies to a card of the SPIR-V kind and from it. Bytes on their way to
// the card are taken at once, to the memory that the processor reaches,
// each behind those before; they are copied on when the queue gets the
// list, and a read is what waits for that.
static void test_copies(void)
{
    struct card card;
    struct card_memory memory;
    struct card_memory second;
    uint8_t bytes[300];
    uint8_t back[300];

    start();
    open_built(&card, 2);
    CHECK(card_allocate(&card, &memory, 1000) && card_allocate(&card, &second, 2000));
    CHECK(logged("RTMAKGRTMAKG", nullptr));
    struct buffer *const buffer = card.pieces[0].buffer;
    struct buffer *const other_buffer = card.pieces[1].buffer;

    // The first write begins a list. Whole steps are noted, and the bytes
    // lie where the copy takes them from.
    pattern_fill(bytes, 1, 60);
    CHECK(card_write(&card, memory, bytes, 60));
    CHECK(logged("B|J=", nullptr));
    CHECK(vulkan.flushed.offset == 0 && vulkan.flushed.bytes == 64);
    CHECK(vulkan.copied_count == 1 && vulkan.copied[0].from == card.staging &&
          vulkan.copied[0].to == buffer && vulkan.copied[0].region.from == 0 &&
          vulkan.copied[0].region.to == 0 && vulkan.copied[0].region.bytes == 60);
    CHECK(pattern_is(staged, 1, 60) && all_bytes(staged + 60, 68, 0x5c));
    CHECK(card.commands_used == 1 && card.commands_open && card.staged_used == 64);
    // The bytes of the caller are no longer needed.
    memset(bytes, 0, sizeof bytes);

    // The next ones go to the same list, behind the first: to a part of
    // another piece, a step and one byte.
    pattern_fill(bytes, 2, 65);
    CHECK(card_write(&card, card_part(second, 10, 100), bytes, 65));
    CHECK(logged("|J=", nullptr));
    CHECK(vulkan.flushed.offset == 64 && vulkan.flushed.bytes == 128);
    CHECK(vulkan.copied_count == 2 && vulkan.copied[1].to == other_buffer &&
          vulkan.copied[1].region.from == 64 && vulkan.copied[1].region.to == 10 &&
          vulkan.copied[1].region.bytes == 65);
    CHECK(pattern_is(staged + 64, 2, 65) && card.staged_used == 192 && card.commands_used == 1);
    // Just a step.
    pattern_fill(bytes, 3, 64);
    CHECK(card_write(&card, card_part(memory, 936, 64), bytes, 64));
    CHECK(logged("|J=", nullptr));
    CHECK(vulkan.flushed.offset == 192 && vulkan.flushed.bytes == 64 && card.staged_used == 256);
    CHECK(vulkan.copied[2].region.from == 192 && vulkan.copied[2].region.to == 936);
    // Nothing is on the card yet. No bytes take no call.
    CHECK(all_bytes(buffer->store, 1000, 0) && all_bytes(other_buffer->store, 2000, 0));
    CHECK(card_write(&card, memory, nullptr, 0) && card_read(&card, nullptr, memory, 0));
    CHECK(logged("", nullptr));

    // A read ends the list, hands it over and waits; what comes back is
    // fetched in whole steps.
    memset(back, 0, sizeof back);
    CHECK(card_read(&card, back, card_part(second, 5, 100), 80));
    CHECK(logged("|=NSVj", nullptr));
    CHECK(vulkan.copied_count == 4 && vulkan.copied[3].from == other_buffer &&
          vulkan.copied[3].to == card.staging && vulkan.copied[3].region.from == 5 &&
          vulkan.copied[3].region.to == 256 && vulkan.copied[3].region.bytes == 80);
    CHECK(vulkan.fetched.offset == 256 && vulkan.fetched.bytes == 128);
    CHECK(all_bytes(back, 5, 0) && pattern_is(back + 5, 2, 65) && all_bytes(back + 70, 230, 0));
    CHECK(pattern_is(buffer->store, 1, 60) && pattern_is(buffer->store + 936, 3, 64));
    CHECK(card.commands_used == 0 && !card.commands_open && card.staged_used == 0);

    // With no list open a read begins one, and the bytes pass through the
    // start of the memory.
    memset(back, 0, sizeof back);
    CHECK(card_read(&card, back, memory, 61));
    CHECK(logged("B|=NSVj", nullptr));
    CHECK(vulkan.copied[4].region.from == 0 && vulkan.copied[4].region.to == 0 &&
          vulkan.fetched.offset == 0 && vulkan.fetched.bytes == 64);
    CHECK(pattern_is(back, 1, 60) && back[60] == 0 && back[61] == 0);

    // Of two writes to the same bytes the later one stays, and a wait
    // carries both out.
    pattern_fill(bytes, 4, 200);
    CHECK(card_write(&card, card_part(memory, 100, 200), bytes, 200));
    pattern_fill(bytes, 5, 100);
    CHECK(card_write(&card, card_part(memory, 250, 100), bytes, 100));
    CHECK(logged("B|J=|J=", nullptr) && card.staged_used == 256 + 128);
    CHECK(card_wait(&card));
    CHECK(logged("NSV", nullptr) && card.staged_used == 0 && !card.commands_open);
    CHECK(pattern_is(buffer->store + 100, 4, 150) && pattern_is(buffer->store + 250, 5, 100));
    CHECK(card_wait(&card));
    CHECK(logged("V", nullptr));

    // A piece that is freed while a list is open: the list is handed over
    // first.
    pattern_fill(bytes, 6, 10);
    CHECK(card_write(&card, memory, bytes, 10));
    card_free(&card, second);
    CHECK(logged("B|J=NSVrZ", nullptr) && pattern_is(buffer->store, 6, 10));
    CHECK(card.pieces_count == 1 && card.failure == 0);
    card_close(&card);
    CHECK(logged("WrZrZ]oX", nullptr) && nothing_left());

    // A step of 4096 bytes: every write takes whole steps of the memory.
    start();
    vulkan.physicals[0].step = 4096;
    open_built(&card, 2);
    CHECK(card_allocate(&card, &memory, 1000));
    pattern_fill(bytes, 7, 1);
    CHECK(card_write(&card, memory, bytes, 1));
    CHECK(card_write(&card, card_part(memory, 1, 999), bytes, 1));
    CHECK(logged("RTMAKGB|J=|J=", nullptr));
    CHECK(vulkan.flushed.offset == 4096 && vulkan.flushed.bytes == 4096 &&
          card.staged_used == 8192);
    memset(back, 0, sizeof back);
    CHECK(card_read(&card, back, memory, 2));
    CHECK(logged("|=NSVj", nullptr) && vulkan.fetched.offset == 8192 &&
          vulkan.fetched.bytes == 4096);
    CHECK(back[0] == pattern(7, 0) && back[1] == pattern(7, 0) && back[2] == 0);
    card_close(&card);
    CHECK(logged("WrZrZ]oX", nullptr) && nothing_left());
}

// A card of the SPIR-V kind with a piece, and with the memory that bytes
// pass through full of bytes on their way to it.
static void open_full(struct card *card, struct card_memory *memory, const uint8_t *bytes)
{
    start();
    open_built(card, 2);
    CHECK(card_allocate(card, memory, CARD_STAGING));
    CHECK(card_write(card, *memory, bytes, CARD_STAGING));
    CHECK(logged("RTMAKGB|J=", nullptr) && card->staged_used == CARD_STAGING);
}

// More bytes than the memory that the processor reaches has room for: the
// queue is waited for when it is full, and the bytes go on from its start.
static void test_copies_long(void)
{
    enum : size_t { LONG = CARD_STAGING + 100 };
    static uint8_t bytes[LONG + 1];
    static uint8_t back[LONG + 1];
    struct card card;
    struct card_memory memory;
    struct card_memory small;

    static_assert(CARD_STAGING == 16777216);
    start();
    open_built(&card, 2);
    CHECK(card_allocate(&card, &memory, LONG + 4096) && card_allocate(&card, &small, 128));
    CHECK(logged("RTMAKGRTMAKG", nullptr));
    struct buffer *const small_buffer = card.pieces[1].buffer;

    for (size_t i = 0; i < LONG; i++) {
        bytes[i] = pattern(8, i % 65521);
    }
    // All of the memory, and then the rest.
    CHECK(card_write(&card, card_part(memory, 7, LONG), bytes, LONG));
    CHECK(logged("B|J=NSVB|J=", nullptr));
    CHECK(vulkan.copied_count == 2 && vulkan.copied[0].region.from == 0 &&
          vulkan.copied[0].region.to == 7 && vulkan.copied[0].region.bytes == 16777216 &&
          vulkan.copied[1].region.from == 0 && vulkan.copied[1].region.to == 16777223 &&
          vulkan.copied[1].region.bytes == 100);
    CHECK(vulkan.flushed.offset == 0 && vulkan.flushed.bytes == 128 && card.staged_used == 128);
    CHECK(memcmp(staged, bytes + CARD_STAGING, 100) == 0 &&
          memcmp(staged + 128, bytes + 128, CARD_STAGING - 128) == 0);
    CHECK(all_bytes(staged + CARD_STAGING, 64, 0x5c));
    CHECK(card_wait(&card));
    CHECK(logged("NSV", nullptr));

    // Behind bytes that are on their way: what is left of the memory, all
    // of it, and the rest.
    vulkan.copied_count = 0;
    CHECK(card_write(&card, small, bytes, 1));
    CHECK(card_write(&card, memory, bytes, LONG));
    CHECK(logged("B|J=|J=NSVB|J=", nullptr));
    CHECK(vulkan.copied_count == 3 && vulkan.copied[1].region.from == 64 &&
          vulkan.copied[1].region.to == 0 && vulkan.copied[1].region.bytes == 16777152 &&
          vulkan.copied[2].region.from == 0 && vulkan.copied[2].region.to == 16777152 &&
          vulkan.copied[2].region.bytes == 164);
    CHECK(vulkan.flushed.offset == 0 && vulkan.flushed.bytes == 192 && card.staged_used == 192);
    CHECK(memcmp(staged, bytes + CARD_STAGING - 64, 164) == 0);
    // Just as much as is left makes no wait, and the next write waits
    // before it takes a place.
    CHECK(card_wait(&card));
    CHECK(card_write(&card, small, bytes, 1));
    CHECK(card_write(&card, memory, bytes, CARD_STAGING - 64));
    CHECK(logged("NSVB|J=|J=", nullptr) && card.staged_used == CARD_STAGING);
    CHECK(card_write(&card, small, bytes + 5, 3));
    CHECK(logged("NSVB|J=", nullptr) && card.staged_used == 64);
    CHECK(memcmp(staged, bytes + 5, 3) == 0);
    CHECK(card_wait(&card));
    CHECK(logged("NSV", nullptr) && memcmp(small_buffer->store, bytes + 5, 3) == 0);

    // A read of as much: part by part, each waited for. What the driver
    // of the tests keeps of the piece is its start, so the bytes that come
    // back are what lies in the memory that they pass through.
    vulkan.copied_count = 0;
    memset(staged, 0x21, CARD_STAGING);
    memset(back, 0, sizeof back);
    CHECK(card_read(&card, back, card_part(memory, 7, LONG), LONG));
    CHECK(logged("B|=NSVjB|=NSVj", nullptr));
    CHECK(vulkan.copied_count == 2 && vulkan.copied[0].region.from == 7 &&
          vulkan.copied[0].region.to == 0 && vulkan.copied[0].region.bytes == 16777216 &&
          vulkan.copied[1].region.from == 16777223 && vulkan.copied[1].region.to == 0 &&
          vulkan.copied[1].region.bytes == 100);
    CHECK(vulkan.fetched.offset == 0 && vulkan.fetched.bytes == 128);
    CHECK(all_bytes(back, LONG, 0x21) && back[LONG] == 0);
    // Behind bytes that are on their way to the card.
    vulkan.copied_count = 0;
    CHECK(card_write(&card, small, bytes, 65));
    CHECK(card_read(&card, back, memory, CARD_STAGING));
    CHECK(logged("B|J=|=NSVjB|=NSVj", nullptr));
    CHECK(vulkan.copied[1].region.to == 128 && vulkan.copied[1].region.bytes == 16777088 &&
          vulkan.copied[2].region.from == 16777088 && vulkan.copied[2].region.to == 0 &&
          vulkan.copied[2].region.bytes == 128);
    CHECK(card.failure == 0 && card.staged_used == 0);
    card_close(&card);
    CHECK(logged("WrZrZrZ]oX", nullptr) && nothing_left());

    // A read that finds the memory full waits as a write does, before it
    // takes a place. What the driver of the tests keeps of the piece is
    // still zeros.
    open_full(&card, &memory, bytes);
    memset(back, 0x77, 200);
    CHECK(card_read(&card, back, memory, 100));
    CHECK(logged("NSVB|=NSVj", nullptr));
    CHECK(vulkan.copied_count == 2 && vulkan.copied[1].region.from == 0 &&
          vulkan.copied[1].region.to == 0 && vulkan.copied[1].region.bytes == 100);
    CHECK(vulkan.fetched.offset == 0 && vulkan.fetched.bytes == 128);
    CHECK(all_bytes(back, 100, 0) && all_bytes(back + 100, 100, 0x77));
    card_close(&card);
    CHECK(logged("WrZrZ]oX", nullptr) && nothing_left());
    // The card fails over that wait, of a write and of a read.
    for (size_t c = 0; c < 2; c++) {
        open_full(&card, &memory, bytes);
        fail('V', 0, -4);
        CHECK(!(c == 0 ? card_write(&card, memory, bytes, 1) : card_read(&card, back, memory, 1)));
        CHECK(logged("NSV", nullptr) && card.failure == -4);
        CHECK(does_nothing(&card));
        card_close(&card);
        CHECK(logged("WrZrZ]oX", nullptr) && nothing_left());
    }
}

// Running an entry on a card of the SPIR-V kind. The first run of an entry
// in blocks of a size has it described and makes a pipeline of its module;
// after that the card has it ready. A run is the commands that bind the
// pipeline, give the parameters and run the blocks, row by row, and the
// list goes to the queue at once.
static void test_run_built(void)
{
    static const uint64_t first[4] = {11, 22, 33, 44};
    static const uint64_t second[4] = {55, 66, 77, 88};
    // The blocks of a run, and the rows that they make: whole rows, and
    // the blocks of a last row that is not whole.
    static const struct {
        size_t blocks;
        uint32_t rows;
        uint32_t beyond;
    } runs[] = {
        {1, 0, 1},     {65534, 0, 65534}, {65535, 1, 0},          {65536, 1, 1},
        {131070, 2, 0}, {131073, 2, 3},   {CARD_BLOCKS, 32768, 32767},
    };
    static const struct {
        char letter;
        const char *calls;
        size_t entries;
    } failures[] = {
        {'L', "L", 0},          {'{', "L{k", 0},        {'B', "L{kB", 1},
        {'N', "L{kB|#$*N", 1},  {'S', "L{kB|#$*NS", 1},
    };
    static uint32_t words[CARD_SPIRV_WORDS];
    char name[] = "every";
    struct card card;

    start();
    open_built(&card, 3);
    built.count = 0;
    CHECK(card_run(&card, &program, "every", 5, 96, first, 4));
    CHECK(logged("L{kB|#$*NS", nullptr));
    CHECK(built.count == 1 && strcmp(built.entry, "every") == 0 && built.threads == 96);
    // The module that the driver was given is the entry as card_spirv()
    // writes it, which asks the function of the program once more.
    CHECK(spirv_of(&program, "every", 96, words) == vulkan.words_count &&
          memcmp(words, vulkan.words, vulkan.words_count * 4) == 0);
    CHECK(built.count == 2);
    built.count = 1;
    CHECK(card.entries_count == 1 && card.entries[0].program == &program &&
          strcmp(card.entries[0].name, "every") == 0 && card.entries[0].threads == 96 &&
          card.entries[0].module == nullptr && card.entries[0].function == &pipelines[0]);
    CHECK(vulkan.modules_live == 0 && vulkan.pipeline_live[0]);
    // The parameters, and zeros for those that the entry does not have.
    CHECK(vulkan.ran_count == 1 && vulkan.ran[0].pipeline == &pipelines[0]);
    CHECK(memcmp(vulkan.ran[0].values, first, sizeof first) == 0 &&
          all_bytes((const uint8_t *)&vulkan.ran[0].values[4], 96, 0));
    CHECK(vulkan.ran[0].first[0] == 0 && vulkan.ran[0].first[1] == 0 &&
          vulkan.ran[0].first[2] == 0 && vulkan.ran[0].count[0] == 5 &&
          vulkan.ran[0].count[1] == 1 && vulkan.ran[0].count[2] == 1);
    CHECK(card.commands_used == 1 && !card.commands_open);

    // Again, with the name at another address: nothing is described.
    CHECK(card_run(&card, &program, name, 7, 96, second, 4));
    CHECK(logged("B|#$*NS", nullptr) && built.count == 1);
    CHECK(vulkan.ran_count == 2 && vulkan.ran[1].pipeline == &pipelines[0] &&
          memcmp(vulkan.ran[1].values, second, sizeof second) == 0 &&
          vulkan.ran[1].count[0] == 7);
    // In blocks of another size it is another entry, and so is the entry
    // of that name in another program, and another entry of the program.
    CHECK(card_run(&card, &program, "every", 1, 128, first, 4));
    CHECK(logged("L{kB|#$*NS", nullptr) && built.count == 2 && built.threads == 128);
    CHECK(card_run(&card, &other, "every", 1, 96, first, 4));
    CHECK(logged("L{kB|#$*NS", nullptr) && built.count == 3);
    CHECK(card_run(&card, &program, "three", 1, 96, first, 3));
    CHECK(logged("L{kB|#$*NS", nullptr) && built.count == 4 &&
          strcmp(built.entry, "three") == 0);
    CHECK(card_run(&card, &program, "none", 1, 1, nullptr, 0));
    CHECK(logged("L{kB|#$*NS", nullptr) && built.count == 5 && card.entries_count == 5);
    CHECK(all_bytes((const uint8_t *)vulkan.ran[5].values, 128, 0));
    // Each of the five is ready. The lists of the card are all used by
    // now, so the queue is waited for before the next begins.
    CHECK(card.commands_used == 6);
    CHECK(card_run(&card, &program, "every", 1, 128, first, 4));
    CHECK(card_run(&card, &other, "every", 1, 96, first, 4));
    CHECK(logged("B|#$*NSB|#$*NS", nullptr) && card.commands_used == CARD_RUNS);
    CHECK(vulkan.ran[6].pipeline == &pipelines[1] && vulkan.ran[7].pipeline == &pipelines[2]);
    vulkan.ran_count = 0;
    CHECK(card_run(&card, &program, "three", 1, 96, second, 3));
    CHECK(logged("VB|#$*NS", nullptr) && card.commands_used == 1 && built.count == 5);
    CHECK(vulkan.ran[0].pipeline == &pipelines[3] && vulkan.ran[0].values[2] == 77 &&
          vulkan.ran[0].values[3] == 0);
    CHECK(card_run(&card, &program, "none", 1, 1, nullptr, 0));
    CHECK(card_run(&card, &program, "every", 1, 96, first, 4));
    CHECK(logged("B|#$*NSB|#$*NS", nullptr) && vulkan.ran[1].pipeline == &pipelines[4] &&
          vulkan.ran[2].pipeline == &pipelines[0]);
    CHECK(card.entries_count == 5 && card.failure == 0 && built.count == 5);

    // What lies behind the entries that a card has is none of them.
    card.entries[5] = (struct card_entry){&third, "none", 1, nullptr, &pipelines[20]};
    CHECK(card_run(&card, &third, "none", 1, 1, nullptr, 0));
    CHECK(logged("L{kB|#$*NS", nullptr) && card.entries_count == 6 &&
          card.entries[5].function == &pipelines[5]);

    // A run behind bytes that are on their way to the card is of their
    // list, and they are there when it runs.
    struct card_memory memory;
    uint8_t bytes[8];

    CHECK(card_allocate(&card, &memory, 64));
    pattern_fill(bytes, 9, 8);
    CHECK(card_write(&card, memory, bytes, 8));
    CHECK(logged("RTMAKGB|J=", nullptr));
    struct buffer *const buffer = card.pieces[0].buffer;

    CHECK(all_bytes(buffer->store, 8, 0));
    CHECK(card_run(&card, &program, "none", 1, 1, nullptr, 0));
    CHECK(logged("|#$*NS", nullptr) && pattern_is(buffer->store, 9, 8));
    CHECK(card.staged_used == 64 && !card.commands_open);
    // As many parameters as an entry takes.
    static const uint64_t sixteen[CARD_PARAMETERS] = {
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
    };

    vulkan.ran_count = 0;
    CHECK(card_run(&card, &program, "sixteen", 1, 1, sixteen, CARD_PARAMETERS));
    CHECK(logged("L{kB|#$*NS", nullptr) && card.entries_count == 7);
    CHECK(vulkan.ran_count == 1 && memcmp(vulkan.ran[0].values, sixteen, sizeof sixteen) == 0);
    // Closing destroys the pipelines.
    card_close(&card);
    CHECK(logged("W}}}}}}}rZrZ]oX", nullptr) && nothing_left());

    // The rows of a run.
    for (size_t c = 0; c < COUNT(runs); c++) {
        start();
        open_built(&card, 2);
        CHECK(card_run(&card, &program, "none", runs[c].blocks, 1, nullptr, 0));
        CHECK(logged(runs[c].rows != 0 && runs[c].beyond != 0 ? "L{kB|#$**NS" : "L{kB|#$*NS",
                     nullptr));
        const struct ran *ran = &vulkan.ran[0];

        if (runs[c].rows != 0) {
            CHECK(ran->first[0] == 0 && ran->first[1] == 0 && ran->first[2] == 0 &&
                  ran->count[0] == 65535 && ran->count[1] == runs[c].rows && ran->count[2] == 1);
            ran++;
        }
        if (runs[c].beyond != 0) {
            CHECK(ran->first[0] == 0 && ran->first[1] == runs[c].rows && ran->first[2] == 0 &&
                  ran->count[0] == runs[c].beyond && ran->count[1] == 1 && ran->count[2] == 1);
            ran++;
        }
        CHECK((size_t)(ran - vulkan.ran) == vulkan.ran_count);
        card_close(&card);
        CHECK(logged("W}rZ]oX", nullptr) && nothing_left());
    }

    // The card fails over each call in turn. The module is destroyed
    // whatever became of the pipeline, and an entry is ready once its
    // pipeline is made.
    for (size_t c = 0; c < COUNT(failures); c++) {
        start();
        open_built(&card, 2);
        fail(failures[c].letter, 0, -7);
        CHECK(!card_run(&card, &program, "three", 1, 1, first, 3));
        CHECK(logged(failures[c].calls, nullptr));
        CHECK(card.failure == -7 && card.entries_count == failures[c].entries);
        CHECK(vulkan.ran_count == 0 && vulkan.modules_live == 0);
        CHECK(does_nothing(&card));
        card_close(&card);
        CHECK(logged(failures[c].entries != 0 ? "W}rZ]oX" : CLOSES, nullptr) && nothing_left());
    }
}

// A card of the SPIR-V kind fails over any call that its driver answers
// with an error, and does nothing after that but be closed. What is a
// card without room in an allocation is an error everywhere else.
static void test_failed_built(void)
{
    static const struct {
        int what;
        char letter;
        size_t before;
        int answer;
        const char *calls;
    } cases[] = {
        // An allocation.
        {0, 'R', 0, -3, "R"},
        {0, 'A', 0, -3, "RTMAr"},
        {0, 'K', 0, -3, "RTMAKZr"},
        {0, 'R', 0, 1, "R"},
        // A piece freed, with a list open: the piece stays until the card
        // is closed.
        {1, 'N', 0, -4, "N"},
        {1, 'S', 0, -4, "NS"},
        {1, 'V', 0, -4, "NSV"},
        {1, 'V', 0, -1, "NSV"},
        // A write behind another, and one that finds all lists used.
        {2, 'J', 0, -4, "|J"},
        {3, 'V', 0, -2, "V"},
        {3, 'B', 0, -4, "VB"},
        {3, 'J', 0, 5, "VB|J"},
        // A read, behind a write and with no list open.
        {4, 'N', 0, -4, "|=N"},
        {4, 'S', 0, -4, "|=NS"},
        {4, 'V', 0, -4, "|=NSV"},
        {4, 'j', 0, -4, "|=NSVj"},
        {6, 'B', 0, -4, "B"},
        // A wait.
        {5, 'N', 0, -4, "N"},
        {5, 'S', 0, -1, "NS"},
        {5, 'V', 0, -2, "NSV"},
    };

    for (size_t c = 0; c < COUNT(cases); c++) {
        struct card card;
        struct card_memory memory;
        struct card_memory second = {5, 5};
        uint8_t bytes[8] = {0};
        bool came;

        start();
        open_built(&card, 2);
        CHECK(card_allocate(&card, &memory, 64));
        CHECK(card_write(&card, memory, bytes, 8));
        if (cases[c].what == 3) {
            // All lists of the card handed to the queue.
            for (size_t i = 0; i < CARD_RUNS; i++) {
                CHECK(card_run(&card, &program, "none", 1, 1, nullptr, 0));
            }
            CHECK(card.commands_used == CARD_RUNS && !card.commands_open);
        }
        if (cases[c].what == 6) {
            CHECK(card_wait(&card));
        }
        forget();
        fail(cases[c].letter, cases[c].before, cases[c].answer);
        switch (cases[c].what) {
        case 0:
            came = card_allocate(&card, &second, 64) || second.address != 0 || second.bytes != 0;
            break;
        case 1:
            card_free(&card, memory);
            came = card.pieces_count != 1;
            break;
        case 2:
        case 3:
            came = card_write(&card, memory, bytes, 8);
            break;
        case 4:
        case 6:
            came = card_read(&card, bytes, memory, 8);
            break;
        default:
            came = card_wait(&card);
            break;
        }
        if (came || !logged(cases[c].calls, nullptr) || card.failure != cases[c].answer) {
            printf("case %zu of the failures\n", c);
            CHECK(false);
        }
        // Nothing comes of any function after that, and the piece stays
        // until the card is closed.
        CHECK(!card_allocate(&card, &second, 64) && !card_write(&card, memory, bytes, 8) &&
              !card_read(&card, bytes, memory, 8) && !card_wait(&card) &&
              !card_run(&card, &program, "none", 1, 1, nullptr, 0));
        card_free(&card, memory);
        CHECK(logged("", nullptr) && card.failure == cases[c].answer);
        card_close(&card);
        CHECK(nothing_left());
        forget();
    }
}

// The calls that are refused: a card that the drivers have not, a number
// of parameters that the entry does not declare, an entry whose parameters
// are not of 64 bits, one entry more than a card keeps, a program that the
// kind of the card cannot run, memory that is no piece of the card.
struct refused {
    size_t index;
    size_t count;
    const char *entry;
    const struct card_program *program;
    struct card card;
    struct card_memory memory;
    size_t bytes;
};

static void run_open(void *argument)
{
    const struct refused *const refused = argument;
    struct card card;

    if (!card_open(&card, refused->index)) {
        abort();
    }
}

static void run_entry(void *argument)
{
    struct refused *const refused = argument;
    const uint64_t parameters[CARD_PARAMETERS] = {0};

    if (!card_run(&refused->card, refused->program, refused->entry, 1, 1, parameters,
                  refused->count)) {
        abort();
    }
}

static void run_free(void *argument)
{
    struct refused *const refused = argument;

    card_free(&refused->card, refused->memory);
}

static void run_write(void *argument)
{
    struct refused *const refused = argument;
    const uint8_t bytes[64] = {0};

    if (!card_write(&refused->card, refused->memory, bytes, refused->bytes)) {
        abort();
    }
}

static void run_read(void *argument)
{
    struct refused *const refused = argument;
    uint8_t bytes[64];

    if (!card_read(&refused->card, bytes, refused->memory, refused->bytes)) {
        abort();
    }
}

static void test_refused(void)
{
    static const char *const names[CARD_ENTRIES + 1] = {
        "n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9", "n10", "n11", "n12", "n13",
        "n14", "n15", "n16", "n17", "n18", "n19", "n20", "n21", "n22", "n23", "n24", "n25", "n26",
        "n27", "n28", "n29", "n30", "n31", "n32",
    };
    static const struct card_program no_text = {.build = build};
    static const struct card_program no_function = {.ptx = text};
    static const struct card_program nothing = {0};
    struct refused refused = {.index = 3, .count = 3, .entry = "one", .program = &program};

    start();
    CHECK(!check_aborts(run_open, &refused));
    refused.index = 4;
    CHECK(check_aborts(run_open, &refused));

    open_card(&refused.card, 0);
    driver.parameters = 3;
    CHECK(!check_aborts(run_entry, &refused));
    driver.parameters = 2;
    CHECK(check_aborts(run_entry, &refused));
    driver.parameters = 4;
    CHECK(check_aborts(run_entry, &refused));
    driver.parameters = 3;
    driver.parameter_bytes = 4;
    CHECK(check_aborts(run_entry, &refused));
    driver.parameter_bytes = 16;
    CHECK(check_aborts(run_entry, &refused));
    driver.parameter_bytes = 8;
    // As many parameters as an entry takes, and one more.
    driver.parameters = CARD_PARAMETERS;
    refused.count = CARD_PARAMETERS;
    CHECK(!check_aborts(run_entry, &refused));
    driver.parameters = CARD_PARAMETERS + 1;
    refused.count = CARD_PARAMETERS + 1;
    CHECK(check_aborts(run_entry, &refused));
    driver.parameters = 3;
    refused.count = 3;
    // A program with a text alone, and one with a function alone, which
    // is given as many parameters as the entry reads that the function
    // describes; a program that has neither.
    refused.program = &no_function;
    CHECK(!check_aborts(run_entry, &refused));
    refused.program = &no_text;
    refused.entry = "three";
    CHECK(!check_aborts(run_entry, &refused));
    driver.parameters = 2;
    refused.count = 2;
    CHECK(check_aborts(run_entry, &refused));
    driver.parameters = 4;
    refused.count = 4;
    CHECK(check_aborts(run_entry, &refused));
    driver.parameters = 3;
    refused.count = 3;
    refused.program = &nothing;
    CHECK(check_aborts(run_entry, &refused));
    refused.entry = "one";
    refused.program = &program;

    // As many entries as a card keeps, and then one more. Those that it
    // has stay ready.
    driver.parameters = 0;
    refused.count = 0;
    for (size_t i = 0; i < CARD_ENTRIES; i++) {
        CHECK(card_run(&refused.card, &program, names[i], 1, 1, nullptr, 0));
        CHECK(logged(i == 0 ? "(mfpl)" : "(fpl)", refused.card.context));
    }
    CHECK(refused.card.entries_count == CARD_ENTRIES);
    refused.entry = names[CARD_ENTRIES];
    CHECK(check_aborts(run_entry, &refused));
    refused.entry = names[CARD_ENTRIES - 1];
    CHECK(!check_aborts(run_entry, &refused));
    CHECK(card_run(&refused.card, &program, names[0], 1, 1, nullptr, 0));
    CHECK(logged("(l)", refused.card.context) && driver.launched == &functions[0]);
    CHECK(refused.card.failure == 0);

    // A card of the SPIR-V kind: an entry is given as many parameters as
    // it reads, and its program has a function that describes it.
    start();
    open_built(&refused.card, 2);
    refused.entry = "three";
    refused.count = 3;
    CHECK(!check_aborts(run_entry, &refused));
    refused.count = 2;
    CHECK(check_aborts(run_entry, &refused));
    refused.count = 4;
    CHECK(check_aborts(run_entry, &refused));
    refused.entry = "sixteen";
    refused.count = CARD_PARAMETERS;
    CHECK(!check_aborts(run_entry, &refused));
    refused.count = CARD_PARAMETERS + 1;
    CHECK(check_aborts(run_entry, &refused));
    refused.entry = "three";
    refused.count = 3;
    refused.program = &no_function;
    CHECK(check_aborts(run_entry, &refused));
    refused.program = &nothing;
    CHECK(check_aborts(run_entry, &refused));
    refused.program = &no_text;
    CHECK(!check_aborts(run_entry, &refused));

    // Memory that is a piece of the card, a part of one, and what is not:
    // an address that no piece has, and bytes beyond the end of a piece.
    struct card_memory memory;
    struct card_memory second;

    CHECK(card_allocate(&refused.card, &memory, 40) && card_allocate(&refused.card, &second, 64));
    forget();
    static const struct {
        uint64_t from;
        size_t bytes;
        size_t copied;
        bool refused;
    } parts[] = {
        {0, 40, 40, false},  {0, 40, 1, false},   {39, 1, 1, false},  {8, 32, 32, false},
        {0, 41, 41, true},   {1, 40, 40, true},   {40, 1, 1, true},   {41, 1, 1, true},
        {8, 33, 33, true},
    };

    for (size_t c = 0; c < COUNT(parts); c++) {
        refused.memory = (struct card_memory){memory.address + parts[c].from, parts[c].bytes};
        refused.bytes = parts[c].copied;
        CHECK(check_aborts(run_write, &refused) == parts[c].refused);
        CHECK(check_aborts(run_read, &refused) == parts[c].refused);
    }
    refused.memory = (struct card_memory){memory.address - 1, 40};
    refused.bytes = 1;
    CHECK(check_aborts(run_write, &refused) && check_aborts(run_read, &refused));
    // Only a whole piece is freed.
    refused.memory = memory;
    CHECK(!check_aborts(run_free, &refused));
    refused.memory = second;
    CHECK(!check_aborts(run_free, &refused));
    refused.memory = (struct card_memory){memory.address, 39};
    CHECK(check_aborts(run_free, &refused));
    refused.memory = (struct card_memory){memory.address + 1, 39};
    CHECK(check_aborts(run_free, &refused));
    refused.memory = (struct card_memory){second.address + 64, 40};
    CHECK(check_aborts(run_free, &refused));
    // A piece that was freed is none: it is not freed again, and nothing
    // is copied to it or from it.
    card_free(&refused.card, second);
    CHECK(logged("VrZ", nullptr) && refused.card.pieces_count == 1);
    refused.memory = second;
    refused.bytes = 1;
    CHECK(check_aborts(run_free, &refused));
    CHECK(check_aborts(run_write, &refused) && check_aborts(run_read, &refused));
    CHECK(refused.card.failure == 0);
    // Nor does a card with as many pieces as it keeps free one that it
    // does not have: it looks no further than its last piece.
    bool allocated = true;

    while (refused.card.pieces_count < CARD_PIECES) {
        allocated &= card_allocate(&refused.card, &second, 64);
        forget();
    }
    refused.memory = (struct card_memory){1, 64};
    CHECK(allocated && check_aborts(run_free, &refused));
    CHECK(refused.card.failure == 0);
    card_close(&refused.card);
}

void test_card_parts(void)
{
    // An entry is described before the drivers are started: it takes none
    // of them.
    test_described();
    test_misused();
    test_taken();
#if defined(CARD_LIBRARIES)
    test_started();
    test_listed();
    test_listed_built();
#endif
    test_text();
    test_spirv();
    test_ptx_marks();
    test_ptx();
    test_ptx_refused();
    test_most();
    test_opened();
    test_memory();
    test_failed();
    test_run();
    test_run_text();
    test_opened_built();
    test_buffers();
    test_pieces();
    test_copies();
    test_copies_long();
    test_run_built();
    test_failed_built();
    test_refused();
}
