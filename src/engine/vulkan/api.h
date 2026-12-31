// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CARD_VULKAN_API_H
#define CARD_VULKAN_API_H

#include "engine/card_backend.h"

#include <stddef.h>
#include <stdint.h>

// Vulkan, as far as it is used here. Its structures are declared as it
// lays them out where an address has 64 bits, under names of this file;
// whatever it knows by a handle is a pointer here. Most structures begin
// with the number of their kind and with a pointer to a structure that
// adds to them.

struct card_vulkan_application {
    uint32_t type;
    const void *next;
    const char *name;
    uint32_t version;
    const char *engine;
    uint32_t engine_version;
    uint32_t api;
};

struct card_vulkan_instance_info {
    uint32_t type;
    const void *next;
    uint32_t flags;
    const struct card_vulkan_application *application;
    uint32_t layers_count;
    const char *const *layers;
    uint32_t extensions_count;
    const char *const *extensions;
};

enum : size_t {
    // The bytes of what a device says of itself, a structure of some
    // hundred members, and where in it the few lie that are read: the
    // version of Vulkan, what kind of device it is, its name, the most
    // threads of a block and the most along its first dimension, and the
    // step in which the processor's writes to mapped memory are noted.
    CARD_VULKAN_PROPERTIES_BYTES = 824,
    CARD_VULKAN_AT_API_VERSION = 0,
    CARD_VULKAN_AT_VENDOR_ID = 8,
    CARD_VULKAN_AT_DEVICE_TYPE = 16,
    CARD_VULKAN_AT_DEVICE_NAME = 20,
    CARD_VULKAN_AT_MAX_COMPUTE_WORK_GROUP_INVOCATIONS = 528,
    CARD_VULKAN_AT_MAX_COMPUTE_WORK_GROUP_SIZE = 532,
    CARD_VULKAN_AT_NON_COHERENT_ATOM_SIZE = 792,
    // The features of a device are flags in three structures, of which
    // the longest has this many, and the three that are asked for: numbers
    // of 64 bits in the first structure, memory by its address in the one
    // of version 1.2, the product of bytes in that of 1.3.
    CARD_VULKAN_FLAGS = 55,
    CARD_VULKAN_SHADER_INT64 = 40,
    CARD_VULKAN_BUFFER_DEVICE_ADDRESS = 38,
    CARD_VULKAN_SHADER_INTEGER_DOT_PRODUCT = 13,
};

struct card_vulkan_properties {
    alignas(uint64_t) uint8_t bytes[CARD_VULKAN_PROPERTIES_BYTES];
};

struct card_vulkan_properties2 {
    uint32_t type;
    void *next;
    struct card_vulkan_properties properties;
};

// Added to the properties: the bytes that the device is known by.
struct card_vulkan_id {
    uint32_t type;
    void *next;
    uint8_t device[CARD_ID_BYTES];
    uint8_t driver[CARD_ID_BYTES];
    uint8_t local[8];
    uint32_t mask;
    uint32_t local_valid;
};

// Added to the properties: the bytes of the largest buffer.
struct card_vulkan_largest {
    uint32_t type;
    void *next;
    uint64_t bytes;
};

// Each of the three structures of features is no longer than this one.
struct card_vulkan_features {
    uint32_t type;
    void *next;
    uint32_t flags[CARD_VULKAN_FLAGS];
};

struct card_vulkan_family {
    uint32_t flags;
    uint32_t count;
    uint32_t timestamp_bits;
    uint32_t granularity[3];
};

struct card_vulkan_memory {
    uint32_t types_count;
    struct {
        uint32_t flags;
        uint32_t heap;
    } types[32];
    uint32_t heaps_count;
    struct {
        uint64_t bytes;
        uint32_t flags;
    } heaps[16];
};

struct card_vulkan_queue_info {
    uint32_t type;
    const void *next;
    uint32_t flags;
    uint32_t family;
    uint32_t count;
    const float *priorities;
};

struct card_vulkan_device_info {
    uint32_t type;
    const void *next;
    uint32_t flags;
    uint32_t queues_count;
    const struct card_vulkan_queue_info *queues;
    uint32_t layers_count;
    const char *const *layers;
    uint32_t extensions_count;
    const char *const *extensions;
    const void *features;
};

struct card_vulkan_pool_info {
    uint32_t type;
    const void *next;
    uint32_t flags;
    uint32_t family;
};

struct card_vulkan_commands_info {
    uint32_t type;
    const void *next;
    void *pool;
    uint32_t level;
    uint32_t count;
};

struct card_vulkan_begin_info {
    uint32_t type;
    const void *next;
    uint32_t flags;
    const void *inheritance;
};

struct card_vulkan_submit {
    uint32_t type;
    const void *next;
    uint32_t waits_count;
    const void *waits;
    const uint32_t *wait_stages;
    uint32_t commands_count;
    void *const *commands;
    uint32_t signals_count;
    const void *signals;
};

struct card_vulkan_buffer_info {
    uint32_t type;
    const void *next;
    uint32_t flags;
    uint64_t bytes;
    uint32_t usage;
    uint32_t sharing;
    uint32_t families_count;
    const uint32_t *families;
};

struct card_vulkan_requirements {
    uint64_t bytes;
    uint64_t alignment;
    uint32_t types;
};

struct card_vulkan_allocate_info {
    uint32_t type;
    const void *next;
    uint64_t bytes;
    uint32_t memory_type;
};

// Added to an allocation: flags of the memory.
struct card_vulkan_allocate_flags {
    uint32_t type;
    const void *next;
    uint32_t flags;
    uint32_t devices;
};

struct card_vulkan_address_info {
    uint32_t type;
    const void *next;
    void *buffer;
};

struct card_vulkan_range {
    uint32_t type;
    const void *next;
    void *memory;
    uint64_t offset;
    uint64_t bytes;
};

struct card_vulkan_module_info {
    uint32_t type;
    const void *next;
    uint32_t flags;
    size_t bytes;
    const uint32_t *words;
};

struct card_vulkan_constants {
    uint32_t stages;
    uint32_t offset;
    uint32_t bytes;
};

struct card_vulkan_layout_info {
    uint32_t type;
    const void *next;
    uint32_t flags;
    uint32_t sets_count;
    const void *sets;
    uint32_t constants_count;
    const struct card_vulkan_constants *constants;
};

struct card_vulkan_stage {
    uint32_t type;
    const void *next;
    uint32_t flags;
    uint32_t stage;
    void *module;
    const char *name;
    const void *specialization;
};

struct card_vulkan_pipeline_info {
    uint32_t type;
    const void *next;
    uint32_t flags;
    struct card_vulkan_stage stage;
    void *layout;
    void *base;
    int32_t base_index;
};

struct card_vulkan_copy {
    uint64_t from;
    uint64_t to;
    uint64_t bytes;
};

struct card_vulkan_barrier {
    uint32_t type;
    const void *next;
    uint32_t from;
    uint32_t to;
};

static_assert(sizeof(struct card_vulkan_application) == 48);
static_assert(sizeof(struct card_vulkan_instance_info) == 64);
static_assert(sizeof(struct card_vulkan_properties2) == 840);
static_assert(sizeof(struct card_vulkan_id) == 64);
static_assert(sizeof(struct card_vulkan_largest) == 24);
static_assert(sizeof(struct card_vulkan_features) == 240);
static_assert(sizeof(struct card_vulkan_family) == 24);
static_assert(sizeof(struct card_vulkan_memory) == 520);
static_assert(sizeof(struct card_vulkan_queue_info) == 40);
static_assert(sizeof(struct card_vulkan_device_info) == 72);
static_assert(sizeof(struct card_vulkan_pool_info) == 24);
static_assert(sizeof(struct card_vulkan_commands_info) == 32);
static_assert(sizeof(struct card_vulkan_begin_info) == 32);
static_assert(sizeof(struct card_vulkan_submit) == 72);
static_assert(sizeof(struct card_vulkan_buffer_info) == 56);
static_assert(sizeof(struct card_vulkan_requirements) == 24);
static_assert(sizeof(struct card_vulkan_allocate_info) == 32);
static_assert(sizeof(struct card_vulkan_allocate_flags) == 24);
static_assert(sizeof(struct card_vulkan_address_info) == 24);
static_assert(sizeof(struct card_vulkan_range) == 40);
static_assert(sizeof(struct card_vulkan_module_info) == 40);
static_assert(sizeof(struct card_vulkan_constants) == 12);
static_assert(sizeof(struct card_vulkan_layout_info) == 48);
static_assert(sizeof(struct card_vulkan_stage) == 48);
static_assert(sizeof(struct card_vulkan_pipeline_info) == 96);
static_assert(sizeof(struct card_vulkan_copy) == 24);
static_assert(sizeof(struct card_vulkan_barrier) == 24);

// The functions of Vulkan. Those that return a number return zero, a
// number above it for what is no error, or one below it for an error. No
// function is given an allocator of the caller's.
struct card_vulkan {
    int (*instance_create)(const struct card_vulkan_instance_info *info, const void *allocator,
                           void **instance);
    int (*devices)(void *instance, uint32_t *count, void **devices);
    void (*device_properties)(void *physical, struct card_vulkan_properties *properties);
    void (*device_properties2)(void *physical, struct card_vulkan_properties2 *properties);
    void (*device_features)(void *physical, struct card_vulkan_features *features);
    void (*device_families)(void *physical, uint32_t *count,
                            struct card_vulkan_family *families);
    void (*device_memory)(void *physical, struct card_vulkan_memory *memory);
    int (*device_create)(void *physical, const struct card_vulkan_device_info *info,
                         const void *allocator, void **device);
    void (*device_destroy)(void *device, const void *allocator);
    void (*device_queue)(void *device, uint32_t family, uint32_t index, void **queue);
    int (*device_wait)(void *device);
    int (*queue_wait)(void *queue);
    int (*queue_submit)(void *queue, uint32_t count, const struct card_vulkan_submit *submits,
                        void *fence);
    int (*pool_create)(void *device, const struct card_vulkan_pool_info *info,
                       const void *allocator, void **pool);
    void (*pool_destroy)(void *device, void *pool, const void *allocator);
    int (*commands_allocate)(void *device, const struct card_vulkan_commands_info *info,
                             void **commands);
    int (*commands_begin)(void *commands, const struct card_vulkan_begin_info *info);
    int (*commands_end)(void *commands);
    int (*buffer_create)(void *device, const struct card_vulkan_buffer_info *info,
                         const void *allocator, void **buffer);
    void (*buffer_destroy)(void *device, void *buffer, const void *allocator);
    void (*buffer_requirements)(void *device, void *buffer,
                                struct card_vulkan_requirements *requirements);
    int (*memory_allocate)(void *device, const struct card_vulkan_allocate_info *info,
                           const void *allocator, void **memory);
    void (*memory_free)(void *device, void *memory, const void *allocator);
    int (*buffer_bind)(void *device, void *buffer, void *memory, uint64_t offset);
    uint64_t (*buffer_address)(void *device, const struct card_vulkan_address_info *info);
    int (*memory_map)(void *device, void *memory, uint64_t offset, uint64_t bytes,
                      uint32_t flags, void **mapped);
    int (*memory_flush)(void *device, uint32_t count, const struct card_vulkan_range *ranges);
    int (*memory_invalidate)(void *device, uint32_t count,
                             const struct card_vulkan_range *ranges);
    int (*module_create)(void *device, const struct card_vulkan_module_info *info,
                         const void *allocator, void **module);
    void (*module_destroy)(void *device, void *module, const void *allocator);
    int (*layout_create)(void *device, const struct card_vulkan_layout_info *info,
                         const void *allocator, void **layout);
    void (*layout_destroy)(void *device, void *layout, const void *allocator);
    int (*pipeline_create)(void *device, void *cache, uint32_t count,
                           const struct card_vulkan_pipeline_info *infos,
                           const void *allocator, void **pipelines);
    void (*pipeline_destroy)(void *device, void *pipeline, const void *allocator);
    void (*bind)(void *commands, uint32_t point, void *pipeline);
    void (*push)(void *commands, void *layout, uint32_t stages, uint32_t offset,
                 uint32_t bytes, const void *values);
    void (*dispatch)(void *commands, uint32_t first_x, uint32_t first_y, uint32_t first_z,
                     uint32_t count_x, uint32_t count_y, uint32_t count_z);
    void (*copy)(void *commands, void *from, void *to, uint32_t count,
                 const struct card_vulkan_copy *regions);
    void (*barrier)(void *commands, uint32_t from_stages, uint32_t to_stages, uint32_t flags,
                    uint32_t count, const struct card_vulkan_barrier *barriers,
                    uint32_t buffers_count, const void *buffers, uint32_t images_count,
                    const void *images);
};

// The numbers of Vulkan, under the names that it has for them.

enum : int {
    // More devices than were asked for, which is no error; and the errors
    // of an allocation for which there is no room, beside the card or on
    // it.
    CARD_VULKAN_INCOMPLETE = 5,
    CARD_VULKAN_ERROR_OUT_OF_HOST_MEMORY = -1,
    CARD_VULKAN_ERROR_OUT_OF_DEVICE_MEMORY = -2,
};

enum : uint32_t {
    // Version 1.3 as Vulkan writes a version, and how far up in such a
    // number the bits begin that are zero for Vulkan itself.
    CARD_VULKAN_VERSION_1_3 = 1u << 22 | 3u << 12,
    CARD_VULKAN_VERSION_VARIANT = 29,

    // The kinds of structure.
    CARD_VULKAN_TYPE_APPLICATION_INFO = 0,
    CARD_VULKAN_TYPE_INSTANCE_CREATE_INFO = 1,
    CARD_VULKAN_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    CARD_VULKAN_TYPE_DEVICE_CREATE_INFO = 3,
    CARD_VULKAN_TYPE_SUBMIT_INFO = 4,
    CARD_VULKAN_TYPE_MEMORY_ALLOCATE_INFO = 5,
    CARD_VULKAN_TYPE_MAPPED_MEMORY_RANGE = 6,
    CARD_VULKAN_TYPE_BUFFER_CREATE_INFO = 12,
    CARD_VULKAN_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    CARD_VULKAN_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    CARD_VULKAN_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    CARD_VULKAN_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    CARD_VULKAN_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    CARD_VULKAN_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    CARD_VULKAN_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    CARD_VULKAN_TYPE_MEMORY_BARRIER = 46,
    CARD_VULKAN_TYPE_VULKAN_1_2_FEATURES = 51,
    CARD_VULKAN_TYPE_VULKAN_1_3_FEATURES = 53,
    CARD_VULKAN_TYPE_FEATURES_2 = 1000059000,
    CARD_VULKAN_TYPE_PROPERTIES_2 = 1000059001,
    CARD_VULKAN_TYPE_MEMORY_ALLOCATE_FLAGS_INFO = 1000060000,
    CARD_VULKAN_TYPE_ID_PROPERTIES = 1000071004,
    CARD_VULKAN_TYPE_BUFFER_DEVICE_ADDRESS_INFO = 1000244001,
    CARD_VULKAN_TYPE_MAINTENANCE_4_PROPERTIES = 1000413001,

    // A device that computes on the processor, and a family of queues that
    // takes programs.
    CARD_VULKAN_DEVICE_TYPE_CPU = 4,
    CARD_VULKAN_QUEUE_COMPUTE = 1u << 1,

    // Memory: on the card; where the processor reaches it; where the
    // processor reads it fast; kept from the processor's side altogether.
    CARD_VULKAN_MEMORY_DEVICE_LOCAL = 1u << 0,
    CARD_VULKAN_MEMORY_HOST_VISIBLE = 1u << 1,
    CARD_VULKAN_MEMORY_HOST_CACHED = 1u << 3,
    CARD_VULKAN_MEMORY_PROTECTED = 1u << 5,
    // Memory that a program is to reach by its address.
    CARD_VULKAN_ALLOCATE_DEVICE_ADDRESS = 1u << 1,

    // What a buffer is used for: copied from and to, and read and written
    // by programs at its address.
    CARD_VULKAN_USAGE_TRANSFER_SRC = 1u << 0,
    CARD_VULKAN_USAGE_TRANSFER_DST = 1u << 1,
    CARD_VULKAN_USAGE_STORAGE_BUFFER = 1u << 5,
    CARD_VULKAN_USAGE_SHADER_DEVICE_ADDRESS = 1u << 17,

    // Commands: each list of them is begun anew by itself, and is handed
    // to the queue once.
    CARD_VULKAN_POOL_RESET_COMMAND_BUFFER = 1u << 1,
    CARD_VULKAN_COMMANDS_ONE_TIME_SUBMIT = 1u << 0,

    // Programs: the stage that computes, as that of a module and as one
    // that commands wait for; the stage that copies; a pipeline whose
    // blocks are numbered from another number than zero; where a pipeline
    // that computes is bound.
    CARD_VULKAN_SHADER_STAGE_COMPUTE = 1u << 5,
    CARD_VULKAN_STAGE_COMPUTE_SHADER = 1u << 11,
    CARD_VULKAN_STAGE_TRANSFER = 1u << 12,
    CARD_VULKAN_PIPELINE_DISPATCH_BASE = 1u << 4,
    CARD_VULKAN_BIND_POINT_COMPUTE = 1,

    // What is done to memory: read and written by a program, and by a
    // copy.
    CARD_VULKAN_ACCESS_SHADER_READ = 1u << 5,
    CARD_VULKAN_ACCESS_SHADER_WRITE = 1u << 6,
    CARD_VULKAN_ACCESS_TRANSFER_READ = 1u << 11,
    CARD_VULKAN_ACCESS_TRANSFER_WRITE = 1u << 12,
};

enum : uint64_t {
    // All of a piece of mapped memory.
    CARD_VULKAN_WHOLE_SIZE = UINT64_MAX,
};

#endif
