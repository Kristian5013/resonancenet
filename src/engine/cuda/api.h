// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CARD_CUDA_API_H
#define CARD_CUDA_API_H

#include <stddef.h>
#include <stdint.h>

// CUDA, the library of NVIDIA's driver, as far as it is used here.

// Its functions. What they return is zero, or the number of an error. A
// device, a context, a module and a function are known by what the driver
// gives out for them.
struct card_cuda {
    int (*init)(unsigned flags);
    int (*device_count)(int *count);
    int (*device)(int *device, int ordinal);
    int (*device_name)(char *name, int bytes, int device);
    int (*device_bytes)(size_t *bytes, int device);
    int (*device_attribute)(int *value, int attribute, int device);
    int (*device_id)(uint8_t *id, int device);
    int (*context_create)(void **context, unsigned flags, int device);
    int (*context_destroy)(void *context);
    int (*context_push)(void *context);
    int (*context_pop)(void **context);
    int (*context_wait)(void);
    int (*module_load)(void **module, const void *image, unsigned options, int *names,
                       void **values);
    int (*module_function)(void **function, void *module, const char *name);
    int (*function_parameters)(void *function, size_t *count);
    int (*function_parameter)(void *function, size_t index, size_t *offset, size_t *bytes);
    int (*allocate)(uint64_t *address, size_t bytes);
    int (*free)(uint64_t address);
    int (*write)(uint64_t to, const void *from, size_t bytes);
    int (*read)(void *to, uint64_t from, size_t bytes);
    int (*launch)(void *function, unsigned grid_x, unsigned grid_y, unsigned grid_z,
                  unsigned block_x, unsigned block_y, unsigned block_z, unsigned shared_bytes,
                  void *stream, void **parameters, void **extra);
};

enum : int {
    // The error of an allocation for which the card has no room.
    CARD_CUDA_NO_MEMORY = 2,
    // The attributes of a device that say which generation it is of, and
    // what they are for the RTX 50 series.
    CARD_CUDA_GENERATION = 75,
    CARD_CUDA_REVISION = 76,
    CARD_GENERATION = 12,
    CARD_REVISION = 0,
};

#endif
