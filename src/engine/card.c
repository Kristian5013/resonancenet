// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/card.h"

#include "engine/card_backend.h"

#include <assert.h>
#include <stdatomic.h>
#include <string.h>

#if defined(CARD_LIBRARIES)
#include <dlfcn.h>
#include <threads.h>
#endif

// The cards of the machine, and what card.h offers as far as it is the same
// for every kind of card. The rest is up to the back end of the kind.

static const struct card_backend *card_backend(enum card_kind kind)
{
    return kind == CARD_SPIRV ? &card_vulkan_backend : &card_cuda_backend;
}

// Written once, when the libraries are opened, and only read after that.
static struct card_list card_list;

// The kinds of card that are listed.
static atomic_uint card_kinds = CARD_PTX | CARD_SPIRV;

void card_limit(unsigned kinds)
{
    atomic_store_explicit(&card_kinds, kinds, memory_order_relaxed);
}

#if defined(CARD_LIBRARIES)

static once_flag card_started = ONCE_FLAG_INIT;

// The system hands out the address of a function as it does that of an
// object, and C has no conversion from the one to the other: the bytes of
// the address are copied to where the pointer to the function lies.
static_assert(sizeof(void *) == sizeof(int (*)(void)));

// Opens the library of a back end and lists the cards that it drives. One
// that lacks a function which the back end calls drives none. A library
// stays open: neither has a way back from having started.
static void card_load(const struct card_backend *backend, bool software)
{
    void *const library = dlopen(backend->library, RTLD_NOW | RTLD_LOCAL);

    if (library == nullptr) {
        return;
    }
    for (size_t i = 0; i < backend->names_count; i++) {
        void *const address = dlsym(library, backend->names[i].name);

        if (address == nullptr) {
            return;
        }
        memcpy((unsigned char *)backend->functions + backend->names[i].at, &address,
               sizeof address);
    }
    backend->list(&card_list, software);
}

static void card_start(void)
{
    const unsigned kinds = atomic_load_explicit(&card_kinds, memory_order_relaxed);
    const bool software = (kinds & CARD_SOFTWARE) != 0;

    if ((kinds & CARD_PTX) != 0) {
        card_load(&card_cuda_backend, software);
    }
    if ((kinds & CARD_SPIRV) != 0) {
        card_load(&card_vulkan_backend, software);
    }
}

#endif

size_t card_count(void)
{
#if defined(CARD_LIBRARIES)
    call_once(&card_started, card_start);
#endif
    return card_list.count;
}

bool card_open(struct card *card, size_t index)
{
    assert(index < card_count());
    const struct card_device *const device = &card_list.devices[index];

    *card = (struct card){0};
    if (!card_backend(device->kind)->open(card, device)) {
        *card = (struct card){0};
        return false;
    }
    return true;
}

void card_close(struct card *card)
{
    card_backend(card->kind)->close(card);
    *card = (struct card){0};
}

bool card_allocate(struct card *card, struct card_memory *memory, size_t bytes)
{
    *memory = (struct card_memory){0};
    // No driver allocates a piece without bytes.
    if (bytes == 0) {
        return card->failure == 0;
    }
    return card_backend(card->kind)->allocate(card, memory, bytes);
}

void card_free(struct card *card, struct card_memory memory)
{
    if (memory.bytes != 0) {
        card_backend(card->kind)->free(card, memory);
    }
}

struct card_memory card_part(struct card_memory memory, size_t at, size_t bytes)
{
    assert(at <= memory.bytes && bytes <= memory.bytes - at);
    return (struct card_memory){memory.address + at, bytes};
}

bool card_write(struct card *card, struct card_memory to, const void *from, size_t bytes)
{
    assert(bytes <= to.bytes);
    if (bytes == 0) {
        return card->failure == 0;
    }
    return card_backend(card->kind)->write(card, to, from, bytes);
}

bool card_read(struct card *card, void *to, struct card_memory from, size_t bytes)
{
    assert(bytes <= from.bytes);
    if (bytes == 0) {
        return card->failure == 0;
    }
    return card_backend(card->kind)->read(card, to, from, bytes);
}

// The entry of a program that a card has ready for blocks of so many
// threads, or null.
static const struct card_entry *card_ready(const struct card *card,
                                           const struct card_program *program, const char *name,
                                           size_t threads)
{
    for (size_t i = 0; i < card->entries_count; i++) {
        const struct card_entry *const entry = &card->entries[i];

        if (entry->program == program && entry->threads == threads &&
            strcmp(entry->name, name) == 0) {
            return entry;
        }
    }
    return nullptr;
}

bool card_run(struct card *card, const struct card_program *program, const char *entry,
              size_t blocks, size_t threads, const uint64_t *parameters, size_t count)
{
    const struct card_entry *const ready = card_ready(card, program, entry, threads);

    assert(blocks >= 1 && blocks <= CARD_BLOCKS && threads >= 1 && threads <= card->threads);
    assert(count <= CARD_PARAMETERS);
    assert(ready != nullptr || card->entries_count < CARD_ENTRIES);
    return card_backend(card->kind)->run(card, ready, program, entry, blocks, threads, parameters,
                                         count);
}

bool card_wait(struct card *card)
{
    return card_backend(card->kind)->wait(card);
}
