// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CARD_BACKEND_H
#define CARD_BACKEND_H

#include "engine/card.h"
#include "engine/card_code.h"

#include <stdbit.h>
#include <stddef.h>
#include <stdint.h>

// What card.c shares with the back ends of the cards. There is one for each
// kind of card: that in cuda for the PTX kind, and that in vulkan for the
// SPIR-V kind. It does what card.h offers for the cards of its kind,
// through a library: CUDA, the library of NVIDIA's driver, or the loader of
// Vulkan, which hands every call on to the driver of the card that it is
// for.
//
// Neither library is linked. card.c opens it while the program runs and
// finds its functions by their names. The back end declares them, with the
// structures that they take, so no header of a vendor or of Vulkan is
// needed.
//
// That takes an operating system whose way of opening a library is
// written in card.c, which is Linux. It takes a processor that orders the
// bytes of a number as the cards do, the lowest first, because numbers go
// to a card and come from it as the bytes that they are. And it takes
// addresses of 64 bits, which is what the structures of Vulkan are
// declared for. A machine that lacks any of this has no cards.
#if defined(__linux__) && __STDC_ENDIAN_NATIVE__ == __STDC_ENDIAN_LITTLE__ &&                 \
    UINTPTR_MAX == UINT64_MAX
#define CARD_LIBRARIES
#endif

enum : size_t {
    // The most cards of a machine that are counted.
    CARD_DEVICES = 64,
    // The bytes by which a device is known to every driver that reaches
    // it.
    CARD_ID_BYTES = 16,
};

// A card of the machine: its kind, and what its driver knows it by. For
// one of the PTX kind that is a number, with the bytes by which Vulkan
// knows the same card; for one of the SPIR-V kind, a device and the family
// of its queues that takes the programs.
struct card_device {
    enum card_kind kind;
    int number;
    uint8_t id[CARD_ID_BYTES];
    void *physical;
    uint32_t family;
};

// The cards of a machine, those of the PTX kind first, each kind in the
// order in which its driver lists them.
struct card_list {
    struct card_device devices[CARD_DEVICES];
    size_t count;
};

// A function of a library: its name there, and where its address goes, as
// a number of bytes into the functions of the back end.
struct card_name {
    const char *name;
    size_t at;
};

struct card_backend {
    // The library, by the name that the system finds it under; and the
    // functions of it that the back end calls: their names, and the
    // structure that card.c fills with their addresses.
    const char *library;
    const struct card_name *names;
    size_t names_count;
    void *functions;
    // Starts the library, whose functions have been found, and adds its
    // cards to the list. What computes on the processor is a card only if
    // `software` says so.
    void (*list)(struct card_list *list, bool software);
    // Opens a card, of which nothing is set yet. Returns false if the
    // driver does not give it out; then nothing is open.
    bool (*open)(struct card *card, const struct card_device *device);
    // What the functions of card.h with these names do, but for what is
    // the same for every kind: card.c has looked at what the caller gave,
    // and no piece and no copy that comes here is one of no bytes. `ready`
    // is the entry as the card has it already, or null.
    void (*close)(struct card *card);
    bool (*allocate)(struct card *card, struct card_memory *memory, size_t bytes);
    void (*free)(struct card *card, struct card_memory memory);
    bool (*write)(struct card *card, struct card_memory to, const void *from, size_t bytes);
    bool (*read)(struct card *card, void *to, struct card_memory from, size_t bytes);
    bool (*run)(struct card *card, const struct card_entry *ready,
                const struct card_program *program, const char *entry, size_t blocks,
                size_t threads, const uint64_t *parameters, size_t count);
    bool (*wait)(struct card *card);
};

extern const struct card_backend card_cuda_backend;
extern const struct card_backend card_vulkan_backend;

// Notes what a driver answered: anything but zero fails the card, and the
// first such answer is kept.
static inline bool card_check(struct card *card, int answer)
{
    if (answer != 0 && card->failure == 0) {
        card->failure = answer;
    }
    return answer == 0;
}

// An entry as its program described it (card_code.h), which the back end
// of a kind writes out in the language of its cards: the steps, in the
// order in which the program added them.

// What a step is: what a function of card_code.h added to the entry.
enum card_code_kind : uint8_t {
    // A number that the entry declares: its low word and its high one.
    CARD_CODE_NUMBER,
    // An operation on the values that it takes; the product of the bytes
    // of two words; the place of the highest bit of a word.
    CARD_CODE_DO,
    CARD_CODE_DOT,
    CARD_CODE_TOP,
    // The parameter of an index; the number of the thread, and that of
    // its block.
    CARD_CODE_PARAMETER,
    CARD_CODE_THREAD,
    CARD_CODE_BLOCK,
    // A variable; what a variable holds; a variable set to a value.
    CARD_CODE_VARIABLE,
    CARD_CODE_GET,
    CARD_CODE_SET,
    // A number of the memory of the card, by its address and an index,
    // and one that is stored there, by those and its value.
    CARD_CODE_LOAD,
    CARD_CODE_STORE,
    // So many words that a block shares; one of them, by the words and an
    // index, and one that is stored, by those and its value.
    CARD_CODE_SHARED,
    CARD_CODE_SHARED_LOAD,
    CARD_CODE_SHARED_STORE,
    // A table: where its words begin among those of the tables of the
    // entry, and how many they are; and a word of a table, by the table
    // and an index.
    CARD_CODE_TABLE,
    CARD_CODE_TABLE_LOAD,
    CARD_CODE_BARRIER,
    // Where a loop begins; its condition, with the number of that step;
    // a condition; and the end of a loop or of a condition, with the
    // number of the step where that began.
    CARD_CODE_LOOP,
    CARD_CODE_WHILE,
    CARD_CODE_IF,
    CARD_CODE_END,
};

// A step. What a step makes, the entry knows by a number: one more than
// the place of the step among the steps.
struct card_code_step {
    enum card_code_kind kind;
    // The type of what the step makes, loads, stores or sets, as
    // enum card_type has it.
    uint8_t type;
    // Of an operation: which it is, as enum card_op has it, and how many
    // values it takes.
    uint8_t op;
    uint8_t count;
    // The loop or the condition that the step lies in: the number of the
    // step where that began, or zero.
    uint16_t within;
    // What the step takes, in the order in which its kind names it above.
    uint32_t values[3];
};

struct card_code {
    struct card_code_step steps[CARD_CODE_STEPS];
    size_t count;
    // The name of the entry, and the threads of its blocks.
    const char *entry;
    size_t threads;
    // The parameters that the entry reads, and the words that its threads
    // share.
    size_t parameters;
    size_t shared;
    // The words of its tables, one table after another.
    uint32_t tables[CARD_TABLES];
    size_t tables_count;
    // The loops and conditions that are open, by the numbers of the steps
    // where they began, and whether a loop among them has its condition.
    uint16_t nest[CARD_CODE_NEST];
    bool tested[CARD_CODE_NEST];
    size_t nested;
};

// Has a program describe an entry for blocks of `threads` threads, from 1
// to CARD_THREADS. One entry is described at a time: the description
// stays until card_code_give(), and a thread that asks for another waits
// until then. What a back end writes out of a description, it writes
// while it has the description.
const struct card_code *card_code_take(const struct card_program *program, const char *entry,
                                       size_t threads);
void card_code_give(void);

#endif
