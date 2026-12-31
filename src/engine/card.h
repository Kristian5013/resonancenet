// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CARD_H
#define CARD_H

#include <stddef.h>
#include <stdint.h>

// Graphics cards: which of them the machine has, the memory of a card, and
// the programs that run on one.
//
// Whatever a card computes for this library the processor computes as
// well, to the same bytes: a card only gets there sooner. What a module
// has for the cards lies with the back ends, in cuda and in vulkan. Here is
// what every such module needs: the cards, memory on a card, and a way to
// run a program there.
//
// There are two kinds of card, and a kind is known by the language of its
// programs. NVIDIA's cards of the RTX 50 series run programs in PTX, the
// assembly language of their driver, which is the one way to their tensor
// cores; they are reached through the library that the driver installs.
// Every other card runs programs in SPIR-V and is reached through Vulkan,
// which the drivers of all vendors implement: a card that has version 1.3
// of it and numbers of 64 bits. The libraries are looked for when the
// cards are first counted. Nothing of them is needed to build this code,
// and a machine without them has no cards.
//
// A program is what a module has for the cards. It is written once, as a
// function of the module that describes an entry by the functions of
// card_code.h, in the language of no card. Each kind of card has code of
// its own that writes the description out in the language of the kind.
// Beside the function a program may have a text in PTX of its own, for
// what PTX alone reaches, the tensor cores: a card of the PTX kind then
// runs that text. Either is made ready when an entry is first run on a
// card, and kept. A program is told from another by its address, and an
// entry of it by its name: the program and the name stay where they are,
// and as they are, while a card that ran them is open.
//
// A card fails when its driver reports what the caller could not have
// avoided: a program that it does not translate, a fault of the card. A
// card that has failed does nothing more, and every function returns false
// for it until it is closed. A program that was started may fail later,
// while the caller goes on: what it wrote is good once a function that
// waits for it has returned true.
//
// A program that reads or writes where its card has no memory fails more
// than that card. On a card of the PTX kind the driver is at an end for
// the process then: every such card of the process fails, and none opens
// again while the process runs. On a card of the SPIR-V kind nothing is
// promised, and what happens is up to its driver: the card may fail, the
// program may go on with what it found there, and a driver that computes
// on the processor may end the process.
//
// One thread at a time works with a card that is open; two cards may be at
// work in two threads at once. The drivers allocate memory of their own
// and have threads of their own.

enum : size_t {
    // The longest name of a card, the zero at its end included.
    CARD_NAME_BYTES = 64,
    // The entries that a card keeps ready to run, those of all programs
    // together. An entry in blocks of another size counts as another.
    CARD_ENTRIES = 32,
    // The most parameters that an entry takes.
    CARD_PARAMETERS = 16,
    // The most threads in a block, and the most blocks in a run.
    CARD_THREADS = 1024,
    CARD_BLOCKS = INT32_MAX,
    // For a card of the SPIR-V kind: the pieces of its memory that are
    // allocated at a time, and the programs that are under way at a time.
    CARD_PIECES = 256,
    CARD_RUNS = 8,
};

// The kinds of card.
enum card_kind : unsigned {
    CARD_PTX = 1u << 0,
    CARD_SPIRV = 1u << 1,
};

// With CARD_SPIRV, for card_limit(): what computes the programs on the
// processor is a card as well.
enum : unsigned { CARD_SOFTWARE = 1u << 2 };

// A maker of cards, by the number that PCI has for it.
enum : uint32_t { CARD_NVIDIA = 0x10de };

// A piece of the memory of a card.
struct card_memory {
    // Where it lies: the address at which the programs of the card read
    // and write it.
    uint64_t address;
    size_t bytes;
};

// An entry while its program describes it (card_code.h).
struct card_code;

// A program.
struct card_program {
    // The text of the program in PTX, or null. A card of the PTX kind runs
    // the text where there is one, and what the function describes where
    // there is none.
    const char *ptx;
    // Describes the entry of the given name, for blocks of so many
    // threads, or null: then the program is for the cards of the PTX kind
    // alone. It knows every name that it is asked for.
    void (*build)(struct card_code *code, const char *entry, size_t threads);
};

// An entry of a program, ready to run on a card in blocks of `threads`
// threads.
struct card_entry {
    const struct card_program *program;
    const char *name;
    size_t threads;
    void *module;
    void *function;
};

// A piece that a card of the SPIR-V kind has allocated.
struct card_piece {
    uint64_t address;
    size_t bytes;
    void *buffer;
    void *memory;
};

// A card that is open. card_open() fills it; only `name`, `bytes`, `kind`,
// `maker`, `threads` and `failure` are for the caller to read.
struct card {
    // What the driver calls the card.
    char name[CARD_NAME_BYTES];
    // All the memory of the card, in bytes, whoever has it in use.
    size_t bytes;
    enum card_kind kind;
    // Who made the card: the number that PCI has for the maker. A program
    // may be laid out for the cards of one.
    uint32_t maker;
    // The most threads that a block has on this card: CARD_THREADS, or
    // fewer on a card of the SPIR-V kind, of which each takes 128.
    size_t threads;
    // Zero, or what the driver answered when the card failed.
    int failure;
    struct card_entry entries[CARD_ENTRIES];
    size_t entries_count;
    // What a card of the PTX kind has open.
    void *context;
    // What a card of the SPIR-V kind has open: the device and its queue;
    // the lists of commands, of which the first `commands_used` may be
    // under way, the last of these still open for more commands where
    // `commands_open` says so; the memory that bytes pass through on
    // their way to the card and from it, where the processor has it, the
    // step in which the driver takes note of bytes there, and how much of
    // it the copies that may be under way pass through; the largest
    // piece; and the pieces that are allocated.
    void *physical;
    void *device;
    void *queue;
    void *pool;
    void *layout;
    void *commands[CARD_RUNS];
    size_t commands_used;
    bool commands_open;
    void *staging;
    void *staging_memory;
    void *staged;
    uint64_t staged_step;
    uint64_t staged_used;
    uint64_t piece_most;
    struct card_piece pieces[CARD_PIECES];
    size_t pieces_count;
};

// Which cards the machine is taken to have: those of the given kinds. A
// card of the RTX 50 series is one of the PTX kind where that kind is
// among them, and one of the SPIR-V kind where it is not. Without a call
// the kinds are both, and nothing that computes on the processor.
//
// Call it before the cards are first counted. After that it changes
// nothing.
void card_limit(unsigned kinds);

// The number of cards that the machine has. It stays what it is while the
// process runs. The cards of the PTX kind come first.
size_t card_count(void);

// Opens the card of the given index, which is below card_count(). Returns
// false if the driver does not give the card out, as when another process
// has taken it for itself; then nothing is open.
[[nodiscard]] bool card_open(struct card *card, size_t index);

// Closes a card that card_open() opened, when the programs that were
// started on it have ended. All memory that was allocated on it is free
// again.
void card_close(struct card *card);

// Allocates bytes of the memory of a card. Returns false if the card has
// not that many left, which does it no harm, or if it has failed; the
// piece is then one of no bytes. A card of the SPIR-V kind has no more
// left when CARD_PIECES pieces are allocated, and none for a piece above
// the largest that its driver makes. What new memory holds is not defined.
// A piece of no bytes is allocated without taking anything.
[[nodiscard]] bool card_allocate(struct card *card, struct card_memory *memory, size_t bytes);

// Frees a piece that card_allocate() gave, when the programs that were
// started before have ended.
void card_free(struct card *card, struct card_memory memory);

// The part of a piece that starts `at` bytes into it and has `bytes`
// bytes, all of them within the piece.
[[nodiscard]] struct card_memory card_part(struct card_memory memory, size_t at, size_t bytes);

// Copies bytes to the start of a piece of the memory of a card, and from
// the start of one. The piece has at least that many. Both come after the
// programs that were started before them, and card_read() waits for them.
//
// card_write() has taken the bytes when it returns. A card of the SPIR-V
// kind may copy them later: they are in the piece for every program and
// every copy that comes after, and if the card fails over them, a later
// call returns false for it.
[[nodiscard]] bool card_write(struct card *card, struct card_memory to, const void *from,
                              size_t bytes);
[[nodiscard]] bool card_read(struct card *card, void *to, struct card_memory from,
                             size_t bytes);

// Starts an entry of a program that the kind of the card can run: `blocks`
// blocks of `threads` threads each, up to CARD_BLOCKS and the threads of
// the card. Every parameter of an entry is 64 bits wide, and `count` is
// the number of them that the entry declares, CARD_PARAMETERS at most.
//
// The call does not wait for the program to end, though on a card of the
// SPIR-V kind it waits for those before it when CARD_RUNS of them may be
// under way. Programs run one after another in the order in which they
// were started. A card runs CARD_ENTRIES different entries at most while
// it is open.
[[nodiscard]] bool card_run(struct card *card, const struct card_program *program,
                            const char *entry, size_t blocks, size_t threads,
                            const uint64_t *parameters, size_t count);

// Waits until the programs that were started have ended.
[[nodiscard]] bool card_wait(struct card *card);

#endif
