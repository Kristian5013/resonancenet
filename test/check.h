// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef TEST_CHECK_H
#define TEST_CHECK_H

#include <stddef.h>
#include <stdint.h>

// The checks tests are made of. A failed check prints where it is and the
// test carries on, so one run reports every failure.

extern unsigned long check_count;
extern unsigned long check_failures;

void check_true(bool condition, const char *expression, const char *file, int line);
void check_bytes(const uint8_t *actual, const uint8_t *expected, size_t len,
                 const char *expression, const char *file, int line);

#define CHECK(condition) check_true(condition, #condition, __FILE__, __LINE__)

// Checks that two byte strings of the given length are equal, and prints
// both if they are not.
#define CHECK_BYTES(actual, expected, len)                                                         \
    check_bytes(actual, expected, len, #actual " == " #expected, __FILE__, __LINE__)

// Decodes a string of hexadecimal digits into out and returns the number
// of bytes. The string must describe at most `capacity` whole bytes.
size_t unhex(uint8_t *out, size_t capacity, const char *hex);

// Fills out with the bytes every test hashes prefixes of: byte i is
// 167 * i + 13 modulo 256. The scripts that write the known answers use
// the same pattern.
void fill_pattern(uint8_t *out, size_t len);

// Whether each of len bytes has the given value.
bool all_bytes(const uint8_t *bytes, size_t len, uint8_t value);

// What a call left on the stack: the bytes from the lowest one it wrote to
// up to the frame it was made from, in the order of memory, so the last of
// them lies right below that frame. `frame` is the address that this frame
// had on the stack, by which a call that noted an address of its own finds
// in `bytes` what it left there.
struct stack_use {
    const uint8_t *bytes;
    size_t len;
    uintptr_t frame;
};

// Calls run(argument) on a stack of its own and returns what the call left
// there, read before anything else ran on that stack. The result is valid
// until the next call.
struct stack_use check_stack(void (*run)(void *), void *argument);

// Whether a call left any of the given bytes on the stack: 8 of them in a
// row, from a multiple of 8 into them, anywhere on the stack.
bool check_stack_holds(struct stack_use use, const uint8_t *bytes, size_t len);

// Whether run(argument) ends in abort(), which is how a failed assertion
// ends. The call is made in a process of its own, so nothing that it does
// stays.
bool check_aborts(void (*run)(void *), void *argument);

// Whole pages of memory, `bytes` bytes at least, with sixteen pages on
// either side that the process may not touch. `*len` is how many bytes
// there are. From the first such memory on, a read or a write where the
// process has no access ends the tests, with a line that says so.
uint8_t *check_fenced(size_t bytes, size_t *len);
void check_unfenced(uint8_t *memory, size_t len);

// Reads up to 512 bytes at an address, if this process has them to read.
// Where it has not, nothing is read and nothing ends: the system is asked
// for the bytes, and it refuses.
bool check_peek(uint8_t *to, uintptr_t address, size_t len);

// A piece of `bytes` bytes in memory that check_fenced() gave: up against
// the pages behind it that may not be touched, or with `before` against
// those before it. A piece of no bytes is no memory, and lies nowhere.
struct check_piece {
    uint8_t *at;
    uint8_t *memory;
    size_t len;
};

struct check_piece check_piece(size_t bytes, bool before);
void check_piece_free(struct check_piece *piece);

// Whether the memory of a card is memory of this process: a piece lies
// here at its address, with its bytes, whatever is written to it. It does
// where the programs are computed on the processor, and there a program
// that reads or writes beside a piece of the tests between such pages ends
// them.
struct card;
bool check_card_here(struct card *card);

// The number of graphics cards that the tests work with, which are the
// first so many of card.h. It is the number that the machine has, unless
// RESONANCENET_CARDS in the environment gives one. That says how many the
// tests are to find: with none they leave the cards alone, the driver
// too, and of any other number a card that is missing or does not open
// fails a check. Without it a mistake that finds no card would pass.
//
// RESONANCENET_CARD_KINDS in the environment gives the kinds of card that
// the machine is taken to have, as the number that card_limit() takes. With
// 6 every card is one of the SPIR-V kind, and what computes the programs on
// the processor is a card as well: so the programs in SPIR-V run on the
// cards that have programs in PTX, and on a machine without a card. A
// program that is computed on the processor reads and writes the memory of
// this process, and one that does so where the process has no access ends
// the tests, with a line that says so.
size_t check_cards(void);

// Whether the registers that cpu_wipe() clears hold zero, as far as they
// can be read without being changed first: on x86-64 the vector and mask
// registers. True where cpu_wipe() clears no register.
bool check_registers(void);

#endif
