// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/card.h"

#include "engine/card_code.h"
#include "test/check.h"
#include "test/suites.h"

#include <assert.h>
#include <stdbit.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <threads.h>

// The numbers of the module.
static_assert(CARD_NAME_BYTES == 64 && CARD_ENTRIES == 32 && CARD_PARAMETERS == 16);
static_assert(CARD_THREADS == 1024 && CARD_BLOCKS == 2147483647);
static_assert(CARD_PIECES == 256 && CARD_RUNS == 8 && CARD_SHARED == 16384);
static_assert(CARD_CODE_STEPS == 8192 && CARD_CODE_NEST == 8);
static_assert(CARD_PTX == 1 && CARD_SPIRV == 2 && CARD_SOFTWARE == 4 && CARD_NVIDIA == 0x10de);
static_assert(CARD_BOOL == 0 && CARD_WORD == 1 && CARD_WIDE == 2);

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

enum : size_t {
    // The numbers that the programs of the tests write: one for each
    // thread of the largest block, and then some that no thread writes.
    NUMBERS = CARD_THREADS,
    GUARD = 8,
    // The bytes that the tests of the memory move.
    BYTES = 1000,
    // The blocks in a row of a run on a card of the SPIR-V kind, and more
    // blocks than two rows have.
    ROW = 65535,
    MANY = 2 * ROW + 3,
    // What every thread of the entry "operations" computes.
    RESULTS = 37,
};

enum : uint64_t { UNWRITTEN = 0x5c5c5c5c5c5c5c5c };

// The programs of the tests, in PTX. A thread works on the number of its
// own place among all threads of a run.
#define HEAD                                                                                       \
    ".version 8.8\n"                                                                               \
    ".target sm_120a\n"                                                                            \
    ".address_size 64\n"

#define PLACE                                                                                      \
    ".reg .u32 %thread, %block, %threads;\n"                                                       \
    ".reg .u64 %index, %out, %x, %y, %z;\n"                                                        \
    "mov.u32 %thread, %tid.x;\n"                                                                   \
    "mov.u32 %block, %ctaid.x;\n"                                                                  \
    "mov.u32 %threads, %ntid.x;\n"                                                                 \
    "mad.lo.u32 %thread, %block, %threads, %thread;\n"                                             \
    "cvt.u64.u32 %index, %thread;\n"                                                               \
    "ld.param.u64 %out, [p_out];\n"                                                                \
    "ld.param.u64 %x, [p_x];\n"                                                                    \
    "ld.param.u64 %y, [p_y];\n"                                                                    \
    "shl.b64 %z, %index, 3;\n"                                                                     \
    "add.u64 %out, %out, %z;\n"

#define PARAMETER(k) ", .param .u64 p" #k

#define STORED(k)                                                                                  \
    "ld.param.u64 %x, [p" #k "];\n"                                                                \
    "st.global.u64 [%out+8*" #k "], %x;\n"

#define FIFTEEN(EACH)                                                                              \
    EACH(0) EACH(1) EACH(2) EACH(3) EACH(4) EACH(5) EACH(6) EACH(7) EACH(8) EACH(9) EACH(10)       \
    EACH(11) EACH(12) EACH(13) EACH(14)

static const char program_ptx[] =
    HEAD
    // Number i becomes x + y * i.
    ".visible .entry numbers(.param .u64 p_out, .param .u64 p_x, .param .u64 p_y)\n"
    "{\n"
    PLACE
    "mad.lo.u64 %x, %y, %index, %x;\n"
    "st.global.u64 [%out], %x;\n"
    "ret;\n"
    "}\n"
    // Number i becomes itself times x, and y.
    ".visible .entry changed(.param .u64 p_out, .param .u64 p_x, .param .u64 p_y)\n"
    "{\n"
    PLACE
    "ld.global.u64 %z, [%out];\n"
    "mad.lo.u64 %z, %z, %x, %y;\n"
    "st.global.u64 [%out], %z;\n"
    "ret;\n"
    "}\n"
    // The fifteen parameters after the first become the numbers from the
    // first on.
    ".visible .entry fifteen(.param .u64 p_out" FIFTEEN(PARAMETER) ")\n"
    "{\n"
    ".reg .u64 %out, %x;\n"
    "ld.param.u64 %out, [p_out];\n"
    FIFTEEN(STORED)
    "ret;\n"
    "}\n"
    ".visible .entry nothing()\n"
    "{\n"
    "ret;\n"
    "}\n"
    // Number i becomes the number that it has at x, and what a sum comes
    // to after y turns: the thread reads its number when it has made all
    // of them.
    ".visible .entry late(.param .u64 p_out, .param .u64 p_x, .param .u64 p_y)\n"
    "{\n"
    ".reg .pred %again;\n"
    PLACE
    "add.u64 %x, %x, %z;\n"
    "mov.u64 %z, 1;\n"
    "L_turn:\n"
    "mul.lo.u64 %z, %z, 6364136223846793005;\n"
    "add.u64 %z, %z, 1442695040888963407;\n"
    "sub.u64 %y, %y, 1;\n"
    "setp.ne.u64 %again, %y, 0;\n"
    "@%again bra L_turn;\n"
    "ld.global.u64 %x, [%x];\n"
    "add.u64 %x, %x, %z;\n"
    "st.global.u64 [%out], %x;\n"
    "ret;\n"
    "}\n";

// A second program, with an entry that has the name of one of the first:
// here number i becomes x - y * i.
#define EMPTY(name) ".visible .entry " name "()\n{\nret;\n}\n"

static const char other_ptx[] =
    HEAD
    ".visible .entry numbers(.param .u64 p_out, .param .u64 p_x, .param .u64 p_y)\n"
    "{\n"
    PLACE
    "mul.lo.u64 %y, %y, %index;\n"
    "sub.u64 %x, %x, %y;\n"
    "st.global.u64 [%out], %x;\n"
    "ret;\n"
    "}\n"
    EMPTY("e0") EMPTY("e1") EMPTY("e2") EMPTY("e3") EMPTY("e4") EMPTY("e5") EMPTY("e6")
    EMPTY("e7") EMPTY("e8") EMPTY("e9") EMPTY("e10") EMPTY("e11") EMPTY("e12") EMPTY("e13")
    EMPTY("e14") EMPTY("e15") EMPTY("e16") EMPTY("e17") EMPTY("e18") EMPTY("e19") EMPTY("e20")
    EMPTY("e21") EMPTY("e22") EMPTY("e23") EMPTY("e24") EMPTY("e25");

// The entries of the second program that do nothing.
static const char *const empty[] = {
    "e0", "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10", "e11", "e12", "e13", "e14",
    "e15", "e16", "e17", "e18", "e19", "e20", "e21", "e22", "e23", "e24", "e25",
};

// The same programs as functions describe them, and what those are written
// with: a number of either width, and an operation on one value, on two
// and on three. Calls below are given two values that are computed on the
// spot, and in which order is the compiler's: that decides the numbers of
// the steps of these entries and nothing of what they compute, and no test
// here looks at the steps.
static uint32_t word(struct card_code *code, uint32_t value)
{
    return card_code_number(code, CARD_WORD, value);
}

static uint32_t wide(struct card_code *code, uint64_t value)
{
    return card_code_number(code, CARD_WIDE, value);
}

static uint32_t one(struct card_code *code, enum card_op op, enum card_type type, uint32_t a)
{
    return card_code_do(code, op, type, &a, 1);
}

static uint32_t two(struct card_code *code, enum card_op op, enum card_type type, uint32_t a,
                    uint32_t b)
{
    const uint32_t values[2] = {a, b};

    return card_code_do(code, op, type, values, 2);
}

static uint32_t three(struct card_code *code, enum card_op op, enum card_type type, uint32_t a,
                      uint32_t b, uint32_t c)
{
    const uint32_t values[3] = {a, b, c};

    return card_code_do(code, op, type, values, 3);
}

// The place of a thread among all threads of a run, a wide number.
static uint32_t place(struct card_code *code, size_t threads)
{
    const uint32_t before = two(code, CARD_OP_I_MUL, CARD_WORD, card_code_block(code),
                                word(code, (uint32_t)threads));

    return one(code, CARD_OP_U_CONVERT, CARD_WIDE,
               two(code, CARD_OP_I_ADD, CARD_WORD, before, card_code_thread(code)));
}

static void build_program(struct card_code *code, const char *entry, size_t threads)
{
    if (strcmp(entry, "nothing") == 0) {
        return;
    }
    const uint32_t out = card_code_parameter(code, 0);

    if (strcmp(entry, "fifteen") == 0) {
        for (uint32_t k = 0; k < 15; k++) {
            card_code_store(code, CARD_WIDE, out, word(code, k), card_code_parameter(code, k + 1));
        }
        return;
    }
    const uint32_t x = card_code_parameter(code, 1);
    const uint32_t y = card_code_parameter(code, 2);
    const uint32_t index = place(code, threads);

    if (strcmp(entry, "numbers") == 0) {
        card_code_store(code, CARD_WIDE, out, index,
                        two(code, CARD_OP_I_ADD, CARD_WIDE, x,
                            two(code, CARD_OP_I_MUL, CARD_WIDE, y, index)));
    } else if (strcmp(entry, "changed") == 0) {
        const uint32_t z = card_code_load(code, CARD_WIDE, out, index);

        card_code_store(code, CARD_WIDE, out, index,
                        two(code, CARD_OP_I_ADD, CARD_WIDE,
                            two(code, CARD_OP_I_MUL, CARD_WIDE, z, x), y));
    } else {
        const uint32_t sum = card_code_variable(code, CARD_WIDE);
        const uint32_t left = card_code_variable(code, CARD_WIDE);

        assert(strcmp(entry, "late") == 0);
        card_code_set(code, sum, wide(code, 1));
        card_code_set(code, left, y);
        card_code_loop(code);
        card_code_while(code, two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL,
                                  card_code_get(code, CARD_WIDE, left), wide(code, 0)));
        card_code_set(code, sum,
                      two(code, CARD_OP_I_ADD, CARD_WIDE,
                          two(code, CARD_OP_I_MUL, CARD_WIDE, card_code_get(code, CARD_WIDE, sum),
                              wide(code, UINT64_C(6364136223846793005))),
                          wide(code, UINT64_C(1442695040888963407))));
        card_code_set(code, left,
                      two(code, CARD_OP_I_SUB, CARD_WIDE, card_code_get(code, CARD_WIDE, left),
                          wide(code, 1)));
        card_code_end(code);
        const uint32_t before = card_code_load(code, CARD_WIDE, x, index);

        card_code_store(code, CARD_WIDE, out, index,
                        two(code, CARD_OP_I_ADD, CARD_WIDE, before,
                            card_code_get(code, CARD_WIDE, sum)));
    }
}

static void build_other(struct card_code *code, const char *entry, size_t threads)
{
    if (strcmp(entry, "numbers") != 0) {
        return;
    }
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t x = card_code_parameter(code, 1);
    const uint32_t y = card_code_parameter(code, 2);
    const uint32_t index = place(code, threads);

    card_code_store(code, CARD_WIDE, out, index,
                    two(code, CARD_OP_I_SUB, CARD_WIDE, x,
                        two(code, CARD_OP_I_MUL, CARD_WIDE, y, index)));
}

static const struct card_program program = {.ptx = program_ptx, .build = build_program};
static const struct card_program other = {.ptx = other_ptx, .build = build_other};

// A value that is true as a wide number with one bit set, and zero for one
// that is false.
static uint32_t flag(struct card_code *code, uint32_t condition, unsigned bit)
{
    return three(code, CARD_OP_SELECT, CARD_WIDE, condition, wide(code, UINT64_C(1) << bit),
                 wide(code, 0));
}

static uint32_t either(struct card_code *code, uint32_t a, uint32_t b)
{
    return two(code, CARD_OP_BITWISE_OR, CARD_WIDE, a, b);
}

// A word as a wide number.
static uint32_t widened(struct card_code *code, uint32_t a)
{
    return one(code, CARD_OP_U_CONVERT, CARD_WIDE, a);
}

// Every operation that an entry is described by, on two wide numbers a and
// b that thread i reads at `in`, and on their low words p and q. The
// results are the wide numbers from RESULTS * i on at `out`; operation()
// below says what each is.
static void build_operations(struct card_code *code, size_t threads)
{
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t in = card_code_parameter(code, 1);
    const uint32_t index = place(code, threads);
    const uint32_t narrow = one(code, CARD_OP_U_CONVERT, CARD_WORD, index);
    // The first is read at an index that is a wide number, the second at
    // one that is a word.
    const uint32_t a = card_code_load(code, CARD_WIDE, in,
                                      two(code, CARD_OP_I_MUL, CARD_WIDE, index, wide(code, 2)));
    const uint32_t b = card_code_load(
        code, CARD_WIDE, in,
        two(code, CARD_OP_I_ADD, CARD_WORD,
            two(code, CARD_OP_I_MUL, CARD_WORD, narrow, word(code, 2)), word(code, 1)));
    const uint32_t p = one(code, CARD_OP_U_CONVERT, CARD_WORD, a);
    const uint32_t q = one(code, CARD_OP_U_CONVERT, CARD_WORD, b);
    // No divisor is zero, and no number is shifted by all its bits.
    const uint32_t odd = two(code, CARD_OP_BITWISE_OR, CARD_WIDE, b, wide(code, 1));
    const uint32_t odd_word = two(code, CARD_OP_BITWISE_OR, CARD_WORD, q, word(code, 1));
    const uint32_t by = two(code, CARD_OP_BITWISE_AND, CARD_WORD, q, word(code, 63));
    const uint32_t by_word = two(code, CARD_OP_BITWISE_AND, CARD_WORD, q, word(code, 31));
    const uint32_t less = two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, a, b);
    const uint32_t greater = two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, a, b);
    const uint32_t less_word = two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, p, q);
    uint32_t results[RESULTS];

    results[0] = two(code, CARD_OP_I_ADD, CARD_WIDE, a, b);
    results[1] = two(code, CARD_OP_I_SUB, CARD_WIDE, a, b);
    results[2] = two(code, CARD_OP_I_MUL, CARD_WIDE, a, b);
    results[3] = two(code, CARD_OP_U_DIV, CARD_WIDE, a, odd);
    results[4] = two(code, CARD_OP_U_MOD, CARD_WIDE, a, odd);
    results[5] = two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, a, by);
    results[6] = two(code, CARD_OP_SHIFT_RIGHT_ARITHMETIC, CARD_WIDE, a, by);
    // By a number of bits that is itself a wide number.
    results[7] = two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, a, widened(code, by));
    results[8] = two(code, CARD_OP_BITWISE_OR, CARD_WIDE, a, b);
    results[9] = two(code, CARD_OP_BITWISE_XOR, CARD_WIDE, a, b);
    results[10] = two(code, CARD_OP_BITWISE_AND, CARD_WIDE, a, b);
    results[11] = three(code, CARD_OP_SELECT, CARD_WIDE, less, a, b);
    results[12] = three(code, CARD_OP_SELECT, CARD_WIDE, greater, a, b);
    results[13] = flag(code, two(code, CARD_OP_I_EQUAL, CARD_BOOL, a, b), 0);
    results[13] = either(code, results[13],
                         flag(code, two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, a, b), 1));
    results[13] = either(code, results[13], flag(code, less, 2));
    results[13] = either(code, results[13], flag(code, greater, 3));
    results[13] = either(
        code, results[13],
        flag(code, two(code, CARD_OP_LOGICAL_OR, CARD_BOOL, less, less_word), 4));
    results[13] = either(
        code, results[13],
        flag(code, two(code, CARD_OP_LOGICAL_AND, CARD_BOOL, less, less_word), 5));
    results[13] = either(code, results[13],
                         flag(code, one(code, CARD_OP_LOGICAL_NOT, CARD_BOOL, less), 6));
    // One of two values that are true or false, chosen by a third; and
    // the other of them from a variable that is set anew under a
    // condition.
    const uint32_t kept = card_code_variable(code, CARD_BOOL);

    results[13] = either(
        code, results[13],
        flag(code, three(code, CARD_OP_SELECT, CARD_BOOL, less_word, less, greater), 7));
    card_code_set(code, kept, less);
    card_code_if(code, less_word);
    card_code_set(code, kept, greater);
    card_code_end(code);
    results[13] = either(code, results[13], flag(code, card_code_get(code, CARD_BOOL, kept), 8));
    results[14] = widened(code, two(code, CARD_OP_I_ADD, CARD_WORD, p, q));
    results[15] = widened(code, two(code, CARD_OP_I_SUB, CARD_WORD, p, q));
    results[16] = widened(code, two(code, CARD_OP_I_MUL, CARD_WORD, p, q));
    results[17] = widened(code, two(code, CARD_OP_U_DIV, CARD_WORD, p, odd_word));
    results[18] = widened(code, two(code, CARD_OP_U_MOD, CARD_WORD, p, odd_word));
    results[19] = widened(code, two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WORD, p, by_word));
    results[20] = widened(code, two(code, CARD_OP_SHIFT_RIGHT_ARITHMETIC, CARD_WORD, p, by_word));
    results[21] = widened(code, two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WORD, p, by_word));
    results[22] = widened(code, two(code, CARD_OP_BITWISE_OR, CARD_WORD, p, q));
    results[23] = widened(code, two(code, CARD_OP_BITWISE_XOR, CARD_WORD, p, q));
    results[24] = widened(code, two(code, CARD_OP_BITWISE_AND, CARD_WORD, p, q));
    results[25] = one(code, CARD_OP_S_CONVERT, CARD_WIDE, p);
    results[26] = widened(code, card_code_top(code, p));
    results[27] = widened(code, card_code_dot(code, p, q));
    results[28] = flag(code, two(code, CARD_OP_I_EQUAL, CARD_BOOL, p, q), 0);
    results[28] = either(code, results[28],
                         flag(code, two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, p, q), 1));
    results[28] = either(code, results[28], flag(code, less_word, 2));
    results[28] = either(
        code, results[28],
        flag(code, two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, p, q), 3));
    results[29] = widened(code, three(code, CARD_OP_SELECT, CARD_WORD, less_word, p, q));
    // The upper word of a, read as a word.
    results[31] = widened(
        code, card_code_load(code, CARD_WORD, in,
                             two(code, CARD_OP_I_ADD, CARD_WIDE,
                                 two(code, CARD_OP_I_MUL, CARD_WIDE, index, wide(code, 4)),
                                 wide(code, 1))));
    // Numbers that a module declares with their highest bit set, and a
    // word that is shifted by a wide number of bits.
    results[32] = two(code, CARD_OP_BITWISE_XOR, CARD_WIDE, a,
                      wide(code, UINT64_C(0x8000000000000001)));
    results[33] = two(code, CARD_OP_I_ADD, CARD_WIDE, a, wide(code, UINT64_MAX));
    results[34] = widened(
        code, two(code, CARD_OP_BITWISE_XOR, CARD_WORD,
                  two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WORD, p, widened(code, by_word)),
                  word(code, 0x80000001)));
    results[35] = widened(code, two(code, CARD_OP_I_ADD, CARD_WORD, p, word(code, UINT32_MAX)));
    // Numbers that are compared with their signs, and whether just one of
    // two comparisons holds.
    results[36] = flag(code, two(code, CARD_OP_S_LESS_THAN, CARD_BOOL, a, b), 0);
    results[36] = either(code, results[36],
                         flag(code, two(code, CARD_OP_S_GREATER_THAN, CARD_BOOL, a, b), 1));
    results[36] = either(code, results[36],
                         flag(code, two(code, CARD_OP_S_LESS_THAN, CARD_BOOL, p, q), 2));
    results[36] = either(code, results[36],
                         flag(code, two(code, CARD_OP_S_GREATER_THAN, CARD_BOOL, p, q), 3));
    results[36] = either(
        code, results[36],
        flag(code, two(code, CARD_OP_LOGICAL_NOT_EQUAL, CARD_BOOL, less, less_word), 4));

    const uint32_t first = two(code, CARD_OP_I_MUL, CARD_WIDE, index, wide(code, RESULTS));

    for (size_t r = 0; r < RESULTS; r++) {
        if (r != 30) {
            card_code_store(code, CARD_WIDE, out,
                            two(code, CARD_OP_I_ADD, CARD_WIDE, first, wide(code, r)), results[r]);
        }
    }
    // One result is stored as two words: a made narrower, and above it the
    // place of the highest bit of q.
    const uint32_t halves = two(code, CARD_OP_I_MUL, CARD_WIDE,
                                two(code, CARD_OP_I_ADD, CARD_WIDE, first, wide(code, 30)),
                                wide(code, 2));

    card_code_store(code, CARD_WORD, out, halves, one(code, CARD_OP_S_CONVERT, CARD_WORD, a));
    card_code_store(code, CARD_WORD, out,
                    two(code, CARD_OP_I_ADD, CARD_WIDE, halves, wide(code, 1)),
                    card_code_top(code, q));
}

// What result r of the entry "operations" is.
static uint64_t operation(size_t r, uint64_t a, uint64_t b)
{
    const uint32_t p = (uint32_t)a;
    const uint32_t q = (uint32_t)b;
    const uint64_t odd = b | 1;
    const uint32_t odd_word = q | 1;
    const unsigned by = q & 63;
    const unsigned by_word = q & 31;
    const uint32_t top_p = p == 0 ? UINT32_MAX : (uint32_t)stdc_bit_width(p) - 1;
    const uint32_t top_q = q == 0 ? UINT32_MAX : (uint32_t)stdc_bit_width(q) - 1;
    int32_t dot = 0;

    for (unsigned byte = 0; byte < 4; byte++) {
        dot += (int8_t)(p >> 8 * byte) * (int8_t)(q >> 8 * byte);
    }
    switch (r) {
    case 0:
        return a + b;
    case 1:
        return a - b;
    case 2:
        return a * b;
    case 3:
        return a / odd;
    case 4:
        return a % odd;
    case 5:
        return a >> by;
    case 6:
        return a >> by | (a >> 63 != 0 && by != 0 ? UINT64_MAX << (64 - by) : 0);
    case 7:
        return a << by;
    case 8:
        return a | b;
    case 9:
        return a ^ b;
    case 10:
        return a & b;
    case 11:
        return a < b ? a : b;
    case 12:
        return a > b ? a : b;
    case 13:
        return (uint64_t)(a == b) | (uint64_t)(a != b) << 1 | (uint64_t)(a < b) << 2 |
               (uint64_t)(a > b) << 3 | (uint64_t)(a < b || p < q) << 4 |
               (uint64_t)(a < b && p < q) << 5 | (uint64_t)!(a < b) << 6 |
               (uint64_t)(p < q ? a < b : a > b) << 7 | (uint64_t)(p < q ? a > b : a < b) << 8;
    case 14:
        return (uint32_t)(p + q);
    case 15:
        return (uint32_t)(p - q);
    case 16:
        return (uint32_t)(p * q);
    case 17:
        return p / odd_word;
    case 18:
        return p % odd_word;
    case 19:
        return p >> by_word;
    case 20:
        return p >> by_word | (p >> 31 != 0 && by_word != 0 ? UINT32_MAX << (32 - by_word) : 0);
    case 21:
        return (uint32_t)(p << by_word);
    case 22:
        return p | q;
    case 23:
        return p ^ q;
    case 24:
        return p & q;
    case 25:
        return p >> 31 != 0 ? UINT64_C(0xffffffff00000000) | p : p;
    case 26:
        return top_p;
    case 27:
        return (uint32_t)dot;
    case 28:
        return (uint64_t)(p == q) | (uint64_t)(p != q) << 1 | (uint64_t)(p < q) << 2 |
               (uint64_t)(p > q) << 3;
    case 29:
        return p < q ? p : q;
    case 30:
        return (uint64_t)top_q << 32 | p;
    case 31:
        return a >> 32;
    case 32:
        return a ^ UINT64_C(0x8000000000000001);
    case 33:
        return a + UINT64_MAX;
    case 34:
        return (p >> by_word) ^ 0x80000001;
    case 35:
        return (uint32_t)(p + UINT32_MAX);
    default:
        return (uint64_t)((int64_t)a < (int64_t)b) | (uint64_t)((int64_t)a > (int64_t)b) << 1 |
               (uint64_t)((int32_t)p < (int32_t)q) << 2 |
               (uint64_t)((int32_t)p > (int32_t)q) << 3 | (uint64_t)((a < b) != (p < q)) << 4;
    }
}

// Words that the threads of a block share. Each thread keeps a word, which
// starts as a number of its block and of its place. In every round it
// leaves the word where the thread before it finds it, and goes on with
// the word of the thread after it, times three, and the round, and five
// more in an odd round. In the end it adds what the thread two places
// after it left in a second array, and of every three threads of the run
// two store what they have, as a wide number.
static void build_shared(struct card_code *code, size_t threads)
{
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t rounds = one(code, CARD_OP_U_CONVERT, CARD_WORD, card_code_parameter(code, 1));
    const uint32_t first = card_code_shared(code, threads);
    const uint32_t second = card_code_shared(code, threads);
    const uint32_t thread = card_code_thread(code);
    const uint32_t count = word(code, (uint32_t)threads);
    const uint32_t next = two(code, CARD_OP_U_MOD, CARD_WORD,
                              two(code, CARD_OP_I_ADD, CARD_WORD, thread, word(code, 1)), count);
    const uint32_t after = two(code, CARD_OP_U_MOD, CARD_WORD,
                               two(code, CARD_OP_I_ADD, CARD_WORD, thread, word(code, 2)), count);
    const uint32_t index = place(code, threads);
    const uint32_t value = card_code_variable(code, CARD_WORD);
    const uint32_t round = card_code_variable(code, CARD_WORD);

    card_code_set(code, value,
                  two(code, CARD_OP_I_ADD, CARD_WORD,
                      two(code, CARD_OP_I_MUL, CARD_WORD, card_code_block(code), word(code, 7)),
                      thread));
    card_code_set(code, round, word(code, 0));
    // At an index that is a wide number.
    card_code_shared_store(code, second, widened(code, thread),
                           two(code, CARD_OP_BITWISE_XOR, CARD_WORD, thread, word(code, 0x5a5a)));
    card_code_loop(code);
    card_code_while(code, two(code, CARD_OP_U_LESS_THAN, CARD_BOOL,
                              card_code_get(code, CARD_WORD, round), rounds));
    card_code_shared_store(code, first, thread, card_code_get(code, CARD_WORD, value));
    card_code_barrier(code);
    card_code_set(code, value,
                  two(code, CARD_OP_I_ADD, CARD_WORD,
                      two(code, CARD_OP_I_MUL, CARD_WORD,
                          card_code_shared_load(code, first, next), word(code, 3)),
                      card_code_get(code, CARD_WORD, round)));
    card_code_if(code, two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL,
                           two(code, CARD_OP_BITWISE_AND, CARD_WORD,
                               card_code_get(code, CARD_WORD, round), word(code, 1)),
                           word(code, 0)));
    card_code_set(code, value,
                  two(code, CARD_OP_I_ADD, CARD_WORD, card_code_get(code, CARD_WORD, value),
                      word(code, 5)));
    card_code_end(code);
    // No thread leaves its next word while another reads this one.
    card_code_barrier(code);
    card_code_set(code, round,
                  two(code, CARD_OP_I_ADD, CARD_WORD, card_code_get(code, CARD_WORD, round),
                      word(code, 1)));
    card_code_end(code);
    card_code_barrier(code);
    const uint32_t last = two(code, CARD_OP_I_ADD, CARD_WORD,
                              card_code_get(code, CARD_WORD, value),
                              card_code_shared_load(code, second, after));

    card_code_if(code, two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL,
                           two(code, CARD_OP_U_MOD, CARD_WIDE, index, wide(code, 3)),
                           wide(code, 0)));
    card_code_store(code, CARD_WIDE, out, index, widened(code, last));
    card_code_end(code);
}

// What the entry "shared" leaves of a run: the numbers that are stored,
// and UNWRITTEN for the others.
static void shared_expected(uint64_t *numbers, size_t blocks, size_t threads, uint32_t rounds)
{
    static uint32_t words[2][CARD_THREADS];

    for (size_t block = 0; block < blocks; block++) {
        uint32_t *now = words[0];
        uint32_t *then = words[1];

        for (size_t t = 0; t < threads; t++) {
            now[t] = (uint32_t)(block * 7 + t);
        }
        for (uint32_t round = 0; round < rounds; round++) {
            for (size_t t = 0; t < threads; t++) {
                then[t] = now[(t + 1) % threads] * 3 + round + (round % 2 != 0 ? 5 : 0);
            }
            uint32_t *const swapped = now;

            now = then;
            then = swapped;
        }
        for (size_t t = 0; t < threads; t++) {
            const size_t index = block * threads + t;
            const uint32_t last = now[t] + ((uint32_t)((t + 2) % threads) ^ 0x5a5a);

            numbers[index] = index % 3 != 0 ? last : UNWRITTEN;
        }
    }
}

// Loops within a loop, and a condition within them: number i becomes the
// sum of j * k + i over all j below x and k below y, and one more for
// every j and k of which just one is odd.
static void build_nested(struct card_code *code, size_t threads)
{
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t x = card_code_parameter(code, 1);
    const uint32_t y = card_code_parameter(code, 2);
    const uint32_t index = place(code, threads);
    const uint32_t sum = card_code_variable(code, CARD_WIDE);
    const uint32_t j = card_code_variable(code, CARD_WIDE);
    const uint32_t k = card_code_variable(code, CARD_WIDE);

    card_code_set(code, sum, wide(code, 0));
    card_code_set(code, j, wide(code, 0));
    card_code_loop(code);
    card_code_while(code, two(code, CARD_OP_U_LESS_THAN, CARD_BOOL,
                              card_code_get(code, CARD_WIDE, j), x));
    card_code_set(code, k, wide(code, 0));
    card_code_loop(code);
    card_code_while(code, two(code, CARD_OP_U_LESS_THAN, CARD_BOOL,
                              card_code_get(code, CARD_WIDE, k), y));
    const uint32_t at_j = card_code_get(code, CARD_WIDE, j);
    const uint32_t at_k = card_code_get(code, CARD_WIDE, k);

    card_code_set(code, sum,
                  two(code, CARD_OP_I_ADD, CARD_WIDE, card_code_get(code, CARD_WIDE, sum),
                      two(code, CARD_OP_I_ADD, CARD_WIDE,
                          two(code, CARD_OP_I_MUL, CARD_WIDE, at_j, at_k), index)));
    card_code_if(code, two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL,
                           two(code, CARD_OP_BITWISE_AND, CARD_WIDE,
                               two(code, CARD_OP_BITWISE_XOR, CARD_WIDE, at_j, at_k),
                               wide(code, 1)),
                           wide(code, 0)));
    card_code_set(code, sum,
                  two(code, CARD_OP_I_ADD, CARD_WIDE, card_code_get(code, CARD_WIDE, sum),
                      wide(code, 1)));
    card_code_end(code);
    card_code_set(code, k, two(code, CARD_OP_I_ADD, CARD_WIDE, at_k, wide(code, 1)));
    card_code_end(code);
    card_code_set(code, j,
                  two(code, CARD_OP_I_ADD, CARD_WIDE, card_code_get(code, CARD_WIDE, j),
                      wide(code, 1)));
    card_code_end(code);
    card_code_store(code, CARD_WIDE, out, index, card_code_get(code, CARD_WIDE, sum));
}

// The words of two tables: 256 that are made here, and four.
static const uint32_t tabled_few[4] = {0x80000001, 5, 0xffffffff, 0x7f7f7f7f};

static uint32_t tabled_many(uint32_t at)
{
    return 0x9e3779b9 * (at + 1) ^ at;
}

// Words of tables: thread i of a run stores the word of the larger table
// at the low byte of i + x, an index that is a word, and above it the
// word of the smaller at the two lowest bits of i / 8 + y, an index that
// is a wide number.
static void build_tables(struct card_code *code, size_t threads)
{
    uint32_t many[256];
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t x = card_code_parameter(code, 1);
    const uint32_t y = card_code_parameter(code, 2);
    const uint32_t index = place(code, threads);

    for (uint32_t i = 0; i < COUNT(many); i++) {
        many[i] = tabled_many(i);
    }
    const uint32_t large = card_code_table(code, many, COUNT(many));
    const uint32_t small = card_code_table(code, tabled_few, COUNT(tabled_few));
    const uint32_t moved = two(code, CARD_OP_I_ADD, CARD_WIDE, index, x);
    const uint32_t at = two(code, CARD_OP_BITWISE_AND, CARD_WORD,
                            one(code, CARD_OP_U_CONVERT, CARD_WORD, moved), word(code, 255));
    const uint32_t eighth = two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, index,
                                word(code, 3));
    const uint32_t which = two(code, CARD_OP_BITWISE_AND, CARD_WIDE,
                               two(code, CARD_OP_I_ADD, CARD_WIDE, eighth, y), wide(code, 3));
    const uint32_t low = widened(code, card_code_table_load(code, large, at));
    const uint32_t high = two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE,
                              widened(code, card_code_table_load(code, small, which)),
                              word(code, 32));

    card_code_store(code, CARD_WIDE, out, index,
                    two(code, CARD_OP_BITWISE_OR, CARD_WIDE, high, low));
}

// Numbers that lie far after the address that the entry is given: from
// wide number `far` after it on there are rows of numbers, each of as many
// wide numbers as a block has threads. Thread t reads number t of the
// first row at an index that is a wide number, number t of the second at
// an index that is a word, and word t of the third, at an index that is a
// word. What it read it stores, changed, at the same place of the three
// rows after those, at indexes of the same kinds.
static void build_far(struct card_code *code, size_t threads)
{
    const uint32_t base = card_code_parameter(code, 0);
    const uint32_t far = card_code_parameter(code, 1);
    const uint32_t thread = card_code_thread(code);
    const uint32_t row = wide(code, threads);
    const uint32_t row_word = word(code, (uint32_t)threads);
    const uint32_t far_word = one(code, CARD_OP_U_CONVERT, CARD_WORD, far);
    // The places of the thread in the six rows: as wide numbers, as
    // words, and for the rows of words twice those.
    uint32_t at[6];
    uint32_t at_word[6];

    at[0] = two(code, CARD_OP_I_ADD, CARD_WIDE, far, widened(code, thread));
    at_word[0] = two(code, CARD_OP_I_ADD, CARD_WORD, far_word, thread);
    for (size_t r = 1; r < 6; r++) {
        at[r] = two(code, CARD_OP_I_ADD, CARD_WIDE, at[r - 1], row);
        at_word[r] = two(code, CARD_OP_I_ADD, CARD_WORD, at_word[r - 1], row_word);
    }
    const uint32_t read_at = two(code, CARD_OP_I_SUB, CARD_WORD,
                                 two(code, CARD_OP_I_MUL, CARD_WORD, at_word[2], word(code, 2)),
                                 thread);
    const uint32_t stored_at = two(code, CARD_OP_I_SUB, CARD_WORD,
                                   two(code, CARD_OP_I_MUL, CARD_WORD, at_word[5], word(code, 2)),
                                   thread);
    const uint32_t x = card_code_load(code, CARD_WIDE, base, at[0]);
    const uint32_t y = card_code_load(code, CARD_WIDE, base, at_word[1]);
    const uint32_t z = card_code_load(code, CARD_WORD, base, read_at);

    card_code_store(code, CARD_WIDE, base, at[3],
                    two(code, CARD_OP_I_ADD, CARD_WIDE, x, wide(code, 1)));
    card_code_store(code, CARD_WIDE, base, at_word[4],
                    two(code, CARD_OP_BITWISE_XOR, CARD_WIDE, y,
                        wide(code, UINT64_C(0x5a5a5a5a5a5a5a5a))));
    card_code_store(code, CARD_WORD, base, stored_at,
                    two(code, CARD_OP_I_ADD, CARD_WORD, z, thread));
}

static void build_built(struct card_code *code, const char *entry, size_t threads)
{
    // An entry that does nothing, and takes no parameter.
    if (strcmp(entry, "idle") == 0) {
        return;
    }
    if (strcmp(entry, "operations") == 0) {
        build_operations(code, threads);
    } else if (strcmp(entry, "shared") == 0) {
        build_shared(code, threads);
    } else if (strcmp(entry, "far") == 0) {
        build_far(code, threads);
    } else if (strcmp(entry, "tables") == 0) {
        build_tables(code, threads);
    } else {
        assert(strcmp(entry, "nested") == 0);
        build_nested(code, threads);
    }
}

// A program that is written once, for both kinds of card: it has no text
// in PTX of its own.
static const struct card_program built = {.build = build_built};

static uint64_t numbers[NUMBERS + GUARD];
static uint64_t expected[NUMBERS + GUARD];

// A card that has failed, for the calls that are to leave the driver alone:
// such a card is not entered.
static struct card failed_card(void)
{
    return (struct card){.failure = 1, .threads = CARD_THREADS};
}

// The most threads of a block that the tests use on a card.
static size_t most_threads(const struct card *card)
{
    return card->threads < NUMBERS ? card->threads : NUMBERS;
}

// Runs an entry on the numbers at the start of a piece of memory.
static bool run(struct card *card, const struct card_program *of, const char *entry, size_t blocks,
                size_t threads, struct card_memory out, uint64_t x, uint64_t y)
{
    const uint64_t parameters[3] = {out.address, x, y};

    return card_run(card, of, entry, blocks, threads, parameters, 3);
}

// Whether the numbers on the card are the expected ones, those that no
// thread was to write included.
static bool numbers_are(struct card *card, struct card_memory out)
{
    memset(numbers, 0, sizeof numbers);
    return card_read(card, numbers, out, sizeof numbers) &&
           memcmp(numbers, expected, sizeof numbers) == 0;
}

// Makes every number on the card one that no thread has written, and
// expects them so.
static bool unwritten(struct card *card, struct card_memory out)
{
    for (size_t i = 0; i < NUMBERS + GUARD; i++) {
        expected[i] = UNWRITTEN;
    }
    return card_write(card, out, expected, sizeof expected);
}

// The memory of a card: what is written is what is read, at the place that
// it was written to and nowhere else.
static void test_memory(struct card *card)
{
    struct card_memory memory;
    struct card_memory none;
    uint8_t written[BYTES];
    uint8_t read[BYTES + 1];

    CHECK(card_allocate(card, &memory, BYTES));
    CHECK(memory.bytes == BYTES && memory.address != 0);
    fill_pattern(written, BYTES);
    CHECK(card_write(card, memory, written, BYTES));
    memset(read, 0, sizeof read);
    read[BYTES] = 0x77;
    CHECK(card_read(card, read, memory, BYTES));
    CHECK(memcmp(read, written, BYTES) == 0 && read[BYTES] == 0x77);

    // A part of the piece: the bytes around it stay.
    const struct card_memory part = card_part(memory, 300, 100);

    CHECK(part.address == memory.address + 300 && part.bytes == 100);
    memset(written + 300, 0xee, 100);
    CHECK(card_write(card, part, written + 300, 100));
    CHECK(card_read(card, read, memory, BYTES));
    CHECK(memcmp(read, written, BYTES) == 0);
    // Fewer bytes than a part has, to its start and from it.
    memset(written + 990, 0x11, 7);
    CHECK(card_write(card, card_part(memory, 990, 10), written + 990, 7));
    memset(read, 0, sizeof read);
    CHECK(card_read(card, read, card_part(memory, 985, 15), 12));
    CHECK(memcmp(read, written + 985, 12) == 0 && read[12] == 0);
    CHECK(card_read(card, read, memory, BYTES));
    CHECK(memcmp(read, written, BYTES) == 0);
    // Of two writes to the same bytes, the later one stays, whether the
    // card was waited for between them or not.
    for (size_t waited = 0; waited < 2; waited++) {
        memset(written + 100, 0x21, 100);
        CHECK(card_write(card, card_part(memory, 100, 100), written + 100, 100));
        if (waited != 0) {
            CHECK(card_wait(card));
        }
        memset(written + 150, 0x42 + (int)waited, 100);
        CHECK(card_write(card, card_part(memory, 150, 100), written + 150, 100));
        CHECK(card_read(card, read, memory, BYTES));
        CHECK(memcmp(read, written, BYTES) == 0);
    }

    // No bytes: nothing is copied, whatever the pointer, and nothing is
    // allocated or freed.
    const struct card_memory end = card_part(memory, BYTES, 0);

    CHECK(end.address == memory.address + BYTES && end.bytes == 0);
    CHECK(card_write(card, end, nullptr, 0));
    CHECK(card_read(card, nullptr, end, 0));
    none = memory;
    CHECK(card_allocate(card, &none, 0));
    CHECK(none.bytes == 0 && none.address == 0);
    card_free(card, none);
    CHECK(card->failure == 0);

    // More than the card has: the card is none the worse for it.
    none = memory;
    CHECK(!card_allocate(card, &none, card->bytes + 1));
    CHECK(none.bytes == 0 && none.address == 0);
    CHECK(card->failure == 0);
    CHECK(card_read(card, read, memory, BYTES));
    CHECK(memcmp(read, written, BYTES) == 0);
    card_free(card, memory);
    CHECK(card->failure == 0);

    // What is freed can be allocated again: pieces that together are
    // several times the memory of the card, one after another. Where the
    // card has no room for the first of them, there is nothing to see.
    const size_t piece = card->bytes / 64;

    if (card_allocate(card, &memory, piece)) {
        bool allocated = true;

        for (size_t i = 0; i < 200; i++) {
            card_free(card, memory);
            allocated &= card_allocate(card, &memory, piece);
        }
        CHECK(allocated);
        card_free(card, memory);
    } else {
        printf("skip freed memory on %s: it has no sixty-fourth of its memory free\n",
               card->name);
    }
    CHECK(card->failure == 0);
}

// More bytes than pass through a card of the SPIR-V kind at a time, which
// are 16 MiB: in one piece, and in thousands of pieces that are written
// one after another with no wait between them.
static void test_much(struct card *card)
{
    enum : size_t { MUCH = (40 << 20) + 13, SMALL = 8192 - 5, SMALLS = 3000 };
    uint8_t *const written = malloc(MUCH);
    uint8_t *const read = malloc(MUCH);
    struct card_memory memory;

    static_assert(SMALL * SMALLS <= MUCH && SMALL * SMALLS > 1 << 24);
    if (written == nullptr || read == nullptr) {
        CHECK(false);
        free(written);
        free(read);
        return;
    }
    CHECK(card_allocate(card, &memory, MUCH));
    fill_pattern(written, MUCH);
    for (size_t i = 0; i < MUCH; i += 4099) {
        written[i] ^= (uint8_t)(i >> 12);
    }
    CHECK(card_write(card, memory, written, MUCH));
    memset(read, 0, MUCH);
    CHECK(card_read(card, read, memory, MUCH));
    CHECK(memcmp(read, written, MUCH) == 0);

    // The pieces go to the card from the last to the first, each from
    // bytes that are changed as soon as it is written.
    bool good = true;
    uint8_t piece[SMALL];

    for (size_t i = SMALLS; i-- > 0;) {
        for (size_t at = 0; at < SMALL; at++) {
            piece[at] = (uint8_t)(31 * i + 7 * at + (at >> 8));
        }
        memcpy(written + i * SMALL, piece, SMALL);
        good &= card_write(card, card_part(memory, i * SMALL, SMALL), piece, SMALL);
        memset(piece, 0, SMALL);
    }
    CHECK(good);
    memset(read, 0, MUCH);
    CHECK(card_read(card, read, memory, MUCH));
    CHECK(memcmp(read, written, MUCH) == 0);
    // A part of them, from the middle of one piece to that of another.
    memset(read, 0, MUCH);
    CHECK(card_read(card, read, card_part(memory, (17 << 20) + 3, (20 << 20) + 1), (20 << 20) + 1));
    CHECK(memcmp(read, written + (17 << 20) + 3, (20 << 20) + 1) == 0 &&
          read[(20 << 20) + 1] == 0);
    card_free(card, memory);
    CHECK(card->failure == 0);
    free(written);
    free(read);
}

// A card of the SPIR-V kind keeps CARD_PIECES pieces at a time and has no
// more to give then, which does it no harm; one of the PTX kind keeps as
// many as it has room for.
static void test_pieces(struct card *card)
{
    static struct card_memory pieces[CARD_PIECES + 1];
    uint64_t number = 0;
    bool allocated = true;
    bool same = true;

    for (size_t i = 0; i < CARD_PIECES; i++) {
        allocated &= card_allocate(card, &pieces[i], 64);
        number = 1000 + i;
        allocated &= card_write(card, pieces[i], &number, sizeof number);
    }
    CHECK(allocated);
    pieces[CARD_PIECES] = pieces[0];
    if (card_allocate(card, &pieces[CARD_PIECES], 64)) {
        CHECK(card->kind == CARD_PTX);
        card_free(card, pieces[CARD_PIECES]);
    } else {
        CHECK(card->kind == CARD_SPIRV);
        CHECK(pieces[CARD_PIECES].address == 0 && pieces[CARD_PIECES].bytes == 0);
    }
    CHECK(card->failure == 0);
    // Each piece is one of its own, and a piece that is freed makes room
    // for another.
    card_free(card, pieces[5]);
    CHECK(card_allocate(card, &pieces[5], 64));
    number = 1005;
    CHECK(card_write(card, pieces[5], &number, sizeof number));
    for (size_t i = 0; i < CARD_PIECES; i++) {
        number = 0;
        same &= card_read(card, &number, pieces[i], sizeof number) && number == 1000 + i;
    }
    CHECK(same);
    for (size_t i = 0; i < CARD_PIECES; i++) {
        card_free(card, pieces[i]);
    }
    CHECK(card->failure == 0);
}

// Programs: every thread of every block runs, with the parameters as they
// were given, and the programs run in the order in which they were started.
static void test_programs(struct card *card)
{
    const size_t most = most_threads(card);
    const size_t blocks[] = {1, 1, 3, NUMBERS, 4};
    const size_t threads[] = {1, most, 96, 1, most / 4};
    const uint64_t first = 0x0123456789abcdef;
    const uint64_t step = 0x100000007;
    struct card_memory out;

    static_assert(3 * 96 <= NUMBERS);
    CHECK(card_allocate(card, &out, sizeof numbers));
    for (size_t shape = 0; shape < COUNT(blocks); shape++) {
        const size_t count = blocks[shape] * threads[shape];

        CHECK(unwritten(card, out));
        for (size_t i = 0; i < count; i++) {
            expected[i] = ((first + step * i) * 3 + 5) * step + first;
        }
        // None of the three waits for the one before it.
        CHECK(run(card, &program, "numbers", blocks[shape], threads[shape], out, first, step));
        CHECK(run(card, &program, "changed", blocks[shape], threads[shape], out, 3, 5));
        CHECK(run(card, &program, "changed", blocks[shape], threads[shape], out, step, first));
        CHECK(numbers_are(card, out));
        CHECK(card_wait(card));
    }

    // More programs than a card of the SPIR-V kind has under way at a
    // time, each started when the one before it was.
    bool started = true;

    for (size_t turn = 0; turn < 3 * CARD_RUNS + 1; turn++) {
        started &= run(card, &program, "changed", 4, most / 4, out, 5, turn);
        for (size_t i = 0; i < 4 * (most / 4); i++) {
            expected[i] = expected[i] * 5 + turn;
        }
    }
    CHECK(started);
    CHECK(numbers_are(card, out));

    // The entry of that name in the other program, and then again the one
    // of the first.
    CHECK(unwritten(card, out));
    for (size_t i = 0; i < most; i++) {
        expected[i] = first - step * i;
    }
    CHECK(run(card, &other, "numbers", 1, most, out, first, step));
    CHECK(numbers_are(card, out));
    for (size_t i = 0; i < most; i++) {
        expected[i] = step + first * i;
    }
    CHECK(run(card, &program, "numbers", 1, most, out, step, first));
    CHECK(numbers_are(card, out));

    // As many parameters as an entry may have, and none.
    uint64_t parameters[CARD_PARAMETERS];

    parameters[0] = out.address;
    for (size_t i = 1; i < CARD_PARAMETERS; i++) {
        parameters[i] = first * i + (step << i);
        expected[i - 1] = parameters[i];
    }
    CHECK(card_run(card, &program, "fifteen", 1, 1, parameters, CARD_PARAMETERS));
    CHECK(card_run(card, &program, "nothing", 2, 3, nullptr, 0));
    CHECK(numbers_are(card, out));

    // As many entries as a card keeps, each run once more when all are
    // there. An entry in blocks of another size is another entry.
    const size_t before = card->entries_count;

    CHECK(before < CARD_ENTRIES && CARD_ENTRIES - before <= COUNT(empty));
    for (size_t round = 0; round < 2; round++) {
        for (size_t i = 0; i < CARD_ENTRIES - before && i < COUNT(empty); i++) {
            CHECK(card_run(card, &other, empty[i], 1, 1, nullptr, 0));
        }
    }
    CHECK(card->entries_count == CARD_ENTRIES);
    CHECK(card_run(card, &program, "nothing", 1, 3, nullptr, 0));
    CHECK(unwritten(card, out));
    for (size_t i = 0; i < NUMBERS; i++) {
        expected[i] = 9 + 4 * i;
    }
    CHECK(run(card, &program, "numbers", NUMBERS, 1, out, 9, 4));
    CHECK(numbers_are(card, out));
    CHECK(card_wait(card));
    CHECK(card->entries_count == CARD_ENTRIES);
    card_free(card, out);
    CHECK(card->failure == 0);
}

// Runs of more blocks than a row has on a card of the SPIR-V kind, of
// exactly a row, and of one block more and one fewer: every block runs
// once, under its own number.
static void test_rows(struct card *card)
{
    static const size_t blocks[] = {ROW - 1, ROW, ROW + 1, 2 * ROW, MANY};
    static uint64_t many[MANY + GUARD];
    struct card_memory out;

    CHECK(card_allocate(card, &out, sizeof many));
    for (size_t c = 0; c < COUNT(blocks); c++) {
        size_t wrong = 0;

        for (size_t i = 0; i < MANY + GUARD; i++) {
            many[i] = UNWRITTEN;
        }
        CHECK(card_write(card, out, many, sizeof many));
        CHECK(run(card, &program, "numbers", blocks[c], 1, out, 77 + c, 1000003));
        memset(many, 0, sizeof many);
        CHECK(card_read(card, many, out, sizeof many));
        for (size_t i = 0; i < MANY + GUARD; i++) {
            wrong += many[i] != (i < blocks[c] ? 77 + c + 1000003 * i : UNWRITTEN);
        }
        CHECK(wrong == 0);
    }
    card_free(card, out);
    CHECK(card->failure == 0);
}

// What is asked of a card waits for the programs that were started. One
// of them is still at work, and has not read its numbers yet, when they
// are written anew, and when their memory is freed and what is allocated
// next, which may well be the same memory, is written: it reads what was
// there when it was started.
static void test_order(struct card *card)
{
    enum : uint64_t { TURNS = 1 << 18 };
    static uint64_t others[NUMBERS];
    const size_t most = most_threads(card);
    const size_t bytes = NUMBERS * sizeof(uint64_t);
    struct card_memory in;
    struct card_memory out;
    uint64_t sum = 1;

    for (uint64_t turn = 0; turn < TURNS; turn++) {
        sum = sum * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    }
    CHECK(card_allocate(card, &in, bytes));
    CHECK(card_allocate(card, &out, sizeof numbers));
    for (size_t round = 0; round < 3; round++) {
        CHECK(unwritten(card, out));
        for (size_t i = 0; i < NUMBERS; i++) {
            numbers[i] = 77 * i + round;
            others[i] = ~numbers[i];
            if (i < most) {
                expected[i] = numbers[i] + sum;
            }
        }
        CHECK(card_write(card, in, numbers, bytes));
        CHECK(run(card, &program, "late", 1, most, out, in.address, TURNS));
        if (round == 1) {
            CHECK(card_write(card, in, others, bytes));
        } else if (round == 2) {
            card_free(card, in);
            CHECK(card_allocate(card, &in, bytes));
            CHECK(card_write(card, in, others, bytes));
        }
        CHECK(numbers_are(card, out));
    }
    card_free(card, in);
    card_free(card, out);
    CHECK(card->failure == 0);
}

// Whether every function refuses a card.
static bool does_nothing(struct card *card)
{
    struct card_memory memory = {.address = 4096, .bytes = 64};
    struct card_memory piece = memory;
    uint8_t bytes[8] = {0};
    const int failure = card->failure;
    bool nothing = !card_allocate(card, &piece, 64) && piece.bytes == 0 && piece.address == 0;

    nothing &= !card_allocate(card, &piece, 0);
    nothing &= !card_write(card, memory, bytes, sizeof bytes);
    nothing &= !card_write(card, memory, bytes, 0);
    nothing &= !card_read(card, bytes, memory, sizeof bytes);
    nothing &= !card_read(card, bytes, memory, 0);
    nothing &= !card_run(card, &program, "nothing", 1, 1, nullptr, 0);
    nothing &= !card_wait(card);
    card_free(card, memory);
    return nothing && card->failure == failure;
}

// A card of the PTX kind fails over what its driver does not take, and
// does nothing after that. Another object for the same card is none the
// worse. A card of the SPIR-V kind is given nothing that its driver could
// refuse: the module of an entry is written by the code of this library.
static void test_failure(size_t index, struct card *beside)
{
    static const struct card_program none = {.ptx = "this is no program"};
    static const struct card_program *const programs[] = {&none, &program};
    static const char *const entries[] = {"nothing", "missing"};

    for (size_t c = 0; c < COUNT(programs); c++) {
        struct card card;
        struct card_memory memory;

        if (!card_open(&card, index)) {
            CHECK(false);
            return;
        }
        CHECK(card_allocate(&card, &memory, 64));
        CHECK(!card_run(&card, programs[c], entries[c], 1, 1, nullptr, 0));
        CHECK(card.failure != 0);
        CHECK(does_nothing(&card));
        CHECK(card_run(beside, &program, "nothing", 1, 3, nullptr, 0));
        CHECK(card_wait(beside) && beside->failure == 0);
        card_close(&card);
    }
}

// The entries that a function describes, on a card of either kind, which
// is given them as a module in SPIR-V or as a text in PTX: every operation
// gives what it gives on the processor, whatever the numbers, and so do
// the words that a block shares and the loops.
static void test_built(struct card *card)
{
    enum : size_t { PAIRS = NUMBERS };
    static const uint64_t edges[] = {
        0,          1,          2,           0x7f,        0x80,       0xff,
        0x7fffffff, 0x80000000, 0xffffffff,  0x100000000, 0x80808080, 0x7f7f7f7f,
        0x7fffffffffffffff,     0x8000000000000000,       0xffffffffffffffff,
        0xffffffff00000000,     0x0123456789abcdef,       0x00000000ffff0020,
    };
    static uint64_t in[2 * PAIRS];
    static uint64_t results[RESULTS * PAIRS + GUARD];
    static const size_t shapes[][2] = {{1, 0}, {37, 7}, {5, 128}};
    const size_t most = most_threads(card);
    struct card_memory given;
    struct card_memory out;
    uint64_t drawn = 0x9e3779b97f4a7c15;

    // Each edge with each, and then pairs of all kinds: of wide numbers,
    // of words, and of words that are alike in most bits.
    for (size_t i = 0; i < PAIRS; i++) {
        uint64_t pair[2];

        for (size_t half = 0; half < 2; half++) {
            drawn = drawn * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
            pair[half] = drawn ^ drawn >> 29;
        }
        if (i < COUNT(edges) * COUNT(edges)) {
            pair[0] = edges[i / COUNT(edges)];
            pair[1] = edges[i % COUNT(edges)];
        } else if (i % 4 == 1) {
            pair[0] &= UINT32_MAX;
            pair[1] &= UINT32_MAX;
        } else if (i % 4 == 2) {
            pair[1] = pair[0] ^ (UINT64_C(1) << (pair[1] & 63));
        } else if (i % 4 == 3) {
            pair[1] = pair[0];
        }
        in[2 * i] = pair[0];
        in[2 * i + 1] = pair[1];
    }
    static_assert(COUNT(edges) * COUNT(edges) < PAIRS);
    if (!card_allocate(card, &given, sizeof in) || !card_allocate(card, &out, sizeof results)) {
        CHECK(false);
        return;
    }
    CHECK(card_write(card, given, in, sizeof in));
    for (size_t shape = 0; shape < COUNT(shapes); shape++) {
        const size_t threads = shapes[shape][1] != 0 ? shapes[shape][1] : most;
        const size_t count = shapes[shape][0] * threads;
        const uint64_t parameters[2] = {out.address, given.address};
        size_t wrong = 0;

        for (size_t i = 0; i < RESULTS * PAIRS + GUARD; i++) {
            results[i] = UNWRITTEN;
        }
        CHECK(card_write(card, out, results, sizeof results));
        CHECK(card_run(card, &built, "operations", shapes[shape][0], threads, parameters, 2));
        memset(results, 0, sizeof results);
        CHECK(card_read(card, results, out, sizeof results));
        for (size_t i = 0; i < RESULTS * PAIRS + GUARD; i++) {
            const uint64_t right = i < RESULTS * count
                                       ? operation(i % RESULTS, in[2 * (i / RESULTS)],
                                                   in[2 * (i / RESULTS) + 1])
                                       : UNWRITTEN;

            if (results[i] != right && wrong++ == 0) {
                printf("operation %zu of %#llx and %#llx on %s: %#llx\n", i % RESULTS,
                       (unsigned long long)in[2 * (i / RESULTS)],
                       (unsigned long long)in[2 * (i / RESULTS) + 1], card->name,
                       (unsigned long long)results[i]);
            }
        }
        CHECK(wrong == 0);
    }
    card_free(card, given);
    card_free(card, out);

    // The shared words, in blocks of several sizes, and with no round at
    // all.
    static const size_t blocks[][3] = {{5, 128, 6}, {1, 0, 9}, {9, 33, 4}, {3, 128, 0}, {7, 1, 3}};

    // A card that has failed over the entry above has no memory to give.
    if (!card_allocate(card, &out, sizeof numbers)) {
        CHECK(false);
        return;
    }
    for (size_t c = 0; c < COUNT(blocks); c++) {
        const size_t threads = blocks[c][1] != 0 ? blocks[c][1] : most;
        const uint64_t parameters[2] = {out.address, blocks[c][2]};

        CHECK(unwritten(card, out));
        shared_expected(expected, blocks[c][0], threads, (uint32_t)blocks[c][2]);
        CHECK(card_run(card, &built, "shared", blocks[c][0], threads, parameters, 2));
        CHECK(numbers_are(card, out));
    }

    // The loops.
    static const uint64_t turns[][2] = {{0, 0}, {1, 1}, {0, 5}, {5, 0}, {7, 4}, {4, 7}, {33, 21}};

    for (size_t c = 0; c < COUNT(turns); c++) {
        CHECK(unwritten(card, out));
        for (size_t i = 0; i < 3 * 96; i++) {
            expected[i] = 0;
            for (uint64_t j = 0; j < turns[c][0]; j++) {
                for (uint64_t k = 0; k < turns[c][1]; k++) {
                    expected[i] += j * k + i + ((j ^ k) & 1);
                }
            }
        }
        CHECK(run(card, &built, "nested", 3, 96, out, turns[c][0], turns[c][1]));
        CHECK(numbers_are(card, out));
    }

    // The tables, from several places on.
    static const uint64_t from[][2] = {{0, 0}, {1, 1}, {255, 3}, {77, 2}, {UINT64_MAX, 7}};

    for (size_t c = 0; c < COUNT(from); c++) {
        CHECK(unwritten(card, out));
        for (size_t i = 0; i < 3 * 96; i++) {
            expected[i] = tabled_many((uint32_t)((i + from[c][0]) & 255)) |
                          (uint64_t)tabled_few[(i / 8 + from[c][1]) & 3] << 32;
        }
        CHECK(run(card, &built, "tables", 3, 96, out, from[c][0], from[c][1]));
        CHECK(numbers_are(card, out));
    }
    card_free(card, out);
    // An entry without parameters.
    CHECK(card_run(card, &built, "idle", 3, most, nullptr, 0) && card_wait(card));
    CHECK(card->failure == 0);
}

// Numbers that lie more than 4 GiB after the address that an entry is
// given: they are read and stored where they are, at an index that is a
// wide number and at one that is a word, and nothing lands near the
// address. A driver that counts the place of a number in 32 bits puts it
// there. Only a card that gives a piece that large shows it.
static void test_far(struct card *card)
{
    enum : size_t { THREADS = 96, ROWS = 6, COUNT_FAR = ROWS * THREADS };
    // The index of the wide number that lies 4 GiB after the address.
    const uint64_t far = UINT64_C(1) << 29;
    static uint64_t there[COUNT_FAR];
    static uint64_t found[COUNT_FAR];
    static uint32_t words[THREADS];
    struct card_memory memory;
    uint64_t drawn = 0x243f6a8885a308d3;

    if (!card_allocate(card, &memory, 8 * far + sizeof there)) {
        CHECK(card->failure == 0);
        printf("skip the numbers beyond 4 GiB on %s: it has no piece that large\n", card->name);
        return;
    }
    const struct card_memory near = card_part(memory, 0, sizeof there);
    const struct card_memory end = card_part(memory, 8 * far, sizeof there);
    const uint64_t parameters[2] = {memory.address, far};

    for (size_t i = 0; i < COUNT_FAR; i++) {
        drawn = drawn * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        there[i] = i < 3 * THREADS ? drawn ^ drawn >> 31 : UNWRITTEN;
        found[i] = UNWRITTEN;
    }
    CHECK(card_write(card, near, found, sizeof found));
    CHECK(card_write(card, end, there, sizeof there));
    CHECK(card_run(card, &built, "far", 1, THREADS, parameters, 2));
    // What the rows hold after the run: the three that were read as they
    // were, and the three that were stored, of which the last is words,
    // one for each thread, before words that no thread stores.
    memcpy(words, &there[2 * THREADS], THREADS * sizeof words[0]);
    for (size_t t = 0; t < THREADS; t++) {
        there[3 * THREADS + t] = there[t] + 1;
        there[4 * THREADS + t] = there[THREADS + t] ^ UINT64_C(0x5a5a5a5a5a5a5a5a);
        words[t] += (uint32_t)t;
    }
    memcpy(&there[5 * THREADS], words, THREADS * sizeof words[0]);
    CHECK(card_read(card, found, end, sizeof found));
    CHECK(memcmp(found, there, sizeof there) == 0);
    CHECK(card_read(card, found, near, sizeof found));
    CHECK(all_bytes((const uint8_t *)found, sizeof found, 0x5c));
    card_free(card, memory);
    CHECK(card->failure == 0);
}

static void test_card_at(size_t index, bool strict)
{
    struct card card;

    memset(&card, 0xa5, sizeof card);
    if (!card_open(&card, index)) {
        // The driver may keep a card for another process. Then all of the
        // object is zeros.
        CHECK(!strict);
        CHECK(all_bytes((const uint8_t *)&card, sizeof card, 0));
        printf("skip card %zu: its driver does not give it out\n", index);
        return;
    }
    CHECK(card.name[0] != 0 && memchr(card.name, 0, CARD_NAME_BYTES) != nullptr);
    CHECK(card.bytes >= (size_t)1 << 30);
    CHECK(card.failure == 0 && card.entries_count == 0);
    CHECK(card.kind == CARD_PTX || card.kind == CARD_SPIRV);
    CHECK(card.threads >= 128 && card.threads <= CARD_THREADS && card.maker != 0);
    if (card.kind == CARD_PTX) {
        CHECK(card.threads == CARD_THREADS && card.maker == CARD_NVIDIA);
    }
    test_memory(&card);
    test_much(&card);
    test_pieces(&card);
    test_order(&card);
    test_programs(&card);
    test_rows(&card);
    if (card.kind == CARD_PTX) {
        test_failure(index, &card);
    }
    CHECK(card.failure == 0);
    card_close(&card);
    CHECK(all_bytes((const uint8_t *)&card, sizeof card, 0));
    // A card that is closed can be closed.
    card_close(&card);
    CHECK(all_bytes((const uint8_t *)&card, sizeof card, 0));

    // The entries of the next test are more than the card has room for
    // beside those of the tests above, so it is opened anew.
    if (!card_open(&card, index)) {
        CHECK(false);
        return;
    }
    test_built(&card);
    test_far(&card);
    card_close(&card);
}

// Cards at work in several threads at once, each of them in one thread. A
// card is opened by one thread and works in a second; the first reads what
// the second left there, and closes it. With fewer cards than threads, a
// card is opened more than once.
enum : size_t { WORKERS = 4, ROUNDS = 64 };

struct worker {
    struct card card;
    struct card_memory out;
    uint64_t first;
    uint64_t numbers[NUMBERS];
    bool good;
};

// Number i of a worker after the given round.
static uint64_t worked(const struct worker *worker, size_t round, size_t i)
{
    return (worker->first + round + (2 * round + 1) * i) * 3 + round;
}

static bool worked_all(struct worker *worker, size_t round)
{
    bool good = card_read(&worker->card, worker->numbers, worker->out, sizeof worker->numbers);

    for (size_t i = 0; i < NUMBERS; i++) {
        good &= worker->numbers[i] == worked(worker, round, i);
    }
    return good;
}

static int work(void *argument)
{
    struct worker *const worker = argument;
    struct card *const card = &worker->card;
    bool good = true;

    for (size_t round = 0; round < ROUNDS && good; round++) {
        card_free(card, worker->out);
        good = card_allocate(card, &worker->out, sizeof worker->numbers) &&
               run(card, &program, "numbers", 8, 128, worker->out, worker->first + round,
                   2 * round + 1) &&
               run(card, &program, "changed", 8, 128, worker->out, 3, round) &&
               worked_all(worker, round);
    }
    worker->good = good;
    return 0;
}

static void test_threads(size_t count, bool strict)
{
    static struct worker workers[WORKERS];
    thrd_t threads[WORKERS];
    size_t opened = 0;
    size_t started = 0;

    static_assert(8 * 128 == NUMBERS);
    while (opened < WORKERS) {
        workers[opened] = (struct worker){.first = 1000003 * (opened + 1)};
        if (!card_open(&workers[opened].card, opened % count)) {
            break;
        }
        opened++;
    }
    CHECK(opened == WORKERS || !strict);
    while (started < opened &&
           thrd_create(&threads[started], work, &workers[started]) == thrd_success) {
        started++;
    }
    CHECK(started == opened);
    for (size_t i = 0; i < started; i++) {
        CHECK(thrd_join(threads[i], nullptr) == thrd_success);
        CHECK(workers[i].good);
        memset(workers[i].numbers, 0, sizeof workers[i].numbers);
        CHECK(worked_all(&workers[i], ROUNDS - 1));
        card_free(&workers[i].card, workers[i].out);
        CHECK(workers[i].card.failure == 0);
    }
    for (size_t i = 0; i < opened; i++) {
        card_close(&workers[i].card);
    }
}

// The calls that are refused. Each is made with a card that has failed,
// which a call that is not refused leaves at once, without its driver.
struct refused {
    size_t index;
    struct card_memory memory;
    size_t at;
    size_t bytes;
    size_t blocks;
    size_t threads;
    size_t most;
    size_t count;
    size_t entries;
    size_t entry;
    size_t kept;
};

static void run_open(void *argument)
{
    const struct refused *const refused = argument;
    struct card card;

    if (card_open(&card, refused->index)) {
        card_close(&card);
    }
}

static void run_part(void *argument)
{
    const struct refused *const refused = argument;
    volatile struct card_memory part = card_part(refused->memory, refused->at, refused->bytes);

    (void)part;
}

static void run_write(void *argument)
{
    const struct refused *const refused = argument;
    struct card card = failed_card();
    uint8_t bytes[16] = {0};

    if (card_write(&card, refused->memory, bytes, refused->bytes)) {
        abort();
    }
}

static void run_read(void *argument)
{
    const struct refused *const refused = argument;
    struct card card = failed_card();
    uint8_t bytes[16];

    if (card_read(&card, bytes, refused->memory, refused->bytes)) {
        abort();
    }
}

// A card with some entries, the first of the names below, each kept for
// blocks of `kept` threads, and a run of the one that is named.
static const char *const names[CARD_ENTRIES + 1] = {
    "n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9", "n10", "n11", "n12", "n13", "n14",
    "n15", "n16", "n17", "n18", "n19", "n20", "n21", "n22", "n23", "n24", "n25", "n26", "n27",
    "n28", "n29", "n30", "n31", "n32",
};

static void run_run(void *argument)
{
    const struct refused *const refused = argument;
    struct card card = failed_card();
    const uint64_t parameters[CARD_PARAMETERS + 1] = {0};

    card.threads = refused->most;
    for (size_t i = 0; i < refused->entries; i++) {
        card.entries[i] =
            (struct card_entry){.program = &other, .name = names[i], .threads = refused->kept};
    }
    card.entries_count = refused->entries;
    if (card_run(&card, &other, names[refused->entry], refused->blocks, refused->threads,
                 parameters, refused->count)) {
        abort();
    }
}

static void test_refused(void)
{
    struct refused refused = {
        .memory = {.address = 4096, .bytes = 16},
        .blocks = 1,
        .threads = 1,
        .most = CARD_THREADS,
        .kept = 1,
    };

    // A card that the machine has not. One that it has is opened by the
    // process that forks, never by the one that was forked: the driver is
    // good for one of the two.
    refused.index = card_count();
    CHECK(card_count() == refused.index);
    CHECK(check_aborts(run_open, &refused));
    refused.index = SIZE_MAX;
    CHECK(check_aborts(run_open, &refused));

    // A part that is not within its piece.
    static const size_t parts[][3] = {{0, 16, 0}, {16, 0, 0}, {5, 11, 0}, {0, 17, 1},
                                      {17, 0, 1}, {5, 12, 1}, {16, 1, 1}, {1, SIZE_MAX, 1}};

    for (size_t c = 0; c < COUNT(parts); c++) {
        refused.at = parts[c][0];
        refused.bytes = parts[c][1];
        CHECK(check_aborts(run_part, &refused) == (parts[c][2] != 0));
    }

    // More bytes than the piece has.
    refused.bytes = 16;
    CHECK(!check_aborts(run_write, &refused));
    CHECK(!check_aborts(run_read, &refused));
    refused.bytes = 17;
    CHECK(check_aborts(run_write, &refused));
    CHECK(check_aborts(run_read, &refused));

    // No blocks and too many, no threads and too many, more threads than
    // the card has in a block, too many parameters.
    CHECK(!check_aborts(run_run, &refused));
    refused.blocks = 0;
    CHECK(check_aborts(run_run, &refused));
    refused.blocks = CARD_BLOCKS;
    CHECK(!check_aborts(run_run, &refused));
    refused.blocks = CARD_BLOCKS + 1;
    CHECK(check_aborts(run_run, &refused));
    refused.blocks = 1;
    refused.threads = 0;
    CHECK(check_aborts(run_run, &refused));
    refused.threads = CARD_THREADS;
    refused.kept = CARD_THREADS;
    CHECK(!check_aborts(run_run, &refused));
    refused.threads = CARD_THREADS + 1;
    refused.kept = CARD_THREADS + 1;
    CHECK(check_aborts(run_run, &refused));
    refused.most = 128;
    refused.threads = 128;
    refused.kept = 128;
    CHECK(!check_aborts(run_run, &refused));
    refused.threads = 129;
    refused.kept = 129;
    CHECK(check_aborts(run_run, &refused));
    refused.most = CARD_THREADS;
    refused.threads = 1;
    refused.kept = 1;
    refused.count = CARD_PARAMETERS;
    CHECK(!check_aborts(run_run, &refused));
    refused.count = CARD_PARAMETERS + 1;
    CHECK(check_aborts(run_run, &refused));
    refused.count = 0;

    // An entry that a card has not, where it keeps one fewer than it can
    // and where it keeps all that it can; and one that it has, there. An
    // entry that it has for blocks of another size is one that it has not.
    refused.entry = CARD_ENTRIES;
    refused.entries = CARD_ENTRIES - 1;
    CHECK(!check_aborts(run_run, &refused));
    refused.entries = CARD_ENTRIES;
    CHECK(check_aborts(run_run, &refused));
    refused.entry = CARD_ENTRIES - 1;
    CHECK(!check_aborts(run_run, &refused));
    refused.kept = 2;
    CHECK(check_aborts(run_run, &refused));
    refused.entries = CARD_ENTRIES - 1;
    refused.entry = 0;
    CHECK(!check_aborts(run_run, &refused));
}

void test_card(void)
{
    // A card that the tests were told of has to open.
    const bool strict = getenv("RESONANCENET_CARDS") != nullptr;
    const size_t count = check_cards();
    struct card failed = failed_card();

    test_refused();
    CHECK(does_nothing(&failed));
    if (count == 0) {
        printf("skip the cards: there is none to test with\n");
        return;
    }
    // The cards are counted by now, and a limit changes nothing.
    const size_t all = card_count();

    card_limit(0);
    CHECK(card_count() == all);
    for (size_t index = 0; index < count; index++) {
        test_card_at(index, strict);
    }
    test_threads(count, strict);
}
