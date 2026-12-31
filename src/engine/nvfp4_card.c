// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/nvfp4_backend.h"

#include "crypto/bytes.h"
#include "engine/card_code.h"

#include <assert.h>
#include <string.h>

// The functions of nvfp4_card.h: they put a matrix into the memory of a
// card, fetch one, and start the programs that multiply and that make
// matrices of floats.

static const struct card_program nvfp4_card_program = {
    .ptx = nvfp4_card_ptx,
    .build = nvfp4_card_spirv,
};

// What nvfp4.c computes around the products needs nothing of a card but its
// integers: a program of entries that are described by the functions of
// card_code.h, once for every kind of card. An entry computes what nvfp4.c
// computes, step for step, on the bits of the floats and on the bytes of a
// matrix as a card keeps them (nvfp4_backend.h). Where that file has a
// condition, an entry computes both ways and chooses, so that every thread
// of a block takes the same way: no shift of what is not chosen is by all
// the bits of a number.

enum : size_t {
    // The threads of a block of these entries. Every card has blocks of so
    // many.
    NVFP4_ENTRY_THREADS = 128,
    // The numbers that one block finds the largest of.
    NVFP4_ENTRY_PIECE = 4096,
    // The words of a record up to its scales, and of the elements of one
    // vector in it.
    NVFP4_ENTRY_SCALES = NVFP4_CARD_VECTORS * NVFP4_CARD_ELEMENTS / 4,
    NVFP4_ENTRY_WORDS = NVFP4_CARD_ELEMENTS / 4,
};

// A number that an entry declares, a word and a wide number; a word as a
// wide number, and the low word of a wide number; and one of two values,
// the first where a condition holds.
static uint32_t nvfp4_entry_word(struct card_code *code, uint32_t value)
{
    return card_code_number(code, CARD_WORD, value);
}

static uint32_t nvfp4_entry_wide(struct card_code *code, uint64_t value)
{
    return card_code_number(code, CARD_WIDE, value);
}

static uint32_t nvfp4_entry_widen(struct card_code *code, uint32_t word)
{
    return card_code_one(code, CARD_OP_U_CONVERT, CARD_WIDE, word);
}

static uint32_t nvfp4_entry_low(struct card_code *code, uint32_t wide)
{
    return card_code_one(code, CARD_OP_U_CONVERT, CARD_WORD, wide);
}

static uint32_t nvfp4_entry_pick(struct card_code *code, enum card_type type,
                                 uint32_t condition, uint32_t a, uint32_t b)
{
    return card_code_three(code, CARD_OP_SELECT, type, condition, a, b);
}

// An operation on two values whose result is a word, a wide number, and
// true or false.
static uint32_t nvfp4_entry_op(struct card_code *code, enum card_op op, uint32_t a, uint32_t b)
{
    return card_code_two(code, op, CARD_WORD, a, b);
}

static uint32_t nvfp4_entry_far(struct card_code *code, enum card_op op, uint32_t a, uint32_t b)
{
    return card_code_two(code, op, CARD_WIDE, a, b);
}

static uint32_t nvfp4_entry_is(struct card_code *code, enum card_op op, uint32_t a, uint32_t b)
{
    return card_code_two(code, op, CARD_BOOL, a, b);
}

// A word and a constant: their sum, the word shifted either way by so many
// bits, and the bits that it has of a mask.
static uint32_t nvfp4_entry_plus(struct card_code *code, uint32_t a, uint32_t number)
{
    return nvfp4_entry_op(code, CARD_OP_I_ADD, a, nvfp4_entry_word(code, number));
}

static uint32_t nvfp4_entry_right(struct card_code *code, uint32_t a, uint32_t bits)
{
    return nvfp4_entry_op(code, CARD_OP_SHIFT_RIGHT_LOGICAL, a, nvfp4_entry_word(code, bits));
}

static uint32_t nvfp4_entry_left(struct card_code *code, uint32_t a, uint32_t bits)
{
    return nvfp4_entry_op(code, CARD_OP_SHIFT_LEFT_LOGICAL, a, nvfp4_entry_word(code, bits));
}

static uint32_t nvfp4_entry_masked(struct card_code *code, uint32_t a, uint32_t mask)
{
    return nvfp4_entry_op(code, CARD_OP_BITWISE_AND, a, nvfp4_entry_word(code, mask));
}

// The exponent of a matrix whose largest magnitude is given, a word with
// its sign: nvfp4_exponent().
static uint32_t nvfp4_entry_exponent(struct card_code *code, uint32_t largest)
{
    const uint32_t field = nvfp4_entry_right(code, largest, 23);
    const uint32_t fraction = nvfp4_entry_masked(code, largest, 0x7fffff);
    const uint32_t beyond = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, fraction,
                                           nvfp4_entry_word(code, 0x280000));
    const uint32_t one = nvfp4_entry_word(code, 1);
    const uint32_t more = nvfp4_entry_pick(code, CARD_WORD, beyond, one,
                                           nvfp4_entry_word(code, 0));
    const uint32_t lowered = nvfp4_entry_plus(code, field, (uint32_t)-138);
    const uint32_t exponent = nvfp4_entry_op(code, CARD_OP_I_ADD, lowered, more);
    const uint32_t least = nvfp4_entry_word(code, (uint32_t)NVFP4_EXPONENT_MIN);
    const uint32_t most = nvfp4_entry_word(code, (uint32_t)NVFP4_EXPONENT_MAX);
    const uint32_t below = nvfp4_entry_is(code, CARD_OP_S_LESS_THAN, exponent, least);
    const uint32_t above = nvfp4_entry_is(code, CARD_OP_S_GREATER_THAN, exponent, most);
    const uint32_t within = nvfp4_entry_pick(code, CARD_WORD, above, most, exponent);

    return nvfp4_entry_pick(code, CARD_WORD, below, least, within);
}

// The largest magnitude of a piece of floats, for each block the piece
// that has its number: the floats of an array are so many pieces of
// NVFP4_ENTRY_PIECE floats, the last of them of those that are left. A
// thread goes through every 128th float of the piece from its own place
// on, and the first thread puts together what each of them found. The
// parameters: where the results go, a word for each piece; the floats; the
// floats of an array and its pieces; and whether what is written is not
// the largest magnitude but the exponent that it gives a matrix.
//
// A magnitude is the bits of a float that it is, so the largest of the
// results of some pieces is found by the same entry.
static void nvfp4_entry_largest(struct card_code *code)
{
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t values = card_code_parameter(code, 1);
    const uint32_t size = card_code_parameter(code, 2);
    const uint32_t per = card_code_parameter(code, 3);
    const uint32_t last = card_code_parameter(code, 4);
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t thread = card_code_thread(code);
    const uint32_t piece = nvfp4_entry_widen(code, card_code_block(code));
    const uint32_t array = nvfp4_entry_far(code, CARD_OP_U_DIV, piece, per);
    const uint32_t part = nvfp4_entry_far(code, CARD_OP_U_MOD, piece, per);
    const uint32_t before = nvfp4_entry_far(code, CARD_OP_I_MUL, part,
                                            nvfp4_entry_wide(code, NVFP4_ENTRY_PIECE));
    const uint32_t arrays = nvfp4_entry_far(code, CARD_OP_I_MUL, array, size);
    const uint32_t from = nvfp4_entry_far(code, CARD_OP_I_ADD, arrays, before);
    const uint32_t left = nvfp4_entry_far(code, CARD_OP_I_SUB, size, before);
    const uint32_t whole = nvfp4_entry_wide(code, NVFP4_ENTRY_PIECE);
    const uint32_t short_one = nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, left, whole);
    const uint32_t length = nvfp4_entry_pick(code, CARD_WIDE, short_one, left, whole);
    const uint32_t step = nvfp4_entry_wide(code, NVFP4_ENTRY_THREADS);
    const uint32_t shared = card_code_shared(code, NVFP4_ENTRY_THREADS);
    const uint32_t at = card_code_variable(code, CARD_WIDE);
    const uint32_t most = card_code_variable(code, CARD_WORD);

    card_code_set(code, at, nvfp4_entry_widen(code, thread));
    card_code_set(code, most, zero);
    card_code_loop(code);
    const uint32_t now = card_code_get(code, CARD_WIDE, at);

    card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, now, length));
    const uint32_t place = nvfp4_entry_far(code, CARD_OP_I_ADD, from, now);
    const uint32_t magnitude = nvfp4_entry_masked(
        code, card_code_load(code, CARD_WORD, values, place), 0x7fffffff);
    const uint32_t held = card_code_get(code, CARD_WORD, most);
    const uint32_t larger = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, magnitude, held);

    card_code_set(code, most, nvfp4_entry_pick(code, CARD_WORD, larger, magnitude, held));
    card_code_set(code, at, nvfp4_entry_far(code, CARD_OP_I_ADD, now, step));
    card_code_end(code);
    card_code_shared_store(code, shared, thread, card_code_get(code, CARD_WORD, most));
    card_code_barrier(code);
    card_code_if(code, nvfp4_entry_is(code, CARD_OP_I_EQUAL, thread, zero));
    const uint32_t all = card_code_variable(code, CARD_WORD);
    const uint32_t other = card_code_variable(code, CARD_WORD);

    card_code_set(code, all, zero);
    card_code_set(code, other, zero);
    card_code_loop(code);
    const uint32_t which = card_code_get(code, CARD_WORD, other);

    card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, which,
                                         nvfp4_entry_word(code, NVFP4_ENTRY_THREADS)));
    const uint32_t found = card_code_shared_load(code, shared, which);
    const uint32_t so_far = card_code_get(code, CARD_WORD, all);
    const uint32_t more = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, found, so_far);

    card_code_set(code, all, nvfp4_entry_pick(code, CARD_WORD, more, found, so_far));
    card_code_set(code, other, nvfp4_entry_plus(code, which, 1));
    card_code_end(code);
    const uint32_t largest = card_code_get(code, CARD_WORD, all);
    const uint32_t exponent = nvfp4_entry_exponent(code, largest);
    const uint32_t asked = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, last,
                                          nvfp4_entry_wide(code, 0));

    card_code_store(code, CARD_WORD, out, piece,
                    nvfp4_entry_pick(code, CARD_WORD, asked, exponent, largest));
    card_code_end(code);
}

// Where a thread stands that has one group of one vector for its own. The
// threads follow each other as the bytes of the matrices do in the memory
// of a card: 32 threads for the vectors of a record, the records of a
// matrix one after another, by the vectors and for the same vectors by the
// groups, and matrix after matrix.
struct nvfp4_entry_place {
    // The matrix, a word; the vector in it and the group of the vector,
    // wide numbers; and the vector among the 32 of its record, a word.
    uint32_t matrix;
    uint32_t vector;
    uint32_t group;
    uint32_t within;
    // The address of the record.
    uint32_t record;
    // Whether there is such a record, and whether its matrix has the
    // vector: a matrix whose vectors do not fill its last records has
    // zeros there.
    uint32_t there;
    uint32_t exists;
};

// That place, for `count` matrices of `rows` vectors of `groups` groups,
// all wide numbers, whose records begin at an address.
static struct nvfp4_entry_place nvfp4_entry_place(struct card_code *code, uint32_t records,
                                                  uint32_t count, uint32_t rows,
                                                  uint32_t groups)
{
    struct nvfp4_entry_place place;
    const uint32_t block = nvfp4_entry_widen(code, card_code_block(code));
    const uint32_t before = nvfp4_entry_far(code, CARD_OP_I_MUL, block,
                                            nvfp4_entry_wide(code, NVFP4_ENTRY_THREADS));
    const uint32_t thread = card_code_thread(code);
    const uint32_t number = nvfp4_entry_far(code, CARD_OP_I_ADD, before,
                                            nvfp4_entry_widen(code, thread));
    const uint32_t five = nvfp4_entry_word(code, 5);
    // The number of the record is a word, as nvfp4_card_groups_blocks()
    // sees to.
    const uint32_t record = nvfp4_entry_low(
        code, nvfp4_entry_far(code, CARD_OP_SHIFT_RIGHT_LOGICAL, number, five));
    const uint32_t more = nvfp4_entry_far(code, CARD_OP_I_ADD, rows,
                                          nvfp4_entry_wide(code, NVFP4_CARD_VECTORS - 1));
    const uint32_t sets = nvfp4_entry_low(
        code, nvfp4_entry_far(code, CARD_OP_SHIFT_RIGHT_LOGICAL, more, five));
    const uint32_t along = nvfp4_entry_low(code, groups);
    const uint32_t each = nvfp4_entry_op(code, CARD_OP_I_MUL, sets, along);
    const uint32_t inside = nvfp4_entry_op(code, CARD_OP_U_MOD, record, each);
    const uint32_t set = nvfp4_entry_op(code, CARD_OP_U_DIV, inside, along);
    const uint32_t first = nvfp4_entry_widen(code, nvfp4_entry_left(code, set, 5));
    const uint32_t size = nvfp4_entry_wide(code, NVFP4_CARD_RECORD);
    const uint32_t bytes = nvfp4_entry_far(code, CARD_OP_I_MUL, nvfp4_entry_widen(code, record),
                                           size);

    place.matrix = nvfp4_entry_op(code, CARD_OP_U_DIV, record, each);
    place.within = nvfp4_entry_masked(code, thread, NVFP4_CARD_VECTORS - 1);
    place.vector = nvfp4_entry_far(code, CARD_OP_I_ADD, first,
                                   nvfp4_entry_widen(code, place.within));
    place.group = nvfp4_entry_widen(code, nvfp4_entry_op(code, CARD_OP_U_MOD, inside, along));
    place.record = nvfp4_entry_far(code, CARD_OP_I_ADD, records, bytes);
    place.there = nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, nvfp4_entry_widen(code, place.matrix),
                                 count);
    const uint32_t has = nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, place.vector, rows);

    place.exists = nvfp4_entry_is(code, CARD_OP_LOGICAL_AND, place.there, has);
    return place;
}

// The place of the first float of the group among all floats, a wide
// number, and how far it is from a float to the next of the group. The
// floats of a matrix are its vectors one after another; or, where `turned`
// is true, the vectors of the matrix the other way round, element j of
// vector i as float i of vector j.
struct nvfp4_entry_floats {
    uint32_t first;
    uint32_t step;
};

static struct nvfp4_entry_floats nvfp4_entry_floats(struct card_code *code,
                                                    const struct nvfp4_entry_place *place,
                                                    uint32_t rows, uint32_t groups,
                                                    uint32_t turned)
{
    struct nvfp4_entry_floats floats;
    const uint32_t six = nvfp4_entry_word(code, 6);
    const uint32_t length = nvfp4_entry_far(code, CARD_OP_SHIFT_LEFT_LOGICAL, groups, six);
    const uint32_t all = nvfp4_entry_far(code, CARD_OP_I_MUL, rows, length);
    const uint32_t before = nvfp4_entry_far(code, CARD_OP_I_MUL,
                                            nvfp4_entry_widen(code, place->matrix), all);
    const uint32_t element = nvfp4_entry_far(code, CARD_OP_SHIFT_LEFT_LOGICAL, place->group, six);
    // As they are: the vector, then the element.
    const uint32_t down = nvfp4_entry_far(code, CARD_OP_I_MUL, place->vector, length);
    const uint32_t plain = nvfp4_entry_far(code, CARD_OP_I_ADD, down, element);
    // The other way round: the element, then the vector.
    const uint32_t across = nvfp4_entry_far(code, CARD_OP_I_MUL, element, rows);
    const uint32_t other = nvfp4_entry_far(code, CARD_OP_I_ADD, across, place->vector);
    const uint32_t inside = nvfp4_entry_pick(code, CARD_WIDE, turned, other, plain);

    floats.first = nvfp4_entry_far(code, CARD_OP_I_ADD, before, inside);
    floats.step = nvfp4_entry_pick(code, CARD_WIDE, turned, rows, nvfp4_entry_wide(code, 1));
    return floats;
}

// The place of float `number` of the group, which is a word.
static uint32_t nvfp4_entry_float_at(struct card_code *code, struct nvfp4_entry_floats floats,
                                     uint32_t number)
{
    const uint32_t along = nvfp4_entry_far(code, CARD_OP_I_MUL, nvfp4_entry_widen(code, number),
                                           floats.step);

    return nvfp4_entry_far(code, CARD_OP_I_ADD, floats.first, along);
}

// The two parts of a scale, words: nvfp4_scale_mantissa() and
// nvfp4_scale_exponent().
static uint32_t nvfp4_entry_scale_mantissa(struct card_code *code, uint32_t scale)
{
    const uint32_t field = nvfp4_entry_right(code, scale, 3);
    const uint32_t low = nvfp4_entry_masked(code, scale, 7);
    const uint32_t plain = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, field,
                                          nvfp4_entry_word(code, 0));

    return nvfp4_entry_pick(code, CARD_WORD, plain, nvfp4_entry_plus(code, low, 8), low);
}

static uint32_t nvfp4_entry_scale_exponent(struct card_code *code, uint32_t scale)
{
    const uint32_t field = nvfp4_entry_right(code, scale, 3);
    const uint32_t plain = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, field,
                                          nvfp4_entry_word(code, 0));

    return nvfp4_entry_pick(code, CARD_WORD, plain, field, nvfp4_entry_word(code, 1));
}

// Where word `word` of the eight of a vector's elements lies in a record,
// counted in words from the first of the vector: nvfp4_card_word().
static uint32_t nvfp4_entry_word_at(uint32_t word)
{
    return 2 * (word % 4) + word / 4;
}

// The floats that the values of one group of a vector are, from its record:
// what nvfp4_values() writes for them, each stored at its place among the
// floats. `halves` is the table of twice an element by its code, `within`
// the vector among the 32 of the record, and `exponent` that of the
// matrix.
static void nvfp4_entry_group_values(struct card_code *code, uint32_t halves, uint32_t record,
                                     uint32_t within, uint32_t exponent, uint32_t values,
                                     struct nvfp4_entry_floats floats)
{
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t one = nvfp4_entry_word(code, 1);
    const uint32_t scales = card_code_load(code, CARD_WORD, record,
                                           nvfp4_entry_plus(code, within, NVFP4_ENTRY_SCALES));
    const uint32_t codes_at = nvfp4_entry_left(code, within, 3);
    const uint32_t at = card_code_variable(code, CARD_WORD);

    for (uint32_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        const uint32_t scale = nvfp4_entry_masked(code, nvfp4_entry_right(code, scales, 8 * block),
                                                  255);
        const uint32_t mantissa = nvfp4_entry_scale_mantissa(code, scale);
        // A value is half * mantissa * 2^(exponent - 11) times the power of
        // two of its matrix, and the field of a float is its exponent and
        // 127.
        const uint32_t raised = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                               nvfp4_entry_scale_exponent(code, scale), exponent);
        const uint32_t field = nvfp4_entry_plus(code, raised, 127 - 11);

        for (uint32_t half = 0; half < 2; half++) {
            const uint32_t word = 2 * block + half;
            const uint32_t codes = card_code_load(
                code, CARD_WORD, record,
                nvfp4_entry_plus(code, codes_at, nvfp4_entry_word_at(word)));

            card_code_set(code, at, zero);
            card_code_loop(code);
            const uint32_t now = card_code_get(code, CARD_WORD, at);

            card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, now,
                                                 nvfp4_entry_word(code, 8)));
            const uint32_t by = nvfp4_entry_left(code, now, 2);
            const uint32_t element = nvfp4_entry_masked(
                code, nvfp4_entry_op(code, CARD_OP_SHIFT_RIGHT_LOGICAL, codes, by), 15);
            const uint32_t twice = card_code_table_load(code, halves, element);
            const uint32_t number = nvfp4_entry_op(code, CARD_OP_I_MUL, twice, mantissa);
            const uint32_t negative = nvfp4_entry_is(code, CARD_OP_S_LESS_THAN, number, zero);
            const uint32_t other = nvfp4_entry_op(code, CARD_OP_I_SUB, zero, number);
            const uint32_t magnitude = nvfp4_entry_pick(code, CARD_WORD, negative, other, number);
            const uint32_t nothing = nvfp4_entry_is(code, CARD_OP_I_EQUAL, magnitude, zero);
            // The magnitude is a whole number of a byte at most: with its
            // highest bit at the top of the 24 of a mantissa it is the
            // mantissa of its float, and nothing is rounded. Nothing has
            // no such bit, and is not shifted.
            const uint32_t top = card_code_top(code, magnitude);
            const uint32_t to_top = nvfp4_entry_op(code, CARD_OP_I_SUB,
                                                   nvfp4_entry_word(code, 23), top);
            const uint32_t up = nvfp4_entry_pick(code, CARD_WORD, nothing, zero, to_top);
            const uint32_t aligned = nvfp4_entry_op(code, CARD_OP_SHIFT_LEFT_LOGICAL, magnitude,
                                                    up);
            const uint32_t fraction = nvfp4_entry_masked(code, aligned, 0x7fffff);
            const uint32_t high = nvfp4_entry_left(
                code, nvfp4_entry_op(code, CARD_OP_I_ADD, field, top), 23);
            const uint32_t size = nvfp4_entry_op(code, CARD_OP_BITWISE_OR, high, fraction);
            const uint32_t sign = nvfp4_entry_pick(code, CARD_WORD, negative,
                                                   nvfp4_entry_word(code, 0x80000000), zero);
            const uint32_t bits = nvfp4_entry_op(code, CARD_OP_BITWISE_OR, size, sign);
            const uint32_t index = nvfp4_entry_float_at(code, floats,
                                                        nvfp4_entry_plus(code, now, 8 * word));

            card_code_store(code, CARD_WORD, values, index,
                            nvfp4_entry_pick(code, CARD_WORD, nothing, zero, bits));
            card_code_set(code, at, nvfp4_entry_op(code, CARD_OP_I_ADD, now, one));
            card_code_end(code);
        }
    }
}

// The table of twice the value of an element by its code, a word with its
// sign.
static uint32_t nvfp4_entry_halves(struct card_code *code)
{
    uint32_t halves[16];

    for (size_t i = 0; i < 16; i++) {
        halves[i] = (uint32_t)nvfp4_halves[i];
    }
    return card_code_table(code, halves, 16);
}

// nvfp4_values() for the group of a thread: the floats, the matrices and
// their exponents, the vectors and the groups of a matrix, the number of
// the matrices, and whether the floats of a matrix are written the other
// way round.
static void nvfp4_entry_values(struct card_code *code)
{
    const uint32_t values = card_code_parameter(code, 0);
    const uint32_t records = card_code_parameter(code, 1);
    const uint32_t exponents = card_code_parameter(code, 2);
    const uint32_t rows = card_code_parameter(code, 3);
    const uint32_t groups = card_code_parameter(code, 4);
    const uint32_t count = card_code_parameter(code, 5);
    const uint32_t other = card_code_parameter(code, 6);
    const uint32_t turned = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, other,
                                           nvfp4_entry_wide(code, 0));
    const struct nvfp4_entry_place place = nvfp4_entry_place(code, records, count, rows, groups);
    const struct nvfp4_entry_floats floats = nvfp4_entry_floats(code, &place, rows, groups,
                                                               turned);
    const uint32_t halves = nvfp4_entry_halves(code);

    card_code_if(code, place.exists);
    const uint32_t exponent = card_code_load(code, CARD_WORD, exponents, place.matrix);

    nvfp4_entry_group_values(code, halves, place.record, place.within, exponent, values, floats);
    card_code_end(code);
}

// The values of chosen vectors of one matrix, for the group of a thread:
// the floats, `chosen` vectors of the length of the matrix one after
// another; the matrix and its exponent; the groups of a vector; the
// number of the chosen; and which they are, a word for each. The threads
// follow each other by the chosen vectors, and for one of them by its
// groups.
static void nvfp4_entry_values_of(struct card_code *code)
{
    const uint32_t values = card_code_parameter(code, 0);
    const uint32_t records = card_code_parameter(code, 1);
    const uint32_t exponents = card_code_parameter(code, 2);
    const uint32_t groups = card_code_parameter(code, 3);
    const uint32_t chosen = card_code_parameter(code, 4);
    const uint32_t which = card_code_parameter(code, 5);
    const uint32_t block = nvfp4_entry_widen(code, card_code_block(code));
    const uint32_t before = nvfp4_entry_far(code, CARD_OP_I_MUL, block,
                                            nvfp4_entry_wide(code, NVFP4_ENTRY_THREADS));
    const uint32_t number = nvfp4_entry_far(code, CARD_OP_I_ADD, before,
                                            nvfp4_entry_widen(code, card_code_thread(code)));
    const uint32_t one_of = nvfp4_entry_far(code, CARD_OP_U_DIV, number, groups);
    const uint32_t group = nvfp4_entry_far(code, CARD_OP_U_MOD, number, groups);
    const uint32_t halves = nvfp4_entry_halves(code);
    const uint32_t six = nvfp4_entry_word(code, 6);

    card_code_if(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, one_of, chosen));
    const uint32_t vector = card_code_load(code, CARD_WORD, which, one_of);
    const uint32_t exponent = card_code_load(code, CARD_WORD, exponents,
                                             nvfp4_entry_word(code, 0));
    // The record of the vector for the group, and where its floats go.
    const uint32_t set = nvfp4_entry_widen(code, nvfp4_entry_right(code, vector, 5));
    const uint32_t sets = nvfp4_entry_far(code, CARD_OP_I_MUL, set, groups);
    const uint32_t record_number = nvfp4_entry_far(code, CARD_OP_I_ADD, sets, group);
    const uint32_t bytes = nvfp4_entry_far(code, CARD_OP_I_MUL, record_number,
                                           nvfp4_entry_wide(code, NVFP4_CARD_RECORD));
    const uint32_t record = nvfp4_entry_far(code, CARD_OP_I_ADD, records, bytes);
    const uint32_t length = nvfp4_entry_far(code, CARD_OP_SHIFT_LEFT_LOGICAL, groups, six);
    const uint32_t down = nvfp4_entry_far(code, CARD_OP_I_MUL, one_of, length);
    struct nvfp4_entry_floats floats;

    floats.first = nvfp4_entry_far(
        code, CARD_OP_I_ADD, down,
        nvfp4_entry_far(code, CARD_OP_SHIFT_LEFT_LOGICAL, group, six));
    floats.step = nvfp4_entry_wide(code, 1);
    nvfp4_entry_group_values(code, halves, record,
                             nvfp4_entry_masked(code, vector, NVFP4_CARD_VECTORS - 1), exponent,
                             values, floats);
    card_code_end(code);
}

// The scale of a block whose largest magnitude is given, a word, in a
// matrix of the given exponent: nvfp4_scale(). `above` says which of the
// two scales it is where this code is compiled, not on the card.
static uint32_t nvfp4_entry_scale(struct card_code *code, uint32_t largest, uint32_t exponent,
                                  bool above)
{
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t one = nvfp4_entry_word(code, 1);
    const uint32_t field = nvfp4_entry_right(code, largest, 23);
    const uint32_t highest = nvfp4_entry_word(code, 0x800000);
    const uint32_t mantissa = nvfp4_entry_op(code, CARD_OP_BITWISE_OR,
                                             nvfp4_entry_masked(code, largest, 0x7fffff),
                                             highest);
    // power, a word with its sign: field - 128, and one less where the
    // mantissa is below a half more than its highest bit.
    const uint32_t small = nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, mantissa,
                                          nvfp4_entry_word(code, 0xc00000));
    const uint32_t less = nvfp4_entry_pick(code, CARD_WORD, small, one, zero);
    const uint32_t power = nvfp4_entry_op(code, CARD_OP_I_SUB,
                                          nvfp4_entry_plus(code, field, (uint32_t)-128), less);
    // The exponent of the scales, the lowest for all below it.
    const uint32_t wanted = nvfp4_entry_op(code, CARD_OP_I_SUB, nvfp4_entry_plus(code, power, 6),
                                           exponent);
    const uint32_t low = nvfp4_entry_is(code, CARD_OP_S_LESS_THAN, wanted, one);
    const uint32_t scale_exponent = nvfp4_entry_pick(code, CARD_WORD, low, one, wanted);
    const uint32_t both = nvfp4_entry_op(code, CARD_OP_I_ADD, scale_exponent, exponent);
    const uint32_t shift = nvfp4_entry_plus(code, nvfp4_entry_op(code, CARD_OP_I_SUB, both, field),
                                            141);
    // From 24 on the quotient is below a half. What is computed for such a
    // shift is not taken, and is computed with one that a word has room
    // for.
    const uint32_t last = nvfp4_entry_word(code, 23);
    const uint32_t far = nvfp4_entry_is(code, CARD_OP_S_GREATER_THAN, shift, last);
    const uint32_t by = nvfp4_entry_pick(code, CARD_WORD, far, last, shift);
    const uint32_t whole = nvfp4_entry_op(code, CARD_OP_SHIFT_RIGHT_LOGICAL, mantissa, by);
    const uint32_t three = nvfp4_entry_word(code, 3);
    const uint32_t floor = nvfp4_entry_op(code, CARD_OP_U_DIV, whole, three);
    const uint32_t over = nvfp4_entry_op(code, CARD_OP_I_SUB, whole,
                                         nvfp4_entry_op(code, CARD_OP_I_MUL, floor, three));
    const uint32_t bit = nvfp4_entry_op(code, CARD_OP_SHIFT_LEFT_LOGICAL, one, by);
    const uint32_t below = nvfp4_entry_op(code, CARD_OP_BITWISE_AND, mantissa,
                                          nvfp4_entry_op(code, CARD_OP_I_SUB, bit, one));
    const uint32_t rest = nvfp4_entry_op(
        code, CARD_OP_BITWISE_OR,
        nvfp4_entry_op(code, CARD_OP_SHIFT_LEFT_LOGICAL, over, by), below);
    uint32_t up;

    if (above) {
        // Up from anything that is left.
        up = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, rest, zero);
    } else {
        // Up from more than half of the divisor, and from half of it to an
        // even number.
        const uint32_t half = nvfp4_entry_op(code, CARD_OP_SHIFT_LEFT_LOGICAL, three,
                                             nvfp4_entry_op(code, CARD_OP_I_SUB, by, one));
        const uint32_t odd = nvfp4_entry_op(code, CARD_OP_BITWISE_AND, floor, one);

        up = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN,
                            nvfp4_entry_op(code, CARD_OP_I_ADD, rest, odd), half);
    }
    const uint32_t number = nvfp4_entry_op(code, CARD_OP_I_ADD, floor,
                                           nvfp4_entry_pick(code, CARD_WORD, up, one, zero));
    const uint32_t high = nvfp4_entry_left(
        code, nvfp4_entry_op(code, CARD_OP_I_SUB, scale_exponent, one), 3);
    const uint32_t byte = nvfp4_entry_op(code, CARD_OP_I_ADD, high, number);
    // A magnitude beyond the largest scale gets the largest.
    const uint32_t most = nvfp4_entry_word(code, NVFP4_SCALE_MAX);
    const uint32_t beyond = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, byte, most);
    const uint32_t near = nvfp4_entry_pick(code, CARD_WORD, beyond, most, byte);
    uint32_t none = zero;

    if (above) {
        // The smallest scale there is, above a magnitude that is not zero.
        const uint32_t some = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, largest, zero);

        none = nvfp4_entry_pick(code, CARD_WORD, some, one, zero);
    }
    return nvfp4_entry_pick(code, CARD_WORD, far, none, near);
}

// Brings scales together, the four of a group or the sixteen that 64
// vectors have for one: nvfp4_gather().
static void nvfp4_entry_gather(struct card_code *code, uint32_t *scales, size_t count)
{
    const uint32_t zero = nvfp4_entry_word(code, 0);
    uint32_t highest = nvfp4_entry_word(code, 1);

    for (size_t i = 0; i < count; i++) {
        const uint32_t exponent = nvfp4_entry_scale_exponent(code, scales[i]);
        const uint32_t more = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, exponent, highest);

        highest = nvfp4_entry_pick(code, CARD_WORD, more, exponent, highest);
    }
    const uint32_t limit = nvfp4_entry_plus(code, highest, (uint32_t)-1);
    const uint32_t raised = nvfp4_entry_left(code, limit, 3);

    for (size_t i = 0; i < count; i++) {
        const uint32_t exponent = nvfp4_entry_scale_exponent(code, scales[i]);
        const uint32_t some = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, scales[i], zero);
        const uint32_t under = nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, exponent, limit);
        const uint32_t low = nvfp4_entry_is(code, CARD_OP_LOGICAL_AND, some, under);

        scales[i] = nvfp4_entry_pick(code, CARD_WORD, low, raised, scales[i]);
    }
}

// The limits between the codes of the elements of a block under a scale,
// as the table of the middles has them: where the row of the scale begins
// there, what is added to each of its entries, and whether the scale is
// zero, under which every element is.
struct nvfp4_entry_limits {
    uint32_t row;
    uint32_t power;
    uint32_t none;
};

static struct nvfp4_entry_limits nvfp4_entry_limits(struct card_code *code, uint32_t scale,
                                                    uint32_t exponent)
{
    struct nvfp4_entry_limits limits;
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t mantissa = nvfp4_entry_scale_mantissa(code, scale);
    const uint32_t before = nvfp4_entry_plus(code, mantissa, (uint32_t)-1);
    const uint32_t row = nvfp4_entry_op(code, CARD_OP_I_MUL, before,
                                        nvfp4_entry_word(code, NVFP4_MIDDLES));
    // A quarter of the scale is its mantissa times a power of two, whose
    // exponent goes to the exponent field.
    const uint32_t raised = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                           nvfp4_entry_scale_exponent(code, scale), exponent);

    limits.none = nvfp4_entry_is(code, CARD_OP_I_EQUAL, scale, zero);
    limits.row = nvfp4_entry_pick(code, CARD_WORD, limits.none, zero, row);
    limits.power = nvfp4_entry_left(code, nvfp4_entry_plus(code, raised, (uint32_t)-12), 23);
    return limits;
}

// The code of the element nearest to a float, from its bits:
// nvfp4_element().
static uint32_t nvfp4_entry_element(struct card_code *code, uint32_t middles, uint32_t bits,
                                    struct nvfp4_entry_limits limits)
{
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t one = nvfp4_entry_word(code, 1);
    const uint32_t magnitude = nvfp4_entry_masked(code, bits, 0x7fffffff);
    uint32_t number = zero;

    for (uint32_t i = 0; i < NVFP4_MIDDLES; i++) {
        const uint32_t middle = card_code_table_load(code, middles,
                                                     nvfp4_entry_plus(code, limits.row, i));
        const uint32_t limit = nvfp4_entry_op(code, CARD_OP_I_ADD, middle, limits.power);
        const uint32_t beyond = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, magnitude, limit);

        number = nvfp4_entry_op(code, CARD_OP_I_ADD, number,
                                nvfp4_entry_pick(code, CARD_WORD, beyond, one, zero));
    }
    const uint32_t minus = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, bits,
                                          nvfp4_entry_word(code, 0x7fffffff));
    const uint32_t some = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, number, zero);
    const uint32_t negative = nvfp4_entry_is(code, CARD_OP_LOGICAL_AND, minus, some);
    const uint32_t with_sign = nvfp4_entry_op(code, CARD_OP_BITWISE_OR, number,
                                              nvfp4_entry_word(code, 8));
    const uint32_t element = nvfp4_entry_pick(code, CARD_WORD, negative, with_sign, number);

    return nvfp4_entry_pick(code, CARD_WORD, limits.none, zero, element);
}

// The largest magnitude among the sixteen floats of a block of the group,
// through two variables of the thread.
static uint32_t nvfp4_entry_block_largest(struct card_code *code, uint32_t values,
                                          struct nvfp4_entry_floats floats, uint32_t block,
                                          uint32_t at, uint32_t most)
{
    const uint32_t zero = nvfp4_entry_word(code, 0);

    card_code_set(code, at, zero);
    card_code_set(code, most, zero);
    card_code_loop(code);
    const uint32_t now = card_code_get(code, CARD_WORD, at);

    card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, now,
                                         nvfp4_entry_word(code, NVFP4_BLOCK)));
    const uint32_t index = nvfp4_entry_float_at(code, floats,
                                                nvfp4_entry_plus(code, now, NVFP4_BLOCK * block));
    const uint32_t magnitude = nvfp4_entry_masked(
        code, card_code_load(code, CARD_WORD, values, index), 0x7fffffff);
    const uint32_t held = card_code_get(code, CARD_WORD, most);
    const uint32_t larger = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, magnitude, held);

    card_code_set(code, most, nvfp4_entry_pick(code, CARD_WORD, larger, magnitude, held));
    card_code_set(code, at, nvfp4_entry_plus(code, now, 1));
    card_code_end(code);
    return card_code_get(code, CARD_WORD, most);
}

// Stores the scales of a vector's group in its record, the four as one
// word, the first in its lowest byte.
static void nvfp4_entry_store_scales(struct card_code *code,
                                     const struct nvfp4_entry_place *place,
                                     const uint32_t scales[static NVFP4_GROUP / NVFP4_BLOCK])
{
    uint32_t word = scales[0];

    for (uint32_t block = 1; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        word = nvfp4_entry_op(code, CARD_OP_BITWISE_OR, word,
                              nvfp4_entry_left(code, scales[block], 8 * block));
    }
    card_code_store(code, CARD_WORD, place->record,
                    nvfp4_entry_plus(code, place->within, NVFP4_ENTRY_SCALES), word);
}

// Zeros for a vector that its matrix has not, in a record that it has:
// the elements and the scales of the group.
static void nvfp4_entry_store_zeros(struct card_code *code,
                                    const struct nvfp4_entry_place *place)
{
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t codes_at = nvfp4_entry_left(code, place->within, 3);
    const uint32_t missing = card_code_one(code, CARD_OP_LOGICAL_NOT, CARD_BOOL, place->exists);

    card_code_if(code, nvfp4_entry_is(code, CARD_OP_LOGICAL_AND, place->there, missing));
    for (uint32_t word = 0; word < NVFP4_ENTRY_WORDS; word++) {
        card_code_store(code, CARD_WORD, place->record, nvfp4_entry_plus(code, codes_at, word),
                        zero);
    }
    card_code_store(code, CARD_WORD, place->record,
                    nvfp4_entry_plus(code, place->within, NVFP4_ENTRY_SCALES), zero);
    card_code_end(code);
}

// nvfp4_quantize() for the group of a thread: the matrices, their
// exponents, which are there already, the floats, the vectors and the
// groups of a matrix, the number of the matrices, and whether the floats
// are those of the matrices the other way round.
static void nvfp4_entry_quantize(struct card_code *code)
{
    const uint32_t records = card_code_parameter(code, 0);
    const uint32_t exponents = card_code_parameter(code, 1);
    const uint32_t values = card_code_parameter(code, 2);
    const uint32_t rows = card_code_parameter(code, 3);
    const uint32_t groups = card_code_parameter(code, 4);
    const uint32_t count = card_code_parameter(code, 5);
    const uint32_t other = card_code_parameter(code, 6);
    const uint32_t turned = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, other,
                                           nvfp4_entry_wide(code, 0));
    const struct nvfp4_entry_place place = nvfp4_entry_place(code, records, count, rows, groups);
    const struct nvfp4_entry_floats floats = nvfp4_entry_floats(code, &place, rows, groups,
                                                               turned);
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t middles = card_code_table(code, &nvfp4_middles[0][0], 15 * NVFP4_MIDDLES);
    const uint32_t codes_at = nvfp4_entry_left(code, place.within, 3);
    const uint32_t at = card_code_variable(code, CARD_WORD);
    const uint32_t kept = card_code_variable(code, CARD_WORD);
    uint32_t scales[NVFP4_GROUP / NVFP4_BLOCK];

    card_code_if(code, place.exists);
    const uint32_t exponent = card_code_load(code, CARD_WORD, exponents, place.matrix);

    // The scale that suits each block, and then the scales that the group
    // can have.
    for (uint32_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        const uint32_t largest = nvfp4_entry_block_largest(code, values, floats, block, at, kept);

        scales[block] = nvfp4_entry_scale(code, largest, exponent, false);
    }
    nvfp4_entry_gather(code, scales, NVFP4_GROUP / NVFP4_BLOCK);
    nvfp4_entry_store_scales(code, &place, scales);
    // The elements, each the nearest under the scale of its block: eight
    // of them to a word of the record.
    for (uint32_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        const struct nvfp4_entry_limits limits = nvfp4_entry_limits(code, scales[block], exponent);

        for (uint32_t half = 0; half < 2; half++) {
            const uint32_t word = 2 * block + half;

            card_code_set(code, at, zero);
            card_code_set(code, kept, zero);
            card_code_loop(code);
            const uint32_t now = card_code_get(code, CARD_WORD, at);

            card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, now,
                                                 nvfp4_entry_word(code, 8)));
            const uint32_t index = nvfp4_entry_float_at(code, floats,
                                                        nvfp4_entry_plus(code, now, 8 * word));
            const uint32_t element = nvfp4_entry_element(
                code, middles, card_code_load(code, CARD_WORD, values, index), limits);
            const uint32_t placed = nvfp4_entry_op(code, CARD_OP_SHIFT_LEFT_LOGICAL, element,
                                                   nvfp4_entry_left(code, now, 2));

            card_code_set(code, kept,
                          nvfp4_entry_op(code, CARD_OP_BITWISE_OR,
                                         card_code_get(code, CARD_WORD, kept), placed));
            card_code_set(code, at, nvfp4_entry_plus(code, now, 1));
            card_code_end(code);
            const uint32_t packed = card_code_get(code, CARD_WORD, kept);

            card_code_store(code, CARD_WORD, place.record,
                            nvfp4_entry_plus(code, codes_at, nvfp4_entry_word_at(word)), packed);
        }
    }
    card_code_end(code);
    nvfp4_entry_store_zeros(code, &place);
}

// Where a thread stands in an entry whose blocks have one square each: 64
// vectors of a matrix by one group. The squares follow each other by the
// groups, then by the vectors, and matrix after matrix. A vector of the
// square has two threads, each with half of the group.
struct nvfp4_entry_square {
    // The matrix; the 64 vectors of the square among those of the matrix,
    // and its group; the vector of the thread among the 64, and its half
    // of the group: words.
    uint32_t matrix;
    uint32_t down;
    uint32_t group;
    uint32_t vector;
    uint32_t half;
    // The groups of a vector and the records of a matrix: words.
    uint32_t along;
    uint32_t each;
};

// That place, for matrices of `rows` vectors of `groups` groups, wide
// numbers.
static struct nvfp4_entry_square nvfp4_entry_square(struct card_code *code, uint32_t rows,
                                                    uint32_t groups)
{
    struct nvfp4_entry_square square;
    const uint32_t thread = card_code_thread(code);
    const uint32_t block = card_code_block(code);
    const uint32_t six = nvfp4_entry_word(code, 6);
    const uint32_t sixties = nvfp4_entry_low(
        code, nvfp4_entry_far(code, CARD_OP_SHIFT_RIGHT_LOGICAL, rows, six));

    square.along = nvfp4_entry_low(code, groups);
    const uint32_t squares = nvfp4_entry_op(code, CARD_OP_I_MUL, sixties, square.along);
    const uint32_t inside = nvfp4_entry_op(code, CARD_OP_U_MOD, block, squares);

    square.each = nvfp4_entry_left(code, squares, 1);
    square.matrix = nvfp4_entry_op(code, CARD_OP_U_DIV, block, squares);
    square.down = nvfp4_entry_op(code, CARD_OP_U_DIV, inside, square.along);
    square.group = nvfp4_entry_op(code, CARD_OP_U_MOD, inside, square.along);
    square.vector = nvfp4_entry_right(code, thread, 1);
    square.half = nvfp4_entry_masked(code, thread, 1);
    return square;
}

// The address of a record of matrix `matrix`: the one of the 32 vectors
// that are number `set` among those of the matrix, for group `group` of
// `along` groups. All are words, and so is the number of the record.
static uint32_t nvfp4_entry_record(struct card_code *code, uint32_t records, uint32_t matrix,
                                   uint32_t each, uint32_t set, uint32_t along, uint32_t group)
{
    const uint32_t before = nvfp4_entry_op(code, CARD_OP_I_MUL, matrix, each);
    const uint32_t sets = nvfp4_entry_op(code, CARD_OP_I_MUL, set, along);
    const uint32_t inside = nvfp4_entry_op(code, CARD_OP_I_ADD, sets, group);
    const uint32_t number = nvfp4_entry_op(code, CARD_OP_I_ADD, before, inside);
    const uint32_t size = nvfp4_entry_wide(code, NVFP4_CARD_RECORD);
    const uint32_t bytes = nvfp4_entry_far(code, CARD_OP_I_MUL, nvfp4_entry_widen(code, number),
                                           size);

    return nvfp4_entry_far(code, CARD_OP_I_ADD, records, bytes);
}

// nvfp4_quantize_transposable() for the square of a block: the matrices,
// their exponents, which are there already, the floats, and the vectors
// and the groups of a matrix.
//
// A thread finds the largest magnitude of each of its two blocks of
// sixteen floats. The first thread puts those of sixteen vectors together
// for each of the sixteen scales of the square, brings the scales
// together, and leaves them where every thread finds those of its two
// blocks.
static void nvfp4_entry_quantize_transposable(struct card_code *code)
{
    const uint32_t records = card_code_parameter(code, 0);
    const uint32_t exponents = card_code_parameter(code, 1);
    const uint32_t values = card_code_parameter(code, 2);
    const uint32_t rows = card_code_parameter(code, 3);
    const uint32_t groups = card_code_parameter(code, 4);
    const struct nvfp4_entry_square square = nvfp4_entry_square(code, rows, groups);
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t thread = card_code_thread(code);
    const uint32_t middles = card_code_table(code, &nvfp4_middles[0][0], 15 * NVFP4_MIDDLES);
    const uint32_t found = card_code_shared(code, 2 * NVFP4_ENTRY_THREADS);
    const uint32_t shared = card_code_shared(code, NVFP4_SQUARE);
    const uint32_t at = card_code_variable(code, CARD_WORD);
    const uint32_t kept = card_code_variable(code, CARD_WORD);
    const uint32_t exponent = card_code_load(code, CARD_WORD, exponents, square.matrix);
    // The floats of the thread: half a group of its vector.
    const uint32_t six = nvfp4_entry_word(code, 6);
    const uint32_t length = nvfp4_entry_far(code, CARD_OP_SHIFT_LEFT_LOGICAL, groups, six);
    const uint32_t vector = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                           nvfp4_entry_left(code, square.down, 6), square.vector);
    const uint32_t before = nvfp4_entry_far(code, CARD_OP_I_MUL,
                                            nvfp4_entry_widen(code, square.matrix), rows);
    const uint32_t down = nvfp4_entry_far(code, CARD_OP_I_ADD, before,
                                          nvfp4_entry_widen(code, vector));
    const uint32_t of_half = nvfp4_entry_left(code, square.half, 5);
    const uint32_t element = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                            nvfp4_entry_left(code, square.group, 6), of_half);
    const uint32_t floats_before = nvfp4_entry_far(code, CARD_OP_I_MUL, down, length);
    struct nvfp4_entry_floats floats;

    floats.first = nvfp4_entry_far(code, CARD_OP_I_ADD, floats_before,
                                   nvfp4_entry_widen(code, element));
    floats.step = nvfp4_entry_wide(code, 1);
    const uint32_t mine = nvfp4_entry_left(code, thread, 1);

    for (uint32_t block = 0; block < 2; block++) {
        const uint32_t largest = nvfp4_entry_block_largest(code, values, floats, block, at, kept);

        card_code_shared_store(code, found, nvfp4_entry_plus(code, mine, block), largest);
    }
    card_code_barrier(code);
    card_code_if(code, nvfp4_entry_is(code, CARD_OP_I_EQUAL, thread, zero));
    const uint32_t part = card_code_variable(code, CARD_WORD);
    uint32_t scales[NVFP4_SQUARE];

    // The scale that suits a block of sixteen vectors: block b of the
    // vectors of sixteen s is what the threads 32 s to 32 s + 31 found
    // for it, each second of them, in the word 64 s + b and every fourth
    // from there.
    card_code_set(code, part, zero);
    card_code_loop(code);
    const uint32_t which = card_code_get(code, CARD_WORD, part);

    card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, which,
                                         nvfp4_entry_word(code, NVFP4_SQUARE)));
    const uint32_t sixteen = nvfp4_entry_left(code, nvfp4_entry_right(code, which, 2), 6);
    const uint32_t first = nvfp4_entry_op(code, CARD_OP_I_ADD, sixteen,
                                          nvfp4_entry_masked(code, which, 3));

    card_code_set(code, at, zero);
    card_code_set(code, kept, zero);
    card_code_loop(code);
    const uint32_t now = card_code_get(code, CARD_WORD, at);

    card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, now,
                                         nvfp4_entry_word(code, NVFP4_BLOCK)));
    const uint32_t one_of = card_code_shared_load(
        code, found, nvfp4_entry_op(code, CARD_OP_I_ADD, first, nvfp4_entry_left(code, now, 2)));
    const uint32_t held = card_code_get(code, CARD_WORD, kept);
    const uint32_t larger = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, one_of, held);

    card_code_set(code, kept, nvfp4_entry_pick(code, CARD_WORD, larger, one_of, held));
    card_code_set(code, at, nvfp4_entry_plus(code, now, 1));
    card_code_end(code);
    const uint32_t largest_of = card_code_get(code, CARD_WORD, kept);

    card_code_shared_store(code, shared, which,
                           nvfp4_entry_scale(code, largest_of, exponent, false));
    card_code_set(code, part, nvfp4_entry_plus(code, which, 1));
    card_code_end(code);
    for (uint32_t i = 0; i < NVFP4_SQUARE; i++) {
        scales[i] = card_code_shared_load(code, shared, nvfp4_entry_word(code, i));
    }
    nvfp4_entry_gather(code, scales, NVFP4_SQUARE);
    for (uint32_t i = 0; i < NVFP4_SQUARE; i++) {
        card_code_shared_store(code, shared, nvfp4_entry_word(code, i), scales[i]);
    }
    card_code_end(code);
    card_code_barrier(code);

    // The record of the thread's vector, and in it the vector: the scales
    // of the vector are those of its sixteen, and its elements the nearest
    // under them.
    const uint32_t within = nvfp4_entry_masked(code, square.vector, NVFP4_CARD_VECTORS - 1);
    const uint32_t upper = nvfp4_entry_right(code, square.vector, 5);
    const uint32_t set = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                        nvfp4_entry_left(code, square.down, 1), upper);
    const uint32_t record = nvfp4_entry_record(code, records, square.matrix, square.each, set,
                                               square.along, square.group);
    const uint32_t of_sixteen = nvfp4_entry_left(code, nvfp4_entry_right(code, square.vector, 4),
                                                 2);
    const uint32_t codes_at = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                             nvfp4_entry_left(code, within, 3), square.half);

    for (uint32_t block = 0; block < 2; block++) {
        const uint32_t number = nvfp4_entry_op(code, CARD_OP_I_ADD, of_sixteen,
                                               nvfp4_entry_left(code, square.half, 1));
        const uint32_t scale = card_code_shared_load(code, shared,
                                                     nvfp4_entry_plus(code, number, block));
        const struct nvfp4_entry_limits limits = nvfp4_entry_limits(code, scale, exponent);

        for (uint32_t half = 0; half < 2; half++) {
            const uint32_t word = 2 * block + half;

            card_code_set(code, at, zero);
            card_code_set(code, kept, zero);
            card_code_loop(code);
            const uint32_t place = card_code_get(code, CARD_WORD, at);

            card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, place,
                                                 nvfp4_entry_word(code, 8)));
            const uint32_t index = nvfp4_entry_float_at(code, floats,
                                                        nvfp4_entry_plus(code, place, 8 * word));
            const uint32_t code_of = nvfp4_entry_element(
                code, middles, card_code_load(code, CARD_WORD, values, index), limits);
            const uint32_t placed = nvfp4_entry_op(code, CARD_OP_SHIFT_LEFT_LOGICAL, code_of,
                                                   nvfp4_entry_left(code, place, 2));

            card_code_set(code, kept,
                          nvfp4_entry_op(code, CARD_OP_BITWISE_OR,
                                         card_code_get(code, CARD_WORD, kept), placed));
            card_code_set(code, at, nvfp4_entry_plus(code, place, 1));
            card_code_end(code);
            const uint32_t packed = card_code_get(code, CARD_WORD, kept);

            // Word 4 h + w of the vector lies 2 w + h words into its
            // elements.
            card_code_store(code, CARD_WORD, record, nvfp4_entry_plus(code, codes_at, 2 * word),
                            packed);
        }
    }
    card_code_if(code, nvfp4_entry_is(code, CARD_OP_I_EQUAL, square.half, zero));
    uint32_t all = card_code_shared_load(code, shared, of_sixteen);

    for (uint32_t block = 1; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        const uint32_t scale = card_code_shared_load(code, shared,
                                                     nvfp4_entry_plus(code, of_sixteen, block));

        all = nvfp4_entry_op(code, CARD_OP_BITWISE_OR, all,
                             nvfp4_entry_left(code, scale, 8 * block));
    }
    card_code_store(code, CARD_WORD, record, nvfp4_entry_plus(code, within, NVFP4_ENTRY_SCALES),
                    all);
    card_code_end(code);
}

// nvfp4_transpose() for the square of a block: the transposes, the
// matrices, and the vectors and the groups of a matrix. The square is one
// group of 64 vectors of the transpose: vector j of them holds element j
// of the group of each of the 64 vectors of the matrix. A thread has half
// of such a vector, 32 elements, which come from the 32 vectors of one
// record of the matrix.
static void nvfp4_entry_transpose(struct card_code *code)
{
    const uint32_t to = card_code_parameter(code, 0);
    const uint32_t from = card_code_parameter(code, 1);
    const uint32_t rows = card_code_parameter(code, 2);
    const uint32_t groups = card_code_parameter(code, 3);
    const struct nvfp4_entry_square square = nvfp4_entry_square(code, rows, groups);
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t at = card_code_variable(code, CARD_WORD);
    const uint32_t kept = card_code_variable(code, CARD_WORD);
    // The groups of a vector of the transpose: the 64s of vectors that the
    // matrix has.
    const uint32_t across = nvfp4_entry_low(
        code, nvfp4_entry_far(code, CARD_OP_SHIFT_RIGHT_LOGICAL, rows, nvfp4_entry_word(code, 6)));
    const uint32_t double_down = nvfp4_entry_left(code, square.down, 1);
    const uint32_t source = nvfp4_entry_record(
        code, from, square.matrix, square.each,
        nvfp4_entry_op(code, CARD_OP_I_ADD, double_down, square.half), square.along,
        square.group);
    // Element j of a group is in word j / 8 of it, which lies
    // 2 * (j / 8 % 4) + j / 32 words into the elements of a vector, four
    // bits for each element from the lowest on.
    const uint32_t word = nvfp4_entry_right(code, square.vector, 3);
    const uint32_t of_four = nvfp4_entry_left(code, nvfp4_entry_masked(code, word, 3), 1);
    const uint32_t word_at = nvfp4_entry_op(code, CARD_OP_I_ADD, of_four,
                                            nvfp4_entry_right(code, word, 2));
    const uint32_t by = nvfp4_entry_left(code, nvfp4_entry_masked(code, square.vector, 7), 2);
    // The record of the transpose: its vector is 64 * group + j, of which
    // the group that the 64 vectors of the matrix are.
    const uint32_t within = nvfp4_entry_masked(code, square.vector, NVFP4_CARD_VECTORS - 1);
    const uint32_t upper = nvfp4_entry_right(code, square.vector, 5);
    const uint32_t set = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                        nvfp4_entry_left(code, square.group, 1), upper);
    const uint32_t record = nvfp4_entry_record(code, to, square.matrix, square.each, set, across,
                                               square.down);
    const uint32_t codes_at = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                             nvfp4_entry_left(code, within, 3), square.half);

    for (uint32_t quarter = 0; quarter < 4; quarter++) {
        card_code_set(code, at, zero);
        card_code_set(code, kept, zero);
        card_code_loop(code);
        const uint32_t now = card_code_get(code, CARD_WORD, at);

        card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, now,
                                             nvfp4_entry_word(code, 8)));
        const uint32_t of_vector = nvfp4_entry_left(code, nvfp4_entry_plus(code, now, 8 * quarter),
                                                    3);
        const uint32_t codes = card_code_load(
            code, CARD_WORD, source, nvfp4_entry_op(code, CARD_OP_I_ADD, of_vector, word_at));
        const uint32_t element = nvfp4_entry_masked(
            code, nvfp4_entry_op(code, CARD_OP_SHIFT_RIGHT_LOGICAL, codes, by), 15);
        const uint32_t placed = nvfp4_entry_op(code, CARD_OP_SHIFT_LEFT_LOGICAL, element,
                                               nvfp4_entry_left(code, now, 2));

        card_code_set(code, kept,
                      nvfp4_entry_op(code, CARD_OP_BITWISE_OR, card_code_get(code, CARD_WORD, kept),
                                     placed));
        card_code_set(code, at, nvfp4_entry_plus(code, now, 1));
        card_code_end(code);
        const uint32_t packed = card_code_get(code, CARD_WORD, kept);

        card_code_store(code, CARD_WORD, record, nvfp4_entry_plus(code, codes_at, 2 * quarter),
                        packed);
    }
    // The four scales of the group of the transpose: those that the four
    // sixteens of the matrix have for the block that element j is in.
    card_code_if(code, nvfp4_entry_is(code, CARD_OP_I_EQUAL, square.half, zero));
    const uint32_t block_by = nvfp4_entry_left(code, nvfp4_entry_right(code, square.vector, 4), 3);
    uint32_t all = zero;

    for (uint32_t part = 0; part < NVFP4_SIXTEENS; part++) {
        const uint32_t of = nvfp4_entry_record(code, from, square.matrix, square.each,
                                               nvfp4_entry_plus(code, double_down, part / 2),
                                               square.along, square.group);
        const uint32_t four = card_code_load(
            code, CARD_WORD, of, nvfp4_entry_word(code, NVFP4_ENTRY_SCALES + 16 * (part % 2)));
        const uint32_t scale = nvfp4_entry_masked(
            code, nvfp4_entry_op(code, CARD_OP_SHIFT_RIGHT_LOGICAL, four, block_by), 255);

        all = nvfp4_entry_op(code, CARD_OP_BITWISE_OR, all,
                             nvfp4_entry_left(code, scale, 8 * part));
    }
    card_code_store(code, CARD_WORD, record, nvfp4_entry_plus(code, within, NVFP4_ENTRY_SCALES),
                    all);
    card_code_end(code);
}

// A word turned to the left by so many bits.
static uint32_t nvfp4_entry_turned(struct card_code *code, uint32_t word, uint32_t bits)
{
    const uint32_t up = nvfp4_entry_left(code, word, bits);

    return nvfp4_entry_op(code, CARD_OP_BITWISE_OR, up, nvfp4_entry_right(code, word, 32 - bits));
}

// A quarter round of ChaCha20 (RFC 8439, section 2.1) on four words of its
// state, which are variables of the thread.
static void nvfp4_entry_quarter(struct card_code *code, const uint32_t state[static 16],
                                unsigned at_a, unsigned at_b, unsigned at_c, unsigned at_d)
{
    uint32_t a = card_code_get(code, CARD_WORD, state[at_a]);
    uint32_t b = card_code_get(code, CARD_WORD, state[at_b]);
    uint32_t c = card_code_get(code, CARD_WORD, state[at_c]);
    uint32_t d = card_code_get(code, CARD_WORD, state[at_d]);

    a = nvfp4_entry_op(code, CARD_OP_I_ADD, a, b);
    d = nvfp4_entry_turned(code, nvfp4_entry_op(code, CARD_OP_BITWISE_XOR, d, a), 16);
    c = nvfp4_entry_op(code, CARD_OP_I_ADD, c, d);
    b = nvfp4_entry_turned(code, nvfp4_entry_op(code, CARD_OP_BITWISE_XOR, b, c), 12);
    a = nvfp4_entry_op(code, CARD_OP_I_ADD, a, b);
    d = nvfp4_entry_turned(code, nvfp4_entry_op(code, CARD_OP_BITWISE_XOR, d, a), 8);
    c = nvfp4_entry_op(code, CARD_OP_I_ADD, c, d);
    b = nvfp4_entry_turned(code, nvfp4_entry_op(code, CARD_OP_BITWISE_XOR, b, c), 7);
    card_code_set(code, state[at_a], a);
    card_code_set(code, state[at_b], b);
    card_code_set(code, state[at_c], c);
    card_code_set(code, state[at_d], d);
}

// A scale as nvfp4_element_random() takes it: a quarter of it is `quarter`
// times a power of two, `raised` is the exponent of that power and of the
// matrix and 138, a word with its sign, and `none` is whether the scale is
// zero, under which every element is.
struct nvfp4_entry_chance {
    uint32_t quarter;
    uint32_t raised;
    uint32_t none;
};

// The code of an element that is one of the two values its float lies
// between, the upper one if r / 2^24 is less than the part of the way at
// which it lies: nvfp4_element_random(), from the bits of the float.
// `quarters` is the table of the magnitudes of an element in quarters of
// the scale, the largest left out, which is none that a float is looked
// for above, and `steps` that of what lies from each to the next.
static uint32_t nvfp4_entry_element_random(struct card_code *code, uint32_t quarters,
                                           uint32_t steps, uint32_t bits,
                                           struct nvfp4_entry_chance scale, uint32_t r)
{
    const uint32_t zero = nvfp4_entry_word(code, 0);
    const uint32_t one = nvfp4_entry_word(code, 1);
    const uint32_t magnitude = nvfp4_entry_masked(code, bits, 0x7fffffff);
    const uint32_t field = nvfp4_entry_right(code, magnitude, 23);
    const uint32_t normal = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, field, zero);
    const uint32_t highest = nvfp4_entry_word(code, 0x800000);
    const uint32_t whole = nvfp4_entry_op(code, CARD_OP_BITWISE_OR,
                                          nvfp4_entry_masked(code, magnitude, 0x7fffff), highest);
    const uint32_t mantissa = nvfp4_entry_pick(code, CARD_WORD, normal, whole, magnitude);
    const uint32_t apart = nvfp4_entry_op(code, CARD_OP_I_SUB, scale.raised, field);
    // Below fifteen bits apart the float is beyond the largest value, and
    // from 23 on the first value above zero is beyond every float. Between
    // them the value under the float is looked for among the first seven.
    const uint32_t beyond = nvfp4_entry_is(code, CARD_OP_S_LESS_THAN, apart,
                                           nvfp4_entry_word(code, 15));
    const uint32_t close = nvfp4_entry_is(code, CARD_OP_S_LESS_THAN, apart,
                                          nvfp4_entry_word(code, 23));
    const uint32_t within = card_code_one(code, CARD_OP_LOGICAL_NOT, CARD_BOOL, beyond);
    const uint32_t searched = nvfp4_entry_is(code, CARD_OP_LOGICAL_AND, close, within);
    const uint32_t by = nvfp4_entry_pick(code, CARD_WORD, searched, apart, zero);
    const uint32_t unit = nvfp4_entry_op(code, CARD_OP_SHIFT_LEFT_LOGICAL, scale.quarter, by);
    const uint32_t reach = nvfp4_entry_plus(code, mantissa, 1);
    uint32_t found = zero;

    for (uint32_t i = 1; i < 7; i++) {
        const uint32_t value = nvfp4_entry_op(code, CARD_OP_I_MUL, unit,
                                              nvfp4_entry_word(code, nvfp4_quarters[i]));
        const uint32_t reached = nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, value, reach);

        found = nvfp4_entry_op(code, CARD_OP_I_ADD, found,
                               nvfp4_entry_pick(code, CARD_WORD, reached, one, zero));
    }
    const uint32_t low = nvfp4_entry_pick(code, CARD_WORD, searched, found, zero);
    const uint32_t under = nvfp4_entry_op(code, CARD_OP_I_MUL,
                                          card_code_table_load(code, quarters, low), unit);
    const uint32_t way = nvfp4_entry_widen(code,
                                           nvfp4_entry_op(code, CARD_OP_I_SUB, mantissa, under));
    // r times the distance of the two values, in quarters of the scale
    // times its mantissa: below 2^31.
    const uint32_t stepped = nvfp4_entry_op(code, CARD_OP_I_MUL, r,
                                            card_code_table_load(code, steps, low));
    const uint32_t chance = nvfp4_entry_widen(
        code, nvfp4_entry_op(code, CARD_OP_I_MUL, stepped, scale.quarter));
    // The two sides are brought to one unit by a shift of the smaller: of
    // the way up to 24 bits apart, by nine bits at most, and of the chance
    // beyond that, by no more than 32.
    const uint32_t places = nvfp4_entry_plus(code, apart, (uint32_t)-24);
    const uint32_t not_above = nvfp4_entry_is(code, CARD_OP_S_LESS_THAN, places, one);
    const uint32_t back = nvfp4_entry_op(code, CARD_OP_I_SUB, zero, places);
    const uint32_t sound = nvfp4_entry_is(code, CARD_OP_LOGICAL_AND, not_above, within);
    const uint32_t way_by = nvfp4_entry_pick(code, CARD_WORD, sound, back, zero);
    const uint32_t first = nvfp4_entry_is(
        code, CARD_OP_U_LESS_THAN, chance,
        nvfp4_entry_far(code, CARD_OP_SHIFT_LEFT_LOGICAL, way, way_by));
    const uint32_t most = nvfp4_entry_word(code, 32);
    const uint32_t far = nvfp4_entry_is(code, CARD_OP_S_GREATER_THAN, places, most);
    const uint32_t capped = nvfp4_entry_pick(code, CARD_WORD, far, most, places);
    const uint32_t chance_by = nvfp4_entry_pick(code, CARD_WORD, not_above, zero, capped);
    const uint32_t second = nvfp4_entry_is(
        code, CARD_OP_U_LESS_THAN,
        nvfp4_entry_far(code, CARD_OP_SHIFT_LEFT_LOGICAL, chance, chance_by), way);
    const uint32_t up = nvfp4_entry_pick(code, CARD_BOOL, not_above, first, second);
    const uint32_t number = nvfp4_entry_op(code, CARD_OP_I_ADD, low,
                                           nvfp4_entry_pick(code, CARD_WORD, up, one, zero));
    const uint32_t minus = nvfp4_entry_is(code, CARD_OP_U_GREATER_THAN, bits,
                                          nvfp4_entry_word(code, 0x7fffffff));
    const uint32_t some = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, number, zero);
    const uint32_t negative = nvfp4_entry_is(code, CARD_OP_LOGICAL_AND, minus, some);
    const uint32_t with_sign = nvfp4_entry_op(code, CARD_OP_BITWISE_OR, number,
                                              nvfp4_entry_word(code, 8));
    const uint32_t element = nvfp4_entry_pick(code, CARD_WORD, negative, with_sign, number);
    const uint32_t seven = nvfp4_entry_word(code, 7);
    const uint32_t last = nvfp4_entry_pick(code, CARD_WORD, minus, nvfp4_entry_word(code, 15),
                                           seven);
    const uint32_t either = nvfp4_entry_pick(code, CARD_WORD, beyond, last, element);

    return nvfp4_entry_pick(code, CARD_WORD, scale.none, zero, either);
}

// nvfp4_quantize_random() for the group of a thread: the parameters of
// nvfp4_entry_quantize(), then the key in four numbers of eight bytes, the
// lowest byte first, the number of the first matrix, and how far it is
// from the number of a matrix to that of the next.
static void nvfp4_entry_quantize_random(struct card_code *code)
{
    static const uint32_t constants[4] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};
    const uint32_t records = card_code_parameter(code, 0);
    const uint32_t exponents = card_code_parameter(code, 1);
    const uint32_t values = card_code_parameter(code, 2);
    const uint32_t rows = card_code_parameter(code, 3);
    const uint32_t groups = card_code_parameter(code, 4);
    const uint32_t count = card_code_parameter(code, 5);
    const uint32_t other = card_code_parameter(code, 6);
    const uint32_t turned = nvfp4_entry_is(code, CARD_OP_I_NOT_EQUAL, other,
                                           nvfp4_entry_wide(code, 0));
    const uint32_t half_way = nvfp4_entry_word(code, 32);
    uint32_t key[8];

    for (uint32_t i = 0; i < 4; i++) {
        const uint32_t two = card_code_parameter(code, 7 + i);

        key[2 * i] = nvfp4_entry_low(code, two);
        key[2 * i + 1] = nvfp4_entry_low(
            code, nvfp4_entry_far(code, CARD_OP_SHIFT_RIGHT_LOGICAL, two, half_way));
    }
    const uint32_t number = card_code_parameter(code, 11);
    const uint32_t step = card_code_parameter(code, 12);
    const struct nvfp4_entry_place place = nvfp4_entry_place(code, records, count, rows, groups);
    const struct nvfp4_entry_floats floats = nvfp4_entry_floats(code, &place, rows, groups,
                                                               turned);
    const uint32_t zero = nvfp4_entry_word(code, 0);
    uint32_t magnitudes[7];
    uint32_t distances[7];

    // The magnitudes of an element in quarters of the scale, but for the
    // largest, and what lies from each to the next.
    for (size_t i = 0; i < 7; i++) {
        magnitudes[i] = nvfp4_quarters[i];
        distances[i] = (uint32_t)nvfp4_quarters[i + 1] - nvfp4_quarters[i];
    }
    const uint32_t quarters = card_code_table(code, magnitudes, 7);
    const uint32_t steps = card_code_table(code, distances, 7);
    const uint32_t codes_at = nvfp4_entry_left(code, place.within, 3);
    const uint32_t at = card_code_variable(code, CARD_WORD);
    const uint32_t kept = card_code_variable(code, CARD_WORD);
    const uint32_t turn = card_code_variable(code, CARD_WORD);
    uint32_t state[16];
    uint32_t scales[NVFP4_GROUP / NVFP4_BLOCK];

    for (size_t i = 0; i < 16; i++) {
        state[i] = card_code_variable(code, CARD_WORD);
    }
    card_code_if(code, place.exists);
    const uint32_t exponent = card_code_load(code, CARD_WORD, exponents, place.matrix);

    // The scales, each the smallest that reaches every float of its block,
    // brought together.
    for (uint32_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        const uint32_t largest = nvfp4_entry_block_largest(code, values, floats, block, at, kept);

        scales[block] = nvfp4_entry_scale(code, largest, exponent, true);
    }
    nvfp4_entry_gather(code, scales, NVFP4_GROUP / NVFP4_BLOCK);
    nvfp4_entry_store_scales(code, &place, scales);
    // The nonce: the number of the matrix, and then that of the vector.
    const uint32_t matrices = nvfp4_entry_far(code, CARD_OP_I_MUL,
                                              nvfp4_entry_widen(code, place.matrix), step);
    const uint32_t of_matrix = nvfp4_entry_far(code, CARD_OP_I_ADD, number, matrices);
    const uint32_t nonce_low = nvfp4_entry_low(code, of_matrix);
    const uint32_t nonce_high = nvfp4_entry_low(
        code, nvfp4_entry_far(code, CARD_OP_SHIFT_RIGHT_LOGICAL, of_matrix, half_way));
    const uint32_t nonce_vector = nvfp4_entry_low(code, place.vector);
    // A block of the key stream is the bytes of sixteen elements, so the
    // blocks of the group are the four from four times its number on.
    const uint32_t counter = nvfp4_entry_left(code, nvfp4_entry_low(code, place.group), 2);

    card_code_set(code, at, zero);
    card_code_loop(code);
    const uint32_t block = card_code_get(code, CARD_WORD, at);

    card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, block,
                                         nvfp4_entry_word(code, NVFP4_GROUP / NVFP4_BLOCK)));
    // The scale of the block.
    uint32_t scale = scales[NVFP4_GROUP / NVFP4_BLOCK - 1];

    for (uint32_t i = NVFP4_GROUP / NVFP4_BLOCK - 1; i-- > 0;) {
        const uint32_t this_one = nvfp4_entry_is(code, CARD_OP_I_EQUAL, block,
                                                 nvfp4_entry_word(code, i));

        scale = nvfp4_entry_pick(code, CARD_WORD, this_one, scales[i], scale);
    }
    struct nvfp4_entry_chance chance;
    const uint32_t raised = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                           nvfp4_entry_scale_exponent(code, scale), exponent);

    chance.quarter = nvfp4_entry_scale_mantissa(code, scale);
    chance.raised = nvfp4_entry_plus(code, raised, 138);
    chance.none = nvfp4_entry_is(code, CARD_OP_I_EQUAL, scale, zero);
    // The block of the key stream: the state, twenty rounds, and the state
    // added to what they leave.
    uint32_t first[16];

    for (size_t i = 0; i < 4; i++) {
        first[i] = nvfp4_entry_word(code, constants[i]);
    }
    for (size_t i = 0; i < 8; i++) {
        first[4 + i] = key[i];
    }
    first[12] = nvfp4_entry_op(code, CARD_OP_I_ADD, counter, block);
    first[13] = nonce_low;
    first[14] = nonce_high;
    first[15] = nonce_vector;
    for (size_t i = 0; i < 16; i++) {
        card_code_set(code, state[i], first[i]);
    }
    card_code_set(code, turn, zero);
    card_code_loop(code);
    const uint32_t rounds = card_code_get(code, CARD_WORD, turn);

    card_code_while(code, nvfp4_entry_is(code, CARD_OP_U_LESS_THAN, rounds,
                                         nvfp4_entry_word(code, 10)));
    nvfp4_entry_quarter(code, state, 0, 4, 8, 12);
    nvfp4_entry_quarter(code, state, 1, 5, 9, 13);
    nvfp4_entry_quarter(code, state, 2, 6, 10, 14);
    nvfp4_entry_quarter(code, state, 3, 7, 11, 15);
    nvfp4_entry_quarter(code, state, 0, 5, 10, 15);
    nvfp4_entry_quarter(code, state, 1, 6, 11, 12);
    nvfp4_entry_quarter(code, state, 2, 7, 8, 13);
    nvfp4_entry_quarter(code, state, 3, 4, 9, 14);
    card_code_set(code, turn, nvfp4_entry_plus(code, rounds, 1));
    card_code_end(code);
    // The elements, eight to a word of the record: the number r of each
    // is the upper 24 bits of its word of the stream.
    const uint32_t of_block = nvfp4_entry_left(code, block, 4);

    for (uint32_t half = 0; half < 2; half++) {
        uint32_t packed = zero;

        for (uint32_t i = 0; i < 8; i++) {
            const uint32_t which = 8 * half + i;
            const uint32_t stream = nvfp4_entry_op(code, CARD_OP_I_ADD,
                                                   card_code_get(code, CARD_WORD, state[which]),
                                                   first[which]);
            const uint32_t r = nvfp4_entry_right(code, stream, 8);
            const uint32_t index = nvfp4_entry_float_at(code, floats,
                                                        nvfp4_entry_plus(code, of_block, which));
            const uint32_t element = nvfp4_entry_element_random(
                code, quarters, steps, card_code_load(code, CARD_WORD, values, index), chance, r);

            packed = nvfp4_entry_op(code, CARD_OP_BITWISE_OR, packed,
                                    nvfp4_entry_left(code, element, 4 * i));
        }
        // Word 2 b + h of the group lies 2 * ((2 b + h) % 4) + b / 2 words
        // into the elements of the vector.
        const uint32_t word = nvfp4_entry_plus(code, nvfp4_entry_left(code, block, 1), half);
        const uint32_t of_four = nvfp4_entry_left(code, nvfp4_entry_masked(code, word, 3), 1);
        const uint32_t word_at = nvfp4_entry_op(code, CARD_OP_I_ADD, of_four,
                                                nvfp4_entry_right(code, block, 1));

        card_code_store(code, CARD_WORD, place.record,
                        nvfp4_entry_op(code, CARD_OP_I_ADD, codes_at, word_at), packed);
    }
    card_code_set(code, at, nvfp4_entry_plus(code, block, 1));
    card_code_end(code);
    card_code_end(code);
    nvfp4_entry_store_zeros(code, &place);
}

// Describes an entry, for blocks of NVFP4_ENTRY_THREADS threads.
static void nvfp4_card_build(struct card_code *code, const char *entry, size_t threads)
{
    assert(threads == NVFP4_ENTRY_THREADS);
    if (strcmp(entry, "nvfp4_largest") == 0) {
        nvfp4_entry_largest(code);
    } else if (strcmp(entry, "nvfp4_values") == 0) {
        nvfp4_entry_values(code);
    } else if (strcmp(entry, "nvfp4_values_of") == 0) {
        nvfp4_entry_values_of(code);
    } else if (strcmp(entry, "nvfp4_quantize_transposable") == 0) {
        nvfp4_entry_quantize_transposable(code);
    } else if (strcmp(entry, "nvfp4_transpose") == 0) {
        nvfp4_entry_transpose(code);
    } else if (strcmp(entry, "nvfp4_quantize_random") == 0) {
        nvfp4_entry_quantize_random(code);
    } else {
        assert(strcmp(entry, "nvfp4_quantize") == 0);
        nvfp4_entry_quantize(code);
    }
}

static const struct card_program nvfp4_card_entries = {.build = nvfp4_card_build};

// The records that pass through the stack at a time on their way to a card
// or from one.
enum : size_t { NVFP4_CARD_RECORDS = 16 };

// Where word `word` of the eight of a vector's elements lies among them in
// a record.
static inline size_t nvfp4_card_word(size_t word)
{
    return 8 * (word % 4) + 4 * (word / 4);
}

// The records that a matrix has on a card.
static inline size_t nvfp4_card_records(size_t rows, size_t length)
{
    return (rows + NVFP4_CARD_VECTORS - 1) / NVFP4_CARD_VECTORS * (length / NVFP4_GROUP);
}

// The parts of a record that are a vector's: the elements of the vector
// that is `vector` of the record, and its scales.
static inline size_t nvfp4_card_elements(size_t vector)
{
    return vector * NVFP4_CARD_ELEMENTS;
}

static inline size_t nvfp4_card_scales(size_t vector)
{
    return NVFP4_CARD_VECTORS * NVFP4_CARD_ELEMENTS + vector * NVFP4_CARD_SCALES;
}

// Copies the records of a valid matrix into memory of a card that has room
// for them.
static bool nvfp4_card_put_records(struct card *card, struct card_memory memory,
                                   const struct nvfp4 *matrix)
{
    uint8_t records[NVFP4_CARD_RECORDS * NVFP4_CARD_RECORD];
    const size_t groups = matrix->length / NVFP4_GROUP;
    const size_t count = nvfp4_card_records(matrix->rows, matrix->length);

    assert(nvfp4_valid(matrix));
    assert(memory.bytes >= nvfp4_card_bytes(matrix->rows, matrix->length));
    for (size_t first = 0; first < count; first += NVFP4_CARD_RECORDS) {
        const size_t some = count - first < NVFP4_CARD_RECORDS ? count - first
                                                                : NVFP4_CARD_RECORDS;

        // The vectors that the matrix has not are left as zeros.
        memset(records, 0, some * NVFP4_CARD_RECORD);
        for (size_t i = 0; i < some; i++) {
            uint8_t *const record = records + i * NVFP4_CARD_RECORD;
            const size_t row = (first + i) / groups * NVFP4_CARD_VECTORS;
            const size_t group = (first + i) % groups;

            for (size_t v = 0; v < NVFP4_CARD_VECTORS && row + v < matrix->rows; v++) {
                const uint8_t *const elements = matrix->elements +
                                                nvfp4_elements_bytes(row + v, matrix->length) +
                                                group * NVFP4_CARD_ELEMENTS;
                const uint8_t *const scales = matrix->scales +
                                              nvfp4_scales_bytes(row + v, matrix->length) +
                                              group * NVFP4_CARD_SCALES;

                for (size_t word = 0; word < NVFP4_CARD_ELEMENTS / 4; word++) {
                    memcpy(record + nvfp4_card_elements(v) + nvfp4_card_word(word),
                           elements + 4 * word, 4);
                }
                memcpy(record + nvfp4_card_scales(v), scales, NVFP4_CARD_SCALES);
            }
        }
        if (!card_write(card, card_part(memory, first * NVFP4_CARD_RECORD,
                                        some * NVFP4_CARD_RECORD),
                        records, some * NVFP4_CARD_RECORD)) {
            return false;
        }
    }
    // A matrix without records is on a card as soon as the card is good.
    return card->failure == 0;
}

bool nvfp4_card_put(struct card *card, struct nvfp4_card *to, const struct nvfp4 *matrix)
{
    if (!nvfp4_card_put_records(card, to->memory, matrix)) {
        return false;
    }
    to->rows = matrix->rows;
    to->length = matrix->length;
    to->exponent = matrix->exponent;
    return true;
}

// Copies the records of a matrix from memory of a card into its arrays.
static bool nvfp4_card_get_records(struct card *card, struct nvfp4 *matrix,
                                   struct card_memory memory)
{
    uint8_t records[NVFP4_CARD_RECORDS * NVFP4_CARD_RECORD];
    const size_t groups = matrix->length / NVFP4_GROUP;
    const size_t count = nvfp4_card_records(matrix->rows, matrix->length);

    for (size_t first = 0; first < count; first += NVFP4_CARD_RECORDS) {
        const size_t some = count - first < NVFP4_CARD_RECORDS ? count - first
                                                                : NVFP4_CARD_RECORDS;

        if (!card_read(card, records,
                       card_part(memory, first * NVFP4_CARD_RECORD, some * NVFP4_CARD_RECORD),
                       some * NVFP4_CARD_RECORD)) {
            return false;
        }
        for (size_t i = 0; i < some; i++) {
            const uint8_t *const record = records + i * NVFP4_CARD_RECORD;
            const size_t row = (first + i) / groups * NVFP4_CARD_VECTORS;
            const size_t group = (first + i) % groups;

            for (size_t v = 0; v < NVFP4_CARD_VECTORS && row + v < matrix->rows; v++) {
                uint8_t *const elements = matrix->elements +
                                          nvfp4_elements_bytes(row + v, matrix->length) +
                                          group * NVFP4_CARD_ELEMENTS;
                uint8_t *const scales = matrix->scales +
                                        nvfp4_scales_bytes(row + v, matrix->length) +
                                        group * NVFP4_CARD_SCALES;

                for (size_t word = 0; word < NVFP4_CARD_ELEMENTS / 4; word++) {
                    memcpy(elements + 4 * word,
                           record + nvfp4_card_elements(v) + nvfp4_card_word(word), 4);
                }
                memcpy(scales, record + nvfp4_card_scales(v), NVFP4_CARD_SCALES);
            }
        }
    }
    return card->failure == 0;
}

bool nvfp4_card_get(struct card *card, struct nvfp4 *matrix, const struct nvfp4_card *from)
{
    assert(matrix->rows == from->rows && matrix->length == from->length);
    if (!nvfp4_card_get_records(card, matrix, from->memory)) {
        return false;
    }
    matrix->exponent = from->exponent;
    return true;
}

// Whether matrices on a card have the memory that they take: room for the
// records of all of them, and for an exponent of each at a multiple of
// four.
static bool nvfp4_card_matrices_held(const struct nvfp4_card_matrices *matrices)
{
    const size_t bytes = nvfp4_card_bytes(matrices->rows, matrices->length);

    return (bytes == 0 || matrices->count <= matrices->memory.bytes / bytes) &&
           matrices->exponents.address % sizeof(int32_t) == 0 &&
           matrices->count <= matrices->exponents.bytes / sizeof(int32_t);
}

// The memory of one of the matrices, and of its exponent.
static struct card_memory nvfp4_card_matrix_at(const struct nvfp4_card_matrices *matrices,
                                               size_t index)
{
    const size_t bytes = nvfp4_card_bytes(matrices->rows, matrices->length);

    return card_part(matrices->memory, index * bytes, bytes);
}

static struct card_memory nvfp4_card_exponent_at(const struct nvfp4_card_matrices *matrices,
                                                 size_t index)
{
    return card_part(matrices->exponents, index * sizeof(int32_t), sizeof(int32_t));
}

bool nvfp4_card_put_at(struct card *card, const struct nvfp4_card_matrices *to, size_t index,
                       const struct nvfp4 *matrix)
{
    uint8_t exponent[sizeof(int32_t)];

    assert(nvfp4_card_matrices_held(to) && index < to->count);
    assert(matrix->rows == to->rows && matrix->length == to->length);
    // The exponent with its sign, the lowest byte first.
    store32_le(exponent, (uint32_t)matrix->exponent);
    return nvfp4_card_put_records(card, nvfp4_card_matrix_at(to, index), matrix) &&
           card_write(card, nvfp4_card_exponent_at(to, index), exponent, sizeof exponent);
}

bool nvfp4_card_get_at(struct card *card, struct nvfp4 *matrix,
                       const struct nvfp4_card_matrices *from, size_t index)
{
    uint8_t exponent[sizeof(int32_t)];

    assert(nvfp4_card_matrices_held(from) && index < from->count);
    assert(matrix->rows == from->rows && matrix->length == from->length);
    if (!nvfp4_card_get_records(card, matrix, nvfp4_card_matrix_at(from, index)) ||
        !card_read(card, exponent, nvfp4_card_exponent_at(from, index), sizeof exponent)) {
        return false;
    }
    // The number that these bits are with a sign: what a conversion makes
    // of them where it keeps the bits, as it does on every machine that
    // this is compiled for.
    static_assert((int32_t)UINT32_C(0xfffffffe) == -2);
    matrix->exponent = (int32_t)load32_le(exponent);
    return true;
}

// Starts an entry of the program on two matrices, in as many blocks as have
// room for every vector of the one with every vector of the other. `bytes`
// is what a sum takes where the entry stores it.
static bool nvfp4_card_multiply(struct card *card, const char *entry, size_t parameters,
                                struct card_memory out, size_t bytes,
                                const struct nvfp4_card *a, const struct nvfp4_card *b)
{
    assert(a->length == b->length);
    assert(a->rows <= NVFP4_CARD_ROWS_MAX && b->rows <= NVFP4_CARD_ROWS_MAX);
    assert(a->memory.bytes >= nvfp4_card_bytes(a->rows, a->length));
    assert(b->memory.bytes >= nvfp4_card_bytes(b->rows, b->length));
    assert(out.address % bytes == 0);
    // A product without sums has nothing to start, and the card takes no
    // run without blocks.
    if (a->rows == 0 || b->rows == 0) {
        return card->failure == 0;
    }
    assert(a->rows <= out.bytes / bytes / b->rows);
    const struct nvfp4_card_block block = card->kind == CARD_SPIRV ? nvfp4_card_spirv_block(card)
                                                                   : nvfp4_card_ptx_block;
    const size_t down = (a->rows + block.vectors_a - 1) / block.vectors_a;
    const size_t across = (b->rows + block.vectors_b - 1) / block.vectors_b;

    assert(down <= CARD_BLOCKS / across);
    const uint64_t values[] = {
        a->memory.address,
        b->memory.address,
        out.address,
        a->rows,
        b->rows,
        a->length / NVFP4_GROUP,
        across,
        // The exponent field of the float of a sum whose highest bit is
        // bit 63, less one: the field of a float is its exponent and 127.
        (uint64_t)(a->exponent + b->exponent + NVFP4_SUM_EXPONENT + 127 + 63 - 1),
    };

    return card_run(card, &nvfp4_card_program, entry, down * across, block.threads, values,
                    parameters);
}

bool nvfp4_card_sums(struct card *card, struct card_memory sums, const struct nvfp4_card *a,
                     const struct nvfp4_card *b)
{
    return nvfp4_card_multiply(card, "nvfp4_sums", 7, sums, sizeof(int64_t), a, b);
}

bool nvfp4_card_product(struct card *card, struct card_memory product,
                        const struct nvfp4_card *a, const struct nvfp4_card *b)
{
    return nvfp4_card_multiply(card, "nvfp4_product", 8, product, sizeof(float), a, b);
}

// Whether two pieces of the memory of a card overlap in no way.
static bool nvfp4_card_apart(struct card_memory a, struct card_memory b)
{
    return a.bytes == 0 || b.bytes == 0 || a.address + a.bytes <= b.address ||
           b.address + b.bytes <= a.address;
}

bool nvfp4_card_products(struct card *card, struct card_memory product,
                         const struct nvfp4_card_matrices *a,
                         const struct nvfp4_card_matrices *b)
{
    assert(a->count == b->count && a->length == b->length);
    assert(a->rows <= NVFP4_CARD_ROWS_MAX && b->rows <= NVFP4_CARD_ROWS_MAX);
    assert(nvfp4_card_matrices_held(a) && nvfp4_card_matrices_held(b));
    assert(product.address % sizeof(float) == 0);
    // Products without floats are nothing to start, and the card takes no
    // run without blocks.
    if (a->count == 0 || a->rows == 0 || b->rows == 0) {
        return card->failure == 0;
    }
    const struct nvfp4_card_block block = card->kind == CARD_SPIRV ? nvfp4_card_spirv_block(card)
                                                                   : nvfp4_card_ptx_block;
    const size_t down = (a->rows + block.vectors_a - 1) / block.vectors_a;
    const size_t across = (b->rows + block.vectors_b - 1) / block.vectors_b;

    // No more blocks than a card runs, of which a product has fewer than
    // 2^54. That leaves no more floats than a number counts, and the part
    // of the piece that they are is one that the piece has.
    assert(a->count <= CARD_BLOCKS / (down * across));
    const struct card_memory written =
        card_part(product, 0, a->count * a->rows * b->rows * sizeof(float));

    assert(nvfp4_card_apart(written, a->memory) && nvfp4_card_apart(written, b->memory) &&
           nvfp4_card_apart(written, a->exponents) && nvfp4_card_apart(written, b->exponents));
    const uint64_t values[] = {
        a->memory.address,
        b->memory.address,
        product.address,
        a->rows,
        b->rows,
        a->length / NVFP4_GROUP,
        across,
        // The blocks of one product, and how far it is from a matrix to
        // the next.
        down * across,
        nvfp4_card_bytes(a->rows, a->length),
        nvfp4_card_bytes(b->rows, b->length),
        a->exponents.address,
        b->exponents.address,
    };

    return card_run(card, &nvfp4_card_program, "nvfp4_products", a->count * down * across,
                    block.threads, values, 12);
}

// The pieces that an array of so many numbers is.
static size_t nvfp4_card_pieces(size_t size)
{
    return size / NVFP4_ENTRY_PIECE + (size % NVFP4_ENTRY_PIECE != 0 ? 1 : 0);
}

// The levels in which the largest magnitude of `floats` floats is found:
// each takes the pieces of the one before, until one piece is left. At
// level `level` an array has `*size` numbers and `*per` pieces. Returns
// false from the level on that there is none of.
static bool nvfp4_card_level(size_t floats, size_t level, size_t *size, size_t *per)
{
    *size = floats;
    for (size_t i = 0;; i++) {
        *per = nvfp4_card_pieces(*size);
        if (i == level) {
            return true;
        }
        if (*per == 1) {
            return false;
        }
        *size = *per;
    }
}

size_t nvfp4_card_exponents_bytes(size_t count, size_t floats)
{
    size_t words = 0;
    size_t size;
    size_t per;

    // What every level but the last leaves: a word for each piece.
    for (size_t level = 0; nvfp4_card_level(floats, level, &size, &per) && per > 1; level++) {
        words += count * per;
    }
    return words * sizeof(uint32_t);
}

bool nvfp4_card_exponents(struct card *card, struct card_memory exponents,
                          struct card_memory values, size_t count, size_t floats,
                          struct card_memory spare)
{
    struct card_memory from = values;
    size_t taken = 0;
    size_t size;
    size_t per;

    assert(floats >= 1);
    assert(values.address % sizeof(float) == 0 && exponents.address % sizeof(int32_t) == 0 &&
           spare.address % sizeof(uint32_t) == 0);
    if (count == 0) {
        return card->failure == 0;
    }
    // No more blocks than a card runs, in the first level, which has the
    // most. That leaves no more floats than a number counts, and the parts
    // of the three pieces that are used are parts that they have. What is
    // written is none of what is read.
    assert(count <= CARD_BLOCKS / nvfp4_card_pieces(floats));
    const struct card_memory written = card_part(exponents, 0, count * sizeof(int32_t));
    const struct card_memory read = card_part(values, 0, count * floats * sizeof(float));
    const struct card_memory worked =
        card_part(spare, 0, nvfp4_card_exponents_bytes(count, floats));

    assert(nvfp4_card_apart(written, read) && nvfp4_card_apart(worked, read) &&
           nvfp4_card_apart(written, worked));
    for (size_t level = 0; nvfp4_card_level(floats, level, &size, &per); level++) {
        const bool last = per == 1;
        const struct card_memory to =
            last ? exponents : card_part(spare, taken, count * per * sizeof(uint32_t));
        const uint64_t given[] = {to.address, from.address, size, per, last ? 1 : 0};

        if (!card_run(card, &nvfp4_card_entries, "nvfp4_largest", count * per,
                      NVFP4_ENTRY_THREADS, given, 5)) {
            return false;
        }
        taken += to.bytes;
        from = to;
    }
    return true;
}

// The blocks of an entry that has a thread for every group of every vector
// that the matrices have records of: four records to a block.
static size_t nvfp4_card_groups_blocks(const struct nvfp4_card_matrices *matrices)
{
    const size_t records = nvfp4_card_records(matrices->rows, matrices->length);
    const size_t each = NVFP4_ENTRY_THREADS / NVFP4_CARD_VECTORS;

    // The number of a record is a word in the entries, which leaves fewer
    // blocks than a card runs.
    static_assert(UINT32_MAX / (NVFP4_ENTRY_THREADS / NVFP4_CARD_VECTORS) + 1 <= CARD_BLOCKS);
    assert(records == 0 || matrices->count <= UINT32_MAX / records);
    return (matrices->count * records + each - 1) / each;
}

// Whether matrices are such as an entry reads and writes: with their
// memory, at a multiple of four, of a length that a matrix has, and of
// vectors that a card numbers in a word.
static bool nvfp4_card_matrices_right(const struct nvfp4_card_matrices *matrices)
{
    return nvfp4_card_matrices_held(matrices) && matrices->memory.address % 4 == 0 &&
           matrices->length % NVFP4_GROUP == 0 && matrices->length <= NVFP4_LENGTH_MAX &&
           matrices->rows <= NVFP4_CARD_ROWS_MAX;
}

// The floats of matrices in the memory of a card: the part of a piece
// that they are. card_part() refuses a piece that has not as many.
static struct card_memory nvfp4_card_floats(struct card_memory values,
                                            const struct nvfp4_card_matrices *matrices)
{
    return card_part(values, 0,
                     matrices->count * matrices->rows * matrices->length * sizeof(float));
}

bool nvfp4_card_quantize(struct card *card, const struct nvfp4_card_matrices *to,
                         struct card_memory values, bool turned)
{
    const uint64_t given[] = {
        to->memory.address, to->exponents.address, values.address, to->rows,
        to->length / NVFP4_GROUP, to->count, turned ? 1 : 0,
    };
    const size_t blocks = nvfp4_card_groups_blocks(to);

    assert(nvfp4_card_matrices_right(to) && values.address % sizeof(float) == 0);
    assert(nvfp4_card_apart(nvfp4_card_floats(values, to), to->memory) &&
           nvfp4_card_apart(to->exponents, to->memory));
    if (blocks == 0) {
        return card->failure == 0;
    }
    return card_run(card, &nvfp4_card_entries, "nvfp4_quantize", blocks, NVFP4_ENTRY_THREADS,
                    given, 7);
}

bool nvfp4_card_values(struct card *card, struct card_memory values,
                       const struct nvfp4_card_matrices *from, bool turned)
{
    const uint64_t given[] = {
        values.address, from->memory.address, from->exponents.address, from->rows,
        from->length / NVFP4_GROUP, from->count, turned ? 1 : 0,
    };
    const size_t blocks = nvfp4_card_groups_blocks(from);

    assert(nvfp4_card_matrices_right(from) && values.address % sizeof(float) == 0);
    assert(nvfp4_card_apart(nvfp4_card_floats(values, from), from->memory) &&
           nvfp4_card_apart(nvfp4_card_floats(values, from), from->exponents));
    if (blocks == 0) {
        return card->failure == 0;
    }
    return card_run(card, &nvfp4_card_entries, "nvfp4_values", blocks, NVFP4_ENTRY_THREADS,
                    given, 7);
}

bool nvfp4_card_values_of(struct card *card, struct card_memory values,
                          const struct nvfp4_card_matrices *from, struct card_memory which,
                          size_t chosen)
{
    const size_t groups = from->length / NVFP4_GROUP;
    const uint64_t given[] = {
        values.address, from->memory.address, from->exponents.address, groups, chosen,
        which.address,
    };
    const size_t each = NVFP4_ENTRY_THREADS;

    assert(nvfp4_card_matrices_right(from) && from->count == 1);
    assert(values.address % sizeof(float) == 0 && which.address % sizeof(uint32_t) == 0);
    if (chosen == 0 || groups == 0) {
        return card->failure == 0;
    }
    // No more blocks than a card runs. That leaves no more floats than a
    // number counts, and the parts of the pieces that are used are parts
    // that they have.
    assert(chosen <= (size_t)CARD_BLOCKS * each / groups);
    const struct card_memory written = card_part(values, 0,
                                                 chosen * from->length * sizeof(float));

    assert(nvfp4_card_apart(written, from->memory) &&
           nvfp4_card_apart(written, card_part(from->exponents, 0, sizeof(int32_t))) &&
           nvfp4_card_apart(written, card_part(which, 0, chosen * sizeof(uint32_t))));
    return card_run(card, &nvfp4_card_entries, "nvfp4_values_of",
                    (chosen * groups + each - 1) / each, NVFP4_ENTRY_THREADS, given, 6);
}

// The blocks of an entry that has a block for every square of every
// matrix: 64 vectors by one group. They are far fewer than the bytes of
// matrices that have their memory, so a number counts them, and more of
// them than a card runs are for card_run() to refuse.
static size_t nvfp4_card_squares(const struct nvfp4_card_matrices *matrices)
{
    return matrices->count * (matrices->rows / NVFP4_GROUP) * (matrices->length / NVFP4_GROUP);
}

// Whether matrices are such as the entries for squares take: of whole
// squares, as a matrix is whose transpose is one.
static bool nvfp4_card_matrices_square(const struct nvfp4_card_matrices *matrices)
{
    return nvfp4_card_matrices_right(matrices) && matrices->rows % NVFP4_GROUP == 0 &&
           matrices->rows <= NVFP4_LENGTH_MAX;
}

bool nvfp4_card_quantize_transposable(struct card *card, const struct nvfp4_card_matrices *to,
                                      struct card_memory values)
{
    const uint64_t given[] = {to->memory.address, to->exponents.address, values.address,
                              to->rows, to->length / NVFP4_GROUP};
    const size_t blocks = nvfp4_card_squares(to);

    assert(nvfp4_card_matrices_square(to) && values.address % sizeof(float) == 0);
    assert(nvfp4_card_apart(nvfp4_card_floats(values, to), to->memory) &&
           nvfp4_card_apart(to->exponents, to->memory));
    if (blocks == 0) {
        return card->failure == 0;
    }
    return card_run(card, &nvfp4_card_entries, "nvfp4_quantize_transposable", blocks,
                    NVFP4_ENTRY_THREADS, given, 5);
}

bool nvfp4_card_transpose(struct card *card, const struct nvfp4_card_matrices *to,
                          const struct nvfp4_card_matrices *from)
{
    const uint64_t given[] = {to->memory.address, from->memory.address, from->rows,
                              from->length / NVFP4_GROUP};
    const size_t blocks = nvfp4_card_squares(from);

    // The vectors of the one are the groups of the other: so each of the
    // two is whole squares.
    assert(nvfp4_card_matrices_right(from) && nvfp4_card_matrices_right(to));
    assert(to->count == from->count && to->rows == from->length && to->length == from->rows);
    // A transpose has the exponent of its matrix: the same word.
    assert(to->exponents.address == from->exponents.address);
    assert(nvfp4_card_apart(to->memory, from->memory) &&
           nvfp4_card_apart(to->memory, from->exponents));
    if (blocks == 0) {
        return card->failure == 0;
    }
    return card_run(card, &nvfp4_card_entries, "nvfp4_transpose", blocks, NVFP4_ENTRY_THREADS,
                    given, 4);
}

bool nvfp4_card_quantize_random(struct card *card, const struct nvfp4_card_matrices *to,
                                struct card_memory values, bool turned,
                                const uint8_t key[static NVFP4_KEY_BYTES], uint64_t number,
                                uint64_t step)
{
    const uint64_t given[] = {
        to->memory.address,
        to->exponents.address,
        values.address,
        to->rows,
        to->length / NVFP4_GROUP,
        to->count,
        turned ? 1 : 0,
        load64_le(key),
        load64_le(key + 8),
        load64_le(key + 16),
        load64_le(key + 24),
        number,
        step,
    };
    const size_t blocks = nvfp4_card_groups_blocks(to);

    assert(nvfp4_card_matrices_right(to) && values.address % sizeof(float) == 0);
    assert(nvfp4_card_apart(nvfp4_card_floats(values, to), to->memory) &&
           nvfp4_card_apart(to->exponents, to->memory));
    if (blocks == 0) {
        return card->failure == 0;
    }
    return card_run(card, &nvfp4_card_entries, "nvfp4_quantize_random", blocks,
                    NVFP4_ENTRY_THREADS, given, 13);
}
