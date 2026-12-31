// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/nvfp4_backend.h"
#include "engine/card_code.h"

#include <assert.h>
#include <string.h>

// The product on the cards of the SPIR-V kind.
//
// Such a card has no instruction for numbers of this format. What each of
// them has is the sum of the four products of the bytes of two words, and
// with that the program multiplies: twice an element is a byte, a block of
// sixteen elements is four words of such bytes, and what the two scales of
// a block come to is multiplied on afterwards. The card keeps a matrix in
// the records of the other kind of card, so a matrix takes the same memory
// on every card, and the same code puts it there and fetches it.
//
// The work. A block of the program multiplies some vectors of the one
// matrix with some of the other, group by group. For each group its
// threads first take the codes of all these vectors apart into bytes, in
// the memory that the block shares, each thread those of one vector or of
// half a vector. Then each thread adds up the products of a tile of its
// own, a few vectors of the one matrix with a few of the other, from the
// bytes that all of them left there. So a code is taken apart once for the
// many products that it is part of.
//
// The memory. A thread waits for memory, the shared memory too, longer
// than it computes: on the card that this was measured on, the load of a
// word took as long as four multiplications where the threads that run
// side by side load words that lie side by side, and as long as thirty
// where they do not. So the shared memory holds the same word of every
// vector in a row, and the vectors of a tile are not neighbours but lie as
// far apart as there are threads along their matrix: the threads beside
// each other then load words beside each other.
//
// The sums. The products of a block add up in a word, and so do the four
// blocks of a group, each times what its two scales come to, because the
// scales of a group lie within one exponent of each other. A group is
// added to the sum of its pair in 64 bits, shifted by the exponent that
// its scales share. Nothing is rounded anywhere, and the sum is the one
// that the processor computes.

// How a block shares out its work: the threads along each matrix, and the
// vectors of each that one thread multiplies.
struct nvfp4_code_shape {
    uint32_t along_a;
    uint32_t along_b;
    uint32_t tile_a;
    uint32_t tile_b;
};

enum : uint32_t {
    // The most vectors of a matrix in the tile of a thread.
    NVFP4_CODE_TILE = 8,
    // The words of codes that a vector has in a record, the words of bytes
    // that these are taken apart into, and of those the ones of a block.
    NVFP4_CODE_WORDS = NVFP4_CARD_ELEMENTS / 4,
    NVFP4_CODE_BYTES = NVFP4_GROUP / 4,
    NVFP4_CODE_BLOCK = NVFP4_BLOCK / 4,
    // The blocks of a group.
    NVFP4_CODE_BLOCKS = NVFP4_GROUP / NVFP4_BLOCK,
};

// What the program is written with: a word that is a constant, an
// operation on two values, and the operations on words that it is mostly
// made of.
//
// Each of these adds to the entry when it is called. The order in which a
// compiler computes what a call is given is its own, so no call below is
// given two values that are built on the spot: the second of them has a
// name and a line of its own. An entry is then the same words whatever
// compiled this file.
static uint32_t nvfp4_code_word(struct card_code *code, uint32_t value)
{
    return card_code_number(code, CARD_WORD, value);
}

static uint32_t nvfp4_code_two(struct card_code *code, enum card_op op, enum card_type type,
                               uint32_t a, uint32_t b)
{
    const uint32_t values[2] = {a, b};

    return card_code_do(code, op, type, values, 2);
}

static uint32_t nvfp4_code_and(struct card_code *code, uint32_t a, uint32_t b)
{
    return nvfp4_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, a, b);
}

static uint32_t nvfp4_code_or(struct card_code *code, uint32_t a, uint32_t b)
{
    return nvfp4_code_two(code, CARD_OP_BITWISE_OR, CARD_WORD, a, b);
}

static uint32_t nvfp4_code_add(struct card_code *code, uint32_t a, uint32_t b)
{
    return nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WORD, a, b);
}

static uint32_t nvfp4_code_sub(struct card_code *code, uint32_t a, uint32_t b)
{
    return nvfp4_code_two(code, CARD_OP_I_SUB, CARD_WORD, a, b);
}

static uint32_t nvfp4_code_mul(struct card_code *code, uint32_t a, uint32_t b)
{
    return nvfp4_code_two(code, CARD_OP_I_MUL, CARD_WORD, a, b);
}

// A word times a constant, and shifted by one.
static uint32_t nvfp4_code_times(struct card_code *code, uint32_t a, uint32_t factor)
{
    return nvfp4_code_mul(code, a, nvfp4_code_word(code, factor));
}

static uint32_t nvfp4_code_left(struct card_code *code, uint32_t a, uint32_t bits)
{
    return nvfp4_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WORD, a,
                          nvfp4_code_word(code, bits));
}

static uint32_t nvfp4_code_right(struct card_code *code, uint32_t a, uint32_t bits)
{
    return nvfp4_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WORD, a,
                          nvfp4_code_word(code, bits));
}

static uint32_t nvfp4_code_less(struct card_code *code, uint32_t a, uint32_t b)
{
    return nvfp4_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, a, b);
}

static uint32_t nvfp4_code_select(struct card_code *code, enum card_type type,
                                  uint32_t condition, uint32_t a, uint32_t b)
{
    const uint32_t values[3] = {condition, a, b};

    return card_code_do(code, CARD_OP_SELECT, type, values, 3);
}

// A word as a wide number, and the low word of a wide number.
static uint32_t nvfp4_code_wide(struct card_code *code, uint32_t word)
{
    return card_code_do(code, CARD_OP_U_CONVERT, CARD_WIDE, &word, 1);
}

static uint32_t nvfp4_code_low(struct card_code *code, uint32_t wide)
{
    return card_code_do(code, CARD_OP_U_CONVERT, CARD_WORD, &wide, 1);
}

// Eight codes, a word of a record, as two words of four bytes: twice the
// elements at the even places of the eight, and at the odd.
//
// A code is a sign above three bits, of which the upper two are an
// exponent and the lowest is a mantissa: twice the magnitude is the
// mantissa where the exponent is zero, and two more than the mantissa,
// doubled once less than the exponent says, elsewhere. All eight codes are
// taken apart at once, each in the four bits where it lies.
static void nvfp4_code_halves(struct card_code *code, uint32_t codes, uint32_t halves[2])
{
    const uint32_t ones = nvfp4_code_word(code, 0x11111111);
    const uint32_t bytes = nvfp4_code_word(code, 0x0f0f0f0f);
    const uint32_t mantissa = nvfp4_code_and(code, codes, ones);
    const uint32_t low = nvfp4_code_and(code, nvfp4_code_right(code, codes, 1), ones);
    const uint32_t high = nvfp4_code_and(code, nvfp4_code_right(code, codes, 2), ones);
    const uint32_t some = nvfp4_code_or(code, low, high);
    uint32_t twice = nvfp4_code_or(code, mantissa, nvfp4_code_left(code, some, 1));

    // Doubled where the exponent is two or three, and again where it is
    // three: a magnitude is added to itself where a mask of four bits is
    // set, and none outgrows its four bits.
    twice = nvfp4_code_add(code, twice,
                           nvfp4_code_and(code, twice, nvfp4_code_times(code, high, 15)));
    twice = nvfp4_code_add(
        code, twice,
        nvfp4_code_and(code, twice,
                       nvfp4_code_times(code, nvfp4_code_and(code, high, low), 15)));
    // The sign of what is not zero.
    const uint32_t nonzero = nvfp4_code_or(code, mantissa, some);
    const uint32_t minus = nvfp4_code_and(
        code, nvfp4_code_and(code, nvfp4_code_right(code, codes, 3), ones), nonzero);

    for (uint32_t half = 0; half < 2; half++) {
        const uint32_t value = nvfp4_code_and(code, nvfp4_code_right(code, twice, 4 * half),
                                              bytes);
        const uint32_t unit = nvfp4_code_word(code, 0x01010101);
        const uint32_t negative = nvfp4_code_and(code, nvfp4_code_right(code, minus, 4 * half),
                                                 unit);

        // A byte is negated by turning its bits over and adding one. No
        // byte that is negated is zero, so none carries into the next.
        halves[half] = nvfp4_code_add(
            code,
            nvfp4_code_two(code, CARD_OP_BITWISE_XOR, CARD_WORD, value,
                           nvfp4_code_times(code, negative, 255)),
            negative);
    }
}

// What the four scales of a group come to, a word of them from a record,
// as one word for each block: in its low byte the mantissa of the scale,
// doubled where its exponent is one above the lowest of the group, and
// zero for a scale of zero; above that byte the lowest exponent, less one.
// The scales of a group that are not zero lie within one exponent of each
// other, so a mantissa is doubled once at most.
static void nvfp4_code_factors(struct card_code *code, uint32_t scales,
                               uint32_t factors[NVFP4_CODE_BLOCKS])
{
    const uint32_t zero = nvfp4_code_word(code, 0);
    uint32_t scale[NVFP4_CODE_BLOCKS];
    uint32_t exponent[NVFP4_CODE_BLOCKS];
    uint32_t lowest = nvfp4_code_word(code, NVFP4_SCALE_MAX >> 3);
    const uint32_t byte = nvfp4_code_word(code, 255);
    const uint32_t one = nvfp4_code_word(code, 1);

    for (uint32_t block = 0; block < NVFP4_CODE_BLOCKS; block++) {
        scale[block] = nvfp4_code_and(code, nvfp4_code_right(code, scales, 8 * block), byte);
        const uint32_t field = nvfp4_code_right(code, scale[block], 3);

        // The exponent of a scale whose field is zero is one.
        exponent[block] = nvfp4_code_select(
            code, CARD_WORD, nvfp4_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, field, zero), one,
            field);
        const uint32_t counted = nvfp4_code_select(
            code, CARD_WORD,
            nvfp4_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, scale[block], zero), lowest,
            exponent[block]);

        lowest = nvfp4_code_select(code, CARD_WORD, nvfp4_code_less(code, counted, lowest),
                                   counted, lowest);
    }
    for (uint32_t block = 0; block < NVFP4_CODE_BLOCKS; block++) {
        const uint32_t field = nvfp4_code_right(code, scale[block], 3);
        // The mantissa has its highest bit where the field is not zero. A
        // scale of zero has neither, and its exponent, which is one, is
        // not below the lowest.
        const uint32_t empty = nvfp4_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, field, zero);
        const uint32_t highest = nvfp4_code_select(code, CARD_WORD, empty, zero,
                                                   nvfp4_code_word(code, 8));
        const uint32_t mantissa = nvfp4_code_or(
            code, nvfp4_code_and(code, scale[block], nvfp4_code_word(code, 7)), highest);
        const uint32_t above = nvfp4_code_select(
            code, CARD_WORD, nvfp4_code_less(code, lowest, exponent[block]), one, zero);
        const uint32_t shared = nvfp4_code_left(code, nvfp4_code_sub(code, lowest, one), 8);

        factors[block] = nvfp4_code_or(
            code,
            nvfp4_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WORD, mantissa, above),
            shared);
    }
}

// The bits of the float nearest to a sum, as nvfp4_nearest() finds them:
// the magnitude with its highest bit at the top of 64 bits, of which the
// upper 24 are the mantissa and the 40 below are dropped; up by one from
// more than half of the last place, and from half of it to an even
// mantissa. The mantissa is added to the exponent field with its highest
// bit, so `exponent` is the field of a sum whose highest bit is bit 63,
// less one.
static uint32_t nvfp4_code_nearest(struct card_code *code, uint32_t sum, uint32_t exponent)
{
    const uint32_t zero = nvfp4_code_word(code, 0);
    const uint32_t sign = nvfp4_code_two(code, CARD_OP_SHIFT_RIGHT_ARITHMETIC, CARD_WIDE, sum,
                                         nvfp4_code_word(code, 63));
    const uint32_t magnitude = nvfp4_code_two(
        code, CARD_OP_I_SUB, CARD_WIDE,
        nvfp4_code_two(code, CARD_OP_BITWISE_XOR, CARD_WIDE, sum, sign), sign);
    const uint32_t nothing = nvfp4_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, magnitude,
                                            card_code_number(code, CARD_WIDE, 0));
    // The highest bit is looked for in the upper word, and in the lower
    // one where the upper is zero.
    const uint32_t half = nvfp4_code_word(code, 32);
    const uint32_t upper = nvfp4_code_low(
        code, nvfp4_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, magnitude, half));
    const uint32_t top_upper = nvfp4_code_add(code, card_code_top(code, upper), half);
    const uint32_t top_lower = card_code_top(code, nvfp4_code_low(code, magnitude));
    const uint32_t top = nvfp4_code_select(
        code, CARD_WORD, nvfp4_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, upper, zero),
        top_lower, top_upper);
    // No number is shifted by all its bits: a sum of zero is not shifted.
    const uint32_t up_by = nvfp4_code_select(
        code, CARD_WORD, nothing, zero, nvfp4_code_sub(code, nvfp4_code_word(code, 63), top));
    const uint32_t aligned = nvfp4_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE,
                                            magnitude, up_by);
    const uint32_t mantissa = nvfp4_code_low(
        code, nvfp4_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, aligned,
                             nvfp4_code_word(code, 40)));
    const uint32_t dropped = nvfp4_code_two(
        code, CARD_OP_BITWISE_AND, CARD_WIDE, aligned,
        card_code_number(code, CARD_WIDE, (UINT64_C(1) << 40) - 1));
    const uint32_t odd = nvfp4_code_wide(
        code, nvfp4_code_and(code, mantissa, nvfp4_code_word(code, 1)));
    const uint32_t middle = card_code_number(code, CARD_WIDE, UINT64_C(1) << 39);
    const uint32_t over = nvfp4_code_two(
        code, CARD_OP_U_GREATER_THAN, CARD_BOOL,
        nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WIDE, dropped, odd), middle);
    const uint32_t up = nvfp4_code_select(code, CARD_WORD, over, nvfp4_code_word(code, 1), zero);
    const uint32_t field = nvfp4_code_left(code, nvfp4_code_sub(code, exponent, up_by), 23);
    const uint32_t highest = nvfp4_code_word(code, 0x80000000);
    const uint32_t minus = nvfp4_code_and(code, nvfp4_code_low(code, sign), highest);
    const uint32_t bits = nvfp4_code_or(
        code, nvfp4_code_add(code, nvfp4_code_add(code, field, mantissa), up), minus);

    return nvfp4_code_select(code, CARD_WORD, nothing, zero, bits);
}

// Builds an entry: the sums of a product, as integers or as floats, or
// with `many` the floats of many products.
//
// Its parameters are those of the entries in PTX: the addresses of the two
// matrices and of the results, the vectors of each matrix, the groups of a
// vector, the blocks along the second matrix, and for the floats the
// exponent field as nvfp4_code_nearest() takes it. For many products the
// last is not given: then follow the blocks of one product, the bytes from
// one matrix to the next of either kind, and where the exponents of the
// matrices of either kind lie in the memory of the card, a word for each.
static void nvfp4_code_entry(struct card_code *code, struct nvfp4_code_shape shape, bool floats,
                             bool many)
{
    const uint32_t threads = shape.along_a * shape.along_b;
    const uint32_t vectors_a = shape.along_a * shape.tile_a;
    const uint32_t vectors_b = shape.along_b * shape.tile_b;
    const uint32_t vectors = vectors_a + vectors_b;
    // The words of codes that one thread takes apart: all those of a
    // vector, or half of them, with two threads to a vector.
    const uint32_t each = vectors * NVFP4_CODE_WORDS / threads;

    assert(shape.tile_a <= NVFP4_CODE_TILE && shape.tile_b <= NVFP4_CODE_TILE);
    assert(each * threads == vectors * NVFP4_CODE_WORDS);
    assert(each == NVFP4_CODE_WORDS || each == NVFP4_CODE_WORDS / 2);

    // The shared memory. The bytes: word `word` of vector v of the block
    // is at word * vectors_a + v for the first matrix, and behind all
    // those at word * vectors_b + v for the second. What the scales come
    // to lies likewise, a word for each block.
    const uint32_t bytes = card_code_shared(code, vectors * NVFP4_CODE_BYTES);
    const uint32_t factors = card_code_shared(code, vectors * NVFP4_CODE_BLOCKS);
    const uint32_t zero = nvfp4_code_word(code, 0);
    uint32_t at_a = card_code_parameter(code, 0);
    uint32_t at_b = card_code_parameter(code, 1);
    uint32_t at_out = card_code_parameter(code, 2);
    const uint32_t rows_a = nvfp4_code_low(code, card_code_parameter(code, 3));
    const uint32_t rows_b = nvfp4_code_low(code, card_code_parameter(code, 4));
    const uint32_t groups = nvfp4_code_low(code, card_code_parameter(code, 5));
    const uint32_t across = nvfp4_code_low(code, card_code_parameter(code, 6));
    uint32_t exponent = floats && !many ? nvfp4_code_low(code, card_code_parameter(code, 7)) : 0;
    const uint32_t thread = card_code_thread(code);
    uint32_t block = card_code_block(code);

    if (many) {
        // The blocks of a product follow each other: the number of a block
        // says which product it is of, and which block of that. The
        // matrices of a kind lie one after another, and so do the products,
        // each of all its floats.
        const uint32_t per = nvfp4_code_low(code, card_code_parameter(code, 7));
        const uint32_t pair = nvfp4_code_two(code, CARD_OP_U_DIV, CARD_WORD, block, per);
        const uint32_t which = nvfp4_code_wide(code, pair);
        const uint32_t before_a = nvfp4_code_two(code, CARD_OP_I_MUL, CARD_WIDE, which,
                                                 card_code_parameter(code, 8));
        const uint32_t before_b = nvfp4_code_two(code, CARD_OP_I_MUL, CARD_WIDE, which,
                                                 card_code_parameter(code, 9));
        const uint32_t down = nvfp4_code_wide(code, rows_a);
        const uint32_t floats_of = nvfp4_code_two(code, CARD_OP_I_MUL, CARD_WIDE, down,
                                                  nvfp4_code_wide(code, rows_b));
        const uint32_t floats_before = nvfp4_code_two(code, CARD_OP_I_MUL, CARD_WIDE, which,
                                                      floats_of);
        const uint32_t before_out = nvfp4_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE,
                                                   floats_before, nvfp4_code_word(code, 2));
        // The field of a sum whose highest bit is bit 63, less one, from
        // the exponents of the two matrices, as the entry for one product
        // is given it.
        const uint32_t of_a = card_code_load(code, CARD_WORD, card_code_parameter(code, 10),
                                             pair);
        const uint32_t of_b = card_code_load(code, CARD_WORD, card_code_parameter(code, 11),
                                             pair);
        const uint32_t both = nvfp4_code_add(code, of_a, of_b);

        block = nvfp4_code_two(code, CARD_OP_U_MOD, CARD_WORD, block, per);
        at_a = nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WIDE, at_a, before_a);
        at_b = nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WIDE, at_b, before_b);
        at_out = nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WIDE, at_out, before_out);
        exponent = nvfp4_code_add(
            code, both, nvfp4_code_word(code, (uint32_t)(NVFP4_SUM_EXPONENT + 127 + 63 - 1)));
    }
    // The first vectors of the block. The blocks are numbered along the
    // second matrix first. The number of a vector is a word, which
    // NVFP4_CARD_ROWS_MAX leaves room for up to the last one of a block.
    const uint32_t first_a = nvfp4_code_times(
        code, nvfp4_code_two(code, CARD_OP_U_DIV, CARD_WORD, block, across), vectors_a);
    const uint32_t first_b = nvfp4_code_times(
        code, nvfp4_code_two(code, CARD_OP_U_MOD, CARD_WORD, block, across), vectors_b);

    // What the thread takes apart: `each` words of one vector of the
    // block, the vectors of the first matrix before those of the second.
    const uint32_t place = nvfp4_code_two(code, CARD_OP_U_MOD, CARD_WORD, thread,
                                          nvfp4_code_word(code, vectors));
    const uint32_t part = nvfp4_code_two(code, CARD_OP_U_DIV, CARD_WORD, thread,
                                         nvfp4_code_word(code, vectors));
    const uint32_t of_a = nvfp4_code_less(code, place, nvfp4_code_word(code, vectors_a));
    const uint32_t mine = nvfp4_code_select(
        code, CARD_WORD, of_a, place,
        nvfp4_code_sub(code, place, nvfp4_code_word(code, vectors_a)));
    const uint32_t vector = nvfp4_code_add(
        code, nvfp4_code_select(code, CARD_WORD, of_a, first_a, first_b), mine);
    // A matrix has records for its vectors up to a multiple of those of a
    // record. A vector beyond them is one of zeros.
    const uint32_t whole = nvfp4_code_word(code, ~(uint32_t)(NVFP4_CARD_VECTORS - 1));
    const uint32_t rest = nvfp4_code_word(code, NVFP4_CARD_VECTORS - 1);
    const uint32_t kept = nvfp4_code_and(
        code,
        nvfp4_code_add(code, nvfp4_code_select(code, CARD_WORD, of_a, rows_a, rows_b), rest),
        whole);
    const uint32_t exists = nvfp4_code_less(code, vector, kept);
    // In a record, the codes of the thread and the scales of its vector;
    // and the record of the first group, from which the records of the
    // vector follow each other.
    const uint32_t within = nvfp4_code_and(code, vector, rest);
    const uint32_t codes_of = nvfp4_code_times(code, part, 4 * each);
    const uint32_t codes_at = nvfp4_code_wide(
        code,
        nvfp4_code_add(code, nvfp4_code_times(code, within, NVFP4_CARD_ELEMENTS), codes_of));
    const uint32_t elements = nvfp4_code_word(code, NVFP4_CARD_VECTORS * NVFP4_CARD_ELEMENTS);
    const uint32_t scales_at = nvfp4_code_wide(
        code, nvfp4_code_add(code, nvfp4_code_times(code, within, NVFP4_CARD_SCALES), elements));
    const uint32_t step = card_code_number(code, CARD_WIDE, NVFP4_CARD_RECORD);
    const uint32_t steps = nvfp4_code_wide(code, groups);
    const uint32_t records = nvfp4_code_two(
        code, CARD_OP_I_MUL, CARD_WIDE,
        nvfp4_code_two(code, CARD_OP_I_MUL, CARD_WIDE,
                       nvfp4_code_wide(code, nvfp4_code_right(code, vector, 5)), steps),
        step);
    const uint32_t record = card_code_variable(code, CARD_WIDE);

    card_code_set(code, record,
                  nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WIDE,
                                 nvfp4_code_select(code, CARD_WIDE, of_a, at_a, at_b), records));
    // In the shared memory, where the thread leaves its bytes and what its
    // scales come to. The word at place p of a vector's codes is word
    // (p % 2) * 4 + p / 2 of the group, so it is of block (p % 2) * 2 +
    // p / 4, and of the two words of that block the one that p / 2 % 2
    // says. It becomes two words of bytes: the block has four.
    const uint32_t row_a = nvfp4_code_word(code, vectors_a);
    const uint32_t row_b = nvfp4_code_word(code, vectors_b);
    const uint32_t row = nvfp4_code_select(code, CARD_WORD, of_a, row_a, row_b);
    const uint32_t bytes_from = nvfp4_code_add(
        code,
        nvfp4_code_select(code, CARD_WORD, of_a, zero,
                          nvfp4_code_word(code, NVFP4_CODE_BYTES * vectors_a)),
        mine);
    const uint32_t factors_from = nvfp4_code_add(
        code,
        nvfp4_code_select(code, CARD_WORD, of_a, zero,
                          nvfp4_code_word(code, NVFP4_CODE_BLOCKS * vectors_a)),
        mine);
    uint32_t bytes_at[NVFP4_CODE_WORDS];
    uint32_t factors_at[NVFP4_CODE_BLOCKS];
    uint32_t factors_of[NVFP4_CODE_BLOCKS];

    for (uint32_t word = 0; word < each; word++) {
        // With two threads to a vector the second has the places from
        // four on.
        uint32_t to;

        if (each == NVFP4_CODE_WORDS) {
            to = nvfp4_code_word(code, (word % 2 * 2 + word / 4) * 4 + word / 2 % 2 * 2);
        } else {
            const uint32_t from = nvfp4_code_times(code, part, 4);

            to = nvfp4_code_add(code, nvfp4_code_word(code, word % 2 * 8 + word / 2 * 2), from);
        }
        bytes_at[word] = nvfp4_code_add(code, bytes_from, nvfp4_code_mul(code, to, row));
    }
    // A thread with a whole vector has the four blocks, and of two threads
    // to a vector the first has the blocks 0 and 2, the second 1 and 3.
    const uint32_t blocks = each / 2;

    for (uint32_t own = 0; own < blocks; own++) {
        const uint32_t of_block = each == NVFP4_CODE_WORDS
                                      ? nvfp4_code_word(code, own)
                                      : nvfp4_code_add(code, part, nvfp4_code_word(code, 2 * own));

        factors_at[own] = nvfp4_code_add(code, factors_from,
                                         nvfp4_code_mul(code, of_block, row));
    }

    // The tile of the thread, and its sums.
    const uint32_t tile_at_a = nvfp4_code_two(code, CARD_OP_U_DIV, CARD_WORD, thread,
                                              nvfp4_code_word(code, shape.along_b));
    const uint32_t tile_at_b = nvfp4_code_two(code, CARD_OP_U_MOD, CARD_WORD, thread,
                                              nvfp4_code_word(code, shape.along_b));
    uint32_t tile_a[NVFP4_CODE_TILE];
    uint32_t tile_b[NVFP4_CODE_TILE];
    uint32_t sums[NVFP4_CODE_TILE][NVFP4_CODE_TILE];

    for (uint32_t i = 0; i < shape.tile_a; i++) {
        tile_a[i] = nvfp4_code_add(code, tile_at_a, nvfp4_code_word(code, i * shape.along_a));
    }
    for (uint32_t j = 0; j < shape.tile_b; j++) {
        tile_b[j] = nvfp4_code_add(code, tile_at_b, nvfp4_code_word(code, j * shape.along_b));
    }
    for (uint32_t i = 0; i < shape.tile_a; i++) {
        for (uint32_t j = 0; j < shape.tile_b; j++) {
            sums[i][j] = card_code_variable(code, CARD_WIDE);
            card_code_set(code, sums[i][j], card_code_number(code, CARD_WIDE, 0));
        }
    }

    // The zeros of a vector that the matrix has no record of, once for all
    // groups.
    card_code_if(code, card_code_do(code, CARD_OP_LOGICAL_NOT, CARD_BOOL, &exists, 1));
    for (uint32_t word = 0; word < each; word++) {
        card_code_shared_store(code, bytes, bytes_at[word], zero);
        card_code_shared_store(code, bytes, nvfp4_code_add(code, bytes_at[word], row), zero);
    }
    for (uint32_t own = 0; own < blocks; own++) {
        card_code_shared_store(code, factors, factors_at[own], zero);
    }
    card_code_end(code);

    const uint32_t group = card_code_variable(code, CARD_WORD);

    card_code_set(code, group, zero);
    card_code_loop(code);
    card_code_while(code, nvfp4_code_less(code, card_code_get(code, CARD_WORD, group), groups));

    // The codes and the scales of the group, taken apart.
    card_code_if(code, exists);
    const uint32_t here = card_code_get(code, CARD_WIDE, record);
    const uint32_t codes = nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WIDE, here, codes_at);

    nvfp4_code_factors(
        code,
        card_code_load(code, CARD_WORD,
                       nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WIDE, here, scales_at), zero),
        factors_of);
    for (uint32_t own = 0; own < blocks; own++) {
        const uint32_t factor = each == NVFP4_CODE_WORDS
                                    ? factors_of[own]
                                    : nvfp4_code_select(
                                          code, CARD_WORD,
                                          nvfp4_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, part,
                                                         zero),
                                          factors_of[2 * own], factors_of[2 * own + 1]);

        card_code_shared_store(code, factors, factors_at[own], factor);
    }
    for (uint32_t word = 0; word < each; word++) {
        uint32_t halves[2];

        nvfp4_code_halves(
            code, card_code_load(code, CARD_WORD, codes, nvfp4_code_word(code, word)), halves);
        card_code_shared_store(code, bytes, bytes_at[word], halves[0]);
        card_code_shared_store(code, bytes, nvfp4_code_add(code, bytes_at[word], row),
                               halves[1]);
    }
    card_code_end(code);
    card_code_barrier(code);

    // The products of the tile over the group, block by block.
    uint32_t totals[NVFP4_CODE_TILE][NVFP4_CODE_TILE];
    uint32_t up_a[NVFP4_CODE_TILE];
    uint32_t up_b[NVFP4_CODE_TILE];

    for (uint32_t of_block = 0; of_block < NVFP4_CODE_BLOCKS; of_block++) {
        uint32_t dots[NVFP4_CODE_TILE][NVFP4_CODE_TILE];
        uint32_t factor_a[NVFP4_CODE_TILE];
        uint32_t factor_b[NVFP4_CODE_TILE];

        for (uint32_t word = 0; word < NVFP4_CODE_BLOCK; word++) {
            const uint32_t which = NVFP4_CODE_BLOCK * of_block + word;
            uint32_t word_a[NVFP4_CODE_TILE];
            uint32_t word_b[NVFP4_CODE_TILE];

            for (uint32_t i = 0; i < shape.tile_a; i++) {
                word_a[i] = card_code_shared_load(
                    code, bytes,
                    nvfp4_code_add(code, tile_a[i], nvfp4_code_word(code, which * vectors_a)));
            }
            for (uint32_t j = 0; j < shape.tile_b; j++) {
                word_b[j] = card_code_shared_load(
                    code, bytes,
                    nvfp4_code_add(code, tile_b[j],
                                   nvfp4_code_word(code, NVFP4_CODE_BYTES * vectors_a +
                                                             which * vectors_b)));
            }
            for (uint32_t i = 0; i < shape.tile_a; i++) {
                for (uint32_t j = 0; j < shape.tile_b; j++) {
                    const uint32_t dot = card_code_dot(code, word_a[i], word_b[j]);

                    dots[i][j] = word == 0 ? dot : nvfp4_code_add(code, dots[i][j], dot);
                }
            }
        }
        for (uint32_t i = 0; i < shape.tile_a; i++) {
            const uint32_t factor = card_code_shared_load(
                code, factors,
                nvfp4_code_add(code, tile_a[i], nvfp4_code_word(code, of_block * vectors_a)));

            factor_a[i] = nvfp4_code_and(code, factor, nvfp4_code_word(code, 255));
            if (of_block == 0) {
                up_a[i] = nvfp4_code_right(code, factor, 8);
            }
        }
        for (uint32_t j = 0; j < shape.tile_b; j++) {
            const uint32_t factor = card_code_shared_load(
                code, factors,
                nvfp4_code_add(code, tile_b[j],
                               nvfp4_code_word(code, NVFP4_CODE_BLOCKS * vectors_a +
                                                         of_block * vectors_b)));

            factor_b[j] = nvfp4_code_and(code, factor, nvfp4_code_word(code, 255));
            if (of_block == 0) {
                up_b[j] = nvfp4_code_right(code, factor, 8);
            }
        }
        for (uint32_t i = 0; i < shape.tile_a; i++) {
            for (uint32_t j = 0; j < shape.tile_b; j++) {
                const uint32_t scaled = nvfp4_code_mul(
                    code, dots[i][j], nvfp4_code_mul(code, factor_a[i], factor_b[j]));

                totals[i][j] = of_block == 0 ? scaled
                                             : nvfp4_code_add(code, totals[i][j], scaled);
            }
        }
    }
    for (uint32_t i = 0; i < shape.tile_a; i++) {
        for (uint32_t j = 0; j < shape.tile_b; j++) {
            // The total of a group has a sign, and keeps it on its way to
            // 64 bits.
            const uint32_t up = nvfp4_code_add(code, up_a[i], up_b[j]);
            const uint32_t total = nvfp4_code_two(
                code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE,
                card_code_do(code, CARD_OP_S_CONVERT, CARD_WIDE, &totals[i][j], 1), up);

            card_code_set(code, sums[i][j],
                          nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WIDE,
                                         card_code_get(code, CARD_WIDE, sums[i][j]), total));
        }
    }
    // No thread writes the bytes of the next group while another reads
    // those of this one.
    card_code_barrier(code);
    const uint32_t one = nvfp4_code_word(code, 1);

    card_code_set(code, group, nvfp4_code_add(code, card_code_get(code, CARD_WORD, group), one));
    card_code_set(code, record,
                  nvfp4_code_two(code, CARD_OP_I_ADD, CARD_WIDE,
                                 card_code_get(code, CARD_WIDE, record), step));
    card_code_end(code);

    // The sums of the pairs that the two matrices have.
    for (uint32_t i = 0; i < shape.tile_a; i++) {
        for (uint32_t j = 0; j < shape.tile_b; j++) {
            const uint32_t down = nvfp4_code_add(code, first_a, tile_a[i]);
            const uint32_t along = nvfp4_code_add(code, first_b, tile_b[j]);
            const uint32_t column = nvfp4_code_wide(code, along);
            const uint32_t columns = nvfp4_code_wide(code, rows_b);
            const uint32_t index = nvfp4_code_two(
                code, CARD_OP_I_ADD, CARD_WIDE,
                nvfp4_code_two(code, CARD_OP_I_MUL, CARD_WIDE, nvfp4_code_wide(code, down),
                               columns),
                column);
            const uint32_t has_b = nvfp4_code_less(code, along, rows_b);

            card_code_if(code,
                         nvfp4_code_two(code, CARD_OP_LOGICAL_AND, CARD_BOOL,
                                        nvfp4_code_less(code, down, rows_a), has_b));
            const uint32_t sum = card_code_get(code, CARD_WIDE, sums[i][j]);

            if (floats) {
                card_code_store(code, CARD_WORD, at_out, index,
                                nvfp4_code_nearest(code, sum, exponent));
            } else {
                card_code_store(code, CARD_WIDE, at_out, index, sum);
            }
            card_code_end(code);
        }
    }
}

// The two shapes that the program is built in. Either makes a block of 64
// vectors of each matrix: the one of 128 threads with tiles of four
// vectors by eight, the other of 256 threads with tiles of four by four.
//
// A thread with the larger tile loads fewer words for each of its
// products, and keeps twice the sums. Which of the two weighs more is up
// to the card. Measured on two cards of NVIDIA, the larger tile is the
// faster by a sixth; on one of Intel, the smaller by a half. So the cards
// of NVIDIA get the larger, and those of every other maker the smaller,
// which costs a card less where it is the wrong one. A card whose blocks
// have no room for 256 threads gets the larger as well: every card has
// room for 128.
static const struct nvfp4_code_shape nvfp4_code_shapes[2] = {{16, 8, 4, 8}, {16, 16, 4, 4}};

static const struct nvfp4_code_shape *nvfp4_code_shape(const struct card *card)
{
    const struct nvfp4_code_shape *const smaller = &nvfp4_code_shapes[1];

    return card->maker == CARD_NVIDIA || card->threads < smaller->along_a * smaller->along_b
               ? &nvfp4_code_shapes[0]
               : smaller;
}

struct nvfp4_card_block nvfp4_card_spirv_block(const struct card *card)
{
    const struct nvfp4_code_shape *const shape = nvfp4_code_shape(card);

    return (struct nvfp4_card_block){
        .vectors_a = shape->along_a * shape->tile_a,
        .vectors_b = shape->along_b * shape->tile_b,
        .threads = shape->along_a * shape->along_b,
    };
}

void nvfp4_card_spirv(struct card_code *code, const char *entry, size_t threads)
{
    const bool many = strcmp(entry, "nvfp4_products") == 0;
    const bool floats = many || strcmp(entry, "nvfp4_product") == 0;
    const struct nvfp4_code_shape *shape = &nvfp4_code_shapes[0];

    if (threads != shape->along_a * shape->along_b) {
        shape = &nvfp4_code_shapes[1];
    }
    assert(floats || strcmp(entry, "nvfp4_sums") == 0);
    assert(threads == shape->along_a * shape->along_b);
    nvfp4_code_entry(code, *shape, floats, many);
}
