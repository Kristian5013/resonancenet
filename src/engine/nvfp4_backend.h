// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef NVFP4_BACKEND_H
#define NVFP4_BACKEND_H

#include "crypto/cpu.h"
#include "engine/nvfp4.h"
#include "engine/nvfp4_card.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

// What nvfp4.c and nvfp4_card.c share with the back ends of the module: the
// parts of the format that every back end needs, and what each of them
// offers. The one in cpu is for the vector instructions of a processor, and
// those in cuda and vulkan are for the two kinds of card (card.h). They
// return the bytes that the portable code of nvfp4.c does.

// Twice the value of an element, by its code.
static const int8_t nvfp4_halves[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// The eight magnitudes of an element, in quarters of the scale.
static const uint8_t nvfp4_quarters[8] = {0, 2, 4, 6, 8, 12, 16, 24};

// A scale is mantissa * 2^(exponent - 10): with the exponent e of its byte
// and the mantissa m, (8 + m) * 2^(e - 10), and m * 2^(1 - 10) for an e of
// zero. A value is therefore half * mantissa * 2^(exponent - 11) times the
// power of two of its matrix, `half` being twice its element.
static inline int nvfp4_scale_mantissa(uint8_t scale)
{
    return scale >> 3 != 0 ? 8 + (scale & 7) : scale & 7;
}

static inline int nvfp4_scale_exponent(uint8_t scale)
{
    return scale >> 3 != 0 ? scale >> 3 : 1;
}

// The exponent of the unit that the sums of a product count in, less the
// exponents of the two matrices: twice the -11 above, and the two exponents
// of the scales start at one each.
enum : int { NVFP4_SUM_EXPONENT = -20 };

// What the quantizer does in the same way in every back end is written here
// once, and made part of each: a function that is compiled for one set of
// instructions does not otherwise take in one compiled for another, and a
// call from the middle of vector code costs the registers that it has in
// use.
//
// A magnitude is the bits of a float without its sign. They order as the
// magnitudes do, as integers, with an infinity and a NaN beyond every
// number. So the quantizer compares a magnitude with a number by the bits
// of the float that the number is, and an exponent is added to a number by
// adding it to the exponent field of those bits, eight bits from bit 23 on.

// The exponent of a matrix whose largest magnitude is given: the smallest
// at which the largest value of the format reaches it.
[[gnu::always_inline]] static inline int nvfp4_exponent(uint32_t largest)
{
    // The largest value is 6 * 448 * 2^exponent, and 6 * 448 is 1.3125 *
    // 2^11: a float with the exponent field 127 + 11 and the fraction bits
    // 0x280000. It reaches a magnitude of the same exponent whose fraction
    // is not above that; for any other the exponent goes up by one.
    const int field = (int)(largest >> 23);
    const int exponent = field - 138 + ((largest & 0x7fffff) > 0x280000 ? 1 : 0);

    if (exponent < NVFP4_EXPONENT_MIN) {
        return NVFP4_EXPONENT_MIN;
    }
    return exponent > NVFP4_EXPONENT_MAX ? NVFP4_EXPONENT_MAX : exponent;
}

// The scale of a block whose largest magnitude is given, in a matrix of
// the given exponent: the one nearest to a sixth of the magnitude, or with
// `above` the smallest that is no less than the sixth.
//
// The scales with one exponent are the numbers 8 to 15 times a power of
// two, and those with the next exponent go on from 16 times that power. So
// a sixth of the magnitude is divided by the power of two of the scales
// around it and rounded to a whole number, to the even one from halfway
// between two. The byte of a scale goes up by one as that number does, to
// the next exponent as well, so the even number gives the even byte. The
// scales with the two lowest exponents are the numbers 0 to 15 times one
// power of two.
[[gnu::always_inline]] static inline uint8_t nvfp4_scale(uint32_t largest, int exponent,
                                                         bool above)
{
    const int field = (int)(largest >> 23);
    const uint32_t mantissa = (largest & 0x7fffff) | 0x800000;
    // The magnitude is mantissa * 2^(field - 150), and a third of it is at
    // least 2^power and less than twice that. A magnitude too small to be
    // a normal float comes out as a larger one here that is still too
    // small for any scale but zero.
    const int power = field - 128 - (mantissa < 0xc00000 ? 1 : 0);
    // The exponent of the scales from which a sixth of the magnitude is at
    // least the first, 8 * 2^(scale_exponent - 10 + exponent). The lowest
    // exponent stands for all below it. One above the highest is left as
    // it is: it makes a byte beyond the largest scale.
    int scale_exponent = power + 6 - exponent;

    scale_exponent = scale_exponent < 1 ? 1 : scale_exponent;
    // A sixth of the magnitude over that power of two is mantissa / (3 *
    // 2^shift), and the shift is 18 or 19 unless the scale exponent was
    // raised to the lowest. Then the shift is larger: from 24 on the
    // quotient is below a half, and the scale is zero, or the smallest
    // there is if it is to be above a magnitude that is not zero.
    const int shift = scale_exponent + exponent - field + 141;

    if (shift > 23) {
        return above && largest != 0 ? 1 : 0;
    }
    const uint32_t whole = mantissa >> shift;
    const uint32_t floor = whole / 3;
    const uint32_t rest = (whole - 3 * floor) << shift |
                          (mantissa & ((UINT32_C(1) << shift) - 1));
    const uint32_t half = UINT32_C(3) << (shift - 1);
    // Up from more than half of the divisor, and from half of it to an
    // even number: written without a jump, which a processor could not
    // foresee. Or up from anything that is left.
    const uint32_t number = floor + ((above ? rest != 0 : rest + floor % 2 > half) ? 1 : 0);
    const uint32_t byte = (uint32_t)(scale_exponent - 1) * 8 + number;

    // A magnitude beyond the largest scale gets the largest.
    return byte > NVFP4_SCALE_MAX ? NVFP4_SCALE_MAX : (uint8_t)byte;
}

// Brings scales together, the four of a group or the sixteen that 64
// vectors have for one: a scale more than an exponent below the largest of
// them becomes the smallest with the exponent below it, the mantissa bits
// zero.
[[gnu::always_inline]] static inline void nvfp4_gather(uint8_t *scales, size_t count)
{
    int highest = 1;

    // The highest exponent among them. A scale of zero comes with the
    // lowest, which is above none.
    for (size_t block = 0; block < count; block++) {
        const int exponent = nvfp4_scale_exponent(scales[block]);

        highest = exponent > highest ? exponent : highest;
    }
    for (size_t block = 0; block < count; block++) {
        if (scales[block] != 0 && nvfp4_scale_exponent(scales[block]) < highest - 1) {
            scales[block] = (uint8_t)((highest - 1) << 3);
        }
    }
}

enum : size_t { NVFP4_MIDDLES = 7 };

// The middles between the eight magnitudes of an element, in quarters of
// the scale, are 1, 3, 5, 7, 10, 14 and 20. A row holds them times one
// mantissa of a scale, from 1 to 15, as the bits of floats. A magnitude on
// a middle goes to the even code of the two, which is the upper one at
// every second middle: there the row holds one less, so that the code of a
// magnitude is the number of entries that it is above.
static const uint32_t nvfp4_middles[15][NVFP4_MIDDLES] = {
    {0x3f800000, 0x403fffff, 0x40a00000, 0x40dfffff, 0x41200000, 0x415fffff, 0x41a00000},
    {0x40000000, 0x40bfffff, 0x41200000, 0x415fffff, 0x41a00000, 0x41dfffff, 0x42200000},
    {0x40400000, 0x410fffff, 0x41700000, 0x41a7ffff, 0x41f00000, 0x4227ffff, 0x42700000},
    {0x40800000, 0x413fffff, 0x41a00000, 0x41dfffff, 0x42200000, 0x425fffff, 0x42a00000},
    {0x40a00000, 0x416fffff, 0x41c80000, 0x420bffff, 0x42480000, 0x428bffff, 0x42c80000},
    {0x40c00000, 0x418fffff, 0x41f00000, 0x4227ffff, 0x42700000, 0x42a7ffff, 0x42f00000},
    {0x40e00000, 0x41a7ffff, 0x420c0000, 0x4243ffff, 0x428c0000, 0x42c3ffff, 0x430c0000},
    {0x41000000, 0x41bfffff, 0x42200000, 0x425fffff, 0x42a00000, 0x42dfffff, 0x43200000},
    {0x41100000, 0x41d7ffff, 0x42340000, 0x427bffff, 0x42b40000, 0x42fbffff, 0x43340000},
    {0x41200000, 0x41efffff, 0x42480000, 0x428bffff, 0x42c80000, 0x430bffff, 0x43480000},
    {0x41300000, 0x4203ffff, 0x425c0000, 0x4299ffff, 0x42dc0000, 0x4319ffff, 0x435c0000},
    {0x41400000, 0x420fffff, 0x42700000, 0x42a7ffff, 0x42f00000, 0x4327ffff, 0x43700000},
    {0x41500000, 0x421bffff, 0x42820000, 0x42b5ffff, 0x43020000, 0x4335ffff, 0x43820000},
    {0x41600000, 0x4227ffff, 0x428c0000, 0x42c3ffff, 0x430c0000, 0x4343ffff, 0x438c0000},
    {0x41700000, 0x4233ffff, 0x42960000, 0x42d1ffff, 0x43160000, 0x4351ffff, 0x43960000},
};

// The limits between the codes of the elements of a block: the code of a
// magnitude is the number of limits that it is above. A limit is an entry
// of a row of the table with `power` added to it.
struct nvfp4_limits {
    const uint32_t *middles;
    uint32_t power;
};

// The limits under a scale that is not zero, in a matrix of the given
// exponent.
[[gnu::always_inline]] static inline struct nvfp4_limits nvfp4_limits(uint8_t scale, int exponent)
{
    return (struct nvfp4_limits){
        .middles = nvfp4_middles[nvfp4_scale_mantissa(scale) - 1],
        // A quarter of the scale is its mantissa times a power of two,
        // whose exponent goes to the exponent field.
        .power = (uint32_t)(nvfp4_scale_exponent(scale) - 12 + exponent) << 23,
    };
}

enum : size_t {
    // The sixteens of vectors in the 64 whose scales lie together in a
    // transposable matrix, and the scales that they have for one group.
    NVFP4_SIXTEENS = NVFP4_GROUP / NVFP4_BLOCK,
    NVFP4_SQUARE = NVFP4_SIXTEENS * (NVFP4_GROUP / NVFP4_BLOCK),
};

// The scales of 64 vectors for one group go to each of the vectors, which
// take those of their sixteen.
[[gnu::always_inline]] static inline void nvfp4_spread(struct nvfp4 *matrix, size_t row,
                                                       size_t at,
                                                       const uint8_t scales[static NVFP4_SQUARE])
{
    for (size_t i = 0; i < NVFP4_GROUP; i++) {
        memcpy(matrix->scales + nvfp4_scales_bytes(row + i, matrix->length) + at / NVFP4_BLOCK,
               scales + NVFP4_GROUP / NVFP4_BLOCK * (i / NVFP4_BLOCK), NVFP4_GROUP / NVFP4_BLOCK);
    }
}

// The vectors of each matrix that are multiplied with each other at a time:
// the sums of a tile are complete before the next is begun, so a product
// needs no memory but the stack.
enum : size_t { NVFP4_TILE = 16 };

// The code for a processor.
struct nvfp4_backend {
    // Whether the scales of so many groups are scales, and lie as close
    // together as those of a group do.
    bool (*scales_valid)(const uint8_t *scales, size_t groups);
    // nvfp4_quantize(), once it has looked at the sizes.
    void (*quantize)(struct nvfp4 *matrix, const float *values);
    // nvfp4_quantize_transposable(), likewise.
    void (*quantize_transposable)(struct nvfp4 *matrix, const float *values);
    // Adds to the sums of a tile what the vectors from a_row and from
    // b_row on contribute: sums[NVFP4_TILE * i + j] is that of vector
    // a_row + i with vector b_row + j.
    void (*tile)(int64_t sums[static NVFP4_TILE * NVFP4_TILE], const struct nvfp4 *a,
                 size_t a_row, size_t a_rows, const struct nvfp4 *b, size_t b_row,
                 size_t b_rows);
};

#if defined(CPU_X86_64)
extern const struct nvfp4_backend nvfp4_avx2;
#endif

// The first of these functions in portable code, for the groups that are
// too few to fill a vector register.
bool nvfp4_scales_valid_portable(const uint8_t *scales, size_t groups);

// The code for a card. Each kind of card has a program of its own for the
// product. Both programs read a matrix where nvfp4_card.c puts it, in the
// records that are described here, and both leave the sums that the
// processor computes.
//
// A record is one group of NVFP4_CARD_VECTORS vectors: the 32 bytes of
// elements of each of them in turn, and then the four scales of each. The
// eight words of a vector's elements lie in the order 0, 4, 1, 5, 2, 6, 3,
// 7. The records of a matrix follow each other by the vectors, and for the
// same vectors by the groups. A matrix whose vectors do not fill its last
// records has zeros there: vectors of zeros under scales of zero, which
// add nothing to any sum.
enum : size_t {
    // What a vector has in a record: the elements of a group, and its
    // scales.
    NVFP4_CARD_ELEMENTS = NVFP4_GROUP / 2,
    NVFP4_CARD_SCALES = NVFP4_GROUP / NVFP4_BLOCK,
    NVFP4_CARD_RECORD = NVFP4_CARD_VECTORS * (NVFP4_CARD_ELEMENTS + NVFP4_CARD_SCALES),
};

// The blocks that a program is run in: the vectors of each matrix that one
// multiplies, and its threads.
struct nvfp4_card_block {
    size_t vectors_a;
    size_t vectors_b;
    size_t threads;
};

// The program for the cards of the PTX kind.
extern const char nvfp4_card_ptx[];
extern const struct nvfp4_card_block nvfp4_card_ptx_block;

// The program for the cards of the SPIR-V kind, as struct card_program takes
// it. Its blocks are not the same on every card.
void nvfp4_card_spirv(struct card_code *code, const char *entry, size_t threads);
struct nvfp4_card_block nvfp4_card_spirv_block(const struct card *card);

#endif
