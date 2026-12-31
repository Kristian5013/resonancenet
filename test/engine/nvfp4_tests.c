// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/nvfp4.h"
#include "engine/nvfp4_card.h"

#include "crypto/bytes.h"
#include "crypto/chachapoly.h"
#include "crypto/cpu.h"
#include "crypto/keccak.h"
#include "test/check.h"
#include "test/engine/nvfp4_vectors.h"
#include "test/suites.h"

#include <assert.h>
#include <limits.h>
#include <stdbit.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The numbers of the format.
static_assert(NVFP4_BLOCK == 16 && NVFP4_GROUP == 64 && NVFP4_LENGTH_MAX == 524288);
static_assert(NVFP4_EXPONENT_MIN == -48 && NVFP4_EXPONENT_MAX == 40 && NVFP4_SCALE_MAX == 126);
static_assert(NVFP4_KEY_BYTES == 32);

enum : size_t {
    // The elements of the largest matrix of the tests: two of the longest
    // vectors.
    ELEMENTS_MAX = 2 * NVFP4_LENGTH_MAX,
    // The most vectors that a matrix of a product has here.
    ROWS_MAX = 40,
    // An array of bytes that a function writes is followed by this many
    // that hold UNWRITTEN before the call, and an array of floats or of
    // integers by as many of those, each of them UNWRITTEN in every byte.
    GUARD = 64,
    // The bytes that a matrix or a list of floats is drawn from: five for
    // each float of the longest vector.
    STREAM_MAX = 5 * NVFP4_LENGTH_MAX,
    // The most floats of a matrix that is set against its transpose.
    TURNED_MAX = 65536,
    DIGEST_LEN = 32,
};

enum : uint8_t { UNWRITTEN = 0x5c };

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

// A matrix of the tests with the memory of its arrays.
struct slot {
    struct nvfp4 matrix;
    uint8_t elements[ELEMENTS_MAX / 2 + GUARD];
    uint8_t scales[ELEMENTS_MAX / NVFP4_BLOCK + GUARD];
};

static struct slot first;
static struct slot second;
static struct slot third;
// At a multiple of the size of any vector register, so that the float
// after the first is at none.
static alignas(64) float floats[ELEMENTS_MAX + GUARD];
static int64_t sums[ROWS_MAX * ROWS_MAX + GUARD];
static int64_t sums_again[ROWS_MAX * ROWS_MAX + GUARD];
static float product[ROWS_MAX * ROWS_MAX + GUARD];
static uint8_t stream[STREAM_MAX];
static float values_of[TURNED_MAX];
static float values_across[TURNED_MAX];

static_assert(STREAM_MAX >= 1 + 5 * (ELEMENTS_MAX / NVFP4_GROUP) + ELEMENTS_MAX / 2);

static float float_of(uint32_t bits)
{
    float value;

    memcpy(&value, &bits, sizeof value);
    return value;
}

static uint32_t bits_of(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof bits);
    return bits;
}

// Gives a slot the sizes of a matrix and fills its arrays with UNWRITTEN.
static struct nvfp4 *shape(struct slot *slot, size_t rows, size_t length)
{
    assert(rows * length <= ELEMENTS_MAX);
    slot->matrix = (struct nvfp4){
        .elements = slot->elements,
        .scales = slot->scales,
        .rows = rows,
        .length = length,
    };
    memset(slot->elements, UNWRITTEN, sizeof slot->elements);
    memset(slot->scales, UNWRITTEN, sizeof slot->scales);
    return &slot->matrix;
}

// Whether nothing was written behind the arrays of a slot.
static bool guards_hold(const struct slot *slot)
{
    const size_t elements = nvfp4_elements_bytes(slot->matrix.rows, slot->matrix.length);
    const size_t scales = nvfp4_scales_bytes(slot->matrix.rows, slot->matrix.length);

    return all_bytes(slot->elements + elements, GUARD, UNWRITTEN) &&
           all_bytes(slot->scales + scales, GUARD, UNWRITTEN);
}

// What the functions for one part of a matrix write, of up to 64 vectors,
// with a guard behind it.
enum : size_t {
    PART_ELEMENTS = NVFP4_GROUP / 2,
    PART_SCALES = NVFP4_GROUP / NVFP4_BLOCK,
};

static uint8_t part_elements[NVFP4_GROUP * PART_ELEMENTS + GUARD];
static uint8_t part_scales[NVFP4_GROUP * PART_SCALES + GUARD];
static float part_floats[NVFP4_GROUP * NVFP4_GROUP];

static void part_begin(size_t vectors)
{
    memset(part_elements, UNWRITTEN, vectors * PART_ELEMENTS + GUARD);
    memset(part_scales, UNWRITTEN, vectors * PART_SCALES + GUARD);
}

// Whether the part that was written, for so many vectors, is what a matrix
// has at the group `at` of its vectors from `row` on, and nothing was
// written behind it.
static bool part_is(const struct nvfp4 *matrix, size_t row, size_t at, size_t vectors)
{
    bool is = all_bytes(part_elements + vectors * PART_ELEMENTS, GUARD, UNWRITTEN) &&
              all_bytes(part_scales + vectors * PART_SCALES, GUARD, UNWRITTEN);

    for (size_t i = 0; i < vectors; i++) {
        const uint8_t *const elements =
            matrix->elements + nvfp4_elements_bytes(row + i, matrix->length) + at / 2;
        const uint8_t *const scales =
            matrix->scales + nvfp4_scales_bytes(row + i, matrix->length) + at / NVFP4_BLOCK;

        is &= memcmp(part_elements + i * PART_ELEMENTS, elements, PART_ELEMENTS) == 0 &&
              memcmp(part_scales + i * PART_SCALES, scales, PART_SCALES) == 0;
    }
    return is;
}

// Whether the exponent of a matrix is the one that the largest of its
// floats asks for.
static bool exponent_holds(const struct nvfp4 *matrix, const float *values)
{
    float largest = 0;

    for (size_t i = 0; i < matrix->rows * matrix->length; i++) {
        if ((bits_of(values[i]) & 0x7fffffff) > (bits_of(largest) & 0x7fffffff)) {
            largest = values[i];
        }
    }
    return nvfp4_exponent_of(largest) == matrix->exponent;
}

// nvfp4_quantize into a slot, with the checks that every result has to
// pass: it is valid, nothing was written beside it, and each of its groups
// is what the function for one group writes under its exponent.
static struct nvfp4 *quantize_checked(struct slot *slot, size_t rows, size_t length,
                                      const float *values)
{
    struct nvfp4 *const matrix = shape(slot, rows, length);

    matrix->exponent = NVFP4_EXPONENT_MAX + 1;
    nvfp4_quantize(matrix, values);
    CHECK(guards_hold(slot));
    CHECK(nvfp4_valid(matrix));

    bool parts = exponent_holds(matrix, values);

    for (size_t group = 0; group < rows * length; group += NVFP4_GROUP) {
        part_begin(1);
        nvfp4_quantize_group(part_elements, part_scales, values + group, matrix->exponent);
        parts &= part_is(matrix, group / length, group % length, 1);
    }
    CHECK(parts);
    return matrix;
}

// The same for nvfp4_quantize_random and for nvfp4_quantize_transposable,
// whose result is transposable as well.
static struct nvfp4 *random_checked(struct slot *slot, size_t rows, size_t length,
                                    const float *values,
                                    const uint8_t key[static NVFP4_KEY_BYTES], uint64_t number)
{
    struct nvfp4 *const matrix = shape(slot, rows, length);

    matrix->exponent = NVFP4_EXPONENT_MAX + 1;
    nvfp4_quantize_random(matrix, values, key, number);
    CHECK(guards_hold(slot));
    CHECK(nvfp4_valid(matrix));

    bool parts = exponent_holds(matrix, values);

    for (size_t group = 0; group < rows * length; group += NVFP4_GROUP) {
        part_begin(1);
        nvfp4_quantize_random_group(part_elements, part_scales, values + group, matrix->exponent,
                                    key, number, group / length, group % length);
        parts &= part_is(matrix, group / length, group % length, 1);
    }
    CHECK(parts);
    return matrix;
}

static struct nvfp4 *transposable_checked(struct slot *slot, size_t rows, size_t length,
                                          const float *values)
{
    struct nvfp4 *const matrix = shape(slot, rows, length);

    matrix->exponent = NVFP4_EXPONENT_MAX + 1;
    nvfp4_quantize_transposable(matrix, values);
    CHECK(guards_hold(slot));
    CHECK(nvfp4_transposable(matrix));

    // Each group of each 64 vectors by itself, from the floats of that
    // group alone.
    bool parts = exponent_holds(matrix, values);

    for (size_t row = 0; row < rows; row += NVFP4_GROUP) {
        for (size_t at = 0; at < length; at += NVFP4_GROUP) {
            for (size_t i = 0; i < NVFP4_GROUP; i++) {
                memcpy(part_floats + i * NVFP4_GROUP, values + (row + i) * length + at,
                       NVFP4_GROUP * sizeof *values);
            }
            part_begin(NVFP4_GROUP);
            nvfp4_quantize_square(part_elements, part_scales, part_floats, matrix->exponent);
            parts &= part_is(matrix, row, at, NVFP4_GROUP);
        }
    }
    CHECK(parts);
    return matrix;
}

// Whether two matrices are the same.
static bool same_matrix(const struct nvfp4 *a, const struct nvfp4 *b)
{
    return a->rows == b->rows && a->length == b->length && a->exponent == b->exponent &&
           memcmp(a->scales, b->scales, nvfp4_scales_bytes(a->rows, a->length)) == 0 &&
           memcmp(a->elements, b->elements, nvfp4_elements_bytes(a->rows, a->length)) == 0;
}

// The two products, with a check that they wrote what they were to and no
// more, and that the floats are those of the sums.
static void multiply_checked(int64_t *into, const struct nvfp4 *a, const struct nvfp4 *b)
{
    const size_t count = a->rows * b->rows;

    assert(count <= ROWS_MAX * ROWS_MAX);
    memset(into, UNWRITTEN, (count + GUARD) * sizeof *into);
    memset(product, UNWRITTEN, (count + GUARD) * sizeof *product);
    nvfp4_sums(into, a, b);
    nvfp4_product(product, a, b);
    CHECK(all_bytes((const uint8_t *)(into + count), GUARD * sizeof *into, UNWRITTEN));
    CHECK(all_bytes((const uint8_t *)(product + count), GUARD * sizeof *product, UNWRITTEN));

    bool same = true;
    for (size_t i = 0; i < count; i++) {
        same &= bits_of(product[i]) ==
                bits_of(nvfp4_float(into[i], a->exponent + b->exponent - 20));
    }
    CHECK(same);
}

// The bytes that the script draws its inputs from as well.
static void draw(size_t count, const char *label, uint8_t number)
{
    uint8_t input[64];
    const size_t len = strlen(label);

    assert(len < sizeof input && count <= sizeof stream);
    memcpy(input, label, len);
    input[len] = number;
    shake256(stream, count, input, len + 1);
}

// Floats as nvfp4_vectors.h describes them.
static void draw_floats(float *values, size_t count, uint8_t number, uint8_t low, uint8_t span,
                        uint8_t zeros)
{
    draw(5 * count, "ResonanceNet nvfp4 test floats", number);
    for (size_t i = 0; i < count; i++) {
        const uint32_t r = load32_le(stream + 5 * i);
        const uint32_t bits = (r & 0x807fffff) | (low + (r >> 23 & 255) % span) << 23;

        values[i] = float_of(stream[5 * i + 4] < zeros ? bits & 0x80000000 : bits);
    }
}

// A matrix as nvfp4_vectors.h describes it.
static struct nvfp4 *draw_matrix(struct slot *slot, uint8_t number, size_t rows, size_t length)
{
    struct nvfp4 *const matrix = shape(slot, rows, length);
    const size_t groups = rows * length / NVFP4_GROUP;

    draw(1 + 5 * groups + rows * length / 2, "ResonanceNet nvfp4 test matrix", number);
    matrix->exponent = NVFP4_EXPONENT_MIN +
                       stream[0] % (NVFP4_EXPONENT_MAX - NVFP4_EXPONENT_MIN + 1);
    for (size_t group = 0; group < groups; group++) {
        const uint8_t *const bytes = stream + 1 + 5 * group;
        const unsigned base = 1 + bytes[0] % 14u;

        for (size_t block = 0; block < 4; block++) {
            const unsigned byte = bytes[1 + block];
            unsigned scale = (base + (byte >> 7)) << 3 | (byte & 7);

            if (byte < 16) {
                scale = 0;
            } else if (base == 1 && byte < 48) {
                scale = byte & 7;
            } else if (scale > NVFP4_SCALE_MAX) {
                scale = NVFP4_SCALE_MAX;
            }
            slot->scales[4 * group + block] = (uint8_t)scale;
        }
    }
    memcpy(slot->elements, stream + 1 + 5 * groups, rows * length / 2);
    return matrix;
}

// A matrix in which every element has one code and the exponent is the
// largest. The scales are given in hex for a group or two, and are those
// of every group or of every two.
static struct nvfp4 *largest_matrix(struct slot *slot, size_t rows, size_t length, uint8_t code,
                                    const char *scales)
{
    struct nvfp4 *const matrix = shape(slot, rows, length);
    const size_t count = nvfp4_scales_bytes(rows, length);
    uint8_t given[2 * NVFP4_GROUP / NVFP4_BLOCK];
    const size_t len = unhex(given, sizeof given, scales);

    assert(len != 0 && count % len == 0);
    matrix->exponent = NVFP4_EXPONENT_MAX;
    memset(slot->elements, code | code << 4, nvfp4_elements_bytes(rows, length));
    for (size_t i = 0; i < count; i++) {
        slot->scales[i] = given[i % len];
    }
    return matrix;
}

// A scale as a multiple of 2^-9, the smallest scale, by its byte.
static uint32_t scale_units(unsigned byte)
{
    const unsigned exponent = byte >> 3;
    const unsigned mantissa = byte & 7;

    return exponent == 0 ? mantissa : (8 + mantissa) << (exponent - 1);
}

// The bits of the float integer * 2^exponent, for an integer that a float
// holds to its last bit.
static uint32_t number_bits(uint32_t integer, int exponent)
{
    assert(integer != 0 && integer < UINT32_C(1) << 24);
    return bits_of((float)integer) + ((uint32_t)exponent << 23);
}

static void check_digest(struct keccak *sponge, const char *hex)
{
    uint8_t digest[DIGEST_LEN];
    uint8_t expected[DIGEST_LEN];

    keccak_squeeze(sponge, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, hex) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// The digests that nvfp4_vectors.h gives: of bytes, of floats as four
// bytes each and of integers as eight, the lowest byte first.
static void check_bytes_digest(const uint8_t *bytes, size_t len, const char *hex)
{
    struct keccak sponge;

    shake256_init(&sponge);
    keccak_absorb(&sponge, bytes, len);
    check_digest(&sponge, hex);
}

static void check_floats_digest(const float *values, size_t count, const char *hex)
{
    struct keccak sponge;

    shake256_init(&sponge);
    for (size_t i = 0; i < count; i++) {
        uint8_t bytes[4];

        store32_le(bytes, bits_of(values[i]));
        keccak_absorb(&sponge, bytes, sizeof bytes);
    }
    check_digest(&sponge, hex);
}

static void check_sums_digest(const int64_t *values, size_t count, const char *hex)
{
    struct keccak sponge;

    shake256_init(&sponge);
    for (size_t i = 0; i < count; i++) {
        uint8_t bytes[8];

        store64_le(bytes, (uint64_t)values[i]);
        keccak_absorb(&sponge, bytes, sizeof bytes);
    }
    check_digest(&sponge, hex);
}

// Floats that lie on the lines of the rounding, and beyond the limits of
// the format: each case names what it is about.
static void test_made(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_made); c++) {
        const struct nvfp4_made *const made = &nvfp4_made[c];
        const size_t count = made->rows * made->length;
        uint8_t expected[1024];

        for (size_t i = 0; i < count; i++) {
            floats[i] = float_of(made->floats[i]);
        }
        const struct nvfp4 *const matrix =
            quantize_checked(&first, made->rows, made->length, floats);

        CHECK(matrix->exponent == made->exponent);
        CHECK(unhex(expected, sizeof expected, made->scales) == count / NVFP4_BLOCK);
        CHECK_BYTES(first.scales, expected, count / NVFP4_BLOCK);
        CHECK(unhex(expected, sizeof expected, made->elements) == count / 2);
        CHECK_BYTES(first.elements, expected, count / 2);
    }
}

// Whether the second slot holds the matrix of the first with every element
// that is not zero under the other sign.
static bool negated(void)
{
    const size_t elements = nvfp4_elements_bytes(first.matrix.rows, first.matrix.length);
    const size_t scales = nvfp4_scales_bytes(first.matrix.rows, first.matrix.length);
    bool same = first.matrix.exponent == second.matrix.exponent &&
                memcmp(first.scales, second.scales, scales) == 0;

    for (size_t i = 0; i < elements; i++) {
        const uint8_t byte = first.elements[i];
        const uint8_t low = byte & 7 ? (byte ^ 8) & 15 : byte & 15;
        const uint8_t high = byte >> 4 & 7 ? (byte >> 4) ^ 8 : byte >> 4;

        same &= second.elements[i] == (low | high << 4);
    }
    return same;
}

// Floats of every size by the thousand. The model gives the bytes; what a
// matrix has to do when its floats change sign or are doubled follows from
// the definition alone.
static void test_drawn(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_drawn); c++) {
        const struct nvfp4_drawn *const drawn = &nvfp4_drawn[c];
        const size_t count = drawn->rows * drawn->length;
        // Every second case has its floats at an address that is no
        // multiple of the size of a vector register.
        float *const values = floats + c % 2;

        draw_floats(values, count, drawn->number, drawn->low, drawn->span, drawn->zeros);
        const struct nvfp4 *const matrix =
            quantize_checked(&first, drawn->rows, drawn->length, values);

        CHECK(matrix->exponent == drawn->exponent);
        check_bytes_digest(first.scales, count / NVFP4_BLOCK, drawn->scales);
        check_bytes_digest(first.elements, count / 2, drawn->elements);

        // The other sign: the same matrix but for the signs of its
        // elements.
        for (size_t i = 0; i < count; i++) {
            values[i] = float_of(bits_of(values[i]) ^ 0x80000000);
        }
        quantize_checked(&second, drawn->rows, drawn->length, values);
        CHECK(negated());

        // Twice the floats: the same bytes under the next exponent, where
        // the exponent is not held by a limit and no float is too small
        // to double exactly.
        if (drawn->low == 0 || matrix->exponent == NVFP4_EXPONENT_MIN ||
            matrix->exponent >= NVFP4_EXPONENT_MAX - 1) {
            continue;
        }
        for (size_t i = 0; i < count; i++) {
            const uint32_t bits = bits_of(values[i]);

            values[i] = float_of((bits & 0x7fffffff) != 0 ? bits + 0x00800000 : bits);
        }
        quantize_checked(&second, drawn->rows, drawn->length, values);
        second.matrix.exponent--;
        CHECK(negated());
    }
}

// The floats that nvfp4_vectors.h describes as lying on the lines of the
// rounding. Each function writes one of the three matrices and returns the
// number of its floats.
typedef size_t sweep_function(float *values, int exponent);

// The group that gives a matrix its exponent.
static size_t sweep_begin(float *values, int exponent)
{
    memset(values, 0, NVFP4_GROUP * sizeof *values);
    values[0] = float_of(number_bits(6 * 448, exponent));
    return NVFP4_GROUP;
}

static size_t sweep_scales(float *values, int exponent)
{
    size_t count = sweep_begin(values, exponent);

    for (unsigned byte = 0; byte < NVFP4_SCALE_MAX; byte++) {
        // Six times the middle between two scales is three times their sum.
        const uint32_t middle =
            number_bits(3 * (scale_units(byte) + scale_units(byte + 1)), exponent - 9);

        memset(values + count, 0, NVFP4_GROUP * sizeof *values);
        for (uint32_t near = 0; near < 3; near++) {
            values[count + NVFP4_BLOCK * near] = float_of(middle + near - 1);
        }
        count += NVFP4_GROUP;
    }
    return count;
}

static size_t sweep_elements(float *values, int exponent)
{
    static const uint32_t quarters[] = {1, 3, 5, 7, 10, 14, 20};
    size_t count = sweep_begin(values, exponent);

    for (unsigned byte = 1; byte <= NVFP4_SCALE_MAX; byte++) {
        const uint32_t units = scale_units(byte);
        uint32_t others[NVFP4_GROUP - NVFP4_GROUP / NVFP4_BLOCK] = {0};
        size_t made = 0;

        for (size_t q = 0; q < COUNT(quarters); q++) {
            for (uint32_t near = 0; near < 3; near++) {
                // A quarter of the scale is its units times 2^-11.
                const uint32_t bits = number_bits(quarters[q] * units, exponent - 11) + near - 1;

                others[made++] = bits;
                others[made++] = bits | 0x80000000;
            }
        }
        for (size_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
            values[count++] = float_of(number_bits(6 * units, exponent - 9));
            for (size_t i = 0; i < NVFP4_BLOCK - 1; i++) {
                values[count++] = float_of(others[(NVFP4_BLOCK - 1) * block + i]);
            }
        }
    }
    return count;
}

static size_t sweep_groups(float *values, int exponent)
{
    size_t count = sweep_begin(values, exponent);
    size_t number = 0;

    for (unsigned high = 2; high < 16; high++) {
        for (unsigned byte = 1; byte < high << 3; byte++) {
            const size_t one = number % 4;
            const size_t other = (one + 1 + number / 4 % 3) % 4;
            float *const group = values + count;

            memset(group, 0, NVFP4_GROUP * sizeof *group);
            group[NVFP4_BLOCK * one] =
                float_of(number_bits(6 * scale_units(high << 3 | 5), exponent - 9));
            for (uint32_t k = 1; k <= NVFP4_BLOCK; k++) {
                // A sixteenth of six times a scale is six of its units
                // times 2^-13.
                const uint32_t bits = number_bits(6 * scale_units(byte) * k, exponent - 13);

                group[NVFP4_BLOCK * other + k % NVFP4_BLOCK] = float_of(bits | (k % 2) << 31);
            }
            count += NVFP4_GROUP;
            number++;
        }
    }
    return count;
}

// Floats on every line of the rounding, to either side of it and on it:
// between every two scales, between every two elements under every scale,
// and with scales that a group brings together.
static void test_swept(void)
{
    static sweep_function *const sweeps[] = {sweep_scales, sweep_elements, sweep_groups};

    static_assert(COUNT(sweeps) == COUNT(nvfp4_swept));
    for (int exponent = NVFP4_EXPONENT_MIN; exponent <= NVFP4_EXPONENT_MAX; exponent++) {
        for (size_t s = 0; s < COUNT(sweeps); s++) {
            const size_t count = sweeps[s](floats, exponent);
            const struct nvfp4 *const matrix = quantize_checked(&first, 1, count, floats);

            CHECK(matrix->exponent == exponent);
            check_bytes_digest(first.scales, count / NVFP4_BLOCK, nvfp4_swept[s].scales);
            check_bytes_digest(first.elements, count / 2, nvfp4_swept[s].elements);
        }
    }

    // The exponent of a matrix, at every exponent and beyond the limits.
    struct keccak sponge;

    shake256_init(&sponge);
    for (int exponent = NVFP4_EXPONENT_MIN - 3; exponent <= NVFP4_EXPONENT_MAX + 3; exponent++) {
        for (uint32_t near = 0; near < 3; near++) {
            memset(floats, 0, NVFP4_GROUP * sizeof *floats);
            floats[0] = float_of(number_bits(6 * 448, exponent) + near - 1);
            const struct nvfp4 *const matrix = quantize_checked(&first, 1, NVFP4_GROUP, floats);
            const uint8_t above = (uint8_t)(matrix->exponent - NVFP4_EXPONENT_MIN);

            keccak_absorb(&sponge, &above, 1);
            keccak_absorb(&sponge, first.scales, NVFP4_GROUP / NVFP4_BLOCK);
            keccak_absorb(&sponge, first.elements, NVFP4_GROUP / 2);
        }
    }
    check_digest(&sponge, nvfp4_swept_exponents);
}

// Random rounding of floats that were placed by hand: on the lines that the
// numbers r of their places draw and right above them, with an r that is
// zero, one and the largest there is, and beyond the limits of the format.
static void test_random_made(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_random_made); c++) {
        const struct nvfp4_random_made *const made = &nvfp4_random_made[c];
        const size_t count = made->rows * made->length;
        uint8_t key[NVFP4_KEY_BYTES];
        uint8_t expected[1024];

        CHECK(unhex(key, sizeof key, made->key) == sizeof key);
        for (size_t i = 0; i < count; i++) {
            floats[i] = float_of(made->floats[i]);
        }
        const struct nvfp4 *const matrix =
            random_checked(&first, made->rows, made->length, floats, key, made->number);

        CHECK(matrix->exponent == made->exponent);
        CHECK(unhex(expected, sizeof expected, made->scales) == count / NVFP4_BLOCK);
        CHECK_BYTES(first.scales, expected, count / NVFP4_BLOCK);
        CHECK(unhex(expected, sizeof expected, made->elements) == count / 2);
        CHECK_BYTES(first.elements, expected, count / 2);
    }
}

// Floats of every size under two keys and several numbers: the bytes of the
// model, and what follows from the definition alone.
static void test_random_drawn(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_random_drawn); c++) {
        const struct nvfp4_random_drawn *const drawn = &nvfp4_random_drawn[c];
        const size_t count = drawn->rows * drawn->length;
        float *const values = floats + c % 2;
        uint8_t key[NVFP4_KEY_BYTES];

        CHECK(unhex(key, sizeof key, drawn->key) == sizeof key);
        draw_floats(values, count, drawn->floats, drawn->low, drawn->span, drawn->zeros);
        const struct nvfp4 *const matrix =
            random_checked(&first, drawn->rows, drawn->length, values, key, drawn->number);

        CHECK(matrix->exponent == drawn->exponent);
        check_bytes_digest(first.scales, count / NVFP4_BLOCK, drawn->scales);
        check_bytes_digest(first.elements, count / 2, drawn->elements);

        // The other sign: the numbers r are those of the places, so the
        // matrix is the same but for the signs of its elements.
        for (size_t i = 0; i < count; i++) {
            values[i] = float_of(bits_of(values[i]) ^ 0x80000000);
        }
        random_checked(&second, drawn->rows, drawn->length, values, key, drawn->number);
        CHECK(negated());

        // Twice the floats: the same bytes under the next exponent, as for
        // the nearest matrix.
        if (drawn->low == 0 || matrix->exponent == NVFP4_EXPONENT_MIN ||
            matrix->exponent >= NVFP4_EXPONENT_MAX - 1) {
            continue;
        }
        for (size_t i = 0; i < count; i++) {
            const uint32_t bits = bits_of(values[i]);

            values[i] = float_of((bits & 0x7fffffff) != 0 ? bits + 0x00800000 : bits);
        }
        random_checked(&second, drawn->rows, drawn->length, values, key, drawn->number);
        second.matrix.exponent--;
        CHECK(negated());
    }

    // Every bit of the key and of the number counts: with one of them
    // turned over the elements are others, under the scales that the floats
    // have with any key. So do two vectors of the same floats differ.
    uint8_t key[NVFP4_KEY_BYTES];
    bool others = true;

    fill_pattern(key, sizeof key);
    draw_floats(floats, NVFP4_GROUP, 30, 124, 4, 0);
    memcpy(floats + NVFP4_GROUP, floats, NVFP4_GROUP * sizeof *floats);
    random_checked(&first, 1, NVFP4_GROUP, floats, key, 5);
    for (size_t bit = 0; bit < 8 * sizeof key + 64; bit++) {
        uint64_t number = 5;

        if (bit < 8 * sizeof key) {
            key[bit / 8] ^= (uint8_t)(1 << bit % 8);
        } else {
            number ^= UINT64_C(1) << (bit - 8 * sizeof key);
        }
        random_checked(&second, 1, NVFP4_GROUP, floats, key, number);
        others &= memcmp(first.scales, second.scales, NVFP4_GROUP / NVFP4_BLOCK) == 0 &&
                  memcmp(first.elements, second.elements, NVFP4_GROUP / 2) != 0;
        if (bit < 8 * sizeof key) {
            key[bit / 8] ^= (uint8_t)(1 << bit % 8);
        }
    }
    CHECK(others);
    random_checked(&second, 2, NVFP4_GROUP, floats, key, 5);
    CHECK(memcmp(first.elements, second.elements, NVFP4_GROUP / 2) == 0 &&
          memcmp(second.elements, second.elements + NVFP4_GROUP / 2, NVFP4_GROUP / 2) != 0 &&
          memcmp(second.scales, second.scales + NVFP4_GROUP / NVFP4_BLOCK,
                 NVFP4_GROUP / NVFP4_BLOCK) == 0);
}

// The key and the number of the swept floats, as nvfp4_vectors.h names
// them, and the numbers r that the elements of the first vector have under
// them: nvfp4.h says where in the key stream they lie.
static const uint8_t swept_key[NVFP4_KEY_BYTES] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
};
static const uint64_t swept_number = UINT64_C(0x0807060504030201);
static uint32_t swept_r[NVFP4_GROUP * (1 + NVFP4_SCALE_MAX)];

static void sweep_r(void)
{
    static uint8_t words[4 * COUNT(swept_r)];
    uint8_t nonce[CHACHAPOLY_NONCE_BYTES] = {0};

    store64_le(nonce, swept_number);
    memset(words, 0, sizeof words);
    chacha20(words, words, sizeof words, swept_key, nonce, 0);
    for (size_t i = 0; i < COUNT(swept_r); i++) {
        swept_r[i] = load32_le(words + 4 * i) >> 8;
    }
}

// The bits of the largest float that is at most integer * 2^exponent.
static uint32_t floor_bits(uint64_t integer, int exponent)
{
    if (integer == 0) {
        return 0;
    }
    const int width = (int)stdc_bit_width(integer);
    const int dropped = width > 24 ? width - 24 : 0;

    return number_bits((uint32_t)(integer >> dropped), exponent + dropped);
}

// The bits of a float at the line that r draws between the value `low` of
// an element and the next, under a scale of so many units: the largest
// float that is not beyond the line, and with `side` the float above it.
static uint32_t line_bits(uint32_t units, int exponent, size_t low, uint32_t r, uint32_t side)
{
    static const uint64_t quarters[] = {0, 2, 4, 6, 8, 12, 16, 24};
    // The line in quarters of the scale, as a multiple of 2^-24.
    const uint64_t line = (quarters[low] << 24) + (quarters[low + 1] - quarters[low]) * r;

    // A quarter of the scale is its units times 2^-11.
    return floor_bits(line * units, exponent - 11 - 24) + side;
}

static size_t sweep_random_scales(float *values, int exponent)
{
    size_t count = sweep_begin(values, exponent);

    for (unsigned byte = 1; byte <= NVFP4_SCALE_MAX; byte++) {
        const uint32_t line = number_bits(6 * scale_units(byte), exponent - 9);

        memset(values + count, 0, NVFP4_GROUP * sizeof *values);
        for (uint32_t near = 0; near < 3; near++) {
            // The float above six times the largest scale would be beyond
            // the exponent of the matrix.
            if (near != 2 || byte != NVFP4_SCALE_MAX) {
                values[count + NVFP4_BLOCK * near] = float_of(line + near - 1);
            }
        }
        count += NVFP4_GROUP;
    }
    return count;
}

static size_t sweep_random_elements(float *values, int exponent)
{
    size_t count = sweep_begin(values, exponent);

    for (unsigned byte = 1; byte <= NVFP4_SCALE_MAX; byte++) {
        const uint32_t units = scale_units(byte);

        for (size_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
            values[count + NVFP4_BLOCK * block] = float_of(number_bits(6 * units, exponent - 9));
        }
        for (size_t k = 0; k < NVFP4_GROUP - NVFP4_GROUP / NVFP4_BLOCK; k++) {
            const size_t place = count + NVFP4_BLOCK * (k / (NVFP4_BLOCK - 1)) + 1 +
                                 k % (NVFP4_BLOCK - 1);
            const uint32_t bits = line_bits(units, exponent, k % 28 / 4, swept_r[place],
                                            (uint32_t)(k % 4 / 2));

            values[place] = float_of(k < 56 ? bits | (uint32_t)(k % 2) << 31 : 0);
        }
        count += NVFP4_GROUP;
    }
    return count;
}

// Floats on the lines of random rounding, to either side of them and on
// them: at six times every scale, where the scale of a block turns, and
// under every scale at the lines that the numbers r of the places draw
// between the values of an element.
static void test_random_swept(void)
{
    static sweep_function *const sweeps[] = {sweep_random_scales, sweep_random_elements};

    static_assert(COUNT(sweeps) == COUNT(nvfp4_random_swept));
    sweep_r();
    for (int exponent = NVFP4_EXPONENT_MIN; exponent <= NVFP4_EXPONENT_MAX; exponent++) {
        for (size_t s = 0; s < COUNT(sweeps); s++) {
            const size_t count = sweeps[s](floats, exponent);
            const struct nvfp4 *const matrix =
                random_checked(&first, 1, count, floats, swept_key, swept_number);

            CHECK(count == COUNT(swept_r) && matrix->exponent == exponent);
            check_bytes_digest(first.scales, count / NVFP4_BLOCK, nvfp4_random_swept[s].scales);
            check_bytes_digest(first.elements, count / 2, nvfp4_random_swept[s].elements);
        }
    }
}

// What random rounding is for: over many numbers the mean of the values
// that an element takes comes to its float. A value is at most twice the
// scale from the next, so over 16384 numbers the mean of an element strays
// by a 128th of its scale in the usual case, and by a sixteenth it does
// not: the furthest of these is a 107th away.
static void test_random_mean(void)
{
    enum : size_t { ROUNDS = 16384, BLOCKS = NVFP4_GROUP / NVFP4_BLOCK };
    static float values[NVFP4_GROUP];
    double means[NVFP4_GROUP] = {0};
    uint8_t scales[BLOCKS];
    uint8_t key[NVFP4_KEY_BYTES];
    int exponent = 0;
    bool near = true;
    bool always = true;

    fill_pattern(key, sizeof key);
    draw_floats(floats, NVFP4_GROUP, 31, 120, 6, 8);
    for (uint64_t round = 0; round < ROUNDS; round++) {
        const struct nvfp4 *const matrix = shape(&first, 1, NVFP4_GROUP);

        nvfp4_quantize_random(&first.matrix, floats, key, round);
        nvfp4_values(values, matrix);
        for (size_t i = 0; i < NVFP4_GROUP; i++) {
            means[i] += (double)values[i];
        }
        // The scales and the exponent are those of the floats, whatever
        // the number.
        if (round == 0) {
            memcpy(scales, first.scales, sizeof scales);
            exponent = matrix->exponent;
        }
        always &= matrix->exponent == exponent &&
                  memcmp(scales, first.scales, sizeof scales) == 0;
    }
    for (size_t i = 0; i < NVFP4_GROUP; i++) {
        // The scale of the element as a float: its units times 2^-9.
        const uint32_t units = scale_units(scales[i / NVFP4_BLOCK]);
        const double scale =
            units == 0 ? 0.0 : (double)float_of(number_bits(units, exponent - 9));
        const double away = means[i] / (double)ROUNDS - (double)floats[i];

        near &= away <= scale / 16 && -away <= scale / 16;
    }
    CHECK(always);
    CHECK(near);
}

// Transposable matrices of floats that were placed by hand: a float that
// gives sixteen vectors their scale, middles in other vectors than the one
// that holds the largest float, and scales that are raised by those of
// other vectors.
static void test_transposable_made(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_transposable_made); c++) {
        const struct nvfp4_transposable_made *const made = &nvfp4_transposable_made[c];
        const size_t count = made->rows * made->length;

        memset(floats, 0, count * sizeof *floats);
        for (size_t p = 0; p < made->count; p++) {
            const struct nvfp4_placed *const placed = &made->places[p];

            floats[placed->row * made->length + placed->column] = float_of(placed->bits);
        }
        const struct nvfp4 *const matrix =
            transposable_checked(&first, made->rows, made->length, floats);

        CHECK(matrix->exponent == made->exponent);
        check_bytes_digest(first.scales, count / NVFP4_BLOCK, made->scales);
        check_bytes_digest(first.elements, count / 2, made->elements);
    }
}

// Drawn floats: the matrix and its transpose as the model has them, and
// what nvfp4.h says of the two.
static void test_transposable_drawn(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_transposable_drawn); c++) {
        const struct nvfp4_transposable_drawn *const drawn = &nvfp4_transposable_drawn[c];
        const size_t rows = drawn->rows;
        const size_t length = drawn->length;
        const size_t count = rows * length;
        float *const values = floats + c % 2;

        assert(count <= TURNED_MAX);
        draw_floats(values, count, drawn->number, drawn->low, drawn->span, drawn->zeros);
        const struct nvfp4 *const matrix = transposable_checked(&first, rows, length, values);

        CHECK(matrix->exponent == drawn->exponent);
        check_bytes_digest(first.scales, count / NVFP4_BLOCK, drawn->scales);
        check_bytes_digest(first.elements, count / 2, drawn->elements);

        // Its transpose, which is transposable in its turn.
        struct nvfp4 *const transpose = shape(&second, length, rows);

        transpose->exponent = NVFP4_EXPONENT_MAX + 1;
        nvfp4_transpose(transpose, matrix);
        CHECK(guards_hold(&second));
        CHECK(nvfp4_transposable(transpose) && transpose->exponent == matrix->exponent);
        check_bytes_digest(second.scales, count / NVFP4_BLOCK, drawn->transpose_scales);
        check_bytes_digest(second.elements, count / 2, drawn->transpose_elements);

        // The same values the other way round.
        bool same = true;

        nvfp4_values(values_of, matrix);
        nvfp4_values(values_across, transpose);
        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < length; j++) {
                same &= bits_of(values_of[i * length + j]) ==
                        bits_of(values_across[j * rows + i]);
            }
        }
        CHECK(same);

        // The transpose of the transpose is the matrix.
        struct nvfp4 *const back = shape(&third, rows, length);

        back->exponent = NVFP4_EXPONENT_MAX + 1;
        nvfp4_transpose(back, transpose);
        CHECK(guards_hold(&third) && same_matrix(back, matrix));

        // And the floats the other way round become the transpose.
        for (size_t i = 0; i < rows; i++) {
            for (size_t j = 0; j < length; j++) {
                values_across[j * rows + i] = values[i * length + j];
            }
        }
        CHECK(same_matrix(transposable_checked(&third, length, rows, values_across), transpose));
    }
}

// What is transposable and what is not.
static void test_transposable(void)
{
    enum : size_t { ROWS = 128, LENGTH = 192, BLOCKS = LENGTH / NVFP4_BLOCK };
    enum : size_t { SIXTEEN = NVFP4_BLOCK * (NVFP4_GROUP / NVFP4_BLOCK) };

    // Floats of four exponents next to each other and no zero among them:
    // every block gets a scale of the upper exponents.
    draw_floats(floats, ROWS * LENGTH, 41, 120, 4, 0);
    struct nvfp4 *const matrix = transposable_checked(&first, ROWS, LENGTH, floats);

    // The sizes: whole 64s of vectors, and no more of them than a vector of
    // the transpose may have elements. A matrix without vectors, and one
    // of vectors without elements, are transposable.
    matrix->rows = ROWS - 1;
    CHECK(!nvfp4_transposable(matrix));
    matrix->rows = ROWS - NVFP4_BLOCK;
    CHECK(!nvfp4_transposable(matrix));
    matrix->rows = ROWS - NVFP4_GROUP;
    CHECK(nvfp4_transposable(matrix));
    matrix->rows = 0;
    CHECK(nvfp4_transposable(matrix));
    matrix->length = 0;
    matrix->rows = NVFP4_LENGTH_MAX;
    CHECK(nvfp4_transposable(matrix));
    matrix->rows = NVFP4_LENGTH_MAX + NVFP4_GROUP;
    CHECK(nvfp4_valid(matrix) && !nvfp4_transposable(matrix));
    matrix->rows = ROWS;
    matrix->length = LENGTH;
    // A matrix that is not valid is not transposable.
    matrix->exponent = NVFP4_EXPONENT_MAX + 1;
    CHECK(!nvfp4_transposable(matrix));
    matrix->exponent = 0;
    CHECK(nvfp4_transposable(matrix));

    // Every vector has the scales of the first of its sixteen: another
    // scale of the same exponent at any place of any vector leaves the
    // matrix valid and not transposable.
    bool right = true;

    for (size_t row = 0; row < ROWS; row++) {
        for (size_t block = 0; block < BLOCKS; block++) {
            uint8_t *const scale = &first.scales[row * BLOCKS + block];
            const uint8_t kept = *scale;

            *scale = (kept ^ 1) > NVFP4_SCALE_MAX ? kept - 1 : kept ^ 1;
            right &= kept >> 3 != 0 && nvfp4_valid(matrix) && !nvfp4_transposable(matrix);
            *scale = kept;
        }
    }
    CHECK(right);
    CHECK(nvfp4_transposable(matrix));

    // The scales that the four sixteens of 64 vectors have for a block lie
    // as close together as those of a group. All scales of sixteen vectors
    // at once: one exponent above the others, two above, and zeros.
    struct nvfp4 *const made = shape(&second, NVFP4_GROUP, NVFP4_GROUP);

    made->exponent = 0;
    memset(second.elements, 0x21, nvfp4_elements_bytes(NVFP4_GROUP, NVFP4_GROUP));
    memset(second.scales, 0x40, nvfp4_scales_bytes(NVFP4_GROUP, NVFP4_GROUP));
    // What lies behind the matrix is not looked at: there are the scales
    // of 64 vectors that are not transposable.
    for (size_t i = 0; i < nvfp4_scales_bytes(NVFP4_GROUP, NVFP4_GROUP); i++) {
        second.scales[nvfp4_scales_bytes(NVFP4_GROUP, NVFP4_GROUP) + i] =
            (uint8_t)(8 * (1 + i / 4 % 15));
    }
    CHECK(nvfp4_transposable(made));
    for (size_t part = 0; part < NVFP4_GROUP / NVFP4_BLOCK; part++) {
        uint8_t *const sixteen = second.scales + part * SIXTEEN;

        memset(sixteen, 0x48, SIXTEEN);
        right &= nvfp4_transposable(made);
        memset(sixteen, 0x50, SIXTEEN);
        right &= nvfp4_valid(made) && !nvfp4_transposable(made);
        memset(sixteen, 0, SIXTEEN);
        right &= nvfp4_transposable(made);
        memset(sixteen, 0x40, SIXTEEN);
    }
    CHECK(right);

    // And for one block: its scale one exponent up in one sixteen and one
    // exponent down in another. The groups of every vector are as close
    // together as before; the four scales of the block are not.
    memset(second.scales, 0x48, nvfp4_scales_bytes(NVFP4_GROUP, NVFP4_GROUP));
    for (size_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        for (size_t pair = 0; pair < 12; pair++) {
            const size_t up = pair / 3;
            const size_t down = (up + 1 + pair % 3) % 4;

            for (size_t row = 0; row < NVFP4_BLOCK; row++) {
                second.scales[(NVFP4_BLOCK * up + row) * 4 + block] = 0x50;
            }
            right &= nvfp4_transposable(made);
            for (size_t row = 0; row < NVFP4_BLOCK; row++) {
                second.scales[(NVFP4_BLOCK * down + row) * 4 + block] = 0x40;
            }
            right &= nvfp4_valid(made) && !nvfp4_transposable(made);
            for (size_t row = 0; row < NVFP4_GROUP; row++) {
                second.scales[row * 4 + block] = 0x48;
            }
        }
    }
    CHECK(right);
    CHECK(nvfp4_transposable(made));
}

// The values of matrices of every kind of scale.
static void test_values(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_matrices); c++) {
        const struct nvfp4_matrix *const drawn = &nvfp4_matrices[c];
        const size_t count = drawn->rows * drawn->length;
        const struct nvfp4 *const matrix =
            draw_matrix(&first, drawn->number, drawn->rows, drawn->length);

        CHECK(nvfp4_valid(matrix));
        CHECK(matrix->exponent == drawn->exponent);
        memset(floats, UNWRITTEN, (count + GUARD) * sizeof *floats);
        nvfp4_values(floats, matrix);
        CHECK(all_bytes((const uint8_t *)(floats + count), GUARD * sizeof *floats, UNWRITTEN));
        check_floats_digest(floats, count, drawn->values);
    }
}

// The float of a sum: the cases of the model, and then what the processor
// makes of an integer, which rounds as nvfp4_float() is to.
static void test_float(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_rounded); c++) {
        const struct nvfp4_rounded *const rounded = &nvfp4_rounded[c];

        CHECK(bits_of(nvfp4_float(rounded->sum, rounded->exponent)) == rounded->bits);
    }

    // Sums of every width, each with every exponent in turn. The processor
    // converts the integer, and a multiplication by a power of two is
    // exact where the result is neither too large nor too small.
    enum : size_t { ROUNDED = 20000 };
    bool same = true;

    draw(9 * ROUNDED, "ResonanceNet nvfp4 test sums", 0);
    for (size_t i = 0; i < ROUNDED; i++) {
        const unsigned width = 1 + stream[9 * i] % 64u;
        const int64_t sum = (int64_t)(load64_le(stream + 9 * i + 1) >> (64 - width)) *
                            (i % 2 == 0 ? 1 : -1);
        const int exponent = -116 + (int)(i % 177);
        const float power = float_of((uint32_t)(exponent + 127) << 23);

        same &= bits_of(nvfp4_float(sum, exponent)) == bits_of((float)sum * power);
    }
    CHECK(same);
    // A sum of zero is the zero without a sign.
    CHECK(bits_of(nvfp4_float(0, 60)) == 0);
}

// Products of the drawn matrices: the sums and the floats of the model.
static void test_products(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_multiplied); c++) {
        const struct nvfp4_multiplied *const multiplied = &nvfp4_multiplied[c];
        const struct nvfp4_matrix *const left = &nvfp4_matrices[multiplied->a];
        const struct nvfp4_matrix *const right = &nvfp4_matrices[multiplied->b];
        const struct nvfp4 *const a =
            draw_matrix(&first, left->number, left->rows, left->length);
        const struct nvfp4 *const b =
            draw_matrix(&second, right->number, right->rows, right->length);
        const size_t count = a->rows * b->rows;

        multiply_checked(sums, a, b);
        check_sums_digest(sums, count, multiplied->sums);
        check_floats_digest(product, count, multiplied->product);

        // The other way round the same sums come in the other order.
        bool same = true;
        multiply_checked(sums_again, b, a);
        for (size_t i = 0; i < a->rows; i++) {
            for (size_t j = 0; j < b->rows; j++) {
                same &= sums[i * b->rows + j] == sums_again[j * a->rows + i];
            }
        }
        CHECK(same);
    }
}

// The largest sums that there are, of either sign, and the largest that
// scales of two exponents in a group give; blocks and groups without a
// scale, which add nothing whatever their elements are.
static void test_largest(void)
{
    for (size_t c = 0; c < COUNT(nvfp4_largest); c++) {
        const struct nvfp4_largest *const largest = &nvfp4_largest[c];
        const struct nvfp4 *const a = largest_matrix(&first, largest->a_rows, largest->length,
                                                     largest->a_code, largest->a_scales);
        const struct nvfp4 *const b = largest_matrix(&second, largest->b_rows, largest->length,
                                                     largest->b_code, largest->b_scales);
        bool same = true;

        CHECK(nvfp4_valid(a) && nvfp4_valid(b));
        multiply_checked(sums, a, b);
        for (size_t i = 0; i < a->rows * b->rows; i++) {
            same &= sums[i] == largest->sum && bits_of(product[i]) == largest->product;
        }
        CHECK(same);
    }
}

// A matrix whose arrays end where their memory ends, so that a build with
// the address sanitizer sees a read or a write behind them, and begin at
// an odd address, where code that asks for aligned memory fails.
struct exact {
    struct nvfp4 matrix;
};

static struct exact exact_copy(const struct nvfp4 *matrix)
{
    const size_t elements = nvfp4_elements_bytes(matrix->rows, matrix->length);
    const size_t scales = nvfp4_scales_bytes(matrix->rows, matrix->length);
    struct exact copy = {*matrix};
    uint8_t *const elements_memory = malloc(elements + 1);
    uint8_t *const scales_memory = malloc(scales + 1);

    assert(elements_memory != nullptr && scales_memory != nullptr);
    copy.matrix.elements = elements_memory + 1;
    copy.matrix.scales = scales_memory + 1;
    memcpy(copy.matrix.elements, matrix->elements, elements);
    memcpy(copy.matrix.scales, matrix->scales, scales);
    return copy;
}

static void exact_free(struct exact *copy)
{
    free(copy->matrix.elements - 1);
    free(copy->matrix.scales - 1);
}

// One vector of a matrix as a matrix.
static struct nvfp4 row_of(const struct nvfp4 *matrix, size_t row)
{
    return (struct nvfp4){
        .elements = matrix->elements + nvfp4_elements_bytes(row, matrix->length),
        .scales = matrix->scales + nvfp4_scales_bytes(row, matrix->length),
        .rows = 1,
        .length = matrix->length,
        .exponent = matrix->exponent,
    };
}

// The product of two drawn matrices of the given sizes: its sums are those
// of its vectors taken two at a time, and they are the sums of the portable
// code.
static void check_shape(uint8_t number, size_t a_rows, size_t b_rows, size_t length)
{
    const unsigned features = cpu_features();
    struct exact a = exact_copy(draw_matrix(&first, number, a_rows, length));
    struct exact b = exact_copy(draw_matrix(&first, (uint8_t)(number + 1), b_rows, length));
    bool same = true;

    multiply_checked(sums, &a.matrix, &b.matrix);
    for (size_t i = 0; i < a_rows; i++) {
        for (size_t j = 0; j < b_rows; j++) {
            const struct nvfp4 x = row_of(&a.matrix, i);
            const struct nvfp4 y = row_of(&b.matrix, j);
            int64_t sum;

            nvfp4_sums(&sum, &x, &y);
            same &= sum == sums[i * b_rows + j];
        }
    }
    CHECK(same);

    cpu_limit(0);
    multiply_checked(sums_again, &a.matrix, &b.matrix);
    cpu_limit(features);
    CHECK(memcmp(sums, sums_again, a_rows * b_rows * sizeof *sums) == 0);
    exact_free(&a);
    exact_free(&b);
}

// Numbers of vectors and lengths around the sizes that the code works in.
static void test_shapes(void)
{
    static const size_t rows[] = {1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 33, 40};
    static const size_t lengths[] = {64, 128, 192, 256, 448, 512, 576, 1024, 1088};
    // More vectors than a vector has elements, as the heads of attention
    // have them: vectors of one matrix, of the other, and the length.
    static const size_t many[][3] = {{300, 5, 64}, {5, 300, 64}, {270, 5, 192}, {4, 257, 128}};
    uint8_t number = 20;

    static_assert(20 + 2 * COUNT(lengths) * COUNT(rows) <= 256);
    for (size_t l = 0; l < COUNT(lengths); l++) {
        for (size_t r = 0; r < COUNT(rows); r++) {
            check_shape(number, rows[r], rows[(r + l + 3) % COUNT(rows)], lengths[l]);
            number += 2;
        }
    }
    // Their bytes are drawn as those of other matrices are, to these sizes.
    for (size_t m = 0; m < COUNT(many); m++) {
        check_shape((uint8_t)(2 * m), many[m][0], many[m][1], many[m][2]);
    }
}

// Whether a matrix is valid with two scales of the given exponents at two
// places of one of its groups and no other scale in that group. The group
// is left as it was.
static bool valid_with(struct slot *slot, size_t group, size_t one, unsigned low, size_t other,
                       unsigned high)
{
    uint8_t *const scales = slot->scales + group * (NVFP4_GROUP / NVFP4_BLOCK);
    uint8_t kept[NVFP4_GROUP / NVFP4_BLOCK];

    memcpy(kept, scales, sizeof kept);
    memset(scales, 0, sizeof kept);
    scales[one] = (uint8_t)(low << 3 | 1);
    scales[other] = (uint8_t)(high << 3 | 6);
    const bool valid = nvfp4_valid(&slot->matrix);

    memcpy(scales, kept, sizeof kept);
    return valid;
}

// A matrix that is valid, and then one thing wrong with it at a time. It
// has more groups than the vector code takes at a time, and some left over.
static void test_valid(void)
{
    enum : size_t { ROWS = 2, LENGTH = 1216, GROUPS = ROWS * LENGTH / NVFP4_GROUP };
    struct nvfp4 *const matrix = draw_matrix(&first, 13, ROWS, LENGTH);

    static_assert(GROUPS == 38);
    CHECK(nvfp4_valid(matrix));

    // The sizes and the exponent.
    matrix->length = LENGTH - 1;
    CHECK(!nvfp4_valid(matrix));
    matrix->length = LENGTH - NVFP4_BLOCK;
    CHECK(!nvfp4_valid(matrix));
    matrix->length = LENGTH;
    matrix->exponent = NVFP4_EXPONENT_MIN - 1;
    CHECK(!nvfp4_valid(matrix));
    matrix->exponent = NVFP4_EXPONENT_MAX + 1;
    CHECK(!nvfp4_valid(matrix));
    matrix->exponent = NVFP4_EXPONENT_MIN;
    CHECK(nvfp4_valid(matrix));
    matrix->exponent = NVFP4_EXPONENT_MAX;
    CHECK(nvfp4_valid(matrix));
    matrix->rows = 0;
    CHECK(nvfp4_valid(matrix));
    matrix->rows = ROWS;
    matrix->length = 0;
    CHECK(nvfp4_valid(matrix));
    matrix->length = LENGTH;

    // The longest vector is valid, one group more is not. Its scales are
    // all zero.
    struct nvfp4 *const longest = shape(&second, 1, NVFP4_LENGTH_MAX);
    memset(second.scales, 0, sizeof second.scales);
    CHECK(nvfp4_valid(longest));
    longest->length += NVFP4_GROUP;
    CHECK(!nvfp4_valid(longest));

    // Every byte that is not a scale, at every place of the matrix.
    bool refused = true;
    for (size_t at = 0; at < nvfp4_scales_bytes(ROWS, LENGTH); at++) {
        const uint8_t scale = first.scales[at];

        for (unsigned byte = NVFP4_SCALE_MAX + 1; byte < 256; byte++) {
            first.scales[at] = (uint8_t)byte;
            refused &= !nvfp4_valid(matrix);
        }
        first.scales[at] = scale;
    }
    CHECK(refused);
    CHECK(nvfp4_valid(matrix));

    // The scales of a group: any two exponents, at any two of its places,
    // the other two scales zero. They are valid if they are no more than
    // one apart, and an exponent of zero counts as one. In the first group,
    // in one in the middle and in the last.
    static const size_t groups[] = {0, 13, GROUPS - 1};
    bool right = true;

    for (size_t g = 0; g < COUNT(groups); g++) {
        for (unsigned low = 0; low < 16; low++) {
            for (unsigned high = 0; high < 16; high++) {
                const unsigned x = low == 0 ? 1 : low;
                const unsigned y = high == 0 ? 1 : high;

                for (size_t pair = 0; pair < 12; pair++) {
                    const size_t one = pair / 3;
                    const size_t other = (one + 1 + pair % 3) % 4;

                    right &= valid_with(&first, groups[g], one, low, other, high) ==
                             (x <= y + 1 && y <= x + 1);
                }
            }
        }
    }
    CHECK(right);

    // In every group: two exponents that are two apart, either of them at
    // any place, and two that are one apart.
    for (size_t group = 0; group < GROUPS; group++) {
        for (size_t one = 0; one < 4; one++) {
            const size_t other = (one + 1 + group % 3) % 4;

            right &= !valid_with(&first, group, one, 9, other, 11);
            right &= !valid_with(&first, group, one, 3, other, 1);
            right &= valid_with(&first, group, one, 10, other, 11);
            right &= valid_with(&first, group, one, 0, other, 2);
        }
    }
    CHECK(right);

    // A scale of zero has no exponent to compare: the lowest and the
    // highest exponent beside zeros, and a group of nothing else.
    for (size_t group = 0; group < GROUPS; group++) {
        uint8_t *const scales = first.scales + group * (NVFP4_GROUP / NVFP4_BLOCK);
        uint8_t kept[NVFP4_GROUP / NVFP4_BLOCK];

        memcpy(kept, scales, sizeof kept);
        memset(scales, 0, sizeof kept);
        right &= nvfp4_valid(matrix);
        scales[group % 4] = NVFP4_SCALE_MAX;
        right &= nvfp4_valid(matrix);
        scales[group % 4] = 1;
        right &= nvfp4_valid(matrix);
        memcpy(scales, kept, sizeof kept);
    }
    CHECK(right);
    CHECK(nvfp4_valid(matrix));

    // Two groups with the same thing wrong, a multiple of eight groups
    // apart, which is as many as the vector code takes at a time: what is
    // found in the one does not undo what was found in the other.
    for (size_t group = 0; group + 8 < GROUPS; group++) {
        for (size_t apart = 8; group + apart < GROUPS; apart += 8) {
            uint8_t *const one = first.scales + group * (NVFP4_GROUP / NVFP4_BLOCK);
            uint8_t *const other = one + apart * (NVFP4_GROUP / NVFP4_BLOCK);
            const size_t place = group % 4;
            uint8_t kept[2][NVFP4_GROUP / NVFP4_BLOCK];

            memcpy(kept[0], one, sizeof kept[0]);
            memcpy(kept[1], other, sizeof kept[1]);
            // A byte that is no scale: the first of them, and the last.
            one[place] = other[place] = NVFP4_SCALE_MAX + 1;
            right &= !nvfp4_valid(matrix);
            one[place] = other[place] = 0xff;
            right &= !nvfp4_valid(matrix);
            // Two exponents that are two apart.
            memset(one, 0, sizeof kept[0]);
            one[place] = 9 << 3 | 1;
            one[(place + 1 + group / 4 % 3) % 4] = 11 << 3 | 6;
            memcpy(other, one, sizeof kept[0]);
            right &= !nvfp4_valid(matrix);
            memcpy(one, kept[0], sizeof kept[0]);
            memcpy(other, kept[1], sizeof kept[1]);
        }
    }
    CHECK(right);
    CHECK(nvfp4_valid(matrix));
}

// The functions as calls that take one pointer: the two products of two
// matrices, the values of one, the matrix of the floats, and the float of
// a sum with an exponent.
static void run_sums(void *argument)
{
    const struct nvfp4 *const matrices = argument;

    nvfp4_sums(sums, &matrices[0], &matrices[1]);
}

static void run_product(void *argument)
{
    const struct nvfp4 *const matrices = argument;

    nvfp4_product(product, &matrices[0], &matrices[1]);
}

static void run_values(void *argument)
{
    nvfp4_values(floats, argument);
}

static void run_quantize(void *argument)
{
    nvfp4_quantize(argument, floats);
}

static void run_quantize_random(void *argument)
{
    static const uint8_t key[NVFP4_KEY_BYTES];

    nvfp4_quantize_random(argument, floats, key, 0);
}

static void run_quantize_transposable(void *argument)
{
    nvfp4_quantize_transposable(argument, floats);
}

// One part of a matrix under an exponent, and for the part that is
// rounded at random a vector and a place.
struct part_call {
    int exponent;
    size_t vector;
    size_t at;
};

static void run_group(void *argument)
{
    const struct part_call *const call = argument;

    nvfp4_quantize_group(part_elements, part_scales, floats, call->exponent);
}

static void run_random_group(void *argument)
{
    static const uint8_t key[NVFP4_KEY_BYTES];
    const struct part_call *const call = argument;

    nvfp4_quantize_random_group(part_elements, part_scales, floats, call->exponent, key, 0,
                                call->vector, call->at);
}

static void run_square(void *argument)
{
    const struct part_call *const call = argument;

    nvfp4_quantize_square(part_elements, part_scales, floats, call->exponent);
}

// The transpose of the first of two matrices into the second.
static void run_transpose(void *argument)
{
    struct nvfp4 *const matrices = argument;

    nvfp4_transpose(&matrices[1], &matrices[0]);
}

static void run_float(void *argument)
{
    const int *const exponent = argument;
    volatile float value = nvfp4_float(1, *exponent);

    (void)value;
}

// What the functions refuse: each of those calls ends in abort().
static void test_refused(void)
{
    struct nvfp4 matrices[2];

    matrices[0] = *draw_matrix(&first, 14, 2, 128);
    matrices[1] = *draw_matrix(&second, 15, 3, 128);
    CHECK(!check_aborts(run_sums, matrices));
    CHECK(!check_aborts(run_product, matrices));
    CHECK(!check_aborts(run_values, &matrices[0]));

    // Vectors of two lengths.
    matrices[1].length = 64;
    CHECK(check_aborts(run_sums, matrices));
    CHECK(check_aborts(run_product, matrices));
    matrices[1].length = 128;

    // A matrix that is not valid, on either side.
    for (size_t side = 0; side < 2; side++) {
        struct slot *const slot = side == 0 ? &first : &second;
        const uint8_t scale = slot->scales[5];

        slot->scales[5] = NVFP4_SCALE_MAX + 1;
        CHECK(check_aborts(run_sums, matrices));
        CHECK(check_aborts(run_product, matrices));
        CHECK(check_aborts(run_values, &matrices[side]));
        slot->scales[5] = scale;
        matrices[side].exponent = NVFP4_EXPONENT_MAX + 1;
        CHECK(check_aborts(run_sums, matrices));
        CHECK(check_aborts(run_values, &matrices[side]));
        matrices[side].exponent = 0;
    }
    CHECK(!check_aborts(run_sums, matrices));

    // Floats for a matrix of a length that no matrix has.
    memset(floats, 0, 2 * NVFP4_LENGTH_MAX * sizeof *floats);
    struct nvfp4 *const matrix = shape(&first, 1, 128);
    CHECK(!check_aborts(run_quantize, matrix));
    matrix->length = 96;
    CHECK(check_aborts(run_quantize, matrix));
    matrix->length = NVFP4_LENGTH_MAX;
    CHECK(!check_aborts(run_quantize, matrix));
    matrix->length = NVFP4_LENGTH_MAX + NVFP4_GROUP;
    CHECK(check_aborts(run_quantize, matrix));

    // The same for random rounding, which numbers the vectors in 32 bits:
    // a matrix of vectors without elements has as many as that, and no
    // more.
    matrix->length = 128;
    CHECK(!check_aborts(run_quantize_random, matrix));
    matrix->length = 96;
    CHECK(check_aborts(run_quantize_random, matrix));
    matrix->length = NVFP4_LENGTH_MAX;
    CHECK(!check_aborts(run_quantize_random, matrix));
    matrix->length = NVFP4_LENGTH_MAX + NVFP4_GROUP;
    CHECK(check_aborts(run_quantize_random, matrix));
    matrix->length = 0;
    matrix->rows = (size_t)1 << 32;
    CHECK(!check_aborts(run_quantize_random, matrix));
    matrix->rows = ((size_t)1 << 32) + 1;
    CHECK(check_aborts(run_quantize_random, matrix));

    // A transposable matrix has whole 64s of vectors, which are no more
    // than a vector has elements at most.
    matrix->rows = 64;
    matrix->length = 128;
    CHECK(!check_aborts(run_quantize_transposable, matrix));
    matrix->length = 96;
    CHECK(check_aborts(run_quantize_transposable, matrix));
    matrix->length = 128;
    matrix->rows = 63;
    CHECK(check_aborts(run_quantize_transposable, matrix));
    matrix->rows = 32;
    CHECK(check_aborts(run_quantize_transposable, matrix));
    matrix->rows = 0;
    matrix->length = NVFP4_LENGTH_MAX;
    CHECK(!check_aborts(run_quantize_transposable, matrix));
    matrix->length = NVFP4_LENGTH_MAX + NVFP4_GROUP;
    CHECK(check_aborts(run_quantize_transposable, matrix));
    matrix->length = 0;
    matrix->rows = NVFP4_LENGTH_MAX;
    CHECK(!check_aborts(run_quantize_transposable, matrix));
    matrix->rows = NVFP4_LENGTH_MAX + NVFP4_GROUP;
    CHECK(check_aborts(run_quantize_transposable, matrix));

    // The transpose of a matrix that is transposable, into a matrix of its
    // sizes the other way round.
    draw_floats(floats, 64 * 128, 32, 110, 30, 16);
    matrices[0] = *transposable_checked(&first, 64, 128, floats);
    matrices[1] = *shape(&second, 128, 64);
    CHECK(!check_aborts(run_transpose, matrices));
    matrices[1].rows = 64;
    CHECK(check_aborts(run_transpose, matrices));
    matrices[1].rows = 128;
    matrices[1].length = 128;
    CHECK(check_aborts(run_transpose, matrices));
    matrices[1].length = 64;
    first.scales[3] ^= 1;
    CHECK(nvfp4_valid(&matrices[0]) && check_aborts(run_transpose, matrices));
    first.scales[3] ^= 1;
    CHECK(!check_aborts(run_transpose, matrices));

    // A float for an exponent that no sum has.
    int exponent = -116;
    CHECK(!check_aborts(run_float, &exponent));
    exponent = 60;
    CHECK(!check_aborts(run_float, &exponent));
    exponent = -117;
    CHECK(check_aborts(run_float, &exponent));
    exponent = 61;
    CHECK(check_aborts(run_float, &exponent));

    // A part of a matrix under an exponent that no matrix has.
    static void (*const parts[])(void *) = {run_group, run_random_group, run_square};
    struct part_call call = {0};

    for (size_t i = 0; i < COUNT(parts); i++) {
        call.exponent = NVFP4_EXPONENT_MIN;
        CHECK(!check_aborts(parts[i], &call));
        call.exponent = NVFP4_EXPONENT_MAX;
        CHECK(!check_aborts(parts[i], &call));
        call.exponent = NVFP4_EXPONENT_MIN - 1;
        CHECK(check_aborts(parts[i], &call));
        call.exponent = NVFP4_EXPONENT_MAX + 1;
        CHECK(check_aborts(parts[i], &call));
    }
    // A group that is rounded at random: the last vector and the last
    // place that there are, and those beyond them.
    call = (struct part_call){.vector = UINT32_MAX, .at = NVFP4_LENGTH_MAX - NVFP4_GROUP};
    CHECK(!check_aborts(run_random_group, &call));
    call.at = NVFP4_LENGTH_MAX;
    CHECK(check_aborts(run_random_group, &call));
    call.at = NVFP4_GROUP / 2;
    CHECK(check_aborts(run_random_group, &call));
    call.at = NVFP4_GROUP + NVFP4_BLOCK;
    CHECK(check_aborts(run_random_group, &call));
    call.at = 0;
    call.vector = (size_t)(UINT64_C(1) << 32);
    CHECK(call.vector == 0 || check_aborts(run_random_group, &call));
}

// A product without vectors, or of vectors without elements, writes
// nothing or zeros.
static void test_empty(void)
{
    struct nvfp4 *const a = draw_matrix(&first, 16, 2, 64);
    struct nvfp4 *const b = draw_matrix(&second, 17, 3, 64);

    b->rows = 0;
    multiply_checked(sums, a, b);
    b->rows = 3;
    a->rows = 0;
    multiply_checked(sums, a, b);
    a->rows = 2;
    a->length = 0;
    b->length = 0;
    multiply_checked(sums, a, b);
    for (size_t i = 0; i < 6; i++) {
        CHECK(sums[i] == 0 && bits_of(product[i]) == 0);
    }

    // The matrix of no floats has the lowest exponent and nothing else,
    // whichever function makes it, and so has its transpose.
    static const uint8_t key[NVFP4_KEY_BYTES];

    for (size_t kind = 0; kind < 2; kind++) {
        const size_t rows = kind == 0 ? 0 : NVFP4_GROUP;
        const size_t length = kind == 0 ? NVFP4_GROUP : 0;

        CHECK(quantize_checked(&first, rows, length, floats)->exponent == NVFP4_EXPONENT_MIN);
        CHECK(random_checked(&first, rows, length, floats, key, 1)->exponent ==
              NVFP4_EXPONENT_MIN);
        CHECK(transposable_checked(&first, rows, length, floats)->exponent ==
              NVFP4_EXPONENT_MIN);
        struct nvfp4 *const transpose = shape(&second, length, rows);

        transpose->exponent = NVFP4_EXPONENT_MAX + 1;
        nvfp4_transpose(transpose, &first.matrix);
        CHECK(guards_hold(&second) && transpose->exponent == NVFP4_EXPONENT_MIN);
    }
}

// What a function reads and writes lies within the arrays that it is given.
// Here every array ends where the process has no memory, and then begins
// there: the floats, the two arrays of a matrix and of its transpose, the
// values, and the sums and the floats of a product. The vectors are of a
// length that the code takes four groups at a time and then one. Each
// function does there what it does in other memory.
static void test_fenced(void)
{
    enum : size_t { ROWS = 64, LENGTH = 320, FLOATS = ROWS * LENGTH, FEW = 16, SPANS = 8 };
    static const uint8_t key[NVFP4_KEY_BYTES] = {7};
    const size_t bytes[SPANS] = {
        FLOATS * sizeof(float),
        nvfp4_elements_bytes(ROWS, LENGTH),
        nvfp4_scales_bytes(ROWS, LENGTH),
        nvfp4_elements_bytes(LENGTH, ROWS),
        nvfp4_scales_bytes(LENGTH, ROWS),
        FLOATS * sizeof(float),
        ROWS * FEW * sizeof(int64_t),
        ROWS * FEW * sizeof(float),
    };

    static_assert((size_t)FLOATS <= TURNED_MAX && ROWS * FEW <= ROWS_MAX * ROWS_MAX);
    draw_floats(floats, FLOATS, 33, 110, 30, 16);
    for (size_t before = 0; before < 2; before++) {
        uint8_t *spans[SPANS];
        uint8_t *at[SPANS];
        size_t lens[SPANS];

        for (size_t i = 0; i < SPANS; i++) {
            spans[i] = check_fenced(bytes[i], &lens[i]);
            at[i] = before != 0 ? spans[i] : spans[i] + lens[i] - bytes[i];
        }
        float *const values = (float *)(void *)at[0];
        struct nvfp4 matrix = {at[1], at[2], ROWS, LENGTH, 0};
        struct nvfp4 transpose = {at[3], at[4], LENGTH, ROWS, 0};

        memcpy(values, floats, bytes[0]);
        nvfp4_quantize(&matrix, values);
        CHECK(nvfp4_valid(&matrix));
        CHECK(same_matrix(&matrix, quantize_checked(&first, ROWS, LENGTH, floats)));
        nvfp4_quantize_random(&matrix, values, key, 9);
        CHECK(same_matrix(&matrix, random_checked(&first, ROWS, LENGTH, floats, key, 9)));
        nvfp4_quantize_transposable(&matrix, values);
        CHECK(nvfp4_transposable(&matrix));
        CHECK(same_matrix(&matrix, transposable_checked(&first, ROWS, LENGTH, floats)));
        nvfp4_transpose(&transpose, &matrix);
        nvfp4_transpose(shape(&second, LENGTH, ROWS), &first.matrix);
        CHECK(same_matrix(&transpose, &second.matrix));

        // The vector that lies at the fence, by itself.
        const struct nvfp4 last = row_of(&matrix, before != 0 ? 0 : ROWS - 1);

        CHECK(nvfp4_valid(&last));
        nvfp4_values((float *)(void *)at[5], &matrix);
        nvfp4_values(values_of, &first.matrix);
        CHECK(memcmp(at[5], values_of, bytes[5]) == 0);

        // The matrix with its first vectors, and the other way round.
        struct nvfp4 few = matrix;
        struct nvfp4 few_first = first.matrix;

        few.rows = FEW;
        few_first.rows = FEW;
        nvfp4_sums((int64_t *)(void *)at[6], &matrix, &few);
        nvfp4_product((float *)(void *)at[7], &matrix, &few);
        multiply_checked(sums, &first.matrix, &few_first);
        CHECK(memcmp(at[6], sums, bytes[6]) == 0 && memcmp(at[7], product, bytes[7]) == 0);
        nvfp4_sums((int64_t *)(void *)at[6], &few, &matrix);
        multiply_checked(sums, &few_first, &first.matrix);
        CHECK(memcmp(at[6], sums, bytes[6]) == 0);
        for (size_t i = 0; i < SPANS; i++) {
            check_unfenced(spans[i], lens[i]);
        }
    }
}

#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)

// The stack that the functions take, which nvfp4.h puts below 32 KiB: with
// vectors enough for more than one tile on either side, and a length that
// the code takes in pieces and a rest. An unoptimized build is left out,
// and one with AddressSanitizer, which makes the frames larger.
static void test_stack(void)
{
    enum : size_t { MOST = 32 * 1024 };
    struct nvfp4 matrices[2];

    matrices[0] = *draw_matrix(&first, 18, 17, 1088);
    matrices[1] = *draw_matrix(&second, 19, 21, 1088);
    CHECK(check_stack(run_sums, matrices).len < MOST);
    CHECK(check_stack(run_product, matrices).len < MOST);
    CHECK(check_stack(run_values, &matrices[0]).len < MOST);
    draw_floats(floats, 64 * 1088, 9, 110, 30, 16);
    CHECK(check_stack(run_quantize, &matrices[0]).len < MOST);
    CHECK(check_stack(run_quantize_random, &matrices[0]).len < MOST);
    matrices[0] = *shape(&first, 64, 1088);
    CHECK(check_stack(run_quantize_transposable, &matrices[0]).len < MOST);
    matrices[1] = *shape(&second, 1088, 64);
    CHECK(check_stack(run_transpose, matrices).len < MOST);

    struct part_call call = {.vector = 3, .at = 1024};

    CHECK(check_stack(run_group, &call).len < MOST);
    CHECK(check_stack(run_random_group, &call).len < MOST);
    CHECK(check_stack(run_square, &call).len < MOST);
}

#endif

// On a card.

enum : size_t {
    // The most vectors that the two matrices of a product have where their
    // numbers are tried one after another: more than two blocks take on
    // either side, on either kind of card.
    CARD_ROWS_A = 129,
    CARD_ROWS_B = 129,
    // The longest of their vectors where there are that many: the floats
    // of such a matrix are drawn from five bytes each.
    CARD_LENGTH = 832,
    // The tiles of the product that has a tile for each place in one, and
    // the most sums of a product on a card, which are its sums.
    CARD_TILES_A = 32,
    CARD_TILES_B = 16,
    CARD_SUMS = 32 * CARD_TILES_A * 16 * CARD_TILES_B,
};

static_assert(5 * CARD_ROWS_A * CARD_LENGTH <= STREAM_MAX);
static_assert(CARD_ROWS_A * CARD_ROWS_B <= CARD_SUMS);

// What the processor computes, and what a card does: its results lie
// between numbers that hold UNWRITTEN in every byte, as many before them
// as GUARD says and at least as many after them.
static int64_t wide_sums[CARD_SUMS];
static float wide_product[CARD_SUMS];
static int64_t card_sums[GUARD + CARD_SUMS + GUARD];
static float card_floats[GUARD + CARD_SUMS + GUARD];

// Whether the bytes around `len` bytes that begin `before` bytes into an
// array of `all` bytes are as they were.
static bool around_holds(const void *array, size_t before, size_t len, size_t all)
{
    const uint8_t *const bytes = array;

    return all_bytes(bytes, before, UNWRITTEN) &&
           all_bytes(bytes + before + len, all - before - len, UNWRITTEN);
}

// The two products of two matrices on a card, set against those of the
// processor. A matrix is put on the card and fetched back as it was. The
// card writes its results into the middle of a piece of memory, and
// nothing beside them.
static void card_multiply_checked(struct card *card, const struct nvfp4 *a,
                                  const struct nvfp4 *b)
{
    const size_t count = a->rows * b->rows;
    const size_t sums_bytes = (GUARD + count + GUARD) * sizeof(int64_t);
    const size_t floats_bytes = (GUARD + count + GUARD) * sizeof(float);
    struct nvfp4_card on_a = {.rows = SIZE_MAX, .length = SIZE_MAX, .exponent = INT_MAX};
    struct nvfp4_card on_b = on_a;
    struct card_memory out = {0};

    assert(count <= CARD_SUMS);
    nvfp4_sums(wide_sums, a, b);
    nvfp4_product(wide_product, a, b);
    if (!card_allocate(card, &on_a.memory, nvfp4_card_bytes(a->rows, a->length)) ||
        !card_allocate(card, &on_b.memory, nvfp4_card_bytes(b->rows, b->length)) ||
        !card_allocate(card, &out, sums_bytes)) {
        CHECK(false);
        return;
    }
    CHECK(nvfp4_card_put(card, &on_a, a));
    CHECK(nvfp4_card_put(card, &on_b, b));
    CHECK(on_a.rows == a->rows && on_a.length == a->length && on_a.exponent == a->exponent);
    CHECK(on_b.rows == b->rows && on_b.length == b->length && on_b.exponent == b->exponent);

    struct nvfp4 *const back = shape(&third, a->rows, a->length);

    back->exponent = INT_MAX;
    CHECK(nvfp4_card_get(card, back, &on_a));
    CHECK(guards_hold(&third) && back->exponent == a->exponent);
    CHECK(memcmp(third.elements, a->elements, nvfp4_elements_bytes(a->rows, a->length)) == 0);
    CHECK(memcmp(third.scales, a->scales, nvfp4_scales_bytes(a->rows, a->length)) == 0);

    memset(card_sums, UNWRITTEN, sums_bytes);
    CHECK(card_write(card, out, card_sums, sums_bytes));
    CHECK(nvfp4_card_sums(card, card_part(out, GUARD * sizeof(int64_t), count * sizeof(int64_t)),
                          &on_a, &on_b));
    CHECK(card_read(card, card_sums, out, sums_bytes));
    CHECK(around_holds(card_sums, GUARD * sizeof(int64_t), count * sizeof(int64_t), sums_bytes));
    CHECK(memcmp(card_sums + GUARD, wide_sums, count * sizeof(int64_t)) == 0);

    memset(card_floats, UNWRITTEN, floats_bytes);
    CHECK(card_write(card, out, card_floats, floats_bytes));
    CHECK(nvfp4_card_product(card, card_part(out, GUARD * sizeof(float), count * sizeof(float)),
                             &on_a, &on_b));
    CHECK(card_read(card, card_floats, out, floats_bytes));
    CHECK(around_holds(card_floats, GUARD * sizeof(float), count * sizeof(float),
                       floats_bytes));
    CHECK(memcmp(card_floats + GUARD, wide_product, count * sizeof(float)) == 0);

    card_free(card, out);
    card_free(card, on_b.memory);
    card_free(card, on_a.memory);
    CHECK(card->failure == 0);
}

// The products of the model, whose digests are compared with what the card
// itself returned.
static void test_card_products(struct card *card)
{
    for (size_t c = 0; c < COUNT(nvfp4_multiplied); c++) {
        const struct nvfp4_multiplied *const multiplied = &nvfp4_multiplied[c];
        const struct nvfp4_matrix *const left = &nvfp4_matrices[multiplied->a];
        const struct nvfp4_matrix *const right = &nvfp4_matrices[multiplied->b];
        const struct nvfp4 *const a =
            draw_matrix(&first, left->number, left->rows, left->length);
        const struct nvfp4 *const b =
            draw_matrix(&second, right->number, right->rows, right->length);
        const size_t count = a->rows * b->rows;

        card_multiply_checked(card, a, b);
        check_sums_digest(card_sums + GUARD, count, multiplied->sums);
        check_floats_digest(card_floats + GUARD, count, multiplied->product);
    }
}

// The largest sums, which are also the longest that a card adds as floats,
// and the sums of nothing.
static void test_card_largest(struct card *card)
{
    for (size_t c = 0; c < COUNT(nvfp4_largest); c++) {
        const struct nvfp4_largest *const largest = &nvfp4_largest[c];
        const struct nvfp4 *const a = largest_matrix(&first, largest->a_rows, largest->length,
                                                     largest->a_code, largest->a_scales);
        const struct nvfp4 *const b = largest_matrix(&second, largest->b_rows, largest->length,
                                                     largest->b_code, largest->b_scales);
        bool same = true;

        card_multiply_checked(card, a, b);
        for (size_t i = 0; i < a->rows * b->rows; i++) {
            same &= card_sums[GUARD + i] == largest->sum &&
                    bits_of(card_floats[GUARD + i]) == largest->product;
        }
        CHECK(same);
    }
}

// A vector whose sum with another like it leaves the floats of a card: a
// group under the largest scale, and one under a small scale.
static void set_wide(struct slot *slot, size_t row)
{
    static const uint8_t scales[] = {0x7e, 0x7e, 0x7e, 0x7e, 0x09, 0x09, 0x09, 0x09};
    const size_t length = slot->matrix.length;

    assert(length == NVFP4_BLOCK * sizeof scales);
    memset(slot->elements + nvfp4_elements_bytes(row, length), 0x77, length / 2);
    memcpy(slot->scales + nvfp4_scales_bytes(row, length), scales, sizeof scales);
}

// One sum in a warp that is not exact as a float, and zeros beside it. The
// product has a tile for each place of that sum in a tile, so each thread
// of a warp is once the only one whose sums need the integers, with each
// of its sixteen pairs.
static void test_card_single(struct card *card)
{
    enum : size_t { A_ROWS = 32 * CARD_TILES_A, B_ROWS = 16 * CARD_TILES_B, LENGTH = 128 };
    // 64 products of 12 * 14 with itself, 28 places up, and 64 of 12 * 9
    // with itself.
    const int64_t wide = INT64_C(484884628595712);
    struct nvfp4 *const a = shape(&first, A_ROWS, LENGTH);
    struct nvfp4 *const b = shape(&second, B_ROWS, LENGTH);
    bool same = true;

    static_assert(64 * (12 * 14 * 12 * 14) * (INT64_C(1) << 28) + 64 * (12 * 9 * 12 * 9) ==
                  INT64_C(484884628595712));
    memset(first.elements, 0, nvfp4_elements_bytes(A_ROWS, LENGTH));
    memset(first.scales, 0, nvfp4_scales_bytes(A_ROWS, LENGTH));
    memset(second.elements, 0, nvfp4_elements_bytes(B_ROWS, LENGTH));
    memset(second.scales, 0, nvfp4_scales_bytes(B_ROWS, LENGTH));
    for (size_t tile = 0; tile < CARD_TILES_A; tile++) {
        set_wide(&first, 32 * tile + tile);
    }
    for (size_t tile = 0; tile < CARD_TILES_B; tile++) {
        set_wide(&second, 16 * tile + tile);
    }
    card_multiply_checked(card, a, b);
    for (size_t row = 0; row < A_ROWS; row++) {
        for (size_t column = 0; column < B_ROWS; column++) {
            const bool both = row % 32 == row / 32 && column % 16 == column / 16;

            same &= card_sums[GUARD + row * B_ROWS + column] == (both ? wide : 0);
        }
    }
    CHECK(same);
}

// Makes `code` the first element of a block of a vector, under a scale.
// The other elements of the block stay as they are: zeros here.
static void set_first(struct slot *slot, size_t row, size_t block, uint8_t code, uint8_t scale)
{
    const size_t length = slot->matrix.length;

    slot->elements[nvfp4_elements_bytes(row, length) + block * (NVFP4_BLOCK / 2)] = code;
    slot->scales[nvfp4_scales_bytes(row, length) + block] = scale;
}

// The vector of the 32 and the vector of the sixteen of a warp whose sum
// is pair `pair` of a thread. A thread has the two words `quarter` of the
// vectors `vector` of each eight, and sixteen pairs: by the half of the 32,
// by the half of the sixteen, and by the four results of an instruction.
static size_t pair_row(size_t vector, size_t pair)
{
    return vector + 16 * (pair / 8) + 8 * (pair % 4 / 2);
}

static size_t pair_column(size_t quarter, size_t pair)
{
    return 2 * quarter + 8 * (pair / 4 % 2) + pair % 2;
}

// What happens to a pair of a thread in test_card_pairs.
enum : size_t {
    // It gets a sum below the last place of its float, and is the only
    // pair of its warp whose sum is not exact.
    PAIR_ALONE,
    // The same, to that pair of every thread of the warp at a time.
    PAIR_EVERY,
    // The same after a sum of one last place, added or taken away, by
    // which its float is the only one of the warp that is not as the
    // others are.
    PAIR_ABOVE,
    PAIR_BELOW,
    // It gets a sum of one last place, and the three other pairs of its
    // instruction in its thread get the small one.
    PAIR_BESIDE,
    PAIR_KINDS,
};

// The sixteen pairs of a thread are told apart, and so are the threads of
// a warp. After the first group every pair of a product holds the same
// float. Then a pair gets a sum below the last place of that float, which
// sends its warp to the integers. A program that took the float or the
// result of another pair for this pair's would send the warp as well on
// nearly any numbers, and return the same sums. On these it would not:
//
// - The pair is alone. Its sum rounded down is the float as it was, and
//   so is the sum of any other pair rounded up.
// - Every thread of the warp has that pair at a time: a comparison that
//   is turned around finds no thread whose sum is exact.
// - The float of the pair is one last place below every other, or above.
//   With another float in place of its own in one of its two sums, the
//   two come out the same.
// - The pair gets one last place, which its float takes, and the three
//   other pairs of its instruction get the small sum. With the result of
//   that pair in place of their own, their sums are exact.
static void test_card_pairs(struct card *card)
{
    enum : size_t {
        TILES = 8,
        A_ROWS = 32 * TILES,
        B_ROWS = 16 * TILES,
        LENGTH = 3 * NVFP4_GROUP,
        PAIRS = 16,
        CASES = PAIR_KINDS * PAIRS,
    };
    // Elements: a half, four, and six twice in a byte. Scales: two of
    // mantissa 8 whose product is thirteen places up.
    enum : uint8_t { HALF = 1, FOUR = 6, MINUS = 8, SIXES = 0x77, ROW = 0x40, COLUMN = 0x38 };
    // The sum of the first group: 64 products of 12 * 14 with itself, 28
    // places up. Its float has 2^25 for its last place, which is a product
    // of 8 * 8 with itself, and the sum that does not fit is one of 1 * 8
    // with itself.
    const int64_t whole = INT64_C(441) << 40;
    const int64_t place = INT64_C(1) << 25;
    const int64_t small = INT64_C(1) << 19;
    // What the pair comes to, and how many sums of its warp are not the
    // whole and how many are the whole and the small sum.
    const int64_t pair_sums[PAIR_KINDS] = {
        [PAIR_ALONE] = whole + small,          [PAIR_EVERY] = whole + small,
        [PAIR_ABOVE] = whole + place + small,  [PAIR_BELOW] = whole - place + small,
        [PAIR_BESIDE] = whole + place,
    };
    static const size_t changed[PAIR_KINDS] = {
        [PAIR_ALONE] = 1, [PAIR_EVERY] = 32, [PAIR_ABOVE] = 1, [PAIR_BELOW] = 1, [PAIR_BESIDE] = 4,
    };
    static const size_t smalls[PAIR_KINDS] = {
        [PAIR_ALONE] = 1, [PAIR_EVERY] = 32, [PAIR_ABOVE] = 0, [PAIR_BELOW] = 0, [PAIR_BESIDE] = 3,
    };

    static_assert(64 * (12 * 14 * 12 * 14) * (INT64_C(1) << 28) == INT64_C(441) << 40);
    static_assert((INT64_C(441) << 40) >> 48 == 1 && 48 - 23 == 25);
    static_assert(((8 * 8) * (8 * 8)) << 13 == 1 << 25 && ((1 * 8) * (1 * 8)) << 13 == 1 << 19);
    static_assert(CASES % TILES == 0);

    // A product has a case in each tile of the first matrix, with another
    // tile of the second from product to product, so that every warp of a
    // block comes to them. The small sum comes with the second group, and
    // where a last place comes before it, with the third.
    for (size_t done = 0; done < CASES; done += TILES) {
        struct nvfp4 *const a = shape(&first, A_ROWS, LENGTH);
        struct nvfp4 *const b = shape(&second, B_ROWS, LENGTH);
        bool same = true;

        memset(first.elements, 0, nvfp4_elements_bytes(A_ROWS, LENGTH));
        memset(first.scales, 0, nvfp4_scales_bytes(A_ROWS, LENGTH));
        memset(second.elements, 0, nvfp4_elements_bytes(B_ROWS, LENGTH));
        memset(second.scales, 0, nvfp4_scales_bytes(B_ROWS, LENGTH));
        for (size_t row = 0; row < A_ROWS; row++) {
            memset(first.elements + nvfp4_elements_bytes(row, LENGTH), SIXES, NVFP4_GROUP / 2);
            memset(first.scales + nvfp4_scales_bytes(row, LENGTH), NVFP4_SCALE_MAX, 4);
        }
        for (size_t row = 0; row < B_ROWS; row++) {
            memset(second.elements + nvfp4_elements_bytes(row, LENGTH), SIXES, NVFP4_GROUP / 2);
            memset(second.scales + nvfp4_scales_bytes(row, LENGTH), NVFP4_SCALE_MAX, 4);
        }
        for (size_t tile = 0; tile < TILES; tile++) {
            const size_t kind = (done + tile) / PAIRS;
            const size_t pair = (done + tile) % PAIRS;
            const size_t rows = 32 * tile;
            const size_t columns = 16 * ((tile + done / TILES) % TILES);
            const size_t vector = (done + tile) % 8;
            const size_t quarter = (done + tile) / 8 % 4;
            const size_t row = rows + pair_row(vector, pair);
            const size_t column = columns + pair_column(quarter, pair);

            switch (kind) {
            case PAIR_ALONE:
                set_first(&first, row, 4, HALF, ROW);
                set_first(&second, column, 4, HALF, COLUMN);
                break;
            case PAIR_EVERY:
                for (size_t thread = 0; thread < 32; thread++) {
                    set_first(&first, rows + pair_row(thread / 4, pair), 4, HALF, ROW);
                    set_first(&second, columns + pair_column(thread % 4, pair), 4, HALF, COLUMN);
                }
                break;
            case PAIR_ABOVE:
            case PAIR_BELOW:
                set_first(&first, row, 4, FOUR, ROW);
                set_first(&second, column, 4, kind == PAIR_BELOW ? FOUR | MINUS : FOUR, COLUMN);
                set_first(&first, row, 8, HALF, ROW);
                set_first(&second, column, 8, HALF, COLUMN);
                break;
            default: {
                // Three blocks: the small sum of both vectors of the
                // eight with the other of the two, that of the other of
                // the eight with this one of the two, and the last place.
                const size_t other_row = rows + pair_row(vector, pair ^ 2);
                const size_t other_column = columns + pair_column(quarter, pair ^ 1);

                set_first(&first, row, 4, HALF, ROW);
                set_first(&first, other_row, 4, HALF, ROW);
                set_first(&second, other_column, 4, HALF, COLUMN);
                set_first(&first, other_row, 5, HALF, ROW);
                set_first(&second, column, 5, HALF, COLUMN);
                set_first(&first, row, 6, FOUR, ROW);
                set_first(&second, column, 6, FOUR, COLUMN);
                break;
            }
            }
        }
        card_multiply_checked(card, a, b);

        // The cases are what they were meant to be.
        for (size_t tile = 0; tile < TILES; tile++) {
            const size_t kind = (done + tile) / PAIRS;
            const size_t pair = (done + tile) % PAIRS;
            const size_t rows = 32 * tile;
            const size_t columns = 16 * ((tile + done / TILES) % TILES);
            const int64_t *const sums_of = wide_sums + rows * B_ROWS + columns;
            size_t not_whole = 0;
            size_t with_small = 0;

            for (size_t row = 0; row < 32; row++) {
                for (size_t column = 0; column < 16; column++) {
                    not_whole += sums_of[row * B_ROWS + column] != whole;
                    with_small += sums_of[row * B_ROWS + column] == whole + small;
                }
            }
            same &= not_whole == changed[kind] && with_small == smalls[kind];
            same &= sums_of[pair_row((done + tile) % 8, pair) * B_ROWS +
                            pair_column((done + tile) / 8 % 4, pair)] == pair_sums[kind];
        }
        CHECK(same);
    }
}

// Numbers of vectors around those that a warp and a block take of either
// matrix, on either kind of card, with vectors of a few lengths. A block
// takes 64 vectors of the first matrix, and of the second 32 on a card of
// the PTX kind and 64 on one of the other. Each pair of numbers comes with
// two kinds of matrices: drawn ones, whose scales are of every size, so
// that their sums leave the floats of the card again and again, and
// floats of nearly one size, whose sums stay there.
static void test_card_shapes(struct card *card)
{
    static const size_t a_rows[] = {1, 31, 32, 33, 63, 64, 65, 97, CARD_ROWS_A};
    static const size_t b_rows[] = {1, 15, 16, 17, 31, 32, 33, 49, 63, 64, 65, CARD_ROWS_B};
    static const size_t lengths[] = {64, 128, 448, CARD_LENGTH};

    static_assert(2 * COUNT(a_rows) * COUNT(b_rows) <= 256);
    for (size_t i = 0; i < COUNT(a_rows); i++) {
        for (size_t j = 0; j < COUNT(b_rows); j++) {
            const size_t length = lengths[(i + j) % COUNT(lengths)];
            const uint8_t number = (uint8_t)(2 * (i * COUNT(b_rows) + j));

            card_multiply_checked(card, draw_matrix(&first, number, a_rows[i], length),
                                  draw_matrix(&second, number + 1, b_rows[j], length));

            draw_floats(floats, a_rows[i] * length, number, 120, 3, 8);
            const struct nvfp4 *const a = quantize_checked(&first, a_rows[i], length, floats);

            draw_floats(floats, b_rows[j] * length, number + 1, 120, 3, 8);
            card_multiply_checked(card, a, quantize_checked(&second, b_rows[j], length, floats));
        }
    }
}

// The exponents of the two matrices at their limits, between which every
// product is a float.
static void test_card_exponents(struct card *card)
{
    static const int exponents[][2] = {{NVFP4_EXPONENT_MIN, NVFP4_EXPONENT_MIN},
                                       {NVFP4_EXPONENT_MAX, NVFP4_EXPONENT_MAX},
                                       {NVFP4_EXPONENT_MIN, NVFP4_EXPONENT_MAX}};
    struct nvfp4 *const a = draw_matrix(&first, 21, 5, 192);
    struct nvfp4 *const b = draw_matrix(&second, 22, 3, 192);

    for (size_t c = 0; c < COUNT(exponents); c++) {
        a->exponent = exponents[c][0];
        b->exponent = exponents[c][1];
        card_multiply_checked(card, a, b);
    }
}

// A product without vectors writes nothing, and one of vectors without
// elements writes zeros, as on the processor.
static void test_card_empty(struct card *card)
{
    struct nvfp4 *const a = draw_matrix(&first, 16, 2, 64);
    struct nvfp4 *const b = draw_matrix(&second, 17, 3, 64);

    b->rows = 0;
    card_multiply_checked(card, a, b);
    b->rows = 3;
    a->rows = 0;
    card_multiply_checked(card, a, b);
    a->rows = 2;
    a->length = 0;
    b->length = 0;
    card_multiply_checked(card, a, b);
    for (size_t i = 0; i < 6; i++) {
        CHECK(card_sums[GUARD + i] == 0 && bits_of(card_floats[GUARD + i]) == 0);
    }
}

// A matrix of `times` times the vectors of another, one after the other.
// Null without memory for it.
static struct nvfp4 *repeated(struct nvfp4 *to, const struct nvfp4 *of, size_t times)
{
    const size_t elements = nvfp4_elements_bytes(of->rows, of->length);
    const size_t scales = nvfp4_scales_bytes(of->rows, of->length);

    *to = (struct nvfp4){malloc(times * elements), malloc(times * scales), times * of->rows,
                         of->length, of->exponent};
    if (to->elements == nullptr || to->scales == nullptr) {
        return nullptr;
    }
    for (size_t i = 0; i < times; i++) {
        memcpy(to->elements + i * elements, of->elements, elements);
        memcpy(to->scales + i * scales, of->scales, scales);
    }
    return to;
}

// Products of more than 4 GiB: the sums and the floats that lie that far
// after the first are the processor's as well, and so are the first, which
// a card that counted the place of a result in 32 bits would write over.
// Only a card that gives a piece that large shows it. The matrices are the
// vectors of two small ones, over and over, so that every result is one of
// the small product: of the large ones the first vectors are read back,
// those around the place 4 GiB after the first result, and the last.
static void test_card_far(struct card *card)
{
    enum : size_t {
        SMALL_A = 128,
        SMALL_B = 96,
        TIMES_A = 256,
        // The vectors of the second matrix where the results are sums, of
        // eight bytes, and where they are floats, of four.
        TIMES_B = 171,
        TIMES_B_FLOATS = 342,
        LENGTH = 64,
        // The vectors of the first matrix that are read back: so many from
        // each of the three places, and the first of those in the middle.
        READ = 3,
        MIDDLE = 32703,
    };
    static const size_t from[3] = {0, MIDDLE, SMALL_A * TIMES_A - READ};
    const struct nvfp4 *const small_a = draw_matrix(&first, 18, SMALL_A, LENGTH);
    const struct nvfp4 *const small_b = draw_matrix(&second, 19, SMALL_B, LENGTH);
    const size_t bytes = SMALL_A * TIMES_A * SMALL_B * TIMES_B * sizeof(int64_t);
    const size_t part = READ * SMALL_B * TIMES_B * sizeof(int64_t);
    struct nvfp4 large_a;
    struct nvfp4 large_b;
    struct nvfp4 large_floats;
    struct nvfp4_card on_a = {0};
    struct nvfp4_card on_b = {0};
    struct nvfp4_card on_floats = {0};
    struct card_memory out;
    uint8_t *const read = malloc(part);
    bool same = true;

    static_assert(SMALL_B * TIMES_B_FLOATS * sizeof(float) == SMALL_B * TIMES_B * sizeof(int64_t));
    static_assert(SMALL_A * SMALL_B <= CARD_SUMS);
    // The place 4 GiB after the first result lies in the second of the
    // vectors that are read from the middle.
    static_assert((MIDDLE + 1) * SMALL_B * TIMES_B * sizeof(int64_t) < UINT64_C(1) << 32 &&
                  (MIDDLE + 2) * SMALL_B * TIMES_B * sizeof(int64_t) > UINT64_C(1) << 32);
    if (read == nullptr || repeated(&large_a, small_a, TIMES_A) == nullptr ||
        repeated(&large_b, small_b, TIMES_B) == nullptr ||
        repeated(&large_floats, small_b, TIMES_B_FLOATS) == nullptr) {
        CHECK(false);
        return;
    }
    if (!card_allocate(card, &out, bytes)) {
        CHECK(card->failure == 0);
        printf("skip the products beyond 4 GiB on %s: it has no piece that large\n",
               card->name);
    } else if (!card_allocate(card, &on_a.memory, nvfp4_card_bytes(large_a.rows, LENGTH)) ||
               !card_allocate(card, &on_b.memory, nvfp4_card_bytes(large_b.rows, LENGTH)) ||
               !card_allocate(card, &on_floats.memory,
                              nvfp4_card_bytes(large_floats.rows, LENGTH))) {
        CHECK(false);
    } else {
        nvfp4_sums(wide_sums, small_a, small_b);
        nvfp4_product(wide_product, small_a, small_b);
        CHECK(nvfp4_card_put(card, &on_a, &large_a) && nvfp4_card_put(card, &on_b, &large_b) &&
              nvfp4_card_put(card, &on_floats, &large_floats));
        for (size_t which = 0; which < 2; which++) {
            const size_t columns = which != 0 ? large_floats.rows : large_b.rows;
            const size_t each = which != 0 ? sizeof(float) : sizeof(int64_t);

            // What the card is to write over.
            memset(read, UNWRITTEN, part);
            for (size_t p = 0; p < 3; p++) {
                CHECK(card_write(card, card_part(out, from[p] * columns * each, part), read,
                                 part));
            }
            CHECK(which != 0 ? nvfp4_card_product(card, out, &on_a, &on_floats)
                              : nvfp4_card_sums(card, out, &on_a, &on_b));
            for (size_t p = 0; p < 3; p++) {
                CHECK(card_read(card, read, card_part(out, from[p] * columns * each, part),
                                part));
                for (size_t i = 0; i < READ * columns; i++) {
                    const size_t small = (from[p] + i / columns) % SMALL_A * SMALL_B +
                                         i % columns % SMALL_B;

                    same &= which != 0
                                ? memcmp(read + i * each, &wide_product[small], each) == 0
                                : memcmp(read + i * each, &wide_sums[small], each) == 0;
                }
            }
        }
        CHECK(same);
    }
    card_free(card, on_floats.memory);
    card_free(card, on_b.memory);
    card_free(card, on_a.memory);
    card_free(card, out);
    CHECK(card->failure == 0);
    free(large_floats.elements);
    free(large_floats.scales);
    free(large_b.elements);
    free(large_b.scales);
    free(large_a.elements);
    free(large_a.scales);
    free(read);
}

// A product reads nothing but its two matrices and writes nothing but its
// results. No result tells whether it does, and a card need not fail over
// a read behind a piece (card.h). But where the memory of the card is
// memory of this process, a program that touches memory that the process
// may not touch ends it. So there the two matrices and the results lie in
// memory of the tests, between pages that may not be touched: up against
// those behind them, and then against those before them. The numbers of
// vectors are such that a block has threads without a vector, without a
// record of vectors, and with all of them.
static void test_card_fenced(struct card *card)
{
    static const size_t cases[][3] = {{1, 1, 64},    {32, 16, 128}, {65, 40, 192},
                                      {96, 17, 128}, {64, 1, 128},  {40, 33, 192},
                                      {33, 65, 64},  {129, 97, 64}, {64, 64, 128}};

    for (size_t c = 0; c < COUNT(cases); c++) {
        const struct nvfp4 *const a =
            draw_matrix(&first, (uint8_t)(200 + 2 * c), cases[c][0], cases[c][2]);
        const struct nvfp4 *const b =
            draw_matrix(&second, (uint8_t)(201 + 2 * c), cases[c][1], cases[c][2]);
        const size_t count = a->rows * b->rows;
        // The two matrices on a card, the sums and the floats.
        const size_t bytes[4] = {nvfp4_card_bytes(a->rows, a->length),
                                 nvfp4_card_bytes(b->rows, b->length), count * sizeof(int64_t),
                                 count * sizeof(float)};
        struct nvfp4_card on_a = {0};
        struct nvfp4_card on_b = {0};

        nvfp4_sums(wide_sums, a, b);
        nvfp4_product(wide_product, a, b);
        if (!card_allocate(card, &on_a.memory, bytes[0]) ||
            !card_allocate(card, &on_b.memory, bytes[1])) {
            CHECK(false);
            return;
        }
        CHECK(nvfp4_card_put(card, &on_a, a) && nvfp4_card_put(card, &on_b, b));
        for (size_t before = 0; before < 2; before++) {
            uint8_t *spans[4];
            uint8_t *at[4];
            size_t lens[4];

            for (size_t i = 0; i < 4; i++) {
                uint8_t byte;

                spans[i] = check_fenced(bytes[i], &lens[i]);
                at[i] = before != 0 ? spans[i] : spans[i] + lens[i] - bytes[i];
                // The process reads the first byte and the last, and none
                // on either side.
                CHECK(check_peek(&byte, (uintptr_t)spans[i], 1) &&
                      check_peek(&byte, (uintptr_t)spans[i] + lens[i] - 1, 1));
                CHECK(!check_peek(&byte, (uintptr_t)spans[i] - 1, 1) &&
                      !check_peek(&byte, (uintptr_t)spans[i] + lens[i], 1));
            }
            // The records of the matrices, as the card holds them.
            CHECK(card_read(card, at[0], on_a.memory, bytes[0]));
            CHECK(card_read(card, at[1], on_b.memory, bytes[1]));
            struct nvfp4_card fenced_a = on_a;
            struct nvfp4_card fenced_b = on_b;

            fenced_a.memory = (struct card_memory){(uintptr_t)at[0], bytes[0]};
            fenced_b.memory = (struct card_memory){(uintptr_t)at[1], bytes[1]};
            CHECK(nvfp4_card_sums(card, (struct card_memory){(uintptr_t)at[2], bytes[2]},
                                  &fenced_a, &fenced_b));
            CHECK(nvfp4_card_product(card, (struct card_memory){(uintptr_t)at[3], bytes[3]},
                                     &fenced_a, &fenced_b));
            CHECK(card_wait(card));
            CHECK(memcmp(at[2], wide_sums, bytes[2]) == 0);
            CHECK(memcmp(at[3], wide_product, bytes[3]) == 0);
            for (size_t i = 0; i < 4; i++) {
                check_unfenced(spans[i], lens[i]);
            }
        }
        card_free(card, on_b.memory);
        card_free(card, on_a.memory);
    }
    CHECK(card->failure == 0);
}

// The calls on a card that are refused, and those that a card which has
// failed is to answer with false. Neither reaches the driver, so they are
// made with a card that is none, and on a machine without one.
struct on_card {
    struct card card;
    struct nvfp4 matrix;
    struct nvfp4_card a;
    struct nvfp4_card b;
    struct card_memory out;
};

static void run_card_put(void *argument)
{
    struct on_card *const on = argument;

    if (nvfp4_card_put(&on->card, &on->a, &on->matrix)) {
        abort();
    }
}

static void run_card_get(void *argument)
{
    struct on_card *const on = argument;

    if (nvfp4_card_get(&on->card, &on->matrix, &on->a)) {
        abort();
    }
}

static void run_card_sums(void *argument)
{
    struct on_card *const on = argument;

    if (nvfp4_card_sums(&on->card, on->out, &on->a, &on->b)) {
        abort();
    }
}

static void run_card_product(void *argument)
{
    struct on_card *const on = argument;

    if (nvfp4_card_product(&on->card, on->out, &on->a, &on->b)) {
        abort();
    }
}

static void test_card_refused(void)
{
    enum : size_t { A_ROWS = 33, B_ROWS = 5, LENGTH = 128, SUMS = A_ROWS * B_ROWS };
    const struct nvfp4 *const matrix = draw_matrix(&first, 23, A_ROWS, LENGTH);
    struct on_card on = {
        .card = {.failure = 1, .threads = CARD_THREADS},
        .matrix = *matrix,
        .a = {{4096, nvfp4_card_bytes(A_ROWS, LENGTH)}, A_ROWS, LENGTH, 0},
        .b = {{1 << 20, nvfp4_card_bytes(B_ROWS, LENGTH)}, B_ROWS, LENGTH, 0},
        .out = {1 << 21, SUMS * sizeof(int64_t)},
    };

    // A card takes 64 vectors of the 33, and of each the bytes of a vector.
    static_assert(NVFP4_CARD_VECTORS == 32);
    CHECK(nvfp4_card_bytes(A_ROWS, LENGTH) == 64 * (LENGTH / 2 + LENGTH / NVFP4_BLOCK));
    CHECK(nvfp4_card_bytes(32, LENGTH) == 32 * (LENGTH / 2 + LENGTH / NVFP4_BLOCK));
    CHECK(nvfp4_card_bytes(1, LENGTH) == 32 * (LENGTH / 2 + LENGTH / NVFP4_BLOCK));
    CHECK(nvfp4_card_bytes(0, LENGTH) == 0 && nvfp4_card_bytes(7, 0) == 0);

    // A matrix for memory that is a byte too small for it, and one that is
    // not valid. A card that has failed takes none, and the place of the
    // matrix on the card stays as it was: not a matrix without vectors
    // either, or one of vectors without elements, for which nothing would
    // be written to the card.
    CHECK(!check_aborts(run_card_put, &on));
    on.a.memory.bytes--;
    CHECK(check_aborts(run_card_put, &on));
    on.a.memory.bytes++;
    first.scales[5] = NVFP4_SCALE_MAX + 1;
    CHECK(check_aborts(run_card_put, &on));
    first.scales[5] = 0;
    on.a.rows = on.a.length = 7;
    on.a.exponent = 9;
    CHECK(!nvfp4_card_put(&on.card, &on.a, &on.matrix));
    on.matrix.rows = 0;
    CHECK(!nvfp4_card_put(&on.card, &on.a, &on.matrix));
    on.matrix.rows = A_ROWS;
    on.matrix.length = 0;
    CHECK(!nvfp4_card_put(&on.card, &on.a, &on.matrix));
    on.matrix.length = LENGTH;
    CHECK(on.a.rows == 7 && on.a.length == 7 && on.a.exponent == 9);
    on.a.rows = A_ROWS;
    on.a.length = LENGTH;

    // A matrix of other sizes than the one on the card. Nothing comes from
    // a card that has failed, and no matrix without records either.
    struct nvfp4 *const back = shape(&third, A_ROWS, LENGTH);

    back->exponent = 11;
    on.matrix = *back;
    CHECK(!check_aborts(run_card_get, &on));
    on.matrix.rows = A_ROWS - 1;
    CHECK(check_aborts(run_card_get, &on));
    on.matrix.rows = A_ROWS;
    on.matrix.length = LENGTH - NVFP4_GROUP;
    CHECK(check_aborts(run_card_get, &on));
    on.matrix.length = LENGTH;
    CHECK(!nvfp4_card_get(&on.card, &on.matrix, &on.a));
    on.matrix.rows = on.a.rows = 0;
    CHECK(!nvfp4_card_get(&on.card, &on.matrix, &on.a));
    on.matrix.rows = on.a.rows = A_ROWS;
    on.matrix.length = on.a.length = 0;
    CHECK(!nvfp4_card_get(&on.card, &on.matrix, &on.a));
    on.matrix.length = on.a.length = LENGTH;
    CHECK(on.matrix.exponent == 11);
    CHECK(all_bytes(third.elements, sizeof third.elements, UNWRITTEN) &&
          all_bytes(third.scales, sizeof third.scales, UNWRITTEN));

    // Vectors of two lengths; a matrix in memory that is a byte too small
    // for it; memory that is too small for the sums by a byte, and memory
    // at an address that numbers of their size do not lie at.
    CHECK(!check_aborts(run_card_sums, &on));
    on.b.length = LENGTH - NVFP4_GROUP;
    CHECK(check_aborts(run_card_sums, &on));
    CHECK(check_aborts(run_card_product, &on));
    on.b.length = LENGTH;
    on.a.memory.bytes--;
    CHECK(check_aborts(run_card_sums, &on));
    CHECK(check_aborts(run_card_product, &on));
    on.a.memory.bytes++;
    on.b.memory.bytes--;
    CHECK(check_aborts(run_card_sums, &on));
    CHECK(check_aborts(run_card_product, &on));
    on.b.memory.bytes++;
    on.out.bytes = SUMS * sizeof(int64_t) - 1;
    CHECK(check_aborts(run_card_sums, &on));
    on.out.bytes = SUMS * sizeof(float);
    CHECK(check_aborts(run_card_sums, &on));
    CHECK(!check_aborts(run_card_product, &on));
    on.out.bytes--;
    CHECK(check_aborts(run_card_product, &on));
    on.out.bytes = SUMS * sizeof(int64_t);
    on.out.address += 4;
    CHECK(check_aborts(run_card_sums, &on));
    CHECK(!check_aborts(run_card_product, &on));
    on.out.address -= 2;
    CHECK(check_aborts(run_card_product, &on));
    on.out.address -= 2;

    // No sums: they need no memory.
    on.out = (struct card_memory){1 << 21, 0};
    on.a.rows = 0;
    CHECK(!check_aborts(run_card_sums, &on));
    CHECK(!check_aborts(run_card_product, &on));
    on.a.rows = A_ROWS;
    on.b.rows = 0;
    CHECK(!check_aborts(run_card_sums, &on));
    CHECK(!check_aborts(run_card_product, &on));

    // More vectors than a card runs blocks for: 46340 blocks either way
    // are fewer than CARD_BLOCKS, and so are 46341 by 46340. A block takes
    // 64 vectors of the first matrix, and of the second 32 on a card of
    // the PTX kind and 64 on one of the other, in either shape of its
    // program.
    static const struct {
        enum card_kind kind;
        uint32_t maker;
        size_t along;
    } blocks[] = {{CARD_PTX, CARD_NVIDIA, 32}, {CARD_SPIRV, CARD_NVIDIA, 64}, {CARD_SPIRV, 1, 64}};

    static_assert(CARD_BLOCKS == 2147483647 && NVFP4_CARD_ROWS_MAX == 4294967232);
    on.out = (struct card_memory){1 << 21, SIZE_MAX / 2};
    on.a.memory.bytes = on.b.memory.bytes = SIZE_MAX / 2;
    for (size_t c = 0; c < COUNT(blocks); c++) {
        const size_t along = blocks[c].along;

        on.card.kind = blocks[c].kind;
        on.card.maker = blocks[c].maker;
        on.a.rows = 46341 * 64;
        on.b.rows = 46340 * along;
        CHECK(!check_aborts(run_card_sums, &on));
        on.a.rows = 46340 * 64;
        on.b.rows = 46341 * along;
        CHECK(!check_aborts(run_card_product, &on));
        on.a.rows = 46341 * 64;
        CHECK(check_aborts(run_card_sums, &on));
        CHECK(check_aborts(run_card_product, &on));
        on.a.rows = 46341 * 64 - 63;
        CHECK(check_aborts(run_card_sums, &on));
        on.a.rows = 46340 * 64 + 1;
        on.b.rows = 46340 * along + 1;
        CHECK(check_aborts(run_card_product, &on));

        // A vector more than a card numbers, in either matrix.
        on.a.rows = 4294967232;
        on.b.rows = 1;
        CHECK(!check_aborts(run_card_sums, &on));
        on.a.rows++;
        CHECK(check_aborts(run_card_sums, &on));
        CHECK(check_aborts(run_card_product, &on));
        on.a.rows = 1;
        on.b.rows = 4294967232;
        CHECK(!check_aborts(run_card_product, &on));
        on.b.rows++;
        CHECK(check_aborts(run_card_sums, &on));
        CHECK(check_aborts(run_card_product, &on));
    }
}

#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)

// The stack that the functions for a card take themselves, which nvfp4.h
// puts below 32 KiB. A card that has failed shows it: they do their own
// work up to the first call of the card, which does nothing then, and no
// driver takes part of the stack that is measured.
static void test_card_stack(void)
{
    enum : size_t { A_ROWS = 65, B_ROWS = 33, LENGTH = 1088, MOST = 32 * 1024 };
    struct on_card on = {
        .card = {.failure = 1, .threads = CARD_THREADS},
        .matrix = *draw_matrix(&first, 24, A_ROWS, LENGTH),
        .a = {{4096, nvfp4_card_bytes(A_ROWS, LENGTH)}, A_ROWS, LENGTH, 0},
        .b = {{1 << 20, nvfp4_card_bytes(B_ROWS, LENGTH)}, B_ROWS, LENGTH, 0},
        .out = {1 << 22, A_ROWS * B_ROWS * sizeof(int64_t)},
    };

    CHECK(check_stack(run_card_put, &on).len < MOST);
    CHECK(check_stack(run_card_get, &on).len < MOST);
    CHECK(check_stack(run_card_sums, &on).len < MOST);
    CHECK(check_stack(run_card_product, &on).len < MOST);
}

#endif

// Matrices that a card makes itself, and many products by one program.

enum : size_t {
    // The floats that one program makes matrices of here: those of the
    // longest sweep at every exponent.
    MANY_FLOATS = 89 * 60096,
    // The bytes of the matrices that are fetched as the card keeps them.
    MANY_BYTES = (size_t)16 << 20,
};

static float many_floats[MANY_FLOATS];
static float many_values[MANY_FLOATS];
static float many_got[MANY_FLOATS];
static float turned_floats[ELEMENTS_MAX];
static uint8_t many_bytes[2][GUARD + MANY_BYTES + GUARD];
static uint8_t many_exponents[2][GUARD + 4096 + GUARD];

// Matrices on a card with their exponents, each of the two between bytes
// that hold UNWRITTEN.
struct on_matrices {
    struct nvfp4_card_matrices matrices;
    struct card_memory all;
    struct card_memory all_exponents;
};

static bool matrices_on(struct card *card, struct on_matrices *on, size_t count, size_t rows,
                        size_t length)
{
    const size_t bytes = count * nvfp4_card_bytes(rows, length);
    const size_t exponents = count * sizeof(int32_t);

    assert(bytes <= MANY_BYTES && exponents <= 4096);
    *on = (struct on_matrices){.matrices = {.count = count, .rows = rows, .length = length}};
    memset(many_bytes[0], UNWRITTEN, GUARD + (bytes > exponents ? bytes : exponents) + GUARD);
    if (!card_allocate(card, &on->all, GUARD + bytes + GUARD) ||
        !card_allocate(card, &on->all_exponents, GUARD + exponents + GUARD) ||
        !card_write(card, on->all, many_bytes[0], GUARD + bytes + GUARD) ||
        !card_write(card, on->all_exponents, many_bytes[0], GUARD + exponents + GUARD)) {
        return false;
    }
    on->matrices.memory = card_part(on->all, GUARD, bytes);
    on->matrices.exponents = card_part(on->all_exponents, GUARD, exponents);
    return true;
}

static void matrices_off(struct card *card, struct on_matrices *on)
{
    card_free(card, on->all_exponents);
    card_free(card, on->all);
}

// Fetches matrices as the card keeps them, into one of two places. False
// if the card fails or the bytes around them are not as they were.
static bool matrices_fetch(struct card *card, size_t place, const struct on_matrices *on)
{
    const size_t bytes = on->matrices.memory.bytes;
    const size_t exponents = on->matrices.exponents.bytes;

    return card_read(card, many_bytes[place], on->all, GUARD + bytes + GUARD) &&
           card_read(card, many_exponents[place], on->all_exponents,
                     GUARD + exponents + GUARD) &&
           around_holds(many_bytes[place], GUARD, bytes, GUARD + bytes + GUARD) &&
           around_holds(many_exponents[place], GUARD, exponents, GUARD + exponents + GUARD);
}

// Whether two sets of matrices on a card are the same bytes, those that
// stand for vectors that a matrix has not among them, with the same
// exponents.
static bool matrices_same(struct card *card, const struct on_matrices *a,
                          const struct on_matrices *b)
{
    return matrices_fetch(card, 0, a) && matrices_fetch(card, 1, b) &&
           memcmp(many_bytes[0], many_bytes[1], GUARD + a->matrices.memory.bytes) == 0 &&
           memcmp(many_exponents[0], many_exponents[1], GUARD + a->matrices.exponents.bytes) == 0;
}

// The ways in which floats become a matrix.
enum way { NEAREST, BOTH_WAYS, AT_RANDOM };

// The floats of a matrix the other way round: `length` vectors of `rows`
// as `rows` vectors of `length`.
static const float *turned_of(const float *values, size_t rows, size_t length)
{
    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < length; j++) {
            turned_floats[i * length + j] = values[j * rows + i];
        }
    }
    return turned_floats;
}

// The matrices that a card makes of `count` arrays of rows * length
// floats in one of the three ways, as the floats are or the other way
// round, set against those of the processor: the bytes of the matrices as
// a card keeps them, their exponents, the values that the card makes of
// them again, and for matrices that are made both ways their transposes.
// Matrix m at random is made under the number `number` + m * `step`.
static void card_quantized(struct card *card, const float *values, size_t count, size_t rows,
                           size_t length, enum way way, bool turned,
                           const uint8_t key[static NVFP4_KEY_BYTES], uint64_t number,
                           uint64_t step)
{
    const size_t floats_of = rows * length;
    const size_t all = count * floats_of;
    struct on_matrices made;
    struct on_matrices wanted;
    struct on_matrices across = {0};
    struct on_matrices wanted_across = {0};
    struct card_memory on_values = {0};
    struct card_memory on_floats = {0};
    struct card_memory spare = {0};
    bool placed = matrices_on(card, &made, count, rows, length) &&
                  matrices_on(card, &wanted, count, rows, length) &&
                  card_allocate(card, &on_values, all * sizeof(float) + 4) &&
                  card_allocate(card, &on_floats, all * sizeof(float) + 4) &&
                  card_allocate(card, &spare,
                                nvfp4_card_exponents_bytes(count, floats_of) + 4) &&
                  card_write(card, on_values, values, all * sizeof(float));

    assert(all <= MANY_FLOATS && floats_of <= ELEMENTS_MAX);
    if (placed && way == BOTH_WAYS) {
        placed = matrices_on(card, &across, count, length, rows) &&
                 matrices_on(card, &wanted_across, count, length, rows);
        // A transpose has the exponents of its matrix, where they lie.
        across.matrices.exponents = made.matrices.exponents;
        wanted_across.matrices.exponents = wanted.matrices.exponents;
    }
    if (!placed) {
        CHECK(false);
        return;
    }
    for (size_t m = 0; m < count; m++) {
        const float *const here = values + m * floats_of;
        const float *const from = turned ? turned_of(here, rows, length) : here;
        struct nvfp4 *const matrix = shape(&first, rows, length);

        if (way == NEAREST) {
            nvfp4_quantize(matrix, from);
        } else if (way == BOTH_WAYS) {
            nvfp4_quantize_transposable(matrix, from);
        } else {
            nvfp4_quantize_random(matrix, from, key, number + m * step);
        }
        CHECK(nvfp4_card_put_at(card, &wanted.matrices, m, matrix));
        // Its values, as the floats lie, and its transpose.
        nvfp4_values(many_values + m * floats_of, matrix);
        if (turned) {
            for (size_t i = 0; i < rows; i++) {
                for (size_t j = 0; j < length; j++) {
                    turned_floats[j * rows + i] = many_values[m * floats_of + i * length + j];
                }
            }
            memcpy(many_values + m * floats_of, turned_floats, floats_of * sizeof(float));
        }
        if (way == BOTH_WAYS) {
            struct nvfp4 *const transpose = shape(&second, length, rows);

            nvfp4_transpose(transpose, matrix);
            CHECK(nvfp4_card_put_at(card, &wanted_across.matrices, m, transpose));
        }
    }
    CHECK(nvfp4_card_exponents(card, made.matrices.exponents, on_values, count, floats_of,
                               spare));
    if (way == NEAREST) {
        CHECK(nvfp4_card_quantize(card, &made.matrices, on_values, turned));
    } else if (way == BOTH_WAYS) {
        CHECK(nvfp4_card_quantize_transposable(card, &made.matrices, on_values));
        CHECK(nvfp4_card_transpose(card, &across.matrices, &made.matrices));
    } else {
        CHECK(nvfp4_card_quantize_random(card, &made.matrices, on_values, turned, key, number,
                                         step));
    }
    CHECK(nvfp4_card_values(card, on_floats, &made.matrices, turned));
    CHECK(matrices_same(card, &made, &wanted));
    CHECK(card_read(card, many_got, on_floats, all * sizeof(float)));
    CHECK(memcmp(many_got, many_values, all * sizeof(float)) == 0);
    // The floats are as they were.
    CHECK(card_read(card, many_got, on_values, all * sizeof(float)));
    CHECK(memcmp(many_got, values, all * sizeof(float)) == 0);
    if (way == BOTH_WAYS) {
        // The exponents of the transposes are those that were set against
        // each other above: only the bytes of the matrices are left.
        CHECK(card_read(card, many_bytes[0], across.all, across.all.bytes) &&
              card_read(card, many_bytes[1], wanted_across.all, wanted_across.all.bytes));
        CHECK(memcmp(many_bytes[0], many_bytes[1], across.all.bytes) == 0);
        matrices_off(card, &wanted_across);
        matrices_off(card, &across);
    }
    card_free(card, spare);
    card_free(card, on_floats);
    card_free(card, on_values);
    matrices_off(card, &wanted);
    matrices_off(card, &made);
    CHECK(card->failure == 0);
}

// Drawn floats for `count` matrices, each with exponents of its own.
static void draw_many(float *values, size_t count, size_t floats_of, size_t shape_number)
{
    for (size_t m = 0; m < count; m++) {
        const uint8_t low = (uint8_t)(40 + (m * 37 + shape_number * 11) % 150);
        const uint8_t span = shape_number % 3 == 0 ? 3 : shape_number % 3 == 1 ? 12 : 60;

        draw_floats(values + m * floats_of, floats_of, (uint8_t)(shape_number * 16 + m), low,
                    span, 16);
    }
    // One matrix of zeros among several.
    if (count > 1) {
        memset(values + floats_of, 0, floats_of * sizeof(float));
    }
}

// The matrices of the tests above, which were set against the model, made
// by a card: the cases that were placed by hand and the drawn ones, in
// each of the three ways.
static void test_card_quantized_cases(struct card *card)
{
    uint8_t key[NVFP4_KEY_BYTES];

    for (size_t c = 0; c < COUNT(nvfp4_made); c++) {
        const struct nvfp4_made *const made = &nvfp4_made[c];

        for (size_t i = 0; i < made->rows * made->length; i++) {
            floats[i] = float_of(made->floats[i]);
        }
        card_quantized(card, floats, 1, made->rows, made->length, NEAREST, false, key, 0, 0);
    }
    for (size_t c = 0; c < COUNT(nvfp4_drawn); c++) {
        const struct nvfp4_drawn *const drawn = &nvfp4_drawn[c];

        draw_floats(floats, drawn->rows * drawn->length, drawn->number, drawn->low, drawn->span,
                    drawn->zeros);
        card_quantized(card, floats, 1, drawn->rows, drawn->length, NEAREST, false, key, 0, 0);
        card_quantized(card, floats, 1, drawn->rows, drawn->length, NEAREST, true, key, 0, 0);
    }
    for (size_t c = 0; c < COUNT(nvfp4_random_made); c++) {
        const struct nvfp4_random_made *const made = &nvfp4_random_made[c];

        CHECK(unhex(key, sizeof key, made->key) == sizeof key);
        for (size_t i = 0; i < made->rows * made->length; i++) {
            floats[i] = float_of(made->floats[i]);
        }
        card_quantized(card, floats, 1, made->rows, made->length, AT_RANDOM, false, key,
                       made->number, 0);
    }
    for (size_t c = 0; c < COUNT(nvfp4_random_drawn); c++) {
        const struct nvfp4_random_drawn *const drawn = &nvfp4_random_drawn[c];

        CHECK(unhex(key, sizeof key, drawn->key) == sizeof key);
        draw_floats(floats, drawn->rows * drawn->length, drawn->floats, drawn->low, drawn->span,
                    drawn->zeros);
        card_quantized(card, floats, 1, drawn->rows, drawn->length, AT_RANDOM, false, key,
                       drawn->number, 0);
        card_quantized(card, floats, 1, drawn->rows, drawn->length, AT_RANDOM, true, key,
                       drawn->number, 0);
    }
    for (size_t c = 0; c < COUNT(nvfp4_transposable_made); c++) {
        const struct nvfp4_transposable_made *const made = &nvfp4_transposable_made[c];

        memset(floats, 0, made->rows * made->length * sizeof *floats);
        for (size_t p = 0; p < made->count; p++) {
            floats[made->places[p].row * made->length + made->places[p].column] =
                float_of(made->places[p].bits);
        }
        card_quantized(card, floats, 1, made->rows, made->length, BOTH_WAYS, false, key, 0, 0);
    }
    for (size_t c = 0; c < COUNT(nvfp4_transposable_drawn); c++) {
        const struct nvfp4_transposable_drawn *const drawn = &nvfp4_transposable_drawn[c];

        draw_floats(floats, drawn->rows * drawn->length, drawn->number, drawn->low, drawn->span,
                    drawn->zeros);
        card_quantized(card, floats, 1, drawn->rows, drawn->length, BOTH_WAYS, false, key, 0, 0);
    }
}

// The floats on the lines of the rounding, at every exponent of a matrix
// by one program: 89 matrices that differ in their exponents alone. A
// sweep is one vector on the processor. Here its groups are the vectors of
// a matrix, which is the same bytes, where no number depends on the place
// of an element in its vector; the numbers r of random rounding do, so
// there a matrix is the one vector.
static void test_card_swept(struct card *card)
{
    static sweep_function *const sweeps[] = {sweep_scales, sweep_elements, sweep_groups};
    static sweep_function *const random_sweeps[] = {sweep_random_scales, sweep_random_elements};
    enum : size_t { EXPONENTS = NVFP4_EXPONENT_MAX - NVFP4_EXPONENT_MIN + 1 };
    size_t count = 0;

    for (size_t s = 0; s < COUNT(sweeps); s++) {
        for (size_t e = 0; e < EXPONENTS; e++) {
            count = sweeps[s](floats, NVFP4_EXPONENT_MIN + (int)e);
            assert(EXPONENTS * count <= MANY_FLOATS);
            memcpy(many_floats + e * count, floats, count * sizeof(float));
        }
        card_quantized(card, many_floats, EXPONENTS, count / NVFP4_GROUP, NVFP4_GROUP, NEAREST,
                       false, swept_key, 0, 0);
    }
    sweep_r();
    for (size_t s = 0; s < COUNT(random_sweeps); s++) {
        for (size_t e = 0; e < EXPONENTS; e++) {
            count = random_sweeps[s](floats, NVFP4_EXPONENT_MIN + (int)e);
            memcpy(many_floats + e * count, floats, count * sizeof(float));
        }
        card_quantized(card, many_floats, EXPONENTS, 1, count, AT_RANDOM, false, swept_key,
                       swept_number, 0);
    }
    // The exponent of a matrix, at every exponent and beyond the limits,
    // to either side of the float that decides it and on it.
    count = 0;
    for (int exponent = NVFP4_EXPONENT_MIN - 3; exponent <= NVFP4_EXPONENT_MAX + 3; exponent++) {
        for (uint32_t near = 0; near < 3; near++) {
            memset(many_floats + count, 0, NVFP4_GROUP * sizeof(float));
            many_floats[count] = float_of(number_bits(6 * 448, exponent) + near - 1);
            count += NVFP4_GROUP;
        }
    }
    card_quantized(card, many_floats, count / NVFP4_GROUP, 1, NVFP4_GROUP, NEAREST, false,
                   swept_key, 0, 0);
    card_quantized(card, many_floats, count / NVFP4_GROUP, 1, NVFP4_GROUP, AT_RANDOM, false,
                   swept_key, 7, 3);
}

// Drawn matrices of the shapes that take every way through the programs:
// vectors around those of a record and of a block, one group and many, one
// matrix and many with exponents of their own, floats in one piece of 4096
// for the largest of them, in several and in pieces of pieces.
static void test_card_quantized_shapes(struct card *card)
{
    static const size_t shapes[][3] = {
        {1, 1, 64},     {3, 5, 64},     {2, 32, 64},   {2, 33, 128},   {7, 31, 64},
        {4, 64, 64},    {1, 100, 320},  {5, 7, 1024},  {16, 64, 64},   {2, 129, 192},
        {40, 3, 64},    {1, 63, 8192},  {3, 2, 65536}, {1, 1, 524288}, {2, 127, 4096},
        {129, 1, 64},   {1, 4096, 64},  {2, 1, 4096},  {2, 1, 4160},
    };
    static const size_t squares[][3] = {
        {1, 64, 64},   {4, 64, 64},   {2, 64, 1024}, {1, 128, 192}, {3, 192, 128},
        {1, 1024, 64}, {5, 256, 256}, {40, 64, 64},  {1, 64, 8192}, {1, 4096, 64},
    };
    uint8_t key[NVFP4_KEY_BYTES];

    fill_pattern(key, sizeof key);
    for (size_t s = 0; s < COUNT(shapes); s++) {
        const size_t count = shapes[s][0];
        const size_t rows = shapes[s][1];
        const size_t length = shapes[s][2];

        draw_many(many_floats, count, rows * length, s);
        card_quantized(card, many_floats, count, rows, length, NEAREST, false, key, 0, 0);
        card_quantized(card, many_floats, count, rows, length, NEAREST, true, key, 0, 0);
        card_quantized(card, many_floats, count, rows, length, AT_RANDOM, false, key,
                       UINT64_C(0x0123456789abcdef) + s, s % 2 == 0 ? 256 : UINT64_C(0x100000001));
        card_quantized(card, many_floats, count, rows, length, AT_RANDOM, true, key,
                       UINT64_MAX - s, s % 2 == 0 ? 1 : 0);
    }
    for (size_t s = 0; s < COUNT(squares); s++) {
        draw_many(many_floats, squares[s][0], squares[s][1] * squares[s][2], 20 + s);
        card_quantized(card, many_floats, squares[s][0], squares[s][1], squares[s][2], BOTH_WAYS,
                       false, key, 0, 0);
    }
}

// What the drawn floats do not come to. The ends of the floats, each the
// largest of a matrix of its own: floats that are no numbers, with every
// bit of the mantissa set and with one, in either sign, the infinite ones,
// the largest and the smallest that are numbers, and the two zeros. And
// matrices both ways in which one of the sixteen scales of a square lies
// far below the others and is brought up to them, each of the sixteen in
// turn: the first thread of a block works that out, and leaves it where
// every thread finds the scales of its own vector.
static void test_card_ends(struct card *card)
{
    static const uint32_t ends[] = {
        0x7fffffff, 0xffffffff, 0x7fc00000, 0xff800001, 0x7f800000, 0xff800000,
        0x7f7fffff, 0xff7fffff, 0x00800000, 0x80800000, 0x007fffff, 0x807fffff,
        0x00000001, 0x80000001, 0x00000000, 0x80000000,
    };
    enum : size_t { SIDE = NVFP4_GROUP, EACH = SIDE * SIDE, TILES = 16 };
    uint8_t key[NVFP4_KEY_BYTES];

    static_assert(COUNT(ends) * EACH <= MANY_FLOATS && TILES * NVFP4_BLOCK * NVFP4_BLOCK == EACH);
    fill_pattern(key, sizeof key);
    // Small floats of every size, which count for nothing beside a float
    // that is no number and decide the matrix beside a zero.
    draw_floats(many_floats, COUNT(ends) * EACH, 91, 1, 40, 16);
    for (size_t m = 0; m < COUNT(ends); m++) {
        many_floats[m * EACH + 37 * m % EACH] = float_of(ends[m]);
    }
    card_quantized(card, many_floats, COUNT(ends), SIDE, SIDE, NEAREST, false, key, 0, 0);
    card_quantized(card, many_floats, COUNT(ends), SIDE, SIDE, NEAREST, true, key, 0, 0);
    card_quantized(card, many_floats, COUNT(ends), SIDE, SIDE, AT_RANDOM, false, key, 11, 1);
    card_quantized(card, many_floats, COUNT(ends), SIDE, SIDE, BOTH_WAYS, false, key, 0, 0);

    // Floats near a thousand, and near thirty in one tile of sixteen
    // vectors by sixteen elements: a scale some exponents below the
    // others, and not so far below that it is zero.
    draw_floats(many_floats, TILES * EACH, 92, 135, 2, 0);
    draw_floats(many_values, TILES * EACH, 93, 130, 2, 0);
    for (size_t m = 0; m < TILES; m++) {
        for (size_t i = 0; i < NVFP4_BLOCK * NVFP4_BLOCK; i++) {
            const size_t at = m * EACH + (NVFP4_BLOCK * (m / 4) + i / NVFP4_BLOCK) * SIDE +
                              NVFP4_BLOCK * (m % 4) + i % NVFP4_BLOCK;

            many_floats[at] = many_values[at];
        }
    }
    card_quantized(card, many_floats, TILES, SIDE, SIDE, BOTH_WAYS, false, key, 0, 0);
    // The scale of that tile is one that was brought up: the smallest of
    // an exponent, its mantissa bits zero, and no larger than a scale of
    // the other tiles.
    for (size_t m = 0; m < TILES; m++) {
        const struct nvfp4 *const matrix = transposable_checked(&first, SIDE, SIDE,
                                                                many_floats + m * EACH);
        const uint8_t low = first.scales[nvfp4_scales_bytes(NVFP4_BLOCK * (m / 4), SIDE) + m % 4];
        const uint8_t other = first.scales[nvfp4_scales_bytes(NVFP4_BLOCK * ((m / 4 + 1) % 4),
                                                              SIDE) + m % 4];

        CHECK(nvfp4_transposable(matrix) && low % 8 == 0 && low >= 16 && low <= other);
    }
}

// The values of chosen vectors of a matrix on a card: each as the
// processor has it, the first vector and the last among them, some of
// them more than once, and none where none is chosen.
static void test_card_chosen(struct card *card)
{
    static const size_t shapes[][3] = {
        // The vectors of the matrix, their length, and the chosen.
        {1, 64, 1},  {33, 64, 200}, {100, 320, 77}, {64, 1024, 5}, {7, 64, 129},
        {300, 128, 0}, {65, 192, 64},
    };
    static uint8_t numbers[4 * 256];

    for (size_t s = 0; s < COUNT(shapes); s++) {
        const size_t rows = shapes[s][0];
        const size_t length = shapes[s][1];
        const size_t chosen = shapes[s][2];
        const struct nvfp4 *const matrix = draw_matrix(&first, (uint8_t)(60 + s), rows, length);
        struct on_matrices on;
        struct card_memory on_which = {0};
        struct card_memory on_floats = {0};
        const size_t bytes = chosen * length * sizeof(float);

        assert(chosen <= 256 && chosen * length <= MANY_FLOATS && rows * length <= MANY_FLOATS);
        nvfp4_values(many_values, matrix);
        for (size_t i = 0; i < chosen; i++) {
            const size_t row = i == 0 ? 0 : i == 1 ? rows - 1 : (i * 7919 + s) % rows;

            store32_le(numbers + 4 * i, (uint32_t)row);
            memcpy(many_floats + i * length, many_values + row * length, length * sizeof(float));
        }
        memset(many_got, UNWRITTEN, bytes + GUARD * sizeof(float));
        if (!matrices_on(card, &on, 1, rows, length) ||
            !card_allocate(card, &on_which, 4 * chosen + 4) ||
            !card_allocate(card, &on_floats, bytes + GUARD * sizeof(float)) ||
            !card_write(card, on_which, numbers, 4 * chosen) ||
            !card_write(card, on_floats, many_got, bytes + GUARD * sizeof(float))) {
            CHECK(false);
            return;
        }
        CHECK(nvfp4_card_put_at(card, &on.matrices, 0, matrix));
        CHECK(nvfp4_card_values_of(card, on_floats, &on.matrices, on_which, chosen));
        CHECK(card_read(card, many_got, on_floats, bytes + GUARD * sizeof(float)));
        CHECK(memcmp(many_got, many_floats, bytes) == 0);
        CHECK(all_bytes((const uint8_t *)(const void *)many_got + bytes, GUARD * sizeof(float),
                        UNWRITTEN));
        card_free(card, on_floats);
        card_free(card, on_which);
        matrices_off(card, &on);
        CHECK(card->failure == 0);
    }
}

// The products of `count` pairs of matrices by one program, set against
// those of the processor one by one. A matrix is put on the card as one of
// many and fetched back as it was; the card writes its floats into the
// middle of a piece of memory, and nothing beside them.
static void card_many_checked(struct card *card, size_t count, size_t rows_a, size_t rows_b,
                              size_t length, uint8_t number)
{
    const size_t floats_of = rows_a * rows_b;
    const size_t bytes = (GUARD + count * floats_of + GUARD) * sizeof(float);
    struct on_matrices on_a;
    struct on_matrices on_b;
    struct card_memory out = {0};

    assert(count * floats_of + 2 * GUARD <= MANY_FLOATS && floats_of <= CARD_SUMS);
    if (!matrices_on(card, &on_a, count, rows_a, length) ||
        !matrices_on(card, &on_b, count, rows_b, length) || !card_allocate(card, &out, bytes)) {
        CHECK(false);
        return;
    }
    for (size_t m = 0; m < count; m++) {
        const struct nvfp4 *const a =
            draw_matrix(&first, (uint8_t)(number + 2 * m), rows_a, length);
        const struct nvfp4 *const b =
            draw_matrix(&second, (uint8_t)(number + 2 * m + 1), rows_b, length);

        nvfp4_product(many_values + m * floats_of, a, b);
        CHECK(nvfp4_card_put_at(card, &on_a.matrices, m, a));
        CHECK(nvfp4_card_put_at(card, &on_b.matrices, m, b));

        struct nvfp4 *const back = shape(&third, rows_a, length);

        back->exponent = INT_MAX;
        CHECK(nvfp4_card_get_at(card, back, &on_a.matrices, m));
        CHECK(guards_hold(&third) && same_matrix(back, a));
    }
    memset(many_got, UNWRITTEN, bytes);
    CHECK(card_write(card, out, many_got, bytes));
    CHECK(nvfp4_card_products(card,
                              card_part(out, GUARD * sizeof(float),
                                        count * floats_of * sizeof(float)),
                              &on_a.matrices, &on_b.matrices));
    CHECK(card_read(card, many_got, out, bytes));
    CHECK(around_holds(many_got, GUARD * sizeof(float), count * floats_of * sizeof(float),
                       bytes));
    CHECK(memcmp(many_got + GUARD, many_values, count * floats_of * sizeof(float)) == 0);
    // The matrices are as they were, and so is what lies around them.
    CHECK(matrices_fetch(card, 0, &on_a) && matrices_fetch(card, 1, &on_b));
    card_free(card, out);
    matrices_off(card, &on_b);
    matrices_off(card, &on_a);
    CHECK(card->failure == 0);
}

// Many products by one program: the products of the model one at a time,
// and pairs of matrices of the numbers of vectors around those of a tile
// and of a block, of one group and of several, one pair and many.
static void test_card_many(struct card *card)
{
    static const size_t shapes[][4] = {
        // The pairs, the vectors of the two matrices, and their length.
        {1, 1, 1, 64},     {3, 5, 7, 64},      {4, 64, 32, 64},  {2, 65, 33, 128},
        {5, 64, 64, 64},   {2, 129, 65, 192},  {9, 32, 16, 64},  {3, 31, 100, 320},
        {33, 1, 1, 64},    {16, 64, 64, 64},   {2, 129, 129, 832}, {7, 17, 15, 64},
        {4, 63, 31, 128},  {0, 5, 5, 64},      {3, 0, 5, 64},    {3, 5, 0, 64},
    };

    for (size_t c = 0; c < COUNT(nvfp4_multiplied); c++) {
        const struct nvfp4_multiplied *const multiplied = &nvfp4_multiplied[c];
        const struct nvfp4_matrix *const left = &nvfp4_matrices[multiplied->a];
        const struct nvfp4_matrix *const right = &nvfp4_matrices[multiplied->b];
        const struct nvfp4 *const a =
            draw_matrix(&first, left->number, left->rows, left->length);
        const struct nvfp4 *const b =
            draw_matrix(&second, right->number, right->rows, right->length);
        const size_t count = a->rows * b->rows;
        struct on_matrices on_a;
        struct on_matrices on_b;
        struct card_memory out = {0};

        if (!matrices_on(card, &on_a, 1, a->rows, a->length) ||
            !matrices_on(card, &on_b, 1, b->rows, b->length) ||
            !card_allocate(card, &out, count * sizeof(float) + 4)) {
            CHECK(false);
            return;
        }
        CHECK(nvfp4_card_put_at(card, &on_a.matrices, 0, a));
        CHECK(nvfp4_card_put_at(card, &on_b.matrices, 0, b));
        CHECK(nvfp4_card_products(card, out, &on_a.matrices, &on_b.matrices));
        CHECK(card_read(card, card_floats, out, count * sizeof(float)));
        check_floats_digest(card_floats, count, multiplied->product);
        card_free(card, out);
        matrices_off(card, &on_b);
        matrices_off(card, &on_a);
    }
    for (size_t s = 0; s < COUNT(shapes); s++) {
        card_many_checked(card, shapes[s][0], shapes[s][1], shapes[s][2], shapes[s][3],
                          (uint8_t)(100 + 7 * s));
    }
    CHECK(card->failure == 0);
}

// Starts what makes matrices of floats in one of the three ways, the
// exponents first, on pieces that the caller names.
static bool card_make(struct card *card, const struct nvfp4_card_matrices *to,
                      struct card_memory values, struct card_memory spare, enum way way,
                      bool turned, const uint8_t key[static NVFP4_KEY_BYTES], uint64_t number,
                      uint64_t step)
{
    if (!nvfp4_card_exponents(card, to->exponents, values, to->count, to->rows * to->length,
                              spare)) {
        return false;
    }
    if (way == NEAREST) {
        return nvfp4_card_quantize(card, to, values, turned);
    }
    if (way == BOTH_WAYS) {
        return nvfp4_card_quantize_transposable(card, to, values);
    }
    return nvfp4_card_quantize_random(card, to, values, turned, key, number, step);
}

// A piece between pages that may not be touched, as a piece of a card
// whose memory is memory of this process.
static struct card_memory fenced_piece(struct check_piece *piece, size_t bytes, bool before)
{
    *piece = check_piece(bytes, before);
    return (struct card_memory){(uintptr_t)piece->at, bytes};
}

// Matrices of floats, their values and their transposes, made between
// pages that may not be touched: the same bytes as in pieces of the card,
// which the tests above set against the processor, and nothing read or
// written beside the floats, the matrices, the exponents and the spare
// memory.
static void card_made_fenced(struct card *card, const float *values, size_t count, size_t rows,
                             size_t length, enum way way, bool turned)
{
    enum : size_t { VALUES, MATRICES, EXPONENTS, SPARE, FLOATS, ACROSS, PIECES };
    const size_t all = count * rows * length * sizeof(float);
    const size_t bytes = count * nvfp4_card_bytes(rows, length);
    const size_t words = count * sizeof(int32_t);
    const size_t work = nvfp4_card_exponents_bytes(count, rows * length);
    struct on_matrices on;
    struct on_matrices across = {0};
    struct card_memory on_values = {0};
    struct card_memory on_floats = {0};
    struct card_memory spare = {0};
    uint8_t key[NVFP4_KEY_BYTES];

    fill_pattern(key, sizeof key);
    if (!matrices_on(card, &on, count, rows, length) || !card_allocate(card, &on_values, all) ||
        !card_allocate(card, &on_floats, all) || !card_allocate(card, &spare, work + 4) ||
        !card_write(card, on_values, values, all) ||
        (way == BOTH_WAYS && !matrices_on(card, &across, count, length, rows))) {
        CHECK(false);
        return;
    }
    across.matrices.exponents = on.matrices.exponents;
    CHECK(card_make(card, &on.matrices, on_values, spare, way, turned, key, 77, 5));
    CHECK(nvfp4_card_values(card, on_floats, &on.matrices, turned));
    CHECK(way != BOTH_WAYS || nvfp4_card_transpose(card, &across.matrices, &on.matrices));
    CHECK(matrices_fetch(card, 0, &on));
    CHECK(card_read(card, many_got, on_floats, all));
    // A transpose takes the bytes of its matrix: both are whole records.
    CHECK(way != BOTH_WAYS || card_read(card, many_bytes[1], across.matrices.memory, bytes));

    for (size_t before = 0; before < 2; before++) {
        struct check_piece pieces[PIECES];
        const struct card_memory of_values = fenced_piece(&pieces[VALUES], all, before != 0);
        const struct nvfp4_card_matrices made = {
            .memory = fenced_piece(&pieces[MATRICES], bytes, before != 0),
            .exponents = fenced_piece(&pieces[EXPONENTS], words, before != 0),
            .count = count,
            .rows = rows,
            .length = length,
        };
        const struct card_memory of_spare = fenced_piece(&pieces[SPARE], work, before != 0);
        const struct card_memory of_floats = fenced_piece(&pieces[FLOATS], all, before != 0);
        const struct nvfp4_card_matrices made_across = {
            .memory = fenced_piece(&pieces[ACROSS], way == BOTH_WAYS ? bytes : 0, before != 0),
            .exponents = made.exponents,
            .count = count,
            .rows = length,
            .length = rows,
        };

        memcpy(pieces[VALUES].at, values, all);
        CHECK(card_make(card, &made, of_values, of_spare, way, turned, key, 77, 5));
        CHECK(nvfp4_card_values(card, of_floats, &made, turned));
        CHECK(way != BOTH_WAYS || nvfp4_card_transpose(card, &made_across, &made));
        CHECK(card_wait(card));
        CHECK(memcmp(pieces[MATRICES].at, many_bytes[0] + GUARD, bytes) == 0);
        CHECK(memcmp(pieces[EXPONENTS].at, many_exponents[0] + GUARD, words) == 0);
        CHECK(memcmp(pieces[FLOATS].at, many_got, all) == 0);
        CHECK(memcmp(pieces[VALUES].at, values, all) == 0);
        CHECK(way != BOTH_WAYS || memcmp(pieces[ACROSS].at, many_bytes[1], bytes) == 0);
        for (size_t i = 0; i < PIECES; i++) {
            check_piece_free(&pieces[i]);
        }
    }
    if (way == BOTH_WAYS) {
        matrices_off(card, &across);
    }
    card_free(card, spare);
    card_free(card, on_floats);
    card_free(card, on_values);
    matrices_off(card, &on);
    CHECK(card->failure == 0);
}

// The same for many products and for the values of chosen vectors: the
// matrices, their exponents, the numbers of the chosen and the floats that
// are written lie between pages that may not be touched, and the floats
// are those of the processor.
static void card_read_fenced(struct card *card, size_t count, size_t rows_a, size_t rows_b,
                             size_t length, uint8_t number)
{
    enum : size_t { A, A_EXPONENTS, B, B_EXPONENTS, PRODUCTS, WHICH, CHOSEN, PIECES };
    enum : size_t { VECTORS = 37 };
    const size_t products = count * rows_a * rows_b * sizeof(float);
    const size_t chosen = VECTORS * length * sizeof(float);
    struct on_matrices on_a;
    struct on_matrices on_b;
    uint32_t which[VECTORS];

    assert(count * rows_a * rows_b <= MANY_FLOATS && (rows_a + VECTORS) * length <= MANY_FLOATS);
    if (!matrices_on(card, &on_a, count, rows_a, length) ||
        !matrices_on(card, &on_b, count, rows_b, length)) {
        CHECK(false);
        return;
    }
    for (size_t m = 0; m < count; m++) {
        const struct nvfp4 *const a =
            draw_matrix(&first, (uint8_t)(number + 2 * m), rows_a, length);
        const struct nvfp4 *const b =
            draw_matrix(&second, (uint8_t)(number + 2 * m + 1), rows_b, length);

        nvfp4_product(many_values + m * rows_a * rows_b, a, b);
        CHECK(nvfp4_card_put_at(card, &on_a.matrices, m, a));
        CHECK(nvfp4_card_put_at(card, &on_b.matrices, m, b));
    }
    // The vectors that are chosen of the last of the first matrices, which
    // is still in its slot: the first, the last, and others, some of them
    // more than once.
    nvfp4_values(many_floats, &first.matrix);
    for (size_t i = 0; i < VECTORS; i++) {
        which[i] = (uint32_t)(i == 0 ? 0 : i == 1 ? rows_a - 1 : i * 7919 % rows_a);
        memcpy(many_floats + (rows_a + i) * length, many_floats + which[i] * length,
               length * sizeof(float));
    }
    for (size_t before = 0; before < 2; before++) {
        struct check_piece pieces[PIECES];
        const struct nvfp4_card_matrices a = {
            .memory = fenced_piece(&pieces[A], on_a.matrices.memory.bytes, before != 0),
            .exponents = fenced_piece(&pieces[A_EXPONENTS], on_a.matrices.exponents.bytes,
                                      before != 0),
            .count = count,
            .rows = rows_a,
            .length = length,
        };
        const struct nvfp4_card_matrices b = {
            .memory = fenced_piece(&pieces[B], on_b.matrices.memory.bytes, before != 0),
            .exponents = fenced_piece(&pieces[B_EXPONENTS], on_b.matrices.exponents.bytes,
                                      before != 0),
            .count = count,
            .rows = rows_b,
            .length = length,
        };
        const struct card_memory of_products = fenced_piece(&pieces[PRODUCTS], products,
                                                            before != 0);
        const struct card_memory of_which = fenced_piece(&pieces[WHICH], sizeof which,
                                                         before != 0);
        const struct card_memory of_chosen = fenced_piece(&pieces[CHOSEN], chosen, before != 0);
        // The last of the first matrices by itself, with its exponent.
        const size_t each = nvfp4_card_bytes(rows_a, length);
        const struct nvfp4_card_matrices last = {
            .memory = card_part(a.memory, (count - 1) * each, each),
            .exponents = card_part(a.exponents, (count - 1) * sizeof(int32_t), sizeof(int32_t)),
            .count = 1,
            .rows = rows_a,
            .length = length,
        };

        // The records and the exponents, as the card holds them.
        CHECK(card_read(card, pieces[A].at, on_a.matrices.memory, a.memory.bytes));
        CHECK(card_read(card, pieces[A_EXPONENTS].at, on_a.matrices.exponents,
                        a.exponents.bytes));
        CHECK(card_read(card, pieces[B].at, on_b.matrices.memory, b.memory.bytes));
        CHECK(card_read(card, pieces[B_EXPONENTS].at, on_b.matrices.exponents,
                        b.exponents.bytes));
        memcpy(pieces[WHICH].at, which, sizeof which);
        CHECK(nvfp4_card_products(card, of_products, &a, &b));
        CHECK(nvfp4_card_values_of(card, of_chosen, &last, of_which, VECTORS));
        CHECK(card_wait(card));
        CHECK(memcmp(pieces[PRODUCTS].at, many_values, products) == 0);
        CHECK(memcmp(pieces[CHOSEN].at, many_floats + rows_a * length, chosen) == 0);
        for (size_t i = 0; i < PIECES; i++) {
            check_piece_free(&pieces[i]);
        }
    }
    matrices_off(card, &on_b);
    matrices_off(card, &on_a);
    CHECK(card->failure == 0);
}

// The programs that make matrices and that multiply many read nothing but
// what they are given and write nothing but their results, as the products
// above: where the memory of the card is memory of this process, their
// pieces lie between pages that may not be touched. The shapes are such
// that a block has threads without a record, without a vector and with
// all of them, an array of floats one piece, several, and pieces of
// pieces, and the last piece fewer floats than the others.
static void test_card_made_fenced(struct card *card)
{
    static const size_t shapes[][3] = {
        {1, 1, 64},   {3, 5, 64},    {2, 33, 128}, {5, 7, 64},   {1, 100, 320},
        {2, 31, 192}, {1, 3, 16448}, {7, 1, 64},
    };
    static const size_t squares[][3] = {{1, 64, 64}, {3, 64, 128}, {2, 128, 64}, {5, 64, 64}};
    static const size_t pairs[][4] = {
        {1, 1, 1, 64},    {3, 5, 7, 64},  {2, 65, 33, 128}, {5, 64, 64, 64},
        {2, 97, 17, 192}, {4, 33, 65, 64}, {7, 40, 31, 64},
    };

    for (size_t s = 0; s < COUNT(shapes); s++) {
        draw_many(many_floats, shapes[s][0], shapes[s][1] * shapes[s][2], 40 + s);
        for (size_t turned = 0; turned < 2; turned++) {
            card_made_fenced(card, many_floats, shapes[s][0], shapes[s][1], shapes[s][2], NEAREST,
                             turned != 0);
            card_made_fenced(card, many_floats, shapes[s][0], shapes[s][1], shapes[s][2],
                             AT_RANDOM, turned != 0);
        }
    }
    for (size_t s = 0; s < COUNT(squares); s++) {
        draw_many(many_floats, squares[s][0], squares[s][1] * squares[s][2], 60 + s);
        card_made_fenced(card, many_floats, squares[s][0], squares[s][1], squares[s][2],
                         BOTH_WAYS, false);
    }
    for (size_t s = 0; s < COUNT(pairs); s++) {
        card_read_fenced(card, pairs[s][0], pairs[s][1], pairs[s][2], pairs[s][3],
                         (uint8_t)(30 + 16 * s));
    }
}

// Matrices of floats that lie more than 4 GiB into their piece, and
// matrices that lie that far into theirs: what a card makes there, and
// what it makes of that, are the processor's bytes, as are the first, which
// a card that counted a place in 32 bits would write over. Only a card
// that gives pieces that large shows it.
//
// The floats are those of three small matrices, over and over, so every
// matrix is one of three. Of 62500 matrices of five vectors, which take a
// record for every group as 32 vectors would, the floats and the records
// both reach past 4 GiB. The same records are then taken as other
// matrices: as one of two million vectors, of which each 32nd and the four
// after it are vectors of the small ones and the others zeros, for the
// values of chosen vectors; and eighteen at a time as matrices of 576
// vectors, each multiplied with itself by one program, whose products
// reach past 4 GiB as well. The floats are also taken as matrices of 64
// vectors, to be made both ways and transposed. Of everything the first is
// read back, the last, and what lies around the place 4 GiB in.
static void test_card_made_far(struct card *card)
{
    enum : size_t {
        ROWS = 5,
        LENGTH = 4096,
        EACH = ROWS * LENGTH,
        KINDS = 3,
        COUNT_OF = 62500,
        // The floats that pass to the card at a time: those of the three
        // matrices 87 times.
        CHUNK = 87 * KINDS * EACH,
        // The bytes of a matrix on the card: a record for each of its 64
        // groups.
        BYTES = 64 * 1152,
        // The matrices of 64 vectors that the floats are.
        SQUARE_EACH = NVFP4_GROUP * LENGTH,
        SQUARES = 4882,
        // The matrices that are multiplied, each eighteen of the small
        // ones, and their vectors.
        TOGETHER = 18,
        PAIRS = 3472,
        VECTORS = TOGETHER * NVFP4_CARD_VECTORS,
        PRODUCT = VECTORS * VECTORS,
        // The vectors that are chosen of each matrix that is read back:
        // its five, and one that it has not.
        OF_EACH = ROWS + 1,
    };
    // The matrices that are read back: the place 4 GiB into the floats
    // lies in the second of those from the middle, and the place 4 GiB
    // into the records in the second of those after them.
    static const size_t chosen[] = {0,     1,     2,     52427, 52428, 52429,
                                    58253, 58254, 58255, 62497, 62498, 62499};
    static const size_t chosen_squares[] = {0, 1, 4095, 4096, 4097, 4880, 4881};
    static const size_t chosen_pairs[] = {0, 1, 3235, 3236, 3237, 3470, 3471};
    static const uint8_t lows[KINDS] = {100, 118, 131};
    static uint32_t numbers[COUNT(chosen) * OF_EACH];
    const size_t all = (size_t)COUNT_OF * EACH * sizeof(float);
    // What the exponents of the matrices of five vectors take is more than
    // those of the matrices of 64 do.
    const size_t work = nvfp4_card_exponents_bytes(COUNT_OF, EACH);
    const uint64_t number = UINT64_C(0x0123456789abcdef);
    const uint64_t step = UINT64_C(0x100000001);
    struct nvfp4_card_matrices made = {.count = COUNT_OF, .rows = ROWS, .length = LENGTH};
    struct nvfp4_card_matrices squares = {
        .count = SQUARES, .rows = NVFP4_GROUP, .length = LENGTH};
    struct nvfp4_card_matrices across = {
        .count = SQUARES, .rows = LENGTH, .length = NVFP4_GROUP};
    struct card_memory on_floats = {0};
    struct card_memory on_results = {0};
    struct card_memory spare = {0};
    struct card_memory on_which = {0};
    struct card_memory on_chosen = {0};
    struct exact small[KINDS];
    uint8_t key[NVFP4_KEY_BYTES];
    bool same = true;

    static_assert(BYTES == 32 * (LENGTH / 2 + LENGTH / NVFP4_BLOCK));
    static_assert((size_t)CHUNK <= MANY_FLOATS &&
                  (KINDS + COUNT(chosen) * OF_EACH) * EACH <= MANY_FLOATS);
    static_assert(52428 * EACH * sizeof(float) < UINT64_C(1) << 32 &&
                  52429 * EACH * sizeof(float) > UINT64_C(1) << 32);
    static_assert(58254 * BYTES < UINT64_C(1) << 32 && 58255 * BYTES > UINT64_C(1) << 32);
    // The matrices of 64 vectors are within the floats, and the place
    // 4 GiB in is where one of them begins.
    static_assert(SQUARES * SQUARE_EACH <= COUNT_OF * EACH &&
                  4096 * SQUARE_EACH * sizeof(float) == UINT64_C(1) << 32);
    // The matrices that are multiplied are within the records, a product
    // takes as many bytes as its matrix, and the place 4 GiB in lies in
    // the second of those from the middle of either.
    static_assert(PAIRS * TOGETHER <= COUNT_OF && PRODUCT * sizeof(float) == TOGETHER * BYTES);
    static_assert(3236 * PRODUCT * sizeof(float) < UINT64_C(1) << 32 &&
                  3237 * PRODUCT * sizeof(float) > UINT64_C(1) << 32);
    static_assert((size_t)PRODUCT <= MANY_FLOATS && KINDS * ROWS <= ROWS_MAX);
    assert(work >= nvfp4_card_exponents_bytes(SQUARES, SQUARE_EACH));

    fill_pattern(key, sizeof key);
    if (!card_allocate(card, &on_floats, all) ||
        !card_allocate(card, &made.memory, (size_t)COUNT_OF * BYTES) ||
        !card_allocate(card, &on_results, all) ||
        !card_allocate(card, &squares.memory, (size_t)SQUARES * 2 * BYTES) ||
        !card_allocate(card, &across.memory, (size_t)SQUARES * 2 * BYTES)) {
        CHECK(card->failure == 0);
        printf("skip the matrices beyond 4 GiB on %s: it has no pieces that large\n", card->name);
        card_free(card, across.memory);
        card_free(card, squares.memory);
        card_free(card, on_results);
        card_free(card, made.memory);
        card_free(card, on_floats);
        return;
    }
    if (!card_allocate(card, &made.exponents, COUNT_OF * sizeof(int32_t)) ||
        !card_allocate(card, &squares.exponents, SQUARES * sizeof(int32_t)) ||
        !card_allocate(card, &spare, work) ||
        !card_allocate(card, &on_which, sizeof numbers) ||
        !card_allocate(card, &on_chosen, sizeof numbers / 4 * LENGTH * sizeof(float))) {
        CHECK(false);
        return;
    }
    across.exponents = squares.exponents;

    // The floats, and what the processor makes of the three matrices: the
    // matrices, and their values behind the floats.
    for (size_t kind = 0; kind < KINDS; kind++) {
        draw_floats(many_floats + kind * EACH, EACH, (uint8_t)(70 + kind), lows[kind], 12, 10);
    }
    for (size_t i = KINDS * EACH; i < CHUNK; i++) {
        many_floats[i] = many_floats[i - KINDS * EACH];
    }
    for (size_t at = 0; at < all; at += CHUNK * sizeof(float)) {
        const size_t bytes = all - at < CHUNK * sizeof(float) ? all - at : CHUNK * sizeof(float);

        CHECK(card_write(card, card_part(on_floats, at, bytes), many_floats, bytes));
    }
    for (size_t kind = 0; kind < KINDS; kind++) {
        small[kind] = exact_copy(quantize_checked(&first, ROWS, LENGTH, many_floats + kind * EACH));
        nvfp4_values(many_values + kind * EACH, &small[kind].matrix);
    }
    CHECK(small[0].matrix.exponent != small[1].matrix.exponent &&
          small[1].matrix.exponent != small[2].matrix.exponent);

    // To the nearest, and the values of that.
    CHECK(card_make(card, &made, on_floats, spare, NEAREST, false, key, 0, 0));
    CHECK(nvfp4_card_values(card, on_results, &made, false));
    for (size_t c = 0; c < COUNT(chosen); c++) {
        const size_t m = chosen[c];
        struct nvfp4 *const back = shape(&third, ROWS, LENGTH);

        CHECK(nvfp4_card_get_at(card, back, &made, m));
        same &= same_matrix(back, &small[m % KINDS].matrix);
        CHECK(card_read(card, many_got,
                        card_part(on_results, m * EACH * sizeof(float), EACH * sizeof(float)),
                        EACH * sizeof(float)));
        same &= memcmp(many_got, many_values + m % KINDS * EACH, EACH * sizeof(float)) == 0;
        // The floats are as they were.
        CHECK(card_read(card, many_got,
                        card_part(on_floats, m * EACH * sizeof(float), EACH * sizeof(float)),
                        EACH * sizeof(float)));
        same &= memcmp(many_got, many_floats + m % KINDS * EACH, EACH * sizeof(float)) == 0;
    }
    CHECK(same);

    // The values of chosen vectors of the one matrix that the records are.
    // It has the exponent of the first small matrix, whichever of them a
    // vector is from.
    const struct nvfp4_card_matrices one = {
        made.memory, made.exponents, 1, COUNT_OF * NVFP4_CARD_VECTORS, LENGTH};
    float *const expected = many_values + KINDS * EACH;

    for (size_t c = 0; c < COUNT(chosen); c++) {
        for (size_t j = 0; j < OF_EACH; j++) {
            float *const values = expected + (c * OF_EACH + j) * LENGTH;

            store32_le((uint8_t *)&numbers[c * OF_EACH + j],
                       (uint32_t)(chosen[c] * NVFP4_CARD_VECTORS + j));
            memset(values, 0, LENGTH * sizeof(float));
            if (j < ROWS) {
                struct nvfp4 vector = row_of(&small[chosen[c] % KINDS].matrix, j);

                vector.exponent = small[0].matrix.exponent;
                nvfp4_values(values, &vector);
            }
        }
    }
    CHECK(card_write(card, on_which, numbers, sizeof numbers));
    CHECK(nvfp4_card_values_of(card, on_chosen, &one, on_which, COUNT(numbers)));
    CHECK(card_read(card, many_got, on_chosen, COUNT(numbers) * LENGTH * sizeof(float)));
    CHECK(memcmp(many_got, expected, COUNT(numbers) * LENGTH * sizeof(float)) == 0);

    // The products of the records as matrices of 576 vectors, each with
    // itself: a sum of two vectors of the small matrices where both
    // vectors are such, and of nothing elsewhere. A product has the
    // exponents that lie at its number, those of one small matrix.
    const struct nvfp4_card_matrices pairs = {
        made.memory, made.exponents, PAIRS, VECTORS, LENGTH};
    struct nvfp4 *const fifteen = shape(&second, KINDS * ROWS, LENGTH);

    for (size_t kind = 0; kind < KINDS; kind++) {
        memcpy(second.elements + nvfp4_elements_bytes(kind * ROWS, LENGTH),
               small[kind].matrix.elements, nvfp4_elements_bytes(ROWS, LENGTH));
        memcpy(second.scales + nvfp4_scales_bytes(kind * ROWS, LENGTH), small[kind].matrix.scales,
               nvfp4_scales_bytes(ROWS, LENGTH));
    }
    fifteen->exponent = 0;
    nvfp4_sums(sums, fifteen, fifteen);
    CHECK(nvfp4_card_products(card, on_results, &pairs, &pairs));
    same = true;
    for (size_t c = 0; c < COUNT(chosen_pairs); c++) {
        const size_t p = chosen_pairs[c];
        const int exponent = 2 * small[p % KINDS].matrix.exponent - 20;

        CHECK(card_read(card, many_got,
                        card_part(on_results, p * PRODUCT * sizeof(float),
                                  PRODUCT * sizeof(float)),
                        PRODUCT * sizeof(float)));
        for (size_t i = 0; i < PRODUCT; i++) {
            const size_t row = i / VECTORS;
            const size_t column = i % VECTORS;
            const size_t a = (p * TOGETHER + row / NVFP4_CARD_VECTORS) % KINDS * ROWS +
                             row % NVFP4_CARD_VECTORS;
            const size_t b = (p * TOGETHER + column / NVFP4_CARD_VECTORS) % KINDS * ROWS +
                             column % NVFP4_CARD_VECTORS;
            const bool both = row % NVFP4_CARD_VECTORS < ROWS &&
                              column % NVFP4_CARD_VECTORS < ROWS;

            same &= bits_of(many_got[i]) ==
                    (both ? bits_of(nvfp4_float(sums[a * KINDS * ROWS + b], exponent)) : 0);
        }
    }
    CHECK(same);

    // At random, the other way round: each matrix under a number of its
    // own.
    CHECK(card_make(card, &made, on_floats, spare, AT_RANDOM, true, key, number, step));
    same = true;
    for (size_t c = 0; c < COUNT(chosen); c++) {
        const size_t m = chosen[c];
        const struct nvfp4 *const wanted = random_checked(
            &first, ROWS, LENGTH, turned_of(many_floats + m % KINDS * EACH, ROWS, LENGTH), key,
            number + m * step);
        struct nvfp4 *const back = shape(&third, ROWS, LENGTH);

        CHECK(nvfp4_card_get_at(card, back, &made, m));
        same &= same_matrix(back, wanted);
    }
    CHECK(same);

    // Both ways, and the transposes: the floats as matrices of 64 vectors,
    // which begin at other places of the three small ones from one to the
    // next.
    CHECK(card_make(card, &squares, on_floats, spare, BOTH_WAYS, false, key, 0, 0));
    CHECK(nvfp4_card_transpose(card, &across, &squares));
    same = true;
    for (size_t c = 0; c < COUNT(chosen_squares); c++) {
        const size_t s = chosen_squares[c];

        for (size_t i = 0; i < SQUARE_EACH; i++) {
            floats[i] = many_floats[(s * SQUARE_EACH + i) % (KINDS * EACH)];
        }
        const struct nvfp4 *const wanted = transposable_checked(&first, NVFP4_GROUP, LENGTH,
                                                                floats);
        struct nvfp4 *const turned = shape(&second, LENGTH, NVFP4_GROUP);
        struct nvfp4 *back = shape(&third, NVFP4_GROUP, LENGTH);

        nvfp4_transpose(turned, wanted);
        CHECK(nvfp4_card_get_at(card, back, &squares, s));
        same &= same_matrix(back, wanted);
        back = shape(&third, LENGTH, NVFP4_GROUP);
        CHECK(nvfp4_card_get_at(card, back, &across, s));
        same &= same_matrix(back, turned);
    }
    CHECK(same);

    for (size_t kind = 0; kind < KINDS; kind++) {
        exact_free(&small[kind]);
    }
    card_free(card, on_chosen);
    card_free(card, on_which);
    card_free(card, spare);
    card_free(card, squares.exponents);
    card_free(card, made.exponents);
    card_free(card, across.memory);
    card_free(card, squares.memory);
    card_free(card, on_results);
    card_free(card, made.memory);
    card_free(card, on_floats);
    CHECK(card->failure == 0);
}

// The calls for many products and for matrices that a card makes itself
// which are refused, each for one thing that is amiss, beside the calls
// that are not. They reach no driver either: the card is one that has
// failed, which answers false whatever it is asked.
enum made_call {
    MADE_PUT,
    MADE_GET,
    MADE_PRODUCTS,
    MADE_EXPONENTS,
    MADE_QUANTIZE,
    MADE_RANDOM,
    MADE_VALUES,
    MADE_CHOSEN,
    MADE_BOTH_WAYS,
    MADE_TRANSPOSE,
    MADE_CALLS,
};

struct on_made {
    enum made_call call;
    struct card card;
    struct nvfp4 matrix;
    // The matrices of a call, and the second ones: those of a product, and
    // the transposes.
    struct nvfp4_card_matrices a;
    struct nvfp4_card_matrices b;
    // The floats of a call: its products, or the floats of its matrices.
    struct card_memory floats;
    struct card_memory spare;
    struct card_memory which;
    size_t index;
    // For the exponents: the arrays, and the floats of each.
    size_t count;
    size_t each;
    size_t chosen;
};

static void run_made(void *argument)
{
    static const uint8_t key[NVFP4_KEY_BYTES] = {1, 2, 3};
    struct on_made *const on = argument;
    bool answered;

    switch (on->call) {
    case MADE_PUT:
        answered = nvfp4_card_put_at(&on->card, &on->a, on->index, &on->matrix);
        break;
    case MADE_GET:
        answered = nvfp4_card_get_at(&on->card, &on->matrix, &on->a, on->index);
        break;
    case MADE_PRODUCTS:
        answered = nvfp4_card_products(&on->card, on->floats, &on->a, &on->b);
        break;
    case MADE_EXPONENTS:
        answered = nvfp4_card_exponents(&on->card, on->a.exponents, on->floats, on->count,
                                        on->each, on->spare);
        break;
    case MADE_QUANTIZE:
        answered = nvfp4_card_quantize(&on->card, &on->a, on->floats, false);
        break;
    case MADE_RANDOM:
        answered = nvfp4_card_quantize_random(&on->card, &on->a, on->floats, true, key, 5, 7);
        break;
    case MADE_VALUES:
        answered = nvfp4_card_values(&on->card, on->floats, &on->a, true);
        break;
    case MADE_CHOSEN:
        answered = nvfp4_card_values_of(&on->card, on->floats, &on->a, on->which, on->chosen);
        break;
    case MADE_BOTH_WAYS:
        answered = nvfp4_card_quantize_transposable(&on->card, &on->a, on->floats);
        break;
    default:
        answered = nvfp4_card_transpose(&on->card, &on->b, &on->a);
        break;
    }
    if (answered) {
        abort();
    }
}

// Matrices of a shape at an address, in the bytes that they take, with
// their exponents at another.
static struct nvfp4_card_matrices made_at(uint64_t address, uint64_t exponents, size_t count,
                                          size_t rows, size_t length)
{
    return (struct nvfp4_card_matrices){
        {address, count * nvfp4_card_bytes(rows, length)},
        {exponents, count * sizeof(int32_t)},
        count,
        rows,
        length,
    };
}

// Whether a call is taken as it is, and refused with a member of it
// changed: the member is set, the call made, and the member put back.
#define REFUSED_WITH(on, member, value)                                                       \
    do {                                                                                      \
        struct on_made changed_ = *(on);                                                      \
                                                                                              \
        changed_.member = (value);                                                            \
        CHECK(check_aborts(run_made, &changed_));                                             \
    } while (false)

static void test_card_made_refused(void)
{
    enum : size_t { ROWS = 33, FEW = 5, LENGTH = 128, COUNT_OF = 3, CHOSEN = 10 };
    enum : uint64_t {
        AT_A = UINT64_C(1) << 12,
        AT_A_EXPONENTS = UINT64_C(1) << 16,
        AT_B_EXPONENTS = UINT64_C(1) << 17,
        AT_B = UINT64_C(1) << 20,
        AT_FLOATS = UINT64_C(1) << 21,
        AT_SPARE = UINT64_C(1) << 22,
        AT_WHICH = UINT64_C(1) << 23,
        // Where large pieces lie apart from each other.
        FAR_A = UINT64_C(1) << 40,
        FAR_B = UINT64_C(1) << 44,
        FAR_SPARE = UINT64_C(1) << 45,
        FAR_FLOATS = UINT64_C(1) << 48,
    };
    const struct on_made base = {
        .card = {.failure = 1, .threads = CARD_THREADS},
        .matrix = *draw_matrix(&first, 23, ROWS, LENGTH),
        .a = made_at(AT_A, AT_A_EXPONENTS, COUNT_OF, ROWS, LENGTH),
        .b = made_at(AT_B, AT_B_EXPONENTS, COUNT_OF, FEW, LENGTH),
        .index = COUNT_OF - 1,
    };
    struct on_made on;

    static_assert(NVFP4_CARD_ROWS_MAX == 4294967232 && CARD_BLOCKS == 2147483647);
    static_assert(NVFP4_LENGTH_MAX == 524288);

    // A matrix as one of many: one that there is none of, among matrices
    // that have not the memory for all of them, and one of other sizes
    // than they have.
    for (size_t way = 0; way < 2; way++) {
        on = base;
        on.call = way == 0 ? MADE_PUT : MADE_GET;
        CHECK(!check_aborts(run_made, &on));
        REFUSED_WITH(&on, index, COUNT_OF);
        // Also where the memory has room for one more.
        on.a = made_at(AT_A, AT_A_EXPONENTS, COUNT_OF + 1, ROWS, LENGTH);
        on.a.count = COUNT_OF;
        CHECK(!check_aborts(run_made, &on));
        REFUSED_WITH(&on, index, COUNT_OF);
        on.a = base.a;
        REFUSED_WITH(&on, a.memory.bytes, on.a.memory.bytes - 1);
        REFUSED_WITH(&on, a.exponents.bytes, on.a.exponents.bytes - 1);
        REFUSED_WITH(&on, a.exponents.address, on.a.exponents.address + 2);
        REFUSED_WITH(&on, matrix.rows, ROWS - 1);
        REFUSED_WITH(&on, matrix.length, LENGTH - NVFP4_GROUP);
    }

    // Many products: matrices of two numbers or of two lengths; either
    // kind without its memory, or with exponents where no word lies;
    // floats where none lies, without room for all of them, and over each
    // of the four pieces that are read.
    on = base;
    on.call = MADE_PRODUCTS;
    on.floats = (struct card_memory){AT_FLOATS, COUNT_OF * ROWS * FEW * sizeof(float)};
    CHECK(!check_aborts(run_made, &on));
    REFUSED_WITH(&on, b.count, COUNT_OF - 1);
    REFUSED_WITH(&on, b.length, LENGTH - NVFP4_GROUP);
    REFUSED_WITH(&on, a.memory.bytes, on.a.memory.bytes - 1);
    REFUSED_WITH(&on, a.exponents.bytes, on.a.exponents.bytes - 1);
    REFUSED_WITH(&on, a.exponents.address, on.a.exponents.address + 2);
    REFUSED_WITH(&on, b.memory.bytes, on.b.memory.bytes - 1);
    REFUSED_WITH(&on, b.exponents.bytes, on.b.exponents.bytes - 1);
    REFUSED_WITH(&on, b.exponents.address, on.b.exponents.address + 2);
    REFUSED_WITH(&on, floats.address, AT_FLOATS + 2);
    REFUSED_WITH(&on, floats.bytes, on.floats.bytes - 1);
    REFUSED_WITH(&on, floats.address, AT_A + 4);
    REFUSED_WITH(&on, floats.address, AT_B + 4);
    REFUSED_WITH(&on, floats.address, AT_A_EXPONENTS + 8 - on.floats.bytes);
    REFUSED_WITH(&on, floats.address, AT_B_EXPONENTS + 8);
    // Floats that end where the first matrices begin, and floats that
    // begin where they end, are over nothing.
    on.floats.address = AT_A - on.floats.bytes;
    CHECK(!check_aborts(run_made, &on));
    on.floats.address = AT_A + on.a.memory.bytes;
    CHECK(!check_aborts(run_made, &on));
    // Nor are floats over matrices of vectors without elements, which
    // take no memory: the first, and then the second.
    on.floats.address = AT_FLOATS;
    on.a = made_at(AT_FLOATS + 4, AT_A_EXPONENTS, COUNT_OF, ROWS, 0);
    on.b = made_at(AT_B, AT_B_EXPONENTS, COUNT_OF, FEW, 0);
    CHECK(!check_aborts(run_made, &on));
    on.a = made_at(AT_A, AT_A_EXPONENTS, COUNT_OF, ROWS, 0);
    on.b = made_at(AT_FLOATS + 4, AT_B_EXPONENTS, COUNT_OF, FEW, 0);
    CHECK(!check_aborts(run_made, &on));
    // Products of nothing need no memory.
    on.floats.bytes = 0;
    on.a.count = on.b.count = 0;
    CHECK(!check_aborts(run_made, &on));
    // A vector more than a card numbers, in either matrix.
    on = base;
    on.call = MADE_PRODUCTS;
    on.a = made_at(FAR_A, AT_A_EXPONENTS, 1, NVFP4_CARD_ROWS_MAX + 1, NVFP4_GROUP);
    on.b = made_at(FAR_B, AT_B_EXPONENTS, 1, 1, NVFP4_GROUP);
    on.floats = (struct card_memory){FAR_FLOATS, (NVFP4_CARD_ROWS_MAX + 1) * sizeof(float)};
    CHECK(check_aborts(run_made, &on));
    on.a.rows = NVFP4_CARD_ROWS_MAX;
    CHECK(!check_aborts(run_made, &on));
    on.a = made_at(FAR_B, AT_B_EXPONENTS, 1, 1, NVFP4_GROUP);
    on.b = made_at(FAR_A, AT_A_EXPONENTS, 1, NVFP4_CARD_ROWS_MAX + 1, NVFP4_GROUP);
    CHECK(check_aborts(run_made, &on));
    on.b.rows = NVFP4_CARD_ROWS_MAX;
    CHECK(!check_aborts(run_made, &on));
    // More blocks than a card runs: for one product, of 46341 blocks
    // either way, and for two products of 46340 by 46340 blocks each. The
    // card is of no kind, and is asked as one of the PTX kind is: a block
    // takes 64 vectors of the first matrix and 32 of the second.
    on.a = made_at(FAR_A, AT_A_EXPONENTS, 2, 46341 * 64, NVFP4_GROUP);
    on.b = made_at(FAR_B, AT_B_EXPONENTS, 2, 46341 * 32, NVFP4_GROUP);
    on.floats = (struct card_memory){FAR_FLOATS, 2 * on.a.rows * on.b.rows * sizeof(float)};
    on.a.count = on.b.count = 1;
    CHECK(check_aborts(run_made, &on));
    on.a.rows = 46340 * 64;
    CHECK(!check_aborts(run_made, &on));
    on.a.count = on.b.count = 2;
    on.b.rows = 46340 * 32;
    CHECK(check_aborts(run_made, &on));
    on.a.count = on.b.count = 1;
    CHECK(!check_aborts(run_made, &on));
    // So many products of 2^30 blocks each that a number of 64 bits has
    // 2^30 for all their blocks, and 2^43 for the bytes of their floats:
    // of vectors without elements, whose matrices take no memory.
    on.a = made_at(FAR_A, AT_A_EXPONENTS, (UINT64_C(1) << 34) + 1, 64 << 15, 0);
    on.b = made_at(FAR_A, FAR_B, (UINT64_C(1) << 34) + 1, 32 << 15, 0);
    on.floats = (struct card_memory){FAR_FLOATS, UINT64_C(1) << 43};
    CHECK(check_aborts(run_made, &on));

    // The exponents: of arrays without floats; where no float lies, no
    // word for an exponent and none for the spare memory; without a word
    // for every exponent, without the floats, without the spare memory;
    // and with any two of the three pieces over each other.
    on = base;
    on.call = MADE_EXPONENTS;
    on.count = COUNT_OF;
    on.each = 5000;
    on.floats = (struct card_memory){AT_FLOATS, COUNT_OF * 5000 * sizeof(float)};
    on.spare = (struct card_memory){AT_SPARE, nvfp4_card_exponents_bytes(COUNT_OF, 5000)};
    CHECK(on.spare.bytes == COUNT_OF * 2 * sizeof(uint32_t));
    CHECK(!check_aborts(run_made, &on));
    REFUSED_WITH(&on, each, 0);
    REFUSED_WITH(&on, floats.address, AT_FLOATS + 2);
    REFUSED_WITH(&on, a.exponents.address, AT_A_EXPONENTS + 2);
    REFUSED_WITH(&on, spare.address, AT_SPARE + 2);
    REFUSED_WITH(&on, a.exponents.bytes, on.a.exponents.bytes - 1);
    REFUSED_WITH(&on, floats.bytes, on.floats.bytes - 1);
    REFUSED_WITH(&on, spare.bytes, on.spare.bytes - 1);
    REFUSED_WITH(&on, a.exponents.address, AT_FLOATS + 8);
    REFUSED_WITH(&on, spare.address, AT_FLOATS + 400);
    REFUSED_WITH(&on, spare.address, AT_A_EXPONENTS + 8);
    // Arrays of one piece need no spare memory, wherever none of it lies.
    on.each = 4096;
    on.floats.bytes = COUNT_OF * 4096 * sizeof(float);
    on.spare = (struct card_memory){AT_FLOATS + 8, 0};
    CHECK(!check_aborts(run_made, &on));
    // Nothing is asked for no arrays, whatever the pieces.
    on.count = 0;
    on.floats.bytes = on.spare.bytes = on.a.exponents.bytes = 0;
    CHECK(!check_aborts(run_made, &on));
    // 2^24 arrays of one float are as many blocks.
    on.count = (size_t)1 << 24;
    on.each = 1;
    on.a.exponents = (struct card_memory){FAR_A, on.count * sizeof(int32_t)};
    on.floats = (struct card_memory){FAR_FLOATS, on.count * sizeof(float)};
    CHECK(!check_aborts(run_made, &on));
    on.a.exponents.address = AT_A_EXPONENTS;
    // More blocks than a card runs: 46341 arrays of 46341 pieces each.
    on.count = 46341;
    on.each = 4096 * 46341;
    on.a.exponents.bytes = on.count * sizeof(int32_t);
    on.floats = (struct card_memory){FAR_FLOATS, on.count * on.each * sizeof(float)};
    on.spare = (struct card_memory){FAR_SPARE, nvfp4_card_exponents_bytes(on.count, on.each)};
    CHECK(check_aborts(run_made, &on));
    on.count = 46340;
    CHECK(!check_aborts(run_made, &on));
    // An array of the most floats that a number counts, and so many arrays
    // of 2^30 pieces each that a number of 64 bits has 2^30 for all their
    // pieces: with pieces of the bytes that such a number has for theirs.
    on.count = 1;
    on.each = SIZE_MAX;
    CHECK(check_aborts(run_made, &on));
    on.count = ((size_t)1 << 34) + 1;
    on.each = (size_t)4096 << 30;
    on.a.exponents = (struct card_memory){FAR_A, on.count * sizeof(int32_t)};
    on.floats = (struct card_memory){FAR_FLOATS, on.count * on.each * sizeof(float)};
    on.spare = (struct card_memory){UINT64_C(1) << 56,
                                    nvfp4_card_exponents_bytes(on.count, on.each)};
    CHECK(on.floats.bytes == UINT64_C(1) << 44 && on.spare.bytes < UINT64_C(1) << 55);
    CHECK(check_aborts(run_made, &on));

    // Matrices of floats, to the nearest and at random, and the values of
    // matrices: matrices without their memory or where no word lies, with
    // exponents that have not theirs, of a length that is no multiple of
    // 64 or beyond the longest, of more vectors than a card numbers, and
    // of more records than a word counts; floats where none lies, and too
    // few of them; and two pieces over each other, of which one is read
    // and one written.
    on = base;
    on.call = MADE_QUANTIZE;
    on.floats = (struct card_memory){AT_FLOATS, COUNT_OF * ROWS * LENGTH * sizeof(float)};
    CHECK(!check_aborts(run_made, &on));
    REFUSED_WITH(&on, a.memory.bytes, on.a.memory.bytes - 1);
    REFUSED_WITH(&on, a.exponents.bytes, on.a.exponents.bytes - 1);
    REFUSED_WITH(&on, a.exponents.address, AT_A_EXPONENTS + 2);
    REFUSED_WITH(&on, a.memory.address, AT_A + 2);
    REFUSED_WITH(&on, a.length, LENGTH - NVFP4_GROUP / 2);
    REFUSED_WITH(&on, floats.address, AT_FLOATS + 2);
    REFUSED_WITH(&on, floats.bytes, on.floats.bytes - 1);
    REFUSED_WITH(&on, floats.address, AT_A + 4);
    REFUSED_WITH(&on, a.exponents.address, AT_A + 8);
    for (size_t other = 0; other < 2; other++) {
        on.call = other == 0 ? MADE_RANDOM : MADE_VALUES;
        CHECK(!check_aborts(run_made, &on));
        REFUSED_WITH(&on, a.memory.bytes, on.a.memory.bytes - 1);
        REFUSED_WITH(&on, a.memory.address, AT_A + 2);
        REFUSED_WITH(&on, floats.address, AT_FLOATS + 2);
        REFUSED_WITH(&on, floats.bytes, on.floats.bytes - 1);
        REFUSED_WITH(&on, floats.address, AT_A + 4);
    }
    // At random the exponents are read and the matrices written, and for
    // the values the exponents are read and the floats written.
    on.call = MADE_RANDOM;
    REFUSED_WITH(&on, a.exponents.address, AT_A + 8);
    on.call = MADE_VALUES;
    REFUSED_WITH(&on, a.exponents.address, AT_FLOATS + 16);
    // No matrices, no vectors and no groups ask nothing, and need nothing.
    on.call = MADE_QUANTIZE;
    on.floats.bytes = 0;
    on.a = made_at(AT_A, AT_A_EXPONENTS, 0, ROWS, LENGTH);
    CHECK(!check_aborts(run_made, &on));
    on.a = made_at(AT_A, AT_A_EXPONENTS, COUNT_OF, 0, LENGTH);
    CHECK(!check_aborts(run_made, &on));
    on.a = made_at(AT_A, AT_A_EXPONENTS, COUNT_OF, ROWS, 0);
    CHECK(!check_aborts(run_made, &on));
    // The longest vectors, and vectors of 64 more.
    on.a = made_at(FAR_A, AT_A_EXPONENTS, 1, 2, NVFP4_LENGTH_MAX + NVFP4_GROUP);
    on.floats = (struct card_memory){FAR_FLOATS,
                                     2 * (NVFP4_LENGTH_MAX + NVFP4_GROUP) * sizeof(float)};
    CHECK(check_aborts(run_made, &on));
    on.a.length = NVFP4_LENGTH_MAX;
    CHECK(!check_aborts(run_made, &on));
    // The most vectors, and one more.
    on.a = made_at(FAR_A, AT_A_EXPONENTS, 1, NVFP4_CARD_ROWS_MAX + 1, NVFP4_GROUP);
    on.floats = (struct card_memory){
        FAR_FLOATS, (NVFP4_CARD_ROWS_MAX + 1) * NVFP4_GROUP * sizeof(float)};
    CHECK(check_aborts(run_made, &on));
    on.a.rows = NVFP4_CARD_ROWS_MAX;
    CHECK(!check_aborts(run_made, &on));
    // The most records: 2^32 less 64 in one matrix, and twice as many in
    // two.
    on.a = made_at(FAR_A, AT_A_EXPONENTS, 2, NVFP4_CARD_ROWS_MAX, 32 * NVFP4_GROUP);
    on.floats = (struct card_memory){
        FAR_FLOATS, 2 * NVFP4_CARD_ROWS_MAX * 32 * NVFP4_GROUP * sizeof(float)};
    for (size_t call = MADE_QUANTIZE; call <= MADE_VALUES; call++) {
        on.call = (enum made_call)call;
        on.a.count = 2;
        CHECK(check_aborts(run_made, &on));
        on.a.count = 1;
        CHECK(!check_aborts(run_made, &on));
    }

    // The values of chosen vectors: of more matrices than one, or of one
    // without its memory; floats and numbers where none lies; fewer
    // numbers than vectors are chosen, and fewer floats than they have;
    // and floats over the matrix, over its exponent and over the numbers.
    on = base;
    on.call = MADE_CHOSEN;
    on.a = made_at(AT_A, AT_A_EXPONENTS, 1, ROWS, LENGTH);
    on.chosen = CHOSEN;
    on.floats = (struct card_memory){AT_FLOATS, CHOSEN * LENGTH * sizeof(float)};
    on.which = (struct card_memory){AT_WHICH, CHOSEN * sizeof(uint32_t)};
    CHECK(!check_aborts(run_made, &on));
    REFUSED_WITH(&on, a.memory.bytes, on.a.memory.bytes - 1);
    REFUSED_WITH(&on, a.memory.address, AT_A + 2);
    REFUSED_WITH(&on, a, made_at(AT_A, AT_A_EXPONENTS, 2, ROWS, LENGTH));
    REFUSED_WITH(&on, floats.address, AT_FLOATS + 2);
    REFUSED_WITH(&on, which.address, AT_WHICH + 2);
    REFUSED_WITH(&on, which.bytes, on.which.bytes - 1);
    REFUSED_WITH(&on, floats.bytes, on.floats.bytes - 1);
    REFUSED_WITH(&on, floats.address, AT_A + 4);
    REFUSED_WITH(&on, a.exponents.address, AT_FLOATS + 8);
    REFUSED_WITH(&on, which.address, AT_FLOATS + 16);
    // No vector is chosen: nothing is asked, and no memory is needed.
    on.chosen = 0;
    on.floats.bytes = on.which.bytes = 0;
    CHECK(!check_aborts(run_made, &on));
    // More blocks than a card runs: a block has the 128 groups of so many
    // vectors, and the longest vector has 8192.
    on.a = made_at(FAR_A, AT_A_EXPONENTS, 1, 2, NVFP4_LENGTH_MAX);
    on.chosen = 33554432;
    on.floats = (struct card_memory){FAR_FLOATS, on.chosen * NVFP4_LENGTH_MAX * sizeof(float)};
    on.which = (struct card_memory){FAR_B, on.chosen * sizeof(uint32_t)};
    CHECK(check_aborts(run_made, &on));
    on.chosen--;
    CHECK(!check_aborts(run_made, &on));
    // So many vectors that a number of 64 bits has 8192 for their groups,
    // and 2^21 for the bytes of their floats.
    on.chosen = ((size_t)1 << 51) + 1;
    on.floats = (struct card_memory){FAR_FLOATS, (size_t)1 << 21};
    on.which = (struct card_memory){UINT64_C(1) << 56, on.chosen * sizeof(uint32_t)};
    CHECK(check_aborts(run_made, &on));

    // Matrices both ways: what is refused of matrices of floats, and
    // vectors that are no multiple of 64, more vectors than the longest
    // vector has numbers, and more squares than a card runs blocks.
    on = base;
    on.call = MADE_BOTH_WAYS;
    // The floats of these matrices would reach from the matrices to their
    // exponents where those lay above: here they lie further away.
    on.a = made_at(AT_A, AT_WHICH, COUNT_OF, 2 * NVFP4_GROUP, LENGTH);
    on.floats = (struct card_memory){AT_FLOATS,
                                     COUNT_OF * 2 * NVFP4_GROUP * LENGTH * sizeof(float)};
    CHECK(!check_aborts(run_made, &on));
    REFUSED_WITH(&on, a.memory.bytes, on.a.memory.bytes - 1);
    REFUSED_WITH(&on, a.memory.address, AT_A + 2);
    REFUSED_WITH(&on, a.rows, 2 * NVFP4_GROUP - NVFP4_GROUP / 2);
    REFUSED_WITH(&on, floats.address, AT_FLOATS + 2);
    REFUSED_WITH(&on, floats.bytes, on.floats.bytes - 1);
    REFUSED_WITH(&on, floats.address, AT_A + 4);
    REFUSED_WITH(&on, a.exponents.address, AT_A + 8);
    on.a = made_at(FAR_A, AT_A_EXPONENTS, 1, NVFP4_LENGTH_MAX + NVFP4_GROUP, NVFP4_GROUP);
    on.floats = (struct card_memory){
        FAR_FLOATS, (NVFP4_LENGTH_MAX + NVFP4_GROUP) * NVFP4_GROUP * sizeof(float)};
    CHECK(check_aborts(run_made, &on));
    on.a.rows = NVFP4_LENGTH_MAX;
    CHECK(!check_aborts(run_made, &on));
    on.a = made_at(FAR_A, AT_A_EXPONENTS, 32, NVFP4_LENGTH_MAX, NVFP4_LENGTH_MAX);
    on.floats = (struct card_memory){
        FAR_FLOATS, 32 * NVFP4_LENGTH_MAX * NVFP4_LENGTH_MAX * sizeof(float)};
    CHECK(check_aborts(run_made, &on));
    on.a.count = 31;
    CHECK(!check_aborts(run_made, &on));

    // Transposes: of matrices without their memory, into such; of another
    // number, or of sizes that are not those of the matrices the other
    // way round; with exponents of their own; and over the matrices or
    // over the exponents.
    on = base;
    on.call = MADE_TRANSPOSE;
    on.a = made_at(AT_A, AT_A_EXPONENTS, COUNT_OF, NVFP4_GROUP, LENGTH);
    on.b = made_at(AT_B, AT_A_EXPONENTS, COUNT_OF, LENGTH, NVFP4_GROUP);
    CHECK(!check_aborts(run_made, &on));
    REFUSED_WITH(&on, a.memory.bytes, on.a.memory.bytes - 1);
    REFUSED_WITH(&on, a.memory.address, AT_A + 2);
    REFUSED_WITH(&on, b.memory.bytes, on.b.memory.bytes - 1);
    REFUSED_WITH(&on, b.memory.address, AT_B + 2);
    REFUSED_WITH(&on, b.count, COUNT_OF - 1);
    REFUSED_WITH(&on, b.rows, LENGTH - NVFP4_GROUP);
    REFUSED_WITH(&on, b.exponents.address, AT_A_EXPONENTS + 4);
    REFUSED_WITH(&on, b.memory.address, AT_A + 4);
    // Matrices of 64 more numbers a vector than the matrices that are read
    // have vectors, with the memory for it.
    on.b = made_at(AT_B, AT_A_EXPONENTS, COUNT_OF, LENGTH, 2 * NVFP4_GROUP);
    CHECK(check_aborts(run_made, &on));
    // Matrices of vectors that are no whole squares, and transposes of as
    // many numbers a vector.
    on.a = made_at(AT_A, AT_A_EXPONENTS, COUNT_OF, NVFP4_GROUP + NVFP4_GROUP / 2, LENGTH);
    on.b = made_at(AT_B, AT_A_EXPONENTS, COUNT_OF, LENGTH, NVFP4_GROUP + NVFP4_GROUP / 2);
    CHECK(check_aborts(run_made, &on));
    on.a = made_at(AT_A, AT_A_EXPONENTS, COUNT_OF, NVFP4_GROUP, LENGTH);
    // The exponents, which are those of both, in the memory that is
    // written.
    on.b = made_at(AT_B, AT_B + 8, COUNT_OF, LENGTH, NVFP4_GROUP);
    on.a.exponents = on.b.exponents;
    CHECK(check_aborts(run_made, &on));
}

#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)

// The stack of the functions for many products and for matrices that a
// card makes, which nvfp4_card.h puts below 32 KiB as well: each with a
// card that has failed, as above.
static void test_card_made_stack(void)
{
    enum : size_t { ROWS = 128, LENGTH = 1088, COUNT_OF = 3, CHOSEN = 9, MOST = 32 * 1024 };
    struct on_made on = {
        .card = {.failure = 1, .threads = CARD_THREADS},
        .matrix = *draw_matrix(&first, 25, ROWS, LENGTH),
        .a = made_at(1 << 12, 1 << 26, COUNT_OF, ROWS, LENGTH),
        .floats = {UINT64_C(1) << 32, COUNT_OF * ROWS * LENGTH * sizeof(float)},
        .spare = {UINT64_C(1) << 34, nvfp4_card_exponents_bytes(COUNT_OF, ROWS * LENGTH)},
        .which = {UINT64_C(1) << 36, CHOSEN * sizeof(uint32_t)},
        .count = COUNT_OF,
        .each = ROWS * LENGTH,
        .chosen = CHOSEN,
    };

    for (size_t call = 0; call < MADE_CALLS; call++) {
        on.call = (enum made_call)call;
        // The second matrices: those of a product, of other vectors, and
        // the transposes of the first.
        on.b = call == MADE_TRANSPOSE
                   ? made_at(1 << 27, 1 << 26, COUNT_OF, LENGTH, ROWS)
                   : made_at(1 << 27, 1 << 28, COUNT_OF, ROWS, LENGTH);
        on.a.count = call == MADE_CHOSEN ? 1 : COUNT_OF;
        CHECK(check_stack(run_made, &on).len < MOST);
    }
}

#endif

static void test_cards(void)
{
    const size_t count = check_cards();

    test_card_refused();
    test_card_made_refused();
#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)
    test_card_stack();
    test_card_made_stack();
#endif
    if (count == 0) {
        printf("skip nvfp4 on a card: there is none to test with\n");
    }
    for (size_t index = 0; index < count; index++) {
        struct card card;

        // Whether a card is to open is for the tests of the cards to say.
        if (!card_open(&card, index)) {
            printf("skip nvfp4 on card %zu: its driver does not give it out\n", index);
            continue;
        }
        // The program in SPIR-V has two shapes, and a card runs the one
        // that suits its maker (vulkan/nvfp4.c). Here a card of that kind
        // runs both: it is made out to be of a maker that gets the other.
        // And a card with fewer threads to a block than the one shape
        // takes runs the other, whoever made it.
        const uint32_t maker = card.maker;
        const size_t threads = card.threads;
        const size_t shapes = card.kind == CARD_SPIRV && threads >= 256 ? 2 : 1;
        const bool here = check_card_here(&card);

        for (size_t s = 0; s < shapes; s++) {
            if (s == 1) {
                card.maker = maker == CARD_NVIDIA ? CARD_NVIDIA + 1 : CARD_NVIDIA;
            }
            test_card_products(&card);
            test_card_largest(&card);
            test_card_single(&card);
            test_card_pairs(&card);
            test_card_shapes(&card);
            test_card_exponents(&card);
            test_card_empty(&card);
            test_card_many(&card);
            test_card_far(&card);
            if (here) {
                test_card_fenced(&card);
            }
        }
        if (card.kind == CARD_SPIRV) {
            card.maker = CARD_NVIDIA + 1;
            card.threads = 128;
            test_card_products(&card);
            test_card_many(&card);
        }
        card.maker = maker;
        card.threads = threads;
        // What a card makes of floats is one program for every card.
        test_card_quantized_cases(&card);
        test_card_swept(&card);
        test_card_quantized_shapes(&card);
        test_card_ends(&card);
        test_card_chosen(&card);
        test_card_made_far(&card);
        if (here) {
            test_card_made_fenced(&card);
        }
        CHECK(card.failure == 0);
        card_close(&card);
    }
}

void test_nvfp4(void)
{
    test_made();
    test_drawn();
    test_swept();
    test_random_made();
    test_random_drawn();
    test_random_swept();
    test_random_mean();
    test_transposable_made();
    test_transposable_drawn();
    test_transposable();
    test_values();
    test_float();
    test_products();
    test_largest();
    test_shapes();
    test_valid();
    test_refused();
    test_empty();
    test_fenced();
#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)
    test_stack();
#endif
    test_cards();
}
