// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/nvfp4.h"

#include "crypto/bytes.h"
#include "crypto/chachapoly.h"
#include "crypto/cpu.h"
#include "engine/nvfp4_backend.h"

#include <assert.h>
#include <stdbit.h>
#include <string.h>

// The format, and the portable code for it, which is the definition of every
// result. The public functions for the processor pick a back end by the
// processor features in use.
//
// All of it is integer arithmetic: a float is taken apart into its bits and
// put together from them, and no operation on floats is left to the
// processor, whose rounding mode and whose treatment of tiny numbers a
// caller may have changed. The code for vector instructions keeps to that.

enum : int {
    // The exponents that nvfp4_float() takes: those of a sum, and the
    // exponent of a value lies within them.
    NVFP4_FLOAT_EXPONENT_MIN = 2 * NVFP4_EXPONENT_MIN + NVFP4_SUM_EXPONENT,
    NVFP4_FLOAT_EXPONENT_MAX = 2 * NVFP4_EXPONENT_MAX + NVFP4_SUM_EXPONENT,
};

// The products of a block add up to 16 * 12 * 12 * 15 * 15 at most, in
// units that the two scales shift by up to 28 bits, so the sums of the
// longest vectors stay below 2^62.
static_assert(NVFP4_LENGTH_MAX / NVFP4_BLOCK * (16 * 144 * 225) < INT64_C(1) << (62 - 28));

// Whether the scales of a group are scales, and lie as close together as
// those of a group do.
static bool nvfp4_group_valid(const uint8_t scales[static NVFP4_GROUP / NVFP4_BLOCK])
{
    int lowest = 15;
    int highest = 1;

    for (size_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        const uint8_t scale = scales[block];

        if (scale > NVFP4_SCALE_MAX) {
            return false;
        }
        if (scale != 0) {
            const int exponent = nvfp4_scale_exponent(scale);

            lowest = exponent < lowest ? exponent : lowest;
            highest = exponent > highest ? exponent : highest;
        }
    }
    return highest <= lowest + 1;
}

bool nvfp4_scales_valid_portable(const uint8_t *scales, size_t groups)
{
    for (size_t group = 0; group < groups; group++) {
        if (!nvfp4_group_valid(scales + group * (NVFP4_GROUP / NVFP4_BLOCK))) {
            return false;
        }
    }
    return true;
}

// The magnitude of a float, and whether its sign is set.
static inline uint32_t nvfp4_magnitude(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof bits);
    return bits & 0x7fffffff;
}

static inline bool nvfp4_negative(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof bits);
    return bits >> 31 != 0;
}

// The code of the element nearest to a float.
static inline uint8_t nvfp4_element(float value, struct nvfp4_limits limits)
{
    const uint32_t magnitude = nvfp4_magnitude(value);
    unsigned code = 0;

    for (size_t i = 0; i < NVFP4_MIDDLES; i++) {
        code += magnitude > limits.middles[i] + limits.power;
    }
    return (uint8_t)(code != 0 && nvfp4_negative(value) ? code | 8 : code);
}

// The largest magnitude among floats.
[[gnu::always_inline]] static inline uint32_t nvfp4_largest(const float *values, size_t count)
{
    uint32_t largest = 0;

    for (size_t i = 0; i < count; i++) {
        const uint32_t magnitude = nvfp4_magnitude(values[i]);

        largest = magnitude > largest ? magnitude : largest;
    }
    return largest;
}

// The elements of a group of one vector, each the nearest under the scale
// of its block.
[[gnu::always_inline]] static inline void nvfp4_elements_portable(
    uint8_t *elements, const float *floats, const uint8_t scales[static NVFP4_GROUP / NVFP4_BLOCK],
    int exponent)
{
    for (size_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        const float *const sixteen = floats + NVFP4_BLOCK * block;
        uint8_t *const bytes = elements + NVFP4_BLOCK / 2 * block;

        // Under the scale zero every element is zero.
        if (scales[block] == 0) {
            memset(bytes, 0, NVFP4_BLOCK / 2);
            continue;
        }
        const struct nvfp4_limits limits = nvfp4_limits(scales[block], exponent);

        for (size_t i = 0; i < NVFP4_BLOCK; i += 2) {
            const uint8_t first = nvfp4_element(sixteen[i], limits);
            const uint8_t second = nvfp4_element(sixteen[i + 1], limits);

            bytes[i / 2] = (uint8_t)(first | second << 4);
        }
    }
}

// One group of a vector, in a matrix of the given exponent: its scales and
// its elements, each the nearest.
[[gnu::always_inline]] static inline void nvfp4_group_portable(uint8_t *elements, uint8_t *scales,
                                                               const float *values, int exponent)
{
    // The scale that suits each block, and then the scales that the group
    // can have.
    for (size_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        scales[block] = nvfp4_scale(nvfp4_largest(values + NVFP4_BLOCK * block, NVFP4_BLOCK),
                                    exponent, false);
    }
    nvfp4_gather(scales, NVFP4_GROUP / NVFP4_BLOCK);
    nvfp4_elements_portable(elements, values, scales, exponent);
}

static void nvfp4_quantize_portable(struct nvfp4 *matrix, const float *values)
{
    const size_t count = matrix->rows * matrix->length;

    matrix->exponent = nvfp4_exponent(nvfp4_largest(values, count));
    for (size_t group = 0; group < count; group += NVFP4_GROUP) {
        nvfp4_group_portable(matrix->elements + group / 2, matrix->scales + group / NVFP4_BLOCK,
                             values + group, matrix->exponent);
    }
}

// The scales that 64 vectors have for one group, in a matrix of the given
// exponent whose transpose is a matrix as well. `values` is the first float
// of the group in the first of the vectors, and a vector begins `length`
// floats after the one before it.
[[gnu::always_inline]] static inline void nvfp4_square_portable(
    uint8_t scales[static NVFP4_SQUARE], const float *values, size_t length, int exponent)
{
    // The scale that suits a block of sixteen vectors in a row.
    for (size_t part = 0; part < NVFP4_SQUARE; part++) {
        const float *const floats = values + NVFP4_BLOCK * (part / NVFP4_SIXTEENS) * length +
                                    NVFP4_BLOCK * (part % NVFP4_SIXTEENS);
        uint32_t largest = 0;

        for (size_t i = 0; i < NVFP4_BLOCK; i++) {
            const uint32_t here = nvfp4_largest(floats + i * length, NVFP4_BLOCK);

            largest = here > largest ? here : largest;
        }
        scales[part] = nvfp4_scale(largest, exponent, false);
    }
    nvfp4_gather(scales, NVFP4_SQUARE);
}

static void nvfp4_quantize_transposable_portable(struct nvfp4 *matrix, const float *values)
{
    const size_t length = matrix->length;

    matrix->exponent = nvfp4_exponent(nvfp4_largest(values, matrix->rows * length));
    // By 64 vectors, and of them by the groups.
    for (size_t row = 0; row < matrix->rows; row += NVFP4_GROUP) {
        for (size_t at = 0; at < length; at += NVFP4_GROUP) {
            uint8_t scales[NVFP4_SQUARE];

            nvfp4_square_portable(scales, values + row * length + at, length, matrix->exponent);
            nvfp4_spread(matrix, row, at, scales);
            for (size_t i = 0; i < NVFP4_GROUP; i++) {
                nvfp4_elements_portable(
                    matrix->elements + nvfp4_elements_bytes(row + i, length) + at / 2,
                    values + (row + i) * length + at,
                    scales + NVFP4_GROUP / NVFP4_BLOCK * (i / NVFP4_BLOCK), matrix->exponent);
            }
        }
    }
}

// The code of an element that is one of the two values its float lies
// between, the upper one if r / 2^24 is less than the part of the way at
// which it lies. The scale is not zero.
//
// A float is its mantissa times a power of two, and a quarter of the scale
// is the mantissa of the scale times another, `apart` bits further up. The
// values of an element are whole numbers of that quarter, so the two
// around the float and its way between them are whole numbers of the unit
// of the float, and the question is one of integers: whether r times the
// distance of the two is less than 2^24 times the way.
static inline uint8_t nvfp4_element_random(float value, uint8_t scale, int exponent, uint32_t r)
{
    const uint32_t magnitude = nvfp4_magnitude(value);
    const int field = (int)(magnitude >> 23);
    const uint32_t mantissa = field != 0 ? (magnitude & 0x7fffff) | 0x800000 : magnitude;
    const uint32_t quarter = (uint32_t)nvfp4_scale_mantissa(scale);
    // The float counts in units of 2^(field - 150), and the quarter of the
    // scale in units of 2^(its exponent - 12 + exponent). A float too small
    // to be normal counts in the units of the field one: it is a bit less
    // apart than this says, and ninety bits at least, where a bit makes no
    // difference.
    const int apart = nvfp4_scale_exponent(scale) + exponent + 138 - field;
    unsigned low = 0;
    uint32_t way = mantissa;

    // A normal float is at least 2^23 of its units, and the largest value
    // is 24 quarters of fifteen at most: below fifteen bits apart the float
    // is beyond it, and so is one that is not finite.
    if (apart < 15) {
        return nvfp4_negative(value) ? 15 : 7;
    }
    // From 23 bits apart on, the first value above zero is beyond every
    // float. Below that, the value under the float is looked for among the
    // first seven: a float at the last value or beyond it is the whole way
    // from the seventh at least, and goes up whatever r is.
    if (apart < 23) {
        const uint32_t unit = quarter << apart;

        for (size_t i = 1; i < 7; i++) {
            low += nvfp4_quarters[i] * unit <= mantissa;
        }
        way -= nvfp4_quarters[low] * unit;
    }
    const uint64_t chance = (uint64_t)r * (nvfp4_quarters[low + 1] - nvfp4_quarters[low]) *
                            quarter;
    // The two sides are brought to one unit by a shift of the smaller. From
    // 24 places on, the side that is shifted is above every way unless it
    // is zero, so no more than 32 are shifted.
    const int places = apart - 24;
    const bool up = places <= 0 ? chance < (uint64_t)way << -places
                                : chance << (places < 32 ? places : 32) < way;
    const unsigned code = low + (up ? 1 : 0);

    return (uint8_t)(code != 0 && nvfp4_negative(value) ? code | 8 : code);
}

// The elements whose bytes of the key stream are made at a time: sixteen
// groups, which are 64 blocks of the stream.
enum : size_t { NVFP4_STREAM = 16 * NVFP4_GROUP };

static_assert((size_t)NVFP4_KEY_BYTES == (size_t)CHACHAPOLY_KEY_BYTES);

// The nonce under which the key stream of a vector is made: the number of
// the matrix and then that of the vector, each with its lowest byte first.
static inline void nvfp4_random_nonce(uint8_t nonce[static CHACHAPOLY_NONCE_BYTES],
                                      uint64_t number, size_t row)
{
    store64_le(nonce, number);
    store32_le(nonce + 8, (uint32_t)row);
}

// One group of a vector, in a matrix of the given exponent, rounded at
// random: `drawn` is the bytes of the key stream for its elements, four
// for each.
[[gnu::always_inline]] static inline void nvfp4_random_group_portable(
    uint8_t *elements, uint8_t *scales, const float *floats, int exponent, const uint8_t *drawn)
{
    for (size_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
        scales[block] = nvfp4_scale(nvfp4_largest(floats + NVFP4_BLOCK * block, NVFP4_BLOCK),
                                    exponent, true);
    }
    nvfp4_gather(scales, NVFP4_GROUP / NVFP4_BLOCK);
    for (size_t i = 0; i < NVFP4_GROUP; i += 2) {
        const uint8_t scale = scales[i / NVFP4_BLOCK];
        uint8_t pair[2] = {0, 0};

        // Under the scale zero every element is zero. The number r of an
        // element is the upper 24 bits of its word of the stream.
        for (size_t half = 0; half < 2 && scale != 0; half++) {
            pair[half] = nvfp4_element_random(floats[i + half], scale, exponent,
                                              load32_le(drawn + 4 * (i + half)) >> 8);
        }
        elements[i / 2] = (uint8_t)(pair[0] | pair[1] << 4);
    }
}

static void nvfp4_quantize_random_portable(struct nvfp4 *matrix, const float *values,
                                           const uint8_t key[static NVFP4_KEY_BYTES],
                                           uint64_t number)
{
    const size_t length = matrix->length;
    const size_t count = matrix->rows * length;
    uint8_t nonce[CHACHAPOLY_NONCE_BYTES];
    uint8_t stream[4 * NVFP4_STREAM];

    matrix->exponent = nvfp4_exponent(nvfp4_largest(values, count));
    for (size_t group = 0; group < count; group += NVFP4_GROUP) {
        const size_t at = group % length;
        const float *const floats = values + group;
        uint8_t *const scales = matrix->scales + group / NVFP4_BLOCK;
        uint8_t *const elements = matrix->elements + group / 2;
        const uint8_t *const drawn = stream + 4 * (at % NVFP4_STREAM);

        // The key stream of the vector from this group on, four bytes for
        // an element: a block of it is the bytes of sixteen elements.
        if (at % NVFP4_STREAM == 0) {
            const size_t some = length - at < NVFP4_STREAM ? length - at : NVFP4_STREAM;

            nvfp4_random_nonce(nonce, number, group / length);
            memset(stream, 0, 4 * some);
            chacha20(stream, stream, 4 * some, key, nonce, (uint32_t)(at / 16));
        }
        nvfp4_random_group_portable(elements, scales, floats, matrix->exponent, drawn);
    }
}

// The float nearest to sum * 2^exponent, for an exponent that nvfp4_float()
// takes. It is made part of the loops that write floats.
[[gnu::always_inline]] static inline float nvfp4_nearest(int64_t sum, int exponent)
{
    // The sign and the magnitude, without a jump on the sign, which a
    // processor cannot foresee: all ones are subtracted from the bits
    // turned over, which negates.
    const uint64_t sign = (uint64_t)sum >> 63;
    const uint64_t magnitude = ((uint64_t)sum ^ (0 - sign)) + sign;
    uint32_t bits = 0;
    float value;

    if (magnitude != 0) {
        // The place of the highest bit: the float is 2^top times a mantissa
        // of 24 bits that starts with it. With that bit moved to the top of
        // the 64, the mantissa is the upper 24 bits and the 40 below them
        // are what is dropped.
        const int top = (int)stdc_bit_width(magnitude) - 1;
        const uint64_t aligned = magnitude << (63 - top);
        const uint32_t mantissa = (uint32_t)(aligned >> 40);
        const uint64_t dropped = aligned & ((UINT64_C(1) << 40) - 1);
        // The mantissa goes up by one if the dropped bits are more than
        // half of its last place, or half of it with the mantissa odd.
        const uint32_t up = dropped + mantissa % 2 > UINT64_C(1) << 39 ? 1 : 0;

        // The highest bit of the mantissa is not stored. The rest is added
        // to the exponent field, not set under it: a mantissa of all ones
        // that goes up is 2^24, and the carry makes of it what it is, 2^23
        // with the next exponent.
        bits = (uint32_t)sign << 31 |
               (((uint32_t)(top + exponent + 127) << 23) + (mantissa - (UINT32_C(1) << 23) + up));
    }
    memcpy(&value, &bits, sizeof value);
    return value;
}

float nvfp4_float(int64_t sum, int exponent)
{
    assert(exponent >= NVFP4_FLOAT_EXPONENT_MIN && exponent <= NVFP4_FLOAT_EXPONENT_MAX);
    return nvfp4_nearest(sum, exponent);
}

// The elements of the vectors of a tile that are unpacked at a time.
enum : size_t { NVFP4_PIECE = 512 };

// A piece of the vectors of a tile, unpacked: twice each element, and the
// two parts of the scale of each block.
struct nvfp4_piece {
    int8_t halves[NVFP4_TILE][NVFP4_PIECE];
    uint8_t mantissas[NVFP4_TILE][NVFP4_PIECE / NVFP4_BLOCK];
    uint8_t exponents[NVFP4_TILE][NVFP4_PIECE / NVFP4_BLOCK];
};

static void nvfp4_unpack(struct nvfp4_piece *piece, const struct nvfp4 *matrix, size_t row,
                         size_t rows, size_t at, size_t len)
{
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *const elements =
            matrix->elements + nvfp4_elements_bytes(row + r, matrix->length) + at / 2;
        const uint8_t *const scales =
            matrix->scales + nvfp4_scales_bytes(row + r, matrix->length) + at / NVFP4_BLOCK;

        for (size_t i = 0; i < len / 2; i++) {
            piece->halves[r][2 * i] = nvfp4_halves[elements[i] & 15];
            piece->halves[r][2 * i + 1] = nvfp4_halves[elements[i] >> 4];
        }
        for (size_t block = 0; block < len / NVFP4_BLOCK; block++) {
            piece->mantissas[r][block] = (uint8_t)nvfp4_scale_mantissa(scales[block]);
            piece->exponents[r][block] = (uint8_t)nvfp4_scale_exponent(scales[block]);
        }
    }
}

static void nvfp4_tile_portable(int64_t sums[static NVFP4_TILE * NVFP4_TILE],
                                const struct nvfp4 *a, size_t a_row, size_t a_rows,
                                const struct nvfp4 *b, size_t b_row, size_t b_rows)
{
    struct nvfp4_piece left;
    struct nvfp4_piece right;

    for (size_t at = 0; at < a->length; at += NVFP4_PIECE) {
        const size_t len = a->length - at < NVFP4_PIECE ? a->length - at : NVFP4_PIECE;

        nvfp4_unpack(&left, a, a_row, a_rows, at, len);
        nvfp4_unpack(&right, b, b_row, b_rows, at, len);
        for (size_t i = 0; i < a_rows; i++) {
            for (size_t j = 0; j < b_rows; j++) {
                int64_t sum = 0;

                for (size_t block = 0; block < len / NVFP4_BLOCK; block++) {
                    const int8_t *const x = left.halves[i] + NVFP4_BLOCK * block;
                    const int8_t *const y = right.halves[j] + NVFP4_BLOCK * block;
                    int32_t dot = 0;

                    for (size_t k = 0; k < NVFP4_BLOCK; k++) {
                        dot += x[k] * y[k];
                    }
                    // The scales: the two mantissas, and a power of two
                    // that is at least 2^0. A multiplication, since the
                    // language leaves the shift of a negative number
                    // undefined.
                    dot *= left.mantissas[i][block] * right.mantissas[j][block];
                    sum += dot * (INT64_C(1) << (left.exponents[i][block] +
                                                 right.exponents[j][block] - 2));
                }
                sums[NVFP4_TILE * i + j] += sum;
            }
        }
    }
}

static const struct nvfp4_backend nvfp4_portable = {
    .scales_valid = nvfp4_scales_valid_portable,
    .quantize = nvfp4_quantize_portable,
    .quantize_transposable = nvfp4_quantize_transposable_portable,
    .tile = nvfp4_tile_portable,
};

static const struct nvfp4_backend *nvfp4_select(void)
{
#if defined(CPU_X86_64)
    if ((cpu_features() & CPU_AVX2) != 0) {
        return &nvfp4_avx2;
    }
#endif
    return &nvfp4_portable;
}

bool nvfp4_valid(const struct nvfp4 *matrix)
{
    if (matrix->length % NVFP4_GROUP != 0 || matrix->length > NVFP4_LENGTH_MAX ||
        matrix->exponent < NVFP4_EXPONENT_MIN || matrix->exponent > NVFP4_EXPONENT_MAX) {
        return false;
    }
    return nvfp4_select()->scales_valid(matrix->scales,
                                        matrix->rows * (matrix->length / NVFP4_GROUP));
}

void nvfp4_quantize(struct nvfp4 *matrix, const float *values)
{
    assert(matrix->length % NVFP4_GROUP == 0 && matrix->length <= NVFP4_LENGTH_MAX);
    nvfp4_select()->quantize(matrix, values);
}

void nvfp4_quantize_random(struct nvfp4 *matrix, const float *values,
                           const uint8_t key[static NVFP4_KEY_BYTES], uint64_t number)
{
    assert(matrix->length % NVFP4_GROUP == 0 && matrix->length <= NVFP4_LENGTH_MAX);
    // The number of a vector is four bytes of the nonce.
    assert(matrix->rows <= UINT64_C(1) << 32);
    nvfp4_quantize_random_portable(matrix, values, key, number);
}

bool nvfp4_transposable(const struct nvfp4 *matrix)
{
    const size_t blocks = matrix->length / NVFP4_BLOCK;

    if (!nvfp4_valid(matrix) || matrix->rows % NVFP4_GROUP != 0 ||
        matrix->rows > NVFP4_LENGTH_MAX) {
        return false;
    }
    for (size_t row = 0; row < matrix->rows; row += NVFP4_GROUP) {
        const uint8_t *const scales = matrix->scales + row * blocks;

        // Each vector has the scales of the first of its sixteen.
        for (size_t i = 0; i < NVFP4_GROUP; i++) {
            if (memcmp(scales + i * blocks, scales + (i - i % NVFP4_BLOCK) * blocks, blocks) != 0) {
                return false;
            }
        }
        // What a group of the transpose gets: the scales that the four
        // sixteens have for one block.
        for (size_t block = 0; block < blocks; block++) {
            uint8_t down[NVFP4_SIXTEENS];

            for (size_t part = 0; part < NVFP4_SIXTEENS; part++) {
                down[part] = scales[part * NVFP4_BLOCK * blocks + block];
            }
            if (!nvfp4_group_valid(down)) {
                return false;
            }
        }
    }
    return true;
}

void nvfp4_quantize_transposable(struct nvfp4 *matrix, const float *values)
{
    assert(matrix->length % NVFP4_GROUP == 0 && matrix->length <= NVFP4_LENGTH_MAX);
    assert(matrix->rows % NVFP4_GROUP == 0 && matrix->rows <= NVFP4_LENGTH_MAX);
    nvfp4_select()->quantize_transposable(matrix, values);
}

int nvfp4_exponent_of(float largest)
{
    return nvfp4_exponent(nvfp4_magnitude(largest));
}

void nvfp4_quantize_group(uint8_t *elements, uint8_t *scales, const float *values, int exponent)
{
    assert(exponent >= NVFP4_EXPONENT_MIN && exponent <= NVFP4_EXPONENT_MAX);
    nvfp4_group_portable(elements, scales, values, exponent);
}

void nvfp4_quantize_random_group(uint8_t *elements, uint8_t *scales, const float *values,
                                 int exponent, const uint8_t key[static NVFP4_KEY_BYTES],
                                 uint64_t number, size_t vector, size_t at)
{
    uint8_t nonce[CHACHAPOLY_NONCE_BYTES];
    uint8_t stream[4 * NVFP4_GROUP];

    assert(exponent >= NVFP4_EXPONENT_MIN && exponent <= NVFP4_EXPONENT_MAX);
    assert(vector < UINT64_C(1) << 32 && at % NVFP4_GROUP == 0 && at < NVFP4_LENGTH_MAX);
    // A block of the key stream is the bytes of sixteen elements.
    nvfp4_random_nonce(nonce, number, vector);
    memset(stream, 0, sizeof stream);
    chacha20(stream, stream, sizeof stream, key, nonce, (uint32_t)(at / 16));
    nvfp4_random_group_portable(elements, scales, values, exponent, stream);
}

void nvfp4_quantize_square(uint8_t *elements, uint8_t *scales, const float *values, int exponent)
{
    uint8_t square[NVFP4_SQUARE];

    assert(exponent >= NVFP4_EXPONENT_MIN && exponent <= NVFP4_EXPONENT_MAX);
    nvfp4_square_portable(square, values, NVFP4_GROUP, exponent);
    // A vector takes the scales of its sixteen.
    for (size_t i = 0; i < NVFP4_GROUP; i++) {
        const uint8_t *const own = square + NVFP4_GROUP / NVFP4_BLOCK * (i / NVFP4_BLOCK);

        memcpy(scales + NVFP4_GROUP / NVFP4_BLOCK * i, own, NVFP4_GROUP / NVFP4_BLOCK);
        nvfp4_elements_portable(elements + NVFP4_GROUP / 2 * i, values + NVFP4_GROUP * i, own,
                                exponent);
    }
}

void nvfp4_transpose(struct nvfp4 *transpose, const struct nvfp4 *matrix)
{
    const size_t rows = matrix->rows;
    const size_t length = matrix->length;

    assert(nvfp4_transposable(matrix));
    assert(transpose->rows == length && transpose->length == rows);
    // By 64 vectors and 64 elements, so that what is written lies as close
    // together as what is read.
    for (size_t row = 0; row < rows; row += NVFP4_GROUP) {
        for (size_t at = 0; at < length; at += NVFP4_GROUP) {
            for (size_t j = 0; j < NVFP4_GROUP; j++) {
                uint8_t *const bytes = transpose->elements + nvfp4_elements_bytes(at + j, rows) +
                                       row / 2;

                for (size_t i = 0; i < NVFP4_GROUP; i += 2) {
                    const uint8_t first = matrix->elements[nvfp4_elements_bytes(row + i, length) +
                                                           (at + j) / 2];
                    const uint8_t second =
                        matrix->elements[nvfp4_elements_bytes(row + i + 1, length) + (at + j) / 2];
                    const unsigned shift = 4 * (j % 2);

                    bytes[i / 2] = (uint8_t)((first >> shift & 15) | (second >> shift & 15) << 4);
                }
                // The block of the transpose that these 64 vectors are to
                // vector at + j takes its four scales from their sixteens.
                for (size_t part = 0; part < NVFP4_SIXTEENS; part++) {
                    transpose->scales[nvfp4_scales_bytes(at + j, rows) + row / NVFP4_BLOCK + part] =
                        matrix->scales[nvfp4_scales_bytes(row + NVFP4_BLOCK * part, length) +
                                       (at + j) / NVFP4_BLOCK];
                }
            }
        }
    }
    transpose->exponent = matrix->exponent;
}

void nvfp4_values(float *values, const struct nvfp4 *matrix)
{
    assert(nvfp4_valid(matrix));
    const size_t blocks = nvfp4_scales_bytes(matrix->rows, matrix->length);

    for (size_t block = 0; block < blocks; block++) {
        const uint8_t *const elements = matrix->elements + block * (NVFP4_BLOCK / 2);
        const uint8_t scale = matrix->scales[block];
        const int mantissa = nvfp4_scale_mantissa(scale);
        const int exponent = nvfp4_scale_exponent(scale) - 11 + matrix->exponent;
        float *const to = values + block * NVFP4_BLOCK;

        for (size_t i = 0; i < NVFP4_BLOCK / 2; i++) {
            to[2 * i] = nvfp4_nearest(nvfp4_halves[elements[i] & 15] * mantissa, exponent);
            to[2 * i + 1] = nvfp4_nearest(nvfp4_halves[elements[i] >> 4] * mantissa, exponent);
        }
    }
}

// The sums of a product, as integers or as floats: one of the two outputs
// is null.
static void nvfp4_multiply(int64_t *sums, float *product, const struct nvfp4 *a,
                           const struct nvfp4 *b)
{
    assert(nvfp4_valid(a) && nvfp4_valid(b));
    assert(a->length == b->length);
    const struct nvfp4_backend *const backend = nvfp4_select();
    const int exponent = a->exponent + b->exponent + NVFP4_SUM_EXPONENT;

    for (size_t a_row = 0; a_row < a->rows; a_row += NVFP4_TILE) {
        const size_t a_rows = a->rows - a_row < NVFP4_TILE ? a->rows - a_row : NVFP4_TILE;

        for (size_t b_row = 0; b_row < b->rows; b_row += NVFP4_TILE) {
            const size_t b_rows = b->rows - b_row < NVFP4_TILE ? b->rows - b_row : NVFP4_TILE;
            int64_t tile[NVFP4_TILE * NVFP4_TILE] = {0};

            backend->tile(tile, a, a_row, a_rows, b, b_row, b_rows);
            for (size_t i = 0; i < a_rows; i++) {
                for (size_t j = 0; j < b_rows; j++) {
                    const size_t at = (a_row + i) * b->rows + b_row + j;

                    if (sums != nullptr) {
                        sums[at] = tile[NVFP4_TILE * i + j];
                    } else {
                        product[at] = nvfp4_nearest(tile[NVFP4_TILE * i + j], exponent);
                    }
                }
            }
        }
    }
}

void nvfp4_sums(int64_t *sums, const struct nvfp4 *a, const struct nvfp4 *b)
{
    nvfp4_multiply(sums, nullptr, a, b);
}

void nvfp4_product(float *product, const struct nvfp4 *a, const struct nvfp4 *b)
{
    nvfp4_multiply(nullptr, product, a, b);
}
