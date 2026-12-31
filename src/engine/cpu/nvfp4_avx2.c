// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/nvfp4_backend.h"

#if defined(CPU_X86_64)

#include <immintrin.h>
#include <string.h>

// The code for processors with AVX2.

#define NVFP4_AVX2 [[gnu::target("avx2")]] static
#define NVFP4_AVX2_INLINE [[gnu::always_inline, gnu::target("avx2")]] static inline

NVFP4_AVX2 bool nvfp4_scales_valid_avx2(const uint8_t *scales, size_t groups)
{
    // The scales of eight groups at a time: every group in four bytes of a
    // register, and what is found about it in the lowest of them.
    enum : size_t { GROUPS = 8 };
    const __m256i ones = _mm256_set1_epi8(1);
    __m256i wrong = _mm256_setzero_si256();
    size_t group = 0;

    for (; group + GROUPS <= groups; group += GROUPS) {
        const __m256i bytes = _mm256_loadu_si256(
            (const __m256i *)(scales + group * (NVFP4_GROUP / NVFP4_BLOCK)));
        const __m256i none = _mm256_cmpeq_epi8(bytes, _mm256_setzero_si256());
        // The exponents, the lowest of them counting as one.
        const __m256i exponents = _mm256_max_epu8(
            _mm256_and_si256(_mm256_srli_epi16(bytes, 3), _mm256_set1_epi8(15)), ones);
        // The lowest and the highest of a group, among its scales that are
        // not zero. A group without any has the lowest 255 and the highest
        // zero.
        __m256i lowest = _mm256_or_si256(exponents, none);
        __m256i highest = _mm256_andnot_si256(none, exponents);

        lowest = _mm256_min_epu8(lowest, _mm256_srli_epi16(lowest, 8));
        lowest = _mm256_min_epu8(lowest, _mm256_srli_epi32(lowest, 16));
        highest = _mm256_max_epu8(highest, _mm256_srli_epi16(highest, 8));
        highest = _mm256_max_epu8(highest, _mm256_srli_epi32(highest, 16));
        // Wrong is a highest above the lowest plus one, and a byte above
        // the largest scale: the difference to it is zero for any other
        // byte.
        const __m256i apart = _mm256_cmpgt_epi8(highest, _mm256_add_epi8(lowest, ones));

        wrong = _mm256_or_si256(wrong, _mm256_and_si256(apart, _mm256_set1_epi32(255)));
        wrong = _mm256_or_si256(wrong,
                                _mm256_subs_epu8(bytes, _mm256_set1_epi8(NVFP4_SCALE_MAX)));
    }
    return _mm256_testz_si256(wrong, wrong) != 0 &&
           nvfp4_scales_valid_portable(scales + group * (NVFP4_GROUP / NVFP4_BLOCK),
                                       groups - group);
}

// Eight floats as their bits.
NVFP4_AVX2_INLINE __m256i nvfp4_load_avx2(const float *values)
{
    return _mm256_loadu_si256((const __m256i *)values);
}

// The largest of eight magnitudes.
NVFP4_AVX2_INLINE uint32_t nvfp4_largest_avx2(__m256i magnitudes)
{
    __m128i largest = _mm_max_epu32(_mm256_castsi256_si128(magnitudes),
                                    _mm256_extracti128_si256(magnitudes, 1));

    largest = _mm_max_epu32(largest, _mm_shuffle_epi32(largest, 0x4e));
    largest = _mm_max_epu32(largest, _mm_shuffle_epi32(largest, 0xb1));
    return (uint32_t)_mm_cvtsi128_si32(largest);
}

// The elements of a block whose scale is not zero: sixteen floats by their
// bits, eight in each register, become eight bytes.
NVFP4_AVX2_INLINE void nvfp4_block_avx2(uint8_t *elements, __m256i first, __m256i second,
                                        uint8_t scale, int exponent)
{
    const __m256i magnitude = _mm256_set1_epi32(0x7fffffff);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i low = _mm256_and_si256(first, magnitude);
    const __m256i high = _mm256_and_si256(second, magnitude);
    const struct nvfp4_limits limits = nvfp4_limits(scale, exponent);
    const __m256i power = _mm256_set1_epi32((int)limits.power);
    __m256i codes[2] = {zero, zero};

// Each limit in turn is set against all sixteen magnitudes. A comparison
// leaves minus one where a magnitude is above the limit.
#define NVFP4_ABOVE(i)                                                                        \
    do {                                                                                      \
        const __m256i limit =                                                                 \
            _mm256_add_epi32(_mm256_set1_epi32((int)limits.middles[i]), power);               \
                                                                                              \
        codes[0] = _mm256_sub_epi32(codes[0], _mm256_cmpgt_epi32(low, limit));                \
        codes[1] = _mm256_sub_epi32(codes[1], _mm256_cmpgt_epi32(high, limit));               \
    } while (0)
    NVFP4_ABOVE(0);
    NVFP4_ABOVE(1);
    NVFP4_ABOVE(2);
    NVFP4_ABOVE(3);
    NVFP4_ABOVE(4);
    NVFP4_ABOVE(5);
    NVFP4_ABOVE(6);
#undef NVFP4_ABOVE
    // The sign of a float goes to bit 3 of its code, unless the code is
    // zero.
    const __m256i sign = _mm256_set1_epi32(8);

    codes[0] = _mm256_or_si256(
        codes[0], _mm256_and_si256(_mm256_and_si256(_mm256_srli_epi32(first, 28), sign),
                                   _mm256_cmpgt_epi32(codes[0], zero)));
    codes[1] = _mm256_or_si256(
        codes[1], _mm256_and_si256(_mm256_and_si256(_mm256_srli_epi32(second, 28), sign),
                                   _mm256_cmpgt_epi32(codes[1], zero)));
    // Two codes to a byte, the first of them in its low half. The byte is
    // the lowest of 32 bits, and the four such bytes of each half of the
    // register are put next to each other: 0, 4, 8 and 12 are their
    // places. The packing works on the halves of a register apart, which
    // leaves the bytes of elements 0 to 3 and 8 to 11 in the one half and
    // the rest in the other: two bytes of the one and two of the other in
    // turn is their order.
    const __m256i pairs = _mm256_madd_epi16(_mm256_packs_epi32(codes[0], codes[1]),
                                            _mm256_set1_epi32(0x00100001));
    const __m256i bytes = _mm256_shuffle_epi8(pairs, _mm256_set1_epi32(0x0c080400));

    _mm_storel_epi64((__m128i *)elements,
                     _mm_unpacklo_epi16(_mm256_castsi256_si128(bytes),
                                        _mm256_extracti128_si256(bytes, 1)));
}

// The exponent of a matrix of the given floats, a multiple of eight of
// them.
NVFP4_AVX2_INLINE int nvfp4_exponent_avx2(const float *values, size_t count)
{
    const __m256i magnitude = _mm256_set1_epi32(0x7fffffff);
    __m256i largest = _mm256_setzero_si256();

    for (size_t i = 0; i < count; i += 8) {
        largest = _mm256_max_epu32(largest,
                                   _mm256_and_si256(nvfp4_load_avx2(values + i), magnitude));
    }
    return nvfp4_exponent(nvfp4_largest_avx2(largest));
}

// The magnitudes of the sixteen floats of a block, each of the eight
// places holding the larger of two.
NVFP4_AVX2_INLINE __m256i nvfp4_halved_avx2(const float *floats)
{
    const __m256i magnitude = _mm256_set1_epi32(0x7fffffff);

    return _mm256_max_epu32(_mm256_and_si256(nvfp4_load_avx2(floats), magnitude),
                            _mm256_and_si256(nvfp4_load_avx2(floats + 8), magnitude));
}

// The elements of a group of one vector, each the nearest under the scale
// of its block.
NVFP4_AVX2_INLINE void nvfp4_elements_avx2(uint8_t *elements, const float *floats,
                                           const uint8_t scales[static NVFP4_GROUP / NVFP4_BLOCK],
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
        nvfp4_block_avx2(bytes, nvfp4_load_avx2(sixteen), nvfp4_load_avx2(sixteen + 8),
                         scales[block], exponent);
    }
}

NVFP4_AVX2 void nvfp4_quantize_avx2(struct nvfp4 *matrix, const float *values)
{
    const size_t count = matrix->rows * matrix->length;

    matrix->exponent = nvfp4_exponent_avx2(values, count);
    for (size_t group = 0; group < count; group += NVFP4_GROUP) {
        uint8_t *const scales = matrix->scales + group / NVFP4_BLOCK;

        for (size_t block = 0; block < NVFP4_GROUP / NVFP4_BLOCK; block++) {
            scales[block] = nvfp4_scale(
                nvfp4_largest_avx2(nvfp4_halved_avx2(values + group + NVFP4_BLOCK * block)),
                matrix->exponent, false);
        }
        nvfp4_gather(scales, NVFP4_GROUP / NVFP4_BLOCK);
        nvfp4_elements_avx2(matrix->elements + group / 2, values + group, scales,
                            matrix->exponent);
    }
}

NVFP4_AVX2 void nvfp4_quantize_transposable_avx2(struct nvfp4 *matrix, const float *values)
{
    const size_t length = matrix->length;

    matrix->exponent = nvfp4_exponent_avx2(values, matrix->rows * length);
    for (size_t row = 0; row < matrix->rows; row += NVFP4_GROUP) {
        for (size_t at = 0; at < length; at += NVFP4_GROUP) {
            uint8_t scales[NVFP4_SQUARE];

            for (size_t part = 0; part < NVFP4_SQUARE; part++) {
                const float *const floats = values +
                                            (row + NVFP4_BLOCK * (part / NVFP4_SIXTEENS)) * length +
                                            at + NVFP4_BLOCK * (part % NVFP4_SIXTEENS);
                __m256i largest = _mm256_setzero_si256();

                for (size_t i = 0; i < NVFP4_BLOCK; i++) {
                    largest = _mm256_max_epu32(largest, nvfp4_halved_avx2(floats + i * length));
                }
                scales[part] = nvfp4_scale(nvfp4_largest_avx2(largest), matrix->exponent, false);
            }
            nvfp4_gather(scales, NVFP4_SQUARE);
            nvfp4_spread(matrix, row, at, scales);
            for (size_t i = 0; i < NVFP4_GROUP; i++) {
                nvfp4_elements_avx2(
                    matrix->elements + nvfp4_elements_bytes(row + i, length) + at / 2,
                    values + (row + i) * length + at,
                    scales + NVFP4_GROUP / NVFP4_BLOCK * (i / NVFP4_BLOCK), matrix->exponent);
            }
        }
    }
}

// The elements that the vector code multiplies at a time: the four groups
// of a quad, and then what a vector has left after its quads, a group at a
// time.
enum : size_t { NVFP4_QUAD = 4 * NVFP4_GROUP };

// A piece of the vectors of one side of a tile, made ready to be
// multiplied: a quad or a group, in four parts, which are the groups of
// the quad or the blocks of the group.
//
// The exponents of the scales of a group differ by one at most, so a scale
// is its mantissa, or twice its mantissa, times one power of two for its
// part: 30 at most times that power. An element here is twice its value
// times that factor, 360 at most, and the power of two is kept for each
// part. The products of the elements of two parts then add up to less
// than 2^23, and the sum is shifted by the two powers.
//
// The elements of the four parts are woven into each other: of every
// eight in a row, two belong to each part in turn. A register holds
// sixteen, and the instruction that multiplies two registers adds the
// products of each two neighbours, so each of its eight sums is that of
// one part, and the sum four places further on is that of the same part.
// Both sides of a product are in the same order, which is all that a sum
// of products asks of it.
struct nvfp4_folded {
    // A quad fills the elements of a vector, a group the first quarter of
    // them.
    alignas(32) int16_t elements[NVFP4_TILE][NVFP4_QUAD];
    // For each vector, the powers of two of its four parts: the exponent
    // of a scale that the factor is the mantissa of, less one.
    alignas(32) int64_t exponents[NVFP4_TILE][4];
};

// What the scales in a register are made of: the mantissas, and the
// exponents with the lowest counting as one.
NVFP4_AVX2_INLINE void nvfp4_scales_avx2(__m128i *mantissas, __m128i *exponents, __m128i bytes)
{
    const __m128i fields = _mm_and_si128(_mm_srli_epi16(bytes, 3), _mm_set1_epi8(15));

    *mantissas = _mm_or_si128(
        _mm_and_si128(bytes, _mm_set1_epi8(7)),
        _mm_and_si128(_mm_cmpgt_epi8(fields, _mm_setzero_si128()), _mm_set1_epi8(8)));
    *exponents = _mm_max_epu8(fields, _mm_set1_epi8(1));
}

// The 32 bytes of a register hold 64 elements, four bytes of each part in
// turn, and `factors` holds the factor of each four bytes in the lowest
// byte of 32 bits. The elements become four registers of sixteen: their
// halves are looked up, the low four bits of the bytes and the high four
// apart, and a multiplication by the factors widens each to 16 bits. It
// takes the bytes at even places with the factors there and those at odd
// places with the factors moved to them.
NVFP4_AVX2_INLINE void nvfp4_widen_avx2(__m256i *to, __m256i woven, __m256i factors)
{
    const __m256i nibble = _mm256_set1_epi8(15);
    const __m256i halves = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i *)nvfp4_halves));
    const __m256i even = _mm256_or_si256(factors, _mm256_slli_epi32(factors, 16));
    const __m256i odd = _mm256_slli_epi16(even, 8);
    const __m256i lows = _mm256_shuffle_epi8(halves, _mm256_and_si256(woven, nibble));
    const __m256i highs = _mm256_shuffle_epi8(
        halves, _mm256_and_si256(_mm256_srli_epi16(woven, 4), nibble));

    _mm256_store_si256(to, _mm256_maddubs_epi16(even, lows));
    _mm256_store_si256(to + 1, _mm256_maddubs_epi16(odd, lows));
    _mm256_store_si256(to + 2, _mm256_maddubs_epi16(even, highs));
    _mm256_store_si256(to + 3, _mm256_maddubs_epi16(odd, highs));
}

// Folds the quad that begins at element `at` of each of the given vectors:
// its parts are its groups.
NVFP4_AVX2 void nvfp4_fold_quad_avx2(struct nvfp4_folded *folded, const struct nvfp4 *matrix,
                                     size_t row, size_t rows, size_t at)
{
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *const elements =
            matrix->elements + nvfp4_elements_bytes(row + r, matrix->length) + at / 2;
        const uint8_t *const scales =
            matrix->scales + nvfp4_scales_bytes(row + r, matrix->length) + at / NVFP4_BLOCK;
        // The sixteen scales, a group in every four bytes.
        const __m128i bytes = _mm_loadu_si128((const __m128i *)scales);
        __m128i mantissas;
        __m128i exponents;

        nvfp4_scales_avx2(&mantissas, &exponents, bytes);
        // The lowest exponent of each group among its scales that are not
        // zero, in the lowest byte of the group with zeros above it, which
        // the shifts bring in, and then in all four bytes. A group of
        // zeros gets 255 there. Its factors are zero, and so is every
        // product that its power of two would shift.
        __m128i lowest = _mm_or_si128(exponents, _mm_cmpeq_epi8(bytes, _mm_setzero_si128()));

        lowest = _mm_min_epu8(lowest, _mm_srli_epi16(lowest, 8));
        lowest = _mm_min_epu8(lowest, _mm_srli_epi32(lowest, 16));
        _mm256_store_si256((__m256i *)folded->exponents[r],
                           _mm256_add_epi64(_mm256_cvtepu32_epi64(lowest),
                                            _mm256_set1_epi64x(-1)));
        lowest = _mm_shuffle_epi8(
            lowest, _mm_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12));
        // The factor of a block: its mantissa, and twice that where its
        // exponent is above the lowest.
        const __m128i factors = _mm_add_epi8(
            mantissas, _mm_and_si128(mantissas, _mm_cmpgt_epi8(exponents, lowest)));
        // The factors as the registers below take them: those of blocks 0
        // and 2 of the four groups, and those of blocks 1 and 3.
        const __m128i order = _mm_shuffle_epi8(
            factors, _mm_setr_epi8(0, 4, 8, 12, 2, 6, 10, 14, 1, 5, 9, 13, 3, 7, 11, 15));
        const __m256i factors02 = _mm256_cvtepu8_epi32(order);
        const __m256i factors13 = _mm256_cvtepu8_epi32(_mm_srli_si128(order, 8));

        // The elements of the four groups, 32 bytes each, are woven four
        // bytes at a time: a register then holds four bytes of each group
        // in turn, from one block in its low half and from another in its
        // high half.
        const __m256i group0 = _mm256_loadu_si256((const __m256i *)(elements));
        const __m256i group1 = _mm256_loadu_si256((const __m256i *)(elements + 32));
        const __m256i group2 = _mm256_loadu_si256((const __m256i *)(elements + 64));
        const __m256i group3 = _mm256_loadu_si256((const __m256i *)(elements + 96));
        const __m256i low01 = _mm256_unpacklo_epi32(group0, group1);
        const __m256i high01 = _mm256_unpackhi_epi32(group0, group1);
        const __m256i low23 = _mm256_unpacklo_epi32(group2, group3);
        const __m256i high23 = _mm256_unpackhi_epi32(group2, group3);
        __m256i *const to = (__m256i *)folded->elements[r];

        nvfp4_widen_avx2(to, _mm256_unpacklo_epi64(low01, low23), factors02);
        nvfp4_widen_avx2(to + 4, _mm256_unpackhi_epi64(low01, low23), factors02);
        nvfp4_widen_avx2(to + 8, _mm256_unpacklo_epi64(high01, high23), factors13);
        nvfp4_widen_avx2(to + 12, _mm256_unpackhi_epi64(high01, high23), factors13);
    }
}

// Folds the group that begins at element `at` of each of the given
// vectors: its parts are its blocks, and the factor of a block is the
// mantissa of its scale.
NVFP4_AVX2 void nvfp4_fold_group_avx2(struct nvfp4_folded *folded, const struct nvfp4 *matrix,
                                      size_t row, size_t rows, size_t at)
{
    for (size_t r = 0; r < rows; r++) {
        const uint8_t *const elements =
            matrix->elements + nvfp4_elements_bytes(row + r, matrix->length) + at / 2;
        const uint8_t *const scales =
            matrix->scales + nvfp4_scales_bytes(row + r, matrix->length) + at / NVFP4_BLOCK;
        __m128i mantissas;
        __m128i exponents;

        nvfp4_scales_avx2(&mantissas, &exponents, _mm_loadu_si32(scales));
        _mm256_store_si256((__m256i *)folded->exponents[r],
                           _mm256_add_epi64(_mm256_cvtepu8_epi64(exponents),
                                            _mm256_set1_epi64x(-1)));
        // The 32 bytes of the group, eight of each block, become four of
        // each block in turn: the first four of each in the low half of
        // the register and the other four in its high half.
        const __m256i woven = _mm256_permutevar8x32_epi32(
            _mm256_loadu_si256((const __m256i *)elements),
            _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));

        nvfp4_widen_avx2((__m256i *)folded->elements[r], woven,
                         _mm256_cvtepu8_epi32(_mm_shuffle_epi32(mantissas, 0)));
    }
}

// The assembly below names the vectors of a piece by their distance in
// bytes.
static_assert(sizeof(int16_t[NVFP4_QUAD]) == 512);

// Adds the dots of a pair of vectors over a piece to the total of the
// pair, which holds the share of each of the four parts apart. The dots
// come as eight sums, those of the four parts twice, and each part is
// shifted by the powers of two that its scales left out.
NVFP4_AVX2_INLINE void nvfp4_total_avx2(__m256i *total, __m256i dots, __m256i left,
                                        const int64_t right[static 4])
{
    const __m128i parts = _mm_add_epi32(_mm256_castsi256_si128(dots),
                                        _mm256_extracti128_si256(dots, 1));
    const __m256i shifts = _mm256_add_epi64(left, _mm256_load_si256((const __m256i *)right));

    *total = _mm256_add_epi64(*total, _mm256_sllv_epi64(_mm256_cvtepi32_epi64(parts), shifts));
}

// The loops over the registers of a piece are written in assembly, every
// step of them. Left to the compiler, each sum moves from one register to
// another and back on every step, and the count of the loop is one more
// thing for the processor to predict: together a third of the time on some
// processors. The compiler still chooses the registers.

// One vector of the left with four of the right: a step takes a register
// of each.
#define NVFP4_STEP4(at)                                                                       \
    "vmovdqa " #at "(%[x]), %[u]\n\t"                                                         \
    "vpmaddwd " #at "(%[y]), %[u], %[p0]\n\t"                                                 \
    "vpmaddwd " #at "+512(%[y]), %[u], %[p1]\n\t"                                             \
    "vpmaddwd " #at "+1024(%[y]), %[u], %[p2]\n\t"                                            \
    "vpmaddwd " #at "+1536(%[y]), %[u], %[p3]\n\t"                                            \
    "vpaddd %[p0], %[d0], %[d0]\n\t"                                                          \
    "vpaddd %[p1], %[d1], %[d1]\n\t"                                                          \
    "vpaddd %[p2], %[d2], %[d2]\n\t"                                                          \
    "vpaddd %[p3], %[d3], %[d3]\n\t"

#define NVFP4_STEPS4(steps)                                                                   \
    __asm__(steps                                                                             \
            : [d0] "+x"(d0), [d1] "+x"(d1), [d2] "+x"(d2), [d3] "+x"(d3), [u] "=&x"(u),       \
              [p0] "=&x"(p0), [p1] "=&x"(p1), [p2] "=&x"(p2), [p3] "=&x"(p3)                  \
            : [x] "r"(x), [y] "r"(y), "m"(*left), "m"(*right))

NVFP4_AVX2_INLINE void nvfp4_pairs4_avx2(__m256i totals[static 4],
                                         const struct nvfp4_folded *left, size_t i,
                                         const struct nvfp4_folded *right, size_t j, bool quad)
{
    const int16_t *const x = left->elements[i];
    const int16_t *const y = right->elements[j];
    const __m256i exponents = _mm256_load_si256((const __m256i *)left->exponents[i]);
    __m256i d0 = _mm256_setzero_si256();
    __m256i d1 = _mm256_setzero_si256();
    __m256i d2 = _mm256_setzero_si256();
    __m256i d3 = _mm256_setzero_si256();
    __m256i u, p0, p1, p2, p3;

    if (quad) {
        NVFP4_STEPS4(NVFP4_STEP4(0) NVFP4_STEP4(32) NVFP4_STEP4(64) NVFP4_STEP4(96)
                     NVFP4_STEP4(128) NVFP4_STEP4(160) NVFP4_STEP4(192) NVFP4_STEP4(224)
                     NVFP4_STEP4(256) NVFP4_STEP4(288) NVFP4_STEP4(320) NVFP4_STEP4(352)
                     NVFP4_STEP4(384) NVFP4_STEP4(416) NVFP4_STEP4(448) NVFP4_STEP4(480));
    } else {
        NVFP4_STEPS4(NVFP4_STEP4(0) NVFP4_STEP4(32) NVFP4_STEP4(64) NVFP4_STEP4(96));
    }
    nvfp4_total_avx2(&totals[0], d0, exponents, right->exponents[j]);
    nvfp4_total_avx2(&totals[1], d1, exponents, right->exponents[j + 1]);
    nvfp4_total_avx2(&totals[2], d2, exponents, right->exponents[j + 2]);
    nvfp4_total_avx2(&totals[3], d3, exponents, right->exponents[j + 3]);
}

// One vector of the left with one of the right: a step takes two registers
// of each, with a sum for each of the two.
#define NVFP4_STEP1(at)                                                                       \
    "vmovdqa " #at "(%[x]), %[u0]\n\t"                                                        \
    "vmovdqa " #at "+32(%[x]), %[u1]\n\t"                                                     \
    "vpmaddwd " #at "(%[y]), %[u0], %[u0]\n\t"                                                \
    "vpmaddwd " #at "+32(%[y]), %[u1], %[u1]\n\t"                                             \
    "vpaddd %[u0], %[d0], %[d0]\n\t"                                                          \
    "vpaddd %[u1], %[d1], %[d1]\n\t"

#define NVFP4_STEPS1(steps)                                                                   \
    __asm__(steps                                                                             \
            : [d0] "+x"(d0), [d1] "+x"(d1), [u0] "=&x"(u0), [u1] "=&x"(u1)                    \
            : [x] "r"(x), [y] "r"(y), "m"(*left), "m"(*right))

NVFP4_AVX2_INLINE void nvfp4_pairs1_avx2(__m256i *total, const struct nvfp4_folded *left,
                                         size_t i, const struct nvfp4_folded *right, size_t j,
                                         bool quad)
{
    const int16_t *const x = left->elements[i];
    const int16_t *const y = right->elements[j];
    __m256i d0 = _mm256_setzero_si256();
    __m256i d1 = _mm256_setzero_si256();
    __m256i u0, u1;

    if (quad) {
        NVFP4_STEPS1(NVFP4_STEP1(0) NVFP4_STEP1(64) NVFP4_STEP1(128) NVFP4_STEP1(192)
                     NVFP4_STEP1(256) NVFP4_STEP1(320) NVFP4_STEP1(384) NVFP4_STEP1(448));
    } else {
        NVFP4_STEPS1(NVFP4_STEP1(0) NVFP4_STEP1(64));
    }
    nvfp4_total_avx2(total, _mm256_add_epi32(d0, d1),
                     _mm256_load_si256((const __m256i *)left->exponents[i]),
                     right->exponents[j]);
}

// Every vector of the left with every vector of the right, over a piece
// that both are folded for.
NVFP4_AVX2_INLINE void nvfp4_pairs_avx2(__m256i totals[static NVFP4_TILE][NVFP4_TILE],
                                        const struct nvfp4_folded *left, size_t a_rows,
                                        const struct nvfp4_folded *right, size_t b_rows,
                                        bool quad)
{
    for (size_t i = 0; i < a_rows; i++) {
        size_t j = 0;

        for (; j + 4 <= b_rows; j += 4) {
            nvfp4_pairs4_avx2(&totals[i][j], left, i, right, j, quad);
        }
        for (; j < b_rows; j++) {
            nvfp4_pairs1_avx2(&totals[i][j], left, i, right, j, quad);
        }
    }
}

NVFP4_AVX2 void nvfp4_tile_avx2(int64_t sums[static NVFP4_TILE * NVFP4_TILE],
                                const struct nvfp4 *a, size_t a_row, size_t a_rows,
                                const struct nvfp4 *b, size_t b_row, size_t b_rows)
{
    struct nvfp4_folded left;
    struct nvfp4_folded right;
    __m256i totals[NVFP4_TILE][NVFP4_TILE];
    size_t at = 0;

    for (size_t i = 0; i < a_rows; i++) {
        for (size_t j = 0; j < b_rows; j++) {
            totals[i][j] = _mm256_setzero_si256();
        }
    }
    for (; a->length - at >= NVFP4_QUAD; at += NVFP4_QUAD) {
        nvfp4_fold_quad_avx2(&left, a, a_row, a_rows, at);
        nvfp4_fold_quad_avx2(&right, b, b_row, b_rows, at);
        nvfp4_pairs_avx2(totals, &left, a_rows, &right, b_rows, true);
    }
    for (; at < a->length; at += NVFP4_GROUP) {
        nvfp4_fold_group_avx2(&left, a, a_row, a_rows, at);
        nvfp4_fold_group_avx2(&right, b, b_row, b_rows, at);
        nvfp4_pairs_avx2(totals, &left, a_rows, &right, b_rows, false);
    }
    // The four shares of each total.
    for (size_t i = 0; i < a_rows; i++) {
        for (size_t j = 0; j < b_rows; j++) {
            const __m128i halves = _mm_add_epi64(_mm256_castsi256_si128(totals[i][j]),
                                                 _mm256_extracti128_si256(totals[i][j], 1));

            sums[NVFP4_TILE * i + j] +=
                _mm_cvtsi128_si64(halves) + _mm_extract_epi64(halves, 1);
        }
    }
}

const struct nvfp4_backend nvfp4_avx2 = {
    .scales_valid = nvfp4_scales_valid_avx2,
    .quantize = nvfp4_quantize_avx2,
    .quantize_transposable = nvfp4_quantize_transposable_avx2,
    .tile = nvfp4_tile_avx2,
};

#endif
