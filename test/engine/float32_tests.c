// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/float32.h"
#include "engine/float32_card.h"

#include "crypto/bytes.h"
#include "crypto/keccak.h"
#include "test/check.h"
#include "test/engine/float32_vectors.h"
#include "test/suites.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

// The numbers of the header.
static_assert(FLOAT32_LENGTH_MAX == 65536 && FLOAT32_ROW_MAX == 16777216 && FLOAT32_HEAD == 64);

enum : size_t {
    // The most floats of an array of the tests, but for the longest row of
    // scores.
    FLOATS_MAX = 65536,
    // An array that a function writes is followed by this many floats that
    // hold UNWRITTEN in every byte before the call.
    GUARD = 64,
    // The bytes that floats are drawn from: five for each.
    STREAM_MAX = 5 * FLOATS_MAX,
    DIGEST_LEN = 32,
};

enum : uint8_t { UNWRITTEN = 0x5c };

enum : uint32_t {
    SIGN = 0x80000000,
    ONE = 0x3f800000,
    LARGEST = 0x7f7fffff,
    // The smallest float with a whole mantissa.
    SMALLEST = 0x00800000,
};

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

static float inputs[FLOATS_MAX + GUARD];
static float others[FLOATS_MAX + GUARD];
static float outputs[FLOATS_MAX + GUARD];
static float again[FLOATS_MAX + GUARD];
static float scales[FLOATS_MAX + GUARD];
static float scales_again[FLOATS_MAX + GUARD];
static float gradients[FLOATS_MAX + GUARD];
static float backs[FLOATS_MAX + GUARD];
static float spare[FLOATS_MAX + GUARD];
static uint8_t stream[STREAM_MAX];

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

// An array that a function is to write `count` floats of, with UNWRITTEN
// in every byte of them and of the floats after them.
static float *fresh(float *array, size_t count)
{
    assert(count <= FLOATS_MAX);
    memset(array, UNWRITTEN, (count + GUARD) * sizeof(float));
    return array;
}

// Whether the floats after the first `count` are as fresh() left them.
static bool kept(const float *array, size_t count)
{
    return all_bytes((const uint8_t *)(const void *)(array + count), GUARD * sizeof(float),
                     UNWRITTEN);
}

// Whether two arrays hold the same floats, bit for bit.
static bool same(const float *a, const float *b, size_t count)
{
    return memcmp(a, b, count * sizeof(float)) == 0;
}

// Whether every one of `count` floats is the given one, bit for bit.
static bool all_floats(const float *values, size_t count, uint32_t bits)
{
    bool all = true;

    for (size_t i = 0; i < count; i++) {
        all &= bits_of(values[i]) == bits;
    }
    return all;
}

// Floats as float32_vectors.h describes them.
static void draw_floats(float *values, size_t count, uint8_t number, unsigned low, unsigned span,
                        unsigned zeros)
{
    static const char label[] = "ResonanceNet float32 test floats";
    uint8_t input[sizeof label];

    assert(5 * count <= sizeof stream);
    memcpy(input, label, sizeof label - 1);
    input[sizeof label - 1] = number;
    shake256(stream, 5 * count, input, sizeof input);
    for (size_t i = 0; i < count; i++) {
        const uint32_t r = load32_le(stream + 5 * i);
        const uint32_t bits = (r & 0x807fffff) | (low + (r >> 23 & 255) % span) << 23;

        values[i] = float_of(stream[5 * i + 4] < zeros ? bits & SIGN : bits);
    }
}

// The digest that float32_vectors.h gives of floats: four bytes each,
// the lowest first.
static void check_floats_digest(const float *values, size_t count, const char *hex)
{
    struct keccak sponge;
    uint8_t digest[DIGEST_LEN];
    uint8_t expected[DIGEST_LEN];

    shake256_init(&sponge);
    for (size_t i = 0; i < count; i++) {
        uint8_t bytes[4];

        store32_le(bytes, bits_of(values[i]));
        keccak_absorb(&sponge, bytes, sizeof bytes);
    }
    keccak_squeeze(&sponge, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, hex) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// A second opinion, of the processor: it adds and multiplies floats to the
// nearest one as float32.h does, and differs only in what it makes of the
// floats at the two ends.

// Whether float32.h takes a float as the processor does: a zero, or a
// float with a whole mantissa.
static bool plain(uint32_t bits)
{
    const uint32_t field = bits >> 23 & 255;

    return (bits & ~SIGN) == 0 || (field >= 1 && field <= 254);
}

// What float32.h has for a result of the processor: a zero without a sign
// for one below the smallest float with a whole mantissa, and the largest
// float for one beyond it.
static uint32_t made_of(float result)
{
    const uint32_t bits = bits_of(result);
    const uint32_t field = bits >> 23 & 255;

    if (field == 0) {
        return 0;
    }
    return field == 255 ? (bits & SIGN) | LARGEST : bits;
}

// The sum of two floats. One that the processor has below the smallest
// float with a whole mantissa is exact there, so it is below that float.
static uint32_t processor_sum(uint32_t a, uint32_t b)
{
    volatile float x = float_of(a);
    volatile float y = float_of(b);
    volatile float sum = x + y;

    return made_of(sum);
}

// The square of a float that is above zero. No opinion where the
// processor has the smallest float with a whole mantissa: it rounds what
// is below that float to a coarser last place than float32.h, and so comes
// up to it from further below.
static bool processor_square(uint32_t *square, uint32_t value)
{
    volatile float x = float_of(value);
    volatile float product = x * x;

    if ((value & SIGN) != 0) {
        *square = 0;
        return true;
    }
    *square = made_of(product);
    return bits_of(product) != SMALLEST;
}

// What comes back through the square: twice a float that is above zero
// times a gradient, which is exact as a double and which the processor
// then rounds to a float. No opinion where that float is the smallest
// with a whole mantissa, as for the square.
static bool processor_back(uint32_t *back, uint32_t value, uint32_t gradient)
{
    volatile double x = (double)float_of(value);
    volatile double g = (double)float_of(gradient);
    volatile float product = (float)(2 * x * g);

    if ((value & SIGN) != 0) {
        *back = 0;
        return true;
    }
    *back = made_of(product);
    return (bits_of(product) & ~SIGN) != SMALLEST;
}

static void check_sums(const float *sums, const float *a, const float *b, size_t count)
{
    size_t compared = 0;
    bool right = true;

    for (size_t i = 0; i < count; i++) {
        const uint32_t x = bits_of(a[i]);
        const uint32_t y = bits_of(b[i]);

        if (plain(x) && plain(y)) {
            right &= bits_of(sums[i]) == processor_sum(x, y);
            compared++;
        }
    }
    CHECK(right && 2 * compared >= count);
}

static void check_squares(const float *squares, const float *values, size_t count)
{
    size_t compared = 0;
    bool right = true;

    for (size_t i = 0; i < count; i++) {
        const uint32_t x = bits_of(values[i]);
        uint32_t square;

        if (plain(x) && processor_square(&square, x)) {
            right &= bits_of(squares[i]) == square;
            compared++;
        }
    }
    CHECK(right && 2 * compared >= count);
}

static void check_backs(const float *back, const float *values, const float *slopes, size_t count)
{
    size_t compared = 0;
    bool right = true;

    for (size_t i = 0; i < count; i++) {
        const uint32_t x = bits_of(values[i]);
        const uint32_t g = bits_of(slopes[i]);
        uint32_t expected;

        if (plain(x) && plain(g) && processor_back(&expected, x, g)) {
            right &= bits_of(back[i]) == expected;
            compared++;
        }
    }
    CHECK(right && 2 * compared >= count);
}

// The cases that float32_vectors.h lists one by one.
static void test_made(void)
{
    for (size_t i = 0; i < COUNT(float32_summed); i++) {
        const float a = float_of(float32_summed[i].a);
        const float b = float_of(float32_summed[i].b);
        float sum;

        float32_add(&sum, &a, &b, 1);
        CHECK(bits_of(sum) == float32_summed[i].sum);
        float32_add(&sum, &b, &a, 1);
        CHECK(bits_of(sum) == float32_summed[i].sum);
    }
    for (size_t i = 0; i < COUNT(float32_squared); i++) {
        const float value = float_of(float32_squared[i].value);
        float square;

        float32_square(&square, &value, 1);
        CHECK(bits_of(square) == float32_squared[i].square);
    }
    for (size_t i = 0; i < COUNT(float32_backed); i++) {
        const float value = float_of(float32_backed[i].value);
        const float gradient = float_of(float32_backed[i].gradient);
        float back;

        float32_square_back(&back, &value, &gradient, 1);
        CHECK(bits_of(back) == float32_backed[i].back);
    }
}

// Floats at every distance of their exponents and at both ends of them, as
// float32_vectors.h describes them: pairs to add in `inputs` and `others`,
// floats to square in `inputs`, and floats in `inputs` with gradients in
// `others` for what comes back through the square, of five exponents each.
// Each returns how many they are.
static const uint32_t swept_patterns[] = {0x000000, 0x7fffff, 0x000001,
                                          0x400000, 0x7ffffe, 0x2aaaaa};

static size_t sweep_sums(void)
{
    static const uint32_t bases[] = {1, 100, 227};
    enum : uint32_t { APART = 28 };
    size_t count = 0;

    for (size_t base = 0; base < COUNT(bases); base++) {
        for (uint32_t apart = 0; apart < APART; apart++) {
            for (size_t high = 0; high < COUNT(swept_patterns); high++) {
                for (size_t low = 0; low < COUNT(swept_patterns); low++) {
                    for (uint32_t signs = 0; signs < 4; signs++) {
                        const uint32_t a = (signs & 1) << 31 | (bases[base] + apart) << 23 |
                                           swept_patterns[high];
                        const uint32_t b = (signs >> 1) << 31 | bases[base] << 23 |
                                           swept_patterns[low];

                        inputs[count] = float_of(a);
                        others[count++] = float_of(b);
                        inputs[count] = float_of(b);
                        others[count++] = float_of(a);
                    }
                }
            }
        }
    }
    return count;
}

static size_t sweep_squares(void)
{
    size_t count = 0;

    for (uint32_t field = 1; field < 255; field++) {
        for (size_t pattern = 0; pattern < COUNT(swept_patterns); pattern++) {
            for (uint32_t sign = 0; sign < 2; sign++) {
                inputs[count++] = float_of(sign << 31 | field << 23 | swept_patterns[pattern]);
            }
        }
    }
    return count;
}

static size_t sweep_backs(void)
{
    static const uint32_t fields[] = {1, 64, 127, 190, 254};
    static const uint32_t slopes[] = {1, 63, 127, 191, 254};
    size_t count = 0;

    for (size_t field = 0; field < COUNT(fields); field++) {
        for (size_t slope = 0; slope < COUNT(slopes); slope++) {
            for (size_t high = 0; high < COUNT(swept_patterns); high++) {
                for (size_t low = 0; low < COUNT(swept_patterns); low++) {
                    for (uint32_t signs = 0; signs < 4; signs++) {
                        inputs[count] = float_of((signs & 1) << 31 | fields[field] << 23 |
                                                 swept_patterns[high]);
                        others[count++] = float_of((signs >> 1) << 31 | slopes[slope] << 23 |
                                                   swept_patterns[low]);
                    }
                }
            }
        }
    }
    return count;
}

// The sums and the squares of those floats, and what comes back.
static void test_swept(void)
{
    size_t count = sweep_sums();

    CHECK(count == 24192);
    float32_add(fresh(outputs, count), inputs, others, count);
    CHECK(kept(outputs, count));
    check_floats_digest(outputs, count, float32_swept_sums);
    check_sums(outputs, inputs, others, count);

    count = sweep_squares();
    CHECK(count == 3048);
    float32_square(fresh(outputs, count), inputs, count);
    CHECK(kept(outputs, count));
    check_floats_digest(outputs, count, float32_swept_squares);
    check_squares(outputs, inputs, count);

    count = sweep_backs();
    CHECK(count == 3600);
    float32_square_back(fresh(outputs, count), inputs, others, count);
    CHECK(kept(outputs, count));
    check_floats_digest(outputs, count, float32_swept_backs);
    check_backs(outputs, inputs, others, count);
}

// Drawn floats: the sums and the squares against the model and against the
// processor, also where an array that is read is the one that is written.
static void test_drawn(void)
{
    for (size_t i = 0; i < COUNT(float32_drawn); i++) {
        const struct float32_drawn *const drawn = &float32_drawn[i];
        const size_t count = drawn->count;
        const size_t bytes = count * sizeof(float);
        const float *const a = inputs;
        const float *const b = inputs + count;

        draw_floats(inputs, 2 * count, drawn->number, drawn->low, drawn->span, drawn->zeros);
        float32_add(fresh(outputs, count), a, b, count);
        CHECK(kept(outputs, count));
        check_floats_digest(outputs, count, drawn->sums);
        check_sums(outputs, a, b, count);
        memcpy(fresh(again, count), a, bytes);
        float32_add(again, again, b, count);
        CHECK(kept(again, count) && same(again, outputs, count));
        memcpy(fresh(again, count), b, bytes);
        float32_add(again, a, again, count);
        CHECK(kept(again, count) && same(again, outputs, count));
        // The order of the two makes no difference.
        float32_add(fresh(again, count), b, a, count);
        CHECK(same(again, outputs, count));

        float32_square(fresh(outputs, count), a, count);
        CHECK(kept(outputs, count));
        check_floats_digest(outputs, count, drawn->squares);
        check_squares(outputs, a, count);
        memcpy(fresh(again, count), a, bytes);
        float32_square(again, again, count);
        CHECK(kept(again, count) && same(again, outputs, count));

        // What comes back through the square, with the second half as the
        // gradients.
        CHECK(float32_drawn_back[i].number == drawn->number);
        float32_square_back(fresh(outputs, count), a, b, count);
        CHECK(kept(outputs, count));
        check_floats_digest(outputs, count, float32_drawn_back[i].backs);
        check_backs(outputs, a, b, count);
        memcpy(fresh(again, count), a, bytes);
        float32_square_back(again, again, b, count);
        CHECK(kept(again, count) && same(again, outputs, count));
        memcpy(fresh(again, count), b, bytes);
        float32_square_back(again, a, again, count);
        CHECK(kept(again, count) && same(again, outputs, count));
    }
    static_assert(COUNT(float32_drawn_back) == COUNT(float32_drawn));
}

// What float32.h takes a float as, as a double.
static double taken(float value)
{
    const uint32_t bits = bits_of(value);
    const uint32_t field = bits >> 23 & 255;

    if (field == 0) {
        return 0;
    }
    return (double)(field == 255 ? float_of((bits & SIGN) | LARGEST) : value);
}

static bool near(double a, double b, double within)
{
    return (a > b ? a - b : b - a) <= within;
}

// A float with `up` more in its exponent, which is times that power of
// two; a zero stays one.
static float shifted(float value, int up)
{
    const uint32_t bits = bits_of(value);

    return (bits >> 23 & 255) == 0 ? value : float_of(bits + ((uint32_t)up << 23));
}

// What a vector that is divided by its root mean square is, in doubles:
// the scale squared times the mean square is one, and every output is its
// float times the scale. Left out where the scale is beyond what a float
// holds.
static void check_normed(const float *normed, float scale, const float *values, size_t length)
{
    const double smallest = (double)float_of(SMALLEST);
    const double by = (double)scale;
    double mean = 0;
    bool right = true;

    if (bits_of(scale) == LARGEST) {
        return;
    }
    for (size_t i = 0; i < length; i++) {
        mean += taken(values[i]) * taken(values[i]);
    }
    mean /= (double)length;
    // The scale is zero for a vector of zeros, and for one whose root mean
    // square is beyond one over the smallest float with a whole mantissa.
    if (bits_of(scale) == 0) {
        CHECK(mean == 0 || mean > 1 / (smallest * smallest * 1.01));
        return;
    }
    right &= near(by * by * mean, 1, 1e-6);
    for (size_t i = 0; i < length; i++) {
        const double expected = taken(values[i]) * by;
        const double size = expected < 0 ? -expected : expected;

        if (size < smallest * (1 - 1e-6)) {
            right &= bits_of(normed[i]) == 0;
        } else if (size > smallest * (1 + 1e-6)) {
            right &= near((double)normed[i], expected, size * 1e-6);
        }
    }
    CHECK(right);
}

static void test_normed(void)
{
    for (size_t i = 0; i < COUNT(float32_normed); i++) {
        const struct float32_normed *const normed = &float32_normed[i];
        const size_t rows = normed->rows;
        const size_t length = normed->length;
        const size_t count = rows * length;

        draw_floats(inputs, count, normed->number, normed->low, normed->span, normed->zeros);
        float32_norm(fresh(outputs, count), fresh(scales, rows), inputs, rows, length);
        CHECK(kept(outputs, count) && kept(scales, rows));
        check_floats_digest(outputs, count, normed->normed);
        check_floats_digest(scales, rows, normed->scales);
        for (size_t row = 0; row < rows; row++) {
            check_normed(outputs + row * length, scales[row], inputs + row * length, length);
        }
        // Without the scales, and where the vectors were.
        float32_norm(fresh(again, count), nullptr, inputs, rows, length);
        CHECK(kept(again, count) && same(again, outputs, count));
        memcpy(fresh(again, count), inputs, count * sizeof(float));
        float32_norm(again, fresh(scales_again, rows), again, rows, length);
        CHECK(kept(again, count) && same(again, outputs, count));
        CHECK(kept(scales_again, rows) && same(scales_again, scales, rows));
    }

    // Vectors of floats that are all the same.
    for (size_t i = 0; i < COUNT(float32_same); i++) {
        const struct float32_same *const made = &float32_same[i];
        float scale;

        for (size_t at = 0; at < made->length; at++) {
            inputs[at] = float_of(made->value);
        }
        float32_norm(fresh(outputs, made->length), &scale, inputs, 1, made->length);
        CHECK(kept(outputs, made->length) && all_floats(outputs, made->length, made->normed));
        CHECK(bits_of(scale) == made->scale);
    }

    // Drawn vectors with one float that is far above the others.
    for (size_t i = 0; i < COUNT(float32_among); i++) {
        const struct float32_among *const among = &float32_among[i];
        float scale;

        draw_floats(inputs, among->length, among->number, among->low, among->span, 0);
        inputs[0] = float_of(among->one);
        float32_norm(fresh(outputs, among->length), &scale, inputs, 1, among->length);
        CHECK(kept(outputs, among->length) && bits_of(scale) == among->scale);
        check_floats_digest(outputs, among->length, among->normed);
        check_normed(outputs, scale, inputs, among->length);
    }

    // Vectors of one float and others that are all the same.
    for (size_t i = 0; i < COUNT(float32_mixed); i++) {
        const struct float32_mixed *const mixed = &float32_mixed[i];
        float scale;

        inputs[0] = float_of(mixed->one);
        for (size_t at = 1; at < mixed->length; at++) {
            inputs[at] = float_of(mixed->others);
        }
        float32_norm(fresh(outputs, mixed->length), &scale, inputs, 1, mixed->length);
        CHECK(kept(outputs, mixed->length) && bits_of(outputs[0]) == mixed->normed);
        CHECK(all_floats(outputs + 1, mixed->length - 1, mixed->normed_others));
        CHECK(bits_of(scale) == mixed->scale);
    }
}

// What follows for the norm from what it is, without a known answer.
static void test_norm_kinds(void)
{
    enum : size_t { ROWS = 6, LENGTH = 200, FLOATS = ROWS * LENGTH, SINGLE = 65536 };
    bool right = true;

    draw_floats(inputs, FLOATS, 60, 118, 12, 16);
    float32_norm(outputs, scales, inputs, ROWS, LENGTH);

    // Times a power of two: the same floats, and the scale over that power.
    for (int up = -40; up <= 40; up += 80) {
        for (size_t i = 0; i < FLOATS; i++) {
            others[i] = shifted(inputs[i], up);
        }
        float32_norm(again, scales_again, others, ROWS, LENGTH);
        CHECK(same(again, outputs, FLOATS));
        for (size_t row = 0; row < ROWS; row++) {
            right &= bits_of(scales_again[row]) == bits_of(shifted(scales[row], -up));
        }
    }
    CHECK(right);

    // Every float with the other sign: so the outputs that are not zero,
    // and the same scale.
    for (size_t i = 0; i < FLOATS; i++) {
        others[i] = float_of(bits_of(inputs[i]) ^ SIGN);
    }
    float32_norm(again, scales_again, others, ROWS, LENGTH);
    right = same(scales_again, scales, ROWS);
    for (size_t i = 0; i < FLOATS; i++) {
        const uint32_t bits = bits_of(outputs[i]);

        right &= bits_of(again[i]) == (bits == 0 ? 0 : bits ^ SIGN);
    }
    CHECK(right);

    // The floats of each vector in the other order: so the outputs.
    for (size_t i = 0; i < FLOATS; i++) {
        others[i] = inputs[i - i % LENGTH + LENGTH - 1 - i % LENGTH];
    }
    float32_norm(again, scales_again, others, ROWS, LENGTH);
    right = same(scales_again, scales, ROWS);
    for (size_t i = 0; i < FLOATS; i++) {
        right &= bits_of(again[i]) == bits_of(outputs[i - i % LENGTH + LENGTH - 1 - i % LENGTH]);
    }
    CHECK(right);

    // A vector by itself is what it is among others.
    for (size_t row = 0; row < ROWS; row++) {
        float32_norm(again, scales_again, inputs + row * LENGTH, 1, LENGTH);
        CHECK(same(again, outputs + row * LENGTH, LENGTH));
        CHECK(bits_of(scales_again[0]) == bits_of(scales[row]));
    }

    // Vectors of one float: it becomes one, with its sign, and the scale
    // times it is one.
    draw_floats(inputs, SINGLE, 61, 1, 254, 8);
    float32_norm(fresh(outputs, SINGLE), fresh(scales, SINGLE), inputs, SINGLE, 1);
    CHECK(kept(outputs, SINGLE) && kept(scales, SINGLE));
    right = true;
    for (size_t i = 0; i < SINGLE; i++) {
        const uint32_t bits = bits_of(inputs[i]);
        const double size = (double)float_of(bits & ~SIGN);

        if ((bits & ~SIGN) == 0) {
            right &= bits_of(outputs[i]) == 0 && bits_of(scales[i]) == 0;
        } else {
            right &= bits_of(outputs[i]) == ((bits & SIGN) | ONE);
            // One over a float beyond 2^126 is below the smallest float.
            right &= bits_of(scales[i]) == 0 ? size > 0x1p126
                                             : near((double)scales[i] * size, 1, 1e-6);
        }
    }
    CHECK(right);

    // Zeros of every kind: a zero of either sign, and what counts as one.
    static const uint32_t zeros[] = {0, SIGN, 0x00000001, 0x807fffff, 0x007fffff, 0};

    for (size_t i = 0; i < COUNT(zeros); i++) {
        inputs[i] = float_of(zeros[i]);
    }
    float32_norm(fresh(outputs, COUNT(zeros)), fresh(scales, 2), inputs, 2, COUNT(zeros) / 2);
    CHECK(all_floats(outputs, COUNT(zeros), 0) && all_floats(scales, 2, 0));
    CHECK(kept(outputs, COUNT(zeros)) && kept(scales, 2));
}

// The place at which a row stands.
static uint64_t place_of(const struct float32_turned *turned, size_t row)
{
    return turned->first + row % turned->period;
}

static void test_turned(void)
{
    for (size_t i = 0; i < COUNT(float32_turned); i++) {
        const struct float32_turned *const turned = &float32_turned[i];
        const size_t rows = turned->rows;
        const size_t length = turned->length;
        const size_t count = rows * length;

        draw_floats(inputs, count, turned->number, turned->low, turned->span, turned->zeros);
        float32_turn(fresh(outputs, count), inputs, rows, length, turned->first, turned->period,
                     turned->back);
        CHECK(kept(outputs, count));
        check_floats_digest(outputs, count, turned->turned);
        // Where the vectors were.
        memcpy(fresh(again, count), inputs, count * sizeof(float));
        float32_turn(again, again, rows, length, turned->first, turned->period, turned->back);
        CHECK(kept(again, count) && same(again, outputs, count));
        // Each vector by itself, at its place.
        fresh(again, count);
        for (size_t row = 0; row < rows; row++) {
            float32_turn(again + row * length, inputs + row * length, 1, length,
                         place_of(turned, row), 1, turned->back);
        }
        CHECK(kept(again, count) && same(again, outputs, count));
    }
}

// What follows for the turn from what it is.
static void test_turn_kinds(void)
{
    enum : size_t { ROWS = 40, LENGTH = 128, FLOATS = ROWS * LENGTH };
    // The cosine and the sine of one radian.
    const double cosine = 0.5403023058681398;
    const double sine = 0.8414709848078965;
    bool right = true;

    // At the place zero nothing turns. The floats are without a zero below
    // zero, which comes out as the zero that has no sign.
    draw_floats(inputs, FLOATS, 62, 118, 12, 0);
    float32_turn(fresh(outputs, FLOATS), inputs, ROWS, LENGTH, 0, 1, false);
    CHECK(same(outputs, inputs, FLOATS));
    float32_turn(fresh(outputs, FLOATS), inputs, ROWS, LENGTH, 0, 1, true);
    CHECK(same(outputs, inputs, FLOATS));

    // A pair keeps its length, and the turn back undoes the turn, at small
    // places, at large ones and around the end of the numbers.
    static const uint64_t firsts[] = {0, 1000000, UINT64_C(1) << 40, UINT64_MAX - 17};

    for (size_t i = 0; i < COUNT(firsts); i++) {
        float32_turn(outputs, inputs, ROWS, LENGTH, firsts[i], ROWS, false);
        float32_turn(again, outputs, ROWS, LENGTH, firsts[i], ROWS, true);
        for (size_t at = 0; at < FLOATS; at += 2) {
            const double a = (double)inputs[at];
            const double b = (double)inputs[at + 1];
            const double c = (double)outputs[at];
            const double d = (double)outputs[at + 1];
            const double length = a * a + b * b;

            const double off_a = (double)again[at] - a;
            const double off_b = (double)again[at + 1] - b;

            // The squares of the lengths, and of what the floats are off by.
            right &= near(c * c + d * d, length, length * 0x1p-21);
            right &= off_a * off_a + off_b * off_b <= length * 1e-12;
        }
    }
    CHECK(right);

    // The heads of a vector turn alike.
    memcpy(inputs + FLOAT32_HEAD, inputs, FLOAT32_HEAD * sizeof(float));
    float32_turn(outputs, inputs, 1, LENGTH, 12345, 1, false);
    CHECK(same(outputs + FLOAT32_HEAD, outputs, FLOAT32_HEAD));

    // Pair i turns by 10000^(-i/32) radians from one place to the next: the
    // pairs 0, 8, 16 and 24 by one radian at the places 1, 10, 100 and
    // 1000. The pair (1, 0) so comes to the cosine and the sine of it, and
    // (0, 1) to the sine below zero and the cosine; the other way round
    // the sine has the other sign.
    static const uint64_t places[] = {1, 10, 100, 1000};

    right = true;
    for (size_t i = 0; i < COUNT(places); i++) {
        for (unsigned back = 0; back < 2; back++) {
            const double way = back != 0 ? -1 : 1;

            for (size_t at = 0; at < 2 * FLOAT32_HEAD; at++) {
                inputs[at] = float_of((at % 2 == 0) == (at < FLOAT32_HEAD) ? ONE : 0);
            }
            float32_turn(outputs, inputs, 2, FLOAT32_HEAD, places[i], 1, back != 0);
            right &= near((double)outputs[16 * i], cosine, 1e-6);
            right &= near((double)outputs[16 * i + 1], way * sine, 1e-6);
            right &= near((double)outputs[FLOAT32_HEAD + 16 * i], -way * sine, 1e-6);
            right &= near((double)outputs[FLOAT32_HEAD + 16 * i + 1], cosine, 1e-6);
        }
    }
    CHECK(right);
}

// What the shares of a row are, in doubles: they come to one, none is
// below zero, and a larger score has no smaller share.
static void check_shares(const float *shares, const float *row, size_t taken_scores)
{
    double sum = 0;
    bool right = true;

    for (size_t i = 0; i < taken_scores; i++) {
        sum += (double)shares[i];
        right &= bits_of(shares[i]) >> 31 == 0;
    }
    right &= near(sum, 1, 0x1p-23);
    // Each score against the next, whatever the power of two that they are
    // taken times. The shares are above zero, where the order of floats is
    // the order of their bits.
    for (size_t i = 0; i + 1 < taken_scores; i++) {
        const double a = taken(row[i]);
        const double b = taken(row[i + 1]);
        const uint32_t share_a = bits_of(shares[i]);
        const uint32_t share_b = bits_of(shares[i + 1]);

        right &= a < b ? share_a <= share_b : a > b ? share_a >= share_b : share_a == share_b;
    }
    CHECK(right);
}

static void test_shared(void)
{
    for (size_t i = 0; i < COUNT(float32_shared); i++) {
        const struct float32_shared *const shared = &float32_shared[i];
        const size_t rows = shared->rows;
        const size_t length = shared->length;
        const size_t count = rows * length;

        draw_floats(inputs, count, shared->number, shared->low, shared->span, shared->zeros);
        float32_softmax(fresh(outputs, count), inputs, rows, length, shared->power,
                        shared->causal);
        CHECK(kept(outputs, count));
        check_floats_digest(outputs, count, shared->shares);
        for (size_t row = 0; row < rows; row++) {
            const size_t taken_scores = shared->causal ? row % length + 1 : length;
            const float *const out = outputs + row * length;

            check_shares(out, inputs + row * length, taken_scores);
            CHECK(all_floats(out + taken_scores, length - taken_scores, 0));
            // The scores that a row has are a row by themselves.
            float32_softmax(fresh(again, taken_scores), inputs + row * length, 1, taken_scores,
                            shared->power, false);
            CHECK(kept(again, taken_scores) && same(again, out, taken_scores));
        }
        // Where the scores were.
        memcpy(fresh(again, count), inputs, count * sizeof(float));
        float32_softmax(again, again, rows, length, shared->power, shared->causal);
        CHECK(kept(again, count) && same(again, outputs, count));
    }

    // Rows of one score and others that are all the same.
    for (size_t i = 0; i < COUNT(float32_two); i++) {
        const struct float32_two *const two = &float32_two[i];

        inputs[0] = float_of(two->one);
        for (size_t at = 1; at < two->length; at++) {
            inputs[at] = float_of(two->others);
        }
        float32_softmax(fresh(outputs, two->length), inputs, 1, two->length, two->power, false);
        CHECK(kept(outputs, two->length) && bits_of(outputs[0]) == two->share);
        CHECK(all_floats(outputs + 1, two->length - 1, two->shares));
    }
}

// One over a whole number, as the processor divides.
static uint32_t one_over(size_t number)
{
    volatile float one = 1;
    volatile float by = (float)number;
    volatile float quotient = one / by;

    return bits_of(quotient);
}

// What follows for the shares from what they are.
static void test_share_kinds(void)
{
    enum : size_t { ROWS = 8, LENGTH = 96, FLOATS = ROWS * LENGTH };
    static const size_t lengths[] = {1, 2, 3, 5, 64, 1000, 65536};
    bool right = true;

    // Scores that are all the same share alike: one over their number, to
    // the nearest float, whatever the score and the power of two.
    for (size_t i = 0; i < COUNT(lengths); i++) {
        for (size_t at = 0; at < lengths[i]; at++) {
            inputs[at] = float_of(0xc0e00000);
        }
        float32_softmax(fresh(outputs, lengths[i]), inputs, 1, lengths[i], 3, false);
        CHECK(kept(outputs, lengths[i]));
        CHECK(all_floats(outputs, lengths[i], one_over(lengths[i])));
    }

    // Scores that are multiples of 2^-12 below 16, so that every one of
    // them and every sum here is exact. The same number more in every
    // score of a row changes nothing; nor do scores times a power of two
    // that are taken times one over it.
    draw_floats(inputs, FLOATS, 63, 0, 256, 0);
    for (size_t i = 0; i < FLOATS; i++) {
        const int32_t whole = (int32_t)(bits_of(inputs[i]) & 0xffff) - 0x8000;

        inputs[i] = (float)whole / 4096;
    }
    float32_softmax(outputs, inputs, ROWS, LENGTH, 0, false);
    for (int more = -40; more <= 24; more += 64) {
        for (size_t i = 0; i < FLOATS; i++) {
            others[i] = inputs[i] + (float)more;
        }
        float32_softmax(again, others, ROWS, LENGTH, 0, false);
        CHECK(same(again, outputs, FLOATS));
    }
    for (int up = -64; up <= 64; up += 16) {
        for (size_t i = 0; i < FLOATS; i++) {
            others[i] = shifted(inputs[i], up);
        }
        float32_softmax(again, others, ROWS, LENGTH, -up, false);
        CHECK(same(again, outputs, FLOATS));
    }

    // The scores of a row in another order: so the shares.
    for (size_t i = 0; i < FLOATS; i++) {
        others[i] = inputs[i - i % LENGTH + LENGTH - 1 - i % LENGTH];
    }
    float32_softmax(again, others, ROWS, LENGTH, 0, false);
    for (size_t i = 0; i < FLOATS; i++) {
        right &= bits_of(again[i]) == bits_of(outputs[i - i % LENGTH + LENGTH - 1 - i % LENGTH]);
    }
    CHECK(right);

    // A score that lies below another by the natural logarithm of two has
    // half its share: thirds of one for a row of the two.
    inputs[0] = 0;
    inputs[1] = -0.6931471805599453f;
    float32_softmax(outputs, inputs, 1, 2, 0, false);
    CHECK(near((double)outputs[0], 2.0 / 3, 2e-7) && near((double)outputs[1], 1.0 / 3, 2e-7));
    inputs[1] = -8 * 0.6931471805599453f;
    float32_softmax(again, inputs, 1, 2, -3, false);
    CHECK(same(again, outputs, 2));
    inputs[0] = 1;
    inputs[1] = 0;
    float32_softmax(outputs, inputs, 1, 2, 0, false);
    CHECK(near((double)outputs[0] / (double)outputs[1], 2.718281828459045, 1e-6));
}

// The way back.

static double size_of(double value)
{
    return value < 0 ? -value : value;
}

// A power of two as a double.
static double two_to(int power)
{
    const uint64_t bits = (uint64_t)(1023 + power) << 52;
    double value;

    memcpy(&value, &bits, sizeof value);
    return value;
}

// What comes back to a vector that was divided by its root mean square,
// in doubles: s * (g - y * c) with c the mean of the products y * g. A
// float is compared where neither it nor a number on the way to it is
// beyond the largest float.
static void check_normed_back(const float *back, const float *normed, float scale,
                              const float *slopes, size_t length)
{
    const double smallest = (double)float_of(SMALLEST);
    const double largest = (double)float_of(LARGEST);
    const double by = taken(scale);
    double mean = 0;
    double most = 0;
    bool right = true;

    for (size_t i = 0; i < length; i++) {
        const double product = taken(normed[i]) * taken(slopes[i]);

        mean += product;
        most = size_of(product) > most ? size_of(product) : most;
    }
    mean /= (double)length;
    if (size_of(mean) >= largest) {
        return;
    }
    for (size_t i = 0; i < length; i++) {
        const double y = taken(normed[i]);
        const double g = taken(slopes[i]);
        const double along = y * mean;
        const double across = g - along;
        const double expected = by * across;
        // What the sum and the floats on the way may be off by: a part of
        // each of them, and the smallest float where one of them is cut
        // off to nothing.
        const double within =
            1e-6 * size_of(by) * (size_of(g) + size_of(along) + size_of(y) * most) +
            smallest * (2 * size_of(by) + 1);

        if (size_of(along) < largest && size_of(across) < largest &&
            size_of(expected) < largest * (1 - 1e-6)) {
            right &= near(taken(back[i]), expected, within);
        }
    }
    CHECK(right);
}

// A vector of float32_along[] and its gradients.
static void along_floats(float *normed, float *slopes, const struct float32_along *along)
{
    for (size_t at = 0; at < along->length; at++) {
        const bool other = at + 3 >= along->length;
        const size_t which = at + 3 - along->length;

        normed[at] = float_of(other ? along->others[which][0] : along->normed);
        slopes[at] = float_of(other ? along->others[which][1] : along->gradient);
    }
}

static void test_normed_back(void)
{
    for (size_t i = 0; i < COUNT(float32_normed_back); i++) {
        const struct float32_normed_back *const made = &float32_normed_back[i];
        const size_t rows = made->rows;
        const size_t length = made->length;
        const size_t count = rows * length;

        draw_floats(inputs, count, made->number, made->low, made->span, made->zeros);
        draw_floats(gradients, count, (uint8_t)(made->number + 1), made->gradients_low,
                    made->gradients_span, made->gradients_zeros);
        if (made->normed) {
            float32_norm(inputs, scales, inputs, rows, length);
        } else {
            draw_floats(scales, rows, (uint8_t)(made->number + 2), 120, 10, 0);
        }
        float32_norm_back(fresh(backs, count), inputs, scales, gradients, rows, length);
        CHECK(kept(backs, count));
        check_floats_digest(backs, count, made->back);
        for (size_t row = 0; row < rows; row++) {
            check_normed_back(backs + row * length, inputs + row * length, scales[row],
                              gradients + row * length, length);
        }
        // Where the normed floats were, and where the gradients were.
        memcpy(fresh(again, count), inputs, count * sizeof(float));
        float32_norm_back(again, again, scales, gradients, rows, length);
        CHECK(kept(again, count) && same(again, backs, count));
        memcpy(fresh(again, count), gradients, count * sizeof(float));
        float32_norm_back(again, inputs, scales, again, rows, length);
        CHECK(kept(again, count) && same(again, backs, count));
        // Each vector by itself.
        fresh(again, count);
        for (size_t row = 0; row < rows; row++) {
            float32_norm_back(again + row * length, inputs + row * length, scales + row,
                              gradients + row * length, 1, length);
        }
        CHECK(kept(again, count) && same(again, backs, count));
    }

    // Vectors of one product and others that are all the same and lie
    // below it, with the scale one.
    for (size_t i = 0; i < COUNT(float32_under); i++) {
        const struct float32_under *const below = &float32_under[i];
        const float scale = 1;

        inputs[0] = 1;
        gradients[0] = float_of(0x40490fdb);
        for (size_t at = 1; at < below->length; at++) {
            inputs[at] = float_of(below->others);
            gradients[at] = float_of(below->gradients);
        }
        float32_norm_back(fresh(backs, below->length), inputs, &scale, gradients, 1,
                          below->length);
        CHECK(kept(backs, below->length) && bits_of(backs[0]) == below->normed);
        CHECK(all_floats(backs + 1, below->length - 1, below->normed_others));
    }

    // Vectors that are made for what the sum of their products is.
    for (size_t i = 0; i < COUNT(float32_along); i++) {
        const struct float32_along *const along = &float32_along[i];
        const float scale = 1;

        along_floats(inputs, gradients, along);
        float32_norm_back(fresh(backs, along->length), inputs, &scale, gradients, 1,
                          along->length);
        CHECK(kept(backs, along->length));
        check_floats_digest(backs, along->length, along->back);
    }
}

// What follows for the way back of the norm from what it is.
static void test_norm_back_kinds(void)
{
    enum : size_t { ROWS = 6, LENGTH = 200, FLOATS = ROWS * LENGTH, FEW = 8, SHORT = 16 };
    bool right = true;

    draw_floats(inputs, FLOATS, 68, 118, 12, 16);
    draw_floats(gradients, FLOATS, 69, 118, 12, 16);
    float32_norm(outputs, scales, inputs, ROWS, LENGTH);
    float32_norm_back(backs, outputs, scales, gradients, ROWS, LENGTH);

    // The gradients times a power of two, or the scales times one: so
    // what comes back.
    for (int up = -30; up <= 30; up += 60) {
        for (size_t i = 0; i < FLOATS; i++) {
            others[i] = shifted(gradients[i], up);
        }
        float32_norm_back(again, outputs, scales, others, ROWS, LENGTH);
        for (size_t i = 0; i < FLOATS; i++) {
            right &= bits_of(again[i]) == bits_of(shifted(backs[i], up));
        }
        for (size_t row = 0; row < ROWS; row++) {
            scales_again[row] = shifted(scales[row], up);
        }
        float32_norm_back(again, outputs, scales_again, gradients, ROWS, LENGTH);
        for (size_t i = 0; i < FLOATS; i++) {
            right &= bits_of(again[i]) == bits_of(shifted(backs[i], up));
        }
    }
    CHECK(right);

    // Every gradient with the other sign: so what comes back and is not
    // zero.
    for (size_t i = 0; i < FLOATS; i++) {
        others[i] = float_of(bits_of(gradients[i]) ^ SIGN);
    }
    float32_norm_back(again, outputs, scales, others, ROWS, LENGTH);
    right = true;
    for (size_t i = 0; i < FLOATS; i++) {
        const uint32_t bits = bits_of(backs[i]);

        right &= bits_of(again[i]) == (bits == 0 ? 0 : bits ^ SIGN);
    }
    CHECK(right);

    // The floats of each vector and their gradients in the other order:
    // so what comes back. The sum of the products is the same number in
    // whatever order it is added up.
    for (size_t i = 0; i < FLOATS; i++) {
        const size_t other = i - i % LENGTH + LENGTH - 1 - i % LENGTH;

        others[i] = outputs[other];
        scales_again[i] = gradients[other];
    }
    float32_norm_back(again, others, scales, scales_again, ROWS, LENGTH);
    right = true;
    for (size_t i = 0; i < FLOATS; i++) {
        right &= bits_of(again[i]) == bits_of(backs[i - i % LENGTH + LENGTH - 1 - i % LENGTH]);
    }
    CHECK(right);

    // What comes back lies across the vector: its products with the normed
    // floats come to nothing beside their sizes. And along the vector
    // nothing comes back: the normed floats as their own gradients leave
    // what their mean square is off one by.
    right = true;
    for (size_t row = 0; row < ROWS; row++) {
        double sum = 0;
        double sizes = 0;

        for (size_t i = row * LENGTH; i < (row + 1) * LENGTH; i++) {
            sum += (double)outputs[i] * (double)backs[i];
            sizes += size_of((double)outputs[i] * (double)backs[i]);
        }
        right &= sizes > 0 && size_of(sum) <= sizes * 1e-5;
    }
    float32_norm_back(again, outputs, scales, outputs, ROWS, LENGTH);
    for (size_t i = 0; i < FLOATS; i++) {
        right &= size_of((double)again[i]) <=
                 0x1p-21 * (double)scales[i / LENGTH] * size_of((double)outputs[i]);
    }
    CHECK(right);

    // It is how the way forward changes: with one float of a vector a
    // little more and a little less, the sum of the gradients times the
    // normed floats changes by what comes back to that float times the
    // step.
    draw_floats(inputs, FEW * SHORT, 70, 125, 4, 0);
    draw_floats(gradients, FEW * SHORT, 71, 125, 4, 0);
    float32_norm(outputs, scales, inputs, FEW, SHORT);
    float32_norm_back(backs, outputs, scales, gradients, FEW, SHORT);
    right = true;
    for (size_t row = 0; row < FEW; row++) {
        const float *const x = inputs + row * SHORT;
        const float *const g = gradients + row * SHORT;
        double most = 0;

        for (size_t i = 0; i < SHORT; i++) {
            most = size_of((double)g[i]) > most ? size_of((double)g[i]) : most;
        }
        for (size_t at = 0; at < SHORT; at++) {
            float up[SHORT];
            float down[SHORT];
            double change = 0;

            memcpy(up, x, sizeof up);
            memcpy(down, x, sizeof down);
            up[at] = x[at] + x[at] / 64;
            down[at] = x[at] - x[at] / 64;
            const double step = (double)up[at] - (double)down[at];

            float32_norm(up, nullptr, up, 1, SHORT);
            float32_norm(down, nullptr, down, 1, SHORT);
            for (size_t i = 0; i < SHORT; i++) {
                change += (double)g[i] * ((double)up[i] - (double)down[i]);
            }
            right &= near(change / step, (double)backs[row * SHORT + at],
                          2e-3 * (double)scales[row] * most);
        }
    }
    CHECK(right);

    // A vector of zeros, as float32_norm() leaves it with the scale zero:
    // nothing comes back, whatever the gradients.
    for (size_t i = 0; i < LENGTH; i++) {
        others[i] = 0;
    }
    scales_again[0] = 0;
    float32_norm_back(fresh(again, LENGTH), others, scales_again, gradients, 1, LENGTH);
    CHECK(kept(again, LENGTH) && all_floats(again, LENGTH, 0));
}

// What comes back to the scores of a row, in doubles: p * (g - c) * 2^power
// with c the sum of the products p * g.
static void check_shared_back(const float *back, const float *shares, const float *slopes,
                              size_t taken_scores, int power)
{
    const double smallest = (double)float_of(SMALLEST);
    const double largest = (double)float_of(LARGEST);
    const double times = two_to(power);
    double sum = 0;
    double most = 0;
    bool right = true;

    for (size_t i = 0; i < taken_scores; i++) {
        const double product = taken(shares[i]) * taken(slopes[i]);

        sum += product;
        most = size_of(product) > most ? size_of(product) : most;
    }
    if (size_of(sum) >= largest) {
        return;
    }
    for (size_t i = 0; i < taken_scores; i++) {
        const double p = taken(shares[i]);
        const double g = taken(slopes[i]);
        const double apart = g - sum;
        const double expected = p * apart * times;
        const double within = 1e-6 * size_of(p) * times *
                                  (size_of(g) + size_of(sum) + (double)taken_scores * most) +
                              smallest * (size_of(p) * times + 1);

        if (size_of(apart) < largest && size_of(expected) < largest * (1 - 1e-6)) {
            right &= near(taken(back[i]), expected, within);
        }
    }
    CHECK(right);
}

static void test_shared_back(void)
{
    for (size_t i = 0; i < COUNT(float32_shared_back); i++) {
        const struct float32_shared_back *const made = &float32_shared_back[i];
        const size_t rows = made->rows;
        const size_t length = made->length;
        const size_t count = rows * length;

        draw_floats(inputs, count, made->number, made->low, made->span, made->zeros);
        draw_floats(gradients, count, (uint8_t)(made->number + 1), made->gradients_low,
                    made->gradients_span, made->gradients_zeros);
        if (made->shared) {
            float32_softmax(inputs, inputs, rows, length, made->power, made->causal);
        }
        float32_softmax_back(fresh(backs, count), inputs, gradients, rows, length, made->power,
                             made->causal);
        CHECK(kept(backs, count));
        check_floats_digest(backs, count, made->back);
        for (size_t row = 0; row < rows; row++) {
            const size_t taken_scores = made->causal ? row % length + 1 : length;
            const float *const out = backs + row * length;

            check_shared_back(out, inputs + row * length, gradients + row * length,
                              taken_scores, made->power);
            CHECK(all_floats(out + taken_scores, length - taken_scores, 0));
            // The scores that a row has are a row by themselves.
            float32_softmax_back(fresh(again, taken_scores), inputs + row * length,
                                 gradients + row * length, 1, taken_scores, made->power, false);
            CHECK(kept(again, taken_scores) && same(again, out, taken_scores));
        }
        // Where the shares were, and where the gradients were.
        memcpy(fresh(again, count), inputs, count * sizeof(float));
        float32_softmax_back(again, again, gradients, rows, length, made->power, made->causal);
        CHECK(kept(again, count) && same(again, backs, count));
        memcpy(fresh(again, count), gradients, count * sizeof(float));
        float32_softmax_back(again, inputs, again, rows, length, made->power, made->causal);
        CHECK(kept(again, count) && same(again, backs, count));
    }

    // Rows of one product and others that are all the same and lie below
    // it.
    for (size_t i = 0; i < COUNT(float32_under); i++) {
        const struct float32_under *const below = &float32_under[i];

        inputs[0] = 1;
        gradients[0] = float_of(0x40490fdb);
        for (size_t at = 1; at < below->length; at++) {
            inputs[at] = float_of(below->others);
            gradients[at] = float_of(below->gradients);
        }
        float32_softmax_back(fresh(backs, below->length), inputs, gradients, 1, below->length, 0,
                             false);
        CHECK(kept(backs, below->length) && bits_of(backs[0]) == below->shared);
        CHECK(all_floats(backs + 1, below->length - 1, below->shared_others));
    }
}

// What follows for the way back of the shares from what it is.
static void test_share_back_kinds(void)
{
    enum : size_t { ROWS = 8, LENGTH = 96, FLOATS = ROWS * LENGTH, FEW = 8, SHORT = 16 };
    static const size_t lengths[] = {1, 2, 4, 64, 4096, 65536};
    bool right = true;

    draw_floats(inputs, FLOATS, 72, 125, 4, 8);
    draw_floats(gradients, FLOATS, 73, 118, 12, 16);
    float32_softmax(outputs, inputs, ROWS, LENGTH, -1, false);
    float32_softmax_back(backs, outputs, gradients, ROWS, LENGTH, -1, false);

    // The gradients times a power of two, or another power of two for the
    // scores: what comes back times that power.
    for (int up = -30; up <= 30; up += 60) {
        for (size_t i = 0; i < FLOATS; i++) {
            others[i] = shifted(gradients[i], up);
        }
        float32_softmax_back(again, outputs, others, ROWS, LENGTH, -1, false);
        for (size_t i = 0; i < FLOATS; i++) {
            right &= bits_of(again[i]) == bits_of(shifted(backs[i], up));
        }
        float32_softmax_back(again, outputs, gradients, ROWS, LENGTH, up - 1, false);
        for (size_t i = 0; i < FLOATS; i++) {
            right &= bits_of(again[i]) == bits_of(shifted(backs[i], up));
        }
    }
    CHECK(right);

    // The shares of each row and their gradients in the other order: so
    // what comes back.
    for (size_t i = 0; i < FLOATS; i++) {
        const size_t other = i - i % LENGTH + LENGTH - 1 - i % LENGTH;

        others[i] = outputs[other];
        scales_again[i] = gradients[other];
    }
    float32_softmax_back(again, others, scales_again, ROWS, LENGTH, -1, false);
    right = true;
    for (size_t i = 0; i < FLOATS; i++) {
        right &= bits_of(again[i]) == bits_of(backs[i - i % LENGTH + LENGTH - 1 - i % LENGTH]);
    }
    CHECK(right);

    // The shares come to one whatever the scores are, so what comes back
    // to the scores of a row comes to nothing beside its sizes.
    right = true;
    for (size_t row = 0; row < ROWS; row++) {
        double sum = 0;
        double sizes = 0;

        for (size_t i = row * LENGTH; i < (row + 1) * LENGTH; i++) {
            sum += (double)backs[i];
            sizes += size_of((double)backs[i]);
        }
        right &= sizes > 0 && size_of(sum) <= sizes * 1e-5;
    }
    CHECK(right);

    // Gradients that are all the same change nothing: with shares that
    // come to one exactly, nothing comes back at all.
    for (size_t i = 0; i < COUNT(lengths); i++) {
        for (size_t at = 0; at < lengths[i]; at++) {
            inputs[at] = float_of(0xc0e00000);
            others[at] = float_of(0x40490fdb);
        }
        float32_softmax(outputs, inputs, 1, lengths[i], 0, false);
        float32_softmax_back(fresh(again, lengths[i]), outputs, others, 1, lengths[i], 0, false);
        CHECK(kept(again, lengths[i]) && all_floats(again, lengths[i], 0));
    }

    // It is how the way forward changes: with one score of a row a little
    // more and a little less, the sum of the gradients times the shares
    // changes by what comes back to that score times the step.
    draw_floats(inputs, FEW * SHORT, 74, 124, 4, 0);
    draw_floats(gradients, FEW * SHORT, 75, 125, 4, 0);
    right = true;
    for (int power = -3; power <= 1; power += 2) {
        float32_softmax(outputs, inputs, FEW, SHORT, power, false);
        float32_softmax_back(backs, outputs, gradients, FEW, SHORT, power, false);
        for (size_t row = 0; row < FEW; row++) {
            const float *const x = inputs + row * SHORT;
            const float *const g = gradients + row * SHORT;
            double most = 0;

            for (size_t i = 0; i < SHORT; i++) {
                most = size_of((double)g[i]) > most ? size_of((double)g[i]) : most;
            }
            for (size_t at = 0; at < SHORT; at++) {
                float up[SHORT];
                float down[SHORT];
                double change = 0;

                memcpy(up, x, sizeof up);
                memcpy(down, x, sizeof down);
                up[at] = x[at] + 0x1p-6f * (float)two_to(-power);
                down[at] = x[at] - 0x1p-6f * (float)two_to(-power);
                const double step = (double)up[at] - (double)down[at];

                float32_softmax(up, up, 1, SHORT, power, false);
                float32_softmax(down, down, 1, SHORT, power, false);
                for (size_t i = 0; i < SHORT; i++) {
                    change += (double)g[i] * ((double)up[i] - (double)down[i]);
                }
                right &= near(change / step, (double)backs[row * SHORT + at],
                              2e-3 * most * two_to(power));
            }
        }
    }
    CHECK(right);
}

// The step.

// The floats of a drawn step, as float32_vectors.h describes them: `count`
// weights, their first and second means, and their gradients.
static void draw_step(float *weights, float *first, float *second, float *slopes,
                      const struct float32_stepped *step)
{
    float *const arrays[4] = {weights, first, second, slopes};

    draw_floats(inputs, 4 * step->count, step->number, 0, 256, 0);
    for (size_t which = 0; which < 4; which++) {
        for (size_t i = 0; i < step->count; i++) {
            const uint32_t bits = bits_of(inputs[which * step->count + i]);
            const uint32_t field = step->low[which] + (bits >> 23 & 255) % step->span[which];
            const uint32_t placed = (bits & 0x807fffff) | field << 23;

            arrays[which][i] = float_of(which == 2 && step->plain ? placed & ~SIGN : placed);
        }
    }
}

#if defined(__x86_64__)

// Whether a float of the processor is one that float32.h has as well, away
// from the two limits: a zero, or one whose exponent field is neither of
// the two lowest nor of the two highest.
static bool inside(float value)
{
    const uint32_t field = bits_of(value) >> 23 & 255;

    return (bits_of(value) & ~SIGN) == 0 || (field >= 2 && field <= 253);
}

// A step in the floats of the processor, which adds, multiplies, divides
// and takes a square root to the nearest float, as float32.h does. No
// opinion where a float on the way is at one of the two limits, of which
// the processor makes something else.
static bool processor_step(uint32_t after[static 3], float weight, float first, float second,
                           float slope, const struct float32_stepped *step)
{
    const float rate = float_of(step->rate);
    const float first_part = float_of(step->first_part);
    const float second_part = float_of(step->second_part);
    const float floor = float_of(step->floor);
    volatile float w = weight;
    volatile float m = first;
    volatile float v = second;
    volatile float g = slope;
    volatile float way;
    bool opinion = inside(rate) && inside(first_part) && inside(second_part) && inside(floor);

    opinion &= inside(w) && inside(m) && inside(v) && inside(g) && v >= 0;
    way = g - m;
    opinion &= inside(way);
    way = way * first_part;
    opinion &= inside(way);
    m = m + way;
    opinion &= inside(m);
    way = g * g;
    opinion &= inside(way);
    way = way - v;
    opinion &= inside(way);
    way = way * second_part;
    opinion &= inside(way);
    v = v + way;
    opinion &= inside(v);
    way = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(v)));
    opinion &= inside(way);
    way = way + floor;
    opinion &= inside(way);
    way = m / way;
    opinion &= inside(way);
    way = way * rate;
    opinion &= inside(way);
    w = w - way;
    opinion &= inside(w);
    after[0] = made_of(w);
    after[1] = made_of(m);
    after[2] = made_of(v);
    return opinion;
}

#endif

// What float32_adam() leaves of weights and their means.
static void test_stepped(void)
{
    bool right = true;

    // One weight at a time, by the answers of the model.
    for (size_t i = 0; i < COUNT(float32_steps); i++) {
        const struct float32_step *const step = &float32_steps[i];
        const float slope = float_of(step->gradient);
        float *const weight = fresh(outputs, 1);
        float *const first = fresh(again, 1);
        float *const second = fresh(backs, 1);

        *weight = float_of(step->weight);
        *first = float_of(step->first);
        *second = float_of(step->second);
        float32_adam(weight, first, second, &slope, 1, float_of(step->rate),
                     float_of(step->first_part), float_of(step->second_part),
                     float_of(step->floor));
        right &= bits_of(*weight) == step->weight_after;
        right &= bits_of(*first) == step->first_after;
        right &= bits_of(*second) == step->second_after;
        right &= kept(outputs, 1) && kept(again, 1) && kept(backs, 1);
    }
    CHECK(right);

    for (size_t i = 0; i < COUNT(float32_stepped); i++) {
        const struct float32_stepped *const step = &float32_stepped[i];
        const size_t count = step->count;
        float *const weights = fresh(outputs, count);
        float *const first = fresh(again, count);
        float *const second = fresh(backs, count);

        draw_step(weights, first, second, gradients, step);
        memcpy(others, weights, count * sizeof(float));
        memcpy(others + count, first, count * sizeof(float));
        memcpy(others + 2 * count, second, count * sizeof(float));
        float32_adam(weights, first, second, gradients, count, float_of(step->rate),
                     float_of(step->first_part), float_of(step->second_part),
                     float_of(step->floor));
        CHECK(kept(outputs, count) && kept(again, count) && kept(backs, count));
#if defined(__x86_64__)
        // Against the processor, wherever it has an opinion: for every
        // weight of the steps that are drawn to stay between the limits.
        size_t opinions = 0;

        right = true;
        for (size_t at = 0; at < count; at++) {
            uint32_t after[3];

            if (processor_step(after, others[at], others[count + at], others[2 * count + at],
                               gradients[at], step)) {
                opinions += 1;
                right &= bits_of(weights[at]) == after[0] && bits_of(first[at]) == after[1] &&
                         bits_of(second[at]) == after[2];
            }
        }
        CHECK(right && (i >= 2 || opinions == count));
#endif
        // The answers of the model: the weights, then the two means.
        memcpy(others, weights, count * sizeof(float));
        memcpy(others + count, first, count * sizeof(float));
        memcpy(others + 2 * count, second, count * sizeof(float));
        check_floats_digest(others, 3 * count, step->after);
    }
}

// What follows for a step from what it is.
static void test_step_kinds(void)
{
    enum : size_t { COUNT_OF = 4096 };
    const struct float32_stepped *const step = &float32_stepped[0];
    const float rate = float_of(step->rate);
    const float first_part = float_of(step->first_part);
    const float second_part = float_of(step->second_part);
    const float floor = float_of(step->floor);
    float *const weights = outputs;
    float *const first = again;
    float *const second = backs;
    bool right = true;

    assert(step->count == COUNT_OF);
    // The first drawn step again, kept: weights at 0, the first means at
    // COUNT_OF, the second means at 2 * COUNT_OF of `others`.
    draw_step(weights, first, second, gradients, step);
    float32_adam(weights, first, second, gradients, COUNT_OF, rate, first_part, second_part,
                 floor);
    memcpy(others, weights, COUNT_OF * sizeof(float));
    memcpy(others + COUNT_OF, first, COUNT_OF * sizeof(float));
    memcpy(others + 2 * COUNT_OF, second, COUNT_OF * sizeof(float));

    // Gradients that are larger by a power of two, with means and a floor
    // that are too: the same weights. The size of the gradients is not in
    // a step, only how they stand to each other.
    for (int up = -20; up <= 20; up += 40) {
        draw_step(weights, first, second, gradients, step);
        for (size_t i = 0; i < COUNT_OF; i++) {
            gradients[i] = shifted(gradients[i], up);
            first[i] = shifted(first[i], up);
            second[i] = shifted(second[i], 2 * up);
        }
        float32_adam(weights, first, second, gradients, COUNT_OF, rate, first_part, second_part,
                     shifted(floor, up));
        for (size_t i = 0; i < COUNT_OF; i++) {
            right &= bits_of(weights[i]) == bits_of(others[i]);
            right &= bits_of(first[i]) == bits_of(shifted(others[COUNT_OF + i], up));
            right &= bits_of(second[i]) == bits_of(shifted(others[2 * COUNT_OF + i], 2 * up));
        }
    }
    CHECK(right);

    // A rate of nothing leaves the weights, and moves the means as any
    // other rate does. A rate of the other sign moves the weights the
    // other way.
    // The weights before the step are kept in `scales`.
    draw_step(weights, first, second, gradients, step);
    memcpy(scales, weights, COUNT_OF * sizeof(float));
    float32_adam(weights, first, second, gradients, COUNT_OF, 0, first_part, second_part, floor);
    CHECK(same(weights, scales, COUNT_OF) && same(first, others + COUNT_OF, COUNT_OF));
    CHECK(same(second, others + 2 * COUNT_OF, COUNT_OF));
    draw_step(weights, first, second, gradients, step);
    float32_adam(weights, first, second, gradients, COUNT_OF, -rate, first_part, second_part,
                 floor);
    size_t moved = 0;

    right = true;
    for (size_t i = 0; i < COUNT_OF; i++) {
        const double there = (double)scales[i] - (double)others[i];
        const double back = (double)weights[i] - (double)scales[i];

        // Equally far, but for the rounding of the two weights.
        right &= size_of(there - back) <= 0x1p-22 * (size_of((double)scales[i]) + size_of(there));
        moved += there != 0 ? 1 : 0;
    }
    CHECK(right && moved > COUNT_OF - COUNT_OF / 16);
    CHECK(same(first, others + COUNT_OF, COUNT_OF));

    // From means of nothing and with parts of one, the means are the
    // gradient and its square, and the weight goes against the gradient by
    // the rate: the mean over its own size, the floor being small.
    for (size_t i = 0; i < COUNT_OF; i++) {
        weights[i] = 1;
        first[i] = second[i] = 0;
    }
    float32_adam(weights, first, second, gradients, COUNT_OF, rate, 1, 1, floor);
    float32_square(inputs, gradients, COUNT_OF);
    right = true;
    for (size_t i = 0; i < COUNT_OF; i++) {
        const double g = (double)gradients[i];
        const double expected = 1 - (g < 0 ? -1 : 1) * (double)rate;

        right &= bits_of(first[i]) == bits_of(gradients[i]);
        right &= g < 0 || bits_of(second[i]) == bits_of(inputs[i]);
        right &= near((double)weights[i], expected, 1e-6);
    }
    CHECK(right);

    // Gradients of nothing, on means of nothing: nothing changes. On other
    // means the weights go on as the means say, and the means come down.
    for (size_t i = 0; i < COUNT_OF; i++) {
        gradients[i] = first[i] = second[i] = 0;
    }
    memcpy(weights, scales, COUNT_OF * sizeof(float));
    float32_adam(weights, first, second, gradients, COUNT_OF, rate, first_part, second_part,
                 floor);
    CHECK(same(weights, scales, COUNT_OF) && all_floats(first, COUNT_OF, 0));
    CHECK(all_floats(second, COUNT_OF, 0));
    draw_step(weights, first, second, gradients, step);
    memcpy(others, first, COUNT_OF * sizeof(float));
    memcpy(others + COUNT_OF, second, COUNT_OF * sizeof(float));
    for (size_t i = 0; i < COUNT_OF; i++) {
        gradients[i] = 0;
    }
    float32_adam(weights, first, second, gradients, COUNT_OF, rate, first_part, second_part,
                 floor);
    right = true;
    for (size_t i = 0; i < COUNT_OF; i++) {
        const double mean = (double)others[i];
        const double squares = (double)others[COUNT_OF + i];

        right &= size_of((double)first[i]) < size_of(mean) && (double)second[i] < squares;
        right &= (mean < 0) == ((double)weights[i] > (double)scales[i]);
        right &= (mean > 0) == ((double)weights[i] < (double)scales[i]);
    }
    CHECK(right);
}

// The longest row: scores that are all the same share alike, 2^-24 each.
static void test_longest(void)
{
    const size_t length = FLOAT32_ROW_MAX;
    float *const row = malloc((length + GUARD) * sizeof(float));
    bool right = true;

    CHECK(row != nullptr);
    if (row == nullptr) {
        return;
    }
    memset(row + length, UNWRITTEN, GUARD * sizeof(float));
    for (size_t i = 0; i < length; i++) {
        row[i] = -3;
    }
    float32_softmax(row, row, 1, length, 0, false);
    for (size_t i = 0; i < length; i++) {
        right &= bits_of(row[i]) == 0x33800000;
    }
    CHECK(right);
    // And the way back with the largest sum of products that a row has
    // room for: shares and gradients that are all the float before two.
    // The products come to 2^26 - 8, which every gradient lies below, and
    // what comes back is 24 above -2^27.
    for (size_t i = 0; i < length; i++) {
        row[i] = float_of(0x3fffffff);
    }
    float32_softmax_back(row, row, row, 1, length, 0, false);
    for (size_t i = 0; i < length; i++) {
        right &= bits_of(row[i]) == 0xccfffffd;
    }
    CHECK(right);
    CHECK(all_bytes((const uint8_t *)(const void *)(row + length), GUARD * sizeof(float),
                    UNWRITTEN));
    free(row);
}

#if defined(__x86_64__)

// The results are of integers alone: they are the same however the
// processor is set to round its floats and whatever it is set to make of
// the smallest of them.
static void test_settings(void)
{
    enum : size_t { ROWS = 4, LENGTH = 128, FLOATS = ROWS * LENGTH };
    enum : unsigned {
        // Results are cut off toward zero, and what is below the smallest
        // float with a whole mantissa is zero, as a result and as an input.
        TOWARD_ZERO = 0x6000,
        FLUSH_TO_ZERO = 0x8000,
        DENORMALS_ARE_ZEROS = 0x0040,
    };
    static float results[2][11 * FLOATS + ROWS];
    const unsigned before = _mm_getcsr();

    // Floats of every exponent, of which some are below the smallest.
    draw_floats(inputs, 2 * FLOATS, 64, 0, 256, 16);
    for (size_t set = 0; set < 2; set++) {
        float *const out = results[set];

        if (set != 0) {
            _mm_setcsr(before | TOWARD_ZERO | FLUSH_TO_ZERO | DENORMALS_ARE_ZEROS);
        }
        float32_add(out, inputs, inputs + FLOATS, FLOATS);
        float32_square(out + FLOATS, inputs, FLOATS);
        float32_norm(out + 2 * FLOATS, out + 11 * FLOATS, inputs, ROWS, LENGTH);
        float32_turn(out + 3 * FLOATS, inputs, ROWS, LENGTH, 77, 3, false);
        float32_softmax(out + 4 * FLOATS, inputs, ROWS, LENGTH, -3, true);
        float32_square_back(out + 5 * FLOATS, inputs, inputs + FLOATS, FLOATS);
        float32_norm_back(out + 6 * FLOATS, inputs, inputs + FLOATS, inputs + FLOATS, ROWS,
                          LENGTH);
        float32_softmax_back(out + 7 * FLOATS, inputs, inputs + FLOATS, ROWS, LENGTH, -3, true);
        memcpy(out + 8 * FLOATS, inputs, FLOATS * sizeof(float));
        memcpy(out + 9 * FLOATS, inputs + FLOATS, FLOATS * sizeof(float));
        float32_square(out + 10 * FLOATS, inputs + FLOATS, FLOATS);
        float32_adam(out + 8 * FLOATS, out + 9 * FLOATS, out + 10 * FLOATS, inputs, FLOATS,
                     0x1p-10f, 0x1p-3f, 0x1p-5f, 0x1p-30f);
        _mm_setcsr(before);
    }
    CHECK(memcmp(results[0], results[1], sizeof results[0]) == 0);
}

#endif

// The arguments of a call.
struct call {
    size_t rows;
    size_t length;
    size_t period;
    int power;
    uint32_t floor;
};

static void run_norm(void *argument)
{
    const struct call *const call = argument;

    float32_norm(outputs, scales, inputs, call->rows, call->length);
}

static void run_turn(void *argument)
{
    const struct call *const call = argument;

    float32_turn(outputs, inputs, call->rows, call->length, 5, call->period, false);
}

static void run_softmax(void *argument)
{
    const struct call *const call = argument;

    float32_softmax(outputs, inputs, call->rows, call->length, call->power, true);
}

static void run_norm_back(void *argument)
{
    const struct call *const call = argument;

    float32_norm_back(outputs, inputs, scales, others, call->rows, call->length);
}

static void run_softmax_back(void *argument)
{
    const struct call *const call = argument;

    float32_softmax_back(outputs, inputs, others, call->rows, call->length, call->power, true);
}

// A step of rows * length weights with a floor that is given by its bits.
static void run_adam(void *argument)
{
    const struct call *const call = argument;

    float32_adam(outputs, again, backs, inputs, call->rows * call->length, 0x1p-10f, 0x1p-3f,
                 0x1p-5f, float_of(call->floor));
}

// What the functions refuse: each of those calls ends in abort(), and the
// calls next to them do not.
static void test_refused(void)
{
    struct call call = {.rows = 1, .length = FLOAT32_LENGTH_MAX, .period = 1, .power = 0};

    draw_floats(inputs, FLOATS_MAX, 65, 118, 12, 16);
    draw_floats(others, FLOATS_MAX, 76, 118, 12, 16);
    draw_floats(scales, FLOATS_MAX, 77, 118, 12, 16);

    // A vector of no float, and one longer than the longest, on the way
    // forward and on the way back.
    CHECK(!check_aborts(run_norm, &call));
    CHECK(!check_aborts(run_norm_back, &call));
    call.length = 0;
    CHECK(check_aborts(run_norm, &call));
    CHECK(check_aborts(run_norm_back, &call));
    call = (struct call){.rows = 0, .length = FLOAT32_LENGTH_MAX + 1, .period = 1};
    CHECK(check_aborts(run_norm, &call));
    CHECK(check_aborts(run_norm_back, &call));
    call.length = FLOAT32_LENGTH_MAX;
    CHECK(!check_aborts(run_norm, &call));
    CHECK(!check_aborts(run_norm_back, &call));

    // Vectors that are not whole heads, and places of no period.
    call = (struct call){.rows = 3, .length = 2 * FLOAT32_HEAD, .period = 1};
    CHECK(!check_aborts(run_turn, &call));
    call.period = 0;
    CHECK(check_aborts(run_turn, &call));
    call.period = 1;
    for (size_t length = 1; length < 2 * FLOAT32_HEAD; length++) {
        call.length = length;
        CHECK(check_aborts(run_turn, &call) == (length != FLOAT32_HEAD));
    }
    // Vectors of no float are whole heads, none of them.
    call.length = 0;
    CHECK(!check_aborts(run_turn, &call));

    // A row of no score, one longer than the longest, and a power of two
    // beyond the two ends, on the way forward and on the way back.
    static void (*const runs[])(void *) = {run_softmax, run_softmax_back};

    for (size_t i = 0; i < COUNT(runs); i++) {
        call = (struct call){.rows = 2, .length = 64, .period = 1, .power = 64};
        CHECK(!check_aborts(runs[i], &call));
        call.power = 65;
        CHECK(check_aborts(runs[i], &call));
        call.power = -64;
        CHECK(!check_aborts(runs[i], &call));
        call.power = -65;
        CHECK(check_aborts(runs[i], &call));
        call.power = 0;
        call.length = 0;
        CHECK(check_aborts(runs[i], &call));
        call = (struct call){.rows = 0, .length = FLOAT32_ROW_MAX + 1, .period = 1};
        CHECK(check_aborts(runs[i], &call));
        call.length = FLOAT32_ROW_MAX;
        CHECK(!check_aborts(runs[i], &call));
    }

    // A step with a floor that is not above zero: nothing, nothing with a
    // sign, what counts as nothing, and numbers below it. A floor that is
    // not finite counts as the largest float, which is above zero.
    static const uint32_t floors[] = {0, SIGN, 0x007fffff, 0x807fffff, ONE | SIGN,
                                      SMALLEST | SIGN, LARGEST | SIGN, 0xff800000};

    call = (struct call){.rows = 2, .length = 64, .floor = SMALLEST};
    CHECK(!check_aborts(run_adam, &call));
    call.floor = 0x7f800000;
    CHECK(!check_aborts(run_adam, &call));
    for (size_t i = 0; i < COUNT(floors); i++) {
        call.floor = floors[i];
        CHECK(check_aborts(run_adam, &call));
        // Also where there is no weight.
        call.rows = i % 2 == 0 ? 0 : 2;
    }
}

// No float, no vector and no row: nothing is read and nothing is written.
static void test_empty(void)
{
    float32_add(fresh(outputs, 0), inputs, others, 0);
    CHECK(kept(outputs, 0));
    float32_square(fresh(outputs, 0), inputs, 0);
    CHECK(kept(outputs, 0));
    float32_norm(fresh(outputs, 0), fresh(scales, 0), inputs, 0, 64);
    CHECK(kept(outputs, 0) && kept(scales, 0));
    float32_turn(fresh(outputs, 0), inputs, 0, 64, 1, 1, false);
    CHECK(kept(outputs, 0));
    float32_turn(fresh(outputs, 0), inputs, 5, 0, 1, 1, false);
    CHECK(kept(outputs, 0));
    float32_softmax(fresh(outputs, 0), inputs, 0, 64, 0, true);
    CHECK(kept(outputs, 0));
    float32_square_back(fresh(outputs, 0), inputs, others, 0);
    CHECK(kept(outputs, 0));
    float32_norm_back(fresh(outputs, 0), inputs, scales, others, 0, 64);
    CHECK(kept(outputs, 0));
    float32_softmax_back(fresh(outputs, 0), inputs, others, 0, 64, 0, true);
    CHECK(kept(outputs, 0));
    float32_adam(fresh(outputs, 0), fresh(again, 0), fresh(backs, 0), inputs, 0, 1, 1, 1, 1);
    CHECK(kept(outputs, 0) && kept(again, 0) && kept(backs, 0));
}

// The functions with their arrays against memory that the process may not
// touch, at either end: nothing outside them is read, and nothing written.
static void test_fenced(void)
{
    enum : size_t { ROWS = 5, LENGTH = 192, FLOATS = ROWS * LENGTH, SPANS = 4 };
    const size_t bytes[SPANS] = {
        FLOATS * sizeof(float),
        FLOATS * sizeof(float),
        FLOATS * sizeof(float),
        ROWS * sizeof(float),
    };

    draw_floats(inputs, 2 * FLOATS, 66, 118, 12, 16);
    for (size_t before = 0; before < 2; before++) {
        uint8_t *spans[SPANS];
        uint8_t *at[SPANS];
        size_t lens[SPANS];

        for (size_t i = 0; i < SPANS; i++) {
            spans[i] = check_fenced(bytes[i], &lens[i]);
            at[i] = before != 0 ? spans[i] : spans[i] + lens[i] - bytes[i];
        }
        float *const a = (float *)(void *)at[0];
        float *const b = (float *)(void *)at[1];
        float *const out = (float *)(void *)at[2];
        float *const few = (float *)(void *)at[3];

        memcpy(a, inputs, bytes[0]);
        memcpy(b, inputs + FLOATS, bytes[1]);
        float32_add(out, a, b, FLOATS);
        float32_add(outputs, inputs, inputs + FLOATS, FLOATS);
        CHECK(same(out, outputs, FLOATS));
        float32_square(out, a, FLOATS);
        float32_square(outputs, inputs, FLOATS);
        CHECK(same(out, outputs, FLOATS));
        float32_norm(out, few, a, ROWS, LENGTH);
        float32_norm(outputs, scales, inputs, ROWS, LENGTH);
        CHECK(same(out, outputs, FLOATS) && same(few, scales, ROWS));
        float32_norm(out, nullptr, a, ROWS, LENGTH);
        CHECK(same(out, outputs, FLOATS));
        float32_turn(out, a, ROWS, LENGTH, 3, 4, true);
        float32_turn(outputs, inputs, ROWS, LENGTH, 3, 4, true);
        CHECK(same(out, outputs, FLOATS));
        for (unsigned causal = 0; causal < 2; causal++) {
            float32_softmax(out, a, ROWS, LENGTH, -1, causal != 0);
            float32_softmax(outputs, inputs, ROWS, LENGTH, -1, causal != 0);
            CHECK(same(out, outputs, FLOATS));
        }
        // The way back: floats, gradients and scales at the fences.
        float32_norm(outputs, few, a, ROWS, LENGTH);
        float32_square_back(out, a, b, FLOATS);
        float32_square_back(outputs, inputs, inputs + FLOATS, FLOATS);
        CHECK(same(out, outputs, FLOATS));
        float32_norm_back(out, a, few, b, ROWS, LENGTH);
        float32_norm_back(outputs, inputs, few, inputs + FLOATS, ROWS, LENGTH);
        CHECK(same(out, outputs, FLOATS));
        for (unsigned causal = 0; causal < 2; causal++) {
            float32_softmax_back(out, a, b, ROWS, LENGTH, -1, causal != 0);
            float32_softmax_back(outputs, inputs, inputs + FLOATS, ROWS, LENGTH, -1,
                                 causal != 0);
            CHECK(same(out, outputs, FLOATS));
        }
        // Where the floats were.
        float32_softmax(b, b, ROWS, LENGTH, 2, false);
        float32_softmax(outputs, inputs + FLOATS, ROWS, LENGTH, 2, false);
        CHECK(same(b, outputs, FLOATS));
        float32_norm(a, few, a, ROWS, LENGTH);
        float32_norm(outputs, scales, inputs, ROWS, LENGTH);
        CHECK(same(a, outputs, FLOATS) && same(few, scales, ROWS));
        // And on the way back: where the gradients were, then where the
        // normed floats and the shares were.
        memcpy(b, inputs + FLOATS, bytes[1]);
        float32_norm_back(again, a, few, b, ROWS, LENGTH);
        float32_softmax_back(others, a, b, ROWS, LENGTH, 0, true);
        float32_norm_back(b, a, few, b, ROWS, LENGTH);
        CHECK(same(b, again, FLOATS));
        memcpy(b, inputs + FLOATS, bytes[1]);
        float32_softmax_back(b, a, b, ROWS, LENGTH, 0, true);
        CHECK(same(b, others, FLOATS));
        memcpy(b, inputs + FLOATS, bytes[1]);
        float32_square_back(out, a, b, FLOATS);
        float32_square_back(b, a, b, FLOATS);
        CHECK(same(b, out, FLOATS));
        memcpy(b, inputs + FLOATS, bytes[1]);
        float32_softmax_back(a, a, b, ROWS, LENGTH, 0, true);
        CHECK(same(a, others, FLOATS));
        // A step: the weights, the two means and the gradients, each
        // array at its fence. The means of the squares are squares.
        uint8_t *const more = check_fenced(bytes[0], &lens[0]);
        float *const d = (float *)(void *)(before != 0 ? more : more + lens[0] - bytes[0]);

        memcpy(a, inputs, bytes[0]);
        memcpy(b, inputs + FLOATS, bytes[1]);
        float32_square(out, inputs + FLOATS, FLOATS);
        memcpy(d, inputs + FLOATS, bytes[0]);
        memcpy(outputs, a, bytes[0]);
        memcpy(again, b, bytes[0]);
        memcpy(backs, out, bytes[0]);
        float32_adam(a, b, out, d, FLOATS, 0x1p-10f, 0x1p-3f, 0x1p-5f, 0x1p-30f);
        float32_adam(outputs, again, backs, inputs + FLOATS, FLOATS, 0x1p-10f, 0x1p-3f, 0x1p-5f,
                     0x1p-30f);
        CHECK(same(a, outputs, FLOATS) && same(b, again, FLOATS) && same(out, backs, FLOATS));
        CHECK(memcmp(d, inputs + FLOATS, bytes[0]) == 0);
        check_unfenced(more, lens[0]);
        for (size_t i = 0; i < SPANS; i++) {
            check_unfenced(spans[i], lens[i]);
        }
    }
}

#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)

static void run_add(void *argument)
{
    const struct call *const call = argument;

    float32_add(outputs, inputs, others, call->rows * call->length);
}

static void run_square(void *argument)
{
    const struct call *const call = argument;

    float32_square(outputs, inputs, call->rows * call->length);
}

static void run_square_back(void *argument)
{
    const struct call *const call = argument;

    float32_square_back(outputs, inputs, others, call->rows * call->length);
}

// The stack that the functions take, which float32.h puts below 32 KiB. An
// unoptimized build is left out, and one with AddressSanitizer, which
// makes the frames larger.
static void test_stack(void)
{
    enum : size_t { MOST = 32 * 1024 };
    struct call call = {.rows = 9, .length = 1088, .period = 4, .power = -3};

    draw_floats(inputs, 2 * 9 * 1088, 67, 118, 12, 16);
    memcpy(others, inputs + 9 * 1088, 9 * 1088 * sizeof(float));
    CHECK(check_stack(run_add, &call).len < MOST);
    CHECK(check_stack(run_square, &call).len < MOST);
    CHECK(check_stack(run_norm, &call).len < MOST);
    CHECK(check_stack(run_turn, &call).len < MOST);
    CHECK(check_stack(run_softmax, &call).len < MOST);
    draw_floats(scales, 9, 78, 118, 12, 0);
    CHECK(check_stack(run_square_back, &call).len < MOST);
    CHECK(check_stack(run_norm_back, &call).len < MOST);
    CHECK(check_stack(run_softmax_back, &call).len < MOST);
    call.floor = ONE;
    CHECK(check_stack(run_adam, &call).len < MOST);
}

#endif

// On a card. What a function of float32.h for a card leaves in the memory
// of the card is what its namesake writes on the processor, bit for bit:
// for the floats of the tests above, which were set against the model, in
// arrays of every length around those of a block of threads, and where the
// array that is written is one that is read.

// An array of floats in the memory of a card, between floats that hold
// UNWRITTEN: GUARD of them before it and as many after it.
struct on_card {
    struct card_memory all;
    struct card_memory floats;
    size_t count;
};

static float carried[GUARD + FLOATS_MAX + GUARD];

// Puts floats on a card, or floats that hold UNWRITTEN for a function to
// write where `values` is null.
static bool put(struct card *card, struct on_card *on, const float *values, size_t count)
{
    const size_t bytes = (GUARD + count + GUARD) * sizeof(float);

    assert(count <= FLOATS_MAX);
    memset(carried, UNWRITTEN, bytes);
    if (values != nullptr) {
        memcpy(carried + GUARD, values, count * sizeof(float));
    }
    *on = (struct on_card){.count = count};
    if (!card_allocate(card, &on->all, bytes) || !card_write(card, on->all, carried, bytes)) {
        return false;
    }
    on->floats = card_part(on->all, GUARD * sizeof(float), count * sizeof(float));
    return true;
}

// Fetches the floats of an array. False if the card fails, or if the
// floats around them are not as they were put.
static bool fetch(struct card *card, float *values, const struct on_card *on)
{
    const size_t bytes = (GUARD + on->count + GUARD) * sizeof(float);

    if (!card_read(card, carried, on->all, bytes)) {
        return false;
    }
    memcpy(values, carried + GUARD, on->count * sizeof(float));
    return all_bytes((const uint8_t *)(const void *)carried, GUARD * sizeof(float), UNWRITTEN) &&
           all_bytes((const uint8_t *)(const void *)(carried + GUARD + on->count),
                     GUARD * sizeof(float), UNWRITTEN);
}

// The sums, the squares and what comes back through a square for `count`
// floats and as many others, on a card and on the processor. The arrays
// that a card reads stay as they are.
static void card_checked(struct card *card, const float *a, const float *b, size_t count)
{
    struct on_card on_a;
    struct on_card on_b;
    struct on_card on_out[3];

    if (!put(card, &on_a, a, count) || !put(card, &on_b, b, count) ||
        !put(card, &on_out[0], nullptr, count) || !put(card, &on_out[1], nullptr, count) ||
        !put(card, &on_out[2], nullptr, count)) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_add(card, on_out[0].floats, on_a.floats, on_b.floats, count));
    CHECK(float32_card_square(card, on_out[1].floats, on_a.floats, count));
    CHECK(float32_card_square_back(card, on_out[2].floats, on_a.floats, on_b.floats, count));
    float32_add(outputs, a, b, count);
    CHECK(fetch(card, again, &on_out[0]) && same(again, outputs, count));
    float32_square(outputs, a, count);
    CHECK(fetch(card, again, &on_out[1]) && same(again, outputs, count));
    float32_square_back(outputs, a, b, count);
    CHECK(fetch(card, again, &on_out[2]) && same(again, outputs, count));
    CHECK(fetch(card, again, &on_a) && same(again, a, count));
    CHECK(fetch(card, again, &on_b) && same(again, b, count));
    for (size_t i = 0; i < COUNT(on_out); i++) {
        card_free(card, on_out[i].all);
    }
    card_free(card, on_b.all);
    card_free(card, on_a.all);
    CHECK(card->failure == 0);
}

// The same where the array that a card writes is one that it reads: the
// sums in place of either of the two that are added, the sum of an array
// with itself, the squares in place of the floats, and what comes back in
// place of the floats and in place of their gradients.
static void card_checked_in_place(struct card *card, const float *a, const float *b,
                                  size_t count)
{
    struct on_card on_a;
    struct on_card on_b;
    struct on_card on[6];
    bool placed = put(card, &on_a, a, count) && put(card, &on_b, b, count);

    for (size_t i = 0; i < COUNT(on) && placed; i++) {
        placed = put(card, &on[i], i == 2 ? nullptr : i % 2 == 0 ? a : b, count);
    }
    if (!placed) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_add(card, on[0].floats, on[0].floats, on_b.floats, count));
    CHECK(float32_card_add(card, on[1].floats, on_a.floats, on[1].floats, count));
    CHECK(float32_card_add(card, on[2].floats, on_a.floats, on_a.floats, count));
    CHECK(float32_card_square_back(card, on[3].floats, on_a.floats, on[3].floats, count));
    CHECK(float32_card_square_back(card, on[4].floats, on[4].floats, on_b.floats, count));
    CHECK(float32_card_square(card, on[5].floats, on[5].floats, count));
    float32_add(outputs, a, b, count);
    CHECK(fetch(card, again, &on[0]) && same(again, outputs, count));
    CHECK(fetch(card, again, &on[1]) && same(again, outputs, count));
    float32_add(outputs, a, a, count);
    CHECK(fetch(card, again, &on[2]) && same(again, outputs, count));
    float32_square_back(outputs, a, b, count);
    CHECK(fetch(card, again, &on[3]) && same(again, outputs, count));
    CHECK(fetch(card, again, &on[4]) && same(again, outputs, count));
    // The squares of the second array, which lies where they are written.
    float32_square(outputs, b, count);
    CHECK(fetch(card, again, &on[5]) && same(again, outputs, count));
    for (size_t i = 0; i < COUNT(on); i++) {
        card_free(card, on[i].all);
    }
    card_free(card, on_b.all);
    card_free(card, on_a.all);
    CHECK(card->failure == 0);
}

// The cases that float32_vectors.h lists one by one, each array of them in
// one run of a card.
static void test_card_made(struct card *card)
{
    struct on_card on_a;
    struct on_card on_b;
    struct on_card on_out;
    size_t count = 0;
    bool right = true;

    for (size_t i = 0; i < COUNT(float32_summed); i++) {
        inputs[count] = float_of(float32_summed[i].a);
        others[count++] = float_of(float32_summed[i].b);
        inputs[count] = float_of(float32_summed[i].b);
        others[count++] = float_of(float32_summed[i].a);
    }
    if (!put(card, &on_a, inputs, count) || !put(card, &on_b, others, count) ||
        !put(card, &on_out, nullptr, count)) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_add(card, on_out.floats, on_a.floats, on_b.floats, count));
    CHECK(fetch(card, again, &on_out));
    for (size_t i = 0; i < count; i++) {
        right &= bits_of(again[i]) == float32_summed[i / 2].sum;
    }
    CHECK(right);
    card_free(card, on_out.all);
    card_free(card, on_b.all);
    card_free(card, on_a.all);

    count = COUNT(float32_squared);
    for (size_t i = 0; i < count; i++) {
        inputs[i] = float_of(float32_squared[i].value);
    }
    if (!put(card, &on_a, inputs, count) || !put(card, &on_out, nullptr, count)) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_square(card, on_out.floats, on_a.floats, count));
    CHECK(fetch(card, again, &on_out));
    right = true;
    for (size_t i = 0; i < count; i++) {
        right &= bits_of(again[i]) == float32_squared[i].square;
    }
    CHECK(right);
    card_free(card, on_out.all);
    card_free(card, on_a.all);

    count = COUNT(float32_backed);
    for (size_t i = 0; i < count; i++) {
        inputs[i] = float_of(float32_backed[i].value);
        others[i] = float_of(float32_backed[i].gradient);
    }
    if (!put(card, &on_a, inputs, count) || !put(card, &on_b, others, count) ||
        !put(card, &on_out, nullptr, count)) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_square_back(card, on_out.floats, on_a.floats, on_b.floats, count));
    CHECK(fetch(card, again, &on_out));
    right = true;
    for (size_t i = 0; i < count; i++) {
        right &= bits_of(again[i]) == float32_backed[i].back;
    }
    CHECK(right);
    card_free(card, on_out.all);
    card_free(card, on_b.all);
    card_free(card, on_a.all);
    CHECK(card->failure == 0);
}

// The floats at every distance of their exponents, the drawn ones, and
// arrays of every length around those that fill blocks of threads, of
// which the last block has threads without a float.
static void test_card_floats(struct card *card)
{
    static const size_t counts[] = {0, 1, 2, 127, 128, 129, 255, 256, 257, 1000};
    size_t count = sweep_sums();

    memcpy(scales, inputs, count * sizeof(float));
    memcpy(scales_again, others, count * sizeof(float));
    card_checked(card, scales, scales_again, count);
    count = sweep_squares();
    memcpy(scales, inputs, count * sizeof(float));
    card_checked(card, scales, scales, count);
    count = sweep_backs();
    memcpy(scales, inputs, count * sizeof(float));
    memcpy(scales_again, others, count * sizeof(float));
    card_checked(card, scales, scales_again, count);
    for (size_t i = 0; i < COUNT(float32_drawn); i++) {
        const struct float32_drawn *const drawn = &float32_drawn[i];

        draw_floats(inputs, 2 * drawn->count, drawn->number, drawn->low, drawn->span,
                    drawn->zeros);
        card_checked(card, inputs, inputs + drawn->count, drawn->count);
        card_checked_in_place(card, inputs, inputs + drawn->count, drawn->count);
    }
    draw_floats(inputs, 2 * 1000, 91, 110, 30, 16);
    for (size_t c = 0; c < COUNT(counts); c++) {
        card_checked(card, inputs, inputs + 1000, counts[c]);
        card_checked_in_place(card, inputs, inputs + 1000, counts[c]);
    }
    // The most floats of the tests: 512 blocks of threads.
    draw_floats(inputs, FLOATS_MAX, 92, 1, 254, 4);
    draw_floats(others, FLOATS_MAX, 93, 1, 254, 4);
    card_checked(card, inputs, others, FLOATS_MAX);
}

// A step on a card: what it leaves of the weights and of their two means
// is what the processor leaves, and the gradients stay as they are.
static void card_stepped(struct card *card, const float *weights, const float *first,
                         const float *second, const float *slopes, size_t count, float rate,
                         float first_part, float second_part, float floor)
{
    struct on_card on[4];
    const float *const arrays[4] = {weights, first, second, slopes};
    float *const expected[3] = {outputs, again, backs};
    bool placed = true;

    for (size_t i = 0; i < COUNT(on) && placed; i++) {
        placed = put(card, &on[i], arrays[i], count);
    }
    if (!placed) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_adam(card, on[0].floats, on[1].floats, on[2].floats, on[3].floats, count,
                            rate, first_part, second_part, floor));
    for (size_t i = 0; i < COUNT(expected); i++) {
        memcpy(expected[i], arrays[i], count * sizeof(float));
    }
    float32_adam(outputs, again, backs, slopes, count, rate, first_part, second_part, floor);
    for (size_t i = 0; i < COUNT(expected); i++) {
        CHECK(fetch(card, scales_again, &on[i]) && same(scales_again, expected[i], count));
    }
    CHECK(fetch(card, scales_again, &on[3]) && same(scales_again, slopes, count));
    for (size_t i = 0; i < COUNT(on); i++) {
        card_free(card, on[i].all);
    }
    CHECK(card->failure == 0);
}

// The steps of float32_vectors.h: one weight at a time by the answers of the
// model, the drawn ones by their digests, and the first of those with
// other numbers of the step, among them the ends of the floats.
static void test_card_stepped(struct card *card)
{
    static const uint32_t ends[] = {0, SIGN, ONE, SIGN | ONE, SMALLEST, LARGEST,
                                    0x7f800000, 0xff800000, 0x7fc00000, 0x00000001};
    const struct float32_stepped *const drawn = &float32_stepped[0];
    float *const weights = spare;
    float *const first = others;
    float *const second = scales;
    bool right = true;

    for (size_t i = 0; i < COUNT(float32_steps); i++) {
        const struct float32_step *const step = &float32_steps[i];
        const float before[4] = {float_of(step->weight), float_of(step->first),
                                 float_of(step->second), float_of(step->gradient)};
        const uint32_t after[3] = {step->weight_after, step->first_after, step->second_after};
        struct on_card on[4];
        bool placed = true;

        for (size_t which = 0; which < COUNT(on) && placed; which++) {
            placed = put(card, &on[which], &before[which], 1);
        }
        if (!placed) {
            CHECK(false);
            return;
        }
        right &= float32_card_adam(card, on[0].floats, on[1].floats, on[2].floats, on[3].floats,
                                   1, float_of(step->rate), float_of(step->first_part),
                                   float_of(step->second_part), float_of(step->floor));
        for (size_t which = 0; which < COUNT(after); which++) {
            float left;

            right &= fetch(card, &left, &on[which]) && bits_of(left) == after[which];
        }
        for (size_t which = 0; which < COUNT(on); which++) {
            card_free(card, on[which].all);
        }
    }
    CHECK(right && card->failure == 0);

    for (size_t i = 0; i < COUNT(float32_stepped); i++) {
        const struct float32_stepped *const step = &float32_stepped[i];

        draw_step(weights, first, second, gradients, step);
        card_stepped(card, weights, first, second, gradients, step->count, float_of(step->rate),
                     float_of(step->first_part), float_of(step->second_part),
                     float_of(step->floor));
        // card_stepped() leaves what the processor made of the step, which
        // is what the card made of it: the weights, the first means, the
        // second means.
        memcpy(scales_again, outputs, step->count * sizeof(float));
        memcpy(scales_again + step->count, again, step->count * sizeof(float));
        memcpy(scales_again + 2 * step->count, backs, step->count * sizeof(float));
        check_floats_digest(scales_again, 3 * step->count, step->after);
    }
    static_assert(3 * 4096 <= FLOATS_MAX);

    // Each number of the step in turn at an end of the floats, the floor
    // at those that are above zero.
    for (size_t which = 0; which < 4; which++) {
        for (size_t e = 0; e < COUNT(ends); e++) {
            uint32_t numbers[4] = {drawn->rate, drawn->first_part, drawn->second_part,
                                   drawn->floor};

            numbers[which] = ends[e];
            if (which == 3 && (ends[e] >> 23 == 0 || ends[e] >> 31 != 0)) {
                continue;
            }
            draw_step(weights, first, second, gradients, drawn);
            card_stepped(card, weights, first, second, gradients, drawn->count,
                         float_of(numbers[0]), float_of(numbers[1]), float_of(numbers[2]),
                         float_of(numbers[3]));
        }
    }
}

// A norm of `rows` vectors of `length` floats on a card and on the
// processor: apart, with the scales; where the vectors lie, without
// scales; and where they lie, with them. The vectors that a card reads
// stay as they are.
static void card_normed(struct card *card, const float *values, size_t rows, size_t length)
{
    const size_t count = rows * length;
    struct on_card on_values;
    struct on_card on[5];

    if (!put(card, &on_values, values, count) || !put(card, &on[0], nullptr, count) ||
        !put(card, &on[1], nullptr, rows) || !put(card, &on[2], values, count) ||
        !put(card, &on[3], values, count) || !put(card, &on[4], nullptr, rows)) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_norm(card, on[0].floats, on[1].floats, on_values.floats, rows, length));
    CHECK(float32_card_norm(card, on[2].floats, (struct card_memory){0}, on[2].floats, rows,
                            length));
    CHECK(float32_card_norm(card, on[3].floats, on[4].floats, on[3].floats, rows, length));
    float32_norm(outputs, scales, values, rows, length);
    CHECK(fetch(card, again, &on[0]) && same(again, outputs, count));
    CHECK(fetch(card, scales_again, &on[1]) && same(scales_again, scales, rows));
    CHECK(fetch(card, again, &on[2]) && same(again, outputs, count));
    CHECK(fetch(card, again, &on[3]) && same(again, outputs, count));
    CHECK(fetch(card, scales_again, &on[4]) && same(scales_again, scales, rows));
    CHECK(fetch(card, again, &on_values) && same(again, values, count));
    for (size_t i = 0; i < COUNT(on); i++) {
        card_free(card, on[i].all);
    }
    card_free(card, on_values.all);
    CHECK(card->failure == 0);
}

// The way back of a norm on a card and on the processor: apart, where the
// gradients lie, and where the normed floats lie. What a card reads and
// does not write stays as it is.
static void card_normed_back(struct card *card, const float *normed, const float *of_scales,
                             const float *slopes, size_t rows, size_t length)
{
    const size_t count = rows * length;
    struct on_card on_normed;
    struct on_card on_scales;
    struct on_card on_slopes;
    struct on_card on[3];

    if (!put(card, &on_normed, normed, count) || !put(card, &on_scales, of_scales, rows) ||
        !put(card, &on_slopes, slopes, count) || !put(card, &on[0], nullptr, count) ||
        !put(card, &on[1], slopes, count) || !put(card, &on[2], normed, count)) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_norm_back(card, on[0].floats, on_normed.floats, on_scales.floats,
                                 on_slopes.floats, rows, length));
    CHECK(float32_card_norm_back(card, on[1].floats, on_normed.floats, on_scales.floats,
                                 on[1].floats, rows, length));
    CHECK(float32_card_norm_back(card, on[2].floats, on[2].floats, on_scales.floats,
                                 on_slopes.floats, rows, length));
    float32_norm_back(outputs, normed, of_scales, slopes, rows, length);
    for (size_t i = 0; i < COUNT(on); i++) {
        CHECK(fetch(card, again, &on[i]) && same(again, outputs, count));
        card_free(card, on[i].all);
    }
    CHECK(fetch(card, again, &on_normed) && same(again, normed, count));
    CHECK(fetch(card, again, &on_scales) && same(again, of_scales, rows));
    CHECK(fetch(card, again, &on_slopes) && same(again, slopes, count));
    card_free(card, on_slopes.all);
    card_free(card, on_scales.all);
    card_free(card, on_normed.all);
    CHECK(card->failure == 0);
}

// The norm and its way back on a card. A vector has more threads of a
// block from 65 floats on, from 257, from 1025 and from 4097, and a block
// has 16 vectors, 8, 4, 2 and one: vectors of the lengths around those,
// in numbers around what a block has of them, and the cases of the tests
// above, which were set against the model.
static void test_card_normed(struct card *card)
{
    static const size_t shapes[][2] = {
        {1, 1},     {1000, 1}, {65536, 1}, {17, 2},    {300, 7},   {16, 8},    {33, 63},
        {15, 64},   {16, 64},  {17, 64},   {1000, 64}, {7, 65},    {8, 65},    {9, 65},
        {300, 77},  {40, 255}, {8, 256},   {255, 257}, {3, 257},   {4, 257},   {5, 257},
        {31, 1023}, {4, 1024}, {63, 1025}, {1, 1025},  {2, 1025},  {3, 1025},  {7, 4095},
        {2, 4096},  {3, 4096}, {15, 4097}, {1, 4097},  {2, 4097},  {8, 8191},  {1, 65536},
    };
    static const uint32_t zeros[] = {0, SIGN, 0x00000001, 0x807fffff, 0x007fffff, 0};

    for (size_t s = 0; s < COUNT(shapes); s++) {
        const size_t rows = shapes[s][0];
        const size_t length = shapes[s][1];
        const size_t count = rows * length;

        // Exponents that lie close, further apart and anywhere, with a
        // zero now and then, and a vector of zeros.
        draw_floats(inputs, count, (uint8_t)(100 + s), s % 3 == 0 ? 120 : s % 3 == 1 ? 100 : 1,
                    s % 3 == 0 ? 4 : s % 3 == 1 ? 40 : 254, s % 2 == 0 ? 16 : 0);
        if (rows > 2) {
            memset(inputs + 2 * length, 0, length * sizeof(float));
        }
        card_normed(card, inputs, rows, length);
        // What comes back to what the norm left, and to any floats in its
        // place.
        float32_norm(others, spare, inputs, rows, length);
        draw_floats(gradients, count, (uint8_t)(150 + s), s % 2 == 0 ? 110 : 1,
                    s % 2 == 0 ? 20 : 254, s % 4 == 0 ? 16 : 0);
        card_normed_back(card, others, spare, gradients, rows, length);
        draw_floats(spare, rows, (uint8_t)(200 + s), 100, 60, 4);
        card_normed_back(card, inputs, spare, gradients, rows, length);
    }

    for (size_t i = 0; i < COUNT(float32_normed); i++) {
        const struct float32_normed *const normed = &float32_normed[i];

        draw_floats(inputs, normed->rows * normed->length, normed->number, normed->low,
                    normed->span, normed->zeros);
        card_normed(card, inputs, normed->rows, normed->length);
    }
    for (size_t i = 0; i < COUNT(float32_same); i++) {
        for (size_t at = 0; at < float32_same[i].length; at++) {
            inputs[at] = float_of(float32_same[i].value);
        }
        card_normed(card, inputs, 1, float32_same[i].length);
    }
    for (size_t i = 0; i < COUNT(float32_among); i++) {
        const struct float32_among *const among = &float32_among[i];

        draw_floats(inputs, among->length, among->number, among->low, among->span, 0);
        inputs[0] = float_of(among->one);
        card_normed(card, inputs, 1, among->length);
    }
    for (size_t i = 0; i < COUNT(float32_mixed); i++) {
        inputs[0] = float_of(float32_mixed[i].one);
        for (size_t at = 1; at < float32_mixed[i].length; at++) {
            inputs[at] = float_of(float32_mixed[i].others);
        }
        card_normed(card, inputs, 1, float32_mixed[i].length);
    }
    // Zeros of every kind.
    for (size_t i = 0; i < COUNT(zeros); i++) {
        inputs[i] = float_of(zeros[i]);
    }
    card_normed(card, inputs, 2, COUNT(zeros) / 2);

    for (size_t i = 0; i < COUNT(float32_normed_back); i++) {
        const struct float32_normed_back *const made = &float32_normed_back[i];
        const size_t count = made->rows * made->length;

        draw_floats(inputs, count, made->number, made->low, made->span, made->zeros);
        draw_floats(gradients, count, (uint8_t)(made->number + 1), made->gradients_low,
                    made->gradients_span, made->gradients_zeros);
        if (made->normed) {
            float32_norm(inputs, spare, inputs, made->rows, made->length);
        } else {
            draw_floats(spare, made->rows, (uint8_t)(made->number + 2), 120, 10, 0);
        }
        card_normed_back(card, inputs, spare, gradients, made->rows, made->length);
    }
    for (size_t i = 0; i < COUNT(float32_under); i++) {
        const struct float32_under *const below = &float32_under[i];

        inputs[0] = 1;
        gradients[0] = float_of(0x40490fdb);
        for (size_t at = 1; at < below->length; at++) {
            inputs[at] = float_of(below->others);
            gradients[at] = float_of(below->gradients);
        }
        spare[0] = 1;
        card_normed_back(card, inputs, spare, gradients, 1, below->length);
    }
    for (size_t i = 0; i < COUNT(float32_along); i++) {
        along_floats(inputs, gradients, &float32_along[i]);
        spare[0] = 1;
        card_normed_back(card, inputs, spare, gradients, 1, float32_along[i].length);
    }
}

// A turn of `rows` vectors of `length` floats on a card and on the
// processor: apart, and where the vectors lie. The vectors that a card
// reads stay as they are.
static void card_turned(struct card *card, const float *values, size_t rows, size_t length,
                        uint64_t first, size_t period, bool back)
{
    const size_t count = rows * length;
    struct on_card on_values;
    struct on_card on[2];

    if (!put(card, &on_values, values, count) || !put(card, &on[0], nullptr, count) ||
        !put(card, &on[1], values, count)) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_turn(card, on[0].floats, on_values.floats, rows, length, first, period,
                            back));
    CHECK(float32_card_turn(card, on[1].floats, on[1].floats, rows, length, first, period,
                            back));
    float32_turn(outputs, values, rows, length, first, period, back);
    for (size_t i = 0; i < COUNT(on); i++) {
        CHECK(fetch(card, again, &on[i]) && same(again, outputs, count));
        card_free(card, on[i].all);
    }
    CHECK(fetch(card, again, &on_values) && same(again, values, count));
    card_free(card, on_values.all);
    CHECK(card->failure == 0);
}

// The turn on a card. A vector has 32 threads of a block up to 192 floats,
// 64 up to 448 and all 128 from 512 on, and a block has four vectors, two
// and one: vectors of the lengths around those, in numbers around what a
// block has of them, at places that begin again within a block, across
// blocks and not at all, and that pass the end of the numbers; and the
// cases of the tests above, which were set against the model.
static void test_card_turned(struct card *card)
{
    static const struct {
        size_t rows;
        size_t length;
        uint64_t first;
        size_t period;
    } shapes[] = {
        {1, 64, 0, 1},
        {3, 64, 1, 3},
        {4, 64, 12345, 2},
        {5, 64, (UINT64_C(1) << 32) + 7, 5},
        {1000, 64, 77, 64},
        {7, 128, UINT64_C(1) << 40, 7},
        {8, 128, 3, 9},
        {9, 128, UINT64_MAX - 2, 4},
        {5, 192, 1000, 2},
        {1, 256, 5, 1},
        {2, 256, 99999, 2},
        {3, 256, UINT64_C(1) << 63, 3},
        {255, 256, 0, 100},
        {3, 320, 31, 2},
        {2, 448, UINT64_C(1) << 33, 1},
        {1, 512, 9, 1},
        {2, 512, (UINT64_C(1) << 50) + 1, 2},
        {127, 512, 1, (size_t)1 << 40},
        {3, 576, 100, 3},
        {63, 1024, 0, 63},
        {15, 4096, 123456789, 4},
        {1, 65536, UINT64_MAX, 1},
        {0, 64, 0, 1},
        {5, 0, 0, 1},
    };
    // The ends of the floats, and what counts as one of them.
    static const uint32_t ends[] = {
        0,          SIGN,       ONE,        SIGN | ONE, SMALLEST,   SIGN | SMALLEST,
        LARGEST,    SIGN | LARGEST, 0x7f800000, 0xff800000, 0x7fc00000, 0x00000001,
    };
    enum : size_t { PAIRS = COUNT(ends) * COUNT(ends), ROWS = 64, LENGTH = 320 };

    for (size_t s = 0; s < COUNT(shapes); s++) {
        const size_t count = shapes[s].rows * shapes[s].length;

        // Exponents that lie close, further apart and anywhere, with a
        // zero now and then.
        draw_floats(inputs, count, (uint8_t)(20 + s), s % 3 == 0 ? 120 : s % 3 == 1 ? 100 : 1,
                    s % 3 == 0 ? 4 : s % 3 == 1 ? 40 : 254, s % 2 == 0 ? 16 : 0);
        for (unsigned back = 0; back < 2; back++) {
            card_turned(card, inputs, shapes[s].rows, shapes[s].length, shapes[s].first,
                        shapes[s].period, back != 0);
        }
    }
    for (size_t i = 0; i < COUNT(float32_turned); i++) {
        const struct float32_turned *const turned = &float32_turned[i];

        draw_floats(inputs, turned->rows * turned->length, turned->number, turned->low,
                    turned->span, turned->zeros);
        card_turned(card, inputs, turned->rows, turned->length, turned->first, turned->period,
                    turned->back);
    }
    // Every end with every other as a pair, each pair at many places of a
    // head and of the vectors.
    static_assert(2 * PAIRS <= LENGTH && ROWS * LENGTH <= FLOATS_MAX);
    for (size_t row = 0; row < ROWS; row++) {
        for (size_t pair = 0; pair < LENGTH / 2; pair++) {
            const size_t which = (pair + 7 * row) % PAIRS;

            inputs[row * LENGTH + 2 * pair] = float_of(ends[which / COUNT(ends)]);
            inputs[row * LENGTH + 2 * pair + 1] = float_of(ends[which % COUNT(ends)]);
        }
    }
    card_turned(card, inputs, ROWS, LENGTH, 1, ROWS, false);
    card_turned(card, inputs, ROWS, LENGTH, UINT64_C(1) << 36, ROWS, true);
}

// The shares of `rows` rows of `length` scores on a card and on the
// processor: apart, and where the scores lie. The scores that a card reads
// stay as they are, and `outputs` is left with the shares.
static void card_shared(struct card *card, const float *values, size_t rows, size_t length,
                        int power, bool causal)
{
    const size_t count = rows * length;
    struct on_card on_values;
    struct on_card on[2];

    if (!put(card, &on_values, values, count) || !put(card, &on[0], nullptr, count) ||
        !put(card, &on[1], values, count)) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_softmax(card, on[0].floats, on_values.floats, rows, length, power,
                               causal));
    CHECK(float32_card_softmax(card, on[1].floats, on[1].floats, rows, length, power, causal));
    float32_softmax(outputs, values, rows, length, power, causal);
    for (size_t i = 0; i < COUNT(on); i++) {
        CHECK(fetch(card, again, &on[i]) && same(again, outputs, count));
        card_free(card, on[i].all);
    }
    CHECK(fetch(card, again, &on_values) && same(again, values, count));
    card_free(card, on_values.all);
    CHECK(card->failure == 0);
}

// The way back of the shares on a card and on the processor: apart, where
// the gradients lie, where the shares lie, and with the shares for their
// own gradients where they lie. What a card reads and does not write stays
// as it is.
static void card_shared_back(struct card *card, const float *shares, const float *slopes,
                             size_t rows, size_t length, int power, bool causal)
{
    const size_t count = rows * length;
    struct on_card on_shares;
    struct on_card on_slopes;
    struct on_card on[4];

    if (!put(card, &on_shares, shares, count) || !put(card, &on_slopes, slopes, count) ||
        !put(card, &on[0], nullptr, count) || !put(card, &on[1], slopes, count) ||
        !put(card, &on[2], shares, count) || !put(card, &on[3], shares, count)) {
        CHECK(false);
        return;
    }
    CHECK(float32_card_softmax_back(card, on[0].floats, on_shares.floats, on_slopes.floats,
                                    rows, length, power, causal));
    CHECK(float32_card_softmax_back(card, on[1].floats, on_shares.floats, on[1].floats, rows,
                                    length, power, causal));
    CHECK(float32_card_softmax_back(card, on[2].floats, on[2].floats, on_slopes.floats, rows,
                                    length, power, causal));
    CHECK(float32_card_softmax_back(card, on[3].floats, on[3].floats, on[3].floats, rows,
                                    length, power, causal));
    float32_softmax_back(outputs, shares, slopes, rows, length, power, causal);
    for (size_t i = 0; i < 3; i++) {
        CHECK(fetch(card, again, &on[i]) && same(again, outputs, count));
        card_free(card, on[i].all);
    }
    float32_softmax_back(outputs, shares, shares, rows, length, power, causal);
    CHECK(fetch(card, again, &on[3]) && same(again, outputs, count));
    card_free(card, on[3].all);
    CHECK(fetch(card, again, &on_shares) && same(again, shares, count));
    CHECK(fetch(card, again, &on_slopes) && same(again, slopes, count));
    card_free(card, on_slopes.all);
    card_free(card, on_shares.all);
    CHECK(card->failure == 0);
}

// The shares and their way back on a card. Rows are shared out as the
// vectors of a norm are: rows of the lengths around 64, 256, 1024 and 4096
// scores, in numbers around what a block has of them, with all their
// scores and with the first of them alone, also where there are more rows
// than a row has scores; and the cases of the tests above, which were set
// against the model.
static void test_card_shared(struct card *card)
{
    static const struct {
        size_t rows;
        size_t length;
        int power;
        bool causal;
    } shapes[] = {
        {1, 1, 0, true},       {1000, 1, 5, false},   {17, 2, -3, true},     {300, 7, 0, true},
        {16, 8, 3, false},     {33, 63, -3, true},    {15, 64, 0, false},    {16, 64, -3, true},
        {17, 64, 64, false},   {1000, 64, -3, true},  {7, 65, -64, true},    {8, 65, 1, false},
        {9, 65, -3, true},     {300, 77, -20, true},  {40, 255, 30, false},  {8, 256, -3, true},
        {255, 257, -3, true},  {3, 257, 0, false},    {4, 257, 2, true},     {5, 257, -1, false},
        {31, 1023, -3, true},  {4, 1024, 0, false},   {63, 1025, -3, true},  {1, 1025, 0, false},
        {2, 1025, -5, true},   {3, 1025, 7, false},   {7, 4095, -3, true},   {2, 4096, 0, false},
        {3, 4096, -3, true},   {15, 4097, -3, true},  {1, 4097, 0, false},   {2, 4097, 4, true},
        {8, 8191, -3, false},  {1, 65536, 0, false},  {1, 65536, -3, true},
    };

    for (size_t s = 0; s < COUNT(shapes); s++) {
        const size_t rows = shapes[s].rows;
        const size_t length = shapes[s].length;
        const size_t count = rows * length;
        const int power = shapes[s].power;

        // Scores that the power of two brings near one, in every fourth
        // shape down to where nothing is left of them, and that lie close,
        // further apart, and up to where they count as the largest.
        draw_floats(inputs, count, (uint8_t)(60 + s),
                    (unsigned)(123 - power) - (s % 4 == 3 ? 30 : 0),
                    s % 3 == 0 ? 4 : s % 3 == 1 ? 12 : 60, s % 2 == 0 ? 16 : 0);
        card_shared(card, inputs, rows, length, power, shapes[s].causal);
        // What comes back to the shares, and to any floats in their place.
        memcpy(others, outputs, count * sizeof(float));
        draw_floats(gradients, count, (uint8_t)(110 + s), s % 2 == 0 ? 110 : 1,
                    s % 2 == 0 ? 20 : 254, s % 4 == 0 ? 16 : 0);
        card_shared_back(card, others, gradients, rows, length, power, shapes[s].causal);
        card_shared_back(card, inputs, gradients, rows, length, power, shapes[s].causal);
    }

    for (size_t i = 0; i < COUNT(float32_shared); i++) {
        const struct float32_shared *const shared = &float32_shared[i];

        draw_floats(inputs, shared->rows * shared->length, shared->number, shared->low,
                    shared->span, shared->zeros);
        card_shared(card, inputs, shared->rows, shared->length, shared->power, shared->causal);
    }
    for (size_t i = 0; i < COUNT(float32_two); i++) {
        const struct float32_two *const two = &float32_two[i];

        inputs[0] = float_of(two->one);
        for (size_t at = 1; at < two->length; at++) {
            inputs[at] = float_of(two->others);
        }
        card_shared(card, inputs, 1, two->length, two->power, false);
    }

    for (size_t i = 0; i < COUNT(float32_shared_back); i++) {
        const struct float32_shared_back *const made = &float32_shared_back[i];
        const size_t count = made->rows * made->length;

        draw_floats(inputs, count, made->number, made->low, made->span, made->zeros);
        draw_floats(gradients, count, (uint8_t)(made->number + 1), made->gradients_low,
                    made->gradients_span, made->gradients_zeros);
        if (made->shared) {
            float32_softmax(inputs, inputs, made->rows, made->length, made->power, made->causal);
        }
        card_shared_back(card, inputs, gradients, made->rows, made->length, made->power,
                         made->causal);
    }
    for (size_t i = 0; i < COUNT(float32_under); i++) {
        const struct float32_under *const below = &float32_under[i];

        inputs[0] = 1;
        gradients[0] = float_of(0x40490fdb);
        for (size_t at = 1; at < below->length; at++) {
            inputs[at] = float_of(below->others);
            gradients[at] = float_of(below->gradients);
        }
        card_shared_back(card, inputs, gradients, 1, below->length, 0, false);
    }
    for (size_t i = 0; i < COUNT(float32_along); i++) {
        along_floats(inputs, gradients, &float32_along[i]);
        card_shared_back(card, inputs, gradients, 1, float32_along[i].length, 0, false);
    }
}

// Numbers of 32 bits on a card, as a function takes the places of floats
// and the order of rows: `count` of them, the lowest byte of each first.
static bool put_numbers(struct card *card, struct card_memory *on, const uint32_t *numbers,
                        size_t count)
{
    static uint8_t bytes[4 * FLOATS_MAX];

    assert(count <= FLOATS_MAX);
    for (size_t i = 0; i < count; i++) {
        store32_le(bytes + 4 * i, numbers[i]);
    }
    // A piece of no bytes is no place for a function to read from.
    return card_allocate(card, on, 4 * count + 4) && card_write(card, *on, bytes, 4 * count);
}

static uint32_t places[FLOATS_MAX];
static uint32_t order[FLOATS_MAX];
static uint32_t starts[FLOATS_MAX + 1];

// A number added to one float of every row on a card: what float32_add()
// makes of that float and the number, and every other float as it was.
static void test_card_added_at(struct card *card)
{
    static const size_t shapes[][2] = {
        {1, 1},   {2, 1},     {127, 3},  {128, 64},  {129, 64}, {65, 1000},
        {1000, 65}, {3, 20000}, {65536, 1}, {0, 64},
    };
    static const uint32_t numbers[] = {0xbf800000, ONE, 0, 0x3eaaaaab, SIGN | LARGEST, 0x7fc00000};

    for (size_t s = 0; s < COUNT(shapes); s++) {
        const size_t rows = shapes[s][0];
        const size_t length = shapes[s][1];
        const size_t count = rows * length;
        const float number = float_of(numbers[s % COUNT(numbers)]);
        struct on_card on_floats;
        struct card_memory on_places;

        // Floats around one, where one less changes every bit of a float,
        // and anywhere.
        draw_floats(inputs, count, (uint8_t)(40 + s), s % 2 == 0 ? 120 : 1, s % 2 == 0 ? 14 : 254,
                    s % 3 == 0 ? 16 : 0);
        draw_floats(others, rows, (uint8_t)(140 + s), 1, 254, 0);
        memcpy(outputs, inputs, count * sizeof(float));
        for (size_t row = 0; row < rows; row++) {
            // The first float of a row, the last, and any between them.
            places[row] = row % 3 == 0   ? 0
                          : row % 3 == 1 ? (uint32_t)(length - 1)
                                         : (uint32_t)(bits_of(others[row]) % length);
            float32_add(&outputs[row * length + places[row]],
                        &outputs[row * length + places[row]], &number, 1);
        }
        if (!put(card, &on_floats, inputs, count) || !put_numbers(card, &on_places, places, rows)) {
            CHECK(false);
            return;
        }
        CHECK(float32_card_add_at(card, on_floats.floats, on_places, rows, length, number));
        CHECK(fetch(card, again, &on_floats) && same(again, outputs, count));
        card_free(card, on_places);
        card_free(card, on_floats.all);
        CHECK(card->failure == 0);
    }
}

// Sums of rows on a card: each is what float32_add() makes of nothing and
// its rows, added one after another in the order that is given, which no
// other order gives where the floats lie far apart.
static void test_card_rows_added(struct card *card)
{
    static const size_t shapes[][3] = {
        // The sums, the length of a row, and the rows that are added.
        {1, 1, 0},   {1, 64, 1},   {5, 64, 40},  {300, 7, 1000}, {64, 256, 200},
        {1000, 3, 0}, {2, 128, 500}, {129, 127, 300}, {1, 1, 4000},  {3, 1024, 60},
    };

    for (size_t s = 0; s < COUNT(shapes); s++) {
        const size_t rows = shapes[s][0];
        const size_t length = shapes[s][1];
        const size_t added = shapes[s][2];
        struct on_card on_values;
        struct on_card on_sums;
        struct card_memory on_order;
        struct card_memory on_starts;

        // Floats whose exponents lie up to 40 apart: the sum of three of
        // them is another float for another order.
        draw_floats(inputs, added * length, (uint8_t)(70 + s), s % 2 == 0 ? 100 : 1,
                    s % 2 == 0 ? 40 : 254, s % 3 == 0 ? 16 : 0);
        draw_floats(others, added, (uint8_t)(170 + s), 1, 254, 0);
        // Each row is one of some sum; the rows of a sum keep their order
        // among all rows, turned round for every second sum.
        memset(starts, 0, (rows + 1) * sizeof starts[0]);
        for (size_t row = 0; row < added; row++) {
            starts[1 + bits_of(others[row]) % rows]++;
        }
        for (size_t sum = 0; sum < rows; sum++) {
            starts[sum + 1] += starts[sum];
        }
        for (size_t row = 0; row < added; row++) {
            const size_t sum = bits_of(others[row]) % rows;

            order[starts[sum]++] = (uint32_t)(sum % 2 == 0 ? row : added - 1 - row);
        }
        for (size_t sum = rows; sum > 0; sum--) {
            starts[sum] = starts[sum - 1];
        }
        starts[0] = 0;
        for (size_t sum = 0; sum < rows; sum++) {
            float *const to = outputs + sum * length;

            memset(to, 0, length * sizeof(float));
            for (size_t at = starts[sum]; at < starts[sum + 1]; at++) {
                float32_add(to, to, inputs + order[at] * length, length);
            }
        }
        if (!put(card, &on_values, inputs, added * length) ||
            !put(card, &on_sums, nullptr, rows * length) ||
            !put_numbers(card, &on_order, order, added) ||
            !put_numbers(card, &on_starts, starts, rows + 1)) {
            CHECK(false);
            return;
        }
        CHECK(float32_card_add_rows(card, on_sums.floats, on_values.floats, on_order, on_starts,
                                    rows, length, added));
        CHECK(fetch(card, again, &on_sums) && same(again, outputs, rows * length));
        CHECK(fetch(card, again, &on_values) && same(again, inputs, added * length));
        card_free(card, on_starts);
        card_free(card, on_order);
        card_free(card, on_sums.all);
        card_free(card, on_values.all);
        CHECK(card->failure == 0);
    }
}

// The longest row on a card, as on the processor above: scores that are
// all the same share alike, 2^-24 each, and the way back with the largest
// sum of products that a row has room for. Only a card that gives a piece
// for the row shows it.
static void test_card_longest(struct card *card)
{
    const size_t length = FLOAT32_ROW_MAX;
    const size_t bytes = length * sizeof(float);
    float *const row = malloc(bytes);
    struct card_memory on;
    bool right = true;

    CHECK(row != nullptr);
    if (row == nullptr) {
        return;
    }
    if (!card_allocate(card, &on, bytes)) {
        CHECK(card->failure == 0);
        printf("skip the longest row on %s: it has no piece that large\n", card->name);
        free(row);
        return;
    }
    for (size_t i = 0; i < length; i++) {
        row[i] = -3;
    }
    CHECK(card_write(card, on, row, bytes));
    CHECK(float32_card_softmax(card, on, on, 1, length, 0, false));
    CHECK(card_read(card, row, on, bytes));
    for (size_t i = 0; i < length; i++) {
        right &= bits_of(row[i]) == 0x33800000;
    }
    CHECK(right);
    for (size_t i = 0; i < length; i++) {
        row[i] = float_of(0x3fffffff);
    }
    CHECK(card_write(card, on, row, bytes));
    CHECK(float32_card_softmax_back(card, on, on, on, 1, length, 0, false));
    CHECK(card_read(card, row, on, bytes));
    for (size_t i = 0; i < length; i++) {
        right &= bits_of(row[i]) == 0xccfffffd;
    }
    CHECK(right);
    card_free(card, on);
    free(row);
    CHECK(card->failure == 0);
}

// The same array as rows of 1024 floats, for the functions that are given
// numbers of 32 bits: a number added to one float of every row, of which
// the first rows are read back and the last; sums of rows, of which the
// first and the last have rows of a few that are added, and those between
// them none; and with `turned`, where a second piece is as large, each sum
// the one row that stands as far from the end as the sum does from the
// start, so that the first sums are of the rows that lie farthest and the
// last sums are written farthest.
static void card_far_added(struct card *card, struct card_memory all, size_t rows, bool turned)
{
    enum : size_t { SOME = 4096, LENGTH = 1024, VECTORS = SOME / LENGTH, FEW = 2 * VECTORS };
    // The rows that the first four sums and the last four are of, one
    // after another, and how many each of them has.
    static const uint32_t few[FEW] = {3, 0, 5, 1, 7, 2, 6, 4};
    static const uint32_t counts[FEW] = {3, 1, 0, 1, 1, 0, 2, 0};
    const float number = float_of(0xbf800000);
    const struct card_memory start = card_part(all, 0, SOME * sizeof(float));
    const struct card_memory end = card_part(all, (rows - VECTORS) * LENGTH * sizeof(float),
                                             SOME * sizeof(float));
    const size_t bytes = (rows + 1) * sizeof(uint32_t);
    uint8_t *const numbers = malloc(bytes);
    struct card_memory on_numbers = {0};
    struct card_memory on_order = {0};
    struct card_memory on_few = {0};
    struct card_memory other = {0};
    uint8_t order_bytes[4 * FEW];

    if (numbers == nullptr || !card_allocate(card, &on_numbers, bytes) ||
        !card_allocate(card, &on_order, bytes) ||
        !card_allocate(card, &on_few, FEW * LENGTH * sizeof(float))) {
        CHECK(false);
        free(numbers);
        return;
    }
    // The place of the float in each row.
    for (size_t row = 0; row < rows; row++) {
        store32_le(numbers + 4 * row, (uint32_t)((row * 7919 + 5) % LENGTH));
    }
    memcpy(others, inputs, 2 * SOME * sizeof(float));
    for (size_t i = 0; i < VECTORS; i++) {
        float *const first = &others[i * LENGTH + (i * 7919 + 5) % LENGTH];
        float *const last = &others[SOME + i * LENGTH +
                                    ((rows - VECTORS + i) * 7919 + 5) % LENGTH];

        float32_add(first, first, &number, 1);
        float32_add(last, last, &number, 1);
    }
    CHECK(card_write(card, start, inputs, SOME * sizeof(float)));
    CHECK(card_write(card, end, inputs + SOME, SOME * sizeof(float)));
    CHECK(card_write(card, on_numbers, numbers, rows * sizeof(uint32_t)));
    CHECK(float32_card_add_at(card, all, on_numbers, rows, LENGTH, number));
    CHECK(card_read(card, again, start, SOME * sizeof(float)));
    CHECK(same(again, others, SOME));
    CHECK(card_read(card, again, end, SOME * sizeof(float)));
    CHECK(same(again, others + SOME, SOME));

    // The sums of a few rows, which are the floats that were drawn: where
    // the rows of each sum begin among the eight that are added.
    uint32_t begins = 0;

    for (size_t row = 0; row <= rows; row++) {
        store32_le(numbers + 4 * row, begins);
        if (row < VECTORS) {
            begins += counts[row];
        } else if (row >= rows - VECTORS && row < rows) {
            begins += counts[row + FEW - rows];
        }
    }
    CHECK(begins == FEW);
    for (size_t i = 0; i < FEW; i++) {
        store32_le(order_bytes + 4 * i, few[i]);
    }
    memset(others, 0, 2 * SOME * sizeof(float));
    for (size_t sum = 0, at = 0; sum < FEW; sum++) {
        for (size_t i = 0; i < counts[sum]; i++, at++) {
            float32_add(others + sum * LENGTH, others + sum * LENGTH, inputs + few[at] * LENGTH,
                        LENGTH);
        }
    }
    CHECK(card_write(card, on_few, inputs, FEW * LENGTH * sizeof(float)));
    CHECK(card_write(card, on_numbers, numbers, bytes));
    CHECK(card_write(card, on_order, order_bytes, sizeof order_bytes));
    CHECK(float32_card_add_rows(card, all, on_few, on_order, on_numbers, rows, LENGTH, FEW));
    CHECK(card_read(card, again, start, SOME * sizeof(float)));
    CHECK(same(again, others, SOME));
    CHECK(card_read(card, again, end, SOME * sizeof(float)));
    CHECK(same(again, others + SOME, SOME));
    // A sum between them is of no rows.
    CHECK(card_read(card, again, card_part(all, rows / 2 * LENGTH * sizeof(float),
                                           LENGTH * sizeof(float)),
                    LENGTH * sizeof(float)));
    CHECK(all_bytes((const uint8_t *)(const void *)again, LENGTH * sizeof(float), 0));

    // Each sum of the one row that mirrors it.
    if (turned && card_allocate(card, &other, rows * LENGTH * sizeof(float))) {
        for (size_t row = 0; row <= rows; row++) {
            store32_le(numbers + 4 * row, (uint32_t)row);
        }
        CHECK(card_write(card, on_numbers, numbers, bytes));
        for (size_t row = 0; row < rows; row++) {
            store32_le(numbers + 4 * row, (uint32_t)(rows - 1 - row));
        }
        CHECK(card_write(card, on_order, numbers, rows * sizeof(uint32_t)));
        // What nothing and a row add up to: the row, but for its zeros
        // below nothing.
        memset(others, 0, 2 * SOME * sizeof(float));
        for (size_t i = 0; i < VECTORS; i++) {
            float32_add(others + i * LENGTH, others + i * LENGTH,
                        inputs + SOME + (VECTORS - 1 - i) * LENGTH, LENGTH);
            float32_add(others + SOME + i * LENGTH, others + SOME + i * LENGTH,
                        inputs + (VECTORS - 1 - i) * LENGTH, LENGTH);
        }
        CHECK(card_write(card, start, inputs, SOME * sizeof(float)));
        CHECK(card_write(card, end, inputs + SOME, SOME * sizeof(float)));
        CHECK(float32_card_add_rows(card, other, all, on_order, on_numbers, rows, LENGTH, rows));
        CHECK(card_read(card, again, card_part(other, 0, SOME * sizeof(float)),
                        SOME * sizeof(float)));
        CHECK(same(again, others, SOME));
        CHECK(card_read(card, again,
                        card_part(other, (rows - VECTORS) * LENGTH * sizeof(float),
                                  SOME * sizeof(float)),
                        SOME * sizeof(float)));
        CHECK(same(again, others + SOME, SOME));
        card_free(card, other);
    }
    card_free(card, on_few);
    card_free(card, on_order);
    card_free(card, on_numbers);
    free(numbers);
    CHECK(card->failure == 0);
}

// Floats that lie more than 4 GiB after the first of their array, and
// more than 2^32 floats after it: squared where they lie, they and the
// first floats of the array are what the processor makes of them, and so
// they are as vectors of 1024 floats that are normed where they lie, and
// with what comes back to them written there; and so again as vectors
// that are turned where they lie, as rows of scores whose shares are
// written there, and with what comes back to those; as rows of which one
// float each has a number added; and as sums of rows, of a few rows and of
// rows that lie as far themselves. Only a card that gives a piece that
// large shows it.
static void test_card_far(struct card *card)
{
    enum : size_t { SOME = 4096, LENGTH = 1024, VECTORS = SOME / LENGTH };
    static const uint64_t before[] = {UINT64_C(1) << 30, UINT64_C(1) << 32};

    draw_floats(inputs, 2 * SOME, 94, 100, 56, 16);
    float32_square(outputs, inputs, 2 * SOME);
    for (size_t c = 0; c < COUNT(before); c++) {
        const size_t count = (size_t)before[c] + SOME;
        struct card_memory all;

        if (!card_allocate(card, &all, count * sizeof(float))) {
            CHECK(card->failure == 0);
            printf("skip 2^%d floats and more on %s: it has no piece that large\n",
                   c == 0 ? 30 : 32, card->name);
            continue;
        }
        const struct card_memory start = card_part(all, 0, SOME * sizeof(float));
        const struct card_memory end = card_part(all, (size_t)before[c] * sizeof(float),
                                                 SOME * sizeof(float));

        CHECK(card_write(card, start, inputs, SOME * sizeof(float)));
        CHECK(card_write(card, end, inputs + SOME, SOME * sizeof(float)));
        CHECK(float32_card_square(card, all, all, count));
        CHECK(card_read(card, again, start, SOME * sizeof(float)));
        CHECK(same(again, outputs, SOME));
        CHECK(card_read(card, again, end, SOME * sizeof(float)));
        CHECK(same(again, outputs + SOME, SOME));

        // The squares as vectors: the first of them and the last, with
        // their scales, and whatever lies between.
        const size_t rows = count / LENGTH;
        struct card_memory of_scales;

        if (card_allocate(card, &of_scales, rows * sizeof(float))) {
            const struct card_memory last = card_part(
                of_scales, (rows - VECTORS) * sizeof(float), VECTORS * sizeof(float));

            float32_norm(others, scales, outputs, 2 * VECTORS, LENGTH);
            CHECK(float32_card_norm(card, all, of_scales, all, rows, LENGTH));
            CHECK(card_read(card, again, start, SOME * sizeof(float)));
            CHECK(same(again, others, SOME));
            CHECK(card_read(card, again, end, SOME * sizeof(float)));
            CHECK(same(again, others + SOME, SOME));
            CHECK(card_read(card, scales_again, of_scales, VECTORS * sizeof(float)));
            CHECK(same(scales_again, scales, VECTORS));
            CHECK(card_read(card, scales_again, last, VECTORS * sizeof(float)));
            CHECK(same(scales_again, scales + VECTORS, VECTORS));
            // The normed floats are their own gradients here.
            float32_norm_back(spare, others, scales, others, 2 * VECTORS, LENGTH);
            CHECK(float32_card_norm_back(card, all, all, of_scales, all, rows, LENGTH));
            CHECK(card_read(card, again, start, SOME * sizeof(float)));
            CHECK(same(again, spare, SOME));
            CHECK(card_read(card, again, end, SOME * sizeof(float)));
            CHECK(same(again, spare + SOME, SOME));
            card_free(card, of_scales);
        }

        // The floats once more, as vectors that are turned. The places
        // begin again two vectors before the last, so the last four stand
        // at the last two places of a round and at its first two.
        const uint64_t place = UINT64_C(1) << 40;
        const size_t period = rows - 2;

        CHECK(card_write(card, start, inputs, SOME * sizeof(float)));
        CHECK(card_write(card, end, inputs + SOME, SOME * sizeof(float)));
        float32_turn(others, inputs, VECTORS, LENGTH, place, period, false);
        for (size_t i = 0; i < VECTORS; i++) {
            float32_turn(others + SOME + i * LENGTH, inputs + SOME + i * LENGTH, 1, LENGTH,
                         place + (rows - VECTORS + i) % period, 1, false);
        }
        CHECK(float32_card_turn(card, all, all, rows, LENGTH, place, period, false));
        CHECK(card_read(card, again, start, SOME * sizeof(float)));
        CHECK(same(again, others, SOME));
        CHECK(card_read(card, again, end, SOME * sizeof(float)));
        CHECK(same(again, others + SOME, SOME));

        // What was turned as rows of scores, and their shares as their own
        // gradients, of each row its first alone: the rows before the last
        // four come to whole rounds, so those have one share, two, three
        // and four, as the first four have.
        float32_softmax(spare, others, 2 * VECTORS, LENGTH, -24, false);
        CHECK(float32_card_softmax(card, all, all, rows, LENGTH, -24, false));
        CHECK(card_read(card, again, start, SOME * sizeof(float)));
        CHECK(same(again, spare, SOME));
        CHECK(card_read(card, again, end, SOME * sizeof(float)));
        CHECK(same(again, spare + SOME, SOME));
        CHECK((rows - VECTORS) % LENGTH == 0);
        float32_softmax_back(others, spare, spare, VECTORS, LENGTH, 5, true);
        float32_softmax_back(others + SOME, spare + SOME, spare + SOME, VECTORS, LENGTH, 5, true);
        CHECK(float32_card_softmax_back(card, all, all, all, rows, LENGTH, 5, true));
        CHECK(card_read(card, again, start, SOME * sizeof(float)));
        CHECK(same(again, others, SOME));
        CHECK(card_read(card, again, end, SOME * sizeof(float)));
        CHECK(same(again, others + SOME, SOME));
        card_far_added(card, all, rows, c == 0);
        card_free(card, all);
        CHECK(card->failure == 0);
    }
}

// A piece for floats, or for numbers of 32 bits, between pages that may
// not be touched, as a piece of a card whose memory is memory of this
// process; and whether such a piece holds these floats.
static struct card_memory fenced_floats(struct check_piece *piece, size_t count, bool before)
{
    *piece = check_piece(count * sizeof(float), before);
    return (struct card_memory){(uintptr_t)piece->at, count * sizeof(float)};
}

static bool fenced_holds(const struct check_piece *piece, const float *values, size_t count)
{
    return memcmp(piece->at, values, count * sizeof(float)) == 0;
}

// Every function for a card, with each of its arrays between pages that
// may not be touched, up against those behind it or with `before` against
// those before it: what it writes is what the processor writes, and it
// touches nothing else.
static void card_fenced(struct card *card, size_t rows, size_t length, bool before)
{
    enum : size_t { A, B, OUT, MORE, SCALES, NUMBERS, STARTS, PIECES };
    const size_t count = rows * length;
    const size_t bytes = count * sizeof(float);
    const float number = float_of(0xbf800000);
    struct check_piece pieces[PIECES];
    const struct card_memory a = fenced_floats(&pieces[A], count, before);
    const struct card_memory b = fenced_floats(&pieces[B], count, before);
    const struct card_memory out = fenced_floats(&pieces[OUT], count, before);
    const struct card_memory more = fenced_floats(&pieces[MORE], count, before);
    const struct card_memory of_scales = fenced_floats(&pieces[SCALES], rows, before);
    const struct card_memory numbers = fenced_floats(&pieces[NUMBERS], rows, before);
    const struct card_memory of_starts = fenced_floats(&pieces[STARTS], rows + 1, before);

    assert(count >= 1 && count <= FLOATS_MAX);
    draw_floats(inputs, count, (uint8_t)(200 + rows % 50), 118, 12, 16);
    draw_floats(others, count, (uint8_t)(201 + length % 50), 118, 12, 16);
    memcpy(pieces[A].at, inputs, bytes);
    memcpy(pieces[B].at, others, bytes);

    // The floats of a layer.
    float32_add(outputs, inputs, others, count);
    CHECK(float32_card_add(card, out, a, b, count) && card_wait(card));
    CHECK(fenced_holds(&pieces[OUT], outputs, count));
    float32_square(outputs, inputs, count);
    CHECK(float32_card_square(card, out, a, count) && card_wait(card));
    CHECK(fenced_holds(&pieces[OUT], outputs, count));
    float32_square_back(outputs, inputs, others, count);
    CHECK(float32_card_square_back(card, out, a, b, count) && card_wait(card));
    CHECK(fenced_holds(&pieces[OUT], outputs, count));

    // Its vectors: the norm with scales and without, and its way back.
    float32_norm(outputs, scales, inputs, rows, length);
    CHECK(float32_card_norm(card, out, of_scales, a, rows, length) && card_wait(card));
    CHECK(fenced_holds(&pieces[OUT], outputs, count) &&
          fenced_holds(&pieces[SCALES], scales, rows));
    CHECK(float32_card_norm(card, more, (struct card_memory){0}, a, rows, length) &&
          card_wait(card));
    CHECK(fenced_holds(&pieces[MORE], outputs, count));
    float32_norm_back(backs, outputs, scales, others, rows, length);
    CHECK(float32_card_norm_back(card, more, out, of_scales, b, rows, length) &&
          card_wait(card));
    CHECK(fenced_holds(&pieces[MORE], backs, count));
    if (length % FLOAT32_HEAD == 0) {
        for (size_t back = 0; back < 2; back++) {
            float32_turn(outputs, inputs, rows, length, 5, 3, back != 0);
            CHECK(float32_card_turn(card, out, a, rows, length, 5, 3, back != 0) &&
                  card_wait(card));
            CHECK(fenced_holds(&pieces[OUT], outputs, count));
        }
    }

    // Rows of scores, all of each and its first alone, and their way back.
    for (size_t causal = 0; causal < 2; causal++) {
        float32_softmax(outputs, inputs, rows, length, -3, causal != 0);
        CHECK(float32_card_softmax(card, out, a, rows, length, -3, causal != 0) &&
              card_wait(card));
        CHECK(fenced_holds(&pieces[OUT], outputs, count));
        float32_softmax_back(backs, outputs, others, rows, length, -3, causal != 0);
        CHECK(float32_card_softmax_back(card, more, out, b, rows, length, -3, causal != 0) &&
              card_wait(card));
        CHECK(fenced_holds(&pieces[MORE], backs, count));
    }

    // A number added to one float of every row, where the floats lie.
    memcpy(outputs, inputs, bytes);
    memcpy(pieces[OUT].at, inputs, bytes);
    for (size_t row = 0; row < rows; row++) {
        const size_t at = row * length + (row * 7919 + 5) % length;

        store32_le(pieces[NUMBERS].at + 4 * row, (uint32_t)((row * 7919 + 5) % length));
        float32_add(&outputs[at], &outputs[at], &number, 1);
    }
    CHECK(float32_card_add_at(card, out, numbers, rows, length, number) && card_wait(card));
    CHECK(fenced_holds(&pieces[OUT], outputs, count));

    // Sums of rows: each of the one row that mirrors it.
    memset(outputs, 0, bytes);
    for (size_t row = 0; row < rows; row++) {
        store32_le(pieces[NUMBERS].at + 4 * row, (uint32_t)(rows - 1 - row));
        store32_le(pieces[STARTS].at + 4 * row, (uint32_t)row);
        float32_add(outputs + row * length, outputs + row * length,
                    inputs + (rows - 1 - row) * length, length);
    }
    store32_le(pieces[STARTS].at + 4 * rows, (uint32_t)rows);
    CHECK(float32_card_add_rows(card, out, a, numbers, of_starts, rows, length, rows) &&
          card_wait(card));
    CHECK(fenced_holds(&pieces[OUT], outputs, count));

    // The step: the weights and the two means are written where they lie.
    float32_square(backs, others, count);
    memcpy(outputs, inputs, bytes);
    memcpy(again, others, bytes);
    memcpy(pieces[OUT].at, inputs, bytes);
    memcpy(pieces[MORE].at, others, bytes);
    memcpy(pieces[B].at, backs, bytes);
    float32_adam(outputs, again, backs, inputs, count, float_of(0x3a83126f), float_of(0x3dcccccd),
                 float_of(0x3a83126f), float_of(0x322bcc77));
    CHECK(float32_card_adam(card, out, more, b, a, count, float_of(0x3a83126f),
                            float_of(0x3dcccccd), float_of(0x3a83126f), float_of(0x322bcc77)) &&
          card_wait(card));
    CHECK(fenced_holds(&pieces[OUT], outputs, count) && fenced_holds(&pieces[MORE], again, count) &&
          fenced_holds(&pieces[B], backs, count));
    // What was only read is as it was.
    CHECK(fenced_holds(&pieces[A], inputs, count));
    for (size_t i = 0; i < PIECES; i++) {
        check_piece_free(&pieces[i]);
    }
    CHECK(card->failure == 0);
}

// The functions for a card read nothing but their arrays and write nothing
// but what they are to. No result tells whether they do, and a card need
// not fail over a read behind a piece (card.h). But where the memory of
// the card is memory of this process, a program that touches memory that
// the process may not touch ends it. So there the arrays of every function
// lie between such pages: in fewer floats than a block has threads and in
// more, in rows of the lengths around which the threads of a block are
// shared out another way, and in vectors that are turned.
static void test_card_fenced(struct card *card)
{
    static const size_t shapes[][2] = {
        {1, 1},    {127, 1},  {130, 3},  {3, 64},   {5, 100},  {9, 192},
        {17, 320}, {4, 512},  {2, 1025}, {1, 4097}, {3, 4160},
    };

    for (size_t s = 0; s < COUNT(shapes); s++) {
        card_fenced(card, shapes[s][0], shapes[s][1], false);
        card_fenced(card, shapes[s][0], shapes[s][1], true);
    }
}

// The calls that are refused. Each is made with a card that has failed,
// which a call that is not refused leaves at once, without its driver.
struct card_call {
    int function;
    struct card_memory arrays[4];
    size_t count;
    uint32_t floor;
};

static void run_card(void *argument)
{
    const struct card_call *const call = argument;
    const struct card_memory *const of = call->arrays;
    struct card card = {.kind = CARD_PTX, .threads = CARD_THREADS, .failure = 1};
    bool started;

    if (call->function == 0) {
        started = float32_card_add(&card, of[0], of[1], of[2], call->count);
    } else if (call->function == 1) {
        started = float32_card_square(&card, of[0], of[1], call->count);
    } else if (call->function == 2) {
        started = float32_card_square_back(&card, of[0], of[1], of[2], call->count);
    } else {
        started = float32_card_adam(&card, of[0], of[1], of[2], of[3], call->count, 1, 1, 1,
                                    float_of(call->floor));
    }
    if (started) {
        abort();
    }
}

// An array of a function has room for its floats, at a multiple of four,
// and an array that is written overlaps one that is read wholly or not at
// all; the four of a step overlap in no way, and its floor is above zero.
// A run has no more blocks than a card takes.
static void test_card_refused(void)
{
    enum : size_t { FLOATS = 100, BYTES = FLOATS * sizeof(float) };
    // The arrays of each function, how many of them, and which of them
    // are written.
    static const size_t arrays[4] = {3, 2, 3, 4};
    static const size_t written[4] = {1, 1, 1, 3};
    static const uint32_t floors[][2] = {
        {SMALLEST, 0}, {ONE, 0},          {LARGEST, 0}, {0x7f800000, 0},     {0x7fc00000, 0},
        {0, 1},        {SIGN, 1},         {1, 1},       {SMALLEST - 1, 1},   {SIGN | SMALLEST, 1},
        {SIGN | ONE, 1}, {0xff800000, 1},
    };

    for (int function = 0; function < 4; function++) {
        struct card_call good = {.function = function, .count = FLOATS, .floor = ONE};

        for (size_t i = 0; i < arrays[function]; i++) {
            good.arrays[i] = (struct card_memory){4096 + 1000 * i, BYTES};
        }
        struct card_call call = good;

        CHECK(!check_aborts(run_card, &call));
        // No floats at all, and floats of no array.
        call.count = 0;
        CHECK(!check_aborts(run_card, &call));
        for (size_t i = 0; i < arrays[function]; i++) {
            // One float more than the array has room for, an array one
            // byte short, and one that is not at a multiple of four.
            call = good;
            call.arrays[i].bytes = BYTES + 3;
            CHECK(!check_aborts(run_card, &call));
            call.count = FLOATS + 1;
            CHECK(check_aborts(run_card, &call));
            call = good;
            call.arrays[i].bytes = BYTES - 1;
            CHECK(check_aborts(run_card, &call));
            for (uint64_t off = 1; off < 4; off++) {
                call = good;
                call.arrays[i].address += off;
                CHECK(check_aborts(run_card, &call));
            }
            for (size_t j = 0; j < arrays[function]; j++) {
                // Two arrays that are one, that overlap by a float at
                // either end, and that lie against each other.
                const bool either = i < written[function] || j < written[function];
                const bool both = i < written[function] && j < written[function];

                if (i == j) {
                    continue;
                }
                call = good;
                call.arrays[i].address = good.arrays[j].address;
                CHECK(check_aborts(run_card, &call) == (function == 3 || both));
                call.arrays[i].address = good.arrays[j].address + BYTES - 4;
                CHECK(check_aborts(run_card, &call) == either);
                call.arrays[i].address = good.arrays[j].address - BYTES + 4;
                CHECK(check_aborts(run_card, &call) == either);
                call.arrays[i].address = good.arrays[j].address + BYTES;
                CHECK(!check_aborts(run_card, &call));
                call.arrays[i].address = good.arrays[j].address - BYTES;
                CHECK(!check_aborts(run_card, &call));
            }
        }
        // As many floats as the most blocks of a run have threads, and one
        // more.
        call = good;
        for (size_t i = 0; i < arrays[function]; i++) {
            call.arrays[i] = (struct card_memory){UINT64_C(1) << (42 + i), UINT64_C(1) << 41};
        }
        call.count = (size_t)CARD_BLOCKS * 128;
        CHECK(!check_aborts(run_card, &call));
        call.count += 1;
        CHECK(check_aborts(run_card, &call));
    }
    for (size_t i = 0; i < COUNT(floors); i++) {
        struct card_call call = {.function = 3, .count = FLOATS, .floor = floors[i][0]};

        for (size_t a = 0; a < 4; a++) {
            call.arrays[a] = (struct card_memory){4096 + 1000 * a, BYTES};
        }
        CHECK(check_aborts(run_card, &call) == (floors[i][1] != 0));
    }
}

// The calls for rows that are refused, made as those above. The arrays of
// a norm are the normed floats, the floats and the scales; those of its
// way back are what comes back, the normed floats, the gradients and the
// scales. A turn, the shares and their way back have theirs in the order
// in which each function takes them.
struct card_rows_call {
    int function;
    struct card_memory arrays[4];
    size_t rows;
    size_t length;
    size_t period;
    int power;
};

static void run_card_rows(void *argument)
{
    const struct card_rows_call *const call = argument;
    const struct card_memory *const of = call->arrays;
    struct card card = {.kind = CARD_PTX, .threads = CARD_THREADS, .failure = 1};
    bool started;

    if (call->function == 0) {
        started = float32_card_norm(&card, of[0], of[2], of[1], call->rows, call->length);
    } else if (call->function == 1) {
        started = float32_card_norm_back(&card, of[0], of[1], of[3], of[2], call->rows,
                                         call->length);
    } else if (call->function == 2) {
        started = float32_card_turn(&card, of[0], of[1], call->rows, call->length, 5,
                                    call->period, false);
    } else if (call->function == 3) {
        started = float32_card_softmax(&card, of[0], of[1], call->rows, call->length,
                                       call->power, true);
    } else {
        started = float32_card_softmax_back(&card, of[0], of[1], of[2], call->rows,
                                            call->length, call->power, true);
    }
    if (started) {
        abort();
    }
}

// A vector has one float at least and FLOAT32_LENGTH_MAX at most. An array
// has room for the floats of all vectors, at a multiple of four, and the
// scales for one of each. The array that is written overlaps one that is
// read wholly or not at all. The scales overlap nothing that is written,
// and where they are written themselves, nothing at all; a norm may be
// asked for none. A run has no more blocks than a card takes.
static void test_card_rows_refused(void)
{
    enum : size_t { ROWS = 5, LENGTH = 20, BYTES = ROWS * LENGTH * sizeof(float) };
    // The arrays of floats of each function, the first of which is the
    // one that is written, and the place of its scales after them.
    static const size_t arrays[2] = {2, 3};

    for (int function = 0; function < 2; function++) {
        const size_t of_scales = arrays[function];
        struct card_rows_call good = {.function = function, .rows = ROWS, .length = LENGTH};

        for (size_t i = 0; i < arrays[function]; i++) {
            good.arrays[i] = (struct card_memory){4096 + 1000 * i, BYTES};
        }
        good.arrays[of_scales] = (struct card_memory){8192, ROWS * sizeof(float)};
        struct card_rows_call call = good;

        CHECK(!check_aborts(run_card_rows, &call));
        call.rows = 0;
        CHECK(!check_aborts(run_card_rows, &call));
        // A vector of no floats, and of one more than the longest: the
        // arrays have room for either.
        call = good;
        call.rows = 1;
        for (size_t i = 0; i < arrays[function]; i++) {
            call.arrays[i] = (struct card_memory){UINT64_C(1) << (30 + i), UINT64_C(1) << 29};
        }
        call.length = 0;
        CHECK(check_aborts(run_card_rows, &call));
        call.length = 1;
        CHECK(!check_aborts(run_card_rows, &call));
        call.length = FLOAT32_LENGTH_MAX;
        CHECK(!check_aborts(run_card_rows, &call));
        call.length = FLOAT32_LENGTH_MAX + 1;
        CHECK(check_aborts(run_card_rows, &call));
        for (size_t i = 0; i < arrays[function]; i++) {
            // One vector more than the array has room for, an array one
            // byte short, and one that is not at a multiple of four.
            call = good;
            call.arrays[i].bytes = BYTES + LENGTH * sizeof(float) - 1;
            CHECK(!check_aborts(run_card_rows, &call));
            call.rows = ROWS + 1;
            call.arrays[of_scales].bytes += sizeof(float);
            for (size_t j = 0; j < arrays[function]; j++) {
                call.arrays[j].bytes = j == i ? call.arrays[j].bytes
                                              : BYTES + LENGTH * sizeof(float);
            }
            CHECK(check_aborts(run_card_rows, &call));
            call = good;
            call.arrays[i].bytes = BYTES - 1;
            CHECK(check_aborts(run_card_rows, &call));
            for (uint64_t off = 1; off < 4; off++) {
                call = good;
                call.arrays[i].address += off;
                CHECK(check_aborts(run_card_rows, &call));
            }
            for (size_t j = 0; j < arrays[function]; j++) {
                // Two arrays that are one, that overlap by a float at
                // either end, and that lie against each other.
                const bool written = i == 0 || j == 0;

                if (i == j) {
                    continue;
                }
                call = good;
                call.arrays[i].address = good.arrays[j].address;
                CHECK(!check_aborts(run_card_rows, &call));
                call.arrays[i].address = good.arrays[j].address + BYTES - 4;
                CHECK(check_aborts(run_card_rows, &call) == written);
                call.arrays[i].address = good.arrays[j].address - BYTES + 4;
                CHECK(check_aborts(run_card_rows, &call) == written);
                call.arrays[i].address = good.arrays[j].address + BYTES;
                CHECK(!check_aborts(run_card_rows, &call));
                call.arrays[i].address = good.arrays[j].address - BYTES;
                CHECK(!check_aborts(run_card_rows, &call));
            }
            // The scales by a float within the array at either end, and
            // against it.
            const bool apart = function == 0 || i == 0;

            call = good;
            call.arrays[of_scales].address = good.arrays[i].address + BYTES - 4;
            CHECK(check_aborts(run_card_rows, &call) == apart);
            call.arrays[of_scales].address = good.arrays[i].address - ROWS * sizeof(float) + 4;
            CHECK(check_aborts(run_card_rows, &call) == apart);
            call.arrays[of_scales].address = good.arrays[i].address + BYTES;
            CHECK(!check_aborts(run_card_rows, &call));
            call.arrays[of_scales].address = good.arrays[i].address - ROWS * sizeof(float);
            CHECK(!check_aborts(run_card_rows, &call));
        }
        // Scales for one vector less, a byte short, and not at a multiple
        // of four; and none at all, which a norm takes.
        call = good;
        call.arrays[of_scales].bytes = ROWS * sizeof(float) + 3;
        CHECK(!check_aborts(run_card_rows, &call));
        call.arrays[of_scales].bytes = ROWS * sizeof(float) - 1;
        CHECK(check_aborts(run_card_rows, &call));
        for (uint64_t off = 1; off < 4; off++) {
            call = good;
            call.arrays[of_scales].address += off;
            CHECK(check_aborts(run_card_rows, &call));
        }
        call = good;
        call.arrays[of_scales] = (struct card_memory){good.arrays[0].address + 1, 0};
        CHECK(check_aborts(run_card_rows, &call) == (function == 1));
        // As many vectors as the most blocks of a run have threads for,
        // and one more.
        call = good;
        for (size_t i = 0; i <= arrays[function]; i++) {
            call.arrays[i] = (struct card_memory){UINT64_C(1) << (48 + i), UINT64_C(1) << 47};
        }
        call.rows = (size_t)CARD_BLOCKS * 16;
        CHECK(!check_aborts(run_card_rows, &call));
        call.rows += 1;
        CHECK(check_aborts(run_card_rows, &call));
    }
}

// The calls for a turn, for shares and for their way back that are
// refused. A vector that is turned is whole heads, at places with a
// period; a row has one score at least and FLOAT32_ROW_MAX at most, taken
// times a power of two from -64 to 64. An array has room for the floats of
// all rows, at a multiple of four, and the array that is written overlaps
// one that is read wholly or not at all. A run has no more blocks than a
// card takes.
static void test_card_shares_refused(void)
{
    enum : size_t { ROWS = 5, LENGTH = 64, BYTES = ROWS * LENGTH * sizeof(float) };
    // The arrays of each function, the first of which is the one that is
    // written.
    static const size_t arrays[3] = {2, 2, 3};
    static const size_t lengths[] = {1, 63, 64, 65, 127, 128, 129, 191, 192, 65536, 65537};

    for (int function = 2; function < 5; function++) {
        const size_t count = arrays[function - 2];
        struct card_rows_call good = {.function = function, .rows = ROWS, .length = LENGTH,
                                      .period = 3};

        for (size_t i = 0; i < count; i++) {
            good.arrays[i] = (struct card_memory){4096 + 4000 * i, BYTES};
        }
        struct card_rows_call call = good;

        CHECK(!check_aborts(run_card_rows, &call));
        call.rows = 0;
        CHECK(!check_aborts(run_card_rows, &call));
        call = good;
        call.rows = 1;
        for (size_t i = 0; i < count; i++) {
            call.arrays[i] = (struct card_memory){UINT64_C(1) << (30 + i), UINT64_C(1) << 29};
        }
        if (function == 2) {
            // Vectors that are not whole heads; vectors of no floats, which
            // are nothing to turn; and places of no period, also for
            // those.
            for (size_t i = 0; i < COUNT(lengths); i++) {
                call.length = lengths[i];
                CHECK(check_aborts(run_card_rows, &call) == (lengths[i] % FLOAT32_HEAD != 0));
            }
            call.length = 0;
            CHECK(!check_aborts(run_card_rows, &call));
            call.period = 0;
            CHECK(check_aborts(run_card_rows, &call));
            call.length = LENGTH;
            CHECK(check_aborts(run_card_rows, &call));
            call.period = 1;
            CHECK(!check_aborts(run_card_rows, &call));
        } else {
            // A row of no score, one longer than the longest, and a power
            // of two beyond the two ends: the arrays have room for any.
            call.length = 0;
            CHECK(check_aborts(run_card_rows, &call));
            call.length = 1;
            CHECK(!check_aborts(run_card_rows, &call));
            call.length = FLOAT32_ROW_MAX;
            CHECK(!check_aborts(run_card_rows, &call));
            call.length = FLOAT32_ROW_MAX + 1;
            CHECK(check_aborts(run_card_rows, &call));
            call.length = LENGTH;
            call.power = 64;
            CHECK(!check_aborts(run_card_rows, &call));
            call.power = 65;
            CHECK(check_aborts(run_card_rows, &call));
            call.power = -64;
            CHECK(!check_aborts(run_card_rows, &call));
            call.power = -65;
            CHECK(check_aborts(run_card_rows, &call));
        }
        for (size_t i = 0; i < count; i++) {
            // One row more than the array has room for, an array one byte
            // short, and one that is not at a multiple of four.
            call = good;
            call.arrays[i].bytes = BYTES + LENGTH * sizeof(float) - 1;
            CHECK(!check_aborts(run_card_rows, &call));
            call.rows = ROWS + 1;
            for (size_t j = 0; j < count; j++) {
                call.arrays[j].bytes = j == i ? call.arrays[j].bytes
                                              : BYTES + LENGTH * sizeof(float);
            }
            CHECK(check_aborts(run_card_rows, &call));
            call = good;
            call.arrays[i].bytes = BYTES - 1;
            CHECK(check_aborts(run_card_rows, &call));
            for (uint64_t off = 1; off < 4; off++) {
                call = good;
                call.arrays[i].address += off;
                CHECK(check_aborts(run_card_rows, &call));
            }
            for (size_t j = 0; j < count; j++) {
                // Two arrays that are one, that overlap by a float at
                // either end, and that lie against each other.
                const bool written = i == 0 || j == 0;

                if (i == j) {
                    continue;
                }
                call = good;
                call.arrays[i].address = good.arrays[j].address;
                CHECK(!check_aborts(run_card_rows, &call));
                call.arrays[i].address = good.arrays[j].address + BYTES - 4;
                CHECK(check_aborts(run_card_rows, &call) == written);
                call.arrays[i].address = good.arrays[j].address - BYTES + 4;
                CHECK(check_aborts(run_card_rows, &call) == written);
                call.arrays[i].address = good.arrays[j].address + BYTES;
                CHECK(!check_aborts(run_card_rows, &call));
                call.arrays[i].address = good.arrays[j].address - BYTES;
                CHECK(!check_aborts(run_card_rows, &call));
            }
        }
        // As many rows as the most blocks of a run have threads for, and
        // one more: a block has four vectors of a head for a turn, and 16
        // rows of as many scores.
        call = good;
        for (size_t i = 0; i < count; i++) {
            call.arrays[i] = (struct card_memory){UINT64_C(1) << (48 + i), UINT64_C(1) << 47};
        }
        call.rows = (size_t)CARD_BLOCKS * (function == 2 ? 4 : 16);
        CHECK(!check_aborts(run_card_rows, &call));
        call.rows += 1;
        CHECK(check_aborts(run_card_rows, &call));
    }
}

// The calls for a number added to one float of every row, and for sums of
// rows, made as those above: the floats, where the float of a row stands
// or the rows in their order, where those of a sum begin, and the rows
// that are added.
struct card_places_call {
    int function;
    struct card_memory arrays[4];
    size_t rows;
    size_t length;
    size_t added;
};

static void run_card_places(void *argument)
{
    const struct card_places_call *const call = argument;
    const struct card_memory *const of = call->arrays;
    struct card card = {.kind = CARD_PTX, .threads = CARD_THREADS, .failure = 1};
    bool started;

    if (call->function == 0) {
        started = float32_card_add_at(&card, of[0], of[1], call->rows, call->length, 1);
    } else {
        started = float32_card_add_rows(&card, of[0], of[1], of[2], of[3], call->rows,
                                        call->length, call->added);
    }
    if (started) {
        abort();
    }
}

// A row has a float at least. Every array has room for what it holds, at
// a multiple of four: the floats of all rows, a place for every row, the
// rows that are added and a number for each, and a start for every sum
// with one more. What is written overlaps nothing that is read with it.
static void test_card_places_refused(void)
{
    enum : size_t { ROWS = 5, LENGTH = 20, ADDED = 7 };
    // What each array of each function holds, in bytes.
    static const size_t bytes[2][4] = {
        {ROWS * LENGTH * 4, ROWS * 4, 0, 0},
        {ROWS * LENGTH * 4, ADDED * LENGTH * 4, ADDED * 4, (ROWS + 1) * 4},
    };
    static const size_t arrays[2] = {2, 4};

    for (int function = 0; function < 2; function++) {
        struct card_places_call good = {.function = function, .rows = ROWS, .length = LENGTH,
                                        .added = ADDED};

        for (size_t i = 0; i < arrays[function]; i++) {
            good.arrays[i] = (struct card_memory){4096 + 4000 * i, bytes[function][i]};
        }
        struct card_places_call call = good;

        CHECK(!check_aborts(run_card_places, &call));
        call.rows = 0;
        CHECK(!check_aborts(run_card_places, &call));
        call = good;
        call.length = 0;
        CHECK(check_aborts(run_card_places, &call));
        for (size_t i = 0; i < arrays[function]; i++) {
            // An array one byte short, and one that is not at a multiple
            // of four.
            call = good;
            call.arrays[i].bytes += 3;
            CHECK(!check_aborts(run_card_places, &call));
            call.arrays[i].bytes = bytes[function][i] - 1;
            CHECK(check_aborts(run_card_places, &call));
            for (uint64_t off = 1; off < 4; off++) {
                call = good;
                call.arrays[i].address += off;
                CHECK(check_aborts(run_card_places, &call));
            }
            // What is written by a number within another array at either
            // end, and against it.
            if (i == 0) {
                continue;
            }
            call = good;
            call.arrays[i].address = good.arrays[0].address + bytes[function][0] - 4;
            CHECK(check_aborts(run_card_places, &call));
            call.arrays[i].address = good.arrays[0].address - bytes[function][i] + 4;
            CHECK(check_aborts(run_card_places, &call));
            call.arrays[i].address = good.arrays[0].address + bytes[function][0];
            CHECK(!check_aborts(run_card_places, &call));
            call.arrays[i].address = good.arrays[0].address - bytes[function][i];
            CHECK(!check_aborts(run_card_places, &call));
        }
    }
    // One row more than its places, or than the starts of the sums; one
    // more row that is added than the rows or than their numbers.
    struct card_places_call call = {.function = 0, .rows = ROWS + 1, .length = LENGTH};

    call.arrays[0] = (struct card_memory){4096, (ROWS + 1) * LENGTH * 4};
    call.arrays[1] = (struct card_memory){16384, ROWS * 4};
    CHECK(check_aborts(run_card_places, &call));
    call.arrays[1].bytes += 4;
    CHECK(!check_aborts(run_card_places, &call));
    call = (struct card_places_call){.function = 1, .rows = ROWS + 1, .length = LENGTH,
                                     .added = ADDED};
    call.arrays[0] = (struct card_memory){4096, (ROWS + 1) * LENGTH * 4};
    call.arrays[1] = (struct card_memory){16384, ADDED * LENGTH * 4};
    call.arrays[2] = (struct card_memory){32768, ADDED * 4};
    call.arrays[3] = (struct card_memory){65536, (ROWS + 1) * 4};
    CHECK(check_aborts(run_card_places, &call));
    call.arrays[3].bytes += 4;
    CHECK(!check_aborts(run_card_places, &call));
    call.added = ADDED + 1;
    CHECK(check_aborts(run_card_places, &call));
    call.arrays[1].bytes += LENGTH * 4;
    CHECK(check_aborts(run_card_places, &call));
    call.arrays[2].bytes += 4;
    CHECK(!check_aborts(run_card_places, &call));
}

static void test_cards(void)
{
    const size_t count = check_cards();

    test_card_refused();
    test_card_rows_refused();
    test_card_shares_refused();
    test_card_places_refused();
    if (count == 0) {
        printf("skip float32 on a card: there is none to test with\n");
    }
    for (size_t index = 0; index < count; index++) {
        struct card card;

        // Whether a card is to open is for the tests of the cards to say.
        if (!card_open(&card, index)) {
            printf("skip float32 on card %zu: its driver does not give it out\n", index);
            continue;
        }
        test_card_made(&card);
        test_card_floats(&card);
        test_card_stepped(&card);
        test_card_normed(&card);
        test_card_turned(&card);
        test_card_shared(&card);
        test_card_added_at(&card);
        test_card_rows_added(&card);
        test_card_longest(&card);
        test_card_far(&card);
        if (check_card_here(&card)) {
            test_card_fenced(&card);
        }
        CHECK(card.failure == 0);
        card_close(&card);
    }
}

void test_float32(void)
{
    test_made();
    test_swept();
    test_drawn();
    test_normed();
    test_norm_kinds();
    test_turned();
    test_turn_kinds();
    test_shared();
    test_share_kinds();
    test_normed_back();
    test_norm_back_kinds();
    test_shared_back();
    test_share_back_kinds();
    test_stepped();
    test_step_kinds();
    test_longest();
#if defined(__x86_64__)
    test_settings();
#endif
    test_refused();
    test_empty();
    test_fenced();
#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)
    test_stack();
#endif
    test_cards();
}
