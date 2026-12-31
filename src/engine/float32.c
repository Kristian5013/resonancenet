// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/float32_backend.h"

#include <assert.h>
#include <stdbit.h>
#include <string.h>

// The portable code, which is the definition of every result. All of it is
// integer arithmetic: a float is taken apart into its bits and put together
// from them, and no operation on floats is left to the processor.

// A float as float32.h takes it: its mantissa with the highest of its 24
// bits set, or zero for a zero, and its exponent field. The float is
// mantissa * 2^(field - 150).
struct float32_parts {
    uint32_t mantissa;
    int field;
    bool negative;
};

static inline struct float32_parts float32_take(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof bits);
    const int field = (int)(bits >> 23 & 255);

    if (field == 0) {
        return (struct float32_parts){0, 0, false};
    }
    // What is not finite counts as the largest float.
    if (field == 255) {
        return (struct float32_parts){0xffffff, 254, bits >> 31 != 0};
    }
    return (struct float32_parts){(bits & 0x7fffff) | 0x800000, field, bits >> 31 != 0};
}

// The float nearest to magnitude * 2^(field - 150), with a sign.
static inline float float32_make(bool negative, uint64_t magnitude, int field)
{
    uint32_t bits = 0;
    float value;

    if (magnitude != 0) {
        // The place of the highest bit. With that bit moved to the top of
        // the 64, the mantissa is the upper 24 bits and the 40 below them
        // are what is dropped: up by one from more than half of the last
        // place, and from half of it to an even mantissa.
        const int top = (int)stdc_bit_width(magnitude) - 1;
        const uint64_t aligned = magnitude << (63 - top);
        const uint64_t dropped = aligned & ((UINT64_C(1) << 40) - 1);
        uint32_t mantissa = (uint32_t)(aligned >> 40);

        mantissa += dropped + mantissa % 2 > UINT64_C(1) << 39 ? 1 : 0;
        // A mantissa of ones that went up is 2^24: the least mantissa of
        // the next exponent, and its bits below the highest are the same
        // zeros.
        const int made = field + top - 23 + (int)(mantissa >> 24);

        if (made > 254) {
            bits = 0x7f7fffff;
        } else if (made >= 1) {
            bits = (uint32_t)made << 23 | (mantissa & 0x7fffff);
        }
        // What is below the smallest such float is zero, without a sign.
        if (bits != 0 && negative) {
            bits |= UINT32_C(1) << 31;
        }
    }
    memcpy(&value, &bits, sizeof value);
    return value;
}

// The float of a whole number with a sign, times 2^(field - 150).
static inline float float32_make_signed(int64_t number, int field)
{
    const bool negative = number < 0;

    return float32_make(negative, negative ? 0 - (uint64_t)number : (uint64_t)number, field);
}

// The float nearest to the sum of two floats.
static inline float float32_sum(struct float32_parts large, struct float32_parts small)
{
    if (small.field > large.field) {
        const struct float32_parts other = large;

        large = small;
        small = other;
    }
    // A float more than 25 exponents below another is less than a quarter
    // of its last place, and changes nothing in it. Else both are whole
    // numbers of the last place of the smaller, each with its sign, the
    // larger one of 49 bits at most. A zero, whose field is zero, adds
    // nothing either way.
    const int apart = large.field - small.field;

    if (apart > 25) {
        return float32_make(large.negative, large.mantissa, large.field);
    }
    const int64_t high = (int64_t)large.mantissa << apart;
    const int64_t low = small.mantissa;

    return float32_make_signed((large.negative ? -high : high) + (small.negative ? -low : low),
                               small.field);
}

void float32_add(float *sums, const float *a, const float *b, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        sums[i] = float32_sum(float32_take(a[i]), float32_take(b[i]));
    }
}

void float32_square(float *squares, const float *values, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        const struct float32_parts parts = float32_take(values[i]);
        const uint64_t mantissa = parts.negative ? 0 : parts.mantissa;

        squares[i] = float32_make(false, mantissa * mantissa, 2 * parts.field - 150);
    }
}

// The whole part of the square root of a number.
static inline uint32_t float32_root(uint64_t number)
{
    uint32_t root = 0;

    // From the highest bit down, each bit that leaves the square within
    // the number.
    for (uint32_t bit = UINT32_C(1) << 31; bit != 0; bit >>= 1) {
        const uint64_t with = root | bit;

        if (with * with <= number) {
            root |= bit;
        }
    }
    return root;
}

void float32_norm(float *normed, float *scales, const float *values, size_t rows, size_t length)
{
    assert(length >= 1 && length <= FLOAT32_LENGTH_MAX);
    for (size_t row = 0; row < rows; row++) {
        const float *const in = values + row * length;
        float *const out = normed + row * length;
        uint64_t total = 0;
        int top = 0;

        for (size_t i = 0; i < length; i++) {
            const int field = float32_take(in[i]).field;

            top = field > top ? field : top;
        }
        // The squares of mantissas are below 2^48, and there are 2^16 of
        // them at most: their sum has room in 64 bits. A square that is
        // shifted down by 48 bits or more is zero.
        for (size_t i = 0; i < length; i++) {
            const struct float32_parts parts = float32_take(in[i]);
            const int down = top - parts.field;
            const uint64_t square = (uint64_t)parts.mantissa * parts.mantissa;

            total += down < 24 ? square >> (2 * down) : 0;
        }
        // A vector of zeros: its root is zero, and nothing is divided.
        if (total == 0) {
            for (size_t i = 0; i < length; i++) {
                out[i] = 0;
            }
            if (scales != nullptr) {
                scales[row] = 0;
            }
            continue;
        }
        const int total_bits = (int)stdc_bit_width(total);
        const int length_bits = (int)stdc_bit_width(length);
        const uint64_t quotient = ((uint64_t)length << (63 - length_bits)) /
                                  (total >> (total_bits - 32));
        const int k = length_bits - total_bits - 31;
        const int odd = k & 1;
        const uint32_t r = float32_root(quotient << (32 - odd));
        const int h = (k - 32 + odd) / 2;

        // The root mean square is the root of S over the length, in the
        // unit of the mantissa of the largest float.
        for (size_t i = 0; i < length; i++) {
            const struct float32_parts parts = float32_take(in[i]);

            out[i] = float32_make(parts.negative, (uint64_t)parts.mantissa * r,
                                  h + parts.field - top + 150);
        }
        if (scales != nullptr) {
            scales[row] = float32_make(false, r, h - top + 300);
        }
    }
}

// The cosine and the sine of an angle, each a magnitude in units of 2^-32,
// which is 2^32 at most, and a sign.
struct float32_angle {
    uint64_t cosine;
    uint64_t sine;
    bool cosine_negative;
    bool sine_negative;
};

// Those of an angle that is given as a part of a turn in units of 2^-64.
static inline struct float32_angle float32_angle(uint64_t phase)
{
    const uint64_t u = phase >> 32;
    const unsigned eighth = (unsigned)(u >> 29);
    // How far into its eighth the angle lies, in units of 2^-31 of the
    // eighth, which leaves room for the square of one; from the other end
    // of it in every second eighth.
    const uint64_t into = (u & ((UINT64_C(1) << 29) - 1)) << 2;
    const uint64_t t = eighth % 2 != 0 ? (UINT64_C(1) << 31) - into : into;
    const uint64_t square = t * t >> 30;
    uint64_t sine = float32_sine[5];
    uint64_t cosine = float32_cosine[4];

    for (size_t term = 5; term-- > 0;) {
        sine = float32_sine[term] - (square * sine >> 32);
    }
    sine = t * sine >> 31;
    for (size_t term = 4; term-- > 0;) {
        cosine = float32_cosine[term] - (square * cosine >> 32);
    }
    cosine = (UINT64_C(1) << 32) - (square * cosine >> 32);
    // In the eighths around a quarter and around three quarters of a turn
    // the sine of the angle is the cosine of t eighths, and the other way
    // round.
    const bool across = eighth == 1 || eighth == 2 || eighth == 5 || eighth == 6;

    return (struct float32_angle){
        .cosine = across ? sine : cosine,
        .sine = across ? cosine : sine,
        .cosine_negative = eighth >= 2 && eighth <= 5,
        .sine_negative = eighth >= 4,
    };
}

// One of the two products that an output of a turn is made of: a mantissa
// times a cosine or a sine, brought to the exponent `top` of the pair, with
// its sign.
static inline int64_t float32_times(struct float32_parts parts, uint64_t factor, bool negative,
                                    int top)
{
    const int down = top - parts.field;
    const uint64_t product = down < 64 ? parts.mantissa * factor >> down : 0;

    return parts.negative != negative ? -(int64_t)product : (int64_t)product;
}

void float32_turn(float *turned, const float *values, size_t rows, size_t length, uint64_t first,
                  size_t period, bool back)
{
    assert(length % FLOAT32_HEAD == 0 && period != 0);
    for (size_t row = 0; row < rows; row++) {
        const float *const in = values + row * length;
        float *const out = turned + row * length;
        const uint64_t place = first + row % period;
        struct float32_angle angles[FLOAT32_HEAD / 2];

        // The angles of a place are those of every head.
        for (size_t pair = 0; pair < FLOAT32_HEAD / 2; pair++) {
            angles[pair] = float32_angle(place * float32_turns[pair]);
            angles[pair].sine_negative ^= back;
        }
        for (size_t at = 0; at < length; at += 2) {
            const struct float32_angle *const angle = &angles[at / 2 % (FLOAT32_HEAD / 2)];
            const struct float32_parts a = float32_take(in[at]);
            const struct float32_parts b = float32_take(in[at + 1]);
            const int top = a.field > b.field ? a.field : b.field;
            const int64_t a_cosine = float32_times(a, angle->cosine, angle->cosine_negative, top);
            const int64_t a_sine = float32_times(a, angle->sine, angle->sine_negative, top);
            const int64_t b_cosine = float32_times(b, angle->cosine, angle->cosine_negative, top);
            const int64_t b_sine = float32_times(b, angle->sine, angle->sine_negative, top);

            // The products count in units of 2^-32 of the mantissas.
            out[at] = float32_make_signed(a_cosine - b_sine, top - 32);
            out[at + 1] = float32_make_signed(a_sine + b_cosine, top - 32);
        }
    }
}

// A float times 2^power in units of 2^-26, cut off toward zero, and no
// further from zero than 2^62 of them.
static inline int64_t float32_fixed(float value, int power)
{
    const struct float32_parts parts = float32_take(value);
    const int up = parts.field + power - 124;
    uint64_t magnitude = 0;

    // The mantissa at the top of 63 bits comes down to its place, and what
    // is below a unit falls off. A zero has the field zero, which with a
    // power of two of 64 at most is in neither of the two.
    if (up > 38) {
        magnitude = UINT64_C(1) << 62;
    } else if (up > -24) {
        magnitude = ((uint64_t)parts.mantissa << 39) >> (39 - up);
    }
    return parts.negative ? -(int64_t)magnitude : (int64_t)magnitude;
}

// e to the power of minus a number that is given in units of 2^-26, in
// units of 2^-32.
static inline uint64_t float32_power(uint64_t below)
{
    if (below >= FLOAT32_POWER_END) {
        return 0;
    }
    // The number times log2 e, in units of 2^-57: its whole part, the
    // eight bits below that, and 32 of the bits below those.
    const uint64_t product = below * FLOAT32_LOG2_E;
    const unsigned whole = (unsigned)(product >> 57);
    const uint64_t rest = product >> 17 & 0xffffffff;
    const uint64_t w = rest * FLOAT32_LN_2 >> 40;
    const uint64_t factor = (UINT64_C(1) << 32) - w + (w * w >> 33);
    const uint64_t part = float32_powers[product >> 49 & 255] * factor >> 31;

    // One at most, in 33 bits: nothing is left of it from there on.
    return whole < 33 ? part >> whole : 0;
}

// What a score lies below the largest of its row. The two are up to 2^63
// apart, which is more than a number with a sign holds.
static inline uint64_t float32_below(int64_t largest, int64_t score)
{
    return (uint64_t)largest - (uint64_t)score;
}

void float32_softmax(float *shares, const float *scores, size_t rows, size_t length, int power,
                     bool causal)
{
    assert(length >= 1 && length <= FLOAT32_ROW_MAX && power >= -64 && power <= 64);
    for (size_t row = 0; row < rows; row++) {
        const float *const in = scores + row * length;
        float *const out = shares + row * length;
        const size_t taken = causal ? row % length + 1 : length;
        int64_t largest = float32_fixed(in[0], power);
        uint64_t total = 0;

        for (size_t i = 1; i < taken; i++) {
            const int64_t score = float32_fixed(in[i], power);

            largest = score > largest ? score : largest;
        }
        // The power of the largest score is one, so the sum is one at
        // least, 2^32 of its units, and at most 2^24 times that.
        for (size_t i = 0; i < taken; i++) {
            total += float32_power(float32_below(largest, float32_fixed(in[i], power)));
        }
        // One over the sum: 2^62 over its upper 32 bits, which is 2^31 at
        // most, so that a power times it has room in 64 bits.
        const int total_bits = (int)stdc_bit_width(total);
        const uint64_t reciprocal = (UINT64_C(1) << 62) / (total >> (total_bits - 32));

        for (size_t i = 0; i < taken; i++) {
            const uint64_t share =
                float32_power(float32_below(largest, float32_fixed(in[i], power)));

            out[i] = float32_make(false, share * reciprocal, 120 - total_bits);
        }
        for (size_t i = taken; i < length; i++) {
            out[i] = 0;
        }
    }
}

// The way back.

// A float with the other sign.
static inline struct float32_parts float32_minus(struct float32_parts a)
{
    a.negative = !a.negative;
    return a;
}

// The float nearest to the product of two floats times 2^power.
static inline float float32_product(struct float32_parts a, struct float32_parts b, int power)
{
    return float32_make(a.negative != b.negative, (uint64_t)a.mantissa * b.mantissa,
                        a.field + b.field - 150 + power);
}

void float32_square_back(float *back, const float *values, const float *gradients, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        struct float32_parts value = float32_take(values[i]);

        // Nothing comes back to what was not above zero.
        value.mantissa = value.negative ? 0 : value.mantissa;
        back[i] = float32_product(value, float32_take(gradients[i]), 1);
    }
}

// The sum of the products of two rows of floats: a whole number with its
// sign, and its unit as the field that float32_make() takes.
struct float32_total {
    int64_t sum;
    int field;
};

static inline struct float32_total float32_products(const float *a, const float *b, size_t count)
{
    int64_t sum = 0;
    int top = 0;

    // The largest exponent of a product that is not zero, as the sum of
    // the fields of its two floats.
    for (size_t i = 0; i < count; i++) {
        const struct float32_parts left = float32_take(a[i]);
        const struct float32_parts right = float32_take(b[i]);

        if (left.field != 0 && right.field != 0 && left.field + right.field > top) {
            top = left.field + right.field;
        }
    }
    // The products of mantissas are below 2^48. Ten bits down they are
    // below 2^38, and the 2^24 of the longest row have room in 63 bits. A
    // product that is shifted down by 48 bits or more is zero.
    for (size_t i = 0; i < count; i++) {
        const struct float32_parts left = float32_take(a[i]);
        const struct float32_parts right = float32_take(b[i]);

        if (left.field != 0 && right.field != 0) {
            const uint64_t product = (uint64_t)left.mantissa * right.mantissa;
            const int down = top - left.field - right.field + 10;
            const int64_t term = down < 48 ? (int64_t)(product >> down) : 0;

            sum += left.negative != right.negative ? -term : term;
        }
    }
    return (struct float32_total){sum, top - 140};
}

// The float nearest to such a sum over a count, which is 2^16 at most.
static inline float float32_mean(struct float32_total total, size_t count)
{
    const bool negative = total.sum < 0;
    const uint64_t magnitude = negative ? 0 - (uint64_t)total.sum : (uint64_t)total.sum;

    if (magnitude == 0) {
        return 0;
    }
    // With its highest bit at the top of 64 bits the sum is divided to a
    // quotient of 48 bits at least. What the division leaves over is below
    // the last of them, and the rounding has to know of it only that it is
    // there: one more in a quotient that is even.
    const int up = (int)stdc_leading_zeros(magnitude);
    const uint64_t raised = magnitude << up;
    const uint64_t quotient = raised / count | (raised % count != 0 ? 1 : 0);

    return float32_make(negative, quotient, total.field - up);
}

void float32_norm_back(float *back, const float *normed, const float *scales,
                       const float *gradients, size_t rows, size_t length)
{
    assert(length >= 1 && length <= FLOAT32_LENGTH_MAX);
    for (size_t row = 0; row < rows; row++) {
        const float *const y = normed + row * length;
        const float *const g = gradients + row * length;
        float *const out = back + row * length;
        const struct float32_total total = float32_products(y, g, length);
        const struct float32_parts mean = float32_take(float32_mean(total, length));
        const struct float32_parts scale = float32_take(scales[row]);

        for (size_t i = 0; i < length; i++) {
            // What of the gradients lies along the vector changes nothing
            // in a vector that is divided by its length, and is taken off.
            const struct float32_parts along =
                float32_take(float32_product(float32_take(y[i]), mean, 0));
            const float across = float32_sum(float32_take(g[i]), float32_minus(along));

            out[i] = float32_product(float32_take(across), scale, 0);
        }
    }
}

void float32_softmax_back(float *back, const float *shares, const float *gradients, size_t rows,
                          size_t length, int power, bool causal)
{
    assert(length >= 1 && length <= FLOAT32_ROW_MAX && power >= -64 && power <= 64);
    for (size_t row = 0; row < rows; row++) {
        const float *const p = shares + row * length;
        const float *const g = gradients + row * length;
        float *const out = back + row * length;
        const size_t taken = causal ? row % length + 1 : length;
        const struct float32_total total = float32_products(p, g, taken);
        const struct float32_parts mean =
            float32_take(float32_make_signed(total.sum, total.field));

        // The shares come to one whatever the scores are, so what all the
        // gradients have alike changes nothing: their mean, weighed by the
        // shares, is taken off.
        for (size_t i = 0; i < taken; i++) {
            const float apart = float32_sum(float32_take(g[i]), float32_minus(mean));

            out[i] = float32_product(float32_take(p[i]), float32_take(apart), power);
        }
        for (size_t i = taken; i < length; i++) {
            out[i] = 0;
        }
    }
}

// The step.

// The float nearest to the quotient of two floats, the second of which is
// not zero.
static inline float float32_quotient(struct float32_parts a, struct float32_parts b)
{
    // The mantissa of the first with 39 zeros below it has 63 bits, and
    // its quotient by that of the second 39 at least. What the division
    // leaves over is below the last of them, and the rounding has to know
    // of it only that it is there.
    const uint64_t raised = (uint64_t)a.mantissa << 39;
    const uint64_t quotient = raised / b.mantissa | (raised % b.mantissa != 0 ? 1 : 0);

    return float32_make(a.negative != b.negative, quotient, a.field - b.field + 111);
}

// The float nearest to the square root of a float, which is zero for a
// float that is not above zero.
static inline float float32_root_of(struct float32_parts a)
{
    if (a.negative || a.mantissa == 0) {
        return 0;
    }
    // The exponent of a float is odd where its field is. One more zero
    // below the mantissa makes it even: so the mantissa with 38 or 39
    // zeros below it, of 62 or 63 bits, has half that exponent for its
    // root, which has 31 bits or 32. The rounding has to know of what the
    // whole root leaves over only that it is there, which the last bit
    // says. A root that leaves nothing has twelve bits at most, far above
    // that bit, and is the same float with it.
    const int odd = a.field & 1;
    const uint32_t root = float32_root((uint64_t)a.mantissa << (38 + odd));

    return float32_make(false, root | 1, (a.field - 188 - odd) / 2 + 150);
}

void float32_adam(float *weights, float *first, float *second, const float *gradients,
                  size_t count, float rate, float first_part, float second_part, float floor)
{
    const struct float32_parts least = float32_take(floor);

    assert(least.mantissa != 0 && !least.negative);
    for (size_t i = 0; i < count; i++) {
        const struct float32_parts g = float32_take(gradients[i]);
        const struct float32_parts mean = float32_take(first[i]);
        const struct float32_parts squares = float32_take(second[i]);

        // Each mean goes a part of the way to what the step brings.
        const float to_mean = float32_sum(g, float32_minus(mean));
        const float to_squares =
            float32_sum(float32_take(float32_product(g, g, 0)), float32_minus(squares));

        const float more = float32_product(float32_take(to_mean), float32_take(first_part), 0);
        const float more_squares =
            float32_product(float32_take(to_squares), float32_take(second_part), 0);

        first[i] = float32_sum(mean, float32_take(more));
        second[i] = float32_sum(squares, float32_take(more_squares));

        // The weight goes against the mean, by the rate for a mean as
        // large as the root of the mean of the squares.
        const float below = float32_sum(float32_take(float32_root_of(float32_take(second[i]))),
                                        least);
        const float way = float32_quotient(float32_take(first[i]), float32_take(below));
        const float change = float32_product(float32_take(way), float32_take(rate), 0);

        weights[i] = float32_sum(float32_take(weights[i]), float32_minus(float32_take(change)));
    }
}
