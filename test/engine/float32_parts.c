// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Tests of the parts of float32.c. Nothing outside that file can call
// them, yet each has cases that no result of a whole function shows by
// itself: a float is made right only if every bit that falls off is
// weighed right, and the root, the angle and the power each have ends that
// drawn vectors do not reach.
//
// So this file is float32.c with tests after it. The functions that
// float32.c offers are renamed here, to leave the names to the core that
// the other tests call.
//
// A part is tested against the model of float32_vectors.py, against the
// processor where it has an opinion, which is how it turns a whole number
// into a float and what the product of two floats is, and against what
// follows from the meaning of the part: a cosine and a sine whose squares
// come to one, a power of e that is the product of two others, a mean
// that no other float is nearer to.
//
// float32_card.c is here as well. What its functions ask of a card shows
// in no result either, and no card is needed to look at it: card_run() is
// a function of this file, which notes what it is asked. And the entries
// that the functions start are known by what each kind of card is given
// of them, which a machine without a card writes as any other does.
#define float32_add float32_parts_add
#define float32_square float32_parts_square
#define float32_norm float32_parts_norm
#define float32_turn float32_parts_turn
#define float32_softmax float32_parts_softmax
#define float32_square_back float32_parts_square_back
#define float32_norm_back float32_parts_norm_back
#define float32_softmax_back float32_parts_softmax_back
#define float32_adam float32_parts_adam
#define float32_card_add float32_parts_card_add
#define float32_card_square float32_parts_card_square
#define float32_card_square_back float32_parts_card_square_back
#define float32_card_adam float32_parts_card_adam
#define float32_card_norm float32_parts_card_norm
#define float32_card_norm_back float32_parts_card_norm_back
#define float32_card_turn float32_parts_card_turn
#define float32_card_softmax float32_parts_card_softmax
#define float32_card_softmax_back float32_parts_card_softmax_back
#define float32_card_add_at float32_parts_card_add_at
#define float32_card_add_rows float32_parts_card_add_rows
#define card_run float32_parts_card_run

#include "engine/float32.c"
#include "engine/float32_card.c"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "crypto/bytes.h"
#include "crypto/keccak.h"
#include "engine/cuda/ptx.h"
#include "engine/vulkan/spirv.h"
#include "test/check.h"
#include "test/engine/float32_vectors.h"
#include "test/suites.h"

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

// An integer wide enough for the square of one of 64 bits.
typedef unsigned _BitInt(128) wide;

enum : uint32_t {
    SIGN = 0x80000000,
    ONE = 0x3f800000,
    LARGEST = 0x7f7fffff,
    SMALLEST = 0x00800000,
};

enum : size_t {
    // The numbers that are drawn at a time, and the angles and the numbers
    // that a part is swept over.
    DRAWN = 4096,
    SWEPT = 65536,
};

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

// Numbers of 64 bits, the same in every run: a stream of SHAKE256 over a
// label and a byte.
static uint64_t numbers[DRAWN];

static void draw(uint8_t number)
{
    static const char label[] = "ResonanceNet float32 test numbers";
    static uint8_t bytes[8 * DRAWN];
    uint8_t input[sizeof label];

    memcpy(input, label, sizeof label - 1);
    input[sizeof label - 1] = number;
    shake256(bytes, sizeof bytes, input, sizeof input);
    for (size_t i = 0; i < DRAWN; i++) {
        numbers[i] = load64_le(bytes + 8 * i);
    }
}

// The tables and the two numbers are those that the model works out from
// what they stand for.
static void test_tables(void)
{
    static_assert(COUNT(float32_turns) == COUNT(float32_model_turns));
    static_assert(COUNT(float32_sine) == COUNT(float32_model_sine));
    static_assert(COUNT(float32_cosine) == COUNT(float32_model_cosine));
    static_assert(COUNT(float32_powers) == COUNT(float32_model_powers));
    static_assert(COUNT(float32_turns) == FLOAT32_HEAD / 2);
    CHECK(memcmp(float32_turns, float32_model_turns, sizeof float32_turns) == 0);
    CHECK(memcmp(float32_sine, float32_model_sine, sizeof float32_sine) == 0);
    CHECK(memcmp(float32_cosine, float32_model_cosine, sizeof float32_cosine) == 0);
    CHECK(memcmp(float32_powers, float32_model_powers, sizeof float32_powers) == 0);
    CHECK(FLOAT32_LOG2_E == float32_model_log2_e && FLOAT32_LN_2 == float32_model_ln_2);
    CHECK(FLOAT32_POWER_END == UINT64_C(64) << 26);
}

static bool took(uint32_t bits, uint32_t mantissa, int field, bool negative)
{
    const struct float32_parts parts = float32_take(float_of(bits));

    return parts.mantissa == mantissa && parts.field == field && parts.negative == negative;
}

// A float is taken apart as float32.h takes it.
static void test_take(void)
{
    // Zeros of either sign, and what counts as zero: no sign is left.
    CHECK(took(0, 0, 0, false) && took(SIGN, 0, 0, false));
    CHECK(took(0x00000001, 0, 0, false) && took(0x007fffff, 0, 0, false));
    CHECK(took(0x807fffff, 0, 0, false) && took(0x80400000, 0, 0, false));
    // What is not finite is the largest float of its sign.
    CHECK(took(0x7f800000, 0xffffff, 254, false) && took(0xff800000, 0xffffff, 254, true));
    CHECK(took(0x7fc00000, 0xffffff, 254, false) && took(0xffffffff, 0xffffff, 254, true));
    CHECK(took(0x7f800001, 0xffffff, 254, false));
    // Every other float has its mantissa with the highest bit set.
    CHECK(took(ONE, 0x800000, 127, false) && took(0xbf800001, 0x800001, 127, true));
    CHECK(took(SMALLEST, 0x800000, 1, false) && took(SMALLEST | SIGN, 0x800000, 1, true));
    CHECK(took(LARGEST, 0xffffff, 254, false) && took(0xff7ffffe, 0xfffffe, 254, true));
    CHECK(took(0x00ffffff, 0xffffff, 1, false) && took(0x7f000000, 0x800000, 254, false));
}

// The float that the processor turns a whole number into, to the nearest
// one as float32.h rounds.
static uint32_t processor_float(uint64_t number)
{
    volatile uint64_t from = number;
    volatile float value = (float)from;

    return bits_of(value);
}

// What float32_make() is to return for a magnitude and a field: the float
// of the magnitude, which stands for a field of 150, with the difference
// in its exponent.
static uint32_t made(bool negative, uint64_t magnitude, int field)
{
    const uint32_t bits = processor_float(magnitude);
    const int moved = (int)(bits >> 23) + field - 150;

    if (magnitude == 0 || moved < 1) {
        return 0;
    }
    if (moved > 254) {
        return LARGEST | (negative ? SIGN : 0);
    }
    return (uint32_t)moved << 23 | (bits & 0x7fffff) | (negative ? SIGN : 0);
}

static bool makes(bool negative, uint64_t magnitude, int field)
{
    return bits_of(float32_make(negative, magnitude, field)) == made(negative, magnitude, field);
}

static void test_make(void)
{
    bool right = true;

    // Cases by hand. On the middle between two floats the one with an even
    // mantissa: 2^24 + 1 comes down and 2^24 + 3 goes up.
    CHECK(bits_of(float32_make(false, 0x1000001, 150)) == 0x4b800000);
    CHECK(bits_of(float32_make(false, 0x1000002, 150)) == 0x4b800001);
    CHECK(bits_of(float32_make(false, 0x1000003, 150)) == 0x4b800002);
    CHECK(bits_of(float32_make(true, 0x1000003, 150)) == 0xcb800002);
    // A mantissa of ones that goes up is the next power of two.
    CHECK(bits_of(float32_make(false, 0x1ffffff, 150)) == 0x4c000000);
    CHECK(bits_of(float32_make(false, 0x1fffffe, 150)) == 0x4bffffff);
    // The smallest float with a whole mantissa, what comes up to it, and
    // what stays below it and is zero, without a sign.
    CHECK(bits_of(float32_make(false, 0x800000, 1)) == SMALLEST);
    CHECK(bits_of(float32_make(true, 0x1ffffff, -1)) == (SMALLEST | SIGN));
    CHECK(bits_of(float32_make(true, 0x1fffffe, -1)) == 0);
    CHECK(bits_of(float32_make(true, 0x7fffff, 1)) == 0);
    CHECK(bits_of(float32_make(false, 1, 0)) == 0 && bits_of(float32_make(true, 1, -1000)) == 0);
    // The largest float, and what is beyond it.
    CHECK(bits_of(float32_make(false, 0xffffff, 254)) == LARGEST);
    CHECK(bits_of(float32_make(true, 0x1fffffe, 253)) == (LARGEST | SIGN));
    CHECK(bits_of(float32_make(false, 0x1ffffff, 253)) == LARGEST);
    CHECK(bits_of(float32_make(true, 0x1000000, 254)) == (LARGEST | SIGN));
    CHECK(bits_of(float32_make(false, 1, 1000)) == LARGEST);
    CHECK(bits_of(float32_make(false, UINT64_MAX, 254)) == LARGEST);
    // Nothing has no sign, whatever the field.
    for (int field = -400; field <= 400; field += 50) {
        right &= bits_of(float32_make(true, 0, field)) == 0;
        right &= bits_of(float32_make(false, 0, field)) == 0;
    }
    CHECK(right);

    // Against the processor. Numbers of every width, with every pattern of
    // the bits that fall off around the middle: a mantissa that is even or
    // odd, then the bit of the half, then nothing, one bit at the low end
    // or all bits.
    for (int width = 1; width <= 64; width++) {
        const int below = width > 24 ? width - 24 : 0;

        for (uint64_t top = 0; top < 4; top++) {
            for (uint64_t half = 0; half < 2; half++) {
                for (unsigned rest = 0; rest < 3; rest++) {
                    const uint64_t highest = UINT64_C(1) << (width - 1);
                    uint64_t number = highest;

                    if (below >= 1) {
                        number |= (top & 1) << below;
                        number |= (top >> 1) * ((highest - 1) >> below << below);
                        number |= half << (below - 1);
                    }
                    if (below >= 2) {
                        const uint64_t all = (UINT64_C(1) << (below - 1)) - 1;

                        number |= rest == 0 ? 0 : rest == 1 ? 1 : all;
                    }
                    right &= makes(false, number, 150) && makes(true, number, 150);
                    // At both ends of the exponents.
                    for (int field = -70; field <= 300; field += 37) {
                        right &= makes(top % 2 != 0, number, field);
                    }
                    for (int field = 21 - width; field <= 27 - width; field++) {
                        right &= makes(false, number, field);
                    }
                    for (int field = 275 - width; field <= 281 - width; field++) {
                        right &= makes(true, number, field);
                    }
                }
            }
        }
    }
    CHECK(right);
    draw(1);
    for (size_t i = 0; i < DRAWN; i++) {
        const uint64_t number = numbers[i] >> (numbers[(i + 1) % DRAWN] & 63);
        const int field = (int)(numbers[(i + 2) % DRAWN] % 500) - 100;

        right &= makes(false, number, 150) && makes(i % 2 != 0, number, field);
    }
    CHECK(right);

    // A number with a sign.
    CHECK(bits_of(float32_make_signed(-5, 150)) == 0xc0a00000);
    CHECK(bits_of(float32_make_signed(5, 150)) == 0x40a00000);
    CHECK(bits_of(float32_make_signed(0, 150)) == 0);
    CHECK(bits_of(float32_make_signed(INT64_MIN, 150)) == 0xdf000000);
    CHECK(bits_of(float32_make_signed(INT64_MAX, 150)) == 0x5f000000);
    CHECK(bits_of(float32_make_signed(-1, 127)) == 0xb4000000);
}

// Whether a number is the whole part of the square root of another.
static bool is_root(uint32_t root, uint64_t number)
{
    return (wide)root * root <= number && ((wide)root + 1) * ((wide)root + 1) > number;
}

static void test_root(void)
{
    bool right = true;

    for (uint64_t number = 0; number < 5000; number++) {
        right &= is_root(float32_root(number), number);
    }
    // Around the squares of numbers of every width, of the largest one too.
    for (int width = 1; width <= 32; width++) {
        for (uint64_t more = 0; more < 2; more++) {
            const uint64_t low = UINT64_C(1) << (width - 1);
            const uint64_t ends[2] = {low + more * (low / 3), 2 * low - 1 - more};

            for (size_t end = 0; end < 2; end++) {
                const uint64_t root = ends[end];

                if (root == 0) {
                    continue;
                }
                right &= float32_root(root * root) == root;
                right &= float32_root(root * root + 1) == root;
                right &= float32_root(root * root - 1) == root - 1;
                right &= float32_root(root * root + 2 * root) == root;
            }
        }
    }
    CHECK(right);
    CHECK(float32_root(0) == 0 && float32_root(1) == 1 && float32_root(3) == 1);
    CHECK(float32_root(UINT64_MAX) == UINT32_MAX);
    CHECK(float32_root(UINT64_C(0xfffffffe00000001)) == UINT32_MAX);
    CHECK(float32_root(UINT64_C(0xfffffffe00000000)) == UINT32_MAX - 1);
    CHECK(float32_root(UINT64_C(1) << 63) == 0xb504f333);
    draw(2);
    for (size_t i = 0; i < DRAWN; i++) {
        const uint64_t number = numbers[i] >> (numbers[(i + 1) % DRAWN] & 63);

        right &= is_root(float32_root(number), number);
    }
    CHECK(right);
}

// The digest that float32_vectors.h gives of what a part computes.
static void check_digest(struct keccak *sponge, const char *hex)
{
    uint8_t digest[32];
    uint8_t expected[32];

    keccak_squeeze(sponge, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, hex) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// A cosine or a sine with its sign, in units of 2^-32.
static int64_t signed_of(uint64_t magnitude, bool negative)
{
    return negative ? -(int64_t)magnitude : (int64_t)magnitude;
}

static void test_angle(void)
{
    const uint64_t quarter = UINT64_C(1) << 62;
    bool right = true;

    for (size_t i = 0; i < COUNT(float32_model_angles); i++) {
        const struct float32_model_angle *const model = &float32_model_angles[i];
        const struct float32_angle angle = float32_angle(model->phase);

        CHECK(angle.cosine == model->cosine && angle.sine == model->sine);
        CHECK(angle.cosine_negative == model->cosine_negative);
        CHECK(angle.sine_negative == model->sine_negative);
    }
    // Many angles, as float32_vectors.h describes them.
    struct keccak sponge;

    shake256_init(&sponge);
    for (uint64_t i = 0; i < SWEPT; i++) {
        const struct float32_angle angle = float32_angle(UINT64_C(0x9e3779b97f4a7c15) * i);
        uint8_t bytes[17];

        store64_le(bytes, angle.cosine);
        store64_le(bytes + 8, angle.sine);
        bytes[16] = (uint8_t)(angle.cosine_negative + 2 * angle.sine_negative);
        keccak_absorb(&sponge, bytes, sizeof bytes);
    }
    check_digest(&sponge, float32_model_swept_angles);

    // No turn, and the quarters of one: one and nothing.
    for (unsigned quarters = 0; quarters < 4; quarters++) {
        const struct float32_angle angle = float32_angle(quarters * quarter);
        const int64_t ones[4] = {INT64_C(1) << 32, 0, -(INT64_C(1) << 32), 0};

        CHECK(signed_of(angle.cosine, angle.cosine_negative) == ones[quarters]);
        CHECK(signed_of(angle.sine, angle.sine_negative) == ones[(quarters + 3) % 4]);
    }
    // What follows from the meaning, at drawn angles: neither is beyond
    // one, their squares come to one within 2^-29, a quarter of a turn on
    // the cosine is the sine below zero and the sine is the cosine, and
    // the angle the other way round has the same cosine and the sine below
    // zero. The angles are whole units of 2^-32 of a turn, of which the
    // other way round is one as well.
    draw(3);
    for (size_t i = 0; i < DRAWN; i++) {
        const uint64_t phase = numbers[i] >> 32 << 32;
        const struct float32_angle angle = float32_angle(phase);
        const struct float32_angle on = float32_angle(phase + quarter);
        const struct float32_angle back = float32_angle(0 - phase);
        const struct float32_angle with_rest = float32_angle(numbers[i]);
        const int64_t cosine = signed_of(angle.cosine, angle.cosine_negative);
        const int64_t sine = signed_of(angle.sine, angle.sine_negative);
        const wide squares = (wide)angle.cosine * angle.cosine + (wide)angle.sine * angle.sine;
        const wide one = (wide)1 << 64;
        const wide off = squares > one ? squares - one : one - squares;

        right &= angle.cosine <= UINT64_C(1) << 32 && angle.sine <= UINT64_C(1) << 32;
        right &= off <= (wide)1 << 35;
        right &= signed_of(on.cosine, on.cosine_negative) == -sine;
        right &= signed_of(on.sine, on.sine_negative) == cosine;
        // Not at the ends of an eighth, where one of the two series ends
        // and the other begins.
        if ((phase << 3) != 0) {
            right &= signed_of(back.cosine, back.cosine_negative) == cosine;
            right &= signed_of(back.sine, back.sine_negative) == -sine;
        }
        // What is below 2^-32 of a turn makes no difference.
        right &= signed_of(with_rest.cosine, with_rest.cosine_negative) == cosine;
        right &= signed_of(with_rest.sine, with_rest.sine_negative) == sine;
    }
    CHECK(right);
}

// One of the two products of a turn, with every bit that it has.
static void test_times(void)
{
    const struct float32_parts one = {0x800000, 100, false};
    const struct float32_parts all = {0xffffff, 100, true};
    const uint64_t whole = UINT64_C(1) << 32;
    bool right = true;

    CHECK(float32_times(one, whole, false, 100) == INT64_C(0x800000) << 32);
    CHECK(float32_times(one, whole, true, 100) == -(INT64_C(0x800000) << 32));
    CHECK(float32_times(all, whole, false, 100) == -(INT64_C(0xffffff) << 32));
    CHECK(float32_times(all, whole, true, 100) == INT64_C(0xffffff) << 32);
    CHECK(float32_times(all, 0, true, 100) == 0);
    // Shifted down to the exponent of the other float, by every number of
    // bits, and nothing from 56 on, which is all the bits of a product.
    for (int down = 0; down < 300; down++) {
        const wide product = (wide)0xffffff * 0xfffffffb;
        const int64_t cut = down < 56 ? (int64_t)(uint64_t)(product >> down) : 0;

        right &= float32_times(all, 0xfffffffb, false, 100 + down) == -cut;
        right &= float32_times(all, 0xfffffffb, true, 100 + down) == cut;
    }
    CHECK(right);
    // A zero, whose field is nothing, below a float of the largest
    // exponent.
    CHECK(float32_times((struct float32_parts){0, 0, false}, whole, true, 254) == 0);
}

// Two to a power, as a double.
static double two_to(int power)
{
    const uint64_t bits = (uint64_t)(1023 + power) << 52;
    double value;

    memcpy(&value, &bits, sizeof value);
    return value;
}

static void test_fixed(void)
{
    const int64_t unit = INT64_C(1) << 26;
    const int64_t most = INT64_C(1) << 62;
    bool right = true;

    CHECK(float32_fixed(1, 0) == unit && float32_fixed(-1, 0) == -unit);
    CHECK(float32_fixed(1.5f, 3) == 12 * unit && float32_fixed(-0.375f, -1) == -3 * unit / 16);
    CHECK(float32_fixed(0, 0) == 0 && float32_fixed(float_of(SIGN), 64) == 0);
    // What is below 2^-26 falls off, toward zero from either side.
    CHECK(float32_fixed(0x1p-26f, 0) == 1 && float32_fixed(-0x1p-26f, 0) == -1);
    CHECK(float32_fixed(0x1.8p-26f, 0) == 1 && float32_fixed(-0x1.8p-26f, 0) == -1);
    CHECK(float32_fixed(0x1.fffffep-27f, 0) == 0 && float32_fixed(-0x1.fffffep-27f, 0) == 0);
    CHECK(float32_fixed(0x1.fffffep-4f, 0) == (INT64_C(1) << 23) - 1);
    CHECK(float32_fixed(-0x1.fffffep-4f, 0) == 1 - (INT64_C(1) << 23));
    CHECK(float32_fixed(0x1.fffffep-3f, 0) == (INT64_C(1) << 24) - 1);
    // 2^36 and beyond is 2^36, of either sign, and so is what is not
    // finite; the float before 2^36 is itself.
    CHECK(float32_fixed(0x1p36f, 0) == most && float32_fixed(-0x1p36f, 0) == -most);
    CHECK(float32_fixed(0x1p37f, 0) == most && float32_fixed(-0x1p100f, 0) == -most);
    CHECK(float32_fixed(0x1.fffffep35f, 0) == most - (INT64_C(1) << 38));
    CHECK(float32_fixed(-0x1.fffffep35f, 0) == (INT64_C(1) << 38) - most);
    CHECK(float32_fixed(float_of(LARGEST), 0) == most);
    CHECK(float32_fixed(float_of(0x7f800000), -64) == most);
    CHECK(float32_fixed(float_of(0xff800000), -64) == -most);
    CHECK(float32_fixed(float_of(0xffc00000), 0) == -most);
    // What counts as zero is zero times every power of two.
    CHECK(float32_fixed(float_of(0x007fffff), 64) == 0);
    CHECK(float32_fixed(float_of(0x807fffff), 64) == 0);
    // The power of two at both ends.
    CHECK(float32_fixed(1, 64) == most && float32_fixed(1, 36) == most);
    CHECK(float32_fixed(1, 35) == most / 2 && float32_fixed(1, -26) == 1);
    CHECK(float32_fixed(1, -27) == 0 && float32_fixed(1, -64) == 0);
    CHECK(float32_fixed(0x1p-30f, 30) == unit && float32_fixed(0x1p-100f, 64) == 0);
    CHECK(float32_fixed(float_of(SMALLEST), 64) == 0 && float32_fixed(0x1p-90f, 64) == 1);

    // Against the processor: a float times a power of two is exact as a
    // double, and a double is cut off toward zero where it becomes a whole
    // number.
    draw(4);
    for (size_t i = 0; i < DRAWN; i++) {
        const uint32_t field = 64 + (uint32_t)(numbers[i] >> 32) % 128;
        const float value = float_of(((uint32_t)numbers[i] & 0x807fffff) | field << 23);
        const int power = (int)(numbers[i] >> 40 & 127) - 64;
        const double scaled = (double)value * two_to(power + 26);
        int64_t expected = most;

        if (scaled <= -0x1p62) {
            expected = -most;
        } else if (scaled < 0x1p62) {
            expected = (int64_t)scaled;
        }
        right &= float32_fixed(value, power) == expected;
    }
    CHECK(right);
}

static void test_power(void)
{
    const uint64_t one = UINT64_C(1) << 32;
    bool right = true;

    for (size_t i = 0; i < COUNT(float32_model_powers_of); i++) {
        CHECK(float32_power(float32_model_powers_of[i].below) ==
              float32_model_powers_of[i].power);
    }
    // Many numbers, as float32_vectors.h describes them.
    struct keccak sponge;

    shake256_init(&sponge);
    for (uint64_t i = 0; i < SWEPT; i++) {
        const uint64_t below = (UINT64_C(0xc2b2ae3d27d4eb4f) * i & 0xffffffff) >> (i % 12);
        uint8_t bytes[8];

        store64_le(bytes, float32_power(below));
        keccak_absorb(&sponge, bytes, sizeof bytes);
    }
    check_digest(&sponge, float32_model_swept_powers);

    // e to the power of nothing is one; from 64 on there is nothing left,
    // and before that from where the power is below 2^-32.
    CHECK(float32_power(0) == one && float32_power(1) < one);
    CHECK(float32_power(FLOAT32_POWER_END - 1) == 0 && float32_power(FLOAT32_POWER_END) == 0);
    CHECK(float32_power(FLOAT32_POWER_END + 1) == 0 && float32_power(UINT64_MAX) == 0);
    CHECK(float32_power(UINT64_C(1) << 63) == 0 && float32_power(UINT64_C(1) << 57) == 0);
    CHECK(float32_power(UINT64_C(23) << 26) == 0 && float32_power(UINT64_C(22) << 26) == 1);
    // One over e, 1580030168.7 units of 2^-32, and e to the power of minus
    // the natural logarithm of two, a half: 46516320 units of 2^-26 are
    // that logarithm and an eighth of a unit.
    CHECK(float32_power(UINT64_C(1) << 26) - 1580030153 <= 32);
    CHECK(float32_power(46516320) - (one / 2 - 20) <= 32);

    // No larger for a larger number, and the power of a sum is the product
    // of the powers, within what each is from the true one: 16 units.
    draw(5);
    for (size_t i = 0; i < DRAWN; i++) {
        const uint64_t a = numbers[i] % (UINT64_C(24) << 26) >> (numbers[i] >> 60);
        const uint64_t b = numbers[(i + 1) % DRAWN] % (UINT64_C(24) << 26) >> (i % 16);
        const uint64_t sum = float32_power(a + b);
        const uint64_t product = float32_power(a) * (float32_power(b) >> 1) >> 31;

        right &= float32_power(a + 1) <= float32_power(a);
        right &= float32_power(a + b) <= float32_power(a);
        right &= (sum > product ? sum - product : product - sum) <= 50;
    }
    CHECK(right);
}

static void test_below(void)
{
    const int64_t most = INT64_C(1) << 62;

    CHECK(float32_below(5, 5) == 0 && float32_below(0, -1) == 1 && float32_below(7, -9) == 16);
    CHECK(float32_below(most, -most) == UINT64_C(1) << 63);
    CHECK(float32_below(-most, -most) == 0 && float32_below(most, most - 1) == 1);
    CHECK(float32_below(most, 0) == (uint64_t)most && float32_below(0, -most) == (uint64_t)most);
}

// What float32.h takes a float as, as a double.
static double double_of(uint32_t bits)
{
    const uint32_t field = bits >> 23 & 255;

    if (field == 0) {
        return 0;
    }
    return (double)float_of(field == 255 ? (bits & SIGN) | LARGEST : bits);
}

// The float nearest to a double as float32.h has it. Between the two
// limits it is the float that the processor turns the double into, and a
// number comes up to the smallest float from half a last place below it.
static uint32_t nearest(double number)
{
    const double size = number < 0 ? -number : number;
    const uint32_t sign = number < 0 ? SIGN : 0;
    volatile double from = number;
    volatile float value;

    if (size >= double_of(LARGEST)) {
        return LARGEST | sign;
    }
    if (size < two_to(-126)) {
        return size >= two_to(-126) - two_to(-151) ? SMALLEST | sign : 0;
    }
    value = (float)from;
    return bits_of(value);
}

static uint32_t product_of(uint32_t a, uint32_t b, int power)
{
    return bits_of(float32_product(float32_take(float_of(a)), float32_take(float_of(b)), power));
}

// The product of two floats has 48 bits at most and is exact as a double,
// and so is that times a power of two.
static bool multiplies(uint32_t a, uint32_t b, int power)
{
    return product_of(a, b, power) == nearest(double_of(a) * double_of(b) * two_to(power));
}

static void test_product(void)
{
    bool right = true;

    // Cases by hand: products that are floats, one that is not, and two
    // on the middle between two floats, which go to the even mantissa.
    CHECK(product_of(ONE, ONE, 0) == ONE && product_of(0x40400000, 0x40a00000, 0) == 0x41700000);
    CHECK(product_of(0x3f800001, 0x3f800001, 0) == 0x3f800002);
    CHECK(product_of(0x3fc00000, 0x3f800001, 0) == 0x3fc00002);
    CHECK(product_of(0x3fc00000, 0x3f800003, 0) == 0x3fc00004);
    // The sign is that of the product, and nothing has none.
    CHECK(product_of(0xbfc00000, 0x3f800001, 0) == 0xbfc00002);
    CHECK(product_of(0x3fc00000, 0xbf800001, 0) == 0xbfc00002);
    CHECK(product_of(0xbfc00000, 0xbf800001, 0) == 0x3fc00002);
    CHECK(product_of(0, LARGEST | SIGN, 0) == 0 && product_of(ONE | SIGN, SIGN, 5) == 0);
    CHECK(product_of(ONE | SIGN, 0x007fffff, 0) == 0);
    // The power of two.
    CHECK(product_of(ONE, ONE, 1) == 0x40000000 && product_of(ONE, ONE, -1) == 0x3f000000);
    CHECK(product_of(0x40400000, 0x40a00000, 64) == 0x61700000);
    CHECK(product_of(0x40400000, 0x40a00000, -64) == 0x21700000);
    CHECK(product_of(0x3f7fffff, 0x3f7fffff, 64) == 0x5f7ffffe);
    // The largest float and what is beyond it.
    CHECK(product_of(0x5f7fffff, 0x5f800000, 0) == LARGEST);
    CHECK(product_of(0x5f7fffff, 0x5f7fffff, 0) == 0x7f7ffffe);
    CHECK(product_of(0x5f800000, 0x5f800000, 0) == LARGEST);
    CHECK(product_of(LARGEST, LARGEST | SIGN, 0) == (LARGEST | SIGN));
    CHECK(product_of(LARGEST, ONE, 1) == LARGEST && product_of(LARGEST, ONE, 0) == LARGEST);
    // The smallest float, and a product on the middle below it, which
    // comes up to it; one that is less is zero, without a sign.
    CHECK(product_of(SMALLEST, ONE, 0) == SMALLEST && product_of(SMALLEST, ONE, -1) == 0);
    CHECK(product_of(SMALLEST, SMALLEST, 64) == 0);
    CHECK(product_of(0x20118e00, 0x1fe12000, 0) == SMALLEST);
    CHECK(product_of(0xa0118e00, 0x1fe12000, 0) == (SMALLEST | SIGN));
    CHECK(product_of(0xa0118e00, 0x1fe11fff, 0) == 0);

    // Against the processor: drawn floats of every exponent and of
    // exponents near that of one, with every power of two.
    draw(6);
    for (size_t i = 0; i < DRAWN; i++) {
        const uint32_t a = (uint32_t)numbers[i];
        const uint32_t b = (uint32_t)(numbers[i] >> 32);
        const uint64_t other = numbers[(i + 1) % DRAWN];
        const int power = (int)(other % 129) - 64;
        const uint32_t near_a = (a & 0x807fffff) | (uint32_t)(96 + (other >> 8) % 64) << 23;
        const uint32_t near_b = (b & 0x807fffff) | (uint32_t)(96 + (other >> 16) % 64) << 23;

        right &= multiplies(a, b, 0) && multiplies(a, b, power);
        right &= multiplies(near_a, near_b, 0) && multiplies(near_a, near_b, power);
        right &= multiplies(near_a, near_b, 64) && multiplies(near_a, near_b, -64);
    }
    CHECK(right);
    // Around the two limits, where the exponents of the two floats and
    // the power of two come to that of the limit or to one next to it.
    for (size_t i = 0; i < DRAWN; i++) {
        const uint32_t a = (uint32_t)numbers[i];
        const uint32_t b = (uint32_t)(numbers[i] >> 32);
        const uint32_t field = 20 + (a >> 23 & 255) % 200;
        const uint32_t placed = (a & 0x807fffff) | field << 23;
        const int power = (int)((b >> 23 & 255) % 129) - 64;
        const int more = (int)(i % 3) - 1;
        const int low = 150 - (int)field - power + more;
        const int high = 404 - (int)field - power + more;

        if (low >= 1 && low <= 254) {
            right &= multiplies(placed, (b & 0x807fffff) | (uint32_t)low << 23, power);
        }
        if (high >= 1 && high <= 254) {
            right &= multiplies(placed, (b & 0x807fffff) | (uint32_t)high << 23, power);
        }
    }
    CHECK(right);
}

// Floats as float32_vectors.h describes them.
static uint8_t drawn_bytes[5 * FLOAT32_LENGTH_MAX];
static float drawn_rows[2][FLOAT32_LENGTH_MAX];

static void draw_floats(float *values, size_t count, uint8_t number, unsigned low, unsigned span,
                        unsigned zeros)
{
    static const char label[] = "ResonanceNet float32 test floats";
    uint8_t input[sizeof label];

    assert(5 * count <= sizeof drawn_bytes);
    memcpy(input, label, sizeof label - 1);
    input[sizeof label - 1] = number;
    shake256(drawn_bytes, 5 * count, input, sizeof input);
    for (size_t i = 0; i < count; i++) {
        const uint32_t r = load32_le(drawn_bytes + 5 * i);
        const uint32_t bits = (r & 0x807fffff) | (low + (r >> 23 & 255) % span) << 23;

        values[i] = float_of(drawn_bytes[5 * i + 4] < zeros ? bits & SIGN : bits);
    }
}

static bool sums_to(const float *a, const float *b, size_t count, int64_t sum, int field)
{
    const struct float32_total total = float32_products(a, b, count);

    return total.sum == sum && total.field == field;
}

// The sum of the products of two rows.
static void test_products(void)
{
    // Rows by hand, as the bits of four floats and of four more: the two
    // of a zero are no product, whatever stands beside it.
    static const struct {
        uint32_t a[4];
        uint32_t b[4];
        int64_t sum;
        int field;
    } hand[] = {
        // One product, in units of 2^-36 of the square of its exponent:
        // one times one, three times five.
        {{ONE}, {ONE}, INT64_C(1) << 36, 114},
        {{0x40400000}, {0x40a00000}, INT64_C(15) << 33, 117},
        // Products with their signs, which leave nothing or less.
        {{ONE, ONE | SIGN, ONE, ONE | SIGN}, {ONE, ONE, ONE | SIGN, ONE | SIGN}, 0, 114},
        {{ONE, ONE | SIGN, ONE | SIGN}, {ONE, ONE, ONE}, -(INT64_C(1) << 36), 114},
        // The exponent of the largest float beside a zero counts for
        // nothing, on either side: the one product keeps all its bits.
        {{LARGEST, 0x3f800020}, {0, 0x3f000020}, INT64_C(0x1000080001), 113},
        {{0, 0x3f800020}, {LARGEST | SIGN, 0x3f000020}, INT64_C(0x1000080001), 113},
        {{0, 0x21800000}, {LARGEST, 0x21800000}, INT64_C(1) << 36, -6},
        // A product 37 exponents below the largest is shifted down by 47
        // bits, and one is left of it if it has 48; it falls off toward
        // zero, with either sign.
        {{0x3fffffff, 0x3fffffff}, {0x3fffffff, 0x2d7fffff}, INT64_C(0x3fffff8001), 114},
        {{0x3fffffff, 0x3fffffff}, {0x3fffffff, 0x2d000000}, INT64_C(0x3fffff8000), 114},
        {{0x3fffffff, 0xbfffffff}, {0x3fffffff, 0x2d7fffff}, INT64_C(0x3fffff7fff), 114},
        // One exponent more and nothing is left, nor is there with a
        // shift of 63 bits, of 64 or of 110.
        {{0x3fffffff, 0x3fffffff}, {0x3fffffff, 0x2cffffff}, INT64_C(0x3fffff8000), 114},
        {{0x3fffffff, 0x3fffffff}, {0x3fffffff, 0x257fffff}, INT64_C(0x3fffff8000), 114},
        {{0x3fffffff, 0x3fffffff}, {0x3fffffff, 0x24ffffff}, INT64_C(0x3fffff8000), 114},
        {{0x3fffffff, 0x3fffffff}, {0x3fffffff, 0x0dffffff}, INT64_C(0x3fffff8000), 114},
        // Zeros alone, of every kind.
        {{0, SIGN, 0x007fffff, ONE}, {ONE, LARGEST, LARGEST, 0x80000001}, 0, -140},
        // The two ends of the exponents, and what is not finite as the
        // largest float; the smallest beside it is 516 bits down.
        {{LARGEST}, {LARGEST}, INT64_C(0x3fffff8000), 368},
        {{SMALLEST}, {SMALLEST}, INT64_C(1) << 36, -138},
        {{0x7f800000}, {0xff800000}, -INT64_C(0x3fffff8000), 368},
        {{0x7fc00000, SMALLEST}, {0x7f800001, SMALLEST | SIGN}, INT64_C(0x3fffff8000), 368},
    };
    float *const a = drawn_rows[0];
    float *const b = drawn_rows[1];
    bool right = true;

    for (size_t i = 0; i < COUNT(hand); i++) {
        for (size_t j = 0; j < 4; j++) {
            a[j] = float_of(hand[i].a[j]);
            b[j] = float_of(hand[i].b[j]);
        }
        right &= sums_to(a, b, 4, hand[i].sum, hand[i].field);
        // The two rows the other way round.
        right &= sums_to(b, a, 4, hand[i].sum, hand[i].field);
    }
    CHECK(right);
    // No floats at all.
    CHECK(sums_to(a, b, 0, 0, -140));

    // The rows of the model, and each again in the other order.
    for (size_t i = 0; i < COUNT(float32_model_totals); i++) {
        const struct float32_model_total *const row = &float32_model_totals[i];

        draw_floats(a, row->length, row->number, row->low, row->span, row->zeros);
        draw_floats(b, row->length, (uint8_t)(row->number + 1), row->other_low, row->other_span,
                    row->other_zeros);
        CHECK(sums_to(a, b, row->length, row->sum, row->field));
        for (size_t j = 0; j < row->length / 2; j++) {
            const float first = a[j];
            const float second = b[j];

            a[j] = a[row->length - 1 - j];
            b[j] = b[row->length - 1 - j];
            a[row->length - 1 - j] = first;
            b[row->length - 1 - j] = second;
        }
        CHECK(sums_to(a, b, row->length, row->sum, row->field));
    }
}

// Whether a float is the one nearest to a whole number over a count, in
// the unit of an exponent field: no further from the quotient than half
// its last place, and with an even mantissa where it is that far. Below
// the lowest mantissa the last place is half as large.
static bool is_mean(uint32_t bits, int64_t sum, size_t count, int field)
{
    const struct float32_parts mean = float32_take(float_of(bits));
    const uint64_t magnitude = sum < 0 ? 0 - (uint64_t)sum : (uint64_t)sum;

    if (mean.mantissa == 0 || mean.negative != (sum < 0)) {
        return false;
    }
    // Both sides times the count, in units of 2^-41 of the unit of the
    // sum: the quotient is from 2^-16 to 2^63 and the mantissa has 24
    // bits, so the float counts in units of 2^-39 of it at least.
    const int up = mean.field - field + 41;
    const wide have = (wide)count * mean.mantissa << up;
    const wide want = (wide)magnitude << 41;
    const wide apart = have > want ? have - want : want - have;
    const wide half = (wide)count << (up - (mean.mantissa == 0x800000 && have > want ? 2 : 1));

    return apart < half || (apart == half && mean.mantissa % 2 == 0);
}

static void test_mean(void)
{
    bool right = true;

    for (size_t i = 0; i < COUNT(float32_model_means); i++) {
        const struct float32_model_mean *const row = &float32_model_means[i];
        const struct float32_total total = {row->sum, row->field};

        right &= bits_of(float32_mean(total, row->count)) == row->mean;
    }
    CHECK(right);
    // Nothing over a count is nothing.
    CHECK(bits_of(float32_mean((struct float32_total){0, 150}, 7)) == 0);
    CHECK(bits_of(float32_mean((struct float32_total){0, -140}, 1)) == 0);

    // Drawn sums of every width over drawn counts, and over the two ends
    // of the counts.
    draw(7);
    for (size_t i = 0; i < DRAWN; i++) {
        const uint64_t magnitude = numbers[i] >> 1 >> (numbers[(i + 1) % DRAWN] % 63);
        const uint64_t other = numbers[(i + 2) % DRAWN];
        const size_t counts[3] = {1 + (size_t)(other % FLOAT32_LENGTH_MAX), 1, FLOAT32_LENGTH_MAX};
        const int64_t sum = (other >> 32 & 1) != 0 ? -(int64_t)magnitude : (int64_t)magnitude;

        for (size_t j = 0; j < 3 && magnitude != 0; j++) {
            const struct float32_total total = {sum, 120};

            right &= is_mean(bits_of(float32_mean(total, counts[j])), sum, counts[j], 120);
        }
    }
    CHECK(right);
    // The check itself: of three floats in a row only the middle one is
    // the mean, also where the lower one is half as far.
    CHECK(is_mean(0x4b800000, 50331651, 3, 150) && !is_mean(0x4b800001, 50331651, 3, 150));
    CHECK(!is_mean(0x4b7fffff, 50331651, 3, 150) && !is_mean(0xcb800000, 50331651, 3, 150));
    CHECK(is_mean(0x4b800000, 16777216, 1, 150) && !is_mean(0x4b7fffff, 16777216, 1, 150));
    CHECK(is_mean(0x4b800000, 4 * 16777216 - 1, 4, 150));
    CHECK(!is_mean(0x4b800000, 4 * 16777216 - 3, 4, 150));
    CHECK(is_mean(0x4b7fffff, 4 * 16777216 - 3, 4, 150));
    CHECK(is_mean(0x4b800000, 4 * 16777216 - 2, 4, 150));
    CHECK(!is_mean(0x4b7fffff, 4 * 16777216 - 2, 4, 150));
}

// A float with the other sign, and nothing else of it changed.
static void test_minus(void)
{
    const struct float32_parts one = {0x800000, 127, false};
    const struct float32_parts other = float32_minus(one);
    const struct float32_parts back = float32_minus(other);

    CHECK(other.mantissa == 0x800000 && other.field == 127 && other.negative);
    CHECK(back.mantissa == 0x800000 && back.field == 127 && !back.negative);
}

static uint32_t quotient_of(uint32_t a, uint32_t b)
{
    return bits_of(float32_quotient(float32_take(float_of(a)), float32_take(float_of(b))));
}

// The quotient of two floats.
static void test_quotient(void)
{
    bool right = true;

    for (size_t i = 0; i < COUNT(float32_model_quotients); i++) {
        const struct float32_model_quotient *const row = &float32_model_quotients[i];

        right &= quotient_of(row->a, row->b) == row->quotient;
    }
    CHECK(right);
    // The sign is that of the quotient, and nothing has none.
    CHECK(quotient_of(0x40c00000, 0xc0400000) == 0xc0000000);
    CHECK(quotient_of(0xc0c00000, 0xc0400000) == 0x40000000);
    CHECK(quotient_of(SIGN, 0xc0400000) == 0 && quotient_of(0, ONE) == 0);

    // Against the processor, which divides to the nearest float, as a
    // double: the quotient of two floats in doubles, rounded to a float,
    // is the float nearest to the true quotient. Drawn floats of every
    // exponent, and of exponents near that of one.
    draw(8);
    for (size_t i = 0; i < DRAWN; i++) {
        const uint32_t a = (uint32_t)numbers[i];
        const uint32_t b = (uint32_t)(numbers[i] >> 32);
        const uint64_t other = numbers[(i + 1) % DRAWN];
        const uint32_t near_a = (a & 0x807fffff) | (uint32_t)(96 + (other >> 8) % 64) << 23;
        const uint32_t near_b = (b & 0x807fffff) | (uint32_t)(96 + (other >> 16) % 64) << 23;

        if (double_of(b) != 0) {
            right &= quotient_of(a, b) == nearest(double_of(a) / double_of(b));
        }
        right &= quotient_of(near_a, near_b) == nearest(double_of(near_a) / double_of(near_b));
        right &= quotient_of(near_b, near_a) == nearest(double_of(near_b) / double_of(near_a));
    }
    CHECK(right);
}

// Whether a float is the one nearest to the square root of another, which
// is above zero: its square is the other to within the squares of the two
// middles beside it. No root of a float lies on a middle.
static bool is_root_of(uint32_t root, uint32_t value)
{
    const struct float32_parts r = float32_take(float_of(root));
    const struct float32_parts x = float32_take(float_of(value));

    if (r.mantissa == 0 || r.negative) {
        return false;
    }
    // In units of a sixteenth of the square of the last place of the
    // root: four times the mantissa, and one or two less or two more for
    // the middles, below the lowest mantissa the nearer one.
    const int up = x.field - 150 - 2 * (r.field - 150) + 4;
    const uint64_t low = 4 * (uint64_t)r.mantissa - (r.mantissa == 0x800000 ? 1 : 2);
    const uint64_t high = 4 * (uint64_t)r.mantissa + 2;

    if (up < 0 || up > 40) {
        return false;
    }
    const uint64_t number = (uint64_t)x.mantissa << up;

    return low * low < number && number < high * high;
}

static uint32_t root_bits(uint32_t value)
{
    return bits_of(float32_root_of(float32_take(float_of(value))));
}

// The square root of a float.
static void test_root_of(void)
{
    bool right = true;

    for (size_t i = 0; i < COUNT(float32_model_roots); i++) {
        right &= root_bits(float32_model_roots[i].value) == float32_model_roots[i].root;
    }
    CHECK(right);
    // What is not above zero has the root nothing.
    CHECK(root_bits(0) == 0 && root_bits(SIGN) == 0 && root_bits(ONE | SIGN) == 0);
    CHECK(root_bits(LARGEST | SIGN) == 0 && root_bits(0x007fffff) == 0);
    // The check itself: of three floats in a row only the middle one is
    // the root, also where the lower one is half as far.
    CHECK(is_root_of(0x40000000, 0x40800000) && !is_root_of(0x40000001, 0x40800000));
    CHECK(!is_root_of(0x3fffffff, 0x40800000) && !is_root_of(0xc0000000, 0x40800000));
    CHECK(is_root_of(0x3fb504f3, 0x40000000) && !is_root_of(0x3fb504f4, 0x40000000));
    CHECK(!is_root_of(0x3fb504f2, 0x40000000) && !is_root_of(0, 0x40000000));
    CHECK(is_root_of(0x3f7fffff, 0x3f7ffffe) && !is_root_of(ONE, 0x3f7ffffe));

    // Mantissas from both ends and across, with an even exponent and an
    // odd one, and drawn floats of every exponent: by what a root is.
    for (uint32_t i = 0; i < SWEPT; i++) {
        const uint32_t mantissas[3] = {i, 0x7fffff - i, i * 127 + 5};

        for (size_t which = 0; which < 3; which++) {
            const uint32_t even = ONE | mantissas[which];
            const uint32_t odd = 0x40000000 | mantissas[which];

            right &= is_root_of(root_bits(even), even) && is_root_of(root_bits(odd), odd);
        }
    }
    CHECK(right);
    draw(9);
    for (size_t i = 0; i < DRAWN; i++) {
        const uint32_t value = (uint32_t)numbers[i] & ~SIGN;
        const uint32_t field = value >> 23;

        if (field >= 1 && field <= 254) {
            right &= is_root_of(root_bits(value), value);
        }
    }
    CHECK(right);
#if defined(__x86_64__)
    // And against the processor, which takes a root to the nearest float.
    for (uint32_t i = 0; i < SWEPT; i++) {
        const uint32_t value = (uint32_t)(numbers[i % DRAWN] >> 32 & 0x7f000000) ^ (i * 257 + 1);
        const uint32_t field = value >> 23;
        volatile float root = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(float_of(value))));

        if (field >= 2 && field <= 253) {
            right &= root_bits(value) == bits_of(root);
        }
    }
    CHECK(right);
#endif
}

// The card.

// What a function of float32_card.c asked of a card, and what the card is
// to answer.
static struct {
    size_t calls;
    struct card *card;
    const struct card_program *program;
    const char *entry;
    size_t blocks;
    size_t threads;
    uint64_t parameters[CARD_PARAMETERS];
    size_t count;
    bool answer;
} asked;

bool card_run(struct card *card, const struct card_program *program, const char *entry,
              size_t blocks, size_t threads, const uint64_t *parameters, size_t count)
{
    assert(count <= CARD_PARAMETERS);
    asked.calls++;
    asked.card = card;
    asked.program = program;
    asked.entry = entry;
    asked.blocks = blocks;
    asked.threads = threads;
    asked.count = count;
    memset(asked.parameters, 0x5c, sizeof asked.parameters);
    memcpy(asked.parameters, parameters, count * sizeof parameters[0]);
    return asked.answer;
}

// The entries of the program are the same on every machine, whatever
// compiled this file: so many steps for so many parameters as the program
// describes them, and what each kind of card is given of that, which is
// so many words of a module in SPIR-V and so many bytes of a text in PTX,
// with this the SHAKE256 of the module as a file, its words in
// little-endian order, and this that of the text.
//
// They are the modules that the validator of SPIRV-Tools accepted under
// the rules of Vulkan 1.3 and the texts that the driver of the RTX 5090
// translated, and what the cards were measured with. An entry that differs
// from these is another program: it is validated and measured again
// before its digests are written here.
static void test_card_entries(void)
{
    static const struct {
        const char *entry;
        size_t steps;
        size_t parameters;
        size_t words;
        const char *module;
        size_t bytes;
        const char *text;
    } entries[] = {
        {"float32_add", 120, 4, 991,
         "c844fcf067e01e08d723058e35aad10f412f83c0e96976ebcb02cbdc10615be2", 3820,
         "ac7d0447e1ada7232470a66c1ee74815ea80fb794686b74f0ec1e84956308b52"},
        {"float32_square", 89, 3, 795,
         "07020342816cfd33f107702e8d2f433ff931607b61d19dab11bd85db1a4c31d4", 2680,
         "c6a8083261b91800c18ac6b6555a9ead09df432de3f2ce0690b4f175f39fe095"},
        {"float32_square_back", 104, 4, 900,
         "98e38979b90796d791fd738dc8037e67a946968f356e0bda339159da73ae1c24", 3174,
         "e5bcb86f338df9a716ea0b77ce8a6b20611c70568338b067ab8191809be49eb1"},
        {"float32_adam", 937, 9, 5290,
         "431e3e47b044c7ddd33ee2904afd1063eae25ec6a581b77f8f13ac4d52f10b64", 30179,
         "8a23f6e7d7d3d81c15a94e67689b6083764974b85065f9be944f03d785f3689e"},
        {"float32_norm", 358, 6, 2288,
         "b96109d54a361e99d8c99e4ffec3e44e7ffa696b90859a47bd5bf91509638ffd", 10772,
         "a9cefd9633857862d108be2d521718b20d5f7569c7cec601f65dd9ae0a5396da"},
        {"float32_norm_back", 531, 7, 3244,
         "da76cbe0c81b77a5f5bc6637d8733eafb0117b24b563548b17e4464a14c0de49", 16447,
         "2c782cb909083394888cbe5726b7035967b2c1979e4598a40221a13cb4b51227"},
        {"float32_turn", 299, 8, 2266,
         "09d9af94b19c3cd75fa577110cfa6c78f854c71f15028da03408867aa2a02062", 9875,
         "74231628710ef0fee8f3a48116e3e293db359e2aeb5697dbe0e0458db586d61b"},
        {"float32_softmax", 404, 7, 3843,
         "211f716102ac63bb9e56a248aea3ee15a0ffd4b9ec008a988545b4f8c0ca733b", 15512,
         "aa19e699dc5d63954e8f19b4dae9d4210abcc5852c8b8a032b21cef78c964f6f"},
        {"float32_softmax_back", 458, 8, 2885,
         "7ac196454019ae369b4362fd52d0d04c07a2cdef641206666af676e975cdd757", 14163,
         "da1bdaf9076b7be4b15e6a911dc2bc81be37e83b2f5a05e35a802fa66e92f04e"},
        {"float32_add_at", 125, 5, 1022,
         "237641d08a101d1a2a5ed24682b56bd8ab121aa12fac7786af46eb80dc7fcc98", 3979,
         "842f12150f474d96c78e9d6430686c966207215dded3bc80a28557840205865e"},
        {"float32_add_rows", 145, 6, 1175,
         "3f35bf6660d363e3bdec1c8f515b3c4d2c18fc5477197a89d5534989d96853a0", 4513,
         "bc5d6f7622d966144a576b0073e033cf7de99847290fcfbf38ed29034bea5047"},
    };
    static uint32_t words[CARD_SPIRV_WORDS];
    static char text[CARD_PTX_BYTES];

    for (size_t e = 0; e < COUNT(entries); e++) {
        struct keccak sponge;
        uint8_t expected[32];
        uint8_t digest[32];
        const struct card_code *const code =
            card_code_take(&float32_card_program, entries[e].entry, FLOAT32_CARD_THREADS);
        const size_t count = card_spirv(words, code);
        const size_t bytes = card_ptx(text, code);

        CHECK(code->count == entries[e].steps && code->parameters == entries[e].parameters);
        card_code_give();
        CHECK(count == entries[e].words && bytes == entries[e].bytes);
        shake256_init(&sponge);
        for (size_t i = 0; i < count; i++) {
            uint8_t word[4];

            store32_le(word, words[i]);
            keccak_absorb(&sponge, word, sizeof word);
        }
        keccak_squeeze(&sponge, digest, sizeof digest);
        CHECK(unhex(expected, sizeof expected, entries[e].module) == sizeof expected);
        CHECK_BYTES(digest, expected, sizeof digest);
        shake256(digest, sizeof digest, (const uint8_t *)text, bytes);
        CHECK(unhex(expected, sizeof expected, entries[e].text) == sizeof expected);
        CHECK_BYTES(digest, expected, sizeof digest);
    }
}

// What the program does not describe: an entry of another name, and blocks
// of other threads than every card has.
struct built {
    const char *entry;
    size_t threads;
};

static void run_built(void *argument)
{
    const struct built *const built = argument;

    if (card_code_take(&float32_card_program, built->entry, built->threads) == nullptr) {
        abort();
    }
    card_code_give();
}

static void test_card_built(void)
{
    static const struct {
        struct built built;
        bool refused;
    } cases[] = {
        {{"float32_add", 128}, false},          {{"float32_square", 128}, false},
        {{"float32_square_back", 128}, false},  {{"float32_adam", 128}, false},
        {{"float32_norm", 128}, false},         {{"float32_norm_back", 128}, false},
        {{"float32_turn", 128}, false},         {{"float32_softmax", 128}, false},
        {{"float32_softmax_back", 128}, false}, {{"float32_add_at", 128}, false},
        {{"float32_add_rows", 128}, false},     {{"float32_add_at", 64}, true},
        {{"float32_add_rows", 129}, true},      {{"float32_add_a", 128}, true},
        {{"float32_add_row", 128}, true},       {{"float32_add", 127}, true},
        {{"float32_add", 129}, true},           {{"float32_adam", 64}, true},
        {{"float32_adam", 256}, true},          {{"float32_norm", 64}, true},
        {{"float32_norm_back", 129}, true},     {{"float32_turn", 64}, true},
        {{"float32_softmax", 129}, true},       {{"float32_softmax_back", 127}, true},
        {{"float32_other", 128}, true},         {{"float32_ada", 128}, true},
        {{"float32_adams", 128}, true},         {{"float32_norms", 128}, true},
        {{"float32_norm_bac", 128}, true},      {{"float32_tur", 128}, true},
        {{"float32_turns", 128}, true},         {{"float32_softma", 128}, true},
        {{"float32_softmaxes", 128}, true},     {{"float32_softmax_bac", 128}, true},
        {{"float32_softmax_backs", 128}, true},
    };

    CHECK(FLOAT32_CARD_THREADS == 128);
    for (size_t c = 0; c < COUNT(cases); c++) {
        struct built built = cases[c].built;

        CHECK(check_aborts(run_built, &built) == cases[c].refused);
    }
}

// What a function asks of a card: one run of its entry, in as many blocks
// of 128 threads as have a thread for every float, with the number of the
// floats, the addresses of its arrays in the order in which it takes
// them, and for a step its four numbers as the bits of their floats. It
// returns what the card answers. For no floats it asks nothing, and
// returns whether the card is good.
static void test_card_asked(void)
{
    static const size_t counts[] = {1, 2, 127, 128, 129, 1000, 65536, (size_t)1 << 32};
    static const char *const entries[4] = {"float32_add", "float32_square",
                                           "float32_square_back", "float32_adam"};
    static const size_t arrays[4] = {3, 2, 3, 4};
    // The four numbers of a step, of which no two are alike in any byte.
    static const uint32_t of_step[4] = {0x3a83126f, 0xbdcccccd, 0x7f800001, 0x2b8cbc5a};
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};

    for (int function = 0; function < 4; function++) {
        for (size_t c = 0; c <= COUNT(counts); c++) {
            const size_t count = c < COUNT(counts) ? counts[c] : 0;
            struct card_memory of[4];
            bool answered;

            for (size_t i = 0; i < 4; i++) {
                of[i] = (struct card_memory){(UINT64_C(0x123456789a) + i) << 36,
                                             count * sizeof(float)};
            }
            for (int answer = 0; answer < 2; answer++) {
                memset(&asked, 0, sizeof asked);
                asked.answer = answer != 0;
                card.failure = count == 0 && answer == 0 ? 7 : 0;
                if (function == 0) {
                    answered = float32_card_add(&card, of[0], of[1], of[2], count);
                } else if (function == 1) {
                    answered = float32_card_square(&card, of[0], of[1], count);
                } else if (function == 2) {
                    answered = float32_card_square_back(&card, of[0], of[1], of[2], count);
                } else {
                    answered = float32_card_adam(&card, of[0], of[1], of[2], of[3], count,
                                                 float_of(of_step[0]), float_of(of_step[1]),
                                                 float_of(of_step[2]), float_of(of_step[3]));
                }
                CHECK(answered == (answer != 0));
                if (count == 0) {
                    CHECK(asked.calls == 0);
                    continue;
                }
                CHECK(asked.calls == 1 && asked.card == &card &&
                      asked.program == &float32_card_program &&
                      strcmp(asked.entry, entries[function]) == 0);
                CHECK(asked.blocks == (count + 127) / 128 && asked.threads == 128);
                CHECK(asked.count == 1 + arrays[function] + (function == 3 ? 4 : 0));
                bool right = asked.parameters[0] == count;

                for (size_t i = 0; i < arrays[function]; i++) {
                    right &= asked.parameters[1 + i] == of[i].address;
                }
                for (size_t i = 0; i < 4 && function == 3; i++) {
                    right &= asked.parameters[5 + i] == of_step[i];
                }
                CHECK(right);
            }
        }
    }
}

// What a function for rows asks of a card: one run of its entry in blocks
// of 128 threads, as many as have threads for every row, with the number
// of the rows and their length, the addresses of its arrays in the order
// in which it takes them, zero for scales that are not asked for, and last
// how the rows are shared out. A row has eight threads up to 64 floats,
// and twice as many from 65 floats on, from 257, from 1025 and from 4097,
// so a block has 16 rows, 8, 4, 2 and one. The function returns what the
// card answers. For no rows it asks nothing, and returns whether the card
// is good.
static void test_card_rows_asked(void)
{
    static const struct {
        size_t length;
        uint64_t shift;
    } lengths[] = {
        {1, 3},    {2, 3},    {64, 3},   {65, 4},   {256, 4},   {257, 5},
        {1024, 5}, {1025, 6}, {4096, 6}, {4097, 7}, {65536, 7},
    };
    static const size_t counts[] = {1, 2, 15, 16, 17, 127, 128, 129, 1000, (size_t)1 << 20};
    static const char *const entries[3] = {"float32_norm", "float32_norm", "float32_norm_back"};
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};

    // The norm with scales, the norm without, and its way back.
    for (int function = 0; function < 3; function++) {
        for (size_t l = 0; l < COUNT(lengths); l++) {
            for (size_t c = 0; c <= COUNT(counts); c++) {
                const size_t rows = c < COUNT(counts) ? counts[c] : 0;
                const size_t length = lengths[l].length;
                const size_t each = (size_t)128 >> lengths[l].shift;
                struct card_memory of[3];
                const struct card_memory of_scales = {UINT64_C(0x54321) << 40,
                                                      rows * sizeof(float)};

                for (size_t i = 0; i < 3; i++) {
                    of[i] = (struct card_memory){(UINT64_C(0x12345) + i) << 40,
                                                 rows * length * sizeof(float)};
                }
                for (int answer = 0; answer < 2; answer++) {
                    const uint64_t expected[7] = {
                        rows,
                        length,
                        of[0].address,
                        function == 0   ? of_scales.address
                        : function == 1 ? 0
                                        : of[1].address,
                        function == 2 ? of_scales.address : of[1].address,
                        function == 2 ? of[2].address : lengths[l].shift,
                        lengths[l].shift,
                    };
                    const size_t parameters = function == 2 ? 7 : 6;
                    bool answered;

                    memset(&asked, 0, sizeof asked);
                    asked.answer = answer != 0;
                    card.failure = rows == 0 && answer == 0 ? 7 : 0;
                    if (function == 0) {
                        answered = float32_card_norm(&card, of[0], of_scales, of[1], rows, length);
                    } else if (function == 1) {
                        answered = float32_card_norm(&card, of[0], (struct card_memory){0}, of[1],
                                                     rows, length);
                    } else {
                        answered = float32_card_norm_back(&card, of[0], of[1], of_scales, of[2],
                                                          rows, length);
                    }
                    CHECK(answered == (answer != 0));
                    if (rows == 0) {
                        CHECK(asked.calls == 0);
                        continue;
                    }
                    CHECK(asked.calls == 1 && asked.card == &card &&
                          asked.program == &float32_card_program &&
                          strcmp(asked.entry, entries[function]) == 0);
                    CHECK(asked.blocks == (rows + each - 1) / each && asked.threads == 128);
                    CHECK(asked.count == parameters &&
                          memcmp(asked.parameters, expected, parameters * sizeof expected[0]) == 0);
                }
            }
        }
    }
}

// What the functions for a turn, for shares and for their way back ask of
// a card: one run of the entry in blocks of 128 threads, as many as have
// threads for every row, with the number of the rows and their length and
// the addresses of the arrays in the order in which the function takes
// them; then for a turn the place of the first vector, the period of the
// places and whether the turn goes back, and for the others the power of
// two as a number of 64 bits with its sign and whether a row has its first
// scores alone; and last how the rows are shared out. A vector that is
// turned has 32 threads up to 192 floats, 64 up to 448 and all 128 from
// 512 on, so a block has four vectors, two and one; rows of scores are
// shared out as the vectors of a norm are. The function returns what the
// card answers. For no rows, and for vectors of no floats, it asks
// nothing, and returns whether the card is good.
static void test_card_shares_asked(void)
{
    struct of_length {
        size_t length;
        uint64_t shift;
    };
    static const struct of_length turned[] = {
        {0, 5},   {64, 5},  {128, 5},   {192, 5},             {256, 6},
        {448, 6}, {512, 7}, {576, 7},   {65536, 7},           {(size_t)1 << 20, 7},
    };
    static const struct of_length shared[] = {
        {1, 3},    {64, 3},   {65, 4},   {256, 4},   {257, 5},           {1024, 5},
        {1025, 6}, {4096, 6}, {4097, 7}, {65536, 7}, {FLOAT32_ROW_MAX, 7},
    };
    static const size_t counts[] = {1, 2, 3, 4, 5, 15, 16, 17, 127, 128, 129, 1000,
                                    (size_t)1 << 20};
    static const int powers[] = {0, 1, -1, 64, -64, -3};
    static const uint64_t firsts[] = {0, 5, UINT64_MAX, UINT64_C(0x123456789abcdef0)};
    static const size_t periods[] = {1, 7, (size_t)1 << 40, SIZE_MAX};
    static const char *const entries[3] = {"float32_turn", "float32_softmax",
                                           "float32_softmax_back"};
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};

    for (int function = 0; function < 3; function++) {
        const struct of_length *const lengths = function == 0 ? turned : shared;
        const size_t lengths_count = function == 0 ? COUNT(turned) : COUNT(shared);

        for (size_t l = 0; l < lengths_count; l++) {
            for (size_t c = 0; c <= COUNT(counts); c++) {
                const size_t rows = c < COUNT(counts) ? counts[c] : 0;
                const size_t length = lengths[l].length;
                const size_t each = (size_t)128 >> lengths[l].shift;
                const bool nothing = rows == 0 || length == 0;
                // The other numbers of a call, another set from one call
                // to the next.
                const int power = powers[(l + c) % COUNT(powers)];
                const uint64_t first = firsts[(l + c) % COUNT(firsts)];
                const size_t period = periods[(l + 3 * c) % COUNT(periods)];
                const bool flag = (l + c) % 2 != 0;
                struct card_memory of[3];

                for (size_t i = 0; i < 3; i++) {
                    of[i] = (struct card_memory){(UINT64_C(0x1235) + i) << 48,
                                                 rows * length * sizeof(float)};
                }
                for (int answer = 0; answer < 2; answer++) {
                    const uint64_t expected[3][8] = {
                        {rows, length, of[0].address, of[1].address, first, period, flag ? 1 : 0,
                         lengths[l].shift},
                        {rows, length, of[0].address, of[1].address, (uint64_t)(int64_t)power,
                         flag ? 1 : 0, lengths[l].shift},
                        {rows, length, of[0].address, of[1].address, of[2].address,
                         (uint64_t)(int64_t)power, flag ? 1 : 0, lengths[l].shift},
                    };
                    const size_t parameters = function == 1 ? 7 : 8;
                    bool answered;

                    memset(&asked, 0, sizeof asked);
                    asked.answer = answer != 0;
                    card.failure = nothing && answer == 0 ? 7 : 0;
                    if (function == 0) {
                        answered = float32_card_turn(&card, of[0], of[1], rows, length, first,
                                                     period, flag);
                    } else if (function == 1) {
                        answered = float32_card_softmax(&card, of[0], of[1], rows, length, power,
                                                        flag);
                    } else {
                        answered = float32_card_softmax_back(&card, of[0], of[1], of[2], rows,
                                                             length, power, flag);
                    }
                    CHECK(answered == (answer != 0));
                    if (nothing) {
                        CHECK(asked.calls == 0);
                        continue;
                    }
                    CHECK(asked.calls == 1 && asked.card == &card &&
                          asked.program == &float32_card_program &&
                          strcmp(asked.entry, entries[function]) == 0);
                    CHECK(asked.blocks == (rows + each - 1) / each && asked.threads == 128);
                    CHECK(asked.count == parameters &&
                          memcmp(asked.parameters, expected[function],
                                 parameters * sizeof expected[0][0]) == 0);
                }
            }
        }
    }
}

// What the functions for one float of every row and for sums of rows ask
// of a card: one run of the entry in blocks of 128 threads, as many as
// have a thread for every row, or for every float of every sum, with that
// number first, the addresses of the arrays in the order in which the
// function takes them, the length of a row, and for the first of the two
// the bits of the number last, after the length. The function returns
// what the card answers. For no rows it asks nothing, and returns whether
// the card is good.
static void test_card_places_asked(void)
{
    static const size_t shapes[][2] = {{1, 1},   {127, 1}, {128, 1}, {129, 1}, {3, 64},
                                       {2, 65},  {1000, 77}, {0, 5},   {7, 1000}};
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};

    for (int function = 0; function < 2; function++) {
        for (size_t s = 0; s < COUNT(shapes); s++) {
            const size_t rows = shapes[s][0];
            const size_t length = shapes[s][1];
            const size_t added = 3 * s + 1;
            const struct card_memory of[4] = {
                {UINT64_C(0x1235) << 40, rows * length * sizeof(float)},
                {UINT64_C(0x1236) << 40, function == 0 ? rows * 4 : added * length * 4},
                {UINT64_C(0x1237) << 40, added * 4},
                {UINT64_C(0x1238) << 40, (rows + 1) * 4},
            };
            const size_t threads = function == 0 ? rows : rows * length;

            for (int answer = 0; answer < 2; answer++) {
                const uint64_t expected[2][6] = {
                    {rows, of[0].address, of[1].address, length, 0xc0490fdb},
                    {rows * length, of[0].address, of[1].address, of[2].address, of[3].address,
                     length},
                };
                const size_t parameters = function == 0 ? 5 : 6;
                bool answered;

                memset(&asked, 0, sizeof asked);
                asked.answer = answer != 0;
                card.failure = rows == 0 && answer == 0 ? 7 : 0;
                if (function == 0) {
                    answered = float32_card_add_at(&card, of[0], of[1], rows, length,
                                                   float_of(0xc0490fdb));
                } else {
                    answered = float32_card_add_rows(&card, of[0], of[1], of[2], of[3], rows,
                                                     length, added);
                }
                CHECK(answered == (answer != 0));
                if (rows == 0) {
                    CHECK(asked.calls == 0);
                    continue;
                }
                CHECK(asked.calls == 1 && asked.card == &card &&
                      asked.program == &float32_card_program &&
                      strcmp(asked.entry, function == 0 ? "float32_add_at"
                                                        : "float32_add_rows") == 0);
                CHECK(asked.blocks == (threads + 127) / 128 && asked.threads == 128);
                CHECK(asked.count == parameters &&
                      memcmp(asked.parameters, expected[function],
                             parameters * sizeof expected[0][0]) == 0);
            }
        }
    }
}

void test_float32_parts(void)
{
    test_tables();
    test_take();
    test_make();
    test_root();
    test_angle();
    test_times();
    test_fixed();
    test_power();
    test_below();
    test_product();
    test_products();
    test_mean();
    test_minus();
    test_quotient();
    test_root_of();
    test_card_entries();
    test_card_built();
    test_card_asked();
    test_card_rows_asked();
    test_card_shares_asked();
    test_card_places_asked();
}
