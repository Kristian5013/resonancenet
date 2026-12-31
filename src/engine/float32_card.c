// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/float32_card.h"

#include "engine/card_code.h"
#include "engine/float32_backend.h"

#include <assert.h>
#include <string.h>

// The functions of float32_card.h. Each starts an entry of one program,
// which is written once for every kind of card: a function that describes
// the entry by the functions of card_code.h.
//
// An entry computes what float32.c computes, step for step, on the bits of
// the floats. The parts of that file are here once more, each as the code
// that describes it: float32_take() is float32_code_take(), and so on, and
// a value of an entry stands where that file has a number. Where it has a
// condition on a float, an entry computes both ways and chooses, so that
// every thread of a block takes the same way. Then a value may be computed
// that is asked for by nothing, from what the other way would not have
// touched: no shift of it is by all the bits of a number, and no division
// is by zero.

enum : size_t {
    // The threads of a block. Every card has blocks of so many.
    FLOAT32_CARD_THREADS = 128,
    // The most rows of a block: a row has eight threads at least.
    FLOAT32_CARD_ROWS = FLOAT32_CARD_THREADS / 8,
    // The words that a block shares for each row of its threads: what the
    // first thread of a row tells the others of the row as a whole.
    FLOAT32_CARD_TOLD = 3,
};

// A number that an entry declares: a word, and a wide number.
static uint32_t float32_code_word(struct card_code *code, uint32_t value)
{
    return card_code_number(code, CARD_WORD, value);
}

static uint32_t float32_code_wide(struct card_code *code, uint64_t value)
{
    return card_code_number(code, CARD_WIDE, value);
}

// A word as a wide number, without a sign, and the low word of a wide
// number.
static uint32_t float32_code_widen(struct card_code *code, uint32_t word)
{
    return card_code_one(code, CARD_OP_U_CONVERT, CARD_WIDE, word);
}

static uint32_t float32_code_low(struct card_code *code, uint32_t wide)
{
    return card_code_one(code, CARD_OP_U_CONVERT, CARD_WORD, wide);
}

// One of two values of a type: the first where a condition holds.
static uint32_t float32_code_pick(struct card_code *code, enum card_type type,
                                  uint32_t condition, uint32_t a, uint32_t b)
{
    return card_code_three(code, CARD_OP_SELECT, type, condition, a, b);
}

// What is false, as a value: no number differs from itself.
static uint32_t float32_code_false(struct card_code *code)
{
    const uint32_t zero = float32_code_word(code, 0);

    return card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, zero, zero);
}

// A float as float32.c takes it, in values of an entry: the mantissa, a
// word with the highest of its 24 bits set, or zero for a zero; the
// exponent field, a word; and whether the float is below zero.
struct float32_code_parts {
    uint32_t mantissa;
    uint32_t field;
    uint32_t negative;
};

// The parts of a float, from its bits: float32_take().
static struct float32_code_parts float32_code_take(struct card_code *code, uint32_t bits)
{
    const uint32_t zero = float32_code_word(code, 0);
    const uint32_t last = float32_code_word(code, 255);
    const uint32_t above = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WORD, bits,
                                         float32_code_word(code, 23));
    const uint32_t field = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, above, last);
    const uint32_t nothing = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, field, zero);
    const uint32_t beyond = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, field, last);
    const uint32_t below = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, bits,
                                         float32_code_word(code, 0x7fffff));
    const uint32_t whole = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WORD, below,
                                         float32_code_word(code, 0x800000));
    // What is not finite counts as the largest float.
    const uint32_t finite = float32_code_pick(code, CARD_WORD, beyond,
                                              float32_code_word(code, 0xffffff), whole);
    const uint32_t mantissa = float32_code_pick(code, CARD_WORD, nothing, zero, finite);
    const uint32_t taken = float32_code_pick(code, CARD_WORD, beyond,
                                             float32_code_word(code, 254), field);
    // The highest bit of the bits is set, and the float is not a zero.
    const uint32_t minus = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, bits,
                                         float32_code_word(code, 0x7fffffff));
    const uint32_t some = card_code_one(code, CARD_OP_LOGICAL_NOT, CARD_BOOL, nothing);
    const uint32_t negative = card_code_two(code, CARD_OP_LOGICAL_AND, CARD_BOOL, minus, some);

    return (struct float32_code_parts){mantissa, taken, negative};
}

// The place of the highest bit of a wide number that is set, from zero for
// the lowest: it is looked for in the upper word, and in the lower one
// where the upper is zero. Of nothing it is the word of ones.
static uint32_t float32_code_top(struct card_code *code, uint32_t number)
{
    const uint32_t half = float32_code_word(code, 32);
    const uint32_t above = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, number,
                                         half);
    const uint32_t upper = float32_code_low(code, above);
    const uint32_t lower = float32_code_low(code, number);
    const uint32_t top_upper = card_code_two(code, CARD_OP_I_ADD, CARD_WORD,
                                             card_code_top(code, upper), half);
    const uint32_t top_lower = card_code_top(code, lower);
    const uint32_t empty = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, upper,
                                         float32_code_word(code, 0));

    return float32_code_pick(code, CARD_WORD, empty, top_lower, top_upper);
}

// The bits of the float nearest to magnitude * 2^(field - 150), with a
// sign: float32_make(). The magnitude is a wide number, and the field is a
// word that counts with its sign.
static uint32_t float32_code_make(struct card_code *code, uint32_t negative, uint32_t magnitude,
                                  uint32_t field)
{
    const uint32_t zero = float32_code_word(code, 0);
    const uint32_t one = float32_code_word(code, 1);
    const uint32_t nothing = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, magnitude,
                                           float32_code_wide(code, 0));
    const uint32_t top = float32_code_top(code, magnitude);
    // With that bit moved to the top of the 64, the mantissa is the upper
    // 24 bits and the 40 below them are what is dropped. Nothing has no
    // such bit, and is not shifted.
    const uint32_t to_top = card_code_two(code, CARD_OP_I_SUB, CARD_WORD,
                                          float32_code_word(code, 63), top);
    const uint32_t up_by = float32_code_pick(code, CARD_WORD, nothing, zero, to_top);
    const uint32_t aligned = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE,
                                           magnitude, up_by);
    const uint32_t kept = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, aligned,
                                        float32_code_word(code, 40));
    const uint32_t cut = float32_code_low(code, kept);
    const uint32_t dropped = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WIDE, aligned,
                                           float32_code_wide(code, (UINT64_C(1) << 40) - 1));
    // Up by one from more than half of the last place, and from half of
    // it to an even mantissa.
    const uint32_t odd = float32_code_widen(
        code, card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, cut, one));
    const uint32_t weighed = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, dropped, odd);
    const uint32_t over = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, weighed,
                                        float32_code_wide(code, UINT64_C(1) << 39));
    const uint32_t up = float32_code_pick(code, CARD_WORD, over, one, zero);
    const uint32_t mantissa = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, cut, up);
    // A mantissa of ones that went up is 2^24: the least mantissa of the
    // next exponent, and its bits below the highest are the same zeros.
    const uint32_t carried = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WORD,
                                           mantissa, float32_code_word(code, 24));
    const uint32_t raised = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, field, top);
    const uint32_t lowered = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, raised,
                                           float32_code_word(code, 23));
    const uint32_t made = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, lowered, carried);
    const uint32_t beyond = card_code_two(code, CARD_OP_S_GREATER_THAN, CARD_BOOL, made,
                                          float32_code_word(code, 254));
    const uint32_t under = card_code_two(code, CARD_OP_S_LESS_THAN, CARD_BOOL, made, one);
    const uint32_t none = card_code_two(code, CARD_OP_LOGICAL_OR, CARD_BOOL, nothing, under);
    const uint32_t high = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WORD, made,
                                        float32_code_word(code, 23));
    const uint32_t low = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, mantissa,
                                       float32_code_word(code, 0x7fffff));
    const uint32_t plain = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WORD, high, low);
    const uint32_t finite = float32_code_pick(code, CARD_WORD, beyond,
                                              float32_code_word(code, 0x7f7fffff), plain);
    const uint32_t size = float32_code_pick(code, CARD_WORD, none, zero, finite);
    // What is below the smallest such float is zero, without a sign.
    const uint32_t some = card_code_one(code, CARD_OP_LOGICAL_NOT, CARD_BOOL, none);
    const uint32_t minus = card_code_two(code, CARD_OP_LOGICAL_AND, CARD_BOOL, negative, some);
    const uint32_t sign = float32_code_pick(code, CARD_WORD, minus,
                                            float32_code_word(code, 0x80000000), zero);

    return card_code_two(code, CARD_OP_BITWISE_OR, CARD_WORD, size, sign);
}

// A wide number with the sign that a float has.
static uint32_t float32_code_signed(struct card_code *code, uint32_t magnitude,
                                    uint32_t negative)
{
    const uint32_t other = card_code_two(code, CARD_OP_I_SUB, CARD_WIDE,
                                         float32_code_wide(code, 0), magnitude);

    return float32_code_pick(code, CARD_WIDE, negative, other, magnitude);
}

// The bits of the float of a wide number with a sign, times
// 2^(field - 150): float32_make_signed().
static uint32_t float32_code_make_signed(struct card_code *code, uint32_t number,
                                         uint32_t field)
{
    const uint32_t zero = float32_code_wide(code, 0);
    const uint32_t negative = card_code_two(code, CARD_OP_S_LESS_THAN, CARD_BOOL, number, zero);
    const uint32_t other = card_code_two(code, CARD_OP_I_SUB, CARD_WIDE, zero, number);
    const uint32_t magnitude = float32_code_pick(code, CARD_WIDE, negative, other, number);

    return float32_code_make(code, negative, magnitude, field);
}

// The bits of the float nearest to the sum of two floats: float32_sum().
static uint32_t float32_code_sum(struct card_code *code, struct float32_code_parts a,
                                 struct float32_code_parts b)
{
    const uint32_t zero = float32_code_word(code, 0);
    // The one with the larger field, and the other.
    const uint32_t swap = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, b.field,
                                        a.field);
    const uint32_t large = float32_code_pick(code, CARD_WORD, swap, b.mantissa, a.mantissa);
    const uint32_t large_field = float32_code_pick(code, CARD_WORD, swap, b.field, a.field);
    const uint32_t large_negative = float32_code_pick(code, CARD_BOOL, swap, b.negative,
                                                      a.negative);
    const uint32_t small = float32_code_pick(code, CARD_WORD, swap, a.mantissa, b.mantissa);
    const uint32_t small_field = float32_code_pick(code, CARD_WORD, swap, a.field, b.field);
    const uint32_t small_negative = float32_code_pick(code, CARD_BOOL, swap, a.negative,
                                                      b.negative);
    const uint32_t apart = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, large_field,
                                         small_field);
    // A float more than 25 exponents below another changes nothing in it:
    // the sum is the larger one, which is what comes of adding nothing to
    // it at its own exponent. Else both are whole numbers of the last
    // place of the smaller, each with its sign.
    const uint32_t far = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, apart,
                                       float32_code_word(code, 25));
    const uint32_t up_by = float32_code_pick(code, CARD_WORD, far, zero, apart);
    const uint32_t added = float32_code_pick(code, CARD_WORD, far, zero, small);
    const uint32_t field = float32_code_pick(code, CARD_WORD, far, large_field, small_field);
    const uint32_t high = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE,
                                        float32_code_widen(code, large), up_by);
    const uint32_t low = float32_code_widen(code, added);
    const uint32_t first = float32_code_signed(code, high, large_negative);
    const uint32_t second = float32_code_signed(code, low, small_negative);
    const uint32_t total = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, first, second);

    return float32_code_make_signed(code, total, field);
}

// A float with the other sign: float32_minus().
static struct float32_code_parts float32_code_minus(struct card_code *code,
                                                    struct float32_code_parts a)
{
    a.negative = card_code_one(code, CARD_OP_LOGICAL_NOT, CARD_BOOL, a.negative);
    return a;
}

// The bits of the float nearest to the product of two floats times
// 2^power: float32_product(). `more` is nothing, or a power of two that the
// entry is given, a word with its sign, which comes on top of the other.
static uint32_t float32_code_product_more(struct card_code *code, struct float32_code_parts a,
                                          struct float32_code_parts b, int power, uint32_t more)
{
    const uint32_t negative = card_code_two(code, CARD_OP_LOGICAL_NOT_EQUAL, CARD_BOOL,
                                            a.negative, b.negative);
    const uint32_t wide = float32_code_widen(code, a.mantissa);
    const uint32_t magnitude = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, wide,
                                             float32_code_widen(code, b.mantissa));
    // a.field + b.field - 150 + power, a word with its sign.
    const uint32_t fields = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, a.field, b.field);
    uint32_t field = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, fields,
                                   float32_code_word(code, (uint32_t)(power - 150)));

    if (more != 0) {
        field = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, field, more);
    }
    return float32_code_make(code, negative, magnitude, field);
}

static uint32_t float32_code_product(struct card_code *code, struct float32_code_parts a,
                                     struct float32_code_parts b, int power)
{
    return float32_code_product_more(code, a, b, power, 0);
}

// The bits of the float nearest to the quotient of two floats, the second
// of which is not zero: float32_quotient().
static uint32_t float32_code_quotient(struct card_code *code, struct float32_code_parts a,
                                      struct float32_code_parts b)
{
    const uint32_t zero = float32_code_wide(code, 0);
    const uint32_t negative = card_code_two(code, CARD_OP_LOGICAL_NOT_EQUAL, CARD_BOOL,
                                            a.negative, b.negative);
    // The mantissa of the first with 39 zeros below it.
    const uint32_t wide = float32_code_widen(code, a.mantissa);
    const uint32_t raised = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, wide,
                                          float32_code_word(code, 39));
    const uint32_t by = float32_code_widen(code, b.mantissa);
    const uint32_t whole = card_code_two(code, CARD_OP_U_DIV, CARD_WIDE, raised, by);
    // The division leaves something over where the whole quotient times
    // what divided is not what was divided: one division tells both.
    const uint32_t back = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, whole, by);
    const uint32_t left = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, back, raised);
    const uint32_t bit = float32_code_pick(code, CARD_WIDE, left, float32_code_wide(code, 1),
                                           zero);
    const uint32_t quotient = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WIDE, whole, bit);
    // a.field - b.field + 111, a word with its sign.
    const uint32_t fields = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, a.field, b.field);
    const uint32_t field = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, fields,
                                         float32_code_word(code, 111));

    return float32_code_make(code, negative, quotient, field);
}

// The whole part of the square root of a wide number, a word:
// float32_root().
static uint32_t float32_code_root(struct card_code *code, uint32_t number)
{
    const uint32_t zero = float32_code_word(code, 0);
    const uint32_t one = float32_code_word(code, 1);
    const uint32_t root = card_code_variable(code, CARD_WORD);
    const uint32_t bit = card_code_variable(code, CARD_WORD);

    card_code_set(code, root, zero);
    card_code_set(code, bit, float32_code_word(code, 0x80000000));
    // From the highest bit down, each bit that leaves the square within
    // the number.
    card_code_loop(code);
    const uint32_t now = card_code_get(code, CARD_WORD, bit);

    card_code_while(code, card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, now, zero));
    const uint32_t before = card_code_get(code, CARD_WORD, root);
    const uint32_t with = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WORD, before, now);
    const uint32_t wide = float32_code_widen(code, with);
    const uint32_t square = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, wide, wide);
    const uint32_t beyond = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, square,
                                          number);

    card_code_set(code, root, float32_code_pick(code, CARD_WORD, beyond, before, with));
    card_code_set(code, bit,
                  card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WORD, now, one));
    card_code_end(code);
    return card_code_get(code, CARD_WORD, root);
}

// The bits of the float nearest to the square root of a float, which is
// zero for a float that is not above zero: float32_root_of().
static uint32_t float32_code_root_of(struct card_code *code, struct float32_code_parts a)
{
    const uint32_t zero = float32_code_word(code, 0);
    const uint32_t one = float32_code_word(code, 1);
    // The mantissa with 38 zeros below it, and one more where the field
    // is odd: its root has half that exponent.
    const uint32_t odd = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, a.field, one);
    const uint32_t up_by = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, odd,
                                         float32_code_word(code, 38));
    const uint32_t number = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE,
                                          float32_code_widen(code, a.mantissa), up_by);
    // The last bit says that the whole root leaves something over, which
    // is all that the rounding has to know of it.
    const uint32_t root = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WORD,
                                        float32_code_root(code, number), one);
    // (a.field - 188 - odd) / 2 + 150, a word with its sign: what is
    // halved is even.
    const uint32_t even = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, a.field, odd);
    const uint32_t lowered = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, even,
                                           float32_code_word(code, 188));
    const uint32_t halved = card_code_two(code, CARD_OP_SHIFT_RIGHT_ARITHMETIC, CARD_WORD,
                                          lowered, one);
    const uint32_t field = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, halved,
                                         float32_code_word(code, 150));
    const uint32_t wide = float32_code_widen(code, root);
    const uint32_t made = float32_code_make(code, float32_code_false(code), wide, field);
    const uint32_t empty = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, a.mantissa, zero);
    const uint32_t nothing = card_code_two(code, CARD_OP_LOGICAL_OR, CARD_BOOL, a.negative,
                                           empty);

    return float32_code_pick(code, CARD_WORD, nothing, zero, made);
}

// A float of an array of the card: the parts of the one at an index.
static struct float32_code_parts float32_code_at(struct card_code *code, uint32_t array,
                                                 uint32_t index)
{
    return float32_code_take(code, card_code_load(code, CARD_WORD, array, index));
}

// A float that an entry is given as a parameter, in its low word.
static struct float32_code_parts float32_code_given(struct card_code *code, size_t parameter)
{
    return float32_code_take(code, float32_code_low(code, card_code_parameter(code, parameter)));
}

// float32_add() for the float of a thread: the sums, and the two arrays
// that are added.
static void float32_code_add(struct card_code *code, uint32_t index)
{
    const uint32_t sums = card_code_parameter(code, 1);
    const struct float32_code_parts a =
        float32_code_at(code, card_code_parameter(code, 2), index);
    const struct float32_code_parts b =
        float32_code_at(code, card_code_parameter(code, 3), index);

    card_code_store(code, CARD_WORD, sums, index, float32_code_sum(code, a, b));
}

// float32_square(): the squares, and the floats.
static void float32_code_square(struct card_code *code, uint32_t index)
{
    const uint32_t squares = card_code_parameter(code, 1);
    const struct float32_code_parts value =
        float32_code_at(code, card_code_parameter(code, 2), index);
    const uint32_t zero = float32_code_word(code, 0);
    // What is not above zero has the square zero.
    const uint32_t mantissa = float32_code_widen(
        code, float32_code_pick(code, CARD_WORD, value.negative, zero, value.mantissa));
    const uint32_t magnitude = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, mantissa, mantissa);
    // 2 * field - 150, a word with its sign.
    const uint32_t twice = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, value.field,
                                         value.field);
    const uint32_t field = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, twice,
                                         float32_code_word(code, 150));

    card_code_store(code, CARD_WORD, squares, index,
                    float32_code_make(code, float32_code_false(code), magnitude, field));
}

// float32_square_back(): what comes back, the floats, and their gradients.
static void float32_code_square_back(struct card_code *code, uint32_t index)
{
    const uint32_t back = card_code_parameter(code, 1);
    struct float32_code_parts value = float32_code_at(code, card_code_parameter(code, 2), index);
    const struct float32_code_parts gradient =
        float32_code_at(code, card_code_parameter(code, 3), index);

    // Nothing comes back to what was not above zero.
    value.mantissa = float32_code_pick(code, CARD_WORD, value.negative,
                                       float32_code_word(code, 0), value.mantissa);
    card_code_store(code, CARD_WORD, back, index,
                    float32_code_product(code, value, gradient, 1));
}

// float32_adam(): the weights, the two means, the gradients, and the four
// numbers of the step, in the order in which float32_adam() takes them.
static void float32_code_adam(struct card_code *code, uint32_t index)
{
    const uint32_t weights = card_code_parameter(code, 1);
    const uint32_t first = card_code_parameter(code, 2);
    const uint32_t second = card_code_parameter(code, 3);
    const struct float32_code_parts g =
        float32_code_at(code, card_code_parameter(code, 4), index);
    const struct float32_code_parts rate = float32_code_given(code, 5);
    const struct float32_code_parts first_part = float32_code_given(code, 6);
    const struct float32_code_parts second_part = float32_code_given(code, 7);
    const struct float32_code_parts least = float32_code_given(code, 8);
    const struct float32_code_parts weight = float32_code_at(code, weights, index);
    const struct float32_code_parts mean = float32_code_at(code, first, index);
    const struct float32_code_parts squares = float32_code_at(code, second, index);

    // Each mean goes a part of the way to what the step brings.
    const uint32_t to_mean = float32_code_sum(code, g, float32_code_minus(code, mean));
    const struct float32_code_parts square =
        float32_code_take(code, float32_code_product(code, g, g, 0));
    const uint32_t to_squares = float32_code_sum(code, square,
                                                 float32_code_minus(code, squares));
    const struct float32_code_parts more = float32_code_take(
        code, float32_code_product(code, float32_code_take(code, to_mean), first_part, 0));
    const struct float32_code_parts more_squares = float32_code_take(
        code, float32_code_product(code, float32_code_take(code, to_squares), second_part, 0));
    const uint32_t mean_now = float32_code_sum(code, mean, more);
    const uint32_t squares_now = float32_code_sum(code, squares, more_squares);

    card_code_store(code, CARD_WORD, first, index, mean_now);
    card_code_store(code, CARD_WORD, second, index, squares_now);
    // The weight goes against the mean, by the rate for a mean as large
    // as the root of the mean of the squares.
    const struct float32_code_parts root = float32_code_take(
        code, float32_code_root_of(code, float32_code_take(code, squares_now)));
    const struct float32_code_parts below =
        float32_code_take(code, float32_code_sum(code, root, least));
    const struct float32_code_parts way = float32_code_take(
        code, float32_code_quotient(code, float32_code_take(code, mean_now), below));
    const struct float32_code_parts change =
        float32_code_take(code, float32_code_product(code, way, rate, 0));

    card_code_store(code, CARD_WORD, weights, index,
                    float32_code_sum(code, weight, float32_code_minus(code, change)));
}

// float32_add() of one float of every row with a number: the floats, where
// that float stands in its row, a word for each row, the length of a row,
// and the number. The thread has the row.
static void float32_code_add_at(struct card_code *code, uint32_t index)
{
    const uint32_t floats = card_code_parameter(code, 1);
    const uint32_t at = card_code_parameter(code, 2);
    const uint32_t length = card_code_parameter(code, 3);
    const struct float32_code_parts other = float32_code_given(code, 4);
    const uint32_t within = float32_code_widen(code, card_code_load(code, CARD_WORD, at, index));
    const uint32_t before = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, index, length);
    const uint32_t place = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, before, within);
    const struct float32_code_parts value = float32_code_at(code, floats, place);

    card_code_store(code, CARD_WORD, floats, place, float32_code_sum(code, value, other));
}

// Sums of rows, each added to the sum of those before it by float32_add(),
// from nothing on: the sums, the rows, the numbers of the rows in the
// order in which they are added, a word for each, where the numbers of
// each sum begin among those, a word for each sum and one more at the end,
// and the length of a row. The thread has one float of one sum.
static void float32_code_add_rows(struct card_code *code, uint32_t index)
{
    const uint32_t sums = card_code_parameter(code, 1);
    const uint32_t values = card_code_parameter(code, 2);
    const uint32_t order = card_code_parameter(code, 3);
    const uint32_t starts = card_code_parameter(code, 4);
    const uint32_t length = card_code_parameter(code, 5);
    const uint32_t one = float32_code_word(code, 1);
    const uint32_t row = card_code_two(code, CARD_OP_U_DIV, CARD_WIDE, index, length);
    const uint32_t column = card_code_two(code, CARD_OP_U_MOD, CARD_WIDE, index, length);
    const uint32_t next = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, row,
                                        float32_code_wide(code, 1));
    const uint32_t end = card_code_load(code, CARD_WORD, starts, next);
    const uint32_t at = card_code_variable(code, CARD_WORD);
    const uint32_t sum = card_code_variable(code, CARD_WORD);

    card_code_set(code, at, card_code_load(code, CARD_WORD, starts, row));
    card_code_set(code, sum, float32_code_word(code, 0));
    card_code_loop(code);
    const uint32_t now = card_code_get(code, CARD_WORD, at);

    card_code_while(code, card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, now, end));
    const uint32_t which = float32_code_widen(code, card_code_load(code, CARD_WORD, order, now));
    const uint32_t before = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, which, length);
    const struct float32_code_parts value = float32_code_at(
        code, values, card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, before, column));
    const struct float32_code_parts so_far =
        float32_code_take(code, card_code_get(code, CARD_WORD, sum));

    card_code_set(code, sum, float32_code_sum(code, so_far, value));
    card_code_set(code, at, card_code_two(code, CARD_OP_I_ADD, CARD_WORD, now, one));
    card_code_end(code);
    card_code_store(code, CARD_WORD, sums, index, card_code_get(code, CARD_WORD, sum));
}

// The rows. The functions of float32.h that take rows of floats compute
// something of a row as a whole before they write a float of it: a largest
// exponent, a sum. No such sum depends on the order in which it is added
// up, so the threads of a card share a row out.
//
// A block has 128 >> shift rows, and 2^shift threads for each: a thread
// goes through every 2^shift-th float of its row from its own place among
// those threads on, so that the threads beside each other read the floats
// beside each other, which is what a card reads fastest. Of what the row
// comes to, each thread finds the part of its floats. The parts go into
// words that the block shares, the first thread of the row puts them
// together, and what it makes of the whole comes back to the others
// through such words as well. `shift` is a parameter of the entry: how
// many threads a row is best shared among is up to its length and to the
// card, and changes nothing in what is computed.
struct float32_code_rows {
    // The row of the thread, a wide number, and whether there is one: the
    // last block of a run may have threads for rows beyond the last.
    uint32_t row;
    uint32_t there;
    // The floats that the thread goes through: how many the row has, none
    // where there is no row; the first of them that is the thread's, and
    // how far on its next is; and how many floats lie before the row.
    uint32_t length;
    uint32_t start;
    uint32_t step;
    uint32_t base;
    // The thread in its block, how many threads a row has, and which of
    // them this is, from zero on: words. `group` is the place of the row
    // among those of the block.
    uint32_t thread;
    uint32_t per;
    uint32_t within;
    uint32_t group;
    // Whether the thread is the first of its row, and where the words of
    // the row begin among those that the block shares for its rows.
    uint32_t first;
    uint32_t told;
    // The words that the block shares: a wide number of every thread, as
    // low words and high ones, and FLOAT32_CARD_TOLD words for every row
    // that a block may have.
    uint32_t low;
    uint32_t high;
    uint32_t all;
};

// The rows of an entry, as far as its threads go through them each by
// itself: `count` rows of `length` floats, both wide numbers, shared out as
// `shift` says, a word. What the threads of a row tell each other is not in
// it.
static struct float32_code_rows float32_code_shares(struct card_code *code, uint32_t count,
                                                    uint32_t length, uint32_t shift)
{
    struct float32_code_rows rows = {};
    const uint32_t one = float32_code_word(code, 1);

    rows.thread = card_code_thread(code);
    rows.per = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WORD, one, shift);
    const uint32_t mask = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, rows.per, one);

    rows.within = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, rows.thread, mask);
    rows.group = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WORD, rows.thread, shift);
    const uint32_t groups = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WORD,
                                          float32_code_word(code, FLOAT32_CARD_THREADS), shift);
    const uint32_t block = float32_code_widen(code, card_code_block(code));
    const uint32_t before = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, block,
                                          float32_code_widen(code, groups));

    rows.row = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, before,
                             float32_code_widen(code, rows.group));
    rows.there = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, rows.row, count);
    rows.length = float32_code_pick(code, CARD_WIDE, rows.there, length,
                                    float32_code_wide(code, 0));
    rows.start = float32_code_widen(code, rows.within);
    rows.step = float32_code_widen(code, rows.per);
    rows.base = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, rows.row, length);
    return rows;
}

// The rows of an entry whose threads tell each other of them: the same,
// and the words that the block shares for it.
static struct float32_code_rows float32_code_rows(struct card_code *code, uint32_t count,
                                                  uint32_t length, uint32_t shift)
{
    const uint32_t zero = float32_code_word(code, 0);
    struct float32_code_rows rows = float32_code_shares(code, count, length, shift);

    rows.first = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, rows.within, zero);
    rows.told = card_code_two(code, CARD_OP_I_MUL, CARD_WORD, rows.group,
                              float32_code_word(code, FLOAT32_CARD_TOLD));
    rows.low = card_code_shared(code, FLOAT32_CARD_THREADS);
    rows.high = card_code_shared(code, FLOAT32_CARD_THREADS);
    rows.all = card_code_shared(code, FLOAT32_CARD_TOLD * FLOAT32_CARD_ROWS);
    return rows;
}

// A loop over the floats of a row that are the thread's: float32_code_each()
// begins it and gives the place of a float among all floats of the rows,
// and float32_code_next() goes on to the next and ends it.
struct float32_code_each {
    uint32_t at;
    uint32_t now;
    uint32_t step;
    // The place of the float.
    uint32_t place;
};

static struct float32_code_each float32_code_each(struct card_code *code,
                                                  const struct float32_code_rows *rows)
{
    struct float32_code_each each = {.at = card_code_variable(code, CARD_WIDE),
                                     .step = rows->step};

    card_code_set(code, each.at, rows->start);
    card_code_loop(code);
    each.now = card_code_get(code, CARD_WIDE, each.at);
    card_code_while(code,
                    card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, each.now, rows->length));
    each.place = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, rows->base, each.now);
    return each;
}

static void float32_code_next(struct card_code *code, struct float32_code_each each)
{
    card_code_set(code, each.at,
                  card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, each.now, each.step));
    card_code_end(code);
}

// What a thread found of its row, a wide number, goes to where the first
// thread of the row finds it: every thread of the block has passed here
// before one goes on.
static void float32_code_give(struct card_code *code, const struct float32_code_rows *rows,
                              uint32_t part)
{
    const uint32_t above = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, part,
                                         float32_code_word(code, 32));

    card_code_shared_store(code, rows->low, rows->thread, float32_code_low(code, part));
    card_code_shared_store(code, rows->high, rows->thread, float32_code_low(code, above));
    card_code_barrier(code);
}

// What the threads of a row gave, put together by the first of them: their
// sum, or with `largest` the largest, as numbers without a sign.
static uint32_t float32_code_gather(struct card_code *code,
                                    const struct float32_code_rows *rows, bool largest)
{
    const uint32_t one = float32_code_word(code, 1);
    const uint32_t whole = card_code_variable(code, CARD_WIDE);
    const uint32_t at = card_code_variable(code, CARD_WORD);

    card_code_set(code, whole, float32_code_wide(code, 0));
    card_code_set(code, at, float32_code_word(code, 0));
    card_code_loop(code);
    const uint32_t now = card_code_get(code, CARD_WORD, at);

    card_code_while(code, card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, now, rows->per));
    const uint32_t from = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, rows->thread, now);
    const uint32_t lower = float32_code_widen(code, card_code_shared_load(code, rows->low, from));
    const uint32_t upper = float32_code_widen(code,
                                              card_code_shared_load(code, rows->high, from));
    const uint32_t raised = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, upper,
                                          float32_code_word(code, 32));
    const uint32_t part = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WIDE, raised, lower);
    const uint32_t held = card_code_get(code, CARD_WIDE, whole);

    if (largest) {
        const uint32_t more = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, part, held);

        card_code_set(code, whole, float32_code_pick(code, CARD_WIDE, more, part, held));
    } else {
        card_code_set(code, whole, card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, held, part));
    }
    card_code_set(code, at, card_code_two(code, CARD_OP_I_ADD, CARD_WORD, now, one));
    card_code_end(code);
    return card_code_get(code, CARD_WIDE, whole);
}

// One of the words that the first thread of a row tells the others, and
// what a thread is told.
static void float32_code_tell(struct card_code *code, const struct float32_code_rows *rows,
                              uint32_t which, uint32_t word)
{
    card_code_shared_store(code, rows->all,
                           card_code_two(code, CARD_OP_I_ADD, CARD_WORD, rows->told,
                                         float32_code_word(code, which)),
                           word);
}

static uint32_t float32_code_told(struct card_code *code, const struct float32_code_rows *rows,
                                  uint32_t which)
{
    return card_code_shared_load(code, rows->all,
                                 card_code_two(code, CARD_OP_I_ADD, CARD_WORD, rows->told,
                                               float32_code_word(code, which)));
}

// What float32_norm() makes of a vector as a whole: the root r that every
// mantissa is multiplied by, the power of two h of that, and whether the
// vector is zeros.
struct float32_code_whole {
    uint32_t root;
    uint32_t h;
    uint32_t nothing;
};

// That, from the sum S of the squares and the length of the vector, wide
// numbers.
static struct float32_code_whole float32_code_whole(struct card_code *code, uint32_t total,
                                                    uint32_t length)
{
    const uint32_t one = float32_code_word(code, 1);
    const uint32_t nothing = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, total,
                                           float32_code_wide(code, 0));
    // A vector of zeros is not divided by: the least sum of another
    // vector stands in, and nothing is made of the result.
    const uint32_t safe = float32_code_pick(code, CARD_WIDE, nothing,
                                            float32_code_wide(code, UINT64_C(1) << 46), total);
    const uint32_t total_bits = card_code_two(code, CARD_OP_I_ADD, CARD_WORD,
                                              float32_code_top(code, safe), one);
    const uint32_t length_top = card_code_top(code, float32_code_low(code, length));
    const uint32_t length_bits = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, length_top, one);
    // Q, the length with 63 bits over the upper 32 bits of S.
    const uint32_t up = card_code_two(code, CARD_OP_I_SUB, CARD_WORD,
                                      float32_code_word(code, 63), length_bits);
    const uint32_t raised = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, length,
                                          up);
    const uint32_t down = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, total_bits,
                                        float32_code_word(code, 32));
    const uint32_t by = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, safe, down);
    const uint32_t quotient = card_code_two(code, CARD_OP_U_DIV, CARD_WIDE, raised, by);
    // k, a word with its sign, and r, the root of Q with an even exponent.
    const uint32_t bits = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, length_bits, total_bits);
    const uint32_t k = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, bits,
                                     float32_code_word(code, 31));
    const uint32_t odd = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, k, one);
    const uint32_t more = card_code_two(code, CARD_OP_I_SUB, CARD_WORD,
                                        float32_code_word(code, 32), odd);
    const uint32_t under = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, quotient,
                                         more);
    const uint32_t root = float32_code_root(code, under);
    // h = (k - 32 + odd) / 2: what is halved is even.
    const uint32_t lowered = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, k,
                                           float32_code_word(code, 32));
    const uint32_t even = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, lowered, odd);
    const uint32_t h = card_code_two(code, CARD_OP_SHIFT_RIGHT_ARITHMETIC, CARD_WORD, even, one);

    return (struct float32_code_whole){root, h, nothing};
}

// float32_norm(): the number of the vectors and their length, the normed
// floats, the scales or zero where none are asked for, the floats, and how
// the vectors are shared out.
static void float32_code_norm(struct card_code *code)
{
    const uint32_t count = card_code_parameter(code, 0);
    const uint32_t length = card_code_parameter(code, 1);
    const uint32_t normed = card_code_parameter(code, 2);
    const uint32_t scales = card_code_parameter(code, 3);
    const uint32_t values = card_code_parameter(code, 4);
    const uint32_t shift = float32_code_low(code, card_code_parameter(code, 5));
    const struct float32_code_rows rows = float32_code_rows(code, count, length, shift);
    const uint32_t zero = float32_code_word(code, 0);
    const uint32_t top = card_code_variable(code, CARD_WORD);
    const uint32_t total = card_code_variable(code, CARD_WIDE);

    // The largest exponent of the vector.
    card_code_set(code, top, zero);
    const struct float32_code_each fields = float32_code_each(code, &rows);
    const struct float32_code_parts looked = float32_code_at(code, values, fields.place);
    const uint32_t held = card_code_get(code, CARD_WORD, top);
    const uint32_t above = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, looked.field,
                                         held);

    card_code_set(code, top, float32_code_pick(code, CARD_WORD, above, looked.field, held));
    float32_code_next(code, fields);
    float32_code_give(code, &rows, float32_code_widen(code, card_code_get(code, CARD_WORD, top)));
    card_code_if(code, rows.first);
    const uint32_t largest = float32_code_gather(code, &rows, true);

    float32_code_tell(code, &rows, 0, float32_code_low(code, largest));
    card_code_end(code);
    card_code_barrier(code);
    const uint32_t most = float32_code_told(code, &rows, 0);

    // S: the squares of the mantissas, each shifted down by twice what its
    // exponent lies below the largest. One that would be shifted by 48
    // bits or more is zero, and no shift is by more bits than a number
    // has, whatever is chosen afterwards.
    card_code_set(code, total, float32_code_wide(code, 0));
    const struct float32_code_each squares = float32_code_each(code, &rows);
    const struct float32_code_parts squared = float32_code_at(code, values, squares.place);
    const uint32_t down = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, most, squared.field);
    const uint32_t wide = float32_code_widen(code, squared.mantissa);
    const uint32_t square = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, wide, wide);
    const uint32_t near = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, down,
                                        float32_code_word(code, 24));
    const uint32_t twice = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, down, down);
    const uint32_t by = float32_code_pick(code, CARD_WORD, near, twice, zero);
    const uint32_t shifted = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, square,
                                           by);
    const uint32_t term = float32_code_pick(code, CARD_WIDE, near, shifted,
                                            float32_code_wide(code, 0));

    card_code_set(code, total,
                  card_code_two(code, CARD_OP_I_ADD, CARD_WIDE,
                                card_code_get(code, CARD_WIDE, total), term));
    float32_code_next(code, squares);
    float32_code_give(code, &rows, card_code_get(code, CARD_WIDE, total));
    card_code_if(code, rows.first);
    const struct float32_code_whole made =
        float32_code_whole(code, float32_code_gather(code, &rows, false), length);

    float32_code_tell(code, &rows, 1, made.root);
    float32_code_tell(code, &rows, 2, made.h);
    // The scale: r with its power of two, and zero for a vector of zeros.
    const uint32_t wanted = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, scales,
                                          float32_code_wide(code, 0));

    card_code_if(code, card_code_two(code, CARD_OP_LOGICAL_AND, CARD_BOOL, rows.there, wanted));
    const uint32_t under = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, made.h, most);
    const uint32_t scale_field = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, under,
                                               float32_code_word(code, 300));
    const uint32_t wide_root = float32_code_widen(code, made.root);
    const uint32_t scale = float32_code_make(code, float32_code_false(code), wide_root,
                                             scale_field);

    card_code_store(code, CARD_WORD, scales, rows.row,
                    float32_code_pick(code, CARD_WORD, made.nothing, zero, scale));
    card_code_end(code);
    card_code_end(code);
    card_code_barrier(code);
    const uint32_t root = float32_code_widen(code, float32_code_told(code, &rows, 1));
    const uint32_t h = float32_code_told(code, &rows, 2);

    // An output: its mantissa times r, with the power of two that makes it
    // the float over the root. In a vector of zeros every mantissa is
    // nothing, and so is every output, whatever stands for r.
    const struct float32_code_each outputs = float32_code_each(code, &rows);
    const struct float32_code_parts value = float32_code_at(code, values, outputs.place);
    const uint32_t magnitude = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE,
                                             float32_code_widen(code, value.mantissa), root);
    const uint32_t raised = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, h, value.field);
    const uint32_t lowered = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, raised, most);
    const uint32_t field = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, lowered,
                                         float32_code_word(code, 150));

    card_code_store(code, CARD_WORD, normed, outputs.place,
                    float32_code_make(code, value.negative, magnitude, field));
    float32_code_next(code, outputs);
}

// The cosine and the sine of an angle as float32_turn() takes them: each a
// magnitude in units of 2^-32, a wide number, and whether it is below
// zero.
struct float32_code_angle {
    uint32_t cosine;
    uint32_t sine;
    uint32_t cosine_negative;
    uint32_t sine_negative;
};

// A step of a series from its last term on: a number of the series less
// the product of the square with what the later terms came to, which is
// cut off below 2^-32.
static uint32_t float32_code_term(struct card_code *code, uint64_t number, uint32_t square,
                                  uint32_t later)
{
    const uint32_t product = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, square, later);
    const uint32_t cut = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, product,
                                       float32_code_word(code, 32));

    return card_code_two(code, CARD_OP_I_SUB, CARD_WIDE, float32_code_wide(code, number), cut);
}

// Those of an angle that is given as a part of a turn in units of 2^-64, a
// wide number: float32_angle().
static struct float32_code_angle float32_code_angle(struct card_code *code, uint32_t phase)
{
    struct float32_code_angle angle;
    const uint32_t zero = float32_code_word(code, 0);
    const uint32_t one = float32_code_word(code, 1);
    const uint32_t u = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, phase,
                                     float32_code_word(code, 32));
    const uint32_t above = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, u,
                                         float32_code_word(code, 29));
    const uint32_t eighth = float32_code_low(code, above);
    // How far into its eighth the angle lies, in units of 2^-31 of the
    // eighth, which leaves room for the square of one; from the other end
    // of it in every second eighth.
    const uint32_t inside = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WIDE, u,
                                          float32_code_wide(code, (UINT64_C(1) << 29) - 1));
    const uint32_t into = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, inside,
                                        float32_code_word(code, 2));
    const uint32_t other = card_code_two(code, CARD_OP_I_SUB, CARD_WIDE,
                                         float32_code_wide(code, UINT64_C(1) << 31), into);
    const uint32_t last = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, eighth, one);
    const uint32_t odd = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, last, zero);
    const uint32_t t = float32_code_pick(code, CARD_WIDE, odd, other, into);
    const uint32_t squared = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, t, t);
    const uint32_t square = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, squared,
                                          float32_code_word(code, 30));
    uint32_t sine = float32_code_wide(code, float32_sine[5]);
    uint32_t cosine = float32_code_wide(code, float32_cosine[4]);

    for (size_t term = 5; term-- > 0;) {
        sine = float32_code_term(code, float32_sine[term], square, sine);
    }
    const uint32_t whole = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, t, sine);

    sine = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, whole,
                         float32_code_word(code, 31));
    for (size_t term = 4; term-- > 0;) {
        cosine = float32_code_term(code, float32_cosine[term], square, cosine);
    }
    cosine = float32_code_term(code, UINT64_C(1) << 32, square, cosine);
    // In the eighths around a quarter and around three quarters of a turn
    // the sine of the angle is the cosine of t eighths, and the other way
    // round. Those are the eighths one, two, five and six: the ones whose
    // number, with one more, has the bit of two set.
    const uint32_t next = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, eighth, one);
    const uint32_t second = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, next,
                                          float32_code_word(code, 2));
    const uint32_t across = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, second, zero);
    // The cosine is below zero from the eighth two to the eighth five, and
    // the sine from the eighth four on.
    const uint32_t from = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, eighth,
                                        float32_code_word(code, 2));

    angle.cosine = float32_code_pick(code, CARD_WIDE, across, sine, cosine);
    angle.sine = float32_code_pick(code, CARD_WIDE, across, cosine, sine);
    angle.cosine_negative = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, from,
                                          float32_code_word(code, 4));
    angle.sine_negative = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, eighth,
                                        float32_code_word(code, 3));
    return angle;
}

// One of the two products that an output of a turn is made of, a wide
// number with its sign: float32_times().
static uint32_t float32_code_times(struct card_code *code, struct float32_code_parts parts,
                                   uint32_t factor, uint32_t negative, uint32_t top)
{
    const uint32_t down = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, top, parts.field);
    // A product that would be shifted by 64 bits or more is zero, and is
    // not shifted.
    const uint32_t near = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, down,
                                        float32_code_word(code, 64));
    const uint32_t by = float32_code_pick(code, CARD_WORD, near, down,
                                          float32_code_word(code, 0));
    const uint32_t wide = float32_code_widen(code, parts.mantissa);
    const uint32_t product = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, wide, factor);
    const uint32_t shifted = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, product,
                                           by);
    const uint32_t cut = float32_code_pick(code, CARD_WIDE, near, shifted,
                                           float32_code_wide(code, 0));
    const uint32_t minus = card_code_two(code, CARD_OP_LOGICAL_NOT_EQUAL, CARD_BOOL,
                                         parts.negative, negative);

    return float32_code_signed(code, cut, minus);
}

// float32_turn(): the number of the vectors and their length, the turned
// floats, the floats, the place of the first vector, after how many
// vectors the places begin again, whether the turn goes back, and how the
// vectors are shared out. The threads share a vector out by its pairs, and
// a vector has 32 threads at least: then every pair of a thread is the same
// pair of its head, and the thread turns them all by one angle.
static void float32_code_turn(struct card_code *code)
{
    const uint32_t count = card_code_parameter(code, 0);
    const uint32_t length = card_code_parameter(code, 1);
    const uint32_t turned = card_code_parameter(code, 2);
    const uint32_t values = card_code_parameter(code, 3);
    const uint32_t first = card_code_parameter(code, 4);
    const uint32_t period = card_code_parameter(code, 5);
    const uint32_t back = card_code_parameter(code, 6);
    const uint32_t shift = float32_code_low(code, card_code_parameter(code, 7));
    const uint32_t one = float32_code_word(code, 1);
    const uint32_t pairs = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, length,
                                         one);
    const struct float32_code_rows rows = float32_code_shares(code, count, pairs, shift);
    uint32_t words[FLOAT32_HEAD];

    // T[i], each as its low word and its high one: two words for every
    // pair of a head.
    for (size_t pair = 0; pair < FLOAT32_HEAD / 2; pair++) {
        words[2 * pair] = (uint32_t)float32_turns[pair];
        words[2 * pair + 1] = (uint32_t)(float32_turns[pair] >> 32);
    }
    const uint32_t turns = card_code_table(code, words, FLOAT32_HEAD);
    const uint32_t pair = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, rows.within,
                                        float32_code_word(code, FLOAT32_HEAD / 2 - 1));
    const uint32_t lower_at = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WORD, pair,
                                            one);
    const uint32_t upper_at = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WORD, lower_at, one);
    const uint32_t lower = float32_code_widen(code, card_code_table_load(code, turns, lower_at));
    const uint32_t upper = float32_code_widen(code, card_code_table_load(code, turns, upper_at));
    const uint32_t raised = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, upper,
                                          float32_code_word(code, 32));
    const uint32_t turn = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WIDE, raised, lower);
    // The place at which the vector stands, and of the product with T[i]
    // the lowest 64 bits.
    const uint32_t round = card_code_two(code, CARD_OP_U_MOD, CARD_WIDE, rows.row, period);
    const uint32_t place = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, first, round);
    const uint32_t phase = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, place, turn);
    struct float32_code_angle angle = float32_code_angle(code, phase);
    const uint32_t reversed = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, back,
                                            float32_code_wide(code, 0));

    angle.sine_negative = card_code_two(code, CARD_OP_LOGICAL_NOT_EQUAL, CARD_BOOL,
                                        angle.sine_negative, reversed);
    // The pairs of the thread: the floats 2i and 2i + 1 of the vector for
    // each pair i that is its own.
    const struct float32_code_each each = float32_code_each(code, &rows);
    const uint32_t even = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, each.place,
                                        one);
    const uint32_t odd = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WIDE, even,
                                       float32_code_wide(code, 1));
    const struct float32_code_parts a = float32_code_at(code, values, even);
    const struct float32_code_parts b = float32_code_at(code, values, odd);
    const uint32_t above = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, b.field,
                                         a.field);
    const uint32_t top = float32_code_pick(code, CARD_WORD, above, b.field, a.field);
    const uint32_t a_cosine = float32_code_times(code, a, angle.cosine, angle.cosine_negative,
                                                 top);
    const uint32_t a_sine = float32_code_times(code, a, angle.sine, angle.sine_negative, top);
    const uint32_t b_cosine = float32_code_times(code, b, angle.cosine, angle.cosine_negative,
                                                 top);
    const uint32_t b_sine = float32_code_times(code, b, angle.sine, angle.sine_negative, top);
    // The products count in units of 2^-32 of the mantissas.
    const uint32_t field = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, top,
                                         float32_code_word(code, 32));
    const uint32_t x = card_code_two(code, CARD_OP_I_SUB, CARD_WIDE, a_cosine, b_sine);
    const uint32_t y = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, a_sine, b_cosine);

    card_code_store(code, CARD_WORD, turned, even, float32_code_make_signed(code, x, field));
    card_code_store(code, CARD_WORD, turned, odd, float32_code_make_signed(code, y, field));
    float32_code_next(code, each);
}

// A float times 2^power in units of 2^-26, cut off toward zero and no
// further from zero than 2^62 of them, a wide number with its sign:
// float32_fixed(). The power is a word with its sign.
static uint32_t float32_code_fixed(struct card_code *code, struct float32_code_parts parts,
                                   uint32_t power)
{
    // parts.field + power - 124, a word with its sign.
    const uint32_t raised = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, parts.field, power);
    const uint32_t up = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, raised,
                                      float32_code_word(code, 124));
    const uint32_t near = card_code_two(code, CARD_OP_S_LESS_THAN, CARD_BOOL, up,
                                        float32_code_word(code, 39));
    const uint32_t above = card_code_two(code, CARD_OP_S_GREATER_THAN, CARD_BOOL, up,
                                         float32_code_word(code, (uint32_t)-24));
    const uint32_t some = card_code_two(code, CARD_OP_LOGICAL_AND, CARD_BOOL, near, above);
    // The mantissa at the top of 63 bits comes down to its place, and what
    // is below a unit falls off. One that has no place there is not
    // shifted. A zero has the field zero, which with a power of two of 64
    // at most is near, and not above.
    const uint32_t down = card_code_two(code, CARD_OP_I_SUB, CARD_WORD,
                                        float32_code_word(code, 39), up);
    const uint32_t by = float32_code_pick(code, CARD_WORD, some, down,
                                          float32_code_word(code, 0));
    const uint32_t wide = float32_code_widen(code, parts.mantissa);
    const uint32_t top = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, wide,
                                       float32_code_word(code, 39));
    const uint32_t cut = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, top, by);
    const uint32_t under = float32_code_pick(code, CARD_WIDE, some, cut,
                                             float32_code_wide(code, 0));
    const uint32_t magnitude = float32_code_pick(code, CARD_WIDE, near, under,
                                                 float32_code_wide(code, UINT64_C(1) << 62));

    return float32_code_signed(code, magnitude, parts.negative);
}

// e to the power of minus a number that is given in units of 2^-26, in
// units of 2^-32, both wide numbers: float32_power(). `powers` is the
// table P.
static uint32_t float32_code_power(struct card_code *code, uint32_t powers, uint32_t below)
{
    // The number times log2 e, in units of 2^-57: its whole part, the
    // eight bits below that, and 32 of the bits below those. Of a number
    // from the end on the product says nothing, and nothing is made of it.
    const uint32_t product = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, below,
                                           float32_code_wide(code, FLOAT32_LOG2_E));
    const uint32_t above = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, product,
                                         float32_code_word(code, 57));
    const uint32_t whole = float32_code_low(code, above);
    const uint32_t lower = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, product,
                                         float32_code_word(code, 17));
    const uint32_t rest = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WIDE, lower,
                                        float32_code_wide(code, 0xffffffff));
    const uint32_t scaled = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, rest,
                                          float32_code_wide(code, FLOAT32_LN_2));
    const uint32_t w = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, scaled,
                                     float32_code_word(code, 40));
    // 1 - w + w^2 / 2, in units of 2^-32.
    const uint32_t less = card_code_two(code, CARD_OP_I_SUB, CARD_WIDE,
                                        float32_code_wide(code, UINT64_C(1) << 32), w);
    const uint32_t square = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, w, w);
    const uint32_t half = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, square,
                                        float32_code_word(code, 33));
    const uint32_t factor = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, less, half);
    const uint32_t middle = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, product,
                                          float32_code_word(code, 49));
    const uint32_t index = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WIDE, middle,
                                         float32_code_wide(code, 255));
    const uint32_t entry = float32_code_widen(code, card_code_table_load(code, powers, index));
    const uint32_t raised = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, entry, factor);
    const uint32_t part = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, raised,
                                        float32_code_word(code, 31));
    // One at most, in 33 bits: nothing is left of it from there on, and it
    // is not shifted by more.
    const uint32_t near = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, whole,
                                        float32_code_word(code, 33));
    const uint32_t by = float32_code_pick(code, CARD_WORD, near, whole,
                                          float32_code_word(code, 0));
    const uint32_t shifted = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, part,
                                           by);
    const uint32_t within = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, below,
                                          float32_code_wide(code, FLOAT32_POWER_END));
    const uint32_t some = card_code_two(code, CARD_OP_LOGICAL_AND, CARD_BOOL, near, within);

    return float32_code_pick(code, CARD_WIDE, some, shifted, float32_code_wide(code, 0));
}

// The score at a place as float32_softmax() counts it, float32_fixed() of
// the float, with the bit of its sign turned over: so the numbers stand to
// each other without a sign as the scores do with theirs, and what one
// lies below another is the same.
static uint32_t float32_code_score(struct card_code *code, uint32_t scores, uint32_t place,
                                   uint32_t power)
{
    const uint32_t fixed = float32_code_fixed(code, float32_code_at(code, scores, place), power);

    return card_code_two(code, CARD_OP_BITWISE_XOR, CARD_WIDE, fixed,
                         float32_code_wide(code, UINT64_C(1) << 63));
}

// The rows with the floats that float32_softmax() takes of each: all of
// them, or where `causal`, a wide number, is not zero, the first
// row % length + 1.
static struct float32_code_rows float32_code_had(struct card_code *code,
                                                 const struct float32_code_rows *rows,
                                                 uint32_t length, uint32_t causal)
{
    struct float32_code_rows had = *rows;
    const uint32_t zero = float32_code_wide(code, 0);
    const uint32_t before = card_code_two(code, CARD_OP_U_MOD, CARD_WIDE, rows->row, length);
    const uint32_t first = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, before,
                                         float32_code_wide(code, 1));
    const uint32_t part = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, causal, zero);
    const uint32_t taken = float32_code_pick(code, CARD_WIDE, part, first, length);

    had.length = float32_code_pick(code, CARD_WIDE, rows->there, taken, zero);
    return had;
}

// Zeros for the floats of a row that come after those that a loop went
// through: the thread goes on from where that loop ended, to the end of
// its row.
static void float32_code_zeros(struct card_code *code, const struct float32_code_rows *rows,
                               struct float32_code_each done, uint32_t floats)
{
    struct float32_code_rows rest = *rows;

    rest.start = card_code_get(code, CARD_WIDE, done.at);
    const struct float32_code_each each = float32_code_each(code, &rest);

    card_code_store(code, CARD_WORD, floats, each.place, float32_code_word(code, 0));
    float32_code_next(code, each);
}

// float32_softmax(): the number of the rows and their length, the shares,
// the scores, the power of two that the scores are taken times, whether a
// row has only the first of its scores, and how the rows are shared out.
static void float32_code_softmax(struct card_code *code)
{
    const uint32_t count = card_code_parameter(code, 0);
    const uint32_t length = card_code_parameter(code, 1);
    const uint32_t shares = card_code_parameter(code, 2);
    const uint32_t scores = card_code_parameter(code, 3);
    const uint32_t power = float32_code_low(code, card_code_parameter(code, 4));
    const uint32_t causal = card_code_parameter(code, 5);
    const uint32_t shift = float32_code_low(code, card_code_parameter(code, 6));
    const struct float32_code_rows rows = float32_code_rows(code, count, length, shift);
    const struct float32_code_rows had = float32_code_had(code, &rows, length, causal);
    const uint32_t powers = card_code_table(code, float32_powers,
                                            sizeof float32_powers / sizeof(uint32_t));
    const uint32_t half = float32_code_word(code, 32);
    const uint32_t top = card_code_variable(code, CARD_WIDE);
    const uint32_t total = card_code_variable(code, CARD_WIDE);

    // The largest score of the row. A thread that has none of the scores
    // gives the least number that there is.
    card_code_set(code, top, float32_code_wide(code, 0));
    const struct float32_code_each looked = float32_code_each(code, &had);
    const uint32_t seen = float32_code_score(code, scores, looked.place, power);
    const uint32_t held = card_code_get(code, CARD_WIDE, top);
    const uint32_t more = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, seen, held);

    card_code_set(code, top, float32_code_pick(code, CARD_WIDE, more, seen, held));
    float32_code_next(code, looked);
    float32_code_give(code, &rows, card_code_get(code, CARD_WIDE, top));
    card_code_if(code, rows.first);
    const uint32_t largest = float32_code_gather(code, &rows, true);
    const uint32_t upper = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, largest,
                                         half);

    float32_code_tell(code, &rows, 0, float32_code_low(code, largest));
    float32_code_tell(code, &rows, 1, float32_code_low(code, upper));
    card_code_end(code);
    card_code_barrier(code);
    const uint32_t told_low = float32_code_widen(code, float32_code_told(code, &rows, 0));
    const uint32_t told_high = float32_code_widen(code, float32_code_told(code, &rows, 1));
    const uint32_t raised = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, told_high,
                                          half);
    const uint32_t most = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WIDE, raised, told_low);

    // The sum of the powers of the row.
    card_code_set(code, total, float32_code_wide(code, 0));
    const struct float32_code_each summed = float32_code_each(code, &had);
    const uint32_t score = float32_code_score(code, scores, summed.place, power);
    const uint32_t below = card_code_two(code, CARD_OP_I_SUB, CARD_WIDE, most, score);
    const uint32_t term = float32_code_power(code, powers, below);

    card_code_set(code, total,
                  card_code_two(code, CARD_OP_I_ADD, CARD_WIDE,
                                card_code_get(code, CARD_WIDE, total), term));
    float32_code_next(code, summed);
    float32_code_give(code, &rows, card_code_get(code, CARD_WIDE, total));
    card_code_if(code, rows.first);
    // R: 2^62 over the upper 32 bits of the sum. Threads without a row gave
    // no powers: the least sum of a row stands in for theirs, and nothing
    // is made of what comes of it.
    const uint32_t sum = float32_code_gather(code, &rows, false);
    const uint32_t nothing = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, sum,
                                           float32_code_wide(code, 0));
    const uint32_t safe = float32_code_pick(code, CARD_WIDE, nothing,
                                            float32_code_wide(code, UINT64_C(1) << 32), sum);
    const uint32_t sum_top = float32_code_top(code, safe);
    const uint32_t bits = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, sum_top,
                                        float32_code_word(code, 1));
    const uint32_t down = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, bits, half);
    const uint32_t by = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, safe, down);
    const uint32_t reciprocal = card_code_two(code, CARD_OP_U_DIV, CARD_WIDE,
                                              float32_code_wide(code, UINT64_C(1) << 62), by);

    // R is 2^31 at most, a word. It and the bits of the sum go where the
    // largest score was told, which every thread has taken by now.
    float32_code_tell(code, &rows, 0, float32_code_low(code, reciprocal));
    float32_code_tell(code, &rows, 1, bits);
    card_code_end(code);
    card_code_barrier(code);
    const uint32_t over = float32_code_widen(code, float32_code_told(code, &rows, 0));
    const uint32_t told_bits = float32_code_told(code, &rows, 1);
    const uint32_t field = card_code_two(code, CARD_OP_I_SUB, CARD_WORD,
                                         float32_code_word(code, 120), told_bits);

    // A share: its power times R, with the power of two that makes R one
    // over the sum.
    const struct float32_code_each outputs = float32_code_each(code, &had);
    const uint32_t own = float32_code_score(code, scores, outputs.place, power);
    const uint32_t under = card_code_two(code, CARD_OP_I_SUB, CARD_WIDE, most, own);
    const uint32_t share = float32_code_power(code, powers, under);
    const uint32_t magnitude = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, share, over);

    card_code_store(code, CARD_WORD, shares, outputs.place,
                    float32_code_make(code, float32_code_false(code), magnitude, field));
    float32_code_next(code, outputs);
    float32_code_zeros(code, &rows, outputs, shares);
}

// The float nearest to a sum of products over a count: float32_mean(). The
// sum is a wide number with its sign, in units of 2^(field - 150), and the
// count is a wide number that is not zero.
static uint32_t float32_code_mean(struct card_code *code, uint32_t total, uint32_t field,
                                  uint32_t count)
{
    const uint32_t zero = float32_code_wide(code, 0);
    const uint32_t one = float32_code_wide(code, 1);
    const uint32_t negative = card_code_two(code, CARD_OP_S_LESS_THAN, CARD_BOOL, total, zero);
    const uint32_t other = card_code_two(code, CARD_OP_I_SUB, CARD_WIDE, zero, total);
    const uint32_t magnitude = float32_code_pick(code, CARD_WIDE, negative, other, total);
    const uint32_t nothing = card_code_two(code, CARD_OP_I_EQUAL, CARD_BOOL, magnitude, zero);
    // With its highest bit at the top of 64 bits the sum is divided to a
    // quotient of 48 bits at least; nothing has no such bit, and one
    // stands in for it.
    const uint32_t safe = float32_code_pick(code, CARD_WIDE, nothing, one, magnitude);
    const uint32_t top = float32_code_top(code, safe);
    const uint32_t up = card_code_two(code, CARD_OP_I_SUB, CARD_WORD,
                                      float32_code_word(code, 63), top);
    const uint32_t raised = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, safe, up);
    const uint32_t whole = card_code_two(code, CARD_OP_U_DIV, CARD_WIDE, raised, count);
    // What the division leaves over, the rounding has to know only that it
    // is there.
    const uint32_t back = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, whole, count);
    const uint32_t left = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, back, raised);
    const uint32_t quotient = card_code_two(code, CARD_OP_BITWISE_OR, CARD_WIDE, whole,
                                            float32_code_pick(code, CARD_WIDE, left, one, zero));
    const uint32_t made = float32_code_make(
        code, negative, quotient, card_code_two(code, CARD_OP_I_SUB, CARD_WORD, field, up));

    return float32_code_pick(code, CARD_WORD, nothing, float32_code_word(code, 0), made);
}

// The mean of the products of the floats of two arrays, row by row, as
// float32_norm_back() takes it: the bits of the float nearest to the sum
// of the products over `count`, which every thread of a row is told. With
// no count it is the float nearest to the sum itself, which is what
// float32_softmax_back() takes.
static uint32_t float32_code_along(struct card_code *code, const struct float32_code_rows *rows,
                                   uint32_t a, uint32_t b, uint32_t count)
{
    const uint32_t zero = float32_code_word(code, 0);
    const uint32_t top = card_code_variable(code, CARD_WORD);
    const uint32_t sum = card_code_variable(code, CARD_WIDE);

    // E: the largest exponent of a product that is not zero, as the sum of
    // the fields of its two floats.
    card_code_set(code, top, zero);
    const struct float32_code_each fields = float32_code_each(code, rows);
    const struct float32_code_parts left = float32_code_at(code, a, fields.place);
    const struct float32_code_parts right = float32_code_at(code, b, fields.place);
    const uint32_t some = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, left.field, zero);
    const uint32_t both = card_code_two(
        code, CARD_OP_LOGICAL_AND, CARD_BOOL, some,
        card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, right.field, zero));
    const uint32_t together = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, left.field,
                                            right.field);
    const uint32_t of_product = float32_code_pick(code, CARD_WORD, both, together, zero);
    const uint32_t held = card_code_get(code, CARD_WORD, top);
    const uint32_t above = card_code_two(code, CARD_OP_U_GREATER_THAN, CARD_BOOL, of_product,
                                         held);

    card_code_set(code, top, float32_code_pick(code, CARD_WORD, above, of_product, held));
    float32_code_next(code, fields);
    float32_code_give(code, rows, float32_code_widen(code, card_code_get(code, CARD_WORD, top)));
    card_code_if(code, rows->first);
    const uint32_t largest = float32_code_gather(code, rows, true);

    float32_code_tell(code, rows, 0, float32_code_low(code, largest));
    card_code_end(code);
    card_code_barrier(code);
    const uint32_t most = float32_code_told(code, rows, 0);

    // S: the products of the mantissas, each shifted down by ten bits and
    // by what its exponent lies below E, with its sign. One that would be
    // shifted by 48 bits or more is zero, and so is the product with a
    // zero, whose exponent may lie anywhere.
    card_code_set(code, sum, float32_code_wide(code, 0));
    const struct float32_code_each products = float32_code_each(code, rows);
    const struct float32_code_parts y = float32_code_at(code, a, products.place);
    const struct float32_code_parts g = float32_code_at(code, b, products.place);
    const uint32_t wide = float32_code_widen(code, y.mantissa);
    const uint32_t product = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, wide,
                                           float32_code_widen(code, g.mantissa));
    const uint32_t of_both = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, y.field, g.field);
    const uint32_t below = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, most, of_both);
    const uint32_t down = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, below,
                                        float32_code_word(code, 10));
    const uint32_t near = card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, down,
                                        float32_code_word(code, 48));
    const uint32_t by = float32_code_pick(code, CARD_WORD, near, down, zero);
    const uint32_t shifted = card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, product,
                                           by);
    const uint32_t term = float32_code_pick(code, CARD_WIDE, near, shifted,
                                            float32_code_wide(code, 0));
    const uint32_t negative = card_code_two(code, CARD_OP_LOGICAL_NOT_EQUAL, CARD_BOOL,
                                            y.negative, g.negative);
    const uint32_t signed_term = float32_code_signed(code, term, negative);

    card_code_set(code, sum,
                  card_code_two(code, CARD_OP_I_ADD, CARD_WIDE,
                                card_code_get(code, CARD_WIDE, sum), signed_term));
    float32_code_next(code, products);
    float32_code_give(code, rows, card_code_get(code, CARD_WIDE, sum));
    card_code_if(code, rows->first);
    const uint32_t total = float32_code_gather(code, rows, false);
    const uint32_t field = card_code_two(code, CARD_OP_I_SUB, CARD_WORD, most,
                                         float32_code_word(code, 140));

    float32_code_tell(code, rows, 1,
                      count != 0 ? float32_code_mean(code, total, field, count)
                                 : float32_code_make_signed(code, total, field));
    card_code_end(code);
    card_code_barrier(code);
    return float32_code_told(code, rows, 1);
}

// float32_norm_back(): the number of the vectors and their length, what
// comes back, the normed floats, the scales, the gradients, and how the
// vectors are shared out.
static void float32_code_norm_back(struct card_code *code)
{
    const uint32_t count = card_code_parameter(code, 0);
    const uint32_t length = card_code_parameter(code, 1);
    const uint32_t back = card_code_parameter(code, 2);
    const uint32_t normed = card_code_parameter(code, 3);
    const uint32_t scales = card_code_parameter(code, 4);
    const uint32_t gradients = card_code_parameter(code, 5);
    const uint32_t shift = float32_code_low(code, card_code_parameter(code, 6));
    const struct float32_code_rows rows = float32_code_rows(code, count, length, shift);
    const struct float32_code_parts mean =
        float32_code_take(code, float32_code_along(code, &rows, normed, gradients, length));
    // The scale of the vector, which a thread without a vector has none
    // of.
    const uint32_t kept = card_code_variable(code, CARD_WORD);

    card_code_set(code, kept, float32_code_word(code, 0));
    card_code_if(code, rows.there);
    card_code_set(code, kept, card_code_load(code, CARD_WORD, scales, rows.row));
    card_code_end(code);
    const struct float32_code_parts scale =
        float32_code_take(code, card_code_get(code, CARD_WORD, kept));

    // What of the gradients lies along the vector is taken off, and the
    // rest is scaled as the vector was.
    const struct float32_code_each outputs = float32_code_each(code, &rows);
    const struct float32_code_parts y = float32_code_at(code, normed, outputs.place);
    const struct float32_code_parts g = float32_code_at(code, gradients, outputs.place);
    const struct float32_code_parts along =
        float32_code_take(code, float32_code_product(code, y, mean, 0));
    const struct float32_code_parts across =
        float32_code_take(code, float32_code_sum(code, g, float32_code_minus(code, along)));

    card_code_store(code, CARD_WORD, back, outputs.place,
                    float32_code_product(code, across, scale, 0));
    float32_code_next(code, outputs);
}

// float32_softmax_back(): the number of the rows and their length, what
// comes back, the shares, the gradients, the power of two, whether a row
// has only the first of its scores, and how the rows are shared out.
static void float32_code_softmax_back(struct card_code *code)
{
    const uint32_t count = card_code_parameter(code, 0);
    const uint32_t length = card_code_parameter(code, 1);
    const uint32_t back = card_code_parameter(code, 2);
    const uint32_t shares = card_code_parameter(code, 3);
    const uint32_t gradients = card_code_parameter(code, 4);
    const uint32_t power = float32_code_low(code, card_code_parameter(code, 5));
    const uint32_t causal = card_code_parameter(code, 6);
    const uint32_t shift = float32_code_low(code, card_code_parameter(code, 7));
    const struct float32_code_rows rows = float32_code_rows(code, count, length, shift);
    const struct float32_code_rows had = float32_code_had(code, &rows, length, causal);
    // c, with the other sign: it is taken off.
    const struct float32_code_parts less = float32_code_minus(
        code, float32_code_take(code, float32_code_along(code, &had, shares, gradients, 0)));

    // The shares come to one whatever the scores are, so what all the
    // gradients have alike changes nothing: their mean, weighed by the
    // shares, is taken off.
    const struct float32_code_each outputs = float32_code_each(code, &had);
    const struct float32_code_parts p = float32_code_at(code, shares, outputs.place);
    const struct float32_code_parts g = float32_code_at(code, gradients, outputs.place);
    const struct float32_code_parts apart = float32_code_take(code,
                                                              float32_code_sum(code, g, less));

    card_code_store(code, CARD_WORD, back, outputs.place,
                    float32_code_product_more(code, p, apart, 0, power));
    float32_code_next(code, outputs);
    float32_code_zeros(code, &rows, outputs, back);
}

// The entries that have a thread for every float. The first parameter of
// each is the number of its floats: a thread has the float at its own place
// among all threads of a run, and one whose place is beyond the floats does
// nothing.
static void float32_code_floats(struct card_code *code, const char *entry)
{
    const uint32_t count = card_code_parameter(code, 0);
    const uint32_t block = float32_code_widen(code, card_code_block(code));
    const uint32_t before = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, block,
                                          float32_code_wide(code, FLOAT32_CARD_THREADS));
    const uint32_t thread = float32_code_widen(code, card_code_thread(code));
    const uint32_t index = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, before, thread);

    card_code_if(code, card_code_two(code, CARD_OP_U_LESS_THAN, CARD_BOOL, index, count));
    if (strcmp(entry, "float32_add") == 0) {
        float32_code_add(code, index);
    } else if (strcmp(entry, "float32_square") == 0) {
        float32_code_square(code, index);
    } else if (strcmp(entry, "float32_square_back") == 0) {
        float32_code_square_back(code, index);
    } else if (strcmp(entry, "float32_add_at") == 0) {
        float32_code_add_at(code, index);
    } else if (strcmp(entry, "float32_add_rows") == 0) {
        float32_code_add_rows(code, index);
    } else {
        assert(strcmp(entry, "float32_adam") == 0);
        float32_code_adam(code, index);
    }
    card_code_end(code);
}

// Describes an entry, for blocks of FLOAT32_CARD_THREADS threads.
static void float32_card_build(struct card_code *code, const char *entry, size_t threads)
{
    assert(threads == FLOAT32_CARD_THREADS);
    if (strcmp(entry, "float32_norm") == 0) {
        float32_code_norm(code);
    } else if (strcmp(entry, "float32_turn") == 0) {
        float32_code_turn(code);
    } else if (strcmp(entry, "float32_softmax") == 0) {
        float32_code_softmax(code);
    } else if (strcmp(entry, "float32_norm_back") == 0) {
        float32_code_norm_back(code);
    } else if (strcmp(entry, "float32_softmax_back") == 0) {
        float32_code_softmax_back(code);
    } else {
        float32_code_floats(code, entry);
    }
}

static const struct card_program float32_card_program = {.build = float32_card_build};

// Whether a piece of the memory of a card has room for `count` floats,
// each at a multiple of four.
static bool float32_card_holds(struct card_memory memory, size_t count)
{
    return memory.address % sizeof(float) == 0 && count <= memory.bytes / sizeof(float);
}

// Whether two arrays of `count` floats overlap in no way.
static bool float32_card_apart(struct card_memory a, struct card_memory b, size_t count)
{
    const uint64_t bytes = (uint64_t)count * sizeof(float);

    return a.address + bytes <= b.address || b.address + bytes <= a.address;
}

// Whether an array of `count` floats and one of `other` floats overlap in
// no way.
static bool float32_card_apart_from(struct card_memory a, size_t count, struct card_memory b,
                                    size_t other)
{
    return a.address + (uint64_t)count * sizeof(float) <= b.address ||
           b.address + (uint64_t)other * sizeof(float) <= a.address;
}

// Whether an array that is written is one that is read, or overlaps it in
// no way.
static bool float32_card_writes(struct card_memory written, struct card_memory read,
                                size_t count)
{
    return written.address == read.address || float32_card_apart(written, read, count);
}

// Starts an entry for as many floats as its first parameter says, a thread
// for each. More blocks than a run has, card_run() refuses.
static bool float32_card_start(struct card *card, const char *entry, const uint64_t *values,
                               size_t parameters)
{
    const size_t blocks = (size_t)(values[0] / FLOAT32_CARD_THREADS +
                                   (values[0] % FLOAT32_CARD_THREADS != 0 ? 1 : 0));

    // Nothing to compute is nothing to start, and a card takes no run
    // without blocks.
    if (values[0] == 0) {
        return card->failure == 0;
    }
    return card_run(card, &float32_card_program, entry, blocks, FLOAT32_CARD_THREADS, values,
                    parameters);
}

bool float32_card_add(struct card *card, struct card_memory sums, struct card_memory a,
                      struct card_memory b, size_t count)
{
    const uint64_t values[] = {count, sums.address, a.address, b.address};

    assert(float32_card_holds(sums, count) && float32_card_holds(a, count) &&
           float32_card_holds(b, count));
    assert(float32_card_writes(sums, a, count) && float32_card_writes(sums, b, count));
    return float32_card_start(card, "float32_add", values, 4);
}

bool float32_card_square(struct card *card, struct card_memory squares,
                         struct card_memory values, size_t count)
{
    const uint64_t given[] = {count, squares.address, values.address};

    assert(float32_card_holds(squares, count) && float32_card_holds(values, count));
    assert(float32_card_writes(squares, values, count));
    return float32_card_start(card, "float32_square", given, 3);
}

bool float32_card_square_back(struct card *card, struct card_memory back,
                              struct card_memory values, struct card_memory gradients,
                              size_t count)
{
    const uint64_t given[] = {count, back.address, values.address, gradients.address};

    assert(float32_card_holds(back, count) && float32_card_holds(values, count) &&
           float32_card_holds(gradients, count));
    assert(float32_card_writes(back, values, count) &&
           float32_card_writes(back, gradients, count));
    return float32_card_start(card, "float32_square_back", given, 4);
}

// How rows of `length` floats are shared out: a row has about as many
// threads as the root of its length, eight at least and the 128 of a block
// at most, the power of two from that root on. On the cards that this was
// measured on, a vector of any length was normed in the least time so, or
// near it.
static uint64_t float32_card_shift(size_t length)
{
    uint64_t shift = 3;

    static_assert(FLOAT32_CARD_THREADS >> 3 == FLOAT32_CARD_ROWS);

    while (shift < 7 && length > (size_t)1 << 2 * shift) {
        shift++;
    }
    return shift;
}

// Starts an entry for rows: their number is its first parameter, and how
// they are shared out is its last.
static bool float32_card_rows(struct card *card, const char *entry, const uint64_t *values,
                              size_t parameters)
{
    const uint64_t rows = values[0];
    const uint64_t each = FLOAT32_CARD_THREADS >> values[parameters - 1];

    if (rows == 0) {
        return card->failure == 0;
    }
    return card_run(card, &float32_card_program, entry,
                    (size_t)(rows / each + (rows % each != 0 ? 1 : 0)), FLOAT32_CARD_THREADS,
                    values, parameters);
}

// Whether a piece has room for `rows` rows of `length` floats, each at a
// multiple of four.
static bool float32_card_holds_rows(struct card_memory memory, size_t rows, size_t length)
{
    return memory.address % sizeof(float) == 0 &&
           rows <= memory.bytes / sizeof(float) / length;
}

bool float32_card_add_at(struct card *card, struct card_memory floats, struct card_memory at,
                         size_t rows, size_t length, float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof bits);
    const uint64_t given[] = {rows, floats.address, at.address, length, bits};

    assert(length >= 1 && float32_card_holds_rows(floats, rows, length));
    assert(at.address % sizeof(uint32_t) == 0 && rows <= at.bytes / sizeof(uint32_t));
    assert(float32_card_apart_from(floats, rows * length, at, rows));
    return float32_card_start(card, "float32_add_at", given, 5);
}

bool float32_card_add_rows(struct card *card, struct card_memory sums, struct card_memory values,
                           struct card_memory order, struct card_memory starts, size_t rows,
                           size_t length, size_t added)
{
    const uint64_t given[] = {rows * length, sums.address, values.address, order.address,
                              starts.address, length};

    assert(length >= 1 && float32_card_holds_rows(sums, rows, length) &&
           float32_card_holds_rows(values, added, length));
    assert(order.address % sizeof(uint32_t) == 0 && added <= order.bytes / sizeof(uint32_t));
    assert(starts.address % sizeof(uint32_t) == 0 && rows < starts.bytes / sizeof(uint32_t));
    assert(float32_card_apart_from(sums, rows * length, values, added * length) &&
           float32_card_apart_from(sums, rows * length, order, added) &&
           float32_card_apart_from(sums, rows * length, starts, rows + 1));
    return float32_card_start(card, "float32_add_rows", given, 6);
}

bool float32_card_norm(struct card *card, struct card_memory normed, struct card_memory scales,
                       struct card_memory values, size_t rows, size_t length)
{
    const bool scaled = scales.bytes != 0;
    const uint64_t given[] = {rows, length, normed.address, scaled ? scales.address : 0,
                              values.address, float32_card_shift(length)};

    assert(length >= 1 && length <= FLOAT32_LENGTH_MAX);
    assert(float32_card_holds_rows(normed, rows, length) &&
           float32_card_holds_rows(values, rows, length));
    assert(float32_card_writes(normed, values, rows * length));
    // The scales are written while the floats are read.
    assert(!scaled || (float32_card_holds(scales, rows) &&
                       float32_card_apart_from(scales, rows, normed, rows * length) &&
                       float32_card_apart_from(scales, rows, values, rows * length)));
    return float32_card_rows(card, "float32_norm", given, 6);
}

bool float32_card_norm_back(struct card *card, struct card_memory back,
                            struct card_memory normed, struct card_memory scales,
                            struct card_memory gradients, size_t rows, size_t length)
{
    const uint64_t given[] = {rows, length, back.address, normed.address, scales.address,
                              gradients.address, float32_card_shift(length)};

    assert(length >= 1 && length <= FLOAT32_LENGTH_MAX);
    assert(float32_card_holds_rows(back, rows, length) &&
           float32_card_holds_rows(normed, rows, length) &&
           float32_card_holds_rows(gradients, rows, length) && float32_card_holds(scales, rows));
    assert(float32_card_writes(back, normed, rows * length) &&
           float32_card_writes(back, gradients, rows * length) &&
           float32_card_apart_from(scales, rows, back, rows * length));
    return float32_card_rows(card, "float32_norm_back", given, 7);
}

// How vectors of `length` floats are shared out for a turn: among half as
// many threads as a vector has pairs, the 128 of a block at most, and 32
// at least, which the entry takes for granted. On the card that this was
// measured on, vectors of any length were turned in the least time so, or
// near it.
static uint64_t float32_card_turn_shift(size_t length)
{
    return length < 4 * FLOAT32_HEAD ? 5 : length < 8 * FLOAT32_HEAD ? 6 : 7;
}

bool float32_card_turn(struct card *card, struct card_memory turned, struct card_memory values,
                       size_t rows, size_t length, uint64_t first, size_t period, bool back)
{
    const uint64_t given[] = {rows, length, turned.address, values.address, first, period,
                              back ? 1 : 0, float32_card_turn_shift(length)};

    assert(length % FLOAT32_HEAD == 0 && period != 0);
    // Vectors of no floats are nothing to turn.
    if (length == 0) {
        return card->failure == 0;
    }
    assert(float32_card_holds_rows(turned, rows, length) &&
           float32_card_holds_rows(values, rows, length));
    assert(float32_card_writes(turned, values, rows * length));
    return float32_card_rows(card, "float32_turn", given, 8);
}

bool float32_card_softmax(struct card *card, struct card_memory shares,
                          struct card_memory scores, size_t rows, size_t length, int power,
                          bool causal)
{
    // The power of two goes as a number of 64 bits with its sign.
    const uint64_t given[] = {rows, length, shares.address, scores.address,
                              (uint64_t)(int64_t)power, causal ? 1 : 0,
                              float32_card_shift(length)};

    assert(length >= 1 && length <= FLOAT32_ROW_MAX && power >= -64 && power <= 64);
    assert(float32_card_holds_rows(shares, rows, length) &&
           float32_card_holds_rows(scores, rows, length));
    assert(float32_card_writes(shares, scores, rows * length));
    return float32_card_rows(card, "float32_softmax", given, 7);
}

bool float32_card_softmax_back(struct card *card, struct card_memory back,
                               struct card_memory shares, struct card_memory gradients,
                               size_t rows, size_t length, int power, bool causal)
{
    const uint64_t given[] = {rows, length, back.address, shares.address, gradients.address,
                              (uint64_t)(int64_t)power, causal ? 1 : 0,
                              float32_card_shift(length)};

    assert(length >= 1 && length <= FLOAT32_ROW_MAX && power >= -64 && power <= 64);
    assert(float32_card_holds_rows(back, rows, length) &&
           float32_card_holds_rows(shares, rows, length) &&
           float32_card_holds_rows(gradients, rows, length));
    assert(float32_card_writes(back, shares, rows * length) &&
           float32_card_writes(back, gradients, rows * length));
    return float32_card_rows(card, "float32_softmax_back", given, 8);
}

// The bits of a float.
static uint32_t float32_card_bits(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof bits);
    return bits;
}

bool float32_card_adam(struct card *card, struct card_memory weights, struct card_memory first,
                       struct card_memory second, struct card_memory gradients, size_t count,
                       float rate, float first_part, float second_part, float floor)
{
    const uint32_t least = float32_card_bits(floor);
    const uint64_t given[] = {
        count,
        weights.address,
        first.address,
        second.address,
        gradients.address,
        float32_card_bits(rate),
        float32_card_bits(first_part),
        float32_card_bits(second_part),
        least,
    };

    // Above zero, as float32.c takes a float: its field is not zero, and
    // it has no sign.
    assert(least >> 23 != 0 && least >> 31 == 0);
    assert(float32_card_holds(weights, count) && float32_card_holds(first, count) &&
           float32_card_holds(second, count) && float32_card_holds(gradients, count));
    assert(float32_card_apart(weights, first, count) &&
           float32_card_apart(weights, second, count) &&
           float32_card_apart(weights, gradients, count) &&
           float32_card_apart(first, second, count) &&
           float32_card_apart(first, gradients, count) &&
           float32_card_apart(second, gradients, count));
    return float32_card_start(card, "float32_adam", given, 9);
}
