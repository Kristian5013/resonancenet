#!/usr/bin/env python3
# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""Writes float32_vectors.h, the known answers of the tests of float32.

The answers are from a model that shares nothing with the code under test.
It follows the words of float32.h with integers of any size and exact
fractions. The numbers of the tables are worked out here from what they
stand for, and each function is set against the true value of what it
computes, within the error that is stated for it.

Usage: float32_vectors.py > float32_vectors.h
"""

import math
from collections import Counter
from fractions import Fraction
from hashlib import shake_256
from math import factorial, isqrt
import struct

LARGEST = 0x7F7FFFFF
GROUP = 64
PAIRS = 32


def power(exponent):
    return Fraction(2) ** exponent


# A float as float32.h takes it.

def parts(bits):
    """The sign, the mantissa and the exponent field of a float: one whose
    field is zero is zero, and one that is not finite is the largest."""
    field = bits >> 23 & 255
    if field == 0:
        return 0, 0, 0
    if field == 255:
        return bits >> 31, 0xFFFFFF, 254
    return bits >> 31, bits & 0x7FFFFF | 0x800000, field


def value(bits):
    sign, mantissa, field = parts(bits)
    return (-1) ** sign * mantissa * power(field - 150)


def made(number):
    """The bits of the float that a number becomes: the nearest one, of two
    that are equally near the one whose last bit is zero; zero where that is
    below the smallest normal float, and the largest float beyond it."""
    number = Fraction(number)
    if number == 0:
        return 0
    sign = 1 if number < 0 else 0
    magnitude = abs(number)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if power(exponent) > magnitude:
        exponent -= 1
    scaled = magnitude / power(exponent - 23)
    mantissa = scaled.numerator // scaled.denominator
    rest = scaled - mantissa
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and mantissa % 2 == 1):
        mantissa += 1
    if mantissa == 1 << 24:
        mantissa >>= 1
        exponent += 1
    field = exponent + 127
    if field < 1:
        return 0
    if field > 254:
        return sign << 31 | LARGEST
    return sign << 31 | field << 23 | mantissa - (1 << 23)


def signed(sign, magnitude):
    return -magnitude if sign else magnitude


# Numbers to many places, as integers in units of 2^-PLACES, for the
# constants and for the true values.

PLACES = 200
ONE = 1 << PLACES


def fixed(fraction):
    return fraction.numerator * ONE // fraction.denominator


def arctan_inverse(n):
    """The arc tangent of 1/n."""
    total, term, k = 0, ONE // n, 0
    while term:
        total += (term // (2 * k + 1)) * (-1) ** k
        term //= n * n
        k += 1
    return total


PI = 4 * (4 * arctan_inverse(5) - arctan_inverse(239))
LN2 = sum(ONE // (k << k) for k in range(1, PLACES + 10))


def exp_fixed(x):
    """e to the power of a number that is given as such an integer."""
    whole = x // ONE if x >= 0 else -((-x + ONE - 1) // ONE)
    rest = x - whole * ONE
    total, term, k = 0, ONE, 0
    while term:
        total += term
        k += 1
        term = term * rest // ONE // k
    e = sum(ONE // factorial(k) for k in range(60))
    for _ in range(abs(whole)):
        total = total * e // ONE if whole > 0 else total * ONE // e
    return total


def sine_cosine(x):
    """The sine and the cosine of such a number of any size."""
    x %= 2 * PI
    sine, cosine, term, k = 0, 0, ONE, 0
    while term:
        if k % 2 == 0:
            cosine += term * (-1) ** (k // 2)
        else:
            sine += term * (-1) ** (k // 2)
        k += 1
        term = term * x // ONE // k
    return sine, cosine


def root(number, n):
    """The n-th root of such a number, to its last place."""
    scaled = number << (PLACES * (n - 1))
    low, high = 0, 1 << (scaled.bit_length() // n + 1)
    while low < high:
        middle = (low + high + 1) // 2
        if middle ** n <= scaled:
            low = middle
        else:
            high = middle - 1
    return low


def rounded(number, places):
    """Such a number as an integer in units of 2^-places, the nearest."""
    return (number + (1 << (PLACES - places - 1))) >> (PLACES - places)


# The constants of float32.c, each from what it stands for.

# The part of a turn by which pair i of a head turns from one place to the
# next: 10000^(-i/32) radians, in units of 2^-64 of a turn.
TURNS = [rounded(ONE * ONE // root(10 ** i * ONE, 8) * ONE // (2 * PI), 64)
         for i in range(PAIRS)]

# The sine and the cosine of t eighths of a turn as sums of powers of t: the
# terms of their series, in units of 2^-32.
SINE = [rounded((PI // 4) ** (2 * k + 1) // ONE ** (2 * k) // factorial(2 * k + 1), 32)
        for k in range(6)]
COSINE = [rounded((PI // 4) ** (2 * k) // ONE ** (2 * k - 1) // factorial(2 * k), 32)
          for k in range(1, 6)]

# 2^-(i/256) in units of 2^-31, the logarithm of e to the base two in units
# of 2^-31, and the natural logarithm of two in units of 2^-32.
POWERS = [rounded(ONE * ONE // root(ONE << i, 256), 31) for i in range(256)]
LOG2_E = rounded(ONE * ONE // LN2, 31)
LN_2 = rounded(LN2, 32)


# The functions.

def add(a, b):
    return made(value(a) + value(b))


def square(a):
    return made(max(value(a), 0) ** 2)


def norm(row):
    """A vector divided by its root mean square, and one over that."""
    taken = [parts(bits) for bits in row]
    fields = [field for _, mantissa, field in taken if mantissa]
    if not fields:
        return [0] * len(row), 0
    top = max(fields)
    total = sum(mantissa * mantissa >> 2 * (top - field) for _, mantissa, field in taken)
    count = len(row)
    assert 1 <= count <= 1 << 16
    quotient = (count << (63 - count.bit_length())) // (total >> (total.bit_length() - 32))
    k = count.bit_length() - total.bit_length() - 31
    odd = k % 2
    r = isqrt(quotient << (32 - odd))
    half = (k - 32 + odd) // 2
    out = {one: made(signed(one[0], one[1] * r) * power(half + one[2] - top))
           for one in set(taken)}
    return [out[one] for one in taken], made(r * power(half - top + 150))


def sine_cosine_of(phase):
    """The cosine and the sine of a part of a turn that is given in units of
    2^-64, each as a sign and a magnitude in units of 2^-32."""
    u = phase >> 32
    octant, t = u >> 29, (u & ((1 << 29) - 1)) << 3
    if octant % 2:
        t = (1 << 32) - t
    z = t * t >> 32
    inner = SINE[5]
    for term in reversed(SINE[:5]):
        inner = term - (z * inner >> 32)
    sine = t * inner >> 32
    inner = COSINE[4]
    for term in reversed(COSINE[:4]):
        inner = term - (z * inner >> 32)
    cosine = (1 << 32) - (z * inner >> 32)
    if octant in (1, 2, 5, 6):
        sine, cosine = cosine, sine
    return (octant in (2, 3, 4, 5), cosine), (octant >= 4, sine)


def turn(row, place, back):
    """A vector whose pairs are turned by the angles of a place."""
    assert len(row) % GROUP == 0
    out = []
    for at in range(0, len(row), 2):
        (c_sign, c), (s_sign, s) = sine_cosine_of(place * TURNS[at // 2 % PAIRS] % (1 << 64))
        s_sign ^= back
        (a_sign, a, a_field), (b_sign, b, b_field) = parts(row[at]), parts(row[at + 1])
        top = max(a_field, b_field)

        def term(sign, mantissa, field, other_sign, other):
            return signed(sign ^ other_sign, mantissa * other >> (top - field))

        first = term(a_sign, a, a_field, c_sign, c) - term(b_sign, b, b_field, s_sign, s)
        second = term(a_sign, a, a_field, s_sign, s) + term(b_sign, b, b_field, c_sign, c)
        out += [made(first * power(top - 182)), made(second * power(top - 182))]
    return out


def as_fixed(bits, shift):
    """A float times 2^shift in units of 2^-26, cut off toward zero, and no
    further from zero than 2^62 of them."""
    sign, mantissa, field = parts(bits)
    places = field + shift - 124
    if places > 38:
        magnitude = 1 << 62 if mantissa else 0
    elif places >= 0:
        magnitude = mantissa << places
    else:
        magnitude = mantissa >> -places
    return signed(sign, magnitude)


def exponential(below, counted=0xFFFFFFFF):
    """e to the power of minus a number that is given in units of 2^-26, in
    units of 2^-32. `counted` are the 32 bits below the index, which a
    check takes one of away."""
    if below >= 1 << 32:
        return 0
    t = below * LOG2_E
    whole, part = t >> 57, t & ((1 << 57) - 1)
    rest = part >> 17 & counted
    w = rest * LN_2 >> 40
    polynomial = (1 << 32) - w + (w * w >> 33)
    return (POWERS[part >> 49] * polynomial >> 31) >> whole


def softmax(row, shift, taken, counted=0xFFFFFFFF):
    """The shares of the first `taken` scores of a row, and zeros."""
    scores = [as_fixed(bits, shift) for bits in row[:taken]]
    largest = max(scores)
    terms = [exponential(largest - score, counted) for score in scores]
    total = sum(terms)
    width = total.bit_length()
    reciprocal = (1 << 62) // (total >> (width - 32))
    out = {term: made(term * reciprocal * power(-30 - width)) for term in set(terms)}
    return [out[term] for term in terms] + [0] * (len(row) - taken)


# The way back.

def square_back(a, gradient):
    """Twice what of a float is above zero, times a gradient."""
    return made(2 * max(value(a), 0) * value(gradient))


def products(a, b):
    """The sum of the products of two rows as float32.h has it: a whole
    number, and E, the largest sum of the exponent fields of two floats
    whose product is not zero. The number counts in units of 2^(E - 290)."""
    pairs = [(x, y) for x, y in zip(map(parts, a), map(parts, b)) if x[1] and y[1]]
    top = max((x[2] + y[2] for x, y in pairs), default=0)
    total = sum(signed(x[0] ^ y[0], x[1] * y[1] >> (top - x[2] - y[2] + 10)) for x, y in pairs)
    return total, top


def norm_back(normed, scale, gradients):
    """What comes back to a vector that was divided by its root mean
    square."""
    total, top = products(normed, gradients)
    mean = value(made(Fraction(total, len(normed)) * power(top - 290)))
    out = {}
    for pair in set(zip(normed, gradients)):
        along = value(made(value(pair[0]) * mean))
        across = value(made(value(pair[1]) - along))
        out[pair] = made(across * value(scale))
    return [out[pair] for pair in zip(normed, gradients)]


def softmax_back(shares, gradients, shift, taken):
    """What comes back to the first `taken` scores of a row, and zeros."""
    pairs = list(zip(shares[:taken], gradients[:taken]))
    total, top = products(shares[:taken], gradients[:taken])
    mean = value(made(total * power(top - 290)))
    out = {}
    for pair in set(pairs):
        apart = value(made(value(pair[1]) - mean))
        out[pair] = made(value(pair[0]) * apart * power(shift))
    return [out[pair] for pair in pairs] + [0] * (len(shares) - taken)


# The step.

def root_of(bits):
    """The float nearest to the square root of a float, which is zero for a
    float that is not above zero."""
    sign, mantissa, field = parts(bits)
    if sign or not mantissa:
        return 0
    # The float is its mantissa times four to a whole power, or twice that:
    # so a whole number of 47 or 48 bits times four to a power, whose root
    # is the whole part of the root of that number, a mantissa of 24 bits,
    # or one more: where the number is beyond the square of the middle
    # between the two, which is no whole number.
    odd = (field - 150) % 2
    whole = mantissa << (24 - odd)
    root = isqrt(whole)
    if whole > root * root + root:
        root += 1
    return made(root * power((field - 150 - odd) // 2 - 12 + odd))


def adam(weight, first, second, gradient, rate, first_part, second_part, floor):
    """One step for one weight: the weight and its two means after it. Each
    operation is the float nearest to the exact number."""
    assert value(floor) > 0
    g = value(gradient)
    more = made(value(made(g - value(first))) * value(first_part))
    first = made(value(first) + value(more))
    more = made(value(made(value(made(g * g)) - value(second))) * value(second_part))
    second = made(value(second) + value(more))
    below = made(value(root_of(second)) + value(floor))
    change = made(value(made(value(first) / value(below))) * value(rate))
    return made(value(weight) - value(change)), first, second


# The checks of the model against the true values.

def check_constants():
    assert POWERS[0] == 1 << 31 and POWERS[128] == rounded(root(ONE // 2, 2), 31)
    assert LOG2_E == 0xB8AA3B29 and LN_2 == 0xB17217F8
    # Against the floats of this machine, which hold fifteen digits.
    for i, turns in enumerate(TURNS):
        assert abs(turns / 2 ** 64 * 2 * math.pi * 10000 ** (i / 32) - 1) < 1e-14
    for k, term in enumerate(SINE):
        assert abs(term / 2 ** 32 - (math.pi / 4) ** (2 * k + 1) / factorial(2 * k + 1)) < 2e-10
    for k, term in enumerate(COSINE, 1):
        assert abs(term / 2 ** 32 - (math.pi / 4) ** (2 * k) / factorial(2 * k)) < 2e-10
    for i, value_of in enumerate(POWERS):
        assert abs(value_of / 2 ** 31 - 2 ** (-i / 256)) < 4e-10


def check_turn():
    """The cosine and the sine at the ends of every eighth of a turn and at
    drawn angles, to 2^-30: they are those of the upper 32 bits of the part
    of a turn, which float32_all.c has for every one of them."""
    worst = 0
    phases = [i << 61 for i in range(8)] + [(i << 61) - 1 & (1 << 64) - 1 for i in range(8)]
    phases += [(i << 61) + (1 << 32) for i in range(8)]
    phases += [0x9E3779B97F4A7C15 * i % (1 << 64) for i in range(1, 2000)]
    for phase in phases:
        (c_sign, c), (s_sign, s) = sine_cosine_of(phase)
        assert c <= 1 << 32 and s <= 1 << 32
        sine, cosine = sine_cosine((phase >> 32 << 32) * 2 * PI >> 64)
        worst = max(worst, abs(signed(c_sign, c) * (ONE >> 32) - cosine),
                    abs(signed(s_sign, s) * (ONE >> 32) - sine))
    assert worst < ONE >> 30, worst.bit_length() - PLACES
    return worst


def check_turned(row, place, back, out):
    """A pair keeps its length within 2^-23 of it, and with the true cosine
    and sine of the angle of a place below 2^32 an output is the true one
    within 2^-23 of itself and 2^-27 of the length."""
    near, far = (1 - power(-23)) ** 2, (1 + power(-23)) ** 2
    for at in range(0, len(row), 2):
        a, b = value(row[at]), value(row[at + 1])
        fields = [bits >> 23 & 255 for bits in row[at:at + 2]]
        # Away from the smallest floats and from the largest.
        if not all(field == 0 or 40 <= field <= 250 for field in fields):
            continue
        first, second = value(out[at]), value(out[at + 1])
        length = a * a + b * b
        assert near * length <= first * first + second * second <= far * length, at
        if place >= 1 << 32:
            continue
        index = at // 2 % PAIRS
        angle = place * ONE * ONE // root(10 ** index * ONE, 8)
        sine, cosine = sine_cosine(angle)
        sine, cosine = Fraction(-sine if back else sine, ONE), Fraction(cosine, ONE)
        apart = power(-27) * (abs(a) + abs(b))
        true = a * cosine - b * sine
        assert abs(first - true) <= power(-23) * abs(true) + apart, at
        true = a * sine + b * cosine
        assert abs(second - true) <= power(-23) * abs(true) + apart, at


def check_exponential():
    """e to a power to 2^-28, as float32_all.c has it for every power, and
    never more for a number that is larger."""
    belows = [0, 1, 2, 3, 1 << 17, (1 << 17) - 1, (1 << 26) - 1, 1 << 26, (1 << 26) + 1]
    belows += [0x9E3779B97F4A7C15 * i % (1 << 31) for i in range(1, 3000)]
    for below in belows:
        true = exp_fixed(-(below << (PLACES - 26)))
        got = exponential(below) << (PLACES - 32)
        assert abs(got - true) < ONE >> 28, below
        assert exponential(below + 1) <= exponential(below)
    assert exponential(0) == 1 << 32
    assert exponential(1 << 32) == 0 and exponential((1 << 32) - 1) == 0


def check_norm(row, out, scale):
    """Every output is its float over the root mean square of the vector
    within 2^-23 of it, and the scale one over that root likewise; of long
    vectors the first 2000 distinct floats are looked at."""
    taken = [parts(bits) for bits in row]
    # In units of 2^-298, the square of the last place of the smallest
    # float.
    total = sum(mantissa * mantissa << 2 * (field - 1)
                for _, mantissa, field in taken if mantissa)
    count = len(row)
    if total == 0:
        assert out == [0] * count and scale == 0
        return
    near, far = (1 - power(-23)) ** 2, (1 + power(-23)) ** 2
    smallest, largest = power(-252), value(LARGEST) ** 2
    seen = set()
    for one, bits in zip(taken, out):
        sign, mantissa, field = one
        if mantissa == 0:
            assert bits == 0
            continue
        if one in seen or len(seen) == 2000:
            continue
        seen.add(one)
        true = Fraction((mantissa * mantissa << 2 * (field - 1)) * count, total)
        if bits == 0:
            assert true < smallest
            continue
        assert bits >> 31 == sign and near * true <= value(bits) ** 2 <= far * true
    true = Fraction(count << 298, total)
    if scale == 0:
        assert true < smallest
    elif scale == LARGEST:
        assert true >= largest * near
    else:
        assert near * true <= value(scale) ** 2 <= far * true


def check_softmax(row, shift, taken, out):
    """The shares come to one within 2^-23, and where no score is further
    from zero than 2^36 they stand to each other as e to the powers of
    their scores, within 2^-22 of the largest; of long rows the first 500
    distinct scores are looked at."""
    assert out[taken:] == [0] * (len(row) - taken)
    assert all(bits >> 31 == 0 for bits in out)
    total = sum((bits & 0x7FFFFF | 0x800000) << (bits >> 23) - 1 for bits in out if bits)
    assert abs(total - (1 << 149)) <= 1 << 126, total
    scores = {bits: value(bits) * power(shift) for bits in set(row[:taken])}
    if any(abs(score) > 1 << 36 for score in scores.values()):
        return
    best = max(range(taken), key=lambda j: scores[row[j]])
    top = value(out[best])
    seen = set()
    for j in range(taken):
        if row[j] in seen or len(seen) == 500:
            continue
        seen.add(row[j])
        distance = scores[row[best]] - scores[row[j]]
        ratio = Fraction(exp_fixed(-fixed(distance)), ONE) if distance < 64 else 0
        assert abs(value(out[j]) - top * ratio) <= power(-22) * top, j


def float_of(number):
    """The bits of the float nearest to a number."""
    return made(Fraction(number))


def check_rows():
    """Rows that are made to be the hardest for what is said of the norm
    and of the shares: one large float among many small ones, floats that
    are all the same, and sums on both sides of a power of two."""
    for count in (1, 2, 3, 64, 4096, 65536):
        for down in (0, 1, 4, 7, 8, 9, 12, 23, 24, 25, 40):
            for small in (0x7FFFFF, 0x000000, 0x35A7C3):
                for top in (254, 200, 127, 60, 41):
                    row = [top << 23] + [(top - down) << 23 | small | 1 << 31] * (count - 1)
                    out, scale = norm(row)
                    check_norm(row, out, scale)
        row = [0x7F7FFFFF] * count
        check_norm(row, *norm(row))
        row = [0x00800000] + [0] * (count - 1)
        check_norm(row, *norm(row))
    for bits in (0x3F800000, 0xBF800000, 0x00800000, 0x7F7FFFFF, 0xC2F6E979, 0x7FC00000):
        assert norm([bits])[0] == [0x3F800000 | bits & 0x80000000]
    # One score that is the largest, and others that lie below it by so
    # much that their powers are of every size down to one unit and none.
    belows = [0, power(-26), Fraction(1, 370), Fraction(1, 3), 1, 3, Fraction(1109, 200),
              Fraction(1109, 100), 20, Fraction(2218, 100), Fraction(2219, 100), 23, 63, 64, 65]
    for count in (1, 2, 3, 64, 65, 4096, 65536):
        for below in belows:
            for at in (0, 5):
                row = [float_of(at)] + [float_of(at - below)] * (count - 1)
                check_softmax(row, 0, count, softmax(row, 0, count))
    row = [0] + [float_of(Fraction(-2218, 100))] * ((1 << 20) - 1)
    check_softmax(row, 0, len(row), softmax(row, 0, len(row)))
    # Shares of scores that are all the same are one over their number.
    for count in (1, 2, 3, 5, 64, 1000, 65536):
        row = [float_of(-7)] * count
        out = softmax(row, 3, count)
        assert out == [float_of(Fraction(1, count))] * count, count
        check_softmax(row, 3, count, out)
    # Scores beyond what is taken count as 2^36, of their sign; the float
    # before 2^36 is 4096 below it.
    row = [float_of(1 << 40), float_of(1 << 36), float_of(-(1 << 50)), float_of((1 << 36) - 4096)]
    assert softmax(row, 0, 4) == [float_of(Fraction(1, 2))] * 2 + [0, 0]
    assert softmax(row[2:], -1, 2) == [0, float_of(1)]
    # Pairs of which one output comes to nearly nothing, pairs of floats
    # far apart, and places of every size.
    drawn = drawn_floats(200, 64 * 40, 100, 60, 10)
    for number, place in enumerate([0, 1, 2, 3, 63, 64, 1000, 65535, (1 << 32) - 1, 1 << 32,
                                    (1 << 63) + 12345, (1 << 64) - 1]):
        row = drawn[64 * number:64 * number + 64]
        for back in (False, True):
            check_turned(row, place, back, turn(row, place, back))
        # At the place zero nothing turns: a pair stays as it is, where its
        # floats are no more than 32 exponents apart or one is zero.
        still = turn(turn(row, 0, False), 0, True)
        for at in range(0, 64, 2):
            fields = [bits >> 23 & 255 for bits in row[at:at + 2]]
            if 0 in fields or abs(fields[0] - fields[1]) <= 32:
                assert still[at:at + 2] == [bits if bits & 0x7F800000 else 0
                                            for bits in row[at:at + 2]]
    for place in (1, 7, 1000, 123456789):
        row = []
        for pair in range(PAIRS):
            angle = place * ONE * ONE // root(10 ** pair * ONE, 8)
            sine, cosine = sine_cosine(angle)
            # (a, b) with a cos - b sin near nothing: a = sin, b = cos.
            row += [float_of(Fraction(sine, ONE) * 1000), float_of(Fraction(cosine, ONE) * 1000)]
        for back in (False, True):
            check_turned(row, place, back, turn(row, place, back))


def off_by(number):
    """What a number may be off by once it is made a float, or nothing to
    say where it is beyond the largest float."""
    if abs(number) > value(LARGEST):
        return None
    return power(-24) * abs(number) + power(-126)


def check_products(a, b):
    """The sum of the products is the true one within their number times
    2^-36 of the largest of them. Returns the true sum and that largest."""
    total, top = products(a, b)
    pairs = Counter(zip(a, b))
    true = {pair: value(pair[0]) * value(pair[1]) for pair in pairs}
    true_sum = sum(true[pair] * number for pair, number in pairs.items())
    largest = max(abs(one) for one in true.values())
    assert abs(total * power(top - 290) - true_sum) <= len(a) * power(-36) * largest
    return true_sum, largest


def check_norm_back(normed, scale, gradients, out):
    """What is written is s * (g - y * c) with c the true mean of the
    products, within what the sum and the four floats that are made on the
    way may be off by; of long vectors the first 300 distinct pairs are
    looked at."""
    true_sum, largest = check_products(normed, gradients)
    total, top = products(normed, gradients)
    count, s = len(normed), value(scale)
    quotient = Fraction(total, count) * power(top - 290)
    if off_by(quotient) is None:
        return
    mean = value(made(quotient))
    off_mean = power(-36) * largest + off_by(quotient)
    seen = set()
    for y_bits, g_bits, bits in zip(normed, gradients, out):
        if (y_bits, g_bits) in seen or len(seen) == 300:
            continue
        seen.add((y_bits, g_bits))
        y, g = value(y_bits), value(g_bits)
        along = value(made(y * mean))
        across = value(made(g - along))
        steps = [off_by(y * mean), off_by(g - along), off_by(across * s)]
        if None in steps:
            continue
        off = abs(s) * (abs(y) * off_mean + steps[0] + steps[1]) + steps[2]
        assert abs(value(bits) - s * (g - y * true_sum / count)) <= off


def check_softmax_back(shares, gradients, shift, taken, out):
    """What is written is p * (g - c) * 2^shift with c the true sum of the
    products, within what the sum and the three floats that are made on the
    way may be off by, and zero beyond the scores of the row."""
    assert out[taken:] == [0] * (len(shares) - taken)
    shares, gradients = shares[:taken], gradients[:taken]
    true_sum, largest = check_products(shares, gradients)
    total, top = products(shares, gradients)
    if off_by(total * power(top - 290)) is None:
        return
    mean = value(made(total * power(top - 290)))
    off_mean = taken * power(-36) * largest + off_by(total * power(top - 290))
    seen = set()
    for p_bits, g_bits, bits in zip(shares, gradients, out):
        if (p_bits, g_bits) in seen or len(seen) == 300:
            continue
        seen.add((p_bits, g_bits))
        p, g = value(p_bits), value(g_bits)
        apart = value(made(g - mean))
        steps = [off_by(g - mean), off_by(p * apart * power(shift))]
        if None in steps:
            continue
        off = abs(p) * power(shift) * (off_mean + steps[0]) + steps[1]
        assert abs(value(bits) - p * (g - true_sum) * power(shift)) <= off


def check_meaning():
    """The way back is how the way forward changes. For a few short
    vectors, in doubles: the sum of g[i] * f(x)[i] changes with a float of
    x, by a small step either way, as what is written for that float
    says."""
    def float_at(bits):
        return float(value(bits))

    def changes(function, xs, gs, at):
        step = abs(xs[at]) * 1e-6
        up, down = list(xs), list(xs)
        up[at] += step
        down[at] -= step
        return sum(g * (u - d) for g, u, d in zip(gs, function(up), function(down))) / (2 * step)

    def normed(xs):
        root = math.sqrt(sum(x * x for x in xs) / len(xs))
        return [x / root for x in xs]

    def shared(shift):
        def function(xs):
            powers = [math.exp((x - max(xs)) * 2.0 ** shift) for x in xs]
            return [one / sum(powers) for one in powers]
        return function

    def squared(xs):
        return [max(x, 0) ** 2 for x in xs]

    for number, length in ((240, 1), (241, 2), (242, 5), (243, 64)):
        floats = drawn_floats(number, 2 * length, 125, 4, 0)
        row, gradients = floats[:length], floats[length:]
        xs, gs = [float_at(bits) for bits in row], [float_at(bits) for bits in gradients]
        size = max(abs(g) for g in gs)

        one, scale = norm(row)
        back = norm_back(one, scale, gradients)
        for at in range(length):
            true = changes(normed, xs, gs, at)
            assert abs(float_at(back[at]) - true) <= 1e-5 * size * float_at(scale)

        for shift in (0, -3, 2):
            shares = softmax(row, shift, length)
            back = softmax_back(shares, gradients, shift, length)
            for at in range(length):
                true = changes(shared(shift), xs, gs, at)
                assert abs(float_at(back[at]) - true) <= 1e-5 * size * 2.0 ** shift

        for at in range(length):
            true = changes(squared, [xs[at]], [gs[at]], 0)
            back = square_back(row[at], gradients[at])
            assert abs(float_at(back) - true) <= 1e-5 * abs(xs[at]) * size


def check_back_rows():
    """Rows that are made to be the hardest for the sums of products of the
    way back: one large product among many small ones, as far below it as
    where a product stops counting and further; products that cancel; and
    floats that are nothing beside floats that are large."""
    one = ONE_FLOAT
    for count in (1, 2, 3, 64, 4096, 65536):
        for down in (0, 1, 9, 10, 27, 36, 37, 38, 39, 60):
            for small in (0x7FFFFF, 0x000000, 0x35A7C3):
                for sign in (0, 1 << 31):
                    y = [one] + [(127 - down) << 23 | small] * (count - 1)
                    g = [0x40490FDB] + [0x3F9E3779 | sign] * (count - 1)
                    check_norm_back(y, one, g, norm_back(y, one, g))
                    if count <= 4096 or small == 0x7FFFFF:
                        check_softmax_back(y, g, 0, count, softmax_back(y, g, 0, count))
    for count in (2, 64, 1000):
        # Products that cancel to nothing, and to nearly nothing.
        y = [0x3FB504F3] * count
        g = [0x40490FDB, 0xC0490FDB] * (count // 2)
        assert products(y, g)[0] == 0
        assert norm_back(y, one, g) == [bits for bits in g]
        check_norm_back(y, one, g, norm_back(y, one, g))
        g[1] = 0xC0490FDA
        check_norm_back(y, one, g, norm_back(y, one, g))
        check_softmax_back(y, g, -3, count, softmax_back(y, g, -3, count))
        # Nothing of either kind: a zero beside the largest float is nothing.
        y = [0, LARGEST, MINUS, 0x007FFFFF] * (count // 2)
        g = [LARGEST, 0, LARGEST | MINUS, LARGEST] * (count // 2)
        assert products(y, g) == (0, 0)
        assert norm_back(y, one, g) == [made(value(bits)) for bits in g]
        assert softmax_back(y, g, 0, len(y)) == [0] * len(y)
        # Vectors of zeros, as float32_norm() leaves them, with the scale zero.
        assert norm_back([0] * count, 0, g[:count]) == [0] * count
    # What the gradients have alike changes nothing in shares: all the same,
    # they come back as nothing where the shares come to one exactly.
    for count in (1, 2, 4, 64, 4096):
        shares = [float_of(Fraction(1, count))] * count
        assert softmax_back(shares, [0x40490FDB] * count, 0, count) == [0] * count
    # Along the vector nothing comes back: g = y of a vector whose mean
    # square is one.
    for row in ([one] * 64, [one, one | MINUS] * 32, [0x40000000] + [0] * 3):
        normed, scale = norm(row)
        back = norm_back(normed, scale, normed)
        assert back == [0] * len(row), back


def check_step():
    """The step against the arithmetic of this machine. The sum, the product,
    the quotient and the root of two floats in doubles, rounded to a float,
    are the floats nearest to the exact numbers: a double has more than
    twice the bits of a float and two more. So for floats that stay away
    from the two limits the step is what the doubles give."""
    def single(number):
        return struct.unpack("<I", struct.pack("<f", number))[0]

    def as_float(bits):
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    for bits in (0x3F800000, 0x40000000, 0x40800000, 0x3F800001, 0x3FFFFFFF, 0x40490FDB,
                 0x00800000, 0x00FFFFFF, 0x7F7FFFFF, 0x7EFFFFFF, 0x01000001, 0x3F000000):
        assert root_of(bits) == single(math.sqrt(as_float(bits))), hex(bits)
    floats = drawn_floats(250, 4 * 512, 100, 50, 0)
    rate, first_part, second_part, floor = 0x3A83126F, 0x3DCCCCCD, 0x3D4CCCCD, 0x2B8CBCCC
    for at in range(512):
        w, m, v, g = (floats[at + 512 * i] for i in range(4))
        v &= 0x7FFFFFFF
        assert root_of(v) == single(math.sqrt(as_float(v)))
        x, y, z, t = as_float(w), as_float(m), as_float(v), as_float(g)
        y = as_float(single(y + as_float(single(as_float(single(t - y)) * as_float(first_part)))))
        square = as_float(single(t * t))
        z = as_float(single(z + as_float(single(as_float(single(square - z))
                                                * as_float(second_part)))))
        below = as_float(single(as_float(single(math.sqrt(z))) + as_float(floor)))
        change = as_float(single(as_float(single(y / below)) * as_float(rate)))
        x = as_float(single(x - change))
        assert adam(w, m, v, g, rate, first_part, second_part, floor) == (
            single(x), single(y), single(z)), at


# The inputs of the tests, and what is written.

def drawn_floats(number, count, low, span, zeros):
    """Floats by their bits, drawn from SHAKE256 over a label and a byte:
    five bytes for each. The first four are a word r, the lowest byte first,
    which gives the sign, the mantissa and the exponent field
    low + (r >> 23 & 255) % span. The float is a zero of its sign where the
    fifth byte is below `zeros`."""
    data = shake_256(b"ResonanceNet float32 test floats" + bytes([number])).digest(5 * count)
    out = []
    for i in range(count):
        r = int.from_bytes(data[5 * i:5 * i + 4], "little")
        bits = r & 0x807FFFFF | (low + (r >> 23 & 255) % span) << 23
        out.append(bits & 0x80000000 if data[5 * i + 4] < zeros else bits)
    return out


def digest(floats):
    return shake_256(b"".join(bits.to_bytes(4, "little") for bits in floats)).hexdigest(32)


# Mantissas without their highest bit: the least and the most, their
# neighbours, the middle, and one of alternating bits.
PATTERNS = [0x000000, 0x7FFFFF, 0x000001, 0x400000, 0x7FFFFE, 0x2AAAAA]
BASES = [1, 100, 227]
APART = 28


def swept_sums():
    """Sums of floats whose exponents are up to 27 apart, at the lower end
    of the exponents, in their middle and at the upper end."""
    out = []
    for base in BASES:
        for apart in range(APART):
            for high in PATTERNS:
                for low in PATTERNS:
                    for signs in range(4):
                        a = (signs & 1) << 31 | (base + apart) << 23 | high
                        b = (signs >> 1) << 31 | base << 23 | low
                        out += [add(a, b), add(b, a)]
    return out


def swept_squares():
    """The squares of floats of every exponent."""
    return [square(sign << 31 | field << 23 | pattern)
            for field in range(1, 255) for pattern in PATTERNS for sign in range(2)]


ONE_FLOAT = 0x3F800000
INFINITY = 0x7F800000
NAN = 0x7FC00000
MINUS = 0x80000000

# Pairs of floats whose sums are about what a float counts as.
SUMMED = [
    (0, 0), (MINUS, MINUS), (MINUS, 0), (ONE_FLOAT, 0), (0, ONE_FLOAT | MINUS),
    (ONE_FLOAT, ONE_FLOAT | MINUS), (0x00000001, ONE_FLOAT), (0x007FFFFF, 0x807FFFFF),
    (0x007FFFFF, 0x00800000), (INFINITY, ONE_FLOAT), (INFINITY | MINUS, ONE_FLOAT),
    (INFINITY, INFINITY | MINUS), (NAN, NAN), (NAN | MINUS, 0x7FFFFFFF), (LARGEST, LARGEST),
    (LARGEST | MINUS, LARGEST | MINUS), (LARGEST, 0x73000000), (LARGEST, 0x73000001),
    (0x00800001, 0x80800000), (0x00800000, 0x00800000), (0x00FFFFFF, 0x80800000),
    (0x4B800000, ONE_FLOAT), (0x4B800001, ONE_FLOAT), (0x4B800000, 0x40400000),
]
SQUARED = [0, MINUS, ONE_FLOAT, ONE_FLOAT | MINUS, 0x00000001, 0x007FFFFF, INFINITY,
           INFINITY | MINUS, NAN, LARGEST, 0x00800000, 0x1FFFFFFF, 0x20000000, 0x5F7FFFFF,
           0x5F800000, 0x3FB504F3, 0x3FB504F4]

# Drawn floats for the sum and the square: the number of the floats, how
# many pairs, and the three parameters of drawn_floats.
DRAWN = [
    (1, 4096, 100, 50, 16),
    (2, 4096, 1, 254, 8),
    (3, 4096, 125, 4, 0),
    (4, 4096, 0, 256, 0),
]

# Vectors for float32_norm: number, vectors, length and the parameters.
NORMED = [
    (11, 3, 64, 124, 4, 0),
    (12, 2, 128, 100, 40, 26),
    (13, 1, 4096, 120, 8, 5),
    (14, 4, 64, 1, 254, 0),
    (15, 2, 192, 127, 1, 128),
    (16, 1, 65536, 110, 30, 0),
    (17, 5, 1, 120, 10, 0),
    (18, 3, 7, 100, 30, 60),
    (19, 2, 64, 120, 4, 256),
    (20, 2, 1000, 0, 256, 0),
]

# Vectors for float32_turn: number, vectors, length, first place, period,
# whether the turn goes back, and the parameters.
TURNED = [
    (31, 4, 64, 0, 4, 0, 120, 10, 0),
    (32, 8, 128, 0, 3, 0, 120, 10, 10),
    (33, 2, 192, 1000, 2, 1, 110, 30, 0),
    (34, 3, 64, (1 << 40) + 12345, 5, 0, 1, 254, 20),
    (35, 3, 64, (1 << 64) - 2, 7, 1, 120, 10, 0),
    (36, 64, 64, 0, 64, 0, 124, 6, 0),
    (37, 2, 64, 77, 1, 0, 0, 256, 0),
]

# Scores for float32_softmax: number, rows, length, the power of two that
# the scores are taken times, whether a row has its first scores alone, and
# the parameters.
SHARED = [
    (51, 64, 64, -3, 1, 125, 6, 0),
    (52, 4, 256, 0, 0, 120, 10, 0),
    (53, 128, 64, -3, 1, 100, 50, 20),
    (54, 3, 1000, 0, 0, 127, 4, 0),
    (55, 2, 64, 30, 0, 130, 20, 0),
    (56, 2, 64, -64, 0, 100, 80, 0),
    (57, 4, 1, 0, 1, 120, 10, 0),
    (58, 2, 64, 0, 0, 0, 256, 0),
    (59, 2, 64, 64, 1, 60, 10, 0),
]

# Vectors of floats that are all the same, for float32_norm(): the float
# and the length.
SAME = [(LARGEST, 65536), (0x00800000, 65536), (LARGEST, 1), (0x00800000, 1), (ONE_FLOAT, 3),
        (0xC0200000, 1000), (NAN, 7), (0x00000001, 5), (0x3F800001, 65535), (0xFF800000, 2),
        (0x7F000000, 4), (0x01000000, 4096), (0x3EAAAAAB, 3)]

# Vectors of one float and others that are all the same, with the other
# sign and an exponent that is lower by `down`, for float32_norm(): the
# exponent field of the one, whose mantissa is the least, the mantissa of
# the others without its highest bit, `down` and the length.
MIXED = ([(127, small, down, length)
          for length in (2, 64, 4096, 65536)
          for down in (0, 1, 4, 7, 8, 9, 12, 22, 23, 24, 25, 40)
          for small in (0x7FFFFF, 0x000000, 0x35A7C3)] +
         [(254, 0x7FFFFF, 0, 65536), (254, 0x7FFFFF, 23, 65536), (60, 0x000001, 23, 65536),
          (41, 0x7FFFFF, 40, 3), (24, 0x7FFFFF, 23, 65536), (1, 0x000000, 0, 65536)])

# Vectors that are drawn and then have one float for their first, for
# float32_norm(): the number of the floats, the length, the one, and the
# two parameters of the exponents. The others lie so far below the one
# that their squares count for a few units of the sum each, or for none.
AMONG = [
    (81, 65536, ONE_FLOAT, 104, 1),
    (82, 65536, ONE_FLOAT, 97, 4),
    (83, 4096, ONE_FLOAT, 103, 2),
    (84, 65536, 0x3FB504F3, 104, 1),
    (85, 65536, 0x7F7FFFFF, 229, 4),
    (86, 65536, 0x3FB504F3, 97, 4),
    (88, 65536, 0x3FFFFFFF, 90, 8),
]

# Floats and gradients for float32_square_back(): zeros, floats that count
# as zero and floats that are not finite, products at both ends of the
# floats and on the middle between two of them.
BACKED = [
    (0, ONE_FLOAT), (MINUS, ONE_FLOAT), (ONE_FLOAT, 0), (ONE_FLOAT, MINUS),
    (ONE_FLOAT, ONE_FLOAT), (ONE_FLOAT, ONE_FLOAT | MINUS), (ONE_FLOAT | MINUS, 0x40A00000),
    (0x007FFFFF, ONE_FLOAT), (ONE_FLOAT, 0x007FFFFF), (INFINITY, ONE_FLOAT),
    (NAN, ONE_FLOAT | MINUS), (INFINITY | MINUS, ONE_FLOAT), (ONE_FLOAT, INFINITY),
    (ONE_FLOAT, NAN | MINUS), (LARGEST, LARGEST), (0x00800000, 0x00800000),
    (0x20000000, 0x1F800000), (0x1F800000, 0x1F800000), (0x1FFFFFFF, 0x1F800000),
    (0x1FFFFFFF, 0x9FFFFFFF), (0x3F800001, 0x3FC00000), (0x3F800003, 0x3FC00000),
    (0x3F800001, 0xBFC00000), (0x5F000000, 0x5F800000), (0x5EFFFFFF, 0x5F800000),
    (0x5EFFFFFF, 0xDF800001), (0x3F000000, 0x40490FDB),
]


def swept_backs():
    """What comes back through the square for floats of five exponents and
    gradients of five."""
    return [square_back((signs & 1) << 31 | field << 23 | high,
                        (signs >> 1) << 31 | other << 23 | low)
            for field in (1, 64, 127, 190, 254) for other in (1, 63, 127, 191, 254)
            for high in PATTERNS for low in PATTERNS for signs in range(4)]


# Vectors for float32_norm_back(): the number of the floats, how many
# vectors, their length, the three parameters of the floats and the three of
# the gradients, which are drawn under the next number. Where the last is
# set the floats are divided by float32_norm() first, and that gives the
# scales; else they are taken as they are, with scales drawn under the
# number after the next.
NORMED_BACK = [
    (101, 3, 64, 124, 4, 0, 120, 10, 0, 1),
    (104, 2, 128, 100, 40, 26, 110, 20, 10, 1),
    (107, 1, 4096, 120, 8, 5, 125, 4, 0, 1),
    (110, 4, 64, 1, 254, 0, 1, 254, 0, 0),
    (113, 2, 192, 100, 60, 30, 90, 70, 40, 0),
    (116, 1, 65536, 110, 30, 0, 120, 12, 0, 1),
    (119, 5, 1, 120, 10, 0, 120, 10, 0, 1),
    (122, 3, 7, 100, 30, 60, 100, 30, 60, 0),
    (125, 2, 1000, 0, 256, 0, 0, 256, 0, 0),
    (128, 2, 64, 120, 4, 256, 120, 4, 0, 1),
]

# Rows for float32_softmax_back(): the number of the scores, rows, length,
# the power of two, whether a row has its first scores alone, the three
# parameters of the scores and the three of the gradients, which are drawn
# under the next number. Where the last is set the scores go through
# float32_softmax() first; else they are taken as the shares themselves.
SHARED_BACK = [
    (151, 64, 64, -3, 1, 125, 6, 0, 120, 10, 0, 1),
    (154, 4, 256, 0, 0, 120, 10, 0, 110, 30, 10, 1),
    (157, 128, 64, -3, 1, 100, 50, 20, 1, 254, 0, 1),
    (160, 3, 1000, 0, 0, 127, 4, 0, 125, 4, 0, 1),
    (163, 2, 64, 30, 0, 130, 20, 0, 120, 10, 0, 1),
    (166, 2, 64, -64, 0, 100, 80, 0, 100, 80, 0, 0),
    (169, 4, 1, 0, 1, 120, 10, 0, 120, 10, 0, 1),
    (172, 2, 64, 64, 0, 0, 256, 0, 0, 256, 0, 0),
    (175, 1, 65536, 0, 0, 127, 3, 0, 120, 12, 0, 1),
    (178, 3, 64, 5, 1, 110, 30, 30, 110, 30, 30, 0),
]

# Rows of one product and others that are all the same and lie below it,
# for the sums of products of both functions of the way back: the exponent
# that the others have less, their mantissa without its highest bit, the
# sign of their gradients, and the length.
UNDER = ([(down, small, sign, length)
          for length in (2, 64, 4096, 65536)
          for down in (0, 1, 9, 10, 27, 36, 37, 38, 39, 60)
          for small in (0x7FFFFF, 0x000000, 0x35A7C3)
          for sign in (0, 1)])



def tied(length, mantissa, left):
    """A vector whose products come to a sum that, over its length, lies
    above the middle between two floats by less than the division shows:
    with the highest bit of the sum at the top of 64 bits, the whole
    quotient is `mantissa` with a half below it, and what is left over is
    `left` times the unit of the sum there. All but three of its pairs are
    1.5 with one gradient; two are 1 with gradients that bring the sum to
    what it is to be; and the last is 1 with the gradient nothing, to
    which the mean itself comes back. Returns the pairs as floats."""
    total = length * (2 * mantissa + 1) * (1 << 13) + left
    assert total.bit_length() == 52 and mantissa % 2 == 0
    whole, rest = divmod(total << 12, length)
    assert whole == mantissa << 26 | 1 << 25 and rest == left << 12 != 0
    # What the many pairs come to, each 3 * 2^12 times the mantissa of its
    # gradient, and what is left for the two.
    each = (total - (1 << 25)) // ((length - 3) * 3 * (1 << 12))
    rest = total - (length - 3) * 3 * (1 << 12) * each
    assert 1 << 23 <= each < 1 << 24
    for down in (12, 11, 10, 9):
        unit = 1 << (13 - down)
        fine = (1 << 23) + (rest - (1 << 23)) % unit
        coarse, none = divmod(rest - fine, unit)
        if none == 0 and 1 << 23 <= coarse < 1 << 24:
            break
    else:
        raise AssertionError("no two gradients for the rest")
    pairs = ([(0x3FC00000, 127 << 23 | each & 0x7FFFFF)] * (length - 3)
             + [(ONE_FLOAT, (127 - down) << 23 | coarse & 0x7FFFFF),
                (ONE_FLOAT, (127 - 13) << 23 | fine & 0x7FFFFF), (ONE_FLOAT, 0)])
    assert products([y for y, g in pairs], [g for y, g in pairs]) == (total, 254)
    # The mean is the float above the middle, and without what is left
    # over it would be the one below.
    mean = made(Fraction(total, length) * power(254 - 290))
    assert parts(mean)[1] == mantissa + 1
    assert parts(made(whole * power(254 - 290 - 12)))[1] == mantissa
    return pairs


# Vectors for the way back of the norm that are made for what the sum of
# their products is, each as all its pairs but three, which are the same,
# and the three. The first two have a mean on the middle between two floats
# with something left over, which only a vector of more than 8192 floats
# can have. In the third the products come to one unit of the sum: two
# that are equal with the two signs, and one 47 bits below them. In the
# last two a pair with a zero has larger exponents than every product.
ALONG = [(16385, tied(16385, (1 << 23) + 2, 1)), (16385, tied(16385, 0xB504F4, 3)),
         (4, [(0x3FC00000, 0x3FC00000), (0x3FC00000, 0xBFC00000), (0x3FC00000, 0x2D400000),
              (ONE_FLOAT, 0)]),
         (4, [(0x3FC00000, 0x32C8A6E3), (0, LARGEST), (0x3F9E3779, 0x32B504F3),
              (ONE_FLOAT, 0)]),
         (4, [(0x3FC00000, 0x32C8A6E3), (LARGEST, 0), (0x3F9E3779, 0x32B504F3),
              (ONE_FLOAT, 0)])]

# Sums of products for the parts of float32.c: two rows of drawn floats,
# the number of the first, the length and the parameters of the two.
TOTALS = [
    (201, 64, 120, 10, 0, 120, 10, 0),
    (203, 1, 120, 10, 0, 120, 10, 0),
    (205, 300, 1, 254, 0, 1, 254, 0),
    (207, 4096, 100, 40, 20, 100, 40, 20),
    (209, 65536, 126, 2, 0, 126, 2, 0),
    (211, 64, 0, 256, 100, 0, 256, 100),
    (213, 7, 120, 4, 256, 120, 4, 0),
    (215, 64, 120, 10, 0, 120, 10, 0),
    (217, 1000, 1, 254, 30, 100, 60, 30),
    (219, 2, 1, 254, 0, 1, 254, 0),
    (221, 4096, 90, 76, 0, 90, 76, 0),
]

# Whole numbers, counts and the exponents of their units, for the mean of a
# sum: quotients that are whole, that lie on the middle between two floats
# and next to it, and that leave something over. In the last two lines the
# sum has 63 bits and its quotient lies on a middle, or so little above one
# that no bit of the quotient shows it, or above one by its last bit and
# something more.
MEANS = [
    (1, 1, 0), (-1, 1, 0), (3, 2, 0), (1, 3, 0), (-5, 7, 3), (2, 3, -200), (10, 5, 100),
    ((1 << 24) + 1, 2, 0), ((1 << 24) + 3, 2, 0), (3 * ((1 << 24) + 1), 3, 0),
    (3 * ((1 << 24) + 3), 3, 0), (3 * ((1 << 24) + 1) + 1, 3, 0),
    (3 * ((1 << 24) + 1) - 1, 3, 0), (3 * ((1 << 24) + 3) + 1, 3, 0),
    (-(3 * ((1 << 24) + 3) - 1), 3, 0),
    ((1 << 62) - 1, 65536, -30), (-(1 << 62) + 1, 65535, -30), ((1 << 61) + 1, 1, 0),
    (65536, 65536, 0), (65535, 65536, 0), (1, 65536, -110), (1, 65536, -111),
    ((1 << 62) - 1, 1, 66), ((1 << 62) - 1, 3, 67), (12345678901234567, 4097, -60),
    (3 * ((1 << 61) + (1 << 37)), 3, -40), (3 * ((1 << 61) + (1 << 37)) + 1, 3, -40),
    (-3 * ((1 << 61) + (1 << 37)) - 1, 3, -40), (3 * ((1 << 61) + (3 << 37)), 3, -40),
    (3 * ((1 << 61) + (3 << 37)) - 1, 3, -40),
    ((1 << 62) + (1 << 38), 65536, -30), ((1 << 62) + (1 << 38) + 1, 65536, -30),
    (-(1 << 62) - (1 << 38) - 1, 65536, -30), ((1 << 62) + (3 << 38) - 1, 65536, -30),
    (3 * ((1 << 61) + (1 << 37)) + 2, 3, -40), (-3 * ((1 << 61) + (1 << 37)) - 2, 3, -40),
    ((1 << 62) + (1 << 38) + (1 << 15) + 1, 65536, -30),
]

# The step. Weights with their two means and a gradient, and the four
# numbers of a step: the rate, the parts by which the means move, and the
# floor. The first lines step from means of nothing; then gradients of
# nothing; a mean of squares that is below zero, whose root is nothing;
# numbers at the two limits and what is not finite; and steps of other
# rates and parts.
RATE, PART, PART_SQUARES, FLOOR = 0x3A83126F, 0x3DCCCCCD, 0x3D4CCCCD, 0x2B8CBCCC
STEPS = [(ONE_FLOAT, 0, 0, ONE_FLOAT), (ONE_FLOAT, 0, 0, ONE_FLOAT | MINUS),
         (0, 0, 0, 0x40490FDB), (0xBF000000, 0, 0, 0x3A83126F),
         (ONE_FLOAT, 0x3DCCCCCD, 0x3D4CCCCD, 0), (ONE_FLOAT, 0xBDCCCCCD, 0x3D4CCCCD, MINUS),
         (ONE_FLOAT, 0, 0, 0), (0, 0, 0, 0),
         (ONE_FLOAT, 0x3DCCCCCD, 0xBD4CCCCD, 0), (ONE_FLOAT, 0x3DCCCCCD, 0xC0000000, ONE_FLOAT),
         (ONE_FLOAT, ONE_FLOAT, MINUS, 0),
         (ONE_FLOAT, 0, 0, LARGEST), (ONE_FLOAT, 0, 0, LARGEST | MINUS),
         (LARGEST, LARGEST | MINUS, 0, LARGEST | MINUS), (LARGEST, 0, LARGEST, LARGEST),
         (ONE_FLOAT, 0, 0, 0x00800000), (ONE_FLOAT, 0x00800000, 0x00800000, 0x00800000),
         (0x00800000, 0, 0, 0x00FFFFFF), (ONE_FLOAT, 0x007FFFFF, 0x007FFFFF, 0x007FFFFF),
         (ONE_FLOAT, 0, 0, INFINITY), (ONE_FLOAT, NAN, INFINITY, NAN | MINUS),
         (INFINITY | MINUS, 0, 0, ONE_FLOAT), (ONE_FLOAT, 0x20000000, 0x00800000, 0x20000001),
         (0x3F7FFFFF, 0x3E99999A, 0x3DB851EC, 0x3F19999A)]
STEPS = [row + (RATE, PART, PART_SQUARES, FLOOR) for row in STEPS] + [
    (ONE_FLOAT, 0x3DCCCCCD, 0x3D4CCCCD, ONE_FLOAT, 0, PART, PART_SQUARES, FLOOR),
    (ONE_FLOAT, 0x3DCCCCCD, 0x3D4CCCCD, ONE_FLOAT, RATE | MINUS, PART, PART_SQUARES, FLOOR),
    (ONE_FLOAT, 0x3DCCCCCD, 0x3D4CCCCD, 0x40490FDB, RATE, ONE_FLOAT, ONE_FLOAT, FLOOR),
    (ONE_FLOAT, 0x3DCCCCCD, 0x3D4CCCCD, 0x40490FDB, RATE, 0, 0, FLOOR),
    (ONE_FLOAT, 0x3DCCCCCD, 0x3D4CCCCD, 0x40490FDB, RATE, PART, PART_SQUARES, LARGEST),
    (ONE_FLOAT, 0x3DCCCCCD, 0x3D4CCCCD, 0x40490FDB, RATE, PART, PART_SQUARES, 0x00800000),
    (ONE_FLOAT, 0, 0, 0x00800000, LARGEST, PART, PART_SQUARES, 0x00800000),
    (ONE_FLOAT, 0x3DCCCCCD, 0x3D4CCCCD, 0x40490FDB, INFINITY, NAN, INFINITY | MINUS, INFINITY),
    (ONE_FLOAT, 0x3DCCCCCD, 0x3D4CCCCD, 0x40490FDB, 0x3D800000, 0x3E000000, 0x3D000000,
     0x358637BD),
]

# Drawn steps: the number under which the weights, their two means and the
# gradients are drawn, one after another, the count of the weights, the
# first exponent field and the span of each of the four, whether the means
# of the squares are taken without their signs, as a step leaves them, and
# the four numbers of the step.
STEPPED = [
    (181, 4096, (120, 8), (115, 10), (105, 20), (115, 10), 1, RATE, PART, PART_SQUARES, FLOOR),
    (182, 4096, (100, 50), (100, 50), (80, 90), (100, 50), 1, 0x3D800000, 0x3E000000,
     0x3D000000, 0x358637BD),
    (183, 4096, (1, 254), (1, 254), (1, 254), (1, 254), 0, RATE, PART, PART_SQUARES, FLOOR),
    (184, 4096, (0, 256), (0, 256), (0, 256), (0, 256), 0, 0xBA83126F, 0x3F7FBE77, 0x3A83126F,
     0x00800000),
    (185, 1, (120, 8), (115, 10), (105, 20), (115, 10), 1, RATE, PART, PART_SQUARES, FLOOR),
]


def stepped(number, count, weights, firsts, seconds, gradients, plain, *step):
    """What a drawn step leaves: the weights, then the two means."""
    arrays = [drawn_floats(number, 4 * count, 0, 256, 0)[i * count:(i + 1) * count]
              for i in range(4)]
    for array, (low, span) in zip(arrays, (weights, firsts, seconds, gradients)):
        array[:] = [bits & 0x807FFFFF | (low + (bits >> 23 & 255) % span) << 23 for bits in array]
    if plain:
        arrays[2] = [bits & 0x7FFFFFFF for bits in arrays[2]]
    out = [adam(w, m, v, g, *step) for w, m, v, g in zip(*arrays)]
    return [row[i] for i in range(3) for row in out]


# Floats for the root of the parts of float32.c: squares of whole numbers
# and of halves; mantissas at both ends with an even exponent and an odd
# one, at the limits too; the two whose roots lie nearest below the middle
# between two floats; what has no root; and roots just above a middle.
def near_roots():
    """Floats whose root lies as little above the middle between two floats
    as the root of a float can: the whole part of it, to the 31 or 32 bits
    that float32.c takes, is on the middle or one above it, and something
    is left over."""
    found = []
    for odd in (0, 1):
        for above in (0, 1):
            mantissa, count = (1 << 23) + 4099 * (2 * odd + above), 0
            while count < 3:
                mantissa += 1
                root = isqrt(mantissa << (38 + odd))
                dropped = root.bit_length() - 24
                if root & ((1 << dropped) - 1) == (1 << (dropped - 1)) + above:
                    found.append((128 - odd) << 23 | mantissa & 0x7FFFFF)
                    count += 1
    return found


ROOTS = [0x40800000, 0x41100000, 0x3E800000, 0x40000000, 0x3F800000, 0x3F000000, 0x3F800001,
         0x3F7FFFFF, 0x3FFFFFFF, 0x3F000001, 0x00800000, 0x00800001, 0x00FFFFFF, 0x01000000,
         0x7F7FFFFF, 0x7EFFFFFF, 0x7F000000, 0x7E800001, 0x4B7FFFFF, 0x4A800001, 0x40490FDB,
         0, MINUS, 0xBF800000, 0xFF7FFFFF, 0x007FFFFF] + near_roots()


def near_quotients():
    """Pairs of mantissas whose quotient lies as little above the middle
    between two floats as a quotient can: the whole part of it, to the 39
    or 40 bits that float32.c takes, is on the middle or one above it, and
    something is left over. And such pairs with the other float one less
    or one more, which are plainly on one side."""
    found = []
    for bits, above in ((39, 0), (39, 1), (40, 0), (40, 1)):
        divisor = 0x800001 + 7919 * (bits + above)
        while len([1 for row in found if row[2] == (bits, above)]) < 3:
            divisor += 2
            for mantissa in range(1 << 23, 1 << 24, 1021):
                middle = mantissa << (bits - 24) | 1 << (bits - 25)
                dividend = -(-(divisor * (middle + above)) >> 39)
                whole, rest = divmod(dividend << 39, divisor)
                if dividend < 1 << 24 and whole == middle + above and rest and (
                        whole.bit_length() == bits and dividend >= 1 << 23):
                    found.append((dividend, divisor, (bits, above)))
                    break
    return [(a, b) for a, b, _ in found]


QUOTIENTS = ([(ONE_FLOAT, ONE_FLOAT), (0x40C00000, 0x40400000), (ONE_FLOAT, 0x40400000),
              (0x40000000 | MINUS, 0x40400000), (ONE_FLOAT, 0x40400000 | MINUS),
              (0xC0A00000, 0xC0E00000), (0, ONE_FLOAT), (0, LARGEST | MINUS),
              (LARGEST, 0x00800000), (0x00800000, LARGEST), (LARGEST, LARGEST),
              (0x00800000, 0x00800000), (0x00800000, 0x40000000), (0x00FFFFFF, 0x40000000),
              (0x01000000, 0x40000000), (LARGEST, 0x3F000000), (LARGEST, 0x3F7FFFFF),
              (0x3F800001, 0x3F7FFFFF), (0x3F7FFFFF, 0x3F800001), (0x7F000000, 0x3EFFFFFF)]
             + [(0x40000000 | a & 0x7FFFFF, 0x41800000 | b & 0x7FFFFF) for a, b in near_quotients()]
             + [(0x40000000 | (a + more) & 0x7FFFFF, 0x41800000 | b & 0x7FFFFF)
                for a, b in near_quotients()[::3] for more in (-1, 1)])

# Steps whose quotient lies on such a middle or one above it, with something
# left over: the gradient is the first mean, which so stays, the mean of
# the squares stays nothing, and the weight goes from nothing by the whole
# quotient of the mean and the floor. A step is the one place where a card
# is asked for a quotient.
STEPS += [(0, 0x40000000 | a & 0x7FFFFF, 0, 0x40000000 | a & 0x7FFFFF, ONE_FLOAT, PART, 0,
           0x41800000 | b & 0x7FFFFF) for a, b in near_quotients()]

# The angles and the numbers that the parts of float32.c are swept over.
SWEPT = 65536


def swept_angles():
    out = bytearray()
    for i in range(SWEPT):
        (c_sign, c), (s_sign, s) = sine_cosine_of(0x9E3779B97F4A7C15 * i % (1 << 64))
        out += c.to_bytes(8, "little") + s.to_bytes(8, "little") + bytes([c_sign + 2 * s_sign])
    return shake_256(bytes(out)).hexdigest(32)


def swept_powers():
    out = bytearray()
    for i in range(SWEPT):
        below = (0xC2B2AE3D27D4EB4F * i % (1 << 32)) >> i % 12
        out += exponential(below).to_bytes(8, "little")
    return shake_256(bytes(out)).hexdigest(32)


# Rows of one score and others that are all the same, for
# float32_softmax(): the two scores, as numbers, the length and the power
# of two.
TWO = ([(at, at - below, length, 0)
        for length in (2, 65, 4096, 65536)
        for below in (0, power(-26), Fraction(1, 370), Fraction(1, 3), 1, 3,
                      Fraction(1109, 200), Fraction(1109, 100), 20, Fraction(2218, 100),
                      Fraction(2219, 100), 23, 63, 64, 65)
        for at in (0, 5)] +
       [(1 << 40, 1 << 36, 2, 0), (-(1 << 50), (1 << 36) - 4096, 2, 0),
        (-(1 << 50), (1 << 36) - 4096, 2, -1), (1 << 20, (1 << 20) - 1, 3, 16),
        (power(-60), -power(-60), 3, 64), (3, 2, 1000, -64)])

# Rows in which the lowest of the 32 bits below the index of a power
# decides a share. The others lie below the first score by one of the few
# numbers of 2^-26 at which that bit changes the power, as the last five of
# BELOWS do, and by one of the fewer at which a share of a row of this
# length is another float for it: about one number in thirty million.
LOWEST = [(0x06BA1DD1, 2), (0x06BA2961, 2), (0x06BA0756, 65), (0x06BAA98A, 4096)]
TWO += [(Fraction(below & 7, 1 << 26), -Fraction(below & ~7, 1 << 26), length, 0)
        for below, length in LOWEST]


def check_lowest():
    """The rows of LOWEST are what they are listed for: of the first two,
    the one has another share for the first score without that bit and
    the other for the second."""
    changed = []
    for (below, length), (one, others, _, shift) in zip(LOWEST, TWO[-len(LOWEST):]):
        row = [float_of(one)] + [float_of(others)] * (length - 1)
        assert value(row[0]) == one and value(row[1]) == others
        assert as_fixed(row[0], shift) - as_fixed(row[1], shift) == below
        shares = softmax(row, shift, length)
        without = softmax(row, shift, length, 0xFFFFFFFE)
        changed.append((shares[0] != without[0], shares[1] != without[1]))
        assert any(changed[-1]), below
    assert changed[:2] == [(True, False), (False, True)]

PHASES = ([i << 61 for i in range(8)] + [(i << 61) - 1 & (1 << 64) - 1 for i in range(8)] +
          [(i << 61) + (1 << 32) for i in range(8)] +
          [0x9E3779B97F4A7C15 * i % (1 << 64) for i in range(1, 25)])
# The last five are of the few numbers at which the lowest of the 32 bits
# below the index makes a difference: about one number in 150000.
BELOWS = ([0, 1, 2, 3, 1 << 17, (1 << 17) - 1, (1 << 26) - 1, 1 << 26, (1 << 26) + 1,
           (1 << 32) - 1, 1 << 32, (1 << 32) + 1, 1 << 63, 33 << 26, (33 << 26) - 1] +
          [0x9E3779B97F4A7C15 * i % (1 << 32) for i in range(1, 26)] +
          [0x06B9C78B, 0x06B9C94D, 0x14E21790, 0x2419585A, 0x3570592A])


def rows_of(floats, length):
    return [floats[at:at + length] for at in range(0, len(floats), length)]


def table(out, kind, name, numbers, width, per_line):
    out.append(f"static const {kind} {name}[] = {{")
    for i in range(0, len(numbers), per_line):
        out.append("    " + " ".join(f"0x{x:0{width}x}," for x in numbers[i:i + per_line]))
    out.append("};\n")


def main():
    check_constants()
    check_turn()
    check_exponential()
    check_lowest()
    check_rows()
    check_meaning()
    check_back_rows()
    check_step()
    out = ["""// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Known answers for float32_tests.c and float32_parts.c, written by
// float32_vectors.py from a model that follows the words of float32.h in
// whole numbers of any size and exact fractions. Do not edit; run the
// script again.

#ifndef TEST_FLOAT32_VECTORS_H
#define TEST_FLOAT32_VECTORS_H

#include <stddef.h>
#include <stdint.h>

// The numbers of the tables of float32.c, each worked out from what it
// stands for: the parts of a turn by which the 32 pairs of a head turn from
// one place to the next, the terms of the sine and of the cosine, the
// powers 2^-(i/256), the logarithm of e to the base two and the natural
// logarithm of two.
"""]
    table(out, "uint64_t", "float32_model_turns", TURNS, 16, 4)
    table(out, "uint32_t", "float32_model_sine", SINE, 8, 6)
    table(out, "uint32_t", "float32_model_cosine", COSINE, 8, 5)
    table(out, "uint32_t", "float32_model_powers", POWERS, 8, 8)
    out.append(f"static const uint64_t float32_model_log2_e = 0x{LOG2_E:08x};")
    out.append(f"static const uint64_t float32_model_ln_2 = 0x{LN_2:08x};\n")

    out.append("""// The cosine and the sine of angles that are given as parts of a turn in
// units of 2^-64: magnitudes in units of 2^-32, and whether each is below
// zero.
struct float32_model_angle {
    uint64_t phase;
    uint64_t cosine;
    uint64_t sine;
    bool cosine_negative;
    bool sine_negative;
};

static const struct float32_model_angle float32_model_angles[] = {""")
    for phase in PHASES:
        (c_sign, c), (s_sign, s) = sine_cosine_of(phase)
        out.append(f"    {{0x{phase:016x}, 0x{c:09x}, 0x{s:09x}, {str(bool(c_sign)).lower()}, "
                   f"{str(bool(s_sign)).lower()}}},")
    out.append("};\n")

    out.append("""// e to the power of minus a number that is given in units of 2^-26, in
// units of 2^-32.
struct float32_model_power {
    uint64_t below;
    uint64_t power;
};

static const struct float32_model_power float32_model_powers_of[] = {""")
    for below in BELOWS:
        out.append(f"    {{0x{below:016x}, 0x{exponential(below):09x}}},")
    out.append("};\n")

    out.append(f"""// The cosines and sines of the {SWEPT} angles 0x9e3779b97f4a7c15 * i modulo
// 2^64, for i from 0: the SHAKE256 of 32 bytes of the two magnitudes as
// eight bytes each, the lowest first, and a byte that is 1 for a cosine
// below zero plus 2 for a sine below zero.
static const char float32_model_swept_angles[] =
    "{swept_angles()}";

// The powers of the {SWEPT} numbers that are the lowest 32 bits of
// 0xc2b2ae3d27d4eb4f * i, shifted down by i % 12 bits: hashed as eight
// bytes each.
static const char float32_model_swept_powers[] =
    "{swept_powers()}";
""")

    out.append("""// Pairs of floats, by their bits, and their sum: about zeros, floats that
// count as zero, floats that are not finite, sums beyond the largest float
// and below the smallest, and sums on the middle between two floats.
struct float32_summed {
    uint32_t a;
    uint32_t b;
    uint32_t sum;
};

static const struct float32_summed float32_summed[] = {""")
    for a, b in SUMMED:
        out.append(f"    {{0x{a:08x}, 0x{b:08x}, 0x{add(a, b):08x}}},")
    out.append("};\n")

    out.append("""// Floats and their squares, of the same kinds.
struct float32_squared {
    uint32_t value;
    uint32_t square;
};

static const struct float32_squared float32_squared[] = {""")
    for a in SQUARED:
        out.append(f"    {{0x{a:08x}, 0x{square(a):08x}}},")
    out.append("};\n")

    out.append(f"""// Sums of floats whose exponents are apart by every number from 0 to
// {APART - 1}. The fields of the lower exponents are {BASES[0]}, {BASES[1]} and {BASES[2]}, the
// mantissas without their highest bit are 0x000000, 0x7fffff, 0x000001,
// 0x400000, 0x7ffffe and 0x2aaaaa, and the signs are all four pairs: in
// that order of the loops, with the sign of the float of the higher
// exponent in the lowest bit of the pair, the sums a + b and b + a of each,
// as four bytes each, the lowest first. This is their SHAKE256 of 32 bytes.
static const char float32_swept_sums[] =
    "{digest(swept_sums())}";

// The squares of the floats of every exponent field from 1 to 254 with
// each of these mantissas, above zero and below it, hashed likewise.
static const char float32_swept_squares[] =
    "{digest(swept_squares())}";

// Floats that the test draws from SHAKE256 over "ResonanceNet float32 test
// floats" and the byte `number`: five bytes for each float. The first four
// are a word r, the lowest byte first, which gives the sign, the mantissa
// and the exponent field low + (r >> 23 & 255) % span; the float is a zero
// of its sign where the fifth byte is below `zeros`. All digests below are
// the SHAKE256 of 32 bytes of floats as four bytes each, the lowest first.
//
// Twice `count` floats: the sums of the first half with the second, and the
// squares of the first half.
struct float32_drawn {{
    uint8_t number;
    size_t count;
    unsigned low;
    unsigned span;
    unsigned zeros;
    const char *sums;
    const char *squares;
}};

static const struct float32_drawn float32_drawn[] = {{""")
    for number, count, low, span, zeros in DRAWN:
        floats = drawn_floats(number, 2 * count, low, span, zeros)
        sums = [add(a, b) for a, b in zip(floats[:count], floats[count:])]
        squares = [square(a) for a in floats[:count]]
        out.append(f"    {{{number}, {count}, {low}, {span}, {zeros},")
        out.append(f'     "{digest(sums)}",')
        out.append(f'     "{digest(squares)}"}},')
    out.append("};\n")

    out.append("""// Vectors for float32_norm(): what they become, and their scales.
struct float32_normed {
    uint8_t number;
    size_t rows;
    size_t length;
    unsigned low;
    unsigned span;
    unsigned zeros;
    const char *normed;
    const char *scales;
};

static const struct float32_normed float32_normed[] = {""")
    for number, rows, length, low, span, zeros in NORMED:
        normed, scales = [], []
        for row in rows_of(drawn_floats(number, rows * length, low, span, zeros), length):
            one, scale = norm(row)
            check_norm(row, one, scale)
            normed += one
            scales.append(scale)
        out.append(f"    {{{number}, {rows}, {length}, {low}, {span}, {zeros},")
        out.append(f'     "{digest(normed)}",')
        out.append(f'     "{digest(scales)}"}},')
    out.append("};\n")

    out.append("""// Vectors for float32_turn(), with the place of the first, the period of
// the places and whether the turn goes back.
struct float32_turned {
    uint8_t number;
    size_t rows;
    size_t length;
    uint64_t first;
    size_t period;
    bool back;
    unsigned low;
    unsigned span;
    unsigned zeros;
    const char *turned;
};

static const struct float32_turned float32_turned[] = {""")
    for number, rows, length, first, period, back, low, span, zeros in TURNED:
        turned = []
        floats = rows_of(drawn_floats(number, rows * length, low, span, zeros), length)
        for r, row in enumerate(floats):
            place = (first + r % period) % (1 << 64)
            one = turn(row, place, back)
            check_turned(row, place, back, one)
            turned += one
        out.append(f"    {{{number}, {rows}, {length}, UINT64_C({first}), {period}, "
                   f"{str(bool(back)).lower()}, {low}, {span}, {zeros},")
        out.append(f'     "{digest(turned)}"}},')
    out.append("};\n")

    out.append("""// Scores for float32_softmax(), with the power of two that they are taken
// times and whether a row has its first scores alone.
struct float32_shared {
    uint8_t number;
    size_t rows;
    size_t length;
    int power;
    bool causal;
    unsigned low;
    unsigned span;
    unsigned zeros;
    const char *shares;
};

static const struct float32_shared float32_shared[] = {""")
    for number, rows, length, shift, causal, low, span, zeros in SHARED:
        shares = []
        floats = rows_of(drawn_floats(number, rows * length, low, span, zeros), length)
        for r, row in enumerate(floats):
            taken = r % length + 1 if causal else length
            one = softmax(row, shift, taken)
            check_softmax(row, shift, taken, one)
            shares += one
        out.append(f"    {{{number}, {rows}, {length}, {shift}, {str(bool(causal)).lower()}, "
                   f"{low}, {span}, {zeros},")
        out.append(f'     "{digest(shares)}"}},')
    out.append("};\n")

    out.append("""// Vectors of `length` floats that are all `value`, for float32_norm():
// what each of them becomes, and the scale.
struct float32_same {
    uint32_t value;
    size_t length;
    uint32_t normed;
    uint32_t scale;
};

static const struct float32_same float32_same[] = {""")
    for bits, length in SAME:
        row = [bits] * length
        normed, scale = norm(row)
        check_norm(row, normed, scale)
        assert normed == normed[:1] * length
        out.append(f"    {{0x{bits:08x}, {length}, 0x{normed[0]:08x}, 0x{scale:08x}}},")
    out.append("};\n")

    out.append("""// Vectors of `length` floats that are drawn like the others, without
// zeros, and then have `one` for their first float: what float32_norm()
// makes of them, and the scale.
struct float32_among {
    uint8_t number;
    size_t length;
    uint32_t one;
    unsigned low;
    unsigned span;
    const char *normed;
    uint32_t scale;
};

static const struct float32_among float32_among[] = {""")
    for number, length, one, low, span in AMONG:
        row = [one] + drawn_floats(number, length, low, span, 0)[1:]
        normed, scale = norm(row)
        check_norm(row, normed, scale)
        out.append(f"    {{{number}, {length}, 0x{one:08x}, {low}, {span},")
        out.append(f'     "{digest(normed)}", 0x{scale:08x}}},')
    out.append("};\n")

    out.append("""// Vectors of `length` floats for float32_norm(), the first of them `one`
// and every other `others`: what the two become, and the scale.
struct float32_mixed {
    uint32_t one;
    uint32_t others;
    size_t length;
    uint32_t normed;
    uint32_t normed_others;
    uint32_t scale;
};

static const struct float32_mixed float32_mixed[] = {""")
    for top, small, down, length in MIXED:
        row = [top << 23] + [(top - down) << 23 | small | 1 << 31] * (length - 1)
        normed, scale = norm(row)
        check_norm(row, normed, scale)
        assert normed[1:] == normed[1:2] * (length - 1)
        out.append(f"    {{0x{row[0]:08x}, 0x{row[1]:08x}, {length}, 0x{normed[0]:08x}, "
                   f"0x{normed[1]:08x}, 0x{scale:08x}}},")
    out.append("};\n")

    out.append("""// Rows of `length` scores for float32_softmax(), the first of them `one`
// and every other `others`: their shares.
struct float32_two {
    uint32_t one;
    uint32_t others;
    size_t length;
    int power;
    uint32_t share;
    uint32_t shares;
};

static const struct float32_two float32_two[] = {""")
    for one, others, length, shift in TWO:
        row = [float_of(one)] + [float_of(others)] * (length - 1)
        shares = softmax(row, shift, length)
        check_softmax(row, shift, length, shares)
        assert shares[1:] == shares[1:2] * (length - 1)
        out.append(f"    {{0x{row[0]:08x}, 0x{row[1]:08x}, {length}, {shift}, 0x{shares[0]:08x}, "
                   f"0x{shares[1]:08x}}},")
    out.append("};\n")
    out.append("""// The way back.

// Floats and gradients for float32_square_back(), and what comes back.
struct float32_backed {
    uint32_t value;
    uint32_t gradient;
    uint32_t back;
};

static const struct float32_backed float32_backed[] = {""")
    for a, gradient in BACKED:
        out.append(f"    {{0x{a:08x}, 0x{gradient:08x}, 0x{square_back(a, gradient):08x}}},")
    out.append("};\n")

    out.append(f"""// What comes back through the square for floats of the exponent fields
// 1, 64, 127, 190 and 254 and gradients of the fields 1, 63, 127, 191 and
// 254, with the six mantissas of the sums for each and all four pairs of
// signs: in that order of the loops, with the sign of the float in the
// lowest bit of the pair, hashed as the sums are.
static const char float32_swept_backs[] =
    "{digest(swept_backs())}";

// Drawn floats as above, twice `count`: what comes back to the first half
// through the square, with the second half as the gradients.
struct float32_drawn_back {{
    uint8_t number;
    size_t count;
    unsigned low;
    unsigned span;
    unsigned zeros;
    const char *backs;
}};

static const struct float32_drawn_back float32_drawn_back[] = {{""")
    for number, count, low, span, zeros in DRAWN:
        floats = drawn_floats(number, 2 * count, low, span, zeros)
        backs = [square_back(a, b) for a, b in zip(floats[:count], floats[count:])]
        out.append(f'    {{{number}, {count}, {low}, {span}, {zeros}, "{digest(backs)}"}},')
    out.append("};\n")

    out.append("""// Vectors for float32_norm_back(). The floats are drawn under `number`
// and the gradients under the number after it. With `normed` set the
// floats are divided by float32_norm(), which gives the scales as well;
// else the floats are passed as they are, with scales that are drawn under
// the second number after `number` like floats of the fields 120 to 129.
struct float32_normed_back {
    uint8_t number;
    size_t rows;
    size_t length;
    unsigned low;
    unsigned span;
    unsigned zeros;
    unsigned gradients_low;
    unsigned gradients_span;
    unsigned gradients_zeros;
    bool normed;
    const char *back;
};

static const struct float32_normed_back float32_normed_back[] = {""")
    for number, rows, length, low, span, zeros, g_low, g_span, g_zeros, normed in NORMED_BACK:
        back = []
        floats = rows_of(drawn_floats(number, rows * length, low, span, zeros), length)
        gradients = rows_of(drawn_floats(number + 1, rows * length, g_low, g_span, g_zeros),
                            length)
        scales = drawn_floats(number + 2, rows, 120, 10, 0)
        for r, row in enumerate(floats):
            scale = scales[r]
            if normed:
                row, scale = norm(row)
            one = norm_back(row, scale, gradients[r])
            check_norm_back(row, scale, gradients[r], one)
            back += one
        out.append(f"    {{{number}, {rows}, {length}, {low}, {span}, {zeros}, {g_low}, {g_span}, "
                   f"{g_zeros}, {str(bool(normed)).lower()},")
        out.append(f'     "{digest(back)}"}},')
    out.append("};\n")

    out.append("""// Rows for float32_softmax_back(). The scores are drawn under `number`
// and the gradients under the number after it. With `shared` set the
// scores go through float32_softmax() with the same power and the same
// `causal`; else they are passed as the shares themselves.
struct float32_shared_back {
    uint8_t number;
    size_t rows;
    size_t length;
    int power;
    bool causal;
    unsigned low;
    unsigned span;
    unsigned zeros;
    unsigned gradients_low;
    unsigned gradients_span;
    unsigned gradients_zeros;
    bool shared;
    const char *back;
};

static const struct float32_shared_back float32_shared_back[] = {""")
    for (number, rows, length, shift, causal, low, span, zeros, g_low, g_span, g_zeros,
         shared) in SHARED_BACK:
        back = []
        floats = rows_of(drawn_floats(number, rows * length, low, span, zeros), length)
        gradients = rows_of(drawn_floats(number + 1, rows * length, g_low, g_span, g_zeros),
                            length)
        for r, row in enumerate(floats):
            taken = r % length + 1 if causal else length
            if shared:
                row = softmax(row, shift, taken)
            one = softmax_back(row, gradients[r], shift, taken)
            check_softmax_back(row, gradients[r], shift, taken, one)
            back += one
        out.append(f"    {{{number}, {rows}, {length}, {shift}, {str(bool(causal)).lower()}, "
                   f"{low}, {span}, {zeros}, {g_low}, {g_span}, {g_zeros}, "
                   f"{str(bool(shared)).lower()},")
        out.append(f'     "{digest(back)}"}},')
    out.append("};\n")

    out.append("""// Rows of `length` floats and gradients for both functions: the first
// float is one and its gradient 0x40490fdb, every other float is `others`
// with the gradient `gradients`. What float32_norm_back() writes for the
// first and for the others with the scale one, and what
// float32_softmax_back() writes for them with the power of two nothing.
struct float32_under {
    uint32_t others;
    uint32_t gradients;
    size_t length;
    uint32_t normed;
    uint32_t normed_others;
    uint32_t shared;
    uint32_t shared_others;
};

static const struct float32_under float32_under[] = {""")
    for down, small, sign, length in UNDER:
        y = [ONE_FLOAT] + [(127 - down) << 23 | small] * (length - 1)
        g = [0x40490FDB] + [0x3F9E3779 | sign << 31] * (length - 1)
        normed = norm_back(y, ONE_FLOAT, g)
        shared = softmax_back(y, g, 0, length)
        assert normed[1:] == normed[1:2] * (length - 1)
        assert shared[1:] == shared[1:2] * (length - 1)
        out.append(f"    {{0x{y[1]:08x}, 0x{g[1]:08x}, {length}, 0x{normed[0]:08x}, "
                   f"0x{normed[1]:08x}, 0x{shared[0]:08x}, 0x{shared[1]:08x}}},")
    out.append("};\n")

    out.append("""// Vectors for the way back of the norm that are made for what the sum of
// their products is: `length` - 3 pairs of the float `normed` with the
// gradient `gradient`, then three pairs of their own, each a float and its
// gradient. `back` is the digest of what float32_norm_back() writes for
// such a vector with the scale one.
struct float32_along {
    size_t length;
    uint32_t normed;
    uint32_t gradient;
    uint32_t others[3][2];
    const char *back;
};

static const struct float32_along float32_along[] = {""")
    for length, pairs in ALONG:
        assert len(pairs) == length and pairs[:length - 3] == pairs[:1] * (length - 3)
        back = norm_back([y for y, g in pairs], ONE_FLOAT, [g for y, g in pairs])
        others = ", ".join(f"{{0x{y:08x}, 0x{g:08x}}}" for y, g in pairs[length - 3:])
        out.append(f"    {{{length}, 0x{pairs[0][0]:08x}, 0x{pairs[0][1]:08x},")
        out.append(f"     {{{others}}},")
        out.append(f'     "{digest(back)}"}},')
    out.append("};\n")

    out.append("""// The sums of the products of two rows of `length` drawn floats, the
// first under `number` and the second under the number after it, as the
// parts of float32.c have them: a whole number, and the exponent field of
// its unit.
struct float32_model_total {
    uint8_t number;
    size_t length;
    unsigned low;
    unsigned span;
    unsigned zeros;
    unsigned other_low;
    unsigned other_span;
    unsigned other_zeros;
    int64_t sum;
    int field;
};

static const struct float32_model_total float32_model_totals[] = {""")
    for number, length, low, span, zeros, o_low, o_span, o_zeros in TOTALS:
        a = drawn_floats(number, length, low, span, zeros)
        b = drawn_floats(number + 1, length, o_low, o_span, o_zeros)
        total, top = products(a, b)
        if any(x[1] and y[1] for x, y in zip(map(parts, a), map(parts, b))):
            check_products(a, b)
        out.append(f"    {{{number}, {length}, {low}, {span}, {zeros}, {o_low}, {o_span}, "
                   f"{o_zeros}, INT64_C({total}), {top - 140}}},")
    out.append("};\n")

    out.append("""// The float nearest to a whole number over a count, in a unit that is
// given by its exponent field.
struct float32_model_mean {
    int64_t sum;
    size_t count;
    int field;
    uint32_t mean;
};

static const struct float32_model_mean float32_model_means[] = {""")
    for total, count, exponent in MEANS:
        mean = made(Fraction(total, count) * power(exponent))
        out.append(f"    {{INT64_C({total}), {count}, {exponent + 150}, 0x{mean:08x}}},")
    out.append("};\n")

    out.append("""// The step.

// One weight with its two means and its gradient, the four numbers of a
// step, and what float32_adam() leaves of the first three.
struct float32_step {
    uint32_t weight;
    uint32_t first;
    uint32_t second;
    uint32_t gradient;
    uint32_t rate;
    uint32_t first_part;
    uint32_t second_part;
    uint32_t floor;
    uint32_t weight_after;
    uint32_t first_after;
    uint32_t second_after;
};

static const struct float32_step float32_steps[] = {""")
    for row in STEPS:
        after = adam(*row)
        out.append("    {" + ", ".join(f"0x{bits:08x}" for bits in row) + ",")
        out.append("     " + ", ".join(f"0x{bits:08x}" for bits in after) + "},")
    out.append("};\n")

    out.append("""// Drawn steps. Four times `count` floats are drawn under `number` as
// above, with every exponent field and no zeros made: the weights, their
// first means, their second means and the gradients, one array after
// another. Then the field of a float is `low` plus what it was modulo
// `span`, with the two numbers of its array. With `plain` set the second
// means lose their signs. `after` is the digest of what float32_adam()
// leaves: the weights, the first means, the second means.
struct float32_stepped {
    uint8_t number;
    size_t count;
    unsigned low[4];
    unsigned span[4];
    bool plain;
    uint32_t rate;
    uint32_t first_part;
    uint32_t second_part;
    uint32_t floor;
    const char *after;
};

static const struct float32_stepped float32_stepped[] = {""")
    for row in STEPPED:
        number, count, weights, firsts, seconds, gradients, plain, *step = row
        lows = ", ".join(str(low) for low, _ in (weights, firsts, seconds, gradients))
        spans = ", ".join(str(span) for _, span in (weights, firsts, seconds, gradients))
        out.append(f"    {{{number}, {count}, {{{lows}}}, {{{spans}}}, "
                   f"{'true' if plain else 'false'},")
        out.append("     " + ", ".join(f"0x{bits:08x}" for bits in step) + ",")
        out.append(f'     "{digest(stepped(*row))}"}},')
    out.append("};\n")

    out.append("""// The floats nearest to the square roots of floats, and to the quotients
// of two, for the parts of float32.c.
struct float32_model_root {
    uint32_t value;
    uint32_t root;
};

static const struct float32_model_root float32_model_roots[] = {""")
    for bits in ROOTS:
        out.append(f"    {{0x{bits:08x}, 0x{root_of(bits):08x}}},")
    out.append("};\n")
    out.append("""struct float32_model_quotient {
    uint32_t a;
    uint32_t b;
    uint32_t quotient;
};

static const struct float32_model_quotient float32_model_quotients[] = {""")
    for a, b in QUOTIENTS:
        out.append(f"    {{0x{a:08x}, 0x{b:08x}, 0x{made(value(a) / value(b)):08x}}},")
    out.append("};\n")
    out.append("#endif")
    print("\n".join(out))


if __name__ == "__main__":
    main()
