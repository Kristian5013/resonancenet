#!/usr/bin/env python3
# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""Writes nvfp4_vectors.h, the known answers of the tests of nvfp4.

The answers are from a model that shares nothing with the code under test.
The code compares bits and shifts integers; the model follows the words of
nvfp4.h with exact fractions: a float is the rational number that Python
reads from its four bytes, the nearest scale and the nearest element are
found by trying every one of them, a sum is the sum of the values, and the
float nearest to a sum is found by dividing it by the distance between two
floats.

Usage: nvfp4_vectors.py > nvfp4_vectors.h
"""

import os
import struct
import sys
from fractions import Fraction
from functools import cache
from hashlib import shake_256

# The key stream of ChaCha20 from the model of its own tests, which checks
# itself against the vectors of RFC 8439. Importing it is not to leave its
# compiled form in the tree.
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from crypto.chachapoly_vectors import chacha20_block  # noqa: E402

BLOCK = 16
GROUP = 64
LENGTH_MAX = 1 << 19
EXPONENT_MIN = -48
EXPONENT_MAX = 40
SCALE_MAX = 0x7E

# The magnitudes of an element, by the three bits below its sign.
ELEMENTS = [Fraction(n, 2) for n in (0, 1, 2, 3, 4, 6, 8, 12)]

# What stands for a float that is not finite: more than any float.
BEYOND = Fraction(2) ** 200


def power(exponent):
    return Fraction(2) ** exponent


def scale_value(byte):
    exponent, mantissa = byte >> 3, byte & 7
    if exponent == 0:
        return mantissa * power(-9)
    return (8 + mantissa) * power(exponent - 10)


def scale_exponent(byte):
    """The exponent that the rule of a group compares."""
    return max(byte >> 3, 1)


def element_value(code):
    return -ELEMENTS[code & 7] if code & 8 else ELEMENTS[code & 7]


def float_value(bits):
    """The number that a float of the given bits is."""
    value = struct.unpack("<f", struct.pack("<I", bits))[0]
    if value != value or value in (float("inf"), float("-inf")):
        return -BEYOND if bits >> 31 else BEYOND
    return Fraction(value)


def float_bits(value):
    """The bits of the float nearest to a number that no float is far from."""
    if value == 0:
        return 0
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if power(exponent) > magnitude:
        exponent -= 1
    assert power(exponent) <= magnitude < power(exponent + 1)
    # Between 2^exponent and the next power of two, floats are this far apart.
    step = power(exponent - 23)
    count, rest = divmod(magnitude, step)
    if 2 * rest > step or (2 * rest == step and count % 2 == 1):
        count += 1
    if count == 1 << 24:
        count, exponent = 1 << 23, exponent + 1
    assert -126 <= exponent <= 127
    return (value < 0) << 31 | (exponent + 127) << 23 | (count - (1 << 23))


def float_below(value):
    """The bits of the largest float that is at most a number, which is not
    below zero."""
    bits = float_bits(value)
    return bits - 1 if float_value(bits) > value else bits


def nearest(target, values):
    """The index of the value nearest to the target, the even one of two."""
    return min(range(len(values)), key=lambda i: (abs(values[i] - target), i % 2))


SCALES = [scale_value(byte) for byte in range(SCALE_MAX + 1)]


class Matrix:
    def __init__(self, rows, length, exponent, scales, elements):
        assert length % GROUP == 0 and length <= LENGTH_MAX
        assert len(scales) == rows * length // BLOCK and len(elements) == rows * length // 2
        self.rows, self.length, self.exponent = rows, length, exponent
        self.scales, self.elements = bytes(scales), bytes(elements)

    def code(self, i):
        return self.elements[i // 2] >> 4 * (i % 2) & 15

    def values(self):
        """The value of every element. There are few different ones, so each
        is computed once."""
        known = {}
        result = []
        for i in range(self.rows * self.length):
            key = (self.code(i), self.scales[i // BLOCK])
            if key not in known:
                known[key] = element_value(key[0]) * scale_value(key[1]) * power(self.exponent)
            result.append(known[key])
        return result

    def valid(self):
        if not EXPONENT_MIN <= self.exponent <= EXPONENT_MAX:
            return False
        if max(self.scales, default=0) > SCALE_MAX:
            return False
        return all(together(self.scales[at:at + GROUP // BLOCK])
                   for at in range(0, len(self.scales), GROUP // BLOCK))

    def scale(self, row, block):
        return self.scales[row * (self.length // BLOCK) + block]

    def transposable(self):
        """What nvfp4_transposable is to return."""
        if not self.valid() or self.rows % GROUP != 0 or self.rows > LENGTH_MAX:
            return False
        blocks = self.length // BLOCK
        for row in range(self.rows):
            first = row - row % BLOCK
            if any(self.scale(row, block) != self.scale(first, block) for block in range(blocks)):
                return False
        return all(together([self.scale(row + BLOCK * part, block)
                             for part in range(GROUP // BLOCK)])
                   for row in range(0, self.rows, GROUP) for block in range(blocks))

    def transposed(self):
        """The matrix that nvfp4_transpose is to write: the element i of
        vector j as the element j of vector i, under the scale that it has."""
        assert self.transposable()
        codes = [self.code(j * self.length + i) for i in range(self.length)
                 for j in range(self.rows)]
        scales = [self.scale(BLOCK * block, i // BLOCK) for i in range(self.length)
                  for block in range(self.rows // BLOCK)]
        result = Matrix(self.length, self.rows, self.exponent, scales, packed(codes))
        # The same values, which is what the words promise.
        mine, theirs = self.values(), result.values()
        assert all(theirs[i * self.rows + j] == mine[j * self.length + i]
                   for i in range(self.length) for j in range(self.rows))
        return result


def together(scales):
    """Whether scales lie as close together as those of a group."""
    exponents = [scale_exponent(byte) for byte in scales if byte != 0]
    return not exponents or max(exponents) - min(exponents) <= 1


def gathered(scales):
    """Scales brought together: one too far below the largest is raised to
    the smallest that is not."""
    highest = max((scale_exponent(byte) for byte in scales if byte != 0), default=1)
    return [(highest - 1) << 3 if byte != 0 and scale_exponent(byte) < highest - 1 else byte
            for byte in scales]


def packed(codes):
    return [codes[i] | codes[i + 1] << 4 for i in range(0, len(codes), 2)]


def exponent_of(numbers):
    """The exponent of a matrix of the given numbers."""
    largest = max((abs(number) for number in numbers), default=Fraction(0))
    return next((e for e in range(EXPONENT_MIN, EXPONENT_MAX)
                 if 6 * 448 * power(e) >= largest), EXPONENT_MAX)


def signed(code, bits):
    return code | 8 if code != 0 and bits >> 31 else code


def quantize(floats, rows, length):
    """The matrix that nvfp4_quantize is to write for floats given by their bits."""
    assert len(floats) == rows * length
    numbers = [float_value(bits) for bits in floats]
    exponent = exponent_of(numbers)
    scales, codes = [], []
    for at in range(0, len(numbers), GROUP):
        group = []
        for block in range(at, at + GROUP, BLOCK):
            sixth = max(abs(number) for number in numbers[block:block + BLOCK]) / 6
            group.append(nearest(sixth / power(exponent), SCALES))
        group = gathered(group)
        scales += group
        for i in range(at, at + GROUP):
            unit = SCALES[group[(i - at) // BLOCK]] * power(exponent)
            code = nearest(abs(numbers[i]) / unit, ELEMENTS) if unit != 0 else 0
            codes.append(signed(code, floats[i]))
    matrix = Matrix(rows, length, exponent, scales, packed(codes))
    assert matrix.valid()
    return matrix


@cache
def drawn_r(key, number, row, length):
    """The numbers r of the elements of a vector for nvfp4_quantize_random."""
    nonce = number.to_bytes(8, "little") + row.to_bytes(4, "little")
    data = b"".join(chacha20_block(key, block, nonce) for block in range(length // 16))
    return [int.from_bytes(data[4 * i:4 * i + 4], "little") >> 8 for i in range(length)]


def quantize_random(floats, rows, length, key, number):
    """The matrix that nvfp4_quantize_random is to write."""
    assert len(floats) == rows * length and rows <= 1 << 32
    numbers = [float_value(bits) for bits in floats]
    exponent = exponent_of(numbers)
    scales, codes = [], []
    for row in range(rows):
        r = drawn_r(key, number, row, length)
        for at in range(0, length, GROUP):
            first = row * length + at
            group = []
            for block in range(first, first + GROUP, BLOCK):
                sixth = max(abs(x) for x in numbers[block:block + BLOCK]) / 6 / power(exponent)
                group.append(next((byte for byte in range(SCALE_MAX + 1)
                                   if SCALES[byte] >= sixth), SCALE_MAX))
            group = gathered(group)
            scales += group
            for i in range(GROUP):
                unit = SCALES[group[i // BLOCK]] * power(exponent)
                code = 0
                if unit != 0:
                    magnitude = abs(numbers[first + i]) / unit
                    if magnitude >= 6:
                        code = 7
                    else:
                        low = max(c for c in range(8) if ELEMENTS[c] <= magnitude)
                        way = (magnitude - ELEMENTS[low]) / (ELEMENTS[low + 1] - ELEMENTS[low])
                        code = low + 1 if Fraction(r[at + i], 1 << 24) < way else low
                codes.append(signed(code, floats[first + i]))
    matrix = Matrix(rows, length, exponent, scales, packed(codes))
    assert matrix.valid()
    return matrix


def quantize_transposable(floats, rows, length):
    """The matrix that nvfp4_quantize_transposable is to write."""
    assert len(floats) == rows * length and rows % GROUP == 0 and rows <= LENGTH_MAX
    numbers = [float_value(bits) for bits in floats]
    exponent = exponent_of(numbers)
    scales = [0] * (rows * length // BLOCK)
    codes = [0] * (rows * length)
    for row in range(0, rows, GROUP):
        for at in range(0, length, GROUP):
            sixteen = []
            for first in range(row, row + GROUP, BLOCK):
                for block in range(at, at + GROUP, BLOCK):
                    sixth = max(abs(numbers[i * length + j]) for i in range(first, first + BLOCK)
                                for j in range(block, block + BLOCK)) / 6
                    sixteen.append(nearest(sixth / power(exponent), SCALES))
            sixteen = gathered(sixteen)
            for i in range(row, row + GROUP):
                for j in range(at, at + GROUP):
                    byte = sixteen[GROUP // BLOCK * ((i - row) // BLOCK) + (j - at) // BLOCK]
                    unit = SCALES[byte] * power(exponent)
                    here = i * length + j
                    code = nearest(abs(numbers[here]) / unit, ELEMENTS) if unit != 0 else 0
                    scales[i * (length // BLOCK) + j // BLOCK] = byte
                    codes[here] = signed(code, floats[here])
    matrix = Matrix(rows, length, exponent, scales, packed(codes))
    assert matrix.transposable()
    return matrix


def sums(a, b):
    """The exact sums of a product, in the unit that nvfp4_sums counts in."""
    assert a.valid() and b.valid() and a.length == b.length
    unit = power(a.exponent + b.exponent - 20)
    left, right = a.values(), b.values()
    result = []
    for i in range(a.rows):
        x = left[i * a.length:(i + 1) * a.length]
        for j in range(b.rows):
            y = right[j * b.length:(j + 1) * b.length]
            total = sum(p * q for p, q in zip(x, y)) / unit
            assert total.denominator == 1 and abs(total) < 1 << 62
            result.append(int(total))
    return result


def rounded(total, exponent):
    return float_bits(total * power(exponent))


# What the tests and this script both make their inputs from.

def stream(label, number, count):
    return shake_256(label + bytes([number])).digest(count)


def drawn_floats(number, count, low, span, zeros):
    """Floats of case `number`: any sign and mantissa, the exponent field one
    of `span` from `low` on, and a zero where a byte is below `zeros`."""
    data = stream(b"ResonanceNet nvfp4 test floats", number, 5 * count)
    floats = []
    for i in range(count):
        r = int.from_bytes(data[5 * i:5 * i + 4], "little")
        bits = r & 0x807FFFFF | (low + (r >> 23 & 0xFF) % span) << 23
        floats.append(bits & 0x80000000 if data[5 * i + 4] < zeros else bits)
    return floats


def drawn_matrix(number, rows, length):
    """A valid matrix of case `number` with any elements. The scales of a
    group have one of two exponents next to each other, or are zero; under
    the lowest exponent some have the exponent bits zero."""
    groups = rows * length // GROUP
    data = stream(b"ResonanceNet nvfp4 test matrix", number, 1 + 5 * groups + rows * length // 2)
    exponent = EXPONENT_MIN + data[0] % (EXPONENT_MAX - EXPONENT_MIN + 1)
    scales = []
    for group in range(groups):
        base = 1 + data[1 + 5 * group] % 14
        for byte in data[2 + 5 * group:6 + 5 * group]:
            if byte < 16:
                scale = 0
            elif base == 1 and byte < 48:
                scale = byte & 7
            else:
                scale = min(base + (byte >> 7) << 3 | byte & 7, SCALE_MAX)
            scales.append(scale)
    matrix = Matrix(rows, length, exponent, scales, data[1 + 5 * groups:])
    assert matrix.valid()
    return matrix


def largest_matrix(rows, length, code, scales):
    """Every element the given one, the scales those given, over and over,
    and the exponent the largest."""
    count = rows * length // BLOCK
    assert count % len(scales) == 0
    return Matrix(rows, length, EXPONENT_MAX, scales * (count // len(scales)),
                  [code | code << 4] * (rows * length // 2))


# The cases.

def bits_of(number):
    """The bits of a number that is a float."""
    bits = float_bits(Fraction(number))
    assert float_value(bits) == number
    return bits


def made_cases():
    """Floats placed by hand on the lines that the rounding draws."""
    cases = []
    top = 6 * 448

    # The elements. The first block holds the largest value of the format
    # at the exponent zero, so its scale is 448 and nothing is rounded, and
    # then every middle between two elements, each with either sign.
    def on_middles(scale):
        return [sign * quarter * scale / 4 for quarter in (1, 3, 5, 7, 10, 14, 20)
                for sign in (1, -1)]

    group = [Fraction(top), Fraction(0)] + on_middles(448)
    # A block of the exponent below, at its middles too.
    group += [Fraction(6 * 128), Fraction(0)] + on_middles(128)
    # A block that is five exponents below and is raised to the scale 128:
    # a quarter of that scale is the middle between 0 and the first element.
    group += [Fraction(48), Fraction(-48), Fraction(32), Fraction(-32), Fraction(16),
              Fraction(33), Fraction(-31)] + [Fraction(0)] * 9
    # A block of zeros of either sign.
    zero_block = [0x00000000, 0x80000000] * 8
    cases.append(("the middles between elements, and a scale that is raised", 1, 64,
                  [bits_of(x) for x in group] + zero_block))

    # The scales. Each block has one value that is not zero, six times the
    # middle between two scales that follow each other; the second group
    # holds the largest value, which sets the exponent of the matrix to
    # zero.
    def on_scale_middle(byte):
        return 6 * (SCALES[byte] + SCALES[byte + 1]) / 2

    floats = []
    for bytes_of_group in ((0x70, 0x71, 0x77, 0x7D), (0x68, 0x6F, 0x6A, 0x6B),
                           (0x00, 0x01, 0x06, 0x07), (0x08, 0x0F, 0x10, 0x17)):
        for byte in bytes_of_group:
            floats += [bits_of(on_scale_middle(byte))] + [0] * 15
    floats += [bits_of(top)] + [0] * 63
    cases.append(("the middles between scales", 1, 320, floats))

    # Above the largest exponent: values that the format does not reach,
    # among them what is not a number, and the largest that it does.
    beyond = [0x7F800000, 0xFF800000, 0x7FC00000, 0xFFFFFFFF, 0x7F7FFFFF, 0xFF7FFFFF,
              bits_of(top * power(EXPONENT_MAX)), bits_of(-top * power(EXPONENT_MAX)),
              bits_of(top * power(EXPONENT_MAX + 1)), bits_of(3 * power(EXPONENT_MAX))]
    cases.append(("beyond the largest exponent", 1, 64, beyond + [0] * 54))

    # Right above the largest scale, a block for each: six times the scale
    # itself; the middle between it and the scale that would follow it,
    # were there one, and the float above that middle; that next scale, the
    # middle after it, and the first scale of an exponent more; and what is
    # far beyond. All of them get the largest scale.
    floats = []
    for sixth in (448, 464, 480, 496, 512, 3 * 448):
        floats += [bits_of(6 * sixth * power(EXPONENT_MAX))] + [0] * (BLOCK - 1)
    floats[2 * BLOCK:2 * BLOCK] = [floats[BLOCK] + 1] + [0] * (BLOCK - 1)
    floats += [0x7F7FFFFF] + [0] * (BLOCK - 1)
    cases.append(("right above the largest scale", 1, 128, floats))

    # Below the smallest: the least element that there is, 2^-58, with
    # twelve of it to make its scale the least one; the middle between it
    # and zero, floats next to that middle, and floats too small to count.
    least = power(EXPONENT_MIN - 10)
    small = [bits_of(12 * least), bits_of(least), bits_of(-least), bits_of(least / 2),
             bits_of(-least / 2), bits_of(least / 2) + 1, bits_of(least / 2) - 1,
             bits_of(least * 3 / 2), bits_of(least * 3), 0x00000001, 0x807FFFFF, 0x00800000]
    cases.append(("below the smallest exponent", 1, 64, small + [0] * 52))
    # A block that suits the scale of the byte 4 next to one of the largest
    # scale: it is raised, and its values vanish.
    faint = 6 * SCALES[4] * power(EXPONENT_MIN)
    cases.append(("a block that is too small beside one that is not", 1, 64,
                  [bits_of(faint)] * 16 + [bits_of(top * power(EXPONENT_MIN))] * 16 + [0] * 32))

    cases.append(("zeros", 2, 64, [0x00000000, 0x80000000] * 64))
    return cases


# Floats on every line that the rounding draws, in matrices of every
# exponent.
SWEPT = range(EXPONENT_MIN, EXPONENT_MAX + 1)

# The middles between the elements, in quarters of the scale.
QUARTERS = (1, 3, 5, 7, 10, 14, 20)


def pin(exponent):
    """A group that makes `exponent` the exponent of its matrix: the largest
    value of the format at that exponent, and zeros."""
    return [bits_of(6 * 448 * power(exponent))] + [0] * (GROUP - 1)


def swept_scales(exponent):
    """A group for every two scales that follow each other. Each of its first
    three blocks has one float that is not zero: six times the middle
    between the two scales, the float below it in the first block and the
    float above it in the third."""
    floats = pin(exponent)
    for byte in range(SCALE_MAX):
        middle = bits_of(3 * (SCALES[byte] + SCALES[byte + 1]) * power(exponent))
        for near in (-1, 0, 1):
            floats += [middle + near] + [0] * (BLOCK - 1)
        floats += [0] * BLOCK
    return floats


def swept_elements(exponent):
    """A group for every scale that is not zero. Each of its blocks begins
    with six times the scale, which gives it that scale. The other sixty
    floats of the group, in their order: for every middle between two
    elements the float below it, the middle and the float above it, each
    with the sign clear and then set; and zeros."""
    floats = pin(exponent)
    for byte in range(1, SCALE_MAX + 1):
        unit = SCALES[byte] * power(exponent)
        others = [sign | bits_of(quarter * unit / 4) + near
                  for quarter in QUARTERS for near in (-1, 0, 1) for sign in (0, 1 << 31)]
        others += [0] * (GROUP - GROUP // BLOCK - len(others))
        for block in range(GROUP // BLOCK):
            floats += [bits_of(6 * unit)]
            floats += others[(BLOCK - 1) * block:(BLOCK - 1) * (block + 1)]
    return floats


def swept_groups(exponent):
    """A group for every exponent of a scale from 2 on and every scale below
    the scales of that exponent, numbered from zero in that order. Block
    n % 4 of group n begins with six times the scale of that exponent whose
    mantissa is 5, and that is all it holds. Block (n + 1 + n // 4 % 3) % 4
    holds k sixteenths of six times the lower scale at its place k % 16,
    for k from 1 to 16, negative where k is odd."""
    floats = pin(exponent)
    number = 0
    for high in range(2, 16):
        for byte in range(1, high << 3):
            first = number % 4
            second = (first + 1 + number // 4 % 3) % 4
            blocks = [[0] * BLOCK for _ in range(GROUP // BLOCK)]
            blocks[first][0] = bits_of(6 * SCALES[high << 3 | 5] * power(exponent))
            for k in range(1, BLOCK + 1):
                bits = bits_of(6 * SCALES[byte] * power(exponent) * k / 16)
                blocks[second][k % BLOCK] = (k % 2) << 31 | bits
            floats += [bits for block in blocks for bits in block]
            number += 1
    return floats


SWEEPS = [swept_scales, swept_elements, swept_groups]

# The exponents around which the exponent of a matrix is tried: all that a
# matrix has, and three beyond them on either side.
EXPONENTS = range(EXPONENT_MIN - 3, EXPONENT_MAX + 4)


def swept_exponents():
    """The matrices of one group whose only float that is not zero is the
    largest value of the format at an exponent, the float below it or the
    float above it: for each, a byte with its exponent above the smallest,
    its scales and its elements."""
    data = b""
    for exponent in EXPONENTS:
        for near in (-1, 0, 1):
            matrix = quantize([bits_of(6 * 448 * power(exponent)) + near] + [0] * (GROUP - 1),
                              1, GROUP)
            data += bytes([matrix.exponent - EXPONENT_MIN]) + matrix.scales + matrix.elements
    return data


# Drawn floats: number, vectors, length, and the three parameters of
# drawn_floats. The exponent fields are those of floats near one, of floats
# spread over fifty powers of two, of floats near the smallest values of
# the format and near its largest, and of floats of every size.
DRAWN = [
    (1, 1, 64, 124, 4, 0),
    (2, 3, 128, 121, 8, 16),
    (3, 2, 256, 100, 50, 32),
    (4, 5, 192, 60, 16, 8),
    (5, 2, 192, 160, 24, 8),
    (6, 4, 128, 0, 255, 4),
    (7, 1, 4096, 110, 30, 100),
    (8, 2, 64, 0, 1, 128),
]

# Random rounding.

# The key of the cases that name no other, another one, and a number whose
# bytes all differ.
KEY = bytes(range(32))
KEYS = [KEY, bytes(255 - i for i in range(32))]
NUMBER = 0x0807060504030201

# The floats of a group that are not the first of a block.
OTHERS = GROUP - GROUP // BLOCK


def on_line(unit, low, r, side):
    """The bits of a float at the line that r draws between the values `low`
    and `low + 1` of an element, where `unit` is the scale times 2^exponent:
    the largest float that is not beyond the line, which is taken down, and
    with `side` the float above it."""
    line = unit * (ELEMENTS[low] + (ELEMENTS[low + 1] - ELEMENTS[low]) * Fraction(r, 1 << 24))
    return float_below(line) + side


def lined_group(unit, r, at):
    """A group that begins at place `at` of a vector whose numbers are r.
    Each of its four blocks begins with six times a scale, which is `unit`
    with the exponent of the matrix. Of the other sixty floats of the
    group, in their order, float k below 56 lies at the line of its place
    between the values k % 28 // 4 and the next: it is the largest float
    that is not beyond the line if k % 4 is below two and the float above
    that one if not, and its sign is set if k is odd. The last four are
    zeros."""
    others = []
    for k in range(OTHERS):
        place = at + BLOCK * (k // (BLOCK - 1)) + 1 + k % (BLOCK - 1)
        bits = on_line(unit, k % 28 // 4, r[place], k % 4 // 2) if k < 56 else 0
        others.append((k % 2) << 31 | bits if k < 56 else 0)
    floats = []
    for block in range(GROUP // BLOCK):
        floats += [bits_of(6 * unit)] + others[(BLOCK - 1) * block:(BLOCK - 1) * (block + 1)]
    return floats


def swept_random_scales(exponent):
    """A group for every scale that is not zero. Each of its first three
    blocks begins with a float and holds zeros after it: six times the scale
    is the float of the second block, the float below it that of the first
    and the float above it that of the third. Under the largest scale the
    third block holds zeros: the float above would be beyond the exponent of
    the matrix. The fourth block holds zeros."""
    floats = pin(exponent)
    for byte in range(1, SCALE_MAX + 1):
        line = bits_of(6 * SCALES[byte] * power(exponent))
        for near in (-1, 0, 1):
            above = near == 1 and byte == SCALE_MAX
            floats += [0 if above else line + near] + [0] * (BLOCK - 1)
        floats += [0] * BLOCK
    return floats


def swept_random_elements(exponent):
    """A group for every scale that is not zero, as lined_group() makes it
    with the numbers of the first vector under KEY and NUMBER."""
    r = drawn_r(KEY, NUMBER, 0, GROUP * (1 + SCALE_MAX))
    floats = pin(exponent)
    for byte in range(1, SCALE_MAX + 1):
        floats += lined_group(SCALES[byte] * power(exponent), r, len(floats))
    return floats


RANDOM_SWEEPS = [swept_random_scales, swept_random_elements]

# Numbers under which an element of the first vector draws the r that is
# named, under KEY, and the place of that element. They were searched for,
# and the model checks them.
R_ZERO = [(337050, 44), (939789, 48), (1063262, 58)]
R_ONE = (275490, 58)
R_MOST = (1070156, 0)


def beside(place, largest, bits):
    """A group of zeros but for one float at a place, and for the largest of
    the block of that place, which is its first float or its second."""
    floats = [0] * GROUP
    first = place - place % BLOCK
    floats[first + 1 if place == first else first] = bits_of(largest)
    floats[place] = bits
    return floats


def random_cases():
    """Floats placed by hand for nvfp4_quantize_random: name, key, number,
    vectors, length and floats."""
    cases = []
    top = 6 * 448

    # Under a scale whose half is a power of two, 128, so that many of the
    # lines are floats, and under the largest scale. Six times either scale
    # gives the matrix the exponent zero.
    r = drawn_r(KEY, NUMBER, 0, GROUP)
    cases.append(("the lines between the values, under a scale that is a power of two",
                  KEY, NUMBER, 1, GROUP, lined_group(Fraction(256), r, 0)))
    cases.append(("the lines between the values, under the largest scale",
                  KEY, NUMBER, 1, GROUP, lined_group(Fraction(448), r, 0)))

    # A block whose floats suit a scale five exponents below that of the
    # block before it: it is raised to the scale 128, half of which is 64,
    # the first value above zero. Its floats lie on the lines of their
    # places between zero and that value, which are floats, and right above
    # them. After it a block of zeros, and a block of one float that is far
    # below everything.
    floats = [bits_of(top)] + [0] * (BLOCK - 1)
    floats += [(k % 4 // 2) << 31 | on_line(Fraction(128), 0, r[BLOCK + k], k % 2)
               for k in range(BLOCK)]
    floats += [0] * BLOCK + [0] * 5 + [bits_of(power(-100))] + [0] * 10
    cases.append(("blocks that are raised", KEY, NUMBER, 1, GROUP, floats))

    # An r of zero is less than any way at all: whatever lies above a value
    # goes to the next one, and the least float that there is becomes half
    # of the largest scale. What is a value stays one, a zero among them.
    for number, place in R_ZERO:
        assert drawn_r(KEY, number, 0, GROUP)[place] == 0
    number, place = R_ZERO[0]
    cases.append(("r is zero: the least float goes up", KEY, number, 1, GROUP,
                  beside(place, top, 0x00000001)))
    cases.append(("r is zero: the float above a value goes up", KEY, number, 1, GROUP,
                  beside(place, top, bits_of(2 * 448) + 1)))
    number, place = R_ZERO[1]
    cases.append(("r is zero: a zero stays", KEY, number, 1, GROUP,
                  beside(place, top, 0x80000000)))
    number, place = R_ZERO[2]
    cases.append(("r is zero: a value stays", KEY, number, 1, GROUP,
                  beside(place, top, 1 << 31 | bits_of(2 * 448))))

    # An r of one: the line is the 2^24th part of the way, 2^-17 between
    # zero and 128. The float on it stays, the float above it goes up.
    number, place = R_ONE
    assert drawn_r(KEY, number, 0, GROUP)[place] == 1
    cases.append(("r is one: the float on the line stays", KEY, number, 1, GROUP,
                  beside(place, 6 * 256, bits_of(power(-17)))))
    cases.append(("r is one: the float above the line goes up", KEY, number, 1, GROUP,
                  beside(place, 6 * 256, bits_of(power(-17)) + 1)))

    # The largest r: no float below a value goes up to it. The float below
    # 128 is 1 - 2^-24 of the way to it, which is r / 2^24 and no more.
    number, place = R_MOST
    assert drawn_r(KEY, number, 0, GROUP)[place] == (1 << 24) - 1
    cases.append(("r is the largest: the float below a value stays below", KEY, number, 1,
                  GROUP, beside(place, 6 * 256, bits_of(128) - 1)))

    # The floats of nvfp4_quantize() at the limits of the format and beyond
    # them, and its zeros.
    for name, rows, length, floats in made_cases()[2:]:
        cases.append((name, KEY, NUMBER, rows, length, floats))
    return cases


# Drawn floats for random rounding: the number of the floats, vectors,
# length and the three parameters of drawn_floats, then the place of the key
# in KEYS and the number. Among them more vectors than a byte counts, a
# length that takes the key stream in pieces with a rest, and the longest
# vector, most of it zeros.
RANDOM_DRAWN = [
    (1, 1, 64, 124, 4, 0, 0, 0),
    (2, 3, 128, 121, 8, 16, 0, 1),
    (3, 2, 256, 100, 50, 32, 1, NUMBER),
    (4, 5, 192, 60, 16, 8, 0, (1 << 64) - 1),
    (5, 2, 192, 160, 24, 8, 1, 1 << 63),
    (6, 4, 128, 0, 255, 4, 0, NUMBER),
    (7, 1, 4096, 110, 30, 100, 1, 0x0102030405060708),
    (8, 2, 64, 0, 1, 128, 0, 2),
    (9, 300, 64, 118, 12, 8, 0, 3),
    (10, 3, 2112, 110, 40, 16, 1, 4),
    (11, 1, LENGTH_MAX, 100, 40, 250, 0, 5),
]


# Transposable matrices.

def placed(rows, length, places):
    """The floats of a matrix that is zero but at the given places: vector,
    element and bits of each."""
    floats = [0] * (rows * length)
    for row, column, bits in places:
        floats[row * length + column] = bits
    return floats


def placed_cases():
    """Floats placed by hand for nvfp4_quantize_transposable: name, vectors,
    length and the places that are not zero."""
    top = bits_of(6 * 448)
    cases = [("one float, which gives sixteen vectors a scale", 64, 64, [(21, 37, top)])]

    # The largest float of sixteen blocks below each other lies in one
    # vector, on the middle between two scales, and floats of other vectors
    # lie on the middles between the elements under the scale that it gets,
    # which is 128: the middle between the scales 128 and 144 goes to the
    # even byte. In another sixteen vectors the middle between 240 and 256.
    places = [(0, 0, top), (31, 79, bits_of(6 * 136)), (48, 127, bits_of(6 * 248))]
    places += [(16 + i, 64 + i, (i % 2) << 31 | bits_of(32 * quarter))
               for i, quarter in enumerate(QUARTERS)]
    cases.append(("middles, in other vectors than the largest float of the blocks", 64, 128,
                  places))

    # Floats that suit the scale 2.25. In the 64 vectors that hold the
    # largest scale they are raised to 128, of which 32 is the middle below
    # the first value; in the next 64 vectors nothing raises them.
    low = bits_of(Fraction(27, 2))
    cases.append(("blocks that are raised by the scales of other vectors", 128, 64,
                  [(0, 0, top), (50, 60, low), (51, 61, bits_of(32)), (52, 62, bits_of(33)),
                   (70, 5, low), (79, 15, 1 << 31 | bits_of(9))]))
    return cases


# Drawn floats for transposable matrices: number, vectors, length and the
# three parameters of drawn_floats.
TRANSPOSABLE_DRAWN = [
    (21, 64, 64, 124, 4, 0),
    (22, 64, 192, 121, 8, 16),
    (23, 128, 64, 100, 50, 32),
    (24, 192, 128, 60, 16, 8),
    (25, 64, 128, 0, 255, 4),
    (26, 128, 256, 160, 24, 8),
    (27, 64, 1024, 110, 30, 100),
]

# Drawn matrices: number, vectors, length.
MATRICES = [
    (1, 1, 64),
    (2, 1, 64),
    (3, 2, 128),
    (4, 3, 128),
    (5, 5, 576),
    (6, 4, 576),
    (7, 17, 64),
    (8, 18, 64),
    (9, 33, 1024),
    (10, 1, 1024),
    (11, 2, LENGTH_MAX),
    (12, 2, LENGTH_MAX),
]

# Products: two matrices by their places in MATRICES.
PRODUCTS = [(0, 1), (1, 1), (2, 3), (3, 2), (4, 5), (6, 7), (7, 6), (8, 9), (9, 8), (10, 11)]

# Products of matrices of one element: vectors of each, the length, the
# code of every element of each, and the scales of each, which are given
# for one group or for two and are those of every one or every two. First
# the largest sums that there are. Then scales of two exponents, as large
# as two in a group can be, in blocks that meet each other and in blocks
# that meet their like; blocks without a scale that meet blocks with one;
# and groups without a scale that meet groups with one.
TOP = [SCALE_MAX] * 4
LARGEST = [
    (1, 1, LENGTH_MAX, 7, 7, TOP, TOP),
    (1, 1, LENGTH_MAX, 7, 15, TOP, TOP),
    (17, 2, 64, 15, 15, TOP, TOP),
    (5, 3, 576, 7, 15, [0x77, 0x6F, 0x77, 0x77], [0x77, 0x77, 0x6F, 0x77]),
    (3, 6, 320, 15, 15, [0x6F, 0x77, 0x77, 0x77], [0x6F, 0x77, 0x77, 0x77]),
    (2, 5, 384, 7, 7, [0x00, 0x7E, 0x00, 0x76], [0x76, 0x00, 0x7E, 0x00]),
    (4, 4, 640, 15, 7, [0x00] * 4 + TOP, TOP + [0x00, 0x0F, 0x00, 0x01]),
    (1, 7, 128, 7, 15, [0x00] * 4 + [0x01, 0x00, 0x00, 0x0F], [0x7E, 0x00, 0x77, 0x00] + TOP),
]


def rounding_cases():
    """Sums and exponents for nvfp4_float: sums that fit a float, and sums
    that end on, right below and right above the middle between two floats,
    after an even and after an odd mantissa."""
    cases = [(0, 0), (0, -116), (1, 0), (-1, 0), (1, -116), (1, 60), (-180, -58), (180, 44),
             ((1 << 24) - 1, 0), (1 << 24, 0), ((1 << 24) + 1, 0), ((1 << 24) + 2, 0),
             ((1 << 24) + 3, 0), ((1 << 25) - 1, 0), ((1 << 25) + 2, 7), ((1 << 25) + 6, -7),
             ((1 << 62) - 1, 60), (-(1 << 62) + 1, -116), ((1 << 63) - 1, 60), (-(1 << 63), 60),
             (-(1 << 63), -116)]
    for top in (24, 25, 31, 32, 33, 47, 61, 62):
        dropped = top - 23
        half = 1 << (dropped - 1)
        for mantissa in ((1 << 23), (1 << 23) + 1, (1 << 24) - 2, (1 << 24) - 1,
                         0xAAAAAA, 0xD55555):
            for rest in sorted({0, 1, half - 1, half, half + 1, (1 << dropped) - 1}):
                if 0 <= rest < 1 << dropped:
                    total = mantissa << dropped | rest
                    cases.append((total, -top))
                    cases.append((-total, 60 - top))
    return [(total, exponent, rounded(total, exponent)) for total, exponent in cases]


# The header.

def digest(data):
    return shake_256(bytes(data)).hexdigest(32)


def words(values, size):
    return b"".join(value.to_bytes(size, "little", signed=value < 0) for value in values)


def hex_lines(data, indent):
    text = bytes(data).hex()
    return "\n".join(f'{indent}"{text[i:i + 64]}"' for i in range(0, len(text), 64))


def main():
    out = []
    out.append("""// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Known answers for nvfp4_tests.c, written by nvfp4_vectors.py from a
// model that follows the words of nvfp4.h in exact fractions. Do not
// edit; run the script again.

#ifndef TEST_NVFP4_VECTORS_H
#define TEST_NVFP4_VECTORS_H

#include <stddef.h>
#include <stdint.h>

// Floats that were placed by hand, by their bits, and the matrix that they
// are to become: its exponent, and its scales and its elements in hex.
struct nvfp4_made {
    const char *name;
    size_t rows;
    size_t length;
    const uint32_t *floats;
    int exponent;
    const char *scales;
    const char *elements;
};
""")
    made = made_cases()
    for index, (name, rows, length, floats) in enumerate(made):
        out.append(f"static const uint32_t nvfp4_made_floats_{index}[] = {{")
        for i in range(0, len(floats), 8):
            out.append("    " + " ".join(f"0x{bits:08x}," for bits in floats[i:i + 8]))
        out.append("};\n")
    out.append("static const struct nvfp4_made nvfp4_made[] = {")
    for index, (name, rows, length, floats) in enumerate(made):
        matrix = quantize(floats, rows, length)
        out.append(f'    {{"{name}", {rows}, {length}, nvfp4_made_floats_{index}, '
                   f"{matrix.exponent},")
        out.append(hex_lines(matrix.scales, "     ") + ",")
        out.append(hex_lines(matrix.elements, "     ") + "},")
    out.append("};\n")

    out.append("""// Floats that the test draws as the script did: 5 * rows * length bytes of
// SHAKE256 over "ResonanceNet nvfp4 test floats" and the byte `number`, five for
// each float. The first four are a number r, least byte first: the float has
// the sign and the mantissa of r and the exponent field low + (r >> 23 & 255)
// % span. Where the fifth is below `zeros` the float is a zero of that sign.
// The scales and the elements are given by their SHAKE256 of 32 bytes.
struct nvfp4_drawn {
    uint8_t number;
    size_t rows;
    size_t length;
    uint8_t low;
    uint8_t span;
    uint8_t zeros;
    int exponent;
    const char *scales;
    const char *elements;
};

static const struct nvfp4_drawn nvfp4_drawn[] = {""")
    for number, rows, length, low, span, zeros in DRAWN:
        matrix = quantize(drawn_floats(number, rows * length, low, span, zeros), rows, length)
        out.append(f"    {{{number}, {rows}, {length}, {low}, {span}, {zeros}, {matrix.exponent},")
        out.append(f'     "{digest(matrix.scales)}",')
        out.append(f'     "{digest(matrix.elements)}"}},')
    out.append("};\n")

    out.append("""// Floats on the lines that the rounding draws, in a matrix of one vector
// whose first group holds the largest value of the format at an exponent, 6
// * 448 * 2^exponent, and zeros, so that the matrix has that exponent. The
// groups after it are of one of three kinds:
//
// Between scales: a group for every two scales that follow each other, from
// the bytes 0 and 1 on. Its first three blocks each begin with a float and
// hold zeros after it: six times the middle between the two scales is the
// float of the second block, the float below it that of the first and the
// float above it that of the third. The fourth block holds zeros.
//
// Between elements: a group for every scale from the byte 1 on. Each of its
// four blocks begins with six times the scale. The other sixty floats of the
// group are, in their order: for each of the middles between two elements,
// which are 1, 3, 5, 7, 10, 14 and 20 quarters of the scale, the float below
// it, the middle and the float above it, each of the three with its sign
// clear and then with it set; and after them zeros.
//
// In groups: a group for every exponent e of a scale from 2 to 15 and every
// scale byte from 1 to 8 * e - 1, numbered from zero in that order. Block n
// % 4 of group n begins with six times the scale of the byte 8 * e + 5 and
// holds zeros after it. Block (n + 1 + n / 4 % 3) % 4 holds, at its place k
// % 16 for k from 1 to 16, k sixteenths of six times the scale of the lower
// byte, negative where k is odd. The other two blocks hold zeros.
//
// The scales and the elements of the three matrices are given by their
// SHAKE256 of 32 bytes. They are the same at every exponent that a matrix
// has, and the test makes the matrices at each.
struct nvfp4_swept {
    const char *scales;
    const char *elements;
};

static const struct nvfp4_swept nvfp4_swept[] = {""")
    for sweep in SWEEPS:
        digests = set()
        for exponent in SWEPT:
            floats = sweep(exponent)
            matrix = quantize(floats, 1, len(floats))
            assert matrix.exponent == exponent
            digests.add((digest(matrix.scales), digest(matrix.elements)))
        assert len(digests) == 1
        out.append('    {"%s",\n     "%s"},' % digests.pop())
    out.append("};\n")

    low, high = EXPONENTS[0], EXPONENTS[-1]
    out.append(f"""// The exponent of a matrix, at every exponent from {low} to {high}: three
// matrices of one group whose first float is the float below 6 * 448 *
// 2^exponent, that number, and the float above it, the other floats zeros.
// This is the SHAKE256 of 32 bytes of what they become, one after another:
// for each a byte with its exponent less NVFP4_EXPONENT_MIN, its scales and
// its elements.
static const char nvfp4_swept_exponents[] =
    "{digest(swept_exponents())}";
""")

    out.append("""// Random rounding. Floats that were placed by hand, by their bits, for
// nvfp4_quantize_random() under a key, which is given in hex, and a number,
// and the matrix that they are to become.
struct nvfp4_random_made {
    const char *name;
    const char *key;
    uint64_t number;
    size_t rows;
    size_t length;
    const uint32_t *floats;
    int exponent;
    const char *scales;
    const char *elements;
};
""")
    shared = {tuple(floats): index for index, (name, rows, length, floats) in enumerate(made)}
    lines = []
    for index, (name, key, number, rows, length, floats) in enumerate(random_cases()):
        array = f"nvfp4_random_floats_{index}"
        if tuple(floats) in shared:
            array = f"nvfp4_made_floats_{shared[tuple(floats)]}"
        else:
            out.append(f"static const uint32_t {array}[] = {{")
            for i in range(0, len(floats), 8):
                out.append("    " + " ".join(f"0x{bits:08x}," for bits in floats[i:i + 8]))
            out.append("};\n")
        matrix = quantize_random(floats, rows, length, key, number)
        lines.append(f'    {{"{name}",')
        lines.append(f'     "{key.hex()}",')
        lines.append(f"     UINT64_C({number}), {rows}, {length}, {array}, {matrix.exponent},")
        lines.append(hex_lines(matrix.scales, "     ") + ",")
        lines.append(hex_lines(matrix.elements, "     ") + "},")
    out.append("static const struct nvfp4_random_made nvfp4_random_made[] = {")
    out += lines
    out.append("};\n")

    out.append("""// Floats that the test draws as for nvfp4_drawn, from the byte `floats`, for
// nvfp4_quantize_random() under a key and a number.
struct nvfp4_random_drawn {
    uint8_t floats;
    size_t rows;
    size_t length;
    uint8_t low;
    uint8_t span;
    uint8_t zeros;
    const char *key;
    uint64_t number;
    int exponent;
    const char *scales;
    const char *elements;
};

static const struct nvfp4_random_drawn nvfp4_random_drawn[] = {""")
    for floats, rows, length, low, span, zeros, key, number in RANDOM_DRAWN:
        matrix = quantize_random(drawn_floats(floats, rows * length, low, span, zeros), rows,
                                 length, KEYS[key], number)
        out.append(f"    {{{floats}, {rows}, {length}, {low}, {span}, {zeros},")
        out.append(f'     "{KEYS[key].hex()}",')
        out.append(f"     UINT64_C({number}), {matrix.exponent},")
        out.append(f'     "{digest(matrix.scales)}",')
        out.append(f'     "{digest(matrix.elements)}"}},')
    out.append("};\n")

    out.append(f"""// Floats on the lines that random rounding draws, in a matrix of one vector
// whose first group holds the largest value of the format at an exponent and
// zeros, as above. The numbers r of its elements are those that nvfp4.h
// gives the first vector under the key of the bytes 0 to 31 and the number
// 0x{NUMBER:016x}. The groups after the first are of one of two kinds:
//
// At scales: a group for every scale from the byte 1 on. Each of its first
// three blocks begins with a float and holds zeros after it: six times the
// scale is the float of the second block, the float below it that of the
// first and the float above it that of the third. Under the largest scale
// the third block holds zeros: the float above would be beyond the exponent
// of the matrix. The fourth block holds zeros.
//
// At elements: a group for every scale from the byte 1 on. Each of its four
// blocks begins with six times the scale. Of the other sixty floats of the
// group, in their order, the last four are zeros, and float k of the first
// 56 lies at the line that the r of its place draws between two values that
// follow each other, the lower of them the value k % 28 / 4 of the eight:
// the line is the lower value and r / 2^24 of the way to the upper one. The
// float is the largest that is not beyond the line if k % 4 is below two,
// and the float above that one if not, and its sign is set if k is odd.
//
// The scales and the elements of the two matrices are given by their
// SHAKE256 of 32 bytes. They are the same at every exponent that a matrix
// has, and the test makes the matrices at each.
static const struct nvfp4_swept nvfp4_random_swept[] = {{""")
    for sweep in RANDOM_SWEEPS:
        digests = set()
        for exponent in SWEPT:
            floats = sweep(exponent)
            matrix = quantize_random(floats, 1, len(floats), KEY, NUMBER)
            assert matrix.exponent == exponent
            digests.add((digest(matrix.scales), digest(matrix.elements)))
        assert len(digests) == 1
        out.append('    {"%s",\n     "%s"},' % digests.pop())
    out.append("};\n")

    out.append("""// Transposable matrices. Floats that were placed by hand for
// nvfp4_quantize_transposable(): a matrix of zeros but for the floats at the
// given places, each a vector, an element of it and the bits. The scales
// and the elements that they are to become are given by their SHAKE256 of
// 32 bytes.
struct nvfp4_placed {
    size_t row;
    size_t column;
    uint32_t bits;
};

struct nvfp4_transposable_made {
    const char *name;
    size_t rows;
    size_t length;
    const struct nvfp4_placed *places;
    size_t count;
    int exponent;
    const char *scales;
    const char *elements;
};
""")
    lines = []
    for index, (name, rows, length, places) in enumerate(placed_cases()):
        out.append(f"static const struct nvfp4_placed nvfp4_placed_{index}[] = {{")
        for i in range(0, len(places), 4):
            out.append("    " + " ".join(f"{{{row}, {column}, 0x{bits:08x}}},"
                                         for row, column, bits in places[i:i + 4]))
        out.append("};\n")
        matrix = quantize_transposable(placed(rows, length, places), rows, length)
        lines.append(f'    {{"{name}",')
        lines.append(f"     {rows}, {length}, nvfp4_placed_{index}, {len(places)}, "
                     f"{matrix.exponent},")
        lines.append(f'     "{digest(matrix.scales)}",')
        lines.append(f'     "{digest(matrix.elements)}"}},')
    out.append("static const struct nvfp4_transposable_made nvfp4_transposable_made[] = {")
    out += lines
    out.append("};\n")

    out.append("""// Floats that the test draws as for nvfp4_drawn, for
// nvfp4_quantize_transposable(): what they become, and what nvfp4_transpose()
// makes of that, each by the SHAKE256 of 32 bytes of its scales and of its
// elements.
struct nvfp4_transposable_drawn {
    uint8_t number;
    size_t rows;
    size_t length;
    uint8_t low;
    uint8_t span;
    uint8_t zeros;
    int exponent;
    const char *scales;
    const char *elements;
    const char *transpose_scales;
    const char *transpose_elements;
};

static const struct nvfp4_transposable_drawn nvfp4_transposable_drawn[] = {""")
    for number, rows, length, low, span, zeros in TRANSPOSABLE_DRAWN:
        matrix = quantize_transposable(drawn_floats(number, rows * length, low, span, zeros),
                                       rows, length)
        transpose = matrix.transposed()
        out.append(f"    {{{number}, {rows}, {length}, {low}, {span}, {zeros}, {matrix.exponent},")
        for data in (matrix.scales, matrix.elements, transpose.scales, transpose.elements):
            end = "}," if data is transpose.elements else ","
            out.append(f'     "{digest(data)}"{end}')
    out.append("};\n")

    out.append("""// Matrices that the test draws as the script did, from SHAKE256 over
// "ResonanceNet nvfp4 test matrix" and the byte `number`. The first byte b gives
// the exponent, NVFP4_EXPONENT_MIN + b % 89. Five bytes follow for each
// group: the first, g, gives the base 1 + g % 14, and each of the other four
// the scale of a block. A byte c below 16 is the scale zero; one below 48 is
// the scale c & 7 if the base is 1; any other is the scale with the exponent
// base + (c >> 7) and the mantissa c & 7, and the largest scale where that
// would be the byte above it. The rest of the bytes are the elements.
// The values are given by the SHAKE256 of 32 bytes of their floats, each as
// four bytes with the least first.
struct nvfp4_matrix {
    uint8_t number;
    size_t rows;
    size_t length;
    int exponent;
    const char *values;
};

static const struct nvfp4_matrix nvfp4_matrices[] = {""")
    matrices = []
    for number, rows, length in MATRICES:
        matrix = drawn_matrix(number, rows, length)
        matrices.append(matrix)
        bits = {}
        values = [bits.setdefault(value, float_bits(value)) for value in matrix.values()]
        out.append(f"    {{{number}, {rows}, {length}, {matrix.exponent},")
        out.append(f'     "{digest(words(values, 4))}"}},')
    out.append("};\n")

    out.append("""// Products of two of those matrices, by their places in the array. The sums
// are given by the SHAKE256 of 32 bytes of the integers, each as eight bytes
// with the least first, and the product by that of its floats.
struct nvfp4_multiplied {
    size_t a;
    size_t b;
    const char *sums;
    const char *product;
};

static const struct nvfp4_multiplied nvfp4_multiplied[] = {""")
    for a, b in PRODUCTS:
        totals = sums(matrices[a], matrices[b])
        exponent = matrices[a].exponent + matrices[b].exponent - 20
        floats = [rounded(total, exponent) for total in totals]
        out.append(f"    {{{a}, {b},")
        out.append(f'     "{digest(words(totals, 8))}",')
        out.append(f'     "{digest(words(floats, 4))}"}},')
    out.append("};\n")

    out.append("""// Products of matrices in which every element has one code and the exponent
// is the largest. The scales are given in hex for one group or for two, and
// are those of every group or of every two. The sums are all the same, and
// so are the floats of the product.
struct nvfp4_largest {
    size_t a_rows;
    size_t b_rows;
    size_t length;
    uint8_t a_code;
    uint8_t b_code;
    const char *a_scales;
    const char *b_scales;
    int64_t sum;
    uint32_t product;
};

static const struct nvfp4_largest nvfp4_largest[] = {""")
    for a_rows, b_rows, length, a_code, b_code, a_scales, b_scales in LARGEST:
        total = sums(largest_matrix(1, length, a_code, a_scales),
                     largest_matrix(1, length, b_code, b_scales))[0]
        bits = rounded(total, 2 * EXPONENT_MAX - 20)
        out.append(f'    {{{a_rows}, {b_rows}, {length}, {a_code}, {b_code}, '
                   f'"{bytes(a_scales).hex()}", "{bytes(b_scales).hex()}",')
        out.append(f"     INT64_C({total}), 0x{bits:08x}}},")
    out.append("};\n")

    out.append("""// The float nearest to sum * 2^exponent, by its bits.
struct nvfp4_rounded {
    int64_t sum;
    int exponent;
    uint32_t bits;
};

static const struct nvfp4_rounded nvfp4_rounded[] = {""")
    for total, exponent, bits in rounding_cases():
        literal = "INT64_MIN" if total == -(1 << 63) else f"INT64_C({total})"
        out.append(f"    {{{literal}, {exponent}, 0x{bits:08x}}},")
    out.append("};\n")
    out.append("#endif")
    print("\n".join(out))


if __name__ == "__main__":
    main()
