# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of float32 for mutate.py: float32.c and the numbers of
float32_backend.h, changed mechanically, and the limits in float32.h."""

import mutate

STAGES = [mutate.RELEASE, mutate.SANITIZERS, mutate.GENERIC]
SUITES = "float32"

# One name put for another of its kind.
NAMES = {
    # The tables and the constants.
    "float32_sine": ["float32_cosine"],
    "float32_cosine": ["float32_sine"],
    "FLOAT32_LOG2_E": ["FLOAT32_LN_2"],
    "FLOAT32_LN_2": ["FLOAT32_LOG2_E"],
    "FLOAT32_LENGTH_MAX": ["FLOAT32_ROW_MAX"],
    "FLOAT32_ROW_MAX": ["FLOAT32_LENGTH_MAX"],
    # The parts of an angle and of a pair.
    "cosine": ["sine"],
    "sine": ["cosine"],
    "cosine_negative": ["sine_negative"],
    "sine_negative": ["cosine_negative"],
    "a_cosine": ["a_sine", "b_cosine"],
    "a_sine": ["a_cosine", "b_sine"],
    "b_cosine": ["b_sine", "a_cosine"],
    "b_sine": ["b_cosine", "a_sine"],
    # Two of a kind in one function.
    "large": ["small"],
    "small": ["large"],
    "high": ["low"],
    "low": ["high"],
    "total_bits": ["length_bits"],
    "length_bits": ["total_bits"],
    "rows": ["length"],
    "length": ["rows"],
    "period": ["first"],
    "taken": ["length"],
    "normed": ["scales"],
    "scales": ["normed"],
    "a": ["b"],
    "b": ["a"],
    "left": ["right"],
    "right": ["left"],
    "mean": ["scale", "squares"],
    "scale": ["mean"],
    "squares": ["mean"],
    "first": ["period", "second"],
    "second": ["first"],
    "first_part": ["second_part", "rate"],
    "second_part": ["first_part"],
    "rate": ["first_part"],
    "to_mean": ["to_squares"],
    "to_squares": ["to_mean"],
    "more": ["more_squares"],
    "more_squares": ["more"],
    "weights": ["first"],
    # The floats of a row and their gradients.
    "gradients": ["values", "normed", "shares"],
    "y": ["g"],
    "g": ["y", "p"],
    "p": ["g"],
    # What is read for what is written.
    "in": ["out"],
    # Integers of half the width.
    "uint64_t": ["uint32_t"],
    "int64_t": ["int32_t"],
    "UINT64_C": ["UINT32_C"],
}

# The mutants that are expected to pass, with the reason for each.
ARRAY = "a larger array"
ASSIGNS = "assigns the value that is there"
NO_BIT = "the two have no bit in common"
# Each of these was run over every input of its function, 2^32 of them,
# and gave what the function gives.
FITS = "the number has room in 32 bits, and what is computed with it has 64"
EQUIVALENT = [
    ("(bits & 0x7fffff) | 0x800000", "| -> ^", NO_BIT),
    ("bits = (uint32_t)made << 23 | (mantissa & 0x7fffff);", "| -> ^", NO_BIT),
    ("const bool negative = number < 0;", "0 -> 1",
     "differs for nothing alone, which is made without a sign"),
    ("const bool negative = number < 0;", "< -> <=",
     "differs for nothing alone, which is made without a sign"),
    ("if (small.field > large.field) {", "> -> >=",
     "with the same exponent either of the two may be the first: the sum and its sign are "
     "the same"),
    ("if (apart > 25) {", "25 -> 26",
     "a float 26 exponents below another is less than a quarter of its last place, and the "
     "sum in integers is rounded to that other as well"),
    ("const int64_t low = small.mantissa;", "int64_t -> int32_t",
     "a mantissa has 24 bits, and what it is added to has 64"),
    ("const uint64_t with = root | bit;", "| -> ^", "the bit is not in the root yet"),
    ("int top = 0;", "0 -> 1",
     "differs only for a vector of zeros, whose squares are nothing by whatever they are "
     "shifted", "void float32_norm(float *normed"),
    ("top = field > top ? field : top;", "> -> >=", ASSIGNS),
    ("total += down < 24 ? square >> (2 * down) : 0;", "24 -> 25",
     "a square is below 2^48, and nothing is left of it 48 bits down either way"),
    ("total += down < 24 ? square >> (2 * down) : 0;", "< -> <=",
     "a square is below 2^48, and nothing is left of it 48 bits down either way"),
    ("const int h = (k - 32 + odd) / 2;", "32 -> 33",
     "what is halved is even and below zero, and the division cuts one less off toward zero"),
    ("const uint64_t u = phase >> 32;", "uint64_t -> uint32_t", FITS),
    ("const uint64_t into = (u & ((UINT64_C(1) << 29) - 1)) << 2;", "uint64_t -> uint32_t", FITS),
    ("const uint64_t into = (u & ((UINT64_C(1) << 29) - 1)) << 2;", "UINT64_C -> UINT32_C", FITS),
    ("const uint64_t t = eighth % 2 != 0 ? (UINT64_C(1) << 31) - into : into;",
     "UINT64_C -> UINT32_C", FITS),
    ("uint64_t sine = float32_sine[5];", "uint64_t -> uint32_t",
     "every value that it takes is below 2^32, and what it is multiplied with has 64 bits; run "
     "over every angle"),
    ("const uint64_t product = down < 64 ? parts.mantissa * factor >> down : 0;", "64 -> 63",
     "a product has 56 bits, and nothing is left of it 63 bits down either way"),
    ("struct float32_angle angles[FLOAT32_HEAD / 2];", "2 -> 1", ARRAY),
    ("struct float32_angle angles[FLOAT32_HEAD / 2];", "/ -> *", ARRAY),
    ("const int top = a.field > b.field ? a.field : b.field;", "> -> >=",
     "the two are the same where it differs"),
    ("} else if (up > -24) {", "24 -> 25",
     "a mantissa has 24 bits, and nothing is left of it 24 bits down either way"),
    ("} else if (up > -24) {", "> -> >=",
     "a mantissa has 24 bits, and nothing is left of it 24 bits down either way"),
    ("if (below >= FLOAT32_POWER_END) {", ">= -> >",
     "2^32 times the logarithm has room in 64 bits, and its whole part is 92, of which the "
     "power is nothing as well"),
    ("const uint64_t rest = product >> 17 & 0xffffffff;", "uint64_t -> uint32_t", FITS),
    ("return whole < 33 ? part >> whole : 0;", "33 -> 34",
     "one at most, in 33 bits: nothing is left of it 33 bits down either way"),
    ("return whole < 33 ? part >> whole : 0;", "< -> <=",
     "one at most, in 33 bits: nothing is left of it 33 bits down either way"),
    ("return whole < 33 ? part >> whole : 0;", "33 -> 32",
     "what is shifted is 2^32 for the number nothing alone, and less wherever the whole part "
     "is 32; run over every number"),
    ("for (size_t i = 1; i < taken; i++) {", "1 -> 0",
     "the first score is the largest so far, against itself as well"),
    ("largest = score > largest ? score : largest;", "> -> >=", ASSIGNS),
    ("const uint64_t reciprocal = (UINT64_C(1) << 62) / (total >> (total_bits - 32));",
     "uint64_t -> uint32_t", "2^31 at most, and a power that it is multiplied with has 64 bits"),
    ("for (size_t i = 0; i < taken; i++) {", "taken -> length",
     "the shares of the scores that a row does not have are written over with zeros",
     "void float32_softmax(", 2),
    ("if (left.field != 0 && right.field != 0 && left.field + right.field > top) {", "> -> >=",
     ASSIGNS),
    ("const int64_t term = down < 48 ? (int64_t)(product >> down) : 0;", "48 -> 49",
     "a product is below 2^48, and nothing is left of it 48 bits down either way"),
    ("const int64_t term = down < 48 ? (int64_t)(product >> down) : 0;", "< -> <=",
     "a product is below 2^48, and nothing is left of it 48 bits down either way"),
    ("const bool negative = total.sum < 0;", "0 -> 1",
     "differs for nothing alone, whose mean is nothing whatever its sign"),
    ("const bool negative = total.sum < 0;", "< -> <=",
     "differs for nothing alone, whose mean is nothing whatever its sign"),
    ("const uint64_t quotient = raised / count | (raised % count != 0 ? 1 : 0);", "1 -> 2",
     "the quotient has 48 bits at least and a float takes 24 of them: the second bit from "
     "below says as well as the first that something is left over"),
    ("for (size_t i = 0; i < taken; i++) {", "taken -> length",
     "what is written for the scores that a row does not have is written over with zeros",
     "void float32_softmax_back("),
    ("const uint64_t quotient = raised / b.mantissa | (raised % b.mantissa != 0 ? 1 : 0);",
     "1 -> 2",
     "the quotient has 39 bits at least and a float takes 24 of them: the second bit from "
     "below says as well as the first that something is left over"),
    ("const uint64_t quotient = raised / b.mantissa | (raised % b.mantissa != 0 ? 1 : 0);",
     "% -> /",
     "differs where a mantissa that is not zero is divided and nothing is left over: the "
     "divisor is then a power of two times what divides the mantissa, the last 16 bits of "
     "the quotient are zero, and one more below them is the same float"),
    ("return float32_make(false, root | 1, (a.field - 188 - odd) / 2 + 150);", "1 -> 2",
     "the root has 31 bits at least and a float takes 24 of them: the second bit from below "
     "says as well as the first that something is left over"),
]

mutate.mechanical("src/engine/float32.c", STAGES, SUITES, NAMES, EQUIVALENT)
mutate.mechanical("src/engine/float32_backend.h", STAGES, SUITES, NAMES, [])

# The limits of the interface.
HEADER = mutate.Region("src/engine/float32.h")
for name, bits in (("FLOAT32_LENGTH_MAX", 16), ("FLOAT32_ROW_MAX", 24)):
    for other in (bits + 1, bits - 1):
        mutate.add("float32.h: %s = 1 << %d" % (name, other), "src/engine/float32.h",
                   HEADER.sub("%s = (size_t)1 << %d," % (name, bits),
                              "%s = (size_t)1 << %d," % (name, other)), STAGES, SUITES)
for other in (32, 128):
    mutate.add("float32.h: FLOAT32_HEAD = %d" % other, "src/engine/float32.h",
               HEADER.sub("FLOAT32_HEAD = 64,", "FLOAT32_HEAD = %d," % other), STAGES, SUITES)
