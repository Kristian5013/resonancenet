# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of Keccak for mutate.py. They are written one by one: the
code is a few macros, each used for every round of every back end, and a
defect in one of them is a wrong lane, rotation or column, not a number
that is off by one."""

import re

import mutate
from mutate import Region

# The AVX-512 code runs on the emulated Skylake-X, and the code of an
# x86-64 processor without AVX2 on the emulated Nehalem.
STAGES = [mutate.RELEASE, mutate.SANITIZERS, mutate.GENERIC, mutate.SKYLAKE_X, mutate.NEHALEM,
          mutate.SKYLAKE_X_SANITIZERS]
KC = "src/crypto/keccak.c"


def add(name, path, change, equivalent=None):
    mutate.add(name, path, change, STAGES, "keccak", equivalent)


# Why some mutants are expected to pass: they compute the same result by
# other code, which is slower, or which another processor is quicker with.
OTHER_CODE = "the same result by other code: only the speed differs"
BY_BYTES = "the loop that follows moves the same bytes one by one, to the same effect"
SAME_LANE = ("the loop after the whole lanes begins at the start of a lane and moves fewer than "
             "8 bytes, so it never comes to the last byte of a lane, the only one whose next "
             "byte lies in another lane")
SHAKE_ONLY = "the wide code hashes for the batch functions only, and both of them are SHAKE"
WHICH_CODE = "decides only which code hashes the last inputs of a batch, and both give the same"


def exchanged(first, second):
    """The change of a text that puts each of two pieces where the other
    is."""
    return lambda text: text.replace(first, "@").replace(second, first).replace("@", second)


def replaced(*pairs):
    """The change of a text that puts the second piece of each pair for the
    first."""
    def change(text):
        for old, new in pairs:
            text = text.replace(old, new)
        return text

    return change


K = Region(KC)

# The round constants and the order of rounds.

RC = r"UINT64_C\(0x([0-9a-f]{16})\)"
assert K.count(RC) == 24
for i in range(24):
    bit = (11 * i + 3) % 64
    add(f"round constant {i}: bit {bit} flipped", KC,
        K.regex(RC, i, lambda m, bit=bit: "UINT64_C(0x%016x)" % (int(m.group(1), 16) ^ (1 << bit))))


def swap_constants(i, j):
    def apply(text):
        matches = list(re.finditer(RC, text))
        a, b = matches[i], matches[j]
        return (text[: a.start()] + b.group(0) + text[a.end(): b.start()] + a.group(0)
                + text[b.end():])

    return apply


add("round constants 0 and 1 exchanged", KC, swap_constants(0, 1))
add("round constants 22 and 23 exchanged", KC, swap_constants(22, 23))

ROUNDS = Region(KC, "#define KECCAK_F1600_ROUNDS()", "} while (0)")
CALL = r"KECCAK_F1600_ROUND\(([ae]), ([ae]), (\d+)\);"
assert ROUNDS.count(CALL) == 24
for i in range(24):
    add(f"round {i}: constant of the next round", KC,
        ROUNDS.regex(CALL, i,
                     lambda m: "KECCAK_F1600_ROUND(%s, %s, %d);" % (m.group(1), m.group(2),
                                                                    (int(m.group(3)) + 1) % 24)))
CALL_LINE = r"^ *KECCAK_F1600_ROUND\([ae], [ae], \d+\); *\\\n"
assert ROUNDS.count(CALL_LINE) == 24


def drop_rounds(first):
    def apply(text):
        matches = list(re.finditer(CALL_LINE, text, re.M))
        return text[: matches[first].start()] + text[matches[first + 1].end():]

    return ROUNDS.all(apply)


add("rounds: first two missing", KC, drop_rounds(0))
add("rounds: last two missing", KC, drop_rounds(22))
add("rounds: two in the middle missing", KC, drop_rounds(11))

ROUND = Region(KC, "#define KECCAK_F1600_ROUND(a, e, r)", "} while (0)")
IOTA = "e##00 = XOR(e##00, SET1(keccak_round_constants[r]));"
add("iota: no round constant", KC, ROUND.drop(IOTA))
add("iota: into the next lane", KC, ROUND.sub(IOTA, IOTA.replace("e##00", "e##01")))
add("iota: constant of round 0 always", KC,
    ROUND.sub("keccak_round_constants[r]", "keccak_round_constants[0]"))
add("iota: constant overwrites the lane", KC,
    ROUND.sub(IOTA, "e##00 = SET1(keccak_round_constants[r]);"))

# Rho and pi: the lanes that move into each row.

RHO = r"b([0-4]) = ROL\(ADD\(a##([0-4]{2}), c([0-4]), d([0-4])\), (\d+)\);"
assert ROUND.count(RHO) == 24


def rho(m, lane=None, parity=None, offset=None, rotation=None):
    parts = list(m.groups())
    for index, part in ((1, lane), (2, parity), (3, offset), (4, rotation)):
        if part is not None:
            parts[index] = part
    return "b%s = ROL(ADD(a##%s, c%s, d%s), %s);" % tuple(parts)


for i in range(24):
    add(f"rho {i}: rotate by one more", KC,
        ROUND.regex(RHO, i, lambda m: rho(m, rotation=int(m.group(5)) + 1)))
    add(f"rho {i}: rotate right instead of left", KC,
        ROUND.regex(RHO, i, lambda m: rho(m, rotation=64 - int(m.group(5)))))
    add(f"rho {i}: offset of the next column", KC,
        ROUND.regex(RHO, i, lambda m: rho(m, offset=(int(m.group(4)) + 1) % 5)))
    add(f"rho {i}: parity of the next column", KC,
        ROUND.regex(RHO, i, lambda m: rho(m, parity=(int(m.group(3)) + 1) % 5)))
    add(f"pi {i}: lane of the next row", KC,
        ROUND.regex(RHO, i,
                    lambda m: rho(m, lane="%d%s" % ((int(m.group(2)[0]) + 1) % 5, m.group(2)[1]))))
FIRST = "b0 = ADD(a##00, c4, d0);"
add("first lane: offset of the next column", KC, ROUND.sub(FIRST, "b0 = ADD(a##00, c4, d1);"))
add("first lane: parity of the next column", KC, ROUND.sub(FIRST, "b0 = ADD(a##00, c0, d0);"))
add("first lane: lane of the next row", KC, ROUND.sub(FIRST, "b0 = ADD(a##10, c4, d0);"))

# Theta.

THETA = r"d([0-4]) = THETA\(c([0-4]), c([0-4])\);"
assert ROUND.count(THETA) == 5
for i in range(5):
    add(f"theta d{i}: wrong column before", KC,
        ROUND.regex(THETA, i,
                    lambda m: "d%s = THETA(c%d, c%s);" % (m.group(1), (int(m.group(2)) + 1) % 5,
                                                          m.group(3))))
    add(f"theta d{i}: wrong column after", KC,
        ROUND.regex(THETA, i,
                    lambda m: "d%s = THETA(c%s, c%d);" % (m.group(1), m.group(2),
                                                          (int(m.group(3)) + 4) % 5)))
    add(f"theta d{i}: columns exchanged", KC,
        ROUND.regex(THETA, i,
                    lambda m: "d%s = THETA(c%s, c%s);" % (m.group(1), m.group(3), m.group(2))))

PARITY = r"c([0-4]) = XOR5\(a##0\1, a##1\1, a##2\1, a##3\1, a##4\1\);"
assert ROUND.count(PARITY) == 5
for i in range(5):
    for row in range(5):
        add(f"theta c{i}: row {row} from the next column", KC,
            ROUND.regex(PARITY, i, lambda m,
                        row=row: m.group(0).replace("a##%d%s" % (row, m.group(1)),
                                                    "a##%d%d" % (row, (int(m.group(1)) + 1) % 5))))

# Chi.

OUTPUTS = r"ROW\(([0-4]), e##(\d\d), e##(\d\d), e##(\d\d), e##(\d\d), e##(\d\d)\);"
assert ROUND.count(OUTPUTS) == 5
for y in range(5):
    add(f"row {y}: formulas of the next row", KC,
        ROUND.regex(OUTPUTS, y,
                    lambda m: m.group(0).replace("ROW(%s," % m.group(1),
                                                 "ROW(%d," % ((int(m.group(1)) + 1) % 5))))
    add(f"row {y}: first two outputs exchanged", KC,
        ROUND.regex(OUTPUTS, y,
                    lambda m: "ROW(%s, e##%s, e##%s, e##%s, e##%s, e##%s);" % (m.group(1),
                                                                               m.group(3),
                                                                               m.group(2),
                                                                               m.group(4),
                                                                               m.group(5),
                                                                               m.group(6))))
    add(f"row {y}: last two outputs exchanged", KC,
        ROUND.regex(OUTPUTS, y,
                    lambda m: "ROW(%s, e##%s, e##%s, e##%s, e##%s, e##%s);" % (m.group(1),
                                                                               m.group(2),
                                                                               m.group(3),
                                                                               m.group(4),
                                                                               m.group(6),
                                                                               m.group(5))))

ROWDEF = Region(KC, "#define KECCAK_F1600_ROW(e0, e1, e2, e3, e4)", "e4 = CHI(b4, b0, b1)")
CHI = r"CHI\(b([0-4]), b([0-4]), b([0-4])\)"
assert ROWDEF.count(CHI) == 5
for i in range(5):
    add(f"chi {i}: operands exchanged", KC,
        ROWDEF.regex(CHI, i, lambda m: "CHI(b%s, b%s, b%s)" % (m.group(1), m.group(3), m.group(2))))
    add(f"chi {i}: first operand wrong", KC,
        ROWDEF.regex(CHI, i, lambda m: "CHI(b%s, b%s, b%s)" % (m.group(3), m.group(2), m.group(3))))
    add(f"chi {i}: last operand wrong", KC,
        ROWDEF.regex(CHI, i, lambda m: "CHI(b%s, b%s, b%s)" % (m.group(1), m.group(2), m.group(1))))

# Chi with lane complementing.



def term(target, first, second, operator, third):
    return "%s = %s ^ (%s %s %s)" % (target, first, second, operator, third)


def next_lane(operand):
    return re.sub(r"b(\d)", lambda b: "b%d" % ((int(b.group(1)) + 1) % 5), operand)


TERM = r"(e[0-4]) = (b[0-4]|t) \^ \((~?(?:b[0-4]|t)) ([|&]) (~?b[0-4])\)"
for y in range(5):
    end = "e4 = b4 ^ (b0 | b1)" if y == 3 else "e4 = b4 ^ (b0 & b1)"
    row = Region(KC, "#define ROW%d(e0, e1, e2, e3, e4)" % y, end)
    assert row.count(TERM) == 5, row.count(TERM)
    for i in range(5):
        add(f"complementing row {y} lane {i}: operator exchanged", KC,
            row.regex(TERM, i,
                      lambda m: term(m.group(1), m.group(2), m.group(3),
                                     "&" if m.group(4) == "|" else "|", m.group(5))))
        add(f"complementing row {y} lane {i}: last operand from the next lane", KC,
            row.regex(TERM, i,
                      lambda m: term(m.group(1), m.group(2), m.group(3), m.group(4),
                                     next_lane(m.group(5)))))
        add(f"complementing row {y} lane {i}: first operand complemented", KC,
            row.regex(TERM, i, lambda m: "%s = ~%s ^ (%s %s %s)" % m.groups()))
    add(f"complementing row {y} lane 0: complement added", KC,
        row.regex(TERM, 0, lambda m: "%s = %s ^ (~%s %s %s)" % m.groups()))

ROW0 = Region(KC, "#define ROW0(e0, e1, e2, e3, e4)", "e4 = b4 ^ (b0 & b1)")
ROW1 = Region(KC, "#define ROW1(e0, e1, e2, e3, e4)", "e4 = b4 ^ (b0 & b1)")
ROW2 = Region(KC, "#define ROW2(e0, e1, e2, e3, e4)", "e4 = b4 ^ (b0 & b1)")
ROW3 = Region(KC, "#define ROW3(e0, e1, e2, e3, e4)", "e4 = b4 ^ (b0 | b1)")
ROW4 = Region(KC, "#define ROW4(e0, e1, e2, e3, e4)", "e4 = b4 ^ (b0 & b1)")
add("complementing row 0: complement removed", KC, ROW0.sub("(~b2 | b3)", "(b2 | b3)"))
add("complementing row 1: complement removed", KC, ROW1.sub("(b3 | ~b4)", "(b3 | b4)"))
add("complementing row 2: complement removed", KC, ROW2.sub("t = ~b3;", "t = b3;"))
add("complementing row 3: complement removed", KC, ROW3.sub("t = ~b3;", "t = b3;"))
add("complementing row 4: complement removed", KC, ROW4.sub("t = ~b1;", "t = b1;"))
add("complementing row 2: lane 2 from the plain lane", KC, ROW2.sub("(t & b4)", "(b3 & b4)"))
add("complementing row 2: lane 3 from the plain lane", KC, ROW2.sub("e3 = t ^", "e3 = b3 ^"))
add("complementing row 3: lane 2 from the plain lane", KC, ROW3.sub("(t | b4)", "(b3 | b4)"))
add("complementing row 3: lane 3 from the plain lane", KC, ROW3.sub("e3 = t ^", "e3 = b3 ^"))
add("complementing row 4: lane 0 from the plain lane", KC, ROW4.sub("(t & b2)", "(b1 & b2)"))
add("complementing row 4: lane 1 from the plain lane", KC, ROW4.sub("e1 = t ^", "e1 = b1 ^"))
add("complementing: FLIP does nothing", KC,
    K.sub("#define FLIP(lane) (~(lane))", "#define FLIP(lane) (lane)"))

# Which lanes are kept complemented.

ZERO = Region(KC, "#define KECCAK_F1600_ZERO()", "} while (0)")
for lane in ("a01", "a02", "a13", "a22", "a32", "a40"):
    add(f"zero state: {lane} not complemented", KC,
        ZERO.all(lambda text,
                 lane=lane: text.replace(lane + " = ", "",
                                         1).replace("a00 = a03", lane + " = a00 = a03", 1)))
for lane in ("a03", "a41", "a44"):
    add(f"zero state: {lane} complemented", KC,
        ZERO.all(lambda text,
                 lane=lane: text.replace(lane + " = ", "",
                                         1).replace("a01 = a02", lane + " = a01 = a02", 1)))
add("zero state: starts from ones", KC,
    ZERO.sub("a43 = a44 = SET1(UINT64_C(0));", "a43 = a44 = SET1(UINT64_C(1));"))

PERMUTE = Region(KC, "#define KECCAK_PERMUTE()", "state[24] = a44")
LOAD = r"a([0-4]{2}) = (FLIP\()?state\[(\d+)\]\)?"
STORE = r"state\[(\d+)\] = (FLIP\()?a([0-4]{2})\)?"
assert PERMUTE.count(LOAD) == 25 and PERMUTE.count(STORE) == 25


def load(m, index=None, flip=None):
    index = m.group(3) if index is None else index
    flip = bool(m.group(2)) if flip is None else flip
    return "a%s = %s" % (m.group(1), "FLIP(state[%s])" % index if flip else "state[%s]" % index)


def store(m, index=None, flip=None):
    index = m.group(1) if index is None else index
    flip = bool(m.group(2)) if flip is None else flip
    return "state[%s] = %s" % (index, "FLIP(a%s)" % m.group(3) if flip else "a%s" % m.group(3))


for i in range(25):
    add(f"state in memory: lane {i} read from the next index", KC,
        PERMUTE.regex(LOAD, i, lambda m: load(m, index=(int(m.group(3)) + 1) % 25)))
    add(f"state in memory: lane {i} written to the next index", KC,
        PERMUTE.regex(STORE, i, lambda m: store(m, index=(int(m.group(1)) + 1) % 25)))
    add(f"state in memory: lane {i} read with the other complement", KC,
        PERMUTE.regex(LOAD, i, lambda m: load(m, flip=not m.group(2))))
    add(f"state in memory: lane {i} written with the other complement", KC,
        PERMUTE.regex(STORE, i, lambda m: store(m, flip=not m.group(2))))

add("permute: guard of the absorption removed", KC, PERMUTE.sub("if (whole != 0) {", "if (true) {"),
    equivalent="with no lanes to absorb, all that is XORed in is a last lane of zero")
add("permute: nothing absorbed", KC, PERMUTE.drop("KECCAK_F1600_ABSORB(whole, SET1(UINT64_C(0)));"))
add("permute: every block read from the start", KC, PERMUTE.drop("pos += 8 * whole;"))
add("permute: blocks one lane apart too far", KC,
    PERMUTE.sub("pos += 8 * whole;", "pos += 8 * whole + 8;"))
add("permute: one permutation more", KC,
    PERMUTE.sub("} while (--blocks != 0);", "} while (blocks-- != 0);"))
add("permute: one block only", KC, PERMUTE.sub("} while (--blocks != 0);", "} while (false);"))
add("permute: no rounds", KC, PERMUTE.drop("KECCAK_F1600_ROUNDS();"))

# Absorbing.

ABSORB2 = Region(KC, "#define KECCAK_F1600_ABSORB2(whole, last, i, x, y)",
                 "// XORs a block into the state")
add("absorb pair: two lanes read where one is whole", KC,
    ABSORB2.sub("if ((whole) >= (i) + 2) {", "if ((whole) >= (i) + 1) {"))
add("absorb pair: one lane read where two are whole", KC,
    ABSORB2.sub("if ((whole) >= (i) + 2) {", "if ((whole) > (i) + 2) {"))
add("absorb pair: a lane read where none is whole", KC,
    ABSORB2.sub("} else if ((whole) > (i)) {", "} else if ((whole) >= (i)) {"))
add("absorb pair: no lane read where one is whole", KC,
    ABSORB2.sub("} else if ((whole) > (i)) {", "} else if ((whole) > (i) + 1) {"))
add("absorb pair: two lanes from the start of the inputs", KC,
    ABSORB2.sub("IN2(x, y, pos + 8 * (i));", "IN2(x, y, 8 * (i));"))
add("absorb pair: two lanes read one lane late", KC,
    ABSORB2.sub("IN2(x, y, pos + 8 * (i));", "IN2(x, y, pos + 8 * (i) + 8);"))
add("absorb pair: two lanes exchanged", KC,
    ABSORB2.sub("IN2(x, y, pos + 8 * (i));", "IN2(y, x, pos + 8 * (i));"))
add("absorb pair: one lane from the start of the inputs", KC,
    ABSORB2.sub("IN1(x, pos + 8 * (i));", "IN1(x, 8 * (i));"))
add("absorb pair: one lane read one lane late", KC,
    ABSORB2.sub("IN1(x, pos + 8 * (i));", "IN1(x, pos + 8 * (i) + 8);"))
add("absorb pair: one lane into the other of the pair", KC,
    ABSORB2.sub("IN1(x, pos + 8 * (i));", "IN1(y, pos + 8 * (i));"))
add("absorb pair: last lane missing after a whole one", KC, ABSORB2.drop("y = XOR(y, last);"))
add("absorb pair: last lane over the whole one", KC,
    ABSORB2.sub("y = XOR(y, last);", "x = XOR(x, last);", 0, 1))
add("absorb pair: last lane missing at the start of a pair", KC, ABSORB2.drop("x = XOR(x, last);"))
add("absorb pair: last lane into the second of a pair", KC,
    ABSORB2.sub("x = XOR(x, last);", "y = XOR(y, last);"))
add("absorb pair: last lane overwrites", KC, ABSORB2.sub("x = XOR(x, last);", "x = last;"))

ABSORB = Region(KC, "#define KECCAK_F1600_ABSORB(whole, last)", "} while (0)")
add("absorb: enters one pair high", KC,
    ABSORB.sub("switch ((whole) / 2) {", "switch (((whole) + 1) / 2) {"))
add("absorb: enters one pair low", KC,
    ABSORB.sub("switch ((whole) / 2) {", "switch (((whole) - 1) / 2) {"))


def pair_in(index, first, second):
    return "KECCAK_F1600_ABSORB2(whole, last, %s, %s, %s)" % (index, first, second)


def pair_out(index, first, second):
    return "KECCAK_F1600_EXTRACT2(whole, %s, %s, %s)" % (index, first, second)


def one_early(index):
    return int(index) - 1 if int(index) else 1


PAIR_IN = r"KECCAK_F1600_ABSORB2\(whole, last, (\d+), (a\d\d), (a\d\d)\)"
assert ABSORB.count(PAIR_IN) == 11
for i in range(11):
    add(f"absorb list {i}: lanes exchanged", KC,
        ABSORB.regex(PAIR_IN, i, lambda m: pair_in(m.group(1), m.group(3), m.group(2))))
    add(f"absorb list {i}: index of the next pair", KC,
        ABSORB.regex(PAIR_IN, i, lambda m: pair_in(int(m.group(1)) + 2, m.group(2), m.group(3))))
    add(f"absorb list {i}: index one lane early", KC,
        ABSORB.regex(PAIR_IN, i, lambda m: pair_in(one_early(m.group(1)), m.group(2), m.group(3))))
for i in range(10):
    add(f"absorb list {i}: chain stops after the pair", KC,
        ABSORB.sub("[[fallthrough]];", "break;", i, 10))
for a, b in ((10, 9), (5, 4), (1, 0)):
    add(f"absorb list: cases {a} and {b} exchanged", KC,
        ABSORB.all(exchanged("case %d:" % a, "case %d:" % b)))

FINAL = Region(KC, "#define KECCAK_F1600_FINAL(lanes)", "} while (0)")
add("final bit: bit 62", KC, FINAL.sub("SET1(UINT64_C(1) << 63)", "SET1(UINT64_C(1) << 62)"))
add("final bit: top of the byte before", KC,
    FINAL.sub("SET1(UINT64_C(1) << 63)", "SET1(UINT64_C(1) << 55)"))
add("final bit: rate of 21 lanes not recognized", KC,
    FINAL.sub("if ((lanes) == 21) {", "if ((lanes) == 20) {"))
add("final bit: rate of 17 lanes not recognized", KC,
    FINAL.sub("} else if ((lanes) == 17) {", "} else if ((lanes) == 16) {"))
add("final bit: rates of 17 and 9 lanes exchanged", KC,
    FINAL.sub("} else if ((lanes) == 17) {", "} else if ((lanes) == 9) {"))
for lane, others in (("a40", ("a41", "a34")), ("a31", ("a32", "a30")), ("a13", ("a14", "a12"))):
    line = "%s = XOR(%s, top);" % (lane, lane)
    for other in others:
        add(f"final bit: into {other} instead of {lane}", KC,
            FINAL.sub(line, "%s = XOR(%s, top);" % (other, other)))
    add(f"final bit: overwrites {lane}", KC, FINAL.sub(line, "%s = top;" % lane))

# Squeezing.

EXTRACT2 = Region(KC, "#define KECCAK_F1600_EXTRACT2(whole, i, x, y)",
                  "// Writes the first `whole` lanes")
add("extract pair: two lanes written where one is wanted", KC,
    EXTRACT2.sub("if ((whole) >= (i) + 2) {", "if ((whole) >= (i) + 1) {"))
add("extract pair: one lane written where two are wanted", KC,
    EXTRACT2.sub("if ((whole) >= (i) + 2) {", "if ((whole) > (i) + 2) {"))
add("extract pair: two lanes at the start of the outputs", KC,
    EXTRACT2.sub("OUT2(x, y, done + 8 * (i));", "OUT2(x, y, 8 * (i));"))
add("extract pair: two lanes written one lane late", KC,
    EXTRACT2.sub("OUT2(x, y, done + 8 * (i));", "OUT2(x, y, done + 8 * (i) + 8);"))
add("extract pair: two lanes exchanged", KC,
    EXTRACT2.sub("OUT2(x, y, done + 8 * (i));", "OUT2(y, x, done + 8 * (i));"))
add("extract pair: one lane at the start of the outputs", KC,
    EXTRACT2.sub("OUT1(x, done + 8 * (i), 8);", "OUT1(x, 8 * (i), 8);"))
add("extract pair: one lane written one lane late", KC,
    EXTRACT2.sub("OUT1(x, done + 8 * (i), 8);", "OUT1(x, done + 8 * (i) + 8, 8);"))
add("extract pair: one lane short of a byte", KC,
    EXTRACT2.sub("OUT1(x, done + 8 * (i), 8);", "OUT1(x, done + 8 * (i), 7);"))
add("extract pair: the other lane of the pair", KC,
    EXTRACT2.sub("OUT1(x, done + 8 * (i), 8);", "OUT1(y, done + 8 * (i), 8);"))

EXTRACT = Region(KC, "#define KECCAK_F1600_EXTRACT(whole)", "} while (0)")
add("extract: odd lane dropped", KC,
    EXTRACT.sub("switch (((whole) + 1) / 2) {", "switch ((whole) / 2) {"))
add("extract: one pair more", KC,
    EXTRACT.sub("switch (((whole) + 1) / 2) {", "switch (((whole) + 2) / 2) {"))
PAIR_OUT = r"KECCAK_F1600_EXTRACT2\(whole, (\d+), ((?:FLIP\()?a\d\d\)?), ((?:FLIP\()?a\d\d\)?)\)"
assert EXTRACT.count(PAIR_OUT) == 11
for i in range(11):
    add(f"extract list {i}: lanes exchanged", KC,
        EXTRACT.regex(PAIR_OUT, i, lambda m: pair_out(m.group(1), m.group(3), m.group(2))))
    add(f"extract list {i}: index of the next pair", KC,
        EXTRACT.regex(PAIR_OUT, i, lambda m: pair_out(int(m.group(1)) + 2, m.group(2), m.group(3))))
    add(f"extract list {i}: index one lane early", KC,
        EXTRACT.regex(PAIR_OUT, i,
                      lambda m: pair_out(one_early(m.group(1)), m.group(2), m.group(3))))


NEVER_WRITTEN = ("the second lane of the first entry is lane 21, past the widest rate: it fills "
                 "the pair and is never written out")


def other_complement(lane):
    return lane[5:-1] if lane.startswith("FLIP(") else "FLIP(%s)" % lane


for i in range(11):
    add(f"extract list {i}: first lane with the other complement", KC,
        EXTRACT.regex(PAIR_OUT, i,
                      lambda m: pair_out(m.group(1), other_complement(m.group(2)), m.group(3))))
    add(f"extract list {i}: second lane with the other complement", KC,
        EXTRACT.regex(PAIR_OUT, i,
                      lambda m: pair_out(m.group(1), m.group(2), other_complement(m.group(3)))),
        equivalent=NEVER_WRITTEN if i == 0 else None)
for i in range(10):
    add(f"extract list {i}: chain stops after the pair", KC,
        EXTRACT.sub("[[fallthrough]];", "break;", i, 11))

TAIL = Region(KC, "#define KECCAK_F1600_TAIL(index, n)", "} while (0)")
ENTRY = r"(?:FLIP\()?a\d\d\)?"
assert TAIL.count(ENTRY) == 21


def exchange_entries(i):
    def apply(text):
        matches = list(re.finditer(ENTRY, text))
        a, b = matches[i], matches[i + 1]
        return (text[: a.start()] + b.group(0) + text[a.end(): b.start()] + a.group(0)
                + text[b.end():])

    return TAIL.all(apply)


for i in range(20):
    add(f"tail: lanes {i} and {i + 1} exchanged", KC, exchange_entries(i))
for i in range(21):
    add(f"tail: lane {i} with the other complement", KC,
        TAIL.regex(ENTRY, i, lambda m: other_complement(m.group(0))))
add("tail: written one byte early", KC,
    TAIL.sub("OUT1(ordered[index], out_len - (n), n);",
             "OUT1(ordered[index], out_len - (n) - 1, n);"))
add("tail: a whole lane", KC,
    TAIL.sub("OUT1(ordered[index], out_len - (n), n);", "OUT1(ordered[index], out_len - (n), 8);"))
add("tail: one byte short", KC,
    TAIL.sub("OUT1(ordered[index], out_len - (n), n);",
             "OUT1(ordered[index], out_len - (n), (n) - 1);"))
add("tail: the lane after", KC,
    TAIL.sub("OUT1(ordered[index], out_len - (n), n);",
             "OUT1(ordered[(index) + 1], out_len - (n), n);"))

# The sponge in one call.

SPONGE = Region(KC, "#define KECCAK_SPONGE()",
                "// The body of a function that works on a state in memory")
add("sponge: one whole block too many", KC,
    SPONGE.sub("size_t blocks = in_len / rate;", "size_t blocks = in_len / rate + 1;"))
add("sponge: a last block of a whole block absorbed as whole", KC,
    SPONGE.sub("size_t blocks = in_len / rate;", "size_t blocks = (in_len + rate - 1) / rate;"))
add("sponge: last block measured from the start", KC,
    SPONGE.sub("whole = (in_len - pos) / 8;", "whole = in_len / 8;"))
add("sponge: last block one lane short", KC,
    SPONGE.sub("whole = (in_len - pos) / 8;",
               "whole = (in_len - pos) / 8 - ((in_len - pos) / 8 != 0);"))
add("sponge: last lane read from the first block", KC,
    SPONGE.sub("last = LAST(pos + 8 * whole, (in_len - pos) % 8);",
               "last = LAST(8 * whole, (in_len - pos) % 8);"))
add("sponge: last lane read one byte late", KC,
    SPONGE.sub("last = LAST(pos + 8 * whole, (in_len - pos) % 8);",
               "last = LAST(pos + 8 * whole + 1, (in_len - pos) % 8);"))
add("sponge: last lane of the whole length", KC,
    SPONGE.sub("last = LAST(pos + 8 * whole, (in_len - pos) % 8);",
               "last = LAST(pos + 8 * whole, in_len % 8);"),
    equivalent="pos is a multiple of the rate, and every rate is a multiple of 8")
add("sponge: last lane one byte short", KC,
    SPONGE.sub("last = LAST(pos + 8 * whole, (in_len - pos) % 8);",
               "last = LAST(pos + 8 * whole, (in_len - pos) % 8 - ((in_len - pos) % 8 != 0));"))
add("sponge: last lane never read", KC,
    SPONGE.sub("last = LAST(pos + 8 * whole, (in_len - pos) % 8);",
               "last = LAST(pos + 8 * whole, 0);"))
add("sponge: no final bit", KC, SPONGE.drop("KECCAK_F1600_FINAL(lanes);"))
add("sponge: final bit by the wrong count of lanes", KC,
    SPONGE.sub("KECCAK_F1600_FINAL(lanes);", "KECCAK_F1600_FINAL(whole);"))
add("sponge: never stops absorbing", KC, SPONGE.drop("absorbing = false;"))
add("sponge: whole blocks not counted down", KC, SPONGE.drop("blocks--;"))
add("sponge: nothing absorbed", KC, SPONGE.drop("KECCAK_F1600_ABSORB(whole, last);"))
add("sponge: every block read from the start", KC, SPONGE.drop("pos += rate;"))
add("sponge: blocks read one lane short", KC, SPONGE.sub("pos += rate;", "pos += rate - 8;"))
add("sponge: no rounds", KC, SPONGE.drop("KECCAK_F1600_ROUNDS();"))
add("sponge: squeezes while absorbing", KC, SPONGE.sub("if (absorbing) {", "if (false) {"))
add("sponge: stops before squeezing", KC, SPONGE.sub("if (absorbing) {", "if (true) {"))
add("sponge: later blocks squeezed whole", KC,
    SPONGE.sub("const size_t n = out_len - done < rate ? out_len - done : rate;",
               "const size_t n = out_len < rate ? out_len : rate;"))
add("sponge: blocks squeezed one lane short", KC,
    SPONGE.sub("const size_t n = out_len - done < rate ? out_len - done : rate;",
               "const size_t n = out_len - done < rate - 8 ? out_len - done : rate - 8;"))
add("sponge: last lane squeezed whole", KC,
    SPONGE.sub("KECCAK_F1600_EXTRACT(n / 8);", "KECCAK_F1600_EXTRACT((n + 7) / 8);"))
add("sponge: one lane less squeezed", KC,
    SPONGE.sub("KECCAK_F1600_EXTRACT(n / 8);", "KECCAK_F1600_EXTRACT(n / 8 - (n / 8 != 0));"))
add("sponge: nothing squeezed", KC, SPONGE.drop("KECCAK_F1600_EXTRACT(n / 8);"))
add("sponge: one block of output only", KC,
    SPONGE.sub("} while (done != out_len);", "} while (false);"))
add("sponge: output never advances", KC, SPONGE.sub("done += n;", "done += 0;"))
add("sponge: tail written for whole lanes too", KC,
    SPONGE.sub("if (out_len % 8 != 0) {", "if (true) {"),
    equivalent="a tail of no bytes writes nothing")
add("sponge: no tail", KC, SPONGE.sub("if (out_len % 8 != 0) {", "if (false) {"))
add("sponge: tail lane counted over all blocks", KC,
    SPONGE.sub("KECCAK_F1600_TAIL(out_len % rate / 8, out_len % 8);",
               "KECCAK_F1600_TAIL(out_len / 8, out_len % 8);"))
add("sponge: tail from the lane before", KC,
    SPONGE.sub("KECCAK_F1600_TAIL(out_len % rate / 8, out_len % 8);",
               "KECCAK_F1600_TAIL((out_len % rate / 8 + 20) % 21, out_len % 8);"))
add("sponge: tail of four bytes at most", KC,
    SPONGE.sub("KECCAK_F1600_TAIL(out_len % rate / 8, out_len % 8);",
               "KECCAK_F1600_TAIL(out_len % rate / 8, out_len % 4);"))

# The lane that ends an input, and the store of one lane.

LASTLANE = Region(KC, "static inline uint64_t keccak_last_lane(", "return lane;")
add("last lane: suffix not shifted", KC,
    LASTLANE.sub("(uint64_t)suffix << (8 * n);", "(uint64_t)suffix;"))
add("last lane: suffix one byte late", KC,
    LASTLANE.sub("(uint64_t)suffix << (8 * n);", "(uint64_t)suffix << (8 * n + 8 * (n < 7));"))
add("last lane: suffix one byte early", KC,
    LASTLANE.sub("(uint64_t)suffix << (8 * n);", "(uint64_t)suffix << (8 * n - 8 * (n > 0));"))
add("last lane: bytes not shifted", KC,
    LASTLANE.sub("(uint64_t)in[at + i] << (8 * i);", "(uint64_t)in[at + i];"))
add("last lane: bytes from the start of the input", KC,
    LASTLANE.sub("(uint64_t)in[at + i] << (8 * i);", "(uint64_t)in[i] << (8 * i);"))
add("last lane: bytes read one late", KC,
    LASTLANE.sub("(uint64_t)in[at + i] << (8 * i);", "(uint64_t)in[at + i + 1] << (8 * i);"))
add("last lane: last byte dropped", KC,
    LASTLANE.sub("for (size_t i = 0; i < n; i++) {", "for (size_t i = 0; i + 1 < n; i++) {"))
add("last lane: one byte more", KC,
    LASTLANE.sub("for (size_t i = 0; i < n; i++) {", "for (size_t i = 0; i <= n; i++) {"))
add("last lane: first byte dropped", KC,
    LASTLANE.sub("for (size_t i = 0; i < n; i++) {", "for (size_t i = 1; i < n; i++) {"))
add("last lane: bytes overwrite the suffix", KC,
    LASTLANE.sub("lane |= (uint64_t)in[at + i]", "lane = (uint64_t)in[at + i]"))

STORE1 = Region(KC, "static inline void keccak_store1(", "memcpy(out, bytes, n);")
add("store of one lane: always whole", KC,
    STORE1.sub("memcpy(out, bytes, n);", "memcpy(out, bytes, 8);"))
add("store of one lane: one byte short", KC,
    STORE1.sub("memcpy(out, bytes, n);", "memcpy(out, bytes, n - (n != 0));"))

# The operations on one state.

SCALAR = Region(KC, "#define LANE uint64_t", "#if defined(CPU_X86_64)")
add("scalar XOR5: last operand dropped", KC,
    SCALAR.sub("((((a) ^ (b)) ^ ((c) ^ (d))) ^ (e))", "(((a) ^ (b)) ^ ((c) ^ (d)))"))
add("scalar XOR5: an operand twice", KC,
    SCALAR.sub("((((a) ^ (b)) ^ ((c) ^ (d))) ^ (e))", "((((a) ^ (b)) ^ ((c) ^ (d))) ^ (d))"))
add("scalar ROL: shift only", KC, SCALAR.sub("((a) << (n) | (a) >> (64 - (n)))", "((a) << (n))"))
add("scalar ROL: right shift short by one", KC,
    SCALAR.sub("((a) << (n) | (a) >> (64 - (n)))", "((a) << (n) | (a) >> (63 - (n)))"))
add("scalar ROL: rotates right", KC,
    SCALAR.sub("((a) << (n) | (a) >> (64 - (n)))", "((a) >> (n) | (a) << (64 - (n)))"))
add("scalar THETA: rotate by two", KC,
    SCALAR.sub("#define THETA(p, n) ((p) ^ ROL(n, 1))", "#define THETA(p, n) ((p) ^ ROL(n, 2))"))
add("scalar THETA: the other parity rotated", KC,
    SCALAR.sub("#define THETA(p, n) ((p) ^ ROL(n, 1))", "#define THETA(p, n) (ROL(p, 1) ^ (n))"))
add("scalar THETA: column before dropped", KC,
    SCALAR.sub("#define THETA(p, n) ((p) ^ ROL(n, 1))", "#define THETA(p, n) (ROL(n, 1))"))
add("scalar ADD: parity instead of the offset", KC,
    SCALAR.sub("#define ADD(a, p, d) ((a) ^ (d))", "#define ADD(a, p, d) ((a) ^ (p))"))
add("scalar ADD: parity added twice", KC,
    SCALAR.sub("#define ADD(a, p, d) ((a) ^ (d))", "#define ADD(a, p, d) ((a) ^ (p) ^ (d))"))
add("scalar IN1: overwrites", KC,
    SCALAR.sub("#define IN1(x, at) x ^= load64_le(in + (at))",
               "#define IN1(x, at) x = load64_le(in + (at))"))
add("scalar IN1: position ignored", KC,
    SCALAR.sub("#define IN1(x, at) x ^= load64_le(in + (at))",
               "#define IN1(x, at) x ^= load64_le(in)"))
add("scalar IN2: second lane from the first position", KC,
    SCALAR.sub("IN1(y, (at) + 8);", "IN1(y, at);"))
add("scalar IN2: second lane into the first", KC,
    SCALAR.sub("IN1(y, (at) + 8);", "IN1(x, (at) + 8);"))
add("scalar IN2: first lane missing", KC, SCALAR.drop("IN1(x, at);"))
add("scalar LAST: suffix of SHAKE always", KC,
    SCALAR.sub("keccak_last_lane(in, at, n, suffix)", "keccak_last_lane(in, at, n, 0x1f)"))
add("scalar OUT1: position ignored", KC,
    SCALAR.sub("keccak_store1(out + (at), x, n)", "keccak_store1(out, x, n)"))
add("scalar OUT2: second lane at the first position", KC,
    SCALAR.sub("OUT1(y, (at) + 8, 8);", "OUT1(y, at, 8);"))
add("scalar OUT2: first lane twice", KC,
    SCALAR.sub("OUT1(y, (at) + 8, 8);", "OUT1(x, (at) + 8, 8);"))
add("scalar OUT2: first lane missing", KC, SCALAR.drop("OUT1(x, at, 8);"))

ANDN = Region(KC, "#define FLIP(lane) (lane)", "KECCAK_ANDN static void keccak_permute_andn(")
add("scalar CHI: no complement", KC, ANDN.sub("((a) ^ (~(b) & (c)))", "((a) ^ ((b) & (c)))"))
add("scalar CHI: or", KC, ANDN.sub("((a) ^ (~(b) & (c)))", "((a) ^ (~(b) | (c)))"))
add("scalar CHI: complement of the other", KC,
    ANDN.sub("((a) ^ (~(b) & (c)))", "((a) ^ ((b) & ~(c)))"))
add("and-not back ends: lanes complemented", KC,
    ANDN.sub("#define FLIP(lane) (lane)", "#define FLIP(lane) (~(lane))"))

# Four states with AVX2.

AVX2 = Region(KC, "// Four states in 256-bit registers", "static void keccak_hash_avx2(")
for constant in ("0x0e0d0c0b0a09080f", "0x0605040302010007", "0x080f0e0d0c0b0a09",
                 "0x0007060504030201"):
    for n in range(2):
        swapped = "0x" + constant[4:6] + constant[2:4] + constant[6:]
        add(f"avx2 shuffle {constant} #{n}: two bytes exchanged", KC,
            AVX2.sub(constant, swapped, n, 2))
        low = constant[:-4] + constant[-2:] + constant[-4:-2]
        add(f"avx2 shuffle {constant} #{n}: low bytes exchanged", KC, AVX2.sub(constant, low, n, 2))
add("avx2 rol: shuffles of 8 and 56 exchanged", KC, AVX2.all(exchanged("n == 8", "n == 56")))
add("avx2 rol: shuffle for 8 used for 10 too", KC,
    AVX2.sub("if (n == 8) {", "if (n == 8 || n == 10) {"))
add("avx2 rol: right shift short by one", KC,
    AVX2.sub("_mm256_srli_epi64(lane, 64 - n)", "_mm256_srli_epi64(lane, 63 - n)"))
add("avx2 rol: left shift only", KC,
    AVX2.sub("_mm256_or_si256(_mm256_slli_epi64(lane, n), _mm256_srli_epi64(lane, 64 - n))",
             "_mm256_slli_epi64(lane, n)"))
add("avx2 rol: shifts exchanged", KC,
    AVX2.sub("_mm256_slli_epi64(lane, n), _mm256_srli_epi64(lane, 64 - n)",
             "_mm256_srli_epi64(lane, n), _mm256_slli_epi64(lane, 64 - n)"))
add("avx2 load2: halves exchanged", KC,
    AVX2.all(exchanged("(const __m128i *)lower)", "(const __m128i *)upper)")))
add("avx2 load2: upper half not placed", KC,
    AVX2.sub("_mm_loadu_si128((const __m128i *)upper), 1);",
             "_mm_loadu_si128((const __m128i *)upper), 0);"))
add("avx2 load2: upper half a copy of the lower", KC,
    AVX2.sub("_mm_loadu_si128((const __m128i *)upper), 1);",
             "_mm_loadu_si128((const __m128i *)lower), 1);"))
LOAD1_AVX2 = "(long long)load64_le(in[3] + at), (long long)load64_le(in[2] + at),"
add("avx2 load1: inputs 2 and 3 exchanged", KC,
    AVX2.sub(LOAD1_AVX2, "(long long)load64_le(in[2] + at), (long long)load64_le(in[3] + at),"))
add("avx2 load1: inputs 0 and 1 exchanged", KC,
    AVX2.sub("(long long)load64_le(in[1] + at), (long long)load64_le(in[0] + at));",
             "(long long)load64_le(in[0] + at), (long long)load64_le(in[1] + at));"))
add("avx2 load1: input 0 from its start", KC,
    AVX2.sub("(long long)load64_le(in[0] + at));", "(long long)load64_le(in[0]));"))
add("avx2 load1: input 3 from its start", KC,
    AVX2.sub("(long long)load64_le(in[3] + at),", "(long long)load64_le(in[3]),"))
add("avx2 load1: input 2 a copy of input 1", KC,
    AVX2.sub("(long long)load64_le(in[2] + at),", "(long long)load64_le(in[1] + at),"))
for j, other in ((3, 2), (2, 1), (1, 0), (0, 1)):
    add(f"avx2 last: input {j} ends as input {other}", KC,
        AVX2.sub("(long long)keccak_last_lane(in[%d], at, n, suffix)" % j,
                 "(long long)keccak_last_lane(in[%d], at, n, suffix)" % other))
add("avx2 last: input 0 without its bytes", KC,
    AVX2.sub("(long long)keccak_last_lane(in[0], at, n, suffix)",
             "(long long)keccak_last_lane(in[0], at, 0, suffix)"))
STORE1_AVX2 = Region(KC, "KECCAK_AVX2 void keccak_store1_avx2(", "\n}\n")
add("avx2 store1: three outputs", KC,
    STORE1_AVX2.sub("for (size_t j = 0; j < 4; j++) {", "for (size_t j = 0; j < 3; j++) {"))
add("avx2 store1: first output skipped", KC,
    STORE1_AVX2.sub("for (size_t j = 0; j < 4; j++) {", "for (size_t j = 1; j < 4; j++) {"))
add("avx2 store1: every output from state 0", KC,
    STORE1_AVX2.sub("memcpy(out[j] + at, lanes + 8 * j, n);", "memcpy(out[j] + at, lanes, n);"))
add("avx2 store1: all into output 0", KC,
    STORE1_AVX2.sub("memcpy(out[j] + at, lanes + 8 * j, n);",
                    "memcpy(out[0] + at, lanes + 8 * j, n);"))
add("avx2 store1: position ignored", KC,
    STORE1_AVX2.sub("memcpy(out[j] + at, lanes + 8 * j, n);", "memcpy(out[j], lanes + 8 * j, n);"))
add("avx2 store1: always a whole lane", KC,
    STORE1_AVX2.sub("memcpy(out[j] + at, lanes + 8 * j, n);",
                    "memcpy(out[j] + at, lanes + 8 * j, 8);"))
add("avx2 store1: states in reverse", KC,
    STORE1_AVX2.sub("memcpy(out[j] + at, lanes + 8 * j, n);",
                    "memcpy(out[j] + at, lanes + 8 * (3 - j), n);"))
STORE2_AVX2 = Region(KC, "KECCAK_AVX2 void keccak_store2_avx2(", "\n}\n")
add("avx2 store2: even and odd outputs exchanged", KC,
    STORE2_AVX2.all(exchanged("unpacklo", "unpackhi")))
add("avx2 store2: lanes exchanged", KC, STORE2_AVX2.all(replaced(("_epi64(x, y)", "_epi64(y, x)"))))
add("avx2 store2: odd outputs a copy of the even", KC,
    STORE2_AVX2.sub("_mm256_unpackhi_epi64(x, y)", "_mm256_unpacklo_epi64(x, y)"))
for j in range(4):
    add(f"avx2 store2: output {j} to the next output", KC,
        STORE2_AVX2.sub("(out[%d] + at)" % j, "(out[%d] + at)" % ((j + 1) % 4)))
    add(f"avx2 store2: output {j} at its start", KC,
        STORE2_AVX2.sub("(out[%d] + at)" % j, "(out[%d])" % j))
add("avx2 store2: output 2 from state 0", KC,
    STORE2_AVX2.sub("_mm256_extracti128_si256(even, 1)", "_mm256_castsi256_si128(even)"))
add("avx2 store2: output 3 from state 1", KC,
    STORE2_AVX2.sub("_mm256_extracti128_si256(odd, 1)", "_mm256_castsi256_si128(odd)"))
add("avx2 store2: output 3 from state 2", KC,
    STORE2_AVX2.sub("_mm256_extracti128_si256(odd, 1)", "_mm256_extracti128_si256(even, 1)"))
add("avx2 store2: output 1 from state 0", KC,
    STORE2_AVX2.sub("_mm256_castsi256_si128(odd)", "_mm256_castsi256_si128(even)"))

add("avx2 SET1: first state only", KC,
    AVX2.sub("_mm256_set1_epi64x((long long)(value))",
             "_mm256_set_epi64x(0, 0, 0, (long long)(value))"))
add("avx2 SET1: all but the first state", KC,
    AVX2.sub("_mm256_set1_epi64x((long long)(value))",
             "_mm256_set_epi64x((long long)(value), (long long)(value), (long long)(value), 0)"))
add("avx2 SET1: all but the last state", KC,
    AVX2.sub("_mm256_set1_epi64x((long long)(value))",
             "_mm256_set_epi64x(0, (long long)(value), (long long)(value), (long long)(value))"))
add("avx2 XOR: or", KC,
    AVX2.sub("#define XOR(a, b) _mm256_xor_si256(a, b)", "#define XOR(a, b) _mm256_or_si256(a, b)"))
add("avx2 XOR5: last operand dropped", KC,
    AVX2.sub("XOR(XOR(XOR(a, b), XOR(c, d)), e)", "XOR(XOR(a, b), XOR(c, d))"))
add("avx2 XOR5: an operand twice", KC,
    AVX2.sub("XOR(XOR(XOR(a, b), XOR(c, d)), e)", "XOR(XOR(XOR(a, b), XOR(c, d)), d)"))
add("avx2 THETA: rotate by two", KC,
    AVX2.sub("#define THETA(p, n) XOR(p, ROL(n, 1))", "#define THETA(p, n) XOR(p, ROL(n, 2))"))
add("avx2 THETA: the other parity rotated", KC,
    AVX2.sub("#define THETA(p, n) XOR(p, ROL(n, 1))", "#define THETA(p, n) XOR(n, ROL(p, 1))"))
add("avx2 THETA: column before dropped", KC,
    AVX2.sub("#define THETA(p, n) XOR(p, ROL(n, 1))", "#define THETA(p, n) ROL(n, 1)"))
add("avx2 ADD: parity instead of the offset", KC,
    AVX2.sub("#define ADD(a, p, d) XOR(a, d)", "#define ADD(a, p, d) XOR(a, p)"))
add("avx2 ADD: parity added twice", KC,
    AVX2.sub("#define ADD(a, p, d) XOR(a, d)", "#define ADD(a, p, d) XOR(XOR(a, p), d)"))
add("avx2 CHI: operands of and-not exchanged", KC,
    AVX2.sub("_mm256_andnot_si256(b, c)", "_mm256_andnot_si256(c, b)"))
add("avx2 CHI: and", KC, AVX2.sub("_mm256_andnot_si256(b, c)", "_mm256_and_si256(b, c)"))
add("avx2 CHI: or", KC,
    AVX2.sub("#define CHI(a, b, c) XOR(a, _mm256_andnot_si256(b, c))",
             "#define CHI(a, b, c) _mm256_or_si256(a, _mm256_andnot_si256(b, c))"))
add("avx2 IN1: overwrites", KC,
    AVX2.sub("#define IN1(x, at) x = XOR(x, keccak_load1_avx2(in, at))",
             "#define IN1(x, at) x = keccak_load1_avx2(in, at)"))
add("avx2 IN1: position ignored", KC,
    AVX2.sub("#define IN1(x, at) x = XOR(x, keccak_load1_avx2(in, at))",
             "#define IN1(x, at) x = XOR(x, keccak_load1_avx2(in, 0))"))
add("avx2 IN2: inputs 0 and 2 exchanged", KC,
    AVX2.sub("keccak_load2_avx2(in[0] + (at), in[2] + (at));",
             "keccak_load2_avx2(in[2] + (at), in[0] + (at));"))
add("avx2 IN2: inputs 1 and 3 exchanged", KC,
    AVX2.sub("keccak_load2_avx2(in[1] + (at), in[3] + (at));",
             "keccak_load2_avx2(in[3] + (at), in[1] + (at));"))
add("avx2 IN2: input 1 a copy of input 0", KC,
    AVX2.sub("keccak_load2_avx2(in[1] + (at), in[3] + (at));",
             "keccak_load2_avx2(in[0] + (at), in[3] + (at));"))
add("avx2 IN2: input 2 from its start", KC,
    AVX2.sub("keccak_load2_avx2(in[0] + (at), in[2] + (at));",
             "keccak_load2_avx2(in[0] + (at), in[2]);"))
add("avx2 IN2: even and odd inputs exchanged", KC,
    AVX2.all(replaced(("_epi64(even, odd)", "_epi64(odd, even)"))))
add("avx2 IN2: lanes exchanged", KC,
    AVX2.all(replaced(("x = XOR(x, _mm256_unpacklo_epi64(even, odd));",
                       "x = XOR(x, _mm256_unpackhi_epi64(even, odd));"),
                      ("y = XOR(y, _mm256_unpackhi_epi64(even, odd));",
                       "y = XOR(y, _mm256_unpacklo_epi64(even, odd));"))))
add("avx2 IN2: second lane a copy of the first", KC,
    AVX2.sub("y = XOR(y, _mm256_unpackhi_epi64(even, odd));",
             "y = XOR(y, _mm256_unpacklo_epi64(even, odd));"))
add("avx2 IN2: second lane overwrites", KC,
    AVX2.sub("y = XOR(y, _mm256_unpackhi_epi64(even, odd));",
             "y = _mm256_unpackhi_epi64(even, odd);"))
add("avx2 IN2: first lane overwrites", KC,
    AVX2.sub("x = XOR(x, _mm256_unpacklo_epi64(even, odd));",
             "x = _mm256_unpacklo_epi64(even, odd);"))
add("avx2 LAST: suffix of SHAKE always", KC,
    AVX2.sub("#define LAST(at, n) keccak_last_avx2(in, at, n, suffix)",
             "#define LAST(at, n) keccak_last_avx2(in, at, n, 0x1f)"), equivalent=SHAKE_ONLY)
add("avx2 LAST: suffix of SHA-3 always", KC,
    AVX2.sub("#define LAST(at, n) keccak_last_avx2(in, at, n, suffix)",
             "#define LAST(at, n) keccak_last_avx2(in, at, n, 0x06)"))
add("avx2 OUT1: position ignored", KC,
    AVX2.sub("#define OUT1(x, at, n) keccak_store1_avx2(out, at, x, n)",
             "#define OUT1(x, at, n) keccak_store1_avx2(out, 0, x, n)"))
add("avx2 OUT2: lanes exchanged", KC,
    AVX2.sub("#define OUT2(x, y, at) keccak_store2_avx2(out, at, x, y)",
             "#define OUT2(x, y, at) keccak_store2_avx2(out, at, y, x)"))
add("avx2 OUT2: position ignored", KC,
    AVX2.sub("#define OUT2(x, y, at) keccak_store2_avx2(out, at, x, y)",
             "#define OUT2(x, y, at) keccak_store2_avx2(out, 0, x, y)"))

# Eight states with AVX-512.

AVX512 = Region(KC, "// Eight states in 512-bit registers", "static void keccak_hash_avx512(")
add("avx512 load2: quarters 1 and 2 exchanged", KC,
    AVX512.all(replaced(("(const __m128i *)q1), 1);", "(const __m128i *)q1), 2);"),
                        ("(const __m128i *)q2), 2);", "(const __m128i *)q2), 1);"))))
add("avx512 load2: quarter 3 into quarter 2", KC,
    AVX512.sub("(const __m128i *)q3), 3);", "(const __m128i *)q3), 2);"))
add("avx512 load2: quarter 0 a copy of quarter 1", KC,
    AVX512.sub("_mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)q0));",
               "_mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)q1));"))
add("avx512 load2: quarter 1 a copy of quarter 0", KC,
    AVX512.sub("_mm_loadu_si128((const __m128i *)q1), 1);",
               "_mm_loadu_si128((const __m128i *)q0), 1);"))
add("avx512 load2: quarter 2 not placed", KC,
    AVX512.drop("lanes = _mm512_inserti64x2(lanes, _mm_loadu_si128((const __m128i *)q2), 2);"))
add("avx512 load2: quarter 3 a copy of quarter 2", KC,
    AVX512.sub("_mm_loadu_si128((const __m128i *)q3), 3);",
               "_mm_loadu_si128((const __m128i *)q2), 3);"))
for a, b in ((7, 6), (5, 4), (3, 2), (1, 0)):
    add(f"avx512 load1: inputs {b} and {a} exchanged", KC,
        AVX512.all(exchanged("load64_le(in[%d] + at)" % a, "load64_le(in[%d] + at)" % b)))
for j in (0, 3, 5, 6):
    add(f"avx512 load1: input {j} from its start", KC,
        AVX512.sub("load64_le(in[%d] + at)" % j, "load64_le(in[%d])" % j))
for j in range(8):
    add(f"avx512 last: input {j} ends as its neighbour", KC,
        AVX512.sub("keccak_last_lane(in[%d], at, n, suffix)" % j,
                   "keccak_last_lane(in[%d], at, n, suffix)" % (j ^ 1)))
add("avx512 last: input 4 without its bytes", KC,
    AVX512.sub("keccak_last_lane(in[4], at, n, suffix)", "keccak_last_lane(in[4], at, 0, suffix)"))
STORE1_AVX512 = Region(KC, "KECCAK_AVX512 void keccak_store1_avx512(", "\n}\n")
add("avx512 store1: seven outputs", KC,
    STORE1_AVX512.sub("for (size_t j = 0; j < 8; j++) {", "for (size_t j = 0; j < 7; j++) {"))
add("avx512 store1: first output skipped", KC,
    STORE1_AVX512.sub("for (size_t j = 0; j < 8; j++) {", "for (size_t j = 1; j < 8; j++) {"))
add("avx512 store1: every output from state 0", KC,
    STORE1_AVX512.sub("memcpy(out[j] + at, lanes + 8 * j, n);", "memcpy(out[j] + at, lanes, n);"))
add("avx512 store1: all into output 0", KC,
    STORE1_AVX512.sub("memcpy(out[j] + at, lanes + 8 * j, n);",
                      "memcpy(out[0] + at, lanes + 8 * j, n);"))
add("avx512 store1: position ignored", KC,
    STORE1_AVX512.sub("memcpy(out[j] + at, lanes + 8 * j, n);",
                      "memcpy(out[j], lanes + 8 * j, n);"))
add("avx512 store1: always a whole lane", KC,
    STORE1_AVX512.sub("memcpy(out[j] + at, lanes + 8 * j, n);",
                      "memcpy(out[j] + at, lanes + 8 * j, 8);"))
add("avx512 store1: states in reverse", KC,
    STORE1_AVX512.sub("memcpy(out[j] + at, lanes + 8 * j, n);",
                      "memcpy(out[j] + at, lanes + 8 * (7 - j), n);"))
STORE2_AVX512 = Region(KC, "KECCAK_AVX512 void keccak_store2_avx512(", "\n}\n")
add("avx512 store2: even and odd outputs exchanged", KC,
    STORE2_AVX512.all(exchanged("unpacklo", "unpackhi")))
add("avx512 store2: lanes exchanged", KC,
    STORE2_AVX512.all(replaced(("_epi64(x, y)", "_epi64(y, x)"))))
add("avx512 store2: odd outputs a copy of the even", KC,
    STORE2_AVX512.sub("_mm512_unpackhi_epi64(x, y)", "_mm512_unpacklo_epi64(x, y)"))
for j in range(8):
    add(f"avx512 store2: output {j} to the next output", KC,
        STORE2_AVX512.sub("(out[%d] + at)" % j, "(out[%d] + at)" % ((j + 1) % 8)))
    add(f"avx512 store2: output {j} at its start", KC,
        STORE2_AVX512.sub("(out[%d] + at)" % j, "(out[%d])" % j))
for half in ("even", "odd"):
    for quarter in (1, 2, 3):
        add(f"avx512 store2: {half} quarter {quarter} from the quarter before", KC,
            STORE2_AVX512.sub("_mm512_extracti64x2_epi64(%s, %d)" % (half, quarter),
                              "_mm512_extracti64x2_epi64(%s, %d)" % (half, quarter - 1)))
        other = "odd" if half == "even" else "even"
        add(f"avx512 store2: {half} quarter {quarter} from the other half", KC,
            STORE2_AVX512.sub("_mm512_extracti64x2_epi64(%s, %d)" % (half, quarter),
                              "_mm512_extracti64x2_epi64(%s, %d)" % (other, quarter)))
add("avx512 store2: output 1 from state 0", KC,
    STORE2_AVX512.sub("_mm512_castsi512_si128(odd)", "_mm512_castsi512_si128(even)"))
add("avx512 store2: output 0 from state 1", KC,
    STORE2_AVX512.sub("_mm512_castsi512_si128(even)", "_mm512_castsi512_si128(odd)"))

add("avx512 SET1: first state only", KC,
    AVX512.sub("_mm512_set1_epi64((long long)(value))",
               "_mm512_set_epi64(0, 0, 0, 0, 0, 0, 0, (long long)(value))"))
add("avx512 SET1: all but the last state", KC,
    AVX512.sub("_mm512_set1_epi64((long long)(value))",
               "_mm512_set_epi64(0, (long long)(value), (long long)(value), (long long)(value), "
               "(long long)(value), (long long)(value), (long long)(value), (long long)(value))"))
add("avx512 SET1: all but state 3", KC,
    AVX512.sub("_mm512_set1_epi64((long long)(value))",
               "_mm512_set_epi64((long long)(value), (long long)(value), (long long)(value), "
               "(long long)(value), 0, (long long)(value), (long long)(value), (long "
               "long)(value))"))
add("avx512 XOR: or", KC,
    AVX512.sub("#define XOR(a, b) _mm512_xor_si512(a, b)",
               "#define XOR(a, b) _mm512_or_si512(a, b)"))
XOR3 = "#define XOR3(a, b, c) _mm512_ternarylogic_epi64(a, b, c, 0x96)"
for table, what in (("0x69", "complemented"), ("0x66", "first operand dropped"),
                    ("0x3c", "last operand dropped"), ("0x5a", "middle operand dropped"),
                    ("0xe8", "majority"), ("0x97", "one entry wrong")):
    add(f"avx512 XOR3: {what}", KC, AVX512.sub(XOR3, XOR3.replace("0x96", table)))
add("avx512 XOR5: last two operands dropped", KC,
    AVX512.sub("#define XOR5(a, b, c, d, e) XOR3(XOR3(a, b, c), d, e)",
               "#define XOR5(a, b, c, d, e) XOR3(a, b, c)"))
add("avx512 XOR5: an operand twice", KC,
    AVX512.sub("#define XOR5(a, b, c, d, e) XOR3(XOR3(a, b, c), d, e)",
               "#define XOR5(a, b, c, d, e) XOR3(XOR3(a, b, c), d, d)"))
add("avx512 ROL: rotates right", KC,
    AVX512.sub("#define ROL(a, n) _mm512_rol_epi64(a, n)",
               "#define ROL(a, n) _mm512_ror_epi64(a, n)"))
add("avx512 ROL: shift only", KC,
    AVX512.sub("#define ROL(a, n) _mm512_rol_epi64(a, n)",
               "#define ROL(a, n) _mm512_slli_epi64(a, n)"))
add("avx512 ROL: halves of a lane rotated", KC,
    AVX512.sub("#define ROL(a, n) _mm512_rol_epi64(a, n)",
               "#define ROL(a, n) _mm512_rol_epi32(a, n)"))
add("avx512 THETA: rotate by two", KC,
    AVX512.sub("#define THETA(p, n) ROL(n, 1)", "#define THETA(p, n) ROL(n, 2)"))
add("avx512 THETA: the other parity rotated", KC,
    AVX512.sub("#define THETA(p, n) ROL(n, 1)", "#define THETA(p, n) ROL(p, 1)"))
add("avx512 THETA: not rotated", KC,
    AVX512.sub("#define THETA(p, n) ROL(n, 1)", "#define THETA(p, n) (n)"))
add("avx512 ADD: parity dropped", KC,
    AVX512.sub("#define ADD(a, p, d) XOR3(a, p, d)", "#define ADD(a, p, d) XOR(a, d)"))
add("avx512 ADD: offset dropped", KC,
    AVX512.sub("#define ADD(a, p, d) XOR3(a, p, d)", "#define ADD(a, p, d) XOR(a, p)"))
add("avx512 ADD: parity twice", KC,
    AVX512.sub("#define ADD(a, p, d) XOR3(a, p, d)", "#define ADD(a, p, d) XOR3(a, p, p)"))
CHI512 = "#define CHI(a, b, c) _mm512_ternarylogic_epi64(a, b, c, 0xd2)"
for table, what in (("0xb4", "complement of the other"), ("0x78", "no complement"),
                    ("0x2d", "complemented"), ("0xd6", "one entry wrong"), ("0x4b", "or")):
    add(f"avx512 CHI: {what}", KC, AVX512.sub(CHI512, CHI512.replace("0xd2", table)))
add("avx512 CHI: operands exchanged", KC,
    AVX512.sub(CHI512, "#define CHI(a, b, c) _mm512_ternarylogic_epi64(a, c, b, 0xd2)"))
add("avx512 IN1: overwrites", KC,
    AVX512.sub("#define IN1(x, at) x = XOR(x, keccak_load1_avx512(in, at))",
               "#define IN1(x, at) x = keccak_load1_avx512(in, at)"))
add("avx512 IN1: position ignored", KC,
    AVX512.sub("#define IN1(x, at) x = XOR(x, keccak_load1_avx512(in, at))",
               "#define IN1(x, at) x = XOR(x, keccak_load1_avx512(in, 0))"))
EVEN512 = "keccak_load2_avx512(in[0] + (at), in[2] + (at), in[4] + (at), in[6] + (at));"
ODD512 = "keccak_load2_avx512(in[1] + (at), in[3] + (at), in[5] + (at), in[7] + (at));"
add("avx512 IN2: inputs 0 and 2 exchanged", KC,
    AVX512.sub(EVEN512,
               "keccak_load2_avx512(in[2] + (at), in[0] + (at), in[4] + (at), in[6] + (at));"))
add("avx512 IN2: inputs 4 and 6 exchanged", KC,
    AVX512.sub(EVEN512,
               "keccak_load2_avx512(in[0] + (at), in[2] + (at), in[6] + (at), in[4] + (at));"))
add("avx512 IN2: inputs 2 and 4 exchanged", KC,
    AVX512.sub(EVEN512,
               "keccak_load2_avx512(in[0] + (at), in[4] + (at), in[2] + (at), in[6] + (at));"))
add("avx512 IN2: inputs 1 and 3 exchanged", KC,
    AVX512.sub(ODD512,
               "keccak_load2_avx512(in[3] + (at), in[1] + (at), in[5] + (at), in[7] + (at));"))
add("avx512 IN2: inputs 5 and 7 exchanged", KC,
    AVX512.sub(ODD512,
               "keccak_load2_avx512(in[1] + (at), in[3] + (at), in[7] + (at), in[5] + (at));"))
add("avx512 IN2: input 5 a copy of input 4", KC,
    AVX512.sub(ODD512,
               "keccak_load2_avx512(in[1] + (at), in[3] + (at), in[4] + (at), in[7] + (at));"))
add("avx512 IN2: input 6 from its start", KC,
    AVX512.sub(EVEN512, "keccak_load2_avx512(in[0] + (at), in[2] + (at), in[4] + (at), in[6]);"))
add("avx512 IN2: even and odd inputs exchanged", KC,
    AVX512.all(replaced(("_epi64(even, odd)", "_epi64(odd, even)"))))
add("avx512 IN2: lanes exchanged", KC,
    AVX512.all(replaced(("x = XOR(x, _mm512_unpacklo_epi64(even, odd));",
                         "x = XOR(x, _mm512_unpackhi_epi64(even, odd));"),
                        ("y = XOR(y, _mm512_unpackhi_epi64(even, odd));",
                         "y = XOR(y, _mm512_unpacklo_epi64(even, odd));"))))
add("avx512 IN2: second lane a copy of the first", KC,
    AVX512.sub("y = XOR(y, _mm512_unpackhi_epi64(even, odd));",
               "y = XOR(y, _mm512_unpacklo_epi64(even, odd));"))
add("avx512 IN2: second lane overwrites", KC,
    AVX512.sub("y = XOR(y, _mm512_unpackhi_epi64(even, odd));",
               "y = _mm512_unpackhi_epi64(even, odd);"))
add("avx512 IN2: first lane overwrites", KC,
    AVX512.sub("x = XOR(x, _mm512_unpacklo_epi64(even, odd));",
               "x = _mm512_unpacklo_epi64(even, odd);"))
add("avx512 LAST: suffix of SHAKE always", KC,
    AVX512.sub("#define LAST(at, n) keccak_last_avx512(in, at, n, suffix)",
               "#define LAST(at, n) keccak_last_avx512(in, at, n, 0x1f)"), equivalent=SHAKE_ONLY)
add("avx512 LAST: suffix of SHA-3 always", KC,
    AVX512.sub("#define LAST(at, n) keccak_last_avx512(in, at, n, suffix)",
               "#define LAST(at, n) keccak_last_avx512(in, at, n, 0x06)"))
add("avx512 OUT1: position ignored", KC,
    AVX512.sub("#define OUT1(x, at, n) keccak_store1_avx512(out, at, x, n)",
               "#define OUT1(x, at, n) keccak_store1_avx512(out, 0, x, n)"))
add("avx512 OUT2: lanes exchanged", KC,
    AVX512.sub("#define OUT2(x, y, at) keccak_store2_avx512(out, at, x, y)",
               "#define OUT2(x, y, at) keccak_store2_avx512(out, at, y, x)"))
add("avx512 OUT2: position ignored", KC,
    AVX512.sub("#define OUT2(x, y, at) keccak_store2_avx512(out, at, x, y)",
               "#define OUT2(x, y, at) keccak_store2_avx512(out, 0, x, y)"))

# The choice of a back end.

PORTABLE = Region(KC,
                  "#if defined(CPU_X86_64)\n\nstatic const struct keccak_backend keccak_portable "
                  "= {", "};")
add("portable: named otherwise", KC, PORTABLE.sub('.name = "portable",', '.name = "avx2",'))
add("portable: permutation compiled for BMI", KC,
    PORTABLE.sub(".permute = keccak_permute_x86_64,", ".permute = keccak_permute_andn,"))
add("portable: hash compiled for BMI", KC,
    PORTABLE.sub(".hash = keccak_hash_x86_64,", ".hash = keccak_hash_andn,"))
TABLE_AVX2 = Region(KC, "static const struct keccak_backend keccak_avx2 = {", "};")
add("avx2 table: named otherwise", KC, TABLE_AVX2.sub('.name = "avx2",', '.name = "avx512",'))
add("avx2 table: permutation without and-not", KC,
    TABLE_AVX2.sub(".permute = keccak_permute_andn,", ".permute = keccak_permute_x86_64,"),
    equivalent=OTHER_CODE)
add("avx2 table: hash without and-not", KC,
    TABLE_AVX2.sub(".hash = keccak_hash_andn,", ".hash = keccak_hash_x86_64,"),
    equivalent=OTHER_CODE)
add("avx2 table: width 8", KC, TABLE_AVX2.sub(".width = 4,", ".width = 8,"))
add("avx2 table: width 2", KC, TABLE_AVX2.sub(".width = 4,", ".width = 2,"))
add("avx2 table: width 3", KC, TABLE_AVX2.sub(".width = 4,", ".width = 3,"))
add("avx2 table: wide code never used", KC, TABLE_AVX2.sub(".width = 4,", ".width = 0,"),
    equivalent=OTHER_CODE)
add("avx2 table: least 0", KC, TABLE_AVX2.sub(".least = 3,", ".least = 0,"))
add("avx2 table: least 1", KC, TABLE_AVX2.sub(".least = 3,", ".least = 1,"), equivalent=WHICH_CODE)
add("avx2 table: least 4", KC, TABLE_AVX2.sub(".least = 3,", ".least = 4,"), equivalent=WHICH_CODE)
TABLE_AVX512 = Region(KC, "static const struct keccak_backend keccak_avx512 = {", "};")
add("avx512 table: named otherwise", KC, TABLE_AVX512.sub('.name = "avx512",', '.name = "avx2",'))
add("avx512 table: width 4", KC, TABLE_AVX512.sub(".width = 8,", ".width = 4,"))
add("avx512 table: width 7", KC, TABLE_AVX512.sub(".width = 8,", ".width = 7,"))
add("avx512 table: least 0", KC, TABLE_AVX512.sub(".least = 3,", ".least = 0,"))
add("avx512 table: least 8", KC, TABLE_AVX512.sub(".least = 3,", ".least = 8,"),
    equivalent=WHICH_CODE)
add("avx512 table: the AVX2 code for eight", KC,
    TABLE_AVX512.sub(".hash_wide = keccak_hash_avx512,", ".hash_wide = keccak_hash_avx2,"))
GENERIC = Region(KC, "#else\n\nstatic const struct keccak_backend keccak_portable = {", "};")
add("generic table: named otherwise", KC, GENERIC.sub('.name = "portable",', '.name = "avx2",'))
SELECT = Region(KC, "static const struct keccak_backend *keccak_select(void)",
                "return &keccak_portable;")
add("select: AVX-512 code with AVX2 alone", KC,
    SELECT.sub("if (features & CPU_AVX512) {", "if (features & CPU_AVX2) {"))
add("select: AVX-512 level runs the AVX2 code", KC,
    SELECT.sub("return &keccak_avx512;", "return &keccak_avx2;"))
add("select: AVX2 level runs the portable code", KC,
    SELECT.sub("return &keccak_avx2;", "return &keccak_portable;"))
add("select: AVX2 level runs the AVX-512 code", KC,
    SELECT.sub("return &keccak_avx2;", "return &keccak_avx512;"))
add("select: always the AVX2 code", KC, SELECT.sub("if (features & CPU_AVX2) {", "if (true) {"))
add("f1600: two permutations", KC,
    K.sub("keccak_select()->permute(state, 0, nullptr, 1);",
          "keccak_select()->permute(state, 0, nullptr, 2);"))

# The functions and their parameters.

add("SHAKE128 rate 160", KC, K.sub("SHAKE128_RATE = 168", "SHAKE128_RATE = 160"))
add("SHAKE128 rate 136", KC, K.sub("SHAKE128_RATE = 168", "SHAKE128_RATE = 136"))
add("SHAKE256 rate 128", KC, K.sub("SHAKE256_RATE = 136", "SHAKE256_RATE = 128"))
add("SHAKE256 rate 168", KC, K.sub("SHAKE256_RATE = 136", "SHAKE256_RATE = 168"))
add("SHA3-256 rate 144", KC, K.sub("SHA3_256_RATE = 136", "SHA3_256_RATE = 144"))
add("SHA3-256 rate 72", KC, K.sub("SHA3_256_RATE = 136", "SHA3_256_RATE = 72"))
add("SHA3-512 rate 64", KC, K.sub("SHA3_512_RATE = 72", "SHA3_512_RATE = 64"))
add("SHA3-512 rate 136", KC, K.sub("SHA3_512_RATE = 72", "SHA3_512_RATE = 136"))
add("SHAKE suffix of SHA-3", KC, K.sub("SHAKE_SUFFIX = 0x1f", "SHAKE_SUFFIX = 0x06"))
add("SHAKE suffix 0x0f", KC, K.sub("SHAKE_SUFFIX = 0x1f", "SHAKE_SUFFIX = 0x0f"))
add("SHA-3 suffix of SHAKE", KC, K.sub("SHA3_SUFFIX = 0x06", "SHA3_SUFFIX = 0x1f"))
add("SHA-3 suffix 0x02", KC, K.sub("SHA3_SUFFIX = 0x06", "SHA3_SUFFIX = 0x02"))
add("SHA-3 suffix of Keccak", KC, K.sub("SHA3_SUFFIX = 0x06", "SHA3_SUFFIX = 0x01"))

S128 = "keccak_hash(out, out_len, in, in_len, SHAKE128_RATE, SHAKE_SUFFIX);"
S256 = "keccak_hash(out, out_len, in, in_len, SHAKE256_RATE, SHAKE_SUFFIX);"
H256 = "keccak_hash(out, 32, in, in_len, SHA3_256_RATE, SHA3_SUFFIX);"
H512 = "keccak_hash(out, 64, in, in_len, SHA3_512_RATE, SHA3_SUFFIX);"
add("shake128: rate of shake256", KC, K.sub(S128, S128.replace("SHAKE128_RATE", "SHAKE256_RATE")))
add("shake128: suffix of SHA-3", KC, K.sub(S128, S128.replace("SHAKE_SUFFIX", "SHA3_SUFFIX")))
add("shake128: one byte more", KC, K.sub(S128, S128.replace("out_len,", "out_len + 1,")))
add("shake128: one input byte less", KC,
    K.sub(S128, S128.replace("in_len,", "in_len - (in_len != 0),")))
add("shake256: rate of shake128", KC, K.sub(S256, S256.replace("SHAKE256_RATE", "SHAKE128_RATE")))
add("shake256: suffix of SHA-3", KC, K.sub(S256, S256.replace("SHAKE_SUFFIX", "SHA3_SUFFIX")))
add("shake256: one byte more", KC, K.sub(S256, S256.replace("out_len,", "out_len + 1,")))
add("shake256: one byte less", KC,
    K.sub(S256, S256.replace("out_len,", "out_len - (out_len != 0),")))
add("shake256: one input byte less", KC,
    K.sub(S256, S256.replace("in_len,", "in_len - (in_len != 0),")))
add("sha3-256: 31 bytes", KC, K.sub(H256, H256.replace("32", "31")))
add("sha3-256: 33 bytes", KC, K.sub(H256, H256.replace("32", "33")))
add("sha3-256: suffix of SHAKE", KC, K.sub(H256, H256.replace("SHA3_SUFFIX", "SHAKE_SUFFIX")))
add("sha3-256: rate of sha3-512", KC, K.sub(H256, H256.replace("SHA3_256_RATE", "SHA3_512_RATE")))
add("sha3-512: 63 bytes", KC, K.sub(H512, H512.replace("64", "63")))
add("sha3-512: 65 bytes", KC, K.sub(H512, H512.replace("64", "65")))
add("sha3-512: suffix of SHAKE", KC, K.sub(H512, H512.replace("SHA3_SUFFIX", "SHAKE_SUFFIX")))
add("sha3-512: rate of sha3-256", KC, K.sub(H512, H512.replace("SHA3_512_RATE", "SHA3_256_RATE")))

B128 = "keccak_batch(out, out_len, in, in_len, count, SHAKE128_RATE, SHAKE_SUFFIX);"
B256 = "keccak_batch(out, out_len, in, in_len, count, SHAKE256_RATE, SHAKE_SUFFIX);"
add("shake128 batch: rate of shake256", KC,
    K.sub(B128, B128.replace("SHAKE128_RATE", "SHAKE256_RATE")))
add("shake128 batch: suffix of SHA-3", KC, K.sub(B128, B128.replace("SHAKE_SUFFIX", "SHA3_SUFFIX")))
add("shake128 batch: last input not hashed", KC,
    K.sub(B128, B128.replace("count,", "count - (count != 0),")))
add("shake128 batch: one byte more", KC, K.sub(B128, B128.replace("out_len,", "out_len + 1,")))
add("shake256 batch: rate of shake128", KC,
    K.sub(B256, B256.replace("SHAKE256_RATE", "SHAKE128_RATE")))
add("shake256 batch: suffix of SHA-3", KC, K.sub(B256, B256.replace("SHAKE_SUFFIX", "SHA3_SUFFIX")))
add("shake256 batch: last input not hashed", KC,
    K.sub(B256, B256.replace("count,", "count - (count != 0),")))
add("shake256 batch: one input byte less", KC,
    K.sub(B256, B256.replace("in_len,", "in_len - (in_len != 0),")))

# A state in memory, addressed by byte.

XORIN = Region(KC, "static void keccak_xor_in(", "\n}\n")
COPYOUT = Region(KC, "static void keccak_copy_out(", "\n}\n")
BYTE_IN = "state[offset / 8] ^= (uint64_t)*data++ << (8 * (offset % 8));"
BYTE_OUT = "*out++ = (uint8_t)(state[offset / 8] >> (8 * (offset % 8)));"
for n, where in enumerate(("head", "tail")):
    add(f"xor_in {where}: shift wraps at four bytes", KC,
        XORIN.sub(BYTE_IN, BYTE_IN.replace("offset % 8", "offset % 4"), n, 2))
    add(f"xor_in {where}: no shift", KC,
        XORIN.sub(BYTE_IN, BYTE_IN.replace(" << (8 * (offset % 8))", ""), n, 2))
    add(f"xor_in {where}: lane of the next byte", KC,
        XORIN.sub(BYTE_IN, BYTE_IN.replace("offset / 8", "(offset + 1) / 8"), n, 2),
        equivalent=SAME_LANE if n == 1 else None)
    add(f"xor_in {where}: overwrites", KC, XORIN.sub(BYTE_IN, BYTE_IN.replace("^=", "="), n, 2))
    add(f"xor_in {where}: data not advanced", KC,
        XORIN.sub(BYTE_IN, BYTE_IN.replace("*data++", "*data"), n, 2))
    add(f"copy_out {where}: shift wraps at four bytes", KC,
        COPYOUT.sub(BYTE_OUT, BYTE_OUT.replace("offset % 8", "offset % 4"), n, 2))
    add(f"copy_out {where}: no shift", KC,
        COPYOUT.sub(BYTE_OUT, BYTE_OUT.replace(" >> (8 * (offset % 8))", ""), n, 2))
    add(f"copy_out {where}: lane of the next byte", KC,
        COPYOUT.sub(BYTE_OUT, BYTE_OUT.replace("offset / 8", "(offset + 1) / 8"), n, 2),
        equivalent=SAME_LANE if n == 1 else None)
    add(f"copy_out {where}: out not advanced", KC,
        COPYOUT.sub(BYTE_OUT, BYTE_OUT.replace("*out++", "*out"), n, 2))

HEAD = "for (; len != 0 && offset % 8 != 0; offset++, len--) {"
TAIL_LOOP = "for (; len != 0; offset++, len--) {"
for name, region in (("xor_in", XORIN), ("copy_out", COPYOUT)):
    add(f"{name} head: runs with no bytes left", KC,
        region.sub(HEAD, "for (; offset % 8 != 0; offset++, len--) {"))
    add(f"{name} head: never runs", KC, region.sub(HEAD, "for (; false; offset++, len--) {"))
    add(f"{name} head: offset not advanced", KC,
        region.sub(HEAD, "for (; len != 0 && offset % 8 != 0; len--) {"))
    add(f"{name} head: runs on a lane boundary", KC,
        region.sub(HEAD, "for (; len != 0 && offset % 8 != 7; offset++, len--) {"))
    add(f"{name} tail: offset not advanced", KC, region.sub(TAIL_LOOP, "for (; len != 0; len--) {"))
    add(f"{name} tail: last byte left", KC,
        region.sub(TAIL_LOOP, "for (; len > 1; offset++, len--) {"))

LANES_IN = "for (; len >= 8; offset += 8, len -= 8, data += 8) {"
add("xor_in lanes: overwrites", KC,
    XORIN.sub("state[offset / 8] ^= load64_le(data);", "state[offset / 8] = load64_le(data);"))
add("xor_in lanes: the next lane", KC,
    XORIN.sub("state[offset / 8] ^= load64_le(data);", "state[offset / 8 + 1] ^= load64_le(data);"))
add("xor_in lanes: data not advanced", KC,
    XORIN.sub(LANES_IN, "for (; len >= 8; offset += 8, len -= 8) {"))
add("xor_in lanes: offset not advanced", KC,
    XORIN.sub(LANES_IN, "for (; len >= 8; len -= 8, data += 8) {"))
add("xor_in lanes: never whole lanes", KC,
    XORIN.sub(LANES_IN, "for (; false; offset += 8, len -= 8, data += 8) {"), equivalent=BY_BYTES)
add("xor_in lanes: last whole lane by bytes", KC,
    XORIN.sub(LANES_IN, "for (; len > 8; offset += 8, len -= 8, data += 8) {"), equivalent=BY_BYTES)
add("xor_in lanes: seven bytes as a lane", KC,
    XORIN.sub(LANES_IN, "for (; len >= 7; offset += 8, len -= len < 8 ? len : 8, data += 8) {"))
LANES_OUT = "for (; len >= 8; offset += 8, len -= 8, out += 8) {"
add("copy_out lanes: the next lane", KC,
    COPYOUT.sub("store64_le(out, state[offset / 8]);", "store64_le(out, state[offset / 8 + 1]);"))
add("copy_out lanes: out not advanced", KC,
    COPYOUT.sub(LANES_OUT, "for (; len >= 8; offset += 8, len -= 8) {"))
add("copy_out lanes: offset not advanced", KC,
    COPYOUT.sub(LANES_OUT, "for (; len >= 8; len -= 8, out += 8) {"))
add("copy_out lanes: never whole lanes", KC,
    COPYOUT.sub(LANES_OUT, "for (; false; offset += 8, len -= 8, out += 8) {"), equivalent=BY_BYTES)
add("copy_out lanes: last whole lane by bytes", KC,
    COPYOUT.sub(LANES_OUT, "for (; len > 8; offset += 8, len -= 8, out += 8) {"),
    equivalent=BY_BYTES)
add("copy_out lanes: one lane too many", KC,
    COPYOUT.sub(LANES_OUT, "for (; len >= 1; offset += 8, len -= len < 8 ? len : 8, out += 8) {"))

# The sponge kept between calls.

INIT128 = "{.rate = SHAKE128_RATE, .suffix = SHAKE_SUFFIX};"
INIT256 = "{.rate = SHAKE256_RATE, .suffix = SHAKE_SUFFIX};"
add("init shake128: rate of shake256", KC,
    K.sub(INIT128, INIT128.replace("SHAKE128_RATE", "SHAKE256_RATE")))
add("init shake128: suffix of SHA-3", KC,
    K.sub(INIT128, INIT128.replace("SHAKE_SUFFIX", "SHA3_SUFFIX")))
add("init shake256: rate of shake128", KC,
    K.sub(INIT256, INIT256.replace("SHAKE256_RATE", "SHAKE128_RATE")))
add("init shake256: suffix of SHA-3", KC,
    K.sub(INIT256, INIT256.replace("SHAKE_SUFFIX", "SHA3_SUFFIX")))
add("init shake256: state left as it was", KC,
    K.sub("*sponge = (struct keccak)" + INIT256,
          "sponge->rate = SHAKE256_RATE, sponge->suffix = SHAKE_SUFFIX, sponge->offset = 0, "
          "sponge->squeezing = false;"))
add("init shake128: offset left as it was", KC,
    K.sub("*sponge = (struct keccak)" + INIT128,
          "memset(sponge->state, 0, sizeof sponge->state), sponge->rate = SHAKE128_RATE, "
          "sponge->suffix = SHAKE_SUFFIX, sponge->squeezing = false;"))
add("init shake128: left squeezing", KC,
    K.sub("*sponge = (struct keccak)" + INIT128,
          "memset(sponge->state, 0, sizeof sponge->state), sponge->rate = SHAKE128_RATE, "
          "sponge->suffix = SHAKE_SUFFIX, sponge->offset = 0;"))

ABSORBFN = Region(KC, "void keccak_absorb(struct keccak *sponge", "\n}\n")
COMPLETE = "if (offset != 0 && len >= rate - offset) {"
add("absorb: first block through the state in memory", KC,
    ABSORBFN.sub(COMPLETE, "if (len >= rate - offset) {"),
    equivalent="with no block in progress, a whole block then goes through the state in memory "
               "and not straight into the permutation, to the same effect")
add("absorb: a block filled exactly is left unpermuted", KC,
    ABSORBFN.sub(COMPLETE, "if (offset != 0 && len > rate - offset) {"))
add("absorb: block completed one byte early", KC,
    ABSORBFN.sub(COMPLETE, "if (offset != 0 && len >= rate - offset - 1) {"))
add("absorb: block in progress never completed", KC, ABSORBFN.sub(COMPLETE, "if (false) {"))
add("absorb: last byte of a completed block missing", KC,
    ABSORBFN.sub("keccak_xor_in(sponge->state, offset, data, room);",
                 "keccak_xor_in(sponge->state, offset, data, room - 1);"))
add("absorb: completed block absorbed from its start", KC,
    ABSORBFN.sub("keccak_xor_in(sponge->state, offset, data, room);",
                 "keccak_xor_in(sponge->state, 0, data, room);"))
add("absorb: completed block not permuted", KC,
    ABSORBFN.drop("backend->permute(sponge->state, 0, nullptr, 1);"))
add("absorb: data not advanced past a completed block", KC, ABSORBFN.drop("data += room;"))
add("absorb: length not reduced by a completed block", KC, ABSORBFN.drop("len -= room;"))
add("absorb: offset not reset", KC, ABSORBFN.drop("offset = 0;"))
add("absorb: one whole block left unpermuted", KC,
    ABSORBFN.sub("if (len >= rate) {", "if (len > rate) {"))
add("absorb: whole blocks byte by byte", KC, ABSORBFN.sub("if (len >= rate) {", "if (false) {"))
add("absorb: one whole block less", KC,
    ABSORBFN.sub("const size_t blocks = len / rate;",
                 "const size_t blocks = len / rate - (len / rate > 1);"))
add("absorb: one whole block always", KC,
    ABSORBFN.sub("backend->permute(sponge->state, rate / 8, data, blocks);",
                 "backend->permute(sponge->state, rate / 8, data, 1);"))
add("absorb: whole blocks a lane short", KC,
    ABSORBFN.sub("backend->permute(sponge->state, rate / 8, data, blocks);",
                 "backend->permute(sponge->state, rate / 8 - 1, data, blocks);"))
add("absorb: whole blocks a lane long", KC,
    ABSORBFN.sub("backend->permute(sponge->state, rate / 8, data, blocks);",
                 "backend->permute(sponge->state, rate / 8 + 1, data, blocks);"))
add("absorb: data not advanced past whole blocks", KC, ABSORBFN.drop("data += blocks * rate;"))
add("absorb: length not reduced by whole blocks", KC, ABSORBFN.drop("len -= blocks * rate;"))
add("absorb: tail absorbed from the start of the block", KC,
    ABSORBFN.sub("keccak_xor_in(sponge->state, offset, data, len);",
                 "keccak_xor_in(sponge->state, 0, data, len);"))
add("absorb: tail not absorbed", KC,
    ABSORBFN.drop("keccak_xor_in(sponge->state, offset, data, len);"))
add("absorb: offset forgets earlier bytes", KC,
    ABSORBFN.sub("sponge->offset = (uint8_t)(offset + len);", "sponge->offset = (uint8_t)len;"))
add("absorb: offset not stored", KC, ABSORBFN.drop("sponge->offset = (uint8_t)(offset + len);"))

SQUEEZEFN = Region(KC, "void keccak_squeeze(struct keccak *sponge", "\n}\n")
SUFFIX_IN = "sponge->state[offset / 8] ^= (uint64_t)sponge->suffix << (8 * (offset % 8));"
BIT_IN = "sponge->state[(rate - 1) / 8] ^= UINT64_C(0x80) << (8 * ((rate - 1) % 8));"
add("squeeze: suffix not shifted", KC,
    SQUEEZEFN.sub(SUFFIX_IN, "sponge->state[offset / 8] ^= (uint64_t)sponge->suffix;"))
add("squeeze: suffix one byte late", KC,
    SQUEEZEFN.sub(SUFFIX_IN,
                  "sponge->state[(offset + 1) / 8] ^= (uint64_t)sponge->suffix << (8 * ((offset "
                  "+ 1) % 8));"))
add("squeeze: suffix at the start of the block", KC,
    SQUEEZEFN.sub(SUFFIX_IN, "sponge->state[0] ^= (uint64_t)sponge->suffix;"))
add("squeeze: suffix overwrites", KC, SQUEEZEFN.sub(SUFFIX_IN, SUFFIX_IN.replace("^=", "=")))
add("squeeze: suffix of SHA-3", KC,
    SQUEEZEFN.sub(SUFFIX_IN, SUFFIX_IN.replace("sponge->suffix", "0x06")))
add("squeeze: no suffix", KC, SQUEEZEFN.drop(SUFFIX_IN))
add("squeeze: final bit 0x40", KC, SQUEEZEFN.sub(BIT_IN, BIT_IN.replace("0x80", "0x40")))
add("squeeze: no final bit", KC, SQUEEZEFN.drop(BIT_IN))
add("squeeze: final bit one byte early", KC,
    SQUEEZEFN.sub(BIT_IN,
                  "sponge->state[(rate - 2) / 8] ^= UINT64_C(0x80) << (8 * ((rate - 2) % 8));"))
add("squeeze: final bit one byte late", KC,
    SQUEEZEFN.sub(BIT_IN, "sponge->state[rate / 8] ^= UINT64_C(0x80) << (8 * (rate % 8));"))
add("squeeze: final bit overwrites", KC, SQUEEZEFN.sub(BIT_IN, BIT_IN.replace("^=", "=")))
add("squeeze: pads again on every call", KC, SQUEEZEFN.drop("sponge->squeezing = true;"))
add("squeeze: never pads", KC, SQUEEZEFN.sub("if (!sponge->squeezing) {", "if (false) {"))
add("squeeze: output before the first permutation", KC, SQUEEZEFN.drop("offset = rate;"))
add("squeeze: permutes one byte early", KC,
    SQUEEZEFN.sub("if (offset == rate) {", "if (offset == rate - 1) {"))
add("squeeze: permutes on every pass", KC, SQUEEZEFN.sub("if (offset == rate) {", "if (true) {"))
add("squeeze: never permutes", KC,
    SQUEEZEFN.drop("backend->permute(sponge->state, 0, nullptr, 1);"))
add("squeeze: two permutations per block", KC,
    SQUEEZEFN.sub("backend->permute(sponge->state, 0, nullptr, 1);",
                  "backend->permute(sponge->state, 0, nullptr, 2);"))
add("squeeze: offset not reset", KC, SQUEEZEFN.drop("offset = 0;"))
AVAILABLE = "const size_t available = len < rate - offset ? len : rate - offset;"
add("squeeze: reads past the rate", KC,
    SQUEEZEFN.sub(AVAILABLE, "const size_t available = len < rate ? len : rate;"))
add("squeeze: one byte short of the rate", KC,
    SQUEEZEFN.sub(AVAILABLE,
                  "const size_t available = len < rate - offset - 1 ? len : rate - offset > 1 ? "
                  "rate - offset - 1 : 1;"),
    equivalent="the output is copied in other pieces, and is the same bytes")
add("squeeze: always from the start of the block", KC,
    SQUEEZEFN.sub("keccak_copy_out(sponge->state, offset, out, available);",
                  "keccak_copy_out(sponge->state, 0, out, available);"))
add("squeeze: output not advanced", KC, SQUEEZEFN.drop("out += available;"))
add("squeeze: offset not advanced", KC, SQUEEZEFN.drop("offset += available;"))
add("squeeze: offset not stored", KC, SQUEEZEFN.drop("sponge->offset = (uint8_t)offset;"))
add("squeeze: offset stored as zero", KC,
    SQUEEZEFN.sub("sponge->offset = (uint8_t)offset;", "sponge->offset = 0;"))

# Many inputs at once.

BATCH = Region(KC, "static void keccak_batch(", "\n}\n")
add("batch: wide code without a wide back end", KC, BATCH.sub("if (width != 0) {", "if (true) {"))
add("batch: wide code never used", KC, BATCH.sub("if (width != 0) {", "if (false) {"),
    equivalent=OTHER_CODE)
GROUPS = "for (; count - done >= width; done += width) {"
add("batch: last whole group through the copies", KC,
    BATCH.sub(GROUPS, "for (; count - done > width; done += width) {"),
    equivalent="a group of as many inputs as the lanes hold needs no copy, and is hashed by the "
               "same code")
add("batch: groups overlap", KC,
    BATCH.sub(GROUPS, "for (; count - done >= width; done += width - 1) {"))
add("batch: a group short of an input taken whole", KC,
    BATCH.sub(GROUPS,
              "for (; count - done >= width - 1; done += count - done < width ? count - done : "
              "width) {"))
WIDE = "backend->hash_wide(out + done, out_len, in + done, in_len, rate, suffix);"
add("batch: groups all into the first outputs", KC,
    BATCH.sub(WIDE, WIDE.replace("out + done", "out")))
add("batch: groups all from the first inputs", KC, BATCH.sub(WIDE, WIDE.replace("in + done", "in")))
add("batch: groups one output late", KC,
    BATCH.sub(WIDE, WIDE.replace("out + done", "out + done + (count - done > width)")))
REST = "if (count - done >= backend->least) {"
add("batch: rest through the copies only above the least", KC,
    BATCH.sub(REST, "if (count - done > backend->least) {"), equivalent=WHICH_CODE)
add("batch: rest through the copies whatever is left", KC, BATCH.sub(REST, "if (count != done) {"),
    equivalent=WHICH_CODE)
add("batch: copies with nothing left", KC, BATCH.sub(REST, "if (true) {"))
add("batch: rest never through the copies", KC, BATCH.sub(REST, "if (false) {"),
    equivalent=WHICH_CODE)
FILL = "for (size_t j = 0; j < width; j++) {"
add("batch: group of the rest not filled", KC,
    BATCH.sub(FILL, "for (size_t j = 0; j < count - done; j++) {"))
add("batch: group of the rest one short", KC,
    BATCH.sub(FILL, "for (size_t j = 0; j < width - 1; j++) {"))
PICK = "const size_t k = done + j < count ? done + j : count - 1;"
add("batch: group of the rest reads past the count", KC,
    BATCH.sub(PICK, "const size_t k = done + j;"))
add("batch: copies of the first of the rest", KC,
    BATCH.sub(PICK, "const size_t k = done + j < count ? done + j : done;"),
    equivalent="any input of the rest can fill the group: its output is written once more, with "
               "the same bytes")
add("batch: copies of input 0", KC,
    BATCH.sub(PICK, "const size_t k = done + j < count ? done + j : 0;"))
add("batch: copies of the input past the last", KC,
    BATCH.sub(PICK, "const size_t k = done + j < count ? done + j : count;"))
add("batch: last of the rest replaced by a copy", KC,
    BATCH.sub(PICK, "const size_t k = done + j + 1 < count ? done + j : count - 2;"))
add("batch: outputs of the rest from the start", KC,
    BATCH.sub("group_out[j] = out[k];", "group_out[j] = out[k - done];"))
add("batch: inputs of the rest from the start", KC,
    BATCH.sub("group_in[j] = in[k];", "group_in[j] = in[k - done];"))
add("batch: rest hashed again one by one", KC, BATCH.drop("done = count;"))
add("batch: rest not hashed by the wide code", KC,
    BATCH.drop("backend->hash_wide(group_out, out_len, group_in, in_len, rate, suffix);"))
ONE = "backend->hash(out[done], out_len, in[done], in_len, rate, suffix);"
add("batch: one by one always input 0", KC, BATCH.sub(ONE, ONE.replace("in[done]", "in[0]")))
add("batch: one by one always output 0", KC, BATCH.sub(ONE, ONE.replace("out[done]", "out[0]")))
add("batch: last one by one left", KC,
    BATCH.sub("for (; done < count; done++) {", "for (; done + 1 < count; done++) {"))
add("batch: nothing one by one", KC,
    BATCH.sub("for (; done < count; done++) {", "for (; false; done++) {"))

# The assertions that guard a sponge against misuse.

RATE = "    assert(rate == SHAKE128_RATE || rate == SHAKE256_RATE);\n"
for n, function in enumerate(("keccak_absorb", "keccak_squeeze")):
    add(f"{function}: rate not asserted", KC, K.sub(RATE, "", n, 2))
    add(f"{function}: rate asserted to be both", KC, K.sub(RATE, RATE.replace("||", "&&"), n, 2))
    add(f"{function}: only the rate of SHAKE256 asserted", KC,
        K.sub(RATE, "    assert(rate == SHAKE256_RATE);\n", n, 2))
    add(f"{function}: only the rate of SHAKE128 asserted", KC,
        K.sub(RATE, "    assert(rate == SHAKE128_RATE);\n", n, 2))
SQUEEZING = "    assert(!sponge->squeezing);\n"
add("keccak_absorb: squeezing not asserted", KC, K.sub(SQUEEZING, ""))
add("keccak_absorb: squeezing asserted", KC, K.sub(SQUEEZING, "    assert(sponge->squeezing);\n"))

# KMAC256: the encodings of lengths, the blocks before the message and the
# length after it.

UNREACHABLE = ("a number of 2^56 or more is the length in bits of 2^53 bytes, which no test can "
               "bring, and this is what guards the shift of such a number")
ENCODE = Region(KC, "static size_t keccak_encode(", "\n}\n")
MORE = "while (count < 8 && value >> (8 * count) != 0) {"
add("encode: one byte for any number", KC, ENCODE.sub(MORE, "while (false) {"))
add("encode: two bytes at least", KC, ENCODE.sub("size_t count = 1;", "size_t count = 2;"))
add("encode: a byte more than holds the number", KC,
    ENCODE.sub(MORE, "while (count < 8 && value >> (8 * count - 8) != 0) {"))
add("encode: a byte less from 2^15 on", KC,
    ENCODE.sub(MORE, "while (count < 8 && value >> (8 * count + 1) != 0) {"))
add("encode: at most seven bytes", KC, ENCODE.sub(MORE, MORE.replace("count < 8", "count < 7")),
    UNREACHABLE)
add("encode: no limit to the bytes", KC, ENCODE.sub(MORE, MORE.replace("count < 8 && ", "")),
    UNREACHABLE)
add("encode: the least significant byte first", KC,
    ENCODE.sub("(uint8_t)(value >> (8 * (count - 1 - i)));", "(uint8_t)(value >> (8 * i));"))
add("encode: the bytes one place down", KC,
    ENCODE.sub("(uint8_t)(value >> (8 * (count - 1 - i)));",
               "(uint8_t)(value >> (8 * (count - i)));"))
add("encode: the count on the other side of the bytes", KC,
    ENCODE.sub("out[(count_last ? 0 : 1) + i]", "out[(count_last ? 1 : 0) + i]"))
add("encode: the count always first", KC,
    ENCODE.sub("out[count_last ? count : 0] = (uint8_t)count;", "out[0] = (uint8_t)count;"))
add("encode: the count always last", KC,
    ENCODE.sub("out[count_last ? count : 0] = (uint8_t)count;", "out[count] = (uint8_t)count;"))
add("encode: the count one more", KC,
    ENCODE.sub("out[count_last ? count : 0] = (uint8_t)count;",
               "out[count_last ? count : 0] = (uint8_t)(count + 1);"))
add("encode: the count not written", KC,
    ENCODE.drop("out[count_last ? count : 0] = (uint8_t)count;"))
add("encode: the count not in the length", KC,
    ENCODE.sub("return count + 1;", "return count;"))
add("encode: a byte more in the length", KC, ENCODE.sub("return count + 1;", "return count + 2;"))

STRING = Region(KC, "static void keccak_absorb_string(", "\n}\n")
LENGTH = "keccak_absorb(sponge, encoded, keccak_encode(encoded, (uint64_t)len * 8, false));"
add("string: its length in bytes", KC, STRING.sub(LENGTH, LENGTH.replace("len * 8", "len")))
add("string: its length after its bytes of length", KC,
    STRING.sub(LENGTH, LENGTH.replace("false", "true")))
add("string: no length", KC, STRING.drop(LENGTH))
add("string: no string", KC, STRING.drop("keccak_absorb(sponge, string, len);"))
add("string: the string before its length", KC,
    STRING.all(exchanged(LENGTH, "keccak_absorb(sponge, string, len);")))
add("string: a byte less of it", KC,
    STRING.sub("keccak_absorb(sponge, string, len);",
               "keccak_absorb(sponge, string, len - (len != 0));"))
add("string: its length not asserted", KC,
    STRING.drop("assert((uint64_t)len <= UINT64_MAX / 8);"),
    "a string of 2^61 bytes, whose length in bits has no 64 of them, cannot be had in a test")

PAD = Region(KC, "static void keccak_bytepad_begin(", "static void keccak_cshake256(")
WIDTH = "keccak_absorb(sponge, encoded, keccak_encode(encoded, sponge->rate, false));"
add("bytepad: the length of a block in bits", KC,
    PAD.sub(WIDTH, WIDTH.replace("sponge->rate", "sponge->rate * 8")))
add("bytepad: the length of a block of SHAKE128", KC,
    PAD.sub(WIDTH, WIDTH.replace("sponge->rate", "SHAKE128_RATE")))
add("bytepad: the length of a block after its count", KC,
    PAD.sub(WIDTH, WIDTH.replace("false", "true")))
add("bytepad: no length of a block", KC, PAD.drop(WIDTH))
FILL = "if (sponge->offset != 0) {"
ZEROS = "keccak_absorb(sponge, zeros, (size_t)sponge->rate - sponge->offset);"
add("bytepad: a block of zeros after a full one", KC, PAD.sub(FILL, "if (true) {"))
add("bytepad: no zeros", KC, PAD.sub(FILL, "if (false) {"))
add("bytepad: zeros after a full block only", KC, PAD.sub(FILL, "if (sponge->offset == 0) {"))
add("bytepad: a zero short", KC,
    PAD.sub(ZEROS, ZEROS.replace("sponge->offset);", "sponge->offset - 1);")))
add("bytepad: one zero", KC, PAD.sub(ZEROS, "keccak_absorb(sponge, zeros, 1);"))
add("bytepad: zeros that are not", KC,
    PAD.sub("static const uint8_t zeros[SHAKE256_RATE] = {0};",
            "static const uint8_t zeros[SHAKE256_RATE] = {[SHAKE256_RATE - 1] = 1};"),
    "the block that the zeros fill has at least the two bytes of its length and the two of an "
    "empty string before them, so the last of 136 zeros is never among those taken")

# The first block of cSHAKE256, which KMAC256 starts with as well.
FIRST = Region(KC, "static void keccak_cshake256(", "\n}\n")
START = "*sponge = (struct keccak){.rate = SHAKE256_RATE, .suffix = CSHAKE_SUFFIX};"
NAME = "keccak_absorb_string(sponge, name, name_len);"
CUSTOM = "keccak_absorb_string(sponge, custom, custom_len);"
add("cSHAKE: the bits of SHAKE at the end", KC,
    FIRST.sub(START, START.replace("CSHAKE_SUFFIX", "SHAKE_SUFFIX")))
add("cSHAKE: the bits of SHA-3 at the end", KC,
    FIRST.sub(START, START.replace("CSHAKE_SUFFIX", "SHA3_SUFFIX")))
add("cSHAKE: the blocks of SHAKE128", KC,
    FIRST.sub(START, START.replace("SHAKE256_RATE", "SHAKE128_RATE")))
add("cSHAKE: a letter less of the name", KC,
    FIRST.sub(NAME, NAME.replace("name_len", "name_len - (name_len != 0)")))
add("cSHAKE: no name", KC, FIRST.sub(NAME, NAME.replace("name_len", "0")))
add("cSHAKE: the name left out", KC, FIRST.drop(NAME))
add("cSHAKE: the customization string left out", KC, FIRST.drop(CUSTOM))
add("cSHAKE: an empty customization string", KC,
    FIRST.sub(CUSTOM, CUSTOM.replace("custom_len", "0")))
add("cSHAKE: a byte less of the customization string", KC,
    FIRST.sub(CUSTOM, CUSTOM.replace("custom_len", "custom_len - (custom_len != 0)")))
add("cSHAKE: the customization string before the name", KC, FIRST.all(exchanged(NAME, CUSTOM)))
add("cSHAKE: the first block not begun", KC, FIRST.drop("keccak_bytepad_begin(sponge);"))
add("cSHAKE: the first block not filled", KC, FIRST.drop("keccak_bytepad_end(sponge);"))
add("cSHAKE: the sponge not started", KC, FIRST.drop(START))

NAMED = Region(KC, "void cshake256_init(", "\n}\n")
PLAIN = "if (custom_len == 0) {"
BEGIN = "keccak_cshake256(sponge, nullptr, 0, custom, custom_len);"
add("cshake: SHAKE256 whatever the string", KC, NAMED.sub(PLAIN, "if (true) {"))
add("cshake: never SHAKE256", KC, NAMED.sub(PLAIN, "if (false) {"))
add("cshake: SHAKE256 with a string and not without", KC,
    NAMED.sub(PLAIN, "if (custom_len != 0) {"))
add("cshake: SHAKE256 with a string of one byte too", KC,
    NAMED.sub(PLAIN, "if (custom_len <= 1) {"))
add("cshake: the first block also without a string", KC, NAMED.drop("return;"))
add("cshake: SHAKE256 not started", KC, NAMED.drop("shake256_init(sponge);"))
add("cshake: the string as the name", KC,
    NAMED.sub(BEGIN, "keccak_cshake256(sponge, custom, custom_len, nullptr, 0);"))
add("cshake: the first block left out", KC, NAMED.drop(BEGIN))

INIT = Region(KC, "void kmac256_init(", "\n}\n")
BEGUN = "keccak_cshake256(sponge, name, sizeof name, custom, custom_len);"
KEY = "keccak_absorb_string(sponge, key, key_len);"
add("kmac: another name", KC, INIT.sub("{'K', 'M', 'A', 'C'}", "{'K', 'M', 'A', 'K'}"))
add("kmac: a name of three letters", KC, INIT.sub(BEGUN, BEGUN.replace("sizeof name", "3")))
add("kmac: no name", KC, INIT.sub(BEGUN, BEGUN.replace("sizeof name", "0")))
add("kmac: an empty customization string", KC,
    INIT.sub(BEGUN, BEGUN.replace("custom_len", "0")))
add("kmac: the key for the customization string", KC,
    INIT.all(replaced((BEGUN, BEGUN.replace("custom, custom_len", "key, key_len")),
                      (KEY, KEY.replace("key, key_len", "custom, custom_len")))))
add("kmac: the first block left out", KC, INIT.drop(BEGUN))
add("kmac: the key left out", KC, INIT.drop(KEY))
add("kmac: an empty key", KC, INIT.sub(KEY, KEY.replace("key_len", "0")))
add("kmac: the block of the key not begun", KC, INIT.drop("keccak_bytepad_begin(sponge);"))
add("kmac: the block of the key not filled", KC, INIT.drop("keccak_bytepad_end(sponge);"))

FINISH = Region(KC, "void kmac256_finish(", "\n}\n")
ENDING = "keccak_absorb(sponge, encoded, keccak_encode(encoded, (uint64_t)out_len * 8, true));"
add("kmac finish: the length before its count", KC,
    FINISH.sub(ENDING, ENDING.replace("true", "false")))
add("kmac finish: the length in bytes", KC,
    FINISH.sub(ENDING, ENDING.replace("out_len * 8", "out_len")))
add("kmac finish: any length, as an output without end has", KC,
    FINISH.sub(ENDING, ENDING.replace("(uint64_t)out_len * 8", "0")))
add("kmac finish: no length", KC, FINISH.drop(ENDING))
add("kmac finish: a byte less of output", KC,
    FINISH.sub("keccak_squeeze(sponge, out, out_len);",
               "keccak_squeeze(sponge, out, out_len - (out_len != 0));"))
add("kmac finish: no output", KC, FINISH.drop("keccak_squeeze(sponge, out, out_len);"))
add("kmac finish: the length not asserted", KC,
    FINISH.drop("assert((uint64_t)out_len <= UINT64_MAX / 8);"),
    "an output of 2^61 bytes, whose length in bits has no 64 of them, cannot be had in a test")

add("cSHAKE: the bits 00 and the padding one place up", KC,
    K.sub("CSHAKE_SUFFIX = 0x04,", "CSHAKE_SUFFIX = 0x08,"))
add("cSHAKE: the padding without the bits", KC,
    K.sub("CSHAKE_SUFFIX = 0x04,", "CSHAKE_SUFFIX = 0x01,"))
