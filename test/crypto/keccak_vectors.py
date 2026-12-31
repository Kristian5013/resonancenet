#!/usr/bin/env python3
# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""Writes keccak_vectors.h, the known answers of the Keccak tests.

The answers come from two sources that share nothing with the code under
test: Python's hashlib for the four functions, and for the bare permutation
a transcription of FIPS 202 that derives the rotation offsets and round
constants from their definitions instead of tabulating them. The
transcription is itself checked against hashlib before it is used.

hashlib has neither cSHAKE256 nor KMAC256. Their answers are from a
transcription of SP 800-185 over the sponge of the first transcription,
which is checked against the samples that NIST publishes for each of the
two functions.

Usage: keccak_vectors.py > keccak_vectors.h
"""

import hashlib

MASK = (1 << 64) - 1


def rol(lane, n):
    n %= 64
    return ((lane << n) | (lane >> (64 - n))) & MASK


def rho_offsets():
    """FIPS 202, algorithm 2."""
    offsets = [[0] * 5 for _ in range(5)]
    x, y = 1, 0
    for t in range(24):
        offsets[x][y] = (t + 1) * (t + 2) // 2
        x, y = y, (2 * x + 3 * y) % 5
    return offsets


def rc_bit(t):
    """FIPS 202, algorithm 5."""
    if t % 255 == 0:
        return 1
    r = [1, 0, 0, 0, 0, 0, 0, 0]
    for _ in range(t % 255):
        r = [0] + r
        r[0] ^= r[8]
        r[4] ^= r[8]
        r[5] ^= r[8]
        r[6] ^= r[8]
        r = r[:8]
    return r[0]


def round_constant(index):
    """FIPS 202, algorithm 6."""
    return sum(rc_bit(j + 7 * index) << (2**j - 1) for j in range(7))


RHO = rho_offsets()


def keccak_f1600(state):
    """The permutation of 25 lanes; lane (x, y) is state[x + 5 * y]."""
    a = [[state[x + 5 * y] for y in range(5)] for x in range(5)]
    for index in range(24):
        c = [a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ rol(c[(x + 1) % 5], 1) for x in range(5)]
        a = [[a[x][y] ^ d[x] for y in range(5)] for x in range(5)]
        b = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                b[y][(2 * x + 3 * y) % 5] = rol(a[x][y], RHO[x][y])
        a = [[b[x][y] ^ (~b[(x + 1) % 5][y] & MASK & b[(x + 2) % 5][y]) for y in range(5)]
             for x in range(5)]
        a[0][0] ^= round_constant(index)
    return [a[i % 5][i // 5] for i in range(25)]


def sponge(rate, suffix, message, out_len):
    """A sponge over keccak_f1600, to check the permutation against hashlib."""
    block = bytearray(message) + bytes([suffix]) + bytes(-(len(message) + 1) % rate)
    block[-1] |= 0x80
    state = [0] * 25
    for start in range(0, len(block), rate):
        for i in range(rate // 8):
            state[i] ^= int.from_bytes(block[start + 8 * i:start + 8 * i + 8], "little")
        state = keccak_f1600(state)
    out = b""
    while len(out) < out_len:
        out += b"".join(lane.to_bytes(8, "little") for lane in state[:rate // 8])
        state = keccak_f1600(state)
    return out[:out_len]


def left_encode(x):
    """SP 800-185, section 2.3.1."""
    n = max(1, (x.bit_length() + 7) // 8)
    return bytes([n]) + x.to_bytes(n, "big")


def right_encode(x):
    """SP 800-185, section 2.3.1."""
    n = max(1, (x.bit_length() + 7) // 8)
    return x.to_bytes(n, "big") + bytes([n])


def encode_string(s):
    """SP 800-185, section 2.3.2."""
    return left_encode(8 * len(s)) + s


def bytepad(x, w):
    """SP 800-185, section 2.3.3."""
    z = left_encode(w) + x
    return z + bytes(-len(z) % w)


def cshake256(x, out_len, n, s):
    """SP 800-185, section 3.3, where N and S are not both empty."""
    assert n or s
    return sponge(136, 0x04, bytepad(encode_string(n) + encode_string(s), 136) + x, out_len)


def kmac256(k, x, out_len, s):
    """SP 800-185, section 4.3.1."""
    new_x = bytepad(encode_string(k), 136) + x + right_encode(8 * out_len)
    return cshake256(new_x, out_len, b"KMAC", s)


def cshake256_named(x, out_len, s):
    """cSHAKE256 without the name of a function, which is SHAKE256 where
    there is no customization string either (SP 800-185, section 3.3)."""
    return cshake256(x, out_len, b"", s) if s else hashlib.shake_256(x).digest(out_len)


# The samples of cSHAKE256 that NIST publishes with SP 800-185 (samples 3
# and 4 of cSHAKE_samples.pdf): the message, the customization string and
# the output. Neither has the name of a function.
NIST_CSHAKE256 = [
    (bytes(range(4)), b"Email Signature",
     "d008828e2b80ac9d2218ffee1d070c48b8e4c87bff32c9699d5b6896eee0edd1"
     "64020e2be0560858d9c00c037e34a96937c561a74c412bb4c746469527281c8c"),
    (bytes(range(200)), b"Email Signature",
     "07dc27b11e51fbac75bc7b3c1d983e8b4b85fb1defaf218912ac864302730917"
     "27f42b17ed1df63e8ec118f04b23633c1dfb1574c8fb55cb45da8e25afb092bb"),
]

# How many cases the sweep of cSHAKE256 has, and where in the pattern the
# message of a case begins. The customization string is the first bytes of
# the pattern.
CSHAKE_SWEEP = 600
CSHAKE_MESSAGE_AT = 300

# Customization strings with a length on either side of 2^16 bits: the
# lengths of the string, the message and the output. Both inputs are the
# first bytes of the pattern.
CSHAKE_LONG = [
    (8191, 3, 64),
    (8192, 3, 64),
]

# The samples of KMAC256 that NIST publishes with SP 800-185 (samples 4, 5
# and 6 of KMAC_samples.pdf): the key, the message, the customization string
# and the output.
NIST_KMAC_KEY = bytes(range(0x40, 0x60))
NIST_KMAC256 = [
    (NIST_KMAC_KEY, bytes(range(4)), b"My Tagged Application",
     "20c570c31346f703c9ac36c61c03cb64c3970d0cfc787e9b79599d273a68d2f7"
     "f69d4cc3de9d104a351689f27cf6f5951f0103f33f4f24871024d9c27773a8dd"),
    (NIST_KMAC_KEY, bytes(range(200)), b"",
     "75358cf39e41494e949707927cee0af20a3ff553904c86b08f21cc414bcfd691"
     "589d27cf5e15369cbbff8b9a4c2eb17800855d0235ff635da82533ec6b759b69"),
    (NIST_KMAC_KEY, bytes(range(200)), b"My Tagged Application",
     "b58618f71f92e1d56c1b8c55ddd7cd188b97b4ca4d99831eb2699a837da2e4d9"
     "70fbacfde50033aea585f1a2708510c32d07880801bd182898fe476876fc8965"),
]

# How many cases the sweep of KMAC256 has, and where in the pattern the
# customization string and the message of a case begin. The key is the
# first bytes of the pattern.
KMAC_SWEEP = 600
KMAC_CUSTOM_AT = 300
KMAC_MESSAGE_AT = 600

# Cases with a length on either side of 2^16 bits, where its encoding grows
# by a byte: the lengths of the key, the customization string, the message
# and the output. All three inputs are the first bytes of the pattern.
KMAC_LONG = [
    (8191, 0, 3, 64),
    (8192, 0, 3, 64),
    (32, 8191, 3, 64),
    (32, 8192, 3, 64),
    (32, 20, 3, 8191),
    (32, 20, 3, 8192),
]


def pattern(length):
    """The message every test hashes a prefix of."""
    return bytes((167 * i + 13) & 0xff for i in range(length))


def cshake_sweep_lengths(n):
    """The lengths of the customization string, the message and the output
    in case n of the sweep: a string up to where it and the lengths before
    it fill two blocks, and none in every 277th case; a message and an
    output up to past two blocks."""
    return 11 * n % 277, 13 * n % 280, 17 * n % 300


def cshake_sweep():
    """One digest over the outputs of every case of the sweep."""
    source = pattern(CSHAKE_MESSAGE_AT + 280)
    outputs = hashlib.shake_256()
    for n in range(CSHAKE_SWEEP):
        custom_len, message_len, out_len = cshake_sweep_lengths(n)
        outputs.update(cshake256_named(source[CSHAKE_MESSAGE_AT:CSHAKE_MESSAGE_AT + message_len],
                                       out_len, source[:custom_len]))
    return outputs.digest(64)


def kmac_sweep_lengths(n):
    """The lengths of the key, the customization string, the message and the
    output in case n of the sweep. Each goes through its range at a pace of
    its own: a key and a string up to where they fill their block and
    beyond, a message and an output up to past two blocks."""
    return 7 * n % 141, 11 * n % 136, 13 * n % 280, 17 * n % 300


def kmac_sweep():
    """One digest over the outputs of every case of the sweep."""
    source = pattern(KMAC_MESSAGE_AT + 280)
    outputs = hashlib.shake_256()
    for n in range(KMAC_SWEEP):
        key_len, custom_len, message_len, out_len = kmac_sweep_lengths(n)
        outputs.update(kmac256(source[:key_len],
                               source[KMAC_MESSAGE_AT:KMAC_MESSAGE_AT + message_len], out_len,
                               source[KMAC_CUSTOM_AT:KMAC_CUSTOM_AT + custom_len]))
    return outputs.digest(64)


FUNCTIONS = {
    "shake128": (168, lambda m, n: hashlib.shake_128(m).digest(n)),
    "shake256": (136, lambda m, n: hashlib.shake_256(m).digest(n)),
    "sha3_256": (136, lambda m, n: hashlib.sha3_256(m).digest()),
    "sha3_512": (72, lambda m, n: hashlib.sha3_512(m).digest()),
}

DIGEST_LEN = {"sha3_256": 32, "sha3_512": 64}


def sweep_out_len(name, rate, message_len):
    """Output lengths that cross every block boundary as the message grows."""
    return DIGEST_LEN.get(name, message_len % (2 * rate + 5))


def sweep(name):
    """One digest over the outputs for every message length up to three blocks."""
    rate, function = FUNCTIONS[name]
    outputs = hashlib.shake_256()
    for message_len in range(3 * rate + 2):
        outputs.update(function(pattern(message_len), sweep_out_len(name, rate, message_len)))
    return outputs.digest(64)


def c_lanes(name, lanes):
    rows = [", ".join(f"0x{lane:016x}" for lane in lanes[i:i + 3]) for i in range(0, 25, 3)]
    body = ",\n    ".join(rows)
    return f"static const uint64_t {name}[25] = {{\n    {body},\n}};\n"


def c_string(name, data):
    text = data.hex()
    lines = [text[i:i + 80] for i in range(0, len(text), 80)] or [""]
    body = "\n    ".join(f'"{line}"' for line in lines)
    return f"static const char {name}[] =\n    {body};\n"


def c_fields(fields):
    """The initializer of a structure whose members are strings of hex
    digits."""
    def literals(text):
        lines = [text[i:i + 80] for i in range(0, len(text), 80)] or [""]
        return "\n     ".join(f'"{line}"' for line in lines)

    return "    {" + ",\n     ".join(literals(field) for field in fields) + "},"


def main():
    for rate, suffix, reference in ((136, 0x1f, hashlib.shake_256), (168, 0x1f, hashlib.shake_128)):
        for length in (0, 1, rate - 1, rate, rate + 1, 500):
            expected = reference(pattern(length)).digest(400)
            assert sponge(rate, suffix, pattern(length), 400) == expected
    for message, custom, output in NIST_CSHAKE256:
        assert cshake256_named(message, len(output) // 2, custom).hex() == output
    for key, message, custom, output in NIST_KMAC256:
        assert kmac256(key, message, len(output) // 2, custom).hex() == output

    print("// Copyright (c) 2026 Kristian Pilatovich")
    print("// Distributed under the MIT software license, see the accompanying")
    print("// file LICENSE or https://opensource.org/license/mit.")
    print()
    print("// Known answers for keccak_tests.c, written by keccak_vectors.py from")
    print("// Python's hashlib, the samples of NIST for cSHAKE256 and KMAC256 and")
    print("// transcriptions of FIPS 202 and SP 800-185. Do not edit; run the script")
    print("// again.")
    print()
    print("#ifndef TEST_KECCAK_VECTORS_H")
    print("#define TEST_KECCAK_VECTORS_H")
    print()
    print("#include <stddef.h>")
    print("#include <stdint.h>")
    print()
    print("// Keccak-f[1600] applied once and twice to the all-zero state.")
    once = keccak_f1600([0] * 25)
    print(c_lanes("keccak_f1600_once", once))
    print(c_lanes("keccak_f1600_twice", keccak_f1600(once)))
    print("// A function applied to the first message_len bytes of the test pattern, in hex.")
    print("struct keccak_vector {")
    print("    size_t message_len;")
    print("    const char *output;")
    print("};")
    print()
    for name, (rate, function) in FUNCTIONS.items():
        print(f"static const struct keccak_vector {name}_vectors[] = {{")
        lengths = [0, 1, rate - 1, rate, rate + 1, 2 * rate, 3 * rate + 5]
        for message_len in lengths:
            out_len = DIGEST_LEN.get(name, 32)
            text = function(pattern(message_len), out_len).hex()
            start = f"    {{{message_len}, "
            lines = [f'"{text[i:i + 80]}"' for i in range(0, len(text), 80)]
            print(start + ("\n" + " " * len(start)).join(lines) + "},")
        print("};")
        print()
    print("// The examples NIST publishes with FIPS 202: the byte a3, 200 times.")
    a3 = bytes([0xa3]) * 200
    for name, (rate, function) in FUNCTIONS.items():
        print(c_string(f"{name}_of_a3", function(a3, DIGEST_LEN.get(name, 512))))
    print("// SHAKE256 with 64 bytes of output over the outputs of a function for every")
    print("// message length from 0 to three blocks and a byte. A SHAKE output for message")
    print("// length n is n % (2 * rate + 5) bytes long.")
    for name in FUNCTIONS:
        print(c_string(f"{name}_sweep", sweep(name)))
    print("// The samples of cSHAKE256 that NIST publishes with SP 800-185, in hex.")
    print("struct cshake256_vector {")
    print("    const char *message;")
    print("    const char *custom;")
    print("    const char *output;")
    print("};")
    print()
    print("static const struct cshake256_vector cshake256_vectors[] = {")
    for message, custom, output in NIST_CSHAKE256:
        print(c_fields([message.hex(), custom.hex(), output]))
    print("};")
    print()
    print("// The sweep of cSHAKE256: SHAKE256 with 64 bytes of output over the outputs")
    print("// of CSHAKE256_SWEEP cases. Case n has a customization string of 11n % 277")
    print("// bytes, a message of 13n % 280 and an output of 17n % 300: the first bytes")
    print("// of the pattern, and its bytes from CSHAKE256_MESSAGE_AT on.")
    print("enum : size_t {")
    print(f"    CSHAKE256_SWEEP = {CSHAKE_SWEEP},")
    print(f"    CSHAKE256_MESSAGE_AT = {CSHAKE_MESSAGE_AT},")
    print("};")
    print()
    print(c_string("cshake256_sweep", cshake_sweep()))
    print("// cSHAKE256 with a customization string of a length on either side of 2^16")
    print("// bits. The string and the message are the first bytes of the pattern, and")
    print("// `digest` is SHAKE256 with 64 bytes of output of the output.")
    print("struct cshake256_long {")
    print("    size_t custom_len;")
    print("    size_t message_len;")
    print("    size_t out_len;")
    print("    const char *digest;")
    print("};")
    print()
    print("static const struct cshake256_long cshake256_long[] = {")
    source = pattern(8192)
    for custom_len, message_len, out_len in CSHAKE_LONG:
        output = cshake256_named(source[:message_len], out_len, source[:custom_len])
        lengths = f"{custom_len}, {message_len}, {out_len}"
        print(c_fields([hashlib.shake_256(output).hexdigest(64)]).replace("{", "{" + lengths +
                                                                           ",\n     "))
    print("};")
    print()
    print("// The samples of KMAC256 that NIST publishes with SP 800-185, in hex.")
    print("struct kmac256_vector {")
    print("    const char *key;")
    print("    const char *message;")
    print("    const char *custom;")
    print("    const char *output;")
    print("};")
    print()
    print("static const struct kmac256_vector kmac256_vectors[] = {")
    for key, message, custom, output in NIST_KMAC256:
        print(c_fields([key.hex(), message.hex(), custom.hex(), output]))
    print("};")
    print()
    print("// The sweep of KMAC256: SHAKE256 with 64 bytes of output over the outputs of")
    print("// KMAC256_SWEEP cases. Case n has a key of 7n % 141 bytes, a customization")
    print("// string of 11n % 136, a message of 13n % 280 and an output of 17n % 300: the")
    print("// first bytes of the pattern, and its bytes from KMAC256_CUSTOM_AT and from")
    print("// KMAC256_MESSAGE_AT on.")
    print("enum : size_t {")
    print(f"    KMAC256_SWEEP = {KMAC_SWEEP},")
    print(f"    KMAC256_CUSTOM_AT = {KMAC_CUSTOM_AT},")
    print(f"    KMAC256_MESSAGE_AT = {KMAC_MESSAGE_AT},")
    print("};")
    print()
    print(c_string("kmac256_sweep", kmac_sweep()))
    print("// KMAC256 with a length on either side of 2^16 bits. The key, the customization")
    print("// string and the message are the first bytes of the pattern, and `digest` is")
    print("// SHAKE256 with 64 bytes of output of the output.")
    print("struct kmac256_long {")
    print("    size_t key_len;")
    print("    size_t custom_len;")
    print("    size_t message_len;")
    print("    size_t out_len;")
    print("    const char *digest;")
    print("};")
    print()
    print("static const struct kmac256_long kmac256_long[] = {")
    source = pattern(8192)
    for key_len, custom_len, message_len, out_len in KMAC_LONG:
        output = kmac256(source[:key_len], source[:message_len], out_len, source[:custom_len])
        lengths = f"{key_len}, {custom_len}, {message_len}, {out_len}"
        print(c_fields([hashlib.shake_256(output).hexdigest(64)]).replace("{", "{" + lengths +
                                                                           ",\n     "))
    print("};")
    print()
    print("#endif")


if __name__ == "__main__":
    main()
