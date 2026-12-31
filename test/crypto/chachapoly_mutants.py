# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of ChaCha20-Poly1305 for mutate.py: chachapoly.c, changed
mechanically, and the lengths in chachapoly.h."""

import mutate

# The Nehalem has no AVX2, so there a mutant is caught that runs the AVX2
# code without asking.
STAGES = [mutate.RELEASE, mutate.SANITIZERS, mutate.GENERIC, mutate.NEHALEM]
SUITES = "chachapoly"

# One name put for another of its kind.
NAMES = {
    # The instructions of the AVX2 code.
    "_mm256_add_epi32": ["_mm256_sub_epi32"],
    "_mm256_xor_si256": ["_mm256_or_si256"],
    "_mm256_or_si256": ["_mm256_xor_si256", "_mm256_and_si256"],
    "_mm256_slli_epi32": ["_mm256_srli_epi32"],
    "_mm256_srli_epi32": ["_mm256_slli_epi32", "_mm256_srai_epi32"],
    "_mm256_unpacklo_epi32": ["_mm256_unpackhi_epi32"],
    "_mm256_unpackhi_epi32": ["_mm256_unpacklo_epi32"],
    "_mm256_unpacklo_epi64": ["_mm256_unpackhi_epi64"],
    "_mm256_unpackhi_epi64": ["_mm256_unpacklo_epi64"],
    "_mm256_set_epi8": ["_mm256_setr_epi8"],
    "_mm256_setr_epi32": ["_mm256_set_epi32"],
    "_mm256_set1_epi32": ["_mm256_set1_epi16"],
    "_mm256_storeu_si256": ["_mm256_store_si256"],
    "_mm256_loadu_si256": ["_mm256_load_si256"],
    # The rounds and the parts of a batch.
    "CHACHA20_COLUMNS": ["CHACHA20_DIAGONALS"],
    "CHACHA20_DIAGONALS": ["CHACHA20_COLUMNS"],
    "CHACHA20_DOUBLE_ROUND": ["CHACHA20_COLUMNS"],
    "chacha20_plain_avx2": ["chacha20_woven_avx2"],
    "chacha20_load_avx2": ["chacha20_next_avx2"],
    "poly1305_pad": ["poly1305_blocks"],
    "poly1305_blocks": ["poly1305_pad"],
    "poly1305_step_avx2": ["poly1305_step"],
    # Constants.
    "CHACHA20_BLOCK": ["POLY1305_BLOCK"],
    "POLY1305_BLOCK": ["CHACHA20_BLOCK"],
    "CHACHAPOLY_BATCH": ["CHACHAPOLY_SHORT", "CHACHA20_BLOCK"],
    "CHACHAPOLY_SHORT": ["CHACHAPOLY_BATCH"],
    "POLY1305_HALF": ["POLY1305_BLOCK"],
    "CHACHA20_KEY": ["CHACHA20_COUNTER"],
    "CHACHA20_COUNTER": ["CHACHA20_NONCE", "CHACHA20_KEY"],
    "CHACHA20_NONCE": ["CHACHA20_COUNTER"],
    "CHACHA20_WORDS": ["CHACHA20_COUNTER"],
    "POLY1305_MASK44": ["POLY1305_MASK42"],
    "POLY1305_MASK42": ["POLY1305_MASK44"],
    # Bytes and numbers.
    "load64_le": ["load32_le"],
    "load32_le": ["load64_le"],
    "store64_le": ["store32_le"],
    "store32_le": ["store64_le"],
    "poly1305_wide": ["uint64_t"],
    # The functions of a back end, as they are called and as they are
    # listed.
    "xor": ["seal"],
    "seal": ["open"],
    "open": ["seal"],
    "chacha20_xor_portable": ["chacha20_xor_avx2"],
    "chachapoly_seal_portable": ["chachapoly_open_portable"],
    "chachapoly_open_portable": ["chachapoly_seal_portable"],
    "chachapoly_seal_avx2": ["chachapoly_open_avx2"],
    "chachapoly_open_avx2": ["chachapoly_seal_avx2"],
    "chachapoly_portable": ["chachapoly_avx2"],
    "chachapoly_avx2": ["chachapoly_portable"],
    # Variables that stand side by side.
    "a": ["b"],
    "b": ["a"],
    "c": ["d"],
    "d": ["c"],
    "t": ["c"],
    "a0": ["a1"],
    "a1": ["a0", "a2"],
    "a2": ["a1"],
    "d0": ["d1"],
    "d1": ["d0", "d2"],
    "d2": ["d1"],
    "d0_high": ["d1_high"],
    "d1_high": ["d0_high"],
    "product": ["product_high"],
    "product_high": ["product"],
    "r0": ["r1"],
    "r1": ["r0"],
    "s1": ["r1"],
    "h0": ["h1"],
    "h1": ["h0"],
    "g0": ["g1"],
    "g1": ["g0"],
    "g2": ["g1"],
    "t0": ["t1"],
    "t1": ["t0"],
    "u0": ["u1"],
    "u1": ["u0"],
    "z0": ["z1"],
    "z1": ["z0"],
    "x": ["w"],
    "w": ["x"],
    "y": ["x"],
    "z": ["x"],
    "h": ["r"],
    "r": ["h", "s"],
    "s": ["r"],
    "w0": ["w1"],
    "w1": ["w0"],
    "w2": ["w3"],
    "w3": ["w2"],
    "row0": ["row1"],
    "row1": ["row0"],
    "row2": ["row3"],
    "row3": ["row2"],
    "first": ["second"],
    "second": ["first"],
    "first_lower": ["first_upper"],
    "first_upper": ["first_lower"],
    "second_lower": ["second_upper"],
    "second_upper": ["second_lower"],
    "upper": ["!upper"],
    "woven": ["!woven"],
    "in": ["out"],
    "out": ["in"],
    "mac_in": ["in"],
    "buffer": ["in"],
    "block": ["in"],
    "aad": ["in"],
    "aad_len": ["len"],
    "len": ["aad_len", "done"],
    "done": ["len"],
    "whole": ["rest"],
    "rest": ["whole"],
    "key": ["nonce"],
    "nonce": ["key"],
    "tag": ["expected"],
    "expected": ["tag"],
    "plaintext": ["ciphertext"],
    "ciphertext": ["plaintext"],
    "counter": ["0"],
    "true": ["false"],
    "false": ["true"],
}

# The mutants that are expected to pass, with the reason for each. A fourth
# member names the function that a line is meant in.
SEAL_PORTABLE = "chachapoly_seal_portable"
OPEN_PORTABLE = "chachapoly_open_portable"
STREAM_AVX2 = "chacha20_xor_avx2"
TAIL_AVX2 = "chacha20_tail_avx2"
SEAL_AVX2 = "chachapoly_seal_avx2"
OPEN_AVX2 = "chachapoly_open_avx2"

BATCHES = "for (; len - done >= CHACHAPOLY_BATCH; done += CHACHAPOLY_BATCH) {"
JOINED = "if (len >= CHACHAPOLY_BATCH) {"
REST = "if (done < len) {"
BY_SHUFFLE = ("the rotation is then made of two shifts and an OR, which gives the same word "
              "more slowly")
NO_BIT_SHARED = "the two have no bit in common"
EITHER_CODE = ("which code makes the key stream of a short text is a matter of speed: both "
               "give the same bytes for any length")
AS_A_REST = "a last whole batch then goes the way of a rest, with the same bytes"
ALL_A_REST = ("no batch is taken then: the whole message goes the way of a rest, which this "
              "code takes at any length, with the same bytes")
NO_USE = "r^16 is then computed for a message that has no batch to join"
NOTHING_LEFT = "nothing is left then, and with no byte the cipher and the authenticator do nothing"
UNUSED_BATCH = "nothing is left then: a batch of key stream is made that no byte is taken of"
SAME_NUMBER = "the blocks in half a batch and the bytes of a block are both 16"
SAME_STEP = "the same step as the compiler makes it, which is slower between the rounds"
NAME_ONLY = ("the name of a parameter where a pointer to a function is declared, which nothing "
             "refers to")

EQUIVALENT = [
    # The integer of the products.
    ("typedef unsigned _BitInt(128) poly1305_wide;", "128 -> 129",
     "a wider integer, which holds the same numbers"),
    ("typedef unsigned _BitInt(128) poly1305_wide;", "128 -> 127",
     "the largest number of this type is a sum of two products in poly1305_step(), which is "
     "below 2^126 by the bounds that are given there"),
    # What is written before it is read.
    ("uint8_t block[POLY1305_BLOCK] = {0};", "0 -> 1",
     "the first byte is copied over before it is read: the rest is at least one byte"),
    ("uint8_t buffer[CHACHAPOLY_BATCH] = {0};", "0 -> 1",
     "the first byte is copied over before it is read: a rest is at least one byte", TAIL_AVX2),
    ("uint64_t a[3] = {0, 0, 0};", "0 -> 1",
     "where the authenticator runs, the three are written before they are read, and where it "
     "does not, they are not read"),
    ("for (int square = 0; square <= 4; square++) {", "4 -> 5",
     "a pass more computes the same 20 * y1 and 20 * y2 again"),
    ("b = ROL(XOR(b, t), 7);", "t -> c", "c is t there, by the line before"),
    ("poly1305_pair(&mac, out + done - CHACHAPOLY_BATCH);", "done -> len",
     "done is len where this is reached"),
    # Parts of a word that do not overlap.
    ("return word << n | word >> (32 - n);", "| -> ^", NO_BIT_SHARED),
    ("x[1] = (h[0] >> 44 | h[1] << 20) & POLY1305_MASK44;", "| -> ^", NO_BIT_SHARED),
    ("x[2] = h[1] >> 24 | h[2] << 40;", "| -> ^", NO_BIT_SHARED),
    ("h[0] = z[0] | z[1] << 44;", "| -> ^", NO_BIT_SHARED),
    ("h[1] = z[1] >> 20 | z[2] << 24;", "| -> ^", NO_BIT_SHARED),
    ("const uint64_t h0 = (mac->h[0] & ~reached) | ((uint64_t)g0 & reached);", "| -> ^",
     NO_BIT_SHARED),
    ("const uint64_t h1 = (mac->h[1] & ~reached) | ((uint64_t)g1 & reached);", "| -> ^",
     NO_BIT_SHARED),
    ("return _mm256_or_si256(_mm256_slli_epi32(word, n), _mm256_srli_epi32(word, 32 - n));",
     "_mm256_or_si256 -> _mm256_xor_si256", NO_BIT_SHARED),
    # The same result another way, where the way is chosen for its speed.
    ("if (n == 16) {", "16 -> 17", BY_SHUFFLE),
    ("if (n == 16) {", "16 -> 15", BY_SHUFFLE),
    ("if (n == 16) {", "if (false)", BY_SHUFFLE),
    ("if (n == 8) {", "8 -> 9", BY_SHUFFLE),
    ("if (n == 8) {", "if (false)", BY_SHUFFLE),
    ("poly1305_step_avx2(a, mac->r, mac->s1, block);", "poly1305_step_avx2 -> poly1305_step",
     SAME_STEP),
    ("poly1305_step_avx2(b, mac->r, mac->s1, block + POLY1305_HALF * POLY1305_BLOCK);",
     "poly1305_step_avx2 -> poly1305_step", SAME_STEP),
    ("if (len <= CHACHA20_BLOCK) {", "<= -> <", EITHER_CODE),
    ("if (len <= CHACHA20_BLOCK) {", "if (true)", EITHER_CODE),
    ("if (len <= CHACHA20_BLOCK) {", "if (false)", EITHER_CODE),
    ("if (len <= CHACHA20_BLOCK) {", "CHACHA20_BLOCK -> POLY1305_BLOCK", EITHER_CODE),
    ("if (len <= CHACHA20_BLOCK) {", "len -> done", EITHER_CODE),
    ("if (len <= CHACHAPOLY_SHORT) {", "<= -> <",
     "a message of that length then goes the way of the longer ones, with the same bytes"),
    ("if (len <= CHACHAPOLY_SHORT) {", "if (false)",
     "the way of the longer messages opens the short ones as well, more slowly", OPEN_AVX2),
    ("enum : size_t { CHACHAPOLY_SHORT = CHACHAPOLY_BATCH - CHACHA20_BLOCK };",
     "CHACHAPOLY_BATCH -> CHACHA20_BLOCK",
     "only the empty message is short then, and the way of the longer ones gives the same "
     "bytes for every other, more slowly"),
    # The same number.
    ("for (size_t k = 0; k < POLY1305_HALF; k++) {", "POLY1305_HALF -> POLY1305_BLOCK",
     SAME_NUMBER),
    ("poly1305_step(b, mac->r, mac->s1, in + (POLY1305_HALF + k) * POLY1305_BLOCK);",
     "POLY1305_HALF -> POLY1305_BLOCK", SAME_NUMBER),
    ("poly1305_step_avx2(b, mac->r, mac->s1, block + POLY1305_HALF * POLY1305_BLOCK);",
     "POLY1305_HALF -> POLY1305_BLOCK", SAME_NUMBER),
    # Where a message is cut into batches and a rest.
    ("if (len < CHACHA20_BLOCK) {", "< -> <=",
     "a whole last block then goes the way of a part of one, byte by byte, with the same "
     "bytes"),
    (BATCHES, ">= -> >", AS_A_REST),
    (BATCHES, "len -> done", ALL_A_REST, SEAL_PORTABLE),
    (BATCHES, "len -> done", ALL_A_REST, OPEN_PORTABLE),
    (BATCHES, "done -> len #1", ALL_A_REST, SEAL_PORTABLE),
    (BATCHES, "done -> len #1", ALL_A_REST, OPEN_PORTABLE),
    (JOINED, "if (true)", NO_USE, SEAL_PORTABLE),
    (JOINED, "if (true)", NO_USE, OPEN_PORTABLE),
    (JOINED, "if (true)", NO_USE, OPEN_AVX2),
    (JOINED, "CHACHAPOLY_BATCH -> CHACHA20_BLOCK", NO_USE, SEAL_PORTABLE),
    (JOINED, "CHACHAPOLY_BATCH -> CHACHA20_BLOCK", NO_USE, OPEN_PORTABLE),
    (JOINED, "CHACHAPOLY_BATCH -> CHACHA20_BLOCK", NO_USE, OPEN_AVX2),
    (JOINED, "CHACHAPOLY_BATCH -> CHACHAPOLY_SHORT", NO_USE, OPEN_AVX2),
    (REST, "< -> <=", NOTHING_LEFT, SEAL_PORTABLE),
    (REST, "if (true)", NOTHING_LEFT, SEAL_PORTABLE),
    (REST, "< -> <=", NOTHING_LEFT, OPEN_PORTABLE),
    (REST, "if (true)", NOTHING_LEFT, OPEN_PORTABLE),
    (REST, "< -> <=", UNUSED_BATCH, STREAM_AVX2),
    (REST, "if (true)", UNUSED_BATCH, STREAM_AVX2),
    (REST, "< -> <=", UNUSED_BATCH, OPEN_AVX2),
    (REST, "if (true)", UNUSED_BATCH, OPEN_AVX2),
    (REST, "< -> <=",
     "nothing is left then: the authenticator takes the last batch of ciphertext beside a "
     "batch of key stream that no byte is taken of, as it would take it alone", SEAL_AVX2),
    (REST, "if (true)",
     "nothing is left then: the authenticator takes the last batch of ciphertext beside a "
     "batch of key stream that no byte is taken of, as it would take it alone", SEAL_AVX2),
    # What no test can reach.
    ("assert((uint64_t)len <= CHACHAPOLY_MESSAGE_MAX);", "<= -> <",
     "it takes a message of 2^38 - 64 bytes to tell, which is more than a test can hold"),
    # The declarations of the functions of a back end.
    ("size_t len);", "len -> aad_len", NAME_ONLY, "struct chachapoly_backend {"),
    ("size_t len);", "len -> done", NAME_ONLY, "struct chachapoly_backend {"),
    ("uint8_t tag[static CHACHAPOLY_TAG_BYTES], const uint8_t *in, size_t len,", "len -> done",
     NAME_ONLY, "struct chachapoly_backend {"),
    ("uint8_t tag[static CHACHAPOLY_TAG_BYTES], const uint8_t *in, size_t len,",
     "tag -> expected", NAME_ONLY, "struct chachapoly_backend {"),
]

# An array with an element more than is used, or with more bytes.
for line, change in (
        ("static const uint32_t chacha20_constants[4] = {0x61707865,", "4 -> 5"),
        ("uint64_t h[3];", "3 -> 4"),
        ("uint64_t r[2];", "2 -> 3"),
        ("uint64_t join[5];", "5 -> 6"),
        ("uint64_t s[2];", "2 -> 3"),
        ("uint64_t h[3] = {mac->h[0], mac->h[1], mac->h[2]};", "3 -> 4"),
        ("static const uint64_t zero[3] = {0, 0, 0};", "3 -> 4"),
        ("const uint64_t r[3] = {mac->r[0], mac->r[1], 0};", "3 -> 4"),
        ("uint64_t x[3];", "3 -> 4"),
        ("uint64_t w[3];", "3 -> 4"),
        ("uint64_t z[3];", "3 -> 4"),
        ("uint64_t a[3] = {mac->h[0], mac->h[1], mac->h[2]};", "3 -> 4"),
        ("uint64_t a[3] = {0, 0, 0};", "3 -> 4"),
        ("uint64_t b[3] = {0, 0, 0};", "3 -> 4"),
        ("__m256i row0[4];", "4 -> 5"),
        ("__m256i row1[4];", "4 -> 5"),
        ("__m256i row2[4];", "4 -> 5"),
        ("__m256i row3[4];", "4 -> 5"),
        ("uint8_t block[POLY1305_BLOCK] = {0};", "POLY1305_BLOCK -> CHACHA20_BLOCK"),
        ("uint8_t lengths[POLY1305_BLOCK];", "POLY1305_BLOCK -> CHACHA20_BLOCK")):
    EQUIVALENT.append((line, change, "a larger array"))

mutate.mechanical("src/crypto/chachapoly.c", STAGES, SUITES, NAMES, EQUIVALENT)

# The lengths of the interface.
HEADER = mutate.Region("src/crypto/chachapoly.h")
for name, value in (("CHACHAPOLY_KEY_BYTES", 32), ("CHACHAPOLY_NONCE_BYTES", 12),
                    ("CHACHAPOLY_TAG_BYTES", 16)):
    for other in (value + 1, value - 1):
        mutate.add("chachapoly.h: %s = %d" % (name, other), "src/crypto/chachapoly.h",
                   HEADER.sub("%s = %d," % (name, value), "%s = %d," % (name, other)), STAGES,
                   SUITES)
LONGEST = "CHACHAPOLY_MESSAGE_MAX = UINT64_C(64) * UINT32_MAX"
for what, other in (("a block more", "UINT64_C(64) * UINT32_MAX + 64"),
                    ("a byte more", "UINT64_C(64) * UINT32_MAX + 1"),
                    ("a byte less", "UINT64_C(64) * UINT32_MAX - 1"),
                    ("blocks of 63 bytes", "UINT64_C(63) * UINT32_MAX")):
    mutate.add("chachapoly.h: the longest message, %s" % what, "src/crypto/chachapoly.h",
               HEADER.sub(LONGEST, "CHACHAPOLY_MESSAGE_MAX = " + other), STAGES, SUITES)

# The comparison of two tags has to take the same time wherever they differ,
# which no test of what the functions return can tell: these two give the
# right answers. chachapoly_secrets.c, which Valgrind runs, is what catches
# the first, and nothing catches the second but the compiler keeping to it.
SOURCE = mutate.Region("src/crypto/chachapoly.c")
mutate.add("chachapoly_equal: stops at the first half that differs", "src/crypto/chachapoly.c",
           SOURCE.sub("(load64_le(a) ^ load64_le(b)) | (load64_le(a + 8) ^ load64_le(b + 8));",
                      "load64_le(a) != load64_le(b) ? 1 : load64_le(a + 8) ^ load64_le(b + 8);"),
           STAGES, SUITES,
           "the same answers, and the time that tells them apart is not looked at here: "
           "chachapoly_secrets.c has Valgrind report a jump that depends on a tag")
mutate.add("chachapoly_equal: may be inlined", "src/crypto/chachapoly.c",
           SOURCE.sub("[[gnu::noinline]] static bool chachapoly_equal(",
                      "static bool chachapoly_equal("), STAGES, SUITES,
           "the same answers: the attribute keeps the comparison as it is written whatever "
           "the caller does with its result, and is a promise of that")
