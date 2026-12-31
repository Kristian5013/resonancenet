// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/keccak.h"

#include "crypto/cpu.h"
#include "test/check.h"
#include "test/crypto/keccak_vectors.h"
#include "test/suites.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

enum {
    PATTERN_LEN = 2048,
    OUTPUT_MAX = 512,
    // Output buffers are filled with this byte before a call and are
    // longer than the longest output. A byte outside the requested output
    // that no longer holds it was written by mistake.
    UNWRITTEN = 0x5c,
    // The most inputs hashed at once: two groups of the widest code and
    // half of a third.
    BATCH_MAX = 20,
    // The alignments that the outputs of a batch are spread over.
    ALIGNMENTS = 8,
};

static uint8_t pattern[PATTERN_LEN];

static bool unwritten(const uint8_t *bytes, size_t len)
{
    return all_bytes(bytes, len, UNWRITTEN);
}

typedef void hash_function(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len);

// The functions of fixed output length, callable as the others are.
static void call_sha3_256(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len)
{
    assert(out_len == 32);
    sha3_256(out, in, in_len);
}

static void call_sha3_512(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len)
{
    assert(out_len == 64);
    sha3_512(out, in, in_len);
}

struct function {
    const char *name;
    hash_function *hash;
    size_t rate;
    // The length of the output, or zero where the caller chooses it.
    size_t digest_len;
    const struct keccak_vector *vectors;
    size_t vector_count;
    const char *of_a3;
    const char *sweep;
};

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

static const struct function functions[] = {
    {"SHAKE128", shake128, 168, 0, shake128_vectors, COUNT(shake128_vectors), shake128_of_a3,
     shake128_sweep},
    {"SHAKE256", shake256, 136, 0, shake256_vectors, COUNT(shake256_vectors), shake256_of_a3,
     shake256_sweep},
    {"SHA3-256", call_sha3_256, 136, 32, sha3_256_vectors, COUNT(sha3_256_vectors),
     sha3_256_of_a3, sha3_256_sweep},
    {"SHA3-512", call_sha3_512, 72, 64, sha3_512_vectors, COUNT(sha3_512_vectors),
     sha3_512_of_a3, sha3_512_sweep},
};

// Applies a function and checks that it wrote the output and nothing after.
static void hash_checked(const struct function *function, uint8_t out[static OUTPUT_MAX + 1],
                         size_t out_len, const uint8_t *in, size_t in_len)
{
    memset(out, UNWRITTEN, OUTPUT_MAX + 1);
    function->hash(out, out_len, in, in_len);
    CHECK(unwritten(out + out_len, OUTPUT_MAX + 1 - out_len));
}

// The code under test is the one that the features in use call for. Every
// other test of this file passes with any code that computes Keccak, so
// this is the one that notices a level running the wrong one.
static void test_implementation(void)
{
    const unsigned features = cpu_features();
    const char *expected = "portable";

    if (features & CPU_AVX512) {
        expected = "avx512";
    } else if (features & CPU_AVX2) {
        expected = "avx2";
    }
    CHECK(strcmp(keccak_implementation(), expected) == 0);
}

static void test_permutation(void)
{
    uint64_t state[25] = {};

    keccak_f1600(state);
    CHECK(memcmp(state, keccak_f1600_once, sizeof state) == 0);
    keccak_f1600(state);
    CHECK(memcmp(state, keccak_f1600_twice, sizeof state) == 0);
}

static void test_known_answers(const struct function *function)
{
    uint8_t out[OUTPUT_MAX + 1];
    uint8_t expected[OUTPUT_MAX];
    uint8_t a3[200];
    size_t len;

    for (size_t v = 0; v < function->vector_count; v++) {
        len = unhex(expected, sizeof expected, function->vectors[v].output);
        hash_checked(function, out, len, pattern, function->vectors[v].message_len);
        CHECK_BYTES(out, expected, len);
    }

    memset(a3, 0xa3, sizeof a3);
    len = unhex(expected, sizeof expected, function->of_a3);
    hash_checked(function, out, len, a3, sizeof a3);
    CHECK_BYTES(out, expected, len);

    // No input at all is the empty message.
    len = unhex(expected, sizeof expected, function->vectors[0].output);
    assert(function->vectors[0].message_len == 0);
    hash_checked(function, out, len, nullptr, 0);
    CHECK_BYTES(out, expected, len);
}

// The output length that the sweeps ask for at each message length, where
// the function leaves the choice: lengths that end before, on and after
// each block boundary.
static size_t sweep_out_len(size_t rate, size_t message_len)
{
    return message_len % (2 * rate + 5);
}

// Every message length from nothing to past three blocks. The outputs are
// checked through one digest of them all.
static void test_sweep(const struct function *function)
{
    const size_t rate = function->rate;
    struct keccak outputs;
    uint8_t out[OUTPUT_MAX + 1];
    uint8_t digest[64];
    uint8_t expected[64];

    shake256_init(&outputs);
    for (size_t message_len = 0; message_len < 3 * rate + 2; message_len++) {
        const size_t out_len = function->digest_len != 0 ? function->digest_len
                                                         : sweep_out_len(rate, message_len);

        hash_checked(function, out, out_len, pattern, message_len);
        keccak_absorb(&outputs, out, out_len);
    }
    keccak_squeeze(&outputs, digest, sizeof digest);

    CHECK(unhex(expected, sizeof expected, function->sweep) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// The output may lie anywhere over the input.
static void test_in_place(const struct function *function)
{
    const size_t rate = function->rate;
    const size_t out_len = function->digest_len != 0 ? function->digest_len : 2 * rate + 9;
    const size_t in_lens[] = {out_len / 2, out_len, rate + 1, 3 * rate + 5};
    uint8_t buffer[OUTPUT_MAX + 64];
    uint8_t expected[OUTPUT_MAX];

    for (size_t l = 0; l < COUNT(in_lens); l++) {
        for (size_t offset = 0; offset < 64; offset += 21) {
            memcpy(buffer, pattern, sizeof buffer);
            function->hash(expected, out_len, pattern, in_lens[l]);
            function->hash(buffer + offset, out_len, buffer, in_lens[l]);
            CHECK_BYTES(buffer + offset, expected, out_len);
            CHECK(memcmp(buffer, pattern, offset) == 0);
            CHECK(memcmp(buffer + offset + out_len, pattern + offset + out_len,
                         sizeof buffer - offset - out_len) == 0);
        }
    }
}

// Hashes a prefix of the pattern through a sponge, with the input given
// and the output taken `step` bytes at a time. With empty calls, one that
// absorbs or squeezes nothing follows every call. Checks that no call
// writes past the bytes it was asked for.
static void sponge_in_steps(void (*init)(struct keccak *), uint8_t out[static OUTPUT_MAX + 1],
                            size_t out_len, size_t message_len, size_t step, bool empty_calls)
{
    struct keccak sponge;

    memset(out, UNWRITTEN, OUTPUT_MAX + 1);
    init(&sponge);
    if (empty_calls) {
        keccak_absorb(&sponge, nullptr, 0);
    }
    for (size_t done = 0; done < message_len;) {
        const size_t piece = message_len - done < step ? message_len - done : step;

        keccak_absorb(&sponge, pattern + done, piece);
        if (empty_calls) {
            keccak_absorb(&sponge, pattern + done, 0);
        }
        done += piece;
    }
    if (empty_calls) {
        keccak_squeeze(&sponge, out, 0);
        CHECK(unwritten(out, OUTPUT_MAX + 1));
    }
    for (size_t done = 0; done < out_len;) {
        const size_t piece = out_len - done < step ? out_len - done : step;

        keccak_squeeze(&sponge, out + done, piece);
        if (empty_calls) {
            keccak_squeeze(&sponge, out + done + piece, 0);
        }
        done += piece;
        CHECK(unwritten(out + done, OUTPUT_MAX + 1 - done));
    }
}

// Input and output may be split between calls in any way without changing
// the output. Every split is made twice, with and without empty calls: an
// empty call must change nothing, and must not be what makes a split work.
static void test_incremental(void (*init)(struct keccak *), hash_function *hash, size_t rate)
{
    const size_t message_lens[] = {0, 1, 7, 8, 9, rate - 1, rate, rate + 1, 2 * rate + 3, 1000};
    const size_t steps[] = {1, 3, 8, 13, rate - 1, rate, rate + 1, 251, 2 * rate + 3, 1000};
    const size_t out_len = 2 * rate + 17;
    uint8_t out[OUTPUT_MAX + 1];
    uint8_t expected[OUTPUT_MAX];

    for (size_t m = 0; m < COUNT(message_lens); m++) {
        hash(expected, out_len, pattern, message_lens[m]);
        for (size_t s = 0; s < COUNT(steps); s++) {
            sponge_in_steps(init, out, out_len, message_lens[m], steps[s], false);
            CHECK_BYTES(out, expected, out_len);
            sponge_in_steps(init, out, out_len, message_lens[m], steps[s], true);
            CHECK_BYTES(out, expected, out_len);
        }
    }
}

// An init function starts a sponge over, whatever the sponge has been
// through: here the other function, left in the middle of its output.
static void test_restart(void (*before)(struct keccak *), void (*init)(struct keccak *),
                         hash_function *hash)
{
    struct keccak sponge;
    uint8_t out[64];
    uint8_t expected[64];

    before(&sponge);
    keccak_absorb(&sponge, pattern, 300);
    keccak_squeeze(&sponge, out, 10);

    init(&sponge);
    keccak_absorb(&sponge, pattern, 100);
    keccak_squeeze(&sponge, out, sizeof out);
    hash(expected, sizeof expected, pattern, 100);
    CHECK_BYTES(out, expected, sizeof out);
}

// A sponge is all in its struct. A copy that is made before the input
// ends, in the middle of a block or at the end of one, goes on from there
// with input of its own, and one that is made while the output is taken
// gives the output that the first gives from there.
static void test_copy(void (*init)(struct keccak *), hash_function *hash, size_t rate)
{
    const size_t splits[] = {0, 1, rate - 1, rate, rate + 1, 300};
    uint8_t joined[600];
    uint8_t out[2][200];
    uint8_t expected[200];

    for (size_t s = 0; s < COUNT(splits); s++) {
        const size_t split = splits[s];
        struct keccak first;
        struct keccak second;

        init(&first);
        keccak_absorb(&first, pattern, split);
        second = first;
        keccak_absorb(&first, pattern + split, 500 - split);
        keccak_absorb(&second, pattern + 100, 77);
        keccak_squeeze(&first, out[0], 64);
        keccak_squeeze(&second, out[1], 64);
        hash(expected, 64, pattern, 500);
        CHECK_BYTES(out[0], expected, 64);
        memcpy(joined, pattern, split);
        memcpy(joined + split, pattern + 100, 77);
        hash(expected, 64, joined, split + 77);
        CHECK_BYTES(out[1], expected, 64);

        init(&first);
        keccak_absorb(&first, pattern, 200);
        keccak_squeeze(&first, out[0], split % 200);
        second = first;
        keccak_squeeze(&first, out[0], 200 - split % 200);
        keccak_squeeze(&second, out[1], 200 - split % 200);
        hash(expected, 200, pattern, 200);
        CHECK_BYTES(out[0], expected + split % 200, 200 - split % 200);
        CHECK_BYTES(out[1], expected + split % 200, 200 - split % 200);
    }
}

static void absorb_a_byte(void *sponge)
{
    keccak_absorb(sponge, pattern, 1);
}

static void squeeze_a_byte(void *sponge)
{
    uint8_t out[1];

    keccak_squeeze(sponge, out, sizeof out);
}

// A sponge takes no input once output has been asked of it, and one that
// no init function has started is not a sponge. Both are mistakes of the
// caller, which an assertion stops.
static void test_misuse(void (*init)(struct keccak *))
{
    struct keccak sponge;
    struct keccak unstarted = {};
    uint8_t out[1];

    init(&sponge);
    CHECK(!check_aborts(absorb_a_byte, &sponge));
    CHECK(!check_aborts(squeeze_a_byte, &sponge));
    keccak_squeeze(&sponge, out, sizeof out);
    CHECK(check_aborts(absorb_a_byte, &sponge));
    CHECK(!check_aborts(squeeze_a_byte, &sponge));

    CHECK(check_aborts(absorb_a_byte, &unstarted));
    CHECK(check_aborts(squeeze_a_byte, &unstarted));
}

typedef void batch_function(uint8_t *const out[], size_t out_len, const uint8_t *const in[],
                            size_t in_len, size_t count);

struct batch {
    const char *name;
    batch_function *hash_batch;
    // The function for one input, which every output is held to.
    hash_function *hash;
    size_t rate;
    const char *sweep;
};

static const struct batch batches[] = {
    {"SHAKE128 batch", shake128_batch, shake128, 168, shake128_sweep},
    {"SHAKE256 batch", shake256_batch, shake256, 136, shake256_sweep},
};

// The outputs of the last batch_checked() call. Output k starts at byte
// k % ALIGNMENTS of its buffer.
static uint8_t batch_outs[BATCH_MAX][ALIGNMENTS + OUTPUT_MAX + 1];

// Hashes `count` different inputs at once. Checks that every output is
// what its input gives alone, and that nothing else was written: not
// around an output, and not for an input beyond the count.
static void batch_checked(const struct batch *batch, size_t count, size_t in_len, size_t out_len)
{
    uint8_t expected[OUTPUT_MAX];
    const uint8_t *in[BATCH_MAX];
    uint8_t *out[BATCH_MAX];

    assert(count <= BATCH_MAX && out_len <= OUTPUT_MAX);
    memset(batch_outs, UNWRITTEN, sizeof batch_outs);
    for (size_t k = 0; k < BATCH_MAX; k++) {
        in[k] = pattern + 37 * k;
        out[k] = batch_outs[k] + k % ALIGNMENTS;
    }
    batch->hash_batch(out, out_len, in, in_len, count);
    for (size_t k = 0; k < BATCH_MAX; k++) {
        const size_t before = k % ALIGNMENTS;
        const size_t written = k < count ? out_len : 0;

        batch->hash(expected, written, in[k], in_len);
        CHECK_BYTES(out[k], expected, written);
        CHECK(unwritten(batch_outs[k], before));
        CHECK(unwritten(out[k] + written, sizeof batch_outs[k] - before - written));
    }
}

// The sweep of the function for one input, nine inputs at a time: a full
// group of the widest code and one input more. The first input of a batch
// is the message of that sweep, so its outputs meet the same digest.
static void test_batch_sweep(const struct batch *batch)
{
    const size_t rate = batch->rate;
    struct keccak outputs;
    uint8_t digest[64];
    uint8_t expected[64];

    shake256_init(&outputs);
    for (size_t message_len = 0; message_len < 3 * rate + 2; message_len++) {
        const size_t out_len = sweep_out_len(rate, message_len);

        batch_checked(batch, 9, message_len, out_len);
        keccak_absorb(&outputs, batch_outs[0], out_len);
    }
    keccak_squeeze(&outputs, digest, sizeof digest);

    CHECK(unhex(expected, sizeof expected, batch->sweep) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// Every count from none to past two full groups, which is every way of
// dividing a batch between the wide code and the code for one input.
static void test_batch_counts(const struct batch *batch)
{
    const size_t rate = batch->rate;
    const size_t in_lens[] = {0, 1, 33, 96, 128, rate - 1, rate, rate + 1, 2 * rate + 40};
    const size_t out_lens[] = {0, 1, 32, 64, rate, rate + 1, 2 * rate + 9};

    for (size_t count = 0; count <= BATCH_MAX; count++) {
        for (size_t i = 0; i < COUNT(in_lens); i++) {
            for (size_t o = 0; o < COUNT(out_lens); o++) {
                batch_checked(batch, count, in_lens[i], out_lens[o]);
            }
        }
    }

    // No inputs need no arrays.
    batch->hash_batch(nullptr, 32, nullptr, 32, 0);
}

// An output may lie anywhere over the input it is computed from. The
// first case is a step of a hash chain: the digest replaces the value
// that was hashed, at the end of a 96-byte input.
static void test_batch_in_place(const struct batch *batch)
{
    const size_t rate = batch->rate;
    const struct {
        size_t in_len, out_len, offset;
    } cases[] = {
        {96, 32, 64},        {128, 64, 0},   {64, 200, 0},
        {300, 300, 100},     {rate, rate, 0}, {2 * rate + 1, 3 * rate, 7},
    };
    const size_t counts[] = {1, 3, 4, 5, 8, 9, BATCH_MAX};
    static uint8_t buffers[BATCH_MAX][OUTPUT_MAX];
    static uint8_t expected[BATCH_MAX][OUTPUT_MAX];
    const uint8_t *in[BATCH_MAX];
    uint8_t *out[BATCH_MAX];

    for (size_t c = 0; c < COUNT(cases); c++) {
        const size_t in_len = cases[c].in_len;
        const size_t out_len = cases[c].out_len;
        const size_t offset = cases[c].offset;

        assert(in_len <= OUTPUT_MAX && offset + out_len <= OUTPUT_MAX);
        for (size_t n = 0; n < COUNT(counts); n++) {
            for (size_t k = 0; k < BATCH_MAX; k++) {
                memcpy(buffers[k], pattern + 41 * k, sizeof buffers[k]);
                batch->hash(expected[k], out_len, buffers[k], in_len);
                in[k] = buffers[k];
                out[k] = buffers[k] + offset;
            }
            batch->hash_batch(out, out_len, in, in_len, counts[n]);
            for (size_t k = 0; k < BATCH_MAX; k++) {
                const uint8_t *before = pattern + 41 * k;
                const size_t written = k < counts[n] ? out_len : 0;

                CHECK_BYTES(out[k], expected[k], written);
                CHECK(memcmp(buffers[k], before, offset) == 0);
                CHECK(memcmp(out[k] + written, before + offset + written,
                             sizeof buffers[k] - offset - written) == 0);
            }
        }
    }
}

// No input at all is the empty message, for every input of a batch.
static void test_batch_of_nothing(const struct batch *batch)
{
    uint8_t outs[BATCH_MAX][64];
    uint8_t expected[64];
    const uint8_t *in[BATCH_MAX] = {};
    uint8_t *out[BATCH_MAX];

    for (size_t k = 0; k < BATCH_MAX; k++) {
        out[k] = outs[k];
    }
    memset(outs, UNWRITTEN, sizeof outs);
    batch->hash(expected, sizeof expected, nullptr, 0);
    batch->hash_batch(out, sizeof expected, in, 0, BATCH_MAX);
    for (size_t k = 0; k < BATCH_MAX; k++) {
        CHECK_BYTES(outs[k], expected, sizeof expected);
    }
}

// The longest key, customization string and output of cSHAKE256 and of
// KMAC256 in a test.
enum : size_t { KMAC_MAX = 8192 };

// cSHAKE256 of a message that is absorbed in two calls, the first with
// `first` bytes of it, into an output that is squeezed in two, the first
// with a third of it. Checks that the output was written and nothing after
// it.
static void cshake_checked(uint8_t out[static KMAC_MAX + 1], size_t out_len,
                           const uint8_t *custom, size_t custom_len, const uint8_t *message,
                           size_t message_len, size_t first)
{
    struct keccak sponge;

    assert(first <= message_len);
    memset(out, UNWRITTEN, KMAC_MAX + 1);
    cshake256_init(&sponge, custom, custom_len);
    keccak_absorb(&sponge, message, first);
    keccak_absorb(&sponge, message + first, message_len - first);
    keccak_squeeze(&sponge, out, out_len / 3);
    keccak_squeeze(&sponge, out + out_len / 3, out_len - out_len / 3);
    CHECK(unwritten(out + out_len, KMAC_MAX + 1 - out_len));
}

static void test_cshake(void)
{
    static uint8_t source[KMAC_MAX];
    static uint8_t out[KMAC_MAX + 1];
    static uint8_t again[KMAC_MAX + 1];
    uint8_t custom[32];
    uint8_t message[200];
    uint8_t expected[64];
    uint8_t digest[64];
    struct keccak outputs;

    // The samples of NIST.
    for (size_t v = 0; v < COUNT(cshake256_vectors); v++) {
        const size_t custom_len = unhex(custom, sizeof custom, cshake256_vectors[v].custom);
        const size_t message_len = unhex(message, sizeof message, cshake256_vectors[v].message);
        const size_t out_len = unhex(expected, sizeof expected, cshake256_vectors[v].output);

        cshake_checked(out, out_len, custom, custom_len, message, message_len, 0);
        CHECK_BYTES(out, expected, out_len);
    }

    // Customization strings, messages and outputs of many lengths, through
    // one digest of the outputs. A message gives the same output however
    // it is split between calls.
    shake256_init(&outputs);
    for (size_t n = 0; n < CSHAKE256_SWEEP; n++) {
        const size_t custom_len = 11 * n % 277;
        const size_t message_len = 13 * n % 280;
        const size_t out_len = 17 * n % 300;

        cshake_checked(out, out_len, pattern, custom_len, pattern + CSHAKE256_MESSAGE_AT,
                       message_len, message_len);
        keccak_absorb(&outputs, out, out_len);
        cshake_checked(again, out_len, pattern, custom_len, pattern + CSHAKE256_MESSAGE_AT,
                       message_len, message_len / 3);
        CHECK_BYTES(again, out, out_len);
    }
    keccak_squeeze(&outputs, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, cshake256_sweep) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);

    // A string whose length takes a byte more to encode than that of the
    // string before.
    fill_pattern(source, sizeof source);
    for (size_t v = 0; v < COUNT(cshake256_long); v++) {
        const struct cshake256_long *vector = &cshake256_long[v];

        cshake_checked(out, vector->out_len, source, vector->custom_len, source,
                       vector->message_len, 0);
        shake256(digest, sizeof digest, out, vector->out_len);
        CHECK(unhex(expected, sizeof expected, vector->digest) == sizeof expected);
        CHECK_BYTES(digest, expected, sizeof digest);
    }

    // Without a string the function is SHAKE256, whether the string is
    // null or has no bytes.
    cshake_checked(out, 100, nullptr, 0, pattern, 200, 0);
    shake256(again, 100, pattern, 200);
    CHECK_BYTES(out, again, 100);
    cshake_checked(out, 100, pattern, 0, pattern, 200, 0);
    CHECK_BYTES(out, again, 100);

    // With one it is another function, and another for each string, also
    // for one that is the start of the other.
    cshake_checked(out, 64, pattern, 5, pattern, 200, 0);
    CHECK(memcmp(out, again, 64) != 0);
    cshake_checked(again, 64, pattern, 6, pattern, 200, 0);
    CHECK(memcmp(out, again, 64) != 0);

    // The length of the output is not hashed: a shorter output is the
    // start of a longer one.
    cshake_checked(again, 32, pattern, 5, pattern, 200, 0);
    CHECK_BYTES(again, out, 32);

    // cshake256_init starts a sponge over, whatever it has been through.
    shake128_init(&outputs);
    keccak_absorb(&outputs, pattern, 300);
    keccak_squeeze(&outputs, digest, 10);
    cshake256_init(&outputs, pattern, 5);
    keccak_absorb(&outputs, pattern, 200);
    keccak_squeeze(&outputs, again, 64);
    CHECK_BYTES(again, out, 64);
}

// KMAC256 of a message that is absorbed in two calls, the first with
// `first` bytes of it. Checks that the output was written and nothing
// after it.
static void kmac_checked(uint8_t out[static KMAC_MAX + 1], size_t out_len, const uint8_t *key,
                         size_t key_len, const uint8_t *custom, size_t custom_len,
                         const uint8_t *message, size_t message_len, size_t first)
{
    struct keccak sponge;

    assert(first <= message_len);
    memset(out, UNWRITTEN, KMAC_MAX + 1);
    kmac256_init(&sponge, key, key_len, custom, custom_len);
    keccak_absorb(&sponge, message, first);
    keccak_absorb(&sponge, message + first, message_len - first);
    kmac256_finish(&sponge, out, out_len);
    CHECK(unwritten(out + out_len, KMAC_MAX + 1 - out_len));
}

static void absorb_after_kmac(void *)
{
    struct keccak sponge;
    uint8_t out[32];

    kmac256_init(&sponge, pattern, 32, nullptr, 0);
    kmac256_finish(&sponge, out, sizeof out);
    keccak_absorb(&sponge, pattern, 1);
}

static void test_kmac(void)
{
    static uint8_t source[KMAC_MAX];
    static uint8_t out[KMAC_MAX + 1];
    static uint8_t again[KMAC_MAX + 1];
    uint8_t key[32];
    uint8_t custom[32];
    uint8_t message[200];
    uint8_t expected[64];
    uint8_t digest[64];
    struct keccak outputs;

    // The samples of NIST.
    for (size_t v = 0; v < COUNT(kmac256_vectors); v++) {
        const size_t key_len = unhex(key, sizeof key, kmac256_vectors[v].key);
        const size_t custom_len = unhex(custom, sizeof custom, kmac256_vectors[v].custom);
        const size_t message_len = unhex(message, sizeof message, kmac256_vectors[v].message);
        const size_t out_len = unhex(expected, sizeof expected, kmac256_vectors[v].output);

        kmac_checked(out, out_len, key, key_len, custom, custom_len, message, message_len, 0);
        CHECK_BYTES(out, expected, out_len);
    }

    // Keys, customization strings, messages and outputs of many lengths,
    // through one digest of the outputs. A message gives the same output
    // however it is split between calls.
    shake256_init(&outputs);
    for (size_t n = 0; n < KMAC256_SWEEP; n++) {
        const size_t key_len = 7 * n % 141;
        const size_t custom_len = 11 * n % 136;
        const size_t message_len = 13 * n % 280;
        const size_t out_len = 17 * n % 300;

        kmac_checked(out, out_len, pattern, key_len, pattern + KMAC256_CUSTOM_AT, custom_len,
                     pattern + KMAC256_MESSAGE_AT, message_len, message_len);
        keccak_absorb(&outputs, out, out_len);
        kmac_checked(again, out_len, pattern, key_len, pattern + KMAC256_CUSTOM_AT, custom_len,
                     pattern + KMAC256_MESSAGE_AT, message_len, message_len / 3);
        CHECK_BYTES(again, out, out_len);
    }
    keccak_squeeze(&outputs, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, kmac256_sweep) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);

    // Lengths whose encoding takes a byte more than that of the length
    // before.
    fill_pattern(source, sizeof source);
    for (size_t v = 0; v < COUNT(kmac256_long); v++) {
        const struct kmac256_long *vector = &kmac256_long[v];

        kmac_checked(out, vector->out_len, source, vector->key_len, source, vector->custom_len,
                     source, vector->message_len, 0);
        shake256(digest, sizeof digest, out, vector->out_len);
        CHECK(unhex(expected, sizeof expected, vector->digest) == sizeof expected);
        CHECK_BYTES(digest, expected, sizeof digest);
    }

    // Nothing at all is the empty key, string, message and output.
    kmac_checked(out, 64, pattern, 0, pattern, 0, pattern, 0, 0);
    kmac_checked(again, 64, nullptr, 0, nullptr, 0, nullptr, 0, 0);
    CHECK_BYTES(again, out, 64);
    kmac_checked(again, 0, pattern, 32, nullptr, 0, pattern, 5, 0);
    kmac256_init(&outputs, pattern, 32, nullptr, 0);
    kmac256_finish(&outputs, nullptr, 0);

    // The length of the output is part of what is hashed, so a shorter
    // output is not the start of a longer one.
    kmac_checked(out, 64, pattern, 32, nullptr, 0, pattern, 5, 0);
    kmac_checked(again, 32, pattern, 32, nullptr, 0, pattern, 5, 0);
    CHECK(memcmp(again, out, 32) != 0);

    // kmac256_init starts a sponge over, whatever it has been through.
    shake128_init(&outputs);
    keccak_absorb(&outputs, pattern, 300);
    keccak_squeeze(&outputs, digest, 10);
    kmac256_init(&outputs, pattern, 32, nullptr, 0);
    keccak_absorb(&outputs, pattern, 5);
    kmac256_finish(&outputs, again, 64);
    CHECK_BYTES(again, out, 64);

    // And when the output has been written, the sponge takes no more.
    CHECK(check_aborts(absorb_after_kmac, nullptr));
}

void test_keccak(void)
{
    fill_pattern(pattern, sizeof pattern);

    test_implementation();
    test_permutation();
    for (size_t f = 0; f < COUNT(functions); f++) {
        const unsigned long failures = check_failures;

        test_known_answers(&functions[f]);
        test_sweep(&functions[f]);
        test_in_place(&functions[f]);
        if (check_failures != failures) {
            printf("  in %s\n", functions[f].name);
        }
    }
    test_incremental(shake128_init, shake128, 168);
    test_incremental(shake256_init, shake256, 136);
    test_copy(shake128_init, shake128, 168);
    test_copy(shake256_init, shake256, 136);
    test_restart(shake256_init, shake128_init, shake128);
    test_restart(shake128_init, shake256_init, shake256);
    test_misuse(shake128_init);
    test_misuse(shake256_init);
    test_cshake();
    test_kmac();
    for (size_t b = 0; b < COUNT(batches); b++) {
        const unsigned long failures = check_failures;

        test_batch_sweep(&batches[b]);
        test_batch_counts(&batches[b]);
        test_batch_in_place(&batches[b]);
        test_batch_of_nothing(&batches[b]);
        if (check_failures != failures) {
            printf("  in %s\n", batches[b].name);
        }
    }
}
