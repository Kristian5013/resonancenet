// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/chachapoly.h"

#include "crypto/cpu.h"
#include "crypto/keccak.h"
#include "test/check.h"
#include "test/crypto/chachapoly_vectors.h"
#include "test/suites.h"

#include <assert.h>
#include <string.h>

// The lengths of RFC 8439, in numbers.
static_assert(CHACHAPOLY_KEY_BYTES == 32 && CHACHAPOLY_NONCE_BYTES == 12);
static_assert(CHACHAPOLY_TAG_BYTES == 16);
static_assert(CHACHAPOLY_MESSAGE_MAX == 274877906880);

enum : size_t {
    // The test pattern holds a key, a nonce and the longest text, one after
    // another. Additional data is its first bytes.
    NONCE_AT = CHACHAPOLY_KEY_BYTES,
    TEXT_AT = NONCE_AT + CHACHAPOLY_NONCE_BYTES,
    TEXT_MAX = 70000,
    PATTERN_LEN = TEXT_AT + TEXT_MAX,
    // The longest additional data.
    AAD_MAX = CHACHAPOLY_AAD_SWEEP_MAX,
    // An output is followed by this many bytes that hold UNWRITTEN before a
    // call. One that no longer does was written by mistake.
    GUARD = 64,
    DIGEST_LEN = 64,
};

enum : uint8_t { UNWRITTEN = 0x5c };

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

static uint8_t pattern[PATTERN_LEN];
static const uint8_t *const key = pattern;
static const uint8_t *const nonce = pattern + NONCE_AT;
static const uint8_t *const text = pattern + TEXT_AT;

// What the functions write to: an output, the same output written in
// place, and a text that was opened.
static uint8_t output[TEXT_MAX + GUARD];
static uint8_t in_place[TEXT_MAX + GUARD];
static uint8_t opened[TEXT_MAX + GUARD];

static bool unwritten(const uint8_t *bytes, size_t len)
{
    return all_bytes(bytes, len, UNWRITTEN);
}

// The cipher, with a check that it wrote len bytes and none after them.
static void stream_checked(uint8_t *out, const uint8_t *in, size_t len, const uint8_t *with_key,
                           const uint8_t *with_nonce, uint32_t counter)
{
    memset(out + len, UNWRITTEN, GUARD);
    chacha20(out, in, len, with_key, with_nonce, counter);
    CHECK(unwritten(out + len, GUARD));
}

// The same for the two functions of authenticated encryption. The tag has
// a guard as well.
static void seal_checked(uint8_t *ciphertext, uint8_t tag[static CHACHAPOLY_TAG_BYTES + GUARD],
                         const uint8_t *plaintext, size_t len, const uint8_t *aad, size_t aad_len,
                         const uint8_t *with_nonce, const uint8_t *with_key)
{
    memset(ciphertext + len, UNWRITTEN, GUARD);
    memset(tag, UNWRITTEN, CHACHAPOLY_TAG_BYTES + GUARD);
    chachapoly_seal(ciphertext, tag, plaintext, len, aad, aad_len, with_nonce, with_key);
    CHECK(unwritten(ciphertext + len, GUARD));
    CHECK(unwritten(tag + CHACHAPOLY_TAG_BYTES, GUARD));
}

static bool open_checked(uint8_t *plaintext, const uint8_t *ciphertext, size_t len,
                         const uint8_t *tag, const uint8_t *aad, size_t aad_len,
                         const uint8_t *with_nonce, const uint8_t *with_key)
{
    memset(plaintext + len, UNWRITTEN, GUARD);
    const bool valid =
        chachapoly_open(plaintext, ciphertext, len, tag, aad, aad_len, with_nonce, with_key);
    CHECK(unwritten(plaintext + len, GUARD));
    return valid;
}

// The vectors of the RFC for the cipher. It decrypts as it encrypts.
static void test_stream_vectors(void)
{
    for (size_t v = 0; v < COUNT(chacha20_vectors); v++) {
        const struct chacha20_vector *vector = &chacha20_vectors[v];
        uint8_t vector_key[CHACHAPOLY_KEY_BYTES];
        uint8_t vector_nonce[CHACHAPOLY_NONCE_BYTES];
        uint8_t plaintext[512];
        uint8_t ciphertext[512];

        CHECK(unhex(vector_key, sizeof vector_key, vector->key) == sizeof vector_key);
        CHECK(unhex(vector_nonce, sizeof vector_nonce, vector->nonce) == sizeof vector_nonce);
        const size_t len = unhex(plaintext, sizeof plaintext, vector->plaintext);
        CHECK(unhex(ciphertext, sizeof ciphertext, vector->ciphertext) == len);

        stream_checked(output, plaintext, len, vector_key, vector_nonce, vector->counter);
        CHECK_BYTES(output, ciphertext, len);
        stream_checked(opened, ciphertext, len, vector_key, vector_nonce, vector->counter);
        CHECK_BYTES(opened, plaintext, len);
    }
}

// Texts of every length, from several blocks of the key stream on: what the
// transcription makes of them, written to another place and in place.
static void test_stream_sweep(void)
{
    for (size_t s = 0; s < COUNT(chacha20_sweeps); s++) {
        const uint32_t counter = chacha20_sweeps[s].counter;
        uint8_t expected[DIGEST_LEN];
        uint8_t digest[DIGEST_LEN];
        struct keccak outputs;

        shake256_init(&outputs);
        for (size_t len = 0; len <= CHACHA20_SWEEP_MAX; len++) {
            stream_checked(output, text, len, key, nonce, counter);
            keccak_absorb(&outputs, output, len);

            memcpy(in_place, text, len);
            stream_checked(in_place, in_place, len, key, nonce, counter);
            CHECK_BYTES(in_place, output, len);
        }
        keccak_squeeze(&outputs, digest, sizeof digest);
        CHECK(unhex(expected, sizeof expected, chacha20_sweeps[s].digest) == sizeof expected);
        CHECK_BYTES(digest, expected, sizeof digest);
    }
}

// The key stream is one stream wherever a call starts in it: a text
// encrypted from a later block on is the rest of the text encrypted from
// the first.
static void test_stream_blocks(void)
{
    static const uint32_t counters[] = {0, 5, UINT32_MAX - 17};

    for (size_t c = 0; c < COUNT(counters); c++) {
        stream_checked(output, text, CHACHA20_SWEEP_MAX, key, nonce, counters[c]);
        for (uint32_t block = 1; block <= 17; block++) {
            const size_t skipped = (size_t)block * 64;

            stream_checked(opened, text + skipped, CHACHA20_SWEEP_MAX - skipped, key, nonce,
                           counters[c] + block);
            CHECK_BYTES(opened, output + skipped, CHACHA20_SWEEP_MAX - skipped);
        }
    }
}

// The vectors of the RFC for authenticated encryption, sealed and opened,
// to another place and in place.
static void test_sealed_vectors(void)
{
    for (size_t v = 0; v < COUNT(chachapoly_vectors); v++) {
        const struct chachapoly_vector *vector = &chachapoly_vectors[v];
        uint8_t vector_key[CHACHAPOLY_KEY_BYTES];
        uint8_t vector_nonce[CHACHAPOLY_NONCE_BYTES];
        uint8_t aad[16];
        uint8_t plaintext[512];
        uint8_t ciphertext[512];
        uint8_t expected_tag[CHACHAPOLY_TAG_BYTES];
        uint8_t tag[CHACHAPOLY_TAG_BYTES + GUARD];

        CHECK(unhex(vector_key, sizeof vector_key, vector->key) == sizeof vector_key);
        CHECK(unhex(vector_nonce, sizeof vector_nonce, vector->nonce) == sizeof vector_nonce);
        const size_t aad_len = unhex(aad, sizeof aad, vector->aad);
        const size_t len = unhex(plaintext, sizeof plaintext, vector->plaintext);
        CHECK(unhex(ciphertext, sizeof ciphertext, vector->ciphertext) == len);
        CHECK(unhex(expected_tag, sizeof expected_tag, vector->tag) == sizeof expected_tag);

        seal_checked(output, tag, plaintext, len, aad, aad_len, vector_nonce, vector_key);
        CHECK_BYTES(output, ciphertext, len);
        CHECK_BYTES(tag, expected_tag, sizeof expected_tag);
        CHECK(open_checked(opened, ciphertext, len, expected_tag, aad, aad_len, vector_nonce,
                           vector_key));
        CHECK_BYTES(opened, plaintext, len);

        memcpy(in_place, plaintext, len);
        seal_checked(in_place, tag, in_place, len, aad, aad_len, vector_nonce, vector_key);
        CHECK_BYTES(in_place, ciphertext, len);
        CHECK_BYTES(tag, expected_tag, sizeof expected_tag);
        CHECK(open_checked(in_place, in_place, len, expected_tag, aad, aad_len, vector_nonce,
                           vector_key));
        CHECK_BYTES(in_place, plaintext, len);
    }
}

// Seals a text of the pattern with additional data of the pattern, in both
// ways, and opens it in both ways. The ciphertext is left in `output` and
// the tag in `tag`.
static void seal_and_open(uint8_t tag[static CHACHAPOLY_TAG_BYTES + GUARD], size_t len,
                          size_t aad_len)
{
    uint8_t second[CHACHAPOLY_TAG_BYTES + GUARD];

    seal_checked(output, tag, text, len, pattern, aad_len, nonce, key);
    CHECK(open_checked(opened, output, len, tag, pattern, aad_len, nonce, key));
    CHECK_BYTES(opened, text, len);

    memcpy(in_place, text, len);
    seal_checked(in_place, second, in_place, len, pattern, aad_len, nonce, key);
    CHECK_BYTES(in_place, output, len);
    CHECK_BYTES(second, tag, CHACHAPOLY_TAG_BYTES);
    CHECK(open_checked(in_place, in_place, len, tag, pattern, aad_len, nonce, key));
    CHECK_BYTES(in_place, text, len);
}

static void check_digest(struct keccak *outputs, const char *expected_hex)
{
    uint8_t expected[DIGEST_LEN];
    uint8_t digest[DIGEST_LEN];

    keccak_squeeze(outputs, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, expected_hex) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// Texts of every length, each with additional data that ends before, on or
// after the blocks of the authenticator.
static void test_sealed_sweep(void)
{
    uint8_t tag[CHACHAPOLY_TAG_BYTES + GUARD];
    struct keccak outputs;

    shake256_init(&outputs);
    for (size_t len = 0; len <= CHACHAPOLY_SWEEP_MAX; len++) {
        seal_and_open(tag, len, len % CHACHAPOLY_SWEEP_AAD_LENGTHS);
        keccak_absorb(&outputs, output, len);
        keccak_absorb(&outputs, tag, CHACHAPOLY_TAG_BYTES);
    }
    check_digest(&outputs, chachapoly_sweep);
}

// Additional data of every length.
static void test_aad_sweep(void)
{
    uint8_t tag[CHACHAPOLY_TAG_BYTES + GUARD];
    struct keccak outputs;

    shake256_init(&outputs);
    for (size_t aad_len = 0; aad_len <= CHACHAPOLY_AAD_SWEEP_MAX; aad_len++) {
        seal_and_open(tag, CHACHAPOLY_AAD_SWEEP_TEXT, aad_len);
        keccak_absorb(&outputs, output, CHACHAPOLY_AAD_SWEEP_TEXT);
        keccak_absorb(&outputs, tag, CHACHAPOLY_TAG_BYTES);
    }
    check_digest(&outputs, chachapoly_aad_sweep);
}

// Texts of many batches.
static void test_long(void)
{
    for (size_t v = 0; v < COUNT(chachapoly_long); v++) {
        const size_t len = chachapoly_long[v].len;
        uint8_t tag[CHACHAPOLY_TAG_BYTES + GUARD];
        struct keccak outputs;

        assert(len <= TEXT_MAX);
        seal_and_open(tag, len, chachapoly_long[v].aad_len);
        shake256_init(&outputs);
        keccak_absorb(&outputs, output, len);
        keccak_absorb(&outputs, tag, CHACHAPOLY_TAG_BYTES);
        check_digest(&outputs, chachapoly_long[v].digest);
    }
}

// What was sealed, for the test below to change and to open.
struct sealed {
    uint8_t key[CHACHAPOLY_KEY_BYTES];
    uint8_t nonce[CHACHAPOLY_NONCE_BYTES];
    uint8_t aad[AAD_MAX];
    size_t aad_len;
    size_t len;
    uint8_t tag[CHACHAPOLY_TAG_BYTES + GUARD];
};

// Opens the ciphertext in `output` and checks that it is refused, with
// zeros where the plaintext would be: once to another place and once in
// place, which costs the ciphertext, so that goes to a copy.
static void check_refused(const struct sealed *sealed, size_t len)
{
    memset(opened, UNWRITTEN, len);
    CHECK(!open_checked(opened, output, len, sealed->tag, sealed->aad, sealed->aad_len,
                        sealed->nonce, sealed->key));
    CHECK(all_bytes(opened, len, 0));

    memcpy(in_place, output, len);
    CHECK(!open_checked(in_place, in_place, len, sealed->tag, sealed->aad, sealed->aad_len,
                        sealed->nonce, sealed->key));
    CHECK(all_bytes(in_place, len, 0));
}

// A sealed text opens only as it was sealed: with any bit of the tag, the
// ciphertext, the additional data, the nonce or the key changed, or a byte
// of the ciphertext or of the additional data missing, it is refused.
static void test_tampering(void)
{
    static const size_t lengths[] = {0,   1,   15,   16,   17,   63,   64,   65,
                                     447, 448, 449,  511,  512,  513,  1023, 1024,
                                     1025, 1535, 1536, 1537, 2047, 2048, 2100};
    static const size_t aad_lengths[] = {0, 1, 13, 16, 17, 40};
    enum : size_t { HALF_TAG = CHACHAPOLY_TAG_BYTES / 2 };

    for (size_t l = 0; l < COUNT(lengths); l++) {
        const size_t len = lengths[l];
        struct sealed sealed;

        memcpy(sealed.key, key, sizeof sealed.key);
        memcpy(sealed.nonce, nonce, sizeof sealed.nonce);
        memcpy(sealed.aad, pattern, sizeof sealed.aad);
        sealed.aad_len = aad_lengths[l % COUNT(aad_lengths)];
        sealed.len = len;
        seal_checked(output, sealed.tag, text, len, sealed.aad, sealed.aad_len, sealed.nonce,
                     sealed.key);
        CHECK(open_checked(opened, output, len, sealed.tag, sealed.aad, sealed.aad_len,
                           sealed.nonce, sealed.key));
        CHECK_BYTES(opened, text, len);

        for (size_t bit = 0; bit < 8 * CHACHAPOLY_TAG_BYTES; bit++) {
            sealed.tag[bit / 8] ^= (uint8_t)(1 << bit % 8);
            check_refused(&sealed, len);
            sealed.tag[bit / 8] ^= (uint8_t)(1 << bit % 8);
        }
        // The two halves of the tag changed alike, and every bit of it.
        for (size_t bit = 0; bit < 8 * HALF_TAG; bit++) {
            sealed.tag[bit / 8] ^= (uint8_t)(1 << bit % 8);
            sealed.tag[bit / 8 + HALF_TAG] ^= (uint8_t)(1 << bit % 8);
            check_refused(&sealed, len);
            sealed.tag[bit / 8] ^= (uint8_t)(1 << bit % 8);
            sealed.tag[bit / 8 + HALF_TAG] ^= (uint8_t)(1 << bit % 8);
        }
        for (size_t i = 0; i < CHACHAPOLY_TAG_BYTES; i++) {
            sealed.tag[i] ^= 0xff;
        }
        check_refused(&sealed, len);
        for (size_t i = 0; i < CHACHAPOLY_TAG_BYTES; i++) {
            sealed.tag[i] ^= 0xff;
        }
        // Bytes of the ciphertext at its ends, and in every block of 16 of
        // the first batches.
        for (size_t at = 0; at < len; at += at < 1100 ? 7 : 97) {
            output[at] ^= (uint8_t)(1 << at % 8);
            check_refused(&sealed, len);
            output[at] ^= (uint8_t)(1 << at % 8);
        }
        if (len != 0) {
            output[len - 1] ^= 0x80;
            check_refused(&sealed, len);
            output[len - 1] ^= 0x80;
            // The tag of a text is not that of the text without its last
            // byte, nor of the text with a byte more, which is here the
            // byte that follows it in the buffer.
            check_refused(&sealed, len - 1);
        }
        output[len] = 0;
        check_refused(&sealed, len + 1);

        for (size_t at = 0; at < sealed.aad_len; at++) {
            sealed.aad[at] ^= (uint8_t)(1 << at % 8);
            check_refused(&sealed, len);
            sealed.aad[at] ^= (uint8_t)(1 << at % 8);
        }
        if (sealed.aad_len != 0) {
            sealed.aad_len--;
            check_refused(&sealed, len);
            sealed.aad_len++;
        }
        sealed.aad_len++;
        check_refused(&sealed, len);
        sealed.aad_len--;

        for (size_t bit = 0; bit < 8 * CHACHAPOLY_NONCE_BYTES; bit += 5) {
            sealed.nonce[bit / 8] ^= (uint8_t)(1 << bit % 8);
            check_refused(&sealed, len);
            sealed.nonce[bit / 8] ^= (uint8_t)(1 << bit % 8);
        }
        for (size_t bit = 0; bit < 8 * CHACHAPOLY_KEY_BYTES; bit += 7) {
            sealed.key[bit / 8] ^= (uint8_t)(1 << bit % 8);
            check_refused(&sealed, len);
            sealed.key[bit / 8] ^= (uint8_t)(1 << bit % 8);
        }

        // And it still opens, with everything as it was.
        CHECK(open_checked(opened, output, len, sealed.tag, sealed.aad, sealed.aad_len,
                           sealed.nonce, sealed.key));
        CHECK_BYTES(opened, text, len);
    }
}

// Where a text, its ciphertext and its tag lie in memory makes no
// difference: each of them is put at every place that a vector of 256 bits
// can begin at or beside.
static void test_places(void)
{
    enum : size_t { PLACES = 32, LEN_MAX = 1100, AAD_LEN = 13 };
    // A text that the code for AVX2 takes in one batch, whole batches, and
    // batches with a rest.
    static const size_t lengths[] = {65, 300, 1024, LEN_MAX};

    for (size_t l = 0; l < COUNT(lengths); l++) {
        const size_t len = lengths[l];
        uint8_t stream[LEN_MAX];
        uint8_t sealed[LEN_MAX];
        uint8_t tag[CHACHAPOLY_TAG_BYTES];

        chacha20(stream, text, len, key, nonce, 1);
        chachapoly_seal(sealed, tag, text, len, pattern, AAD_LEN, nonce, key);
        for (size_t place = 0; place < PLACES; place++) {
            uint8_t *from = opened + (5 * place + 3) % PLACES;
            uint8_t *to = output + place;
            uint8_t *back = in_place + (PLACES - place);
            uint8_t tags[PLACES + CHACHAPOLY_TAG_BYTES + GUARD];

            memcpy(from, text, len);
            stream_checked(to, from, len, key, nonce, 1);
            CHECK_BYTES(to, stream, len);

            seal_checked(to, tags + place, from, len, pattern, AAD_LEN, nonce, key);
            CHECK_BYTES(to, sealed, len);
            CHECK_BYTES(tags + place, tag, sizeof tag);
            CHECK(open_checked(back, to, len, tags + place, pattern, AAD_LEN, nonce, key));
            CHECK_BYTES(back, text, len);

            memcpy(to, text, len);
            seal_checked(to, tags + place, to, len, pattern, AAD_LEN, nonce, key);
            CHECK_BYTES(to, sealed, len);
            CHECK_BYTES(tags + place, tag, sizeof tag);
            CHECK(open_checked(to, to, len, tags + place, pattern, AAD_LEN, nonce, key));
            CHECK_BYTES(to, text, len);
        }
    }
}

// Nothing at all is the empty text and the empty additional data.
static void test_empty(void)
{
    uint8_t tag[CHACHAPOLY_TAG_BYTES + GUARD];
    uint8_t tag_of_nothing[CHACHAPOLY_TAG_BYTES];
    uint8_t none[1] = {0};

    seal_checked(output, tag, none, 0, none, 0, nonce, key);
    chachapoly_seal(nullptr, tag_of_nothing, nullptr, 0, nullptr, 0, nonce, key);
    CHECK_BYTES(tag_of_nothing, tag, sizeof tag_of_nothing);
    CHECK(chachapoly_open(nullptr, nullptr, 0, tag, nullptr, 0, nonce, key));
    tag[0] ^= 1;
    CHECK(!chachapoly_open(nullptr, nullptr, 0, tag, nullptr, 0, nonce, key));

    chacha20(nullptr, nullptr, 0, key, nonce, 0);
    chacha20(nullptr, nullptr, 0, key, nonce, UINT32_MAX);
}

// The calls that have to end in a failed assertion, and their neighbours
// that must not.

static void stream_to_the_end(void *argument)
{
    const size_t *len = argument;

    // Two blocks are left of the key stream.
    chacha20(output, text, *len, key, nonce, UINT32_MAX - 1);
}

#if SIZE_MAX > UINT32_MAX

static void seal_too_much(void *)
{
    uint8_t tag[CHACHAPOLY_TAG_BYTES];

    chachapoly_seal(output, tag, text, (size_t)CHACHAPOLY_MESSAGE_MAX + 1, nullptr, 0, nonce,
                    key);
}

static void open_too_much(void *argument)
{
    bool *valid = argument;
    uint8_t tag[CHACHAPOLY_TAG_BYTES] = {0};

    *valid = chachapoly_open(output, text, (size_t)CHACHAPOLY_MESSAGE_MAX + 1, tag, nullptr, 0,
                             nonce, key);
}

#endif

static void test_limits(void)
{
    size_t len = 128;

    CHECK(!check_aborts(stream_to_the_end, &len));
    len = 129;
    CHECK(check_aborts(stream_to_the_end, &len));
    // A part of a block is a block, also one that ends where a block of
    // the authenticator does.
    len = 144;
    CHECK(check_aborts(stream_to_the_end, &len));
    // Whole blocks beyond the end, and more than a number of 32 bits
    // counts.
    len = 192;
    CHECK(check_aborts(stream_to_the_end, &len));
#if SIZE_MAX > UINT32_MAX
    bool valid = false;

    len = (size_t)1 << 38;
    CHECK(check_aborts(stream_to_the_end, &len));
    CHECK(check_aborts(seal_too_much, nullptr));
    CHECK(check_aborts(open_too_much, &valid));
#endif
}

#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)

// How much of the stack the functions use. They clear nothing, so a caller
// with secrets clears after them, and chachapoly.h names cpu_wipe_shallow
// for it: they have to stay within what that reaches, with room to spare
// for the caller, and take little more than half of it. An unoptimized
// build is left out, as cpu.h says, and so is one with AddressSanitizer,
// which makes the frames of the code for AVX2 several times as large.

enum stack_operation { STACK_STREAM, STACK_SEAL, STACK_OPEN };

struct stack_call {
    enum stack_operation operation;
    size_t len;
    uint8_t tag[CHACHAPOLY_TAG_BYTES];
    bool valid;
};

static void stack_run(void *argument)
{
    struct stack_call *call = argument;

    switch (call->operation) {
    case STACK_STREAM:
        chacha20(output, text, call->len, key, nonce, 1);
        break;
    case STACK_SEAL:
        chachapoly_seal(output, call->tag, text, call->len, pattern, 3, nonce, key);
        break;
    case STACK_OPEN:
        call->valid =
            chachapoly_open(opened, output, call->len, call->tag, pattern, 3, nonce, key);
        break;
    }
}

static void test_stack(void)
{
    // Texts that the code for AVX2 takes in one batch, texts of several
    // batches with and without a rest, and a long one.
    static const size_t lengths[] = {0, 1, 63, 64, 65, 447, 448, 449, 511,
                                     512, 513, 1024, 1500, 4096, TEXT_MAX};
    const size_t most = CPU_WIPE_SHALLOW / 4 * 3;

    for (size_t l = 0; l < COUNT(lengths); l++) {
        struct stack_call call = {.len = lengths[l]};

        call.operation = STACK_STREAM;
        CHECK(check_stack(stack_run, &call).len <= most);
        call.operation = STACK_SEAL;
        CHECK(check_stack(stack_run, &call).len <= most);
        call.operation = STACK_OPEN;
        CHECK(check_stack(stack_run, &call).len <= most);
        CHECK(call.valid);
        CHECK_BYTES(opened, text, call.len);
        // A text that is refused takes one more step.
        call.tag[0] ^= 1;
        CHECK(check_stack(stack_run, &call).len <= most);
        CHECK(!call.valid);
    }
}

#endif

void test_chachapoly(void)
{
    fill_pattern(pattern, sizeof pattern);

    test_stream_vectors();
    test_stream_sweep();
    test_stream_blocks();
    test_sealed_vectors();
    test_sealed_sweep();
    test_aad_sweep();
    test_long();
    test_tampering();
    test_places();
    test_empty();
    test_limits();
#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)
    test_stack();
#endif
}
