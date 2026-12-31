// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Checks that ChaCha20-Poly1305 gives nothing of its secrets away by what
// it does with them: that no jump and no address of memory depends on a
// key, on a text or on the tag that a text should have.
//
// The program is run by Valgrind. It marks the secrets as undefined;
// Memcheck follows an undefined value through all that is computed from
// it, and reports where one decides a jump or serves as an address. So the
// test is whether
//
//     valgrind --error-exitcode=1 chachapoly_secrets
//
// succeeds, and the program on its own checks nothing.
//
// One jump does depend on a secret, and it has to: a text is opened or
// refused by whether its tag is the one that the key gives. Whether it is,
// is public, and nothing else about the tag that was expected is. So
// opening is run here in the steps that chachapoly_open is made of, and
// the answer of the comparison is marked as defined; that is the reason
// for this file to be chachapoly.c with a program after it.
#define chacha20 chachapoly_secrets_stream
#define chachapoly_seal chachapoly_secrets_seal
#define chachapoly_open chachapoly_secrets_open

#include "crypto/chachapoly.c"

#include <stdio.h>
#include <valgrind/memcheck.h>

enum : size_t {
    TEXT_MAX = 5000,
    AAD_MAX = 20,
};

static void mark_secret(void *bytes, size_t len)
{
    VALGRIND_MAKE_MEM_UNDEFINED(bytes, len);
}

static void mark_public(void *bytes, size_t len)
{
    VALGRIND_MAKE_MEM_DEFINED(bytes, len);
}

static uint8_t text[TEXT_MAX];
static uint8_t text_marked[TEXT_MAX];
static uint8_t expected[TEXT_MAX];
static uint8_t output[TEXT_MAX];

// Whether len bytes of the output, which are public from here on, are the
// bytes that are expected.
static bool output_is(const uint8_t *bytes, size_t len)
{
    mark_public(output, len);
    return len == 0 || memcmp(output, bytes, len) == 0;
}

// Runs the functions with their secrets marked and returns whether they
// gave what they give without the marks.
static bool run(void)
{
    // Texts that the code for AVX2 takes in one batch, texts of several
    // batches with and without a rest, and none.
    static const size_t lengths[] = {0, 1, 15, 16, 17, 63, 64, 65, 447, 448, 449,
                                     511, 512, 513, 1000, 1024, 1025, TEXT_MAX};
    static const size_t aad_lengths[] = {0, 3, 16, AAD_MAX};
    const struct chachapoly_backend *backend = chachapoly_select();
    uint8_t key[CHACHAPOLY_KEY_BYTES];
    uint8_t key_marked[CHACHAPOLY_KEY_BYTES];
    uint8_t nonce[CHACHAPOLY_NONCE_BYTES];
    uint8_t aad[AAD_MAX];
    bool same = true;

    for (size_t i = 0; i < sizeof text; i++) {
        text[i] = (uint8_t)(167 * i + 13);
    }
    memcpy(key, text, sizeof key);
    memcpy(nonce, text + sizeof key, sizeof nonce);
    memcpy(aad, text + sizeof key + sizeof nonce, sizeof aad);

    for (size_t l = 0; l < sizeof lengths / sizeof lengths[0]; l++) {
        const size_t len = lengths[l];
        const size_t aad_len = aad_lengths[l % (sizeof aad_lengths / sizeof aad_lengths[0])];
        uint8_t tag[CHACHAPOLY_TAG_BYTES];
        uint8_t tag_marked[CHACHAPOLY_TAG_BYTES];
        uint8_t tag_of_key[CHACHAPOLY_TAG_BYTES];
        uint32_t state[CHACHA20_WORDS];
        bool equal;

        // The key is secret and so is the text.
        memcpy(key_marked, key, sizeof key);
        memcpy(text_marked, text, len);
        mark_secret(key_marked, sizeof key_marked);
        mark_secret(text_marked, len);

        // The cipher. What it writes is what an attacker reads.
        chacha20(expected, text, len, key, nonce, 1);
        chacha20(output, text_marked, len, key_marked, nonce, 1);
        same &= output_is(expected, len);

        // Sealing. The ciphertext and the tag are sent.
        chachapoly_seal(expected, tag, text, len, aad, aad_len, nonce, key);
        chachapoly_seal(output, tag_marked, text_marked, len, aad, aad_len, nonce, key_marked);
        mark_public(tag_marked, sizeof tag_marked);
        same &= output_is(expected, len);
        same &= memcmp(tag_marked, tag, sizeof tag) == 0;

        // Opening, as chachapoly_open does it. The tag that the key gives
        // stays secret; whether the tag that came with the text is that
        // one is the answer, and public.
        chacha20_setup(state, key_marked, nonce, 0);
        backend->open(state, output, tag_of_key, expected, len, aad, aad_len);
        equal = chachapoly_equal(tag_of_key, tag);
        mark_public(&equal, sizeof equal);
        same &= equal;
        tag[l % sizeof tag] ^= (uint8_t)(1 << l % 8);
        equal = chachapoly_equal(tag_of_key, tag);
        mark_public(&equal, sizeof equal);
        same &= !equal;
        same &= output_is(text, len);
    }
    return same;
}

int main(void)
{
    static const struct {
        const char *name;
        unsigned features;
    } levels[] = {
        {"portable", 0},
        {"avx2", CPU_AVX2},
    };
    bool same = true;

    if (!RUNNING_ON_VALGRIND) {
        printf("chachapoly_secrets checks nothing unless Valgrind runs it\n");
        return 1;
    }
    cpu_limit(~0u);
    // Of the processor that Valgrind presents, which need not have all
    // that the real one has.
    const unsigned supported = cpu_features();

    for (size_t l = 0; l < sizeof levels / sizeof levels[0]; l++) {
        if ((levels[l].features & supported) != levels[l].features) {
            printf("skip %s: not supported by this processor\n", levels[l].name);
            continue;
        }
        cpu_limit(levels[l].features);
        const bool level = run();

        printf("%s chachapoly_secrets [%s]\n", level ? "ok  " : "FAIL", levels[l].name);
        same &= level;
    }
    return same ? 0 : 1;
}
