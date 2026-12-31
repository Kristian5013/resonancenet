// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Tests of the parts of chachapoly.c. Nothing outside that file can call
// them, yet the arithmetic of the authenticator has to be tested directly.
// It is right only if every carry is, and a carry out of a limb that is
// all ones, or a sum that lands between the modulus and the next power of
// two, comes up in a tag once in 2^60 messages or less: no known answer
// meets one by chance.
//
// So this file is chachapoly.c with tests after it. The three functions
// that chachapoly.c offers are renamed here, to leave the names to the core
// that the other tests call.
//
// A part is tested against what RFC 8439 says it computes, written here
// with one integer wide enough for every product and a remainder by the
// modulus, on the numbers at the edges of their ranges and on random ones.
#define chacha20 chachapoly_parts_chacha20
#define chachapoly_seal chachapoly_parts_seal
#define chachapoly_open chachapoly_parts_open

#include "crypto/chachapoly.c"

#include "crypto/keccak.h"
#include "test/check.h"
#include "test/crypto/chachapoly_vectors.h"
#include "test/suites.h"

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

// An integer that holds the product of an accumulator and a multiplier,
// each a little more than 130 bits.
static_assert(BITINT_MAXWIDTH >= 320);
typedef unsigned _BitInt(320) number;

// 2^130 - 5.
static number prime(void)
{
    return ((number)1 << 130) - 5;
}

// The number that three limbs of 64 bits stand for.
static number number_of(const uint64_t limbs[static 3])
{
    return (number)limbs[0] + ((number)limbs[1] << 64) + ((number)limbs[2] << 128);
}

// The number that three limbs of 44 bits stand for, whatever they hold
// above those bits.
static number number_of44(const uint64_t limbs[static 3])
{
    return (number)limbs[0] + ((number)limbs[1] << 44) + ((number)limbs[2] << 88);
}

// What a block adds to the accumulator: its 16 bytes as a number, and the
// bit above them (RFC 8439, section 2.5.1).
static number number_of_block(const uint8_t block[static POLY1305_BLOCK])
{
    const uint64_t limbs[3] = {load64_le(block), load64_le(block + 8), 1};

    return number_of(limbs);
}

static number multiplier_of(const struct poly1305 *mac)
{
    const uint64_t limbs[3] = {mac->r[0], mac->r[1], 0};

    return number_of(limbs);
}

// The random inputs: a stream of SHAKE256, the same in every run.
static struct keccak stream;

static void random_bytes(uint8_t *out, size_t len)
{
    keccak_squeeze(&stream, out, len);
}

static uint64_t random_word(void)
{
    uint8_t bytes[8];

    random_bytes(bytes, sizeof bytes);
    return load64_le(bytes);
}

// The words at which a sum carries or nearly does. Above the three that
// end in -5, -4 and -3, a second limb of all ones and a third of 3 make the
// number below the modulus, the modulus and the number above it.
static const uint64_t edges[] = {
    0,
    1,
    4,
    5,
    UINT64_C(1) << 63,
    UINT64_MAX - 5,
    UINT64_MAX - 4,
    UINT64_MAX - 3,
    UINT64_MAX - 1,
    UINT64_MAX,
};

// An accumulator: its limbs in turn from the edges, with every value that
// the third may hold, or random.
static void accumulator(uint64_t h[static 3], size_t index)
{
    if (index < COUNT(edges) * COUNT(edges) * 5) {
        h[0] = edges[index % COUNT(edges)];
        h[1] = edges[index / COUNT(edges) % COUNT(edges)];
        h[2] = index / (COUNT(edges) * COUNT(edges));
    } else {
        h[0] = random_word();
        h[1] = random_word();
        h[2] = random_word() % 5;
    }
}

enum : size_t { ACCUMULATORS = 10 * 10 * 5 + 40 };

static_assert(COUNT(edges) == 10);

// A key of the authenticator: the halves of r from the least to the most
// that clamping leaves, or random.
static void authenticator(struct poly1305 *mac, size_t index)
{
    static const uint8_t halves[][8] = {
        {0, 0, 0, 0, 0, 0, 0, 0},
        {1, 0, 0, 0, 0, 0, 0, 0},
        {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
    };
    uint8_t mac_key[32];

    random_bytes(mac_key, sizeof mac_key);
    if (index < COUNT(halves) * COUNT(halves)) {
        memcpy(mac_key, halves[index % COUNT(halves)], 8);
        memcpy(mac_key + 8, halves[index / COUNT(halves)], 8);
    }
    poly1305_init(mac, mac_key);
}

enum : size_t { AUTHENTICATORS = 3 * 3 + 6 };

// A block: zeros, ones, a carry from the lower half into an upper half of
// ones, or random.
static void block_of(uint8_t block[static POLY1305_BLOCK], size_t index)
{
    random_bytes(block, POLY1305_BLOCK);
    if (index == 0) {
        memset(block, 0, POLY1305_BLOCK);
    } else if (index == 1) {
        memset(block, 0xff, POLY1305_BLOCK);
    } else if (index == 2) {
        memset(block + 8, 0xff, 8);
    }
}

enum : size_t { BLOCKS = 3 + 3 };

// Clamping (RFC 8439, section 2.5.1), and what else a key gives.
static void test_init(void)
{
    static const uint8_t clamp[16] = {0xff, 0xff, 0xff, 0x0f, 0xfc, 0xff, 0xff, 0x0f,
                                      0xfc, 0xff, 0xff, 0x0f, 0xfc, 0xff, 0xff, 0x0f};

    for (size_t k = 0; k < 20; k++) {
        struct poly1305 mac;
        uint8_t mac_key[32];
        uint8_t r[16];

        random_bytes(mac_key, sizeof mac_key);
        if (k == 0) {
            memset(mac_key, 0xff, sizeof mac_key);
        }
        for (size_t i = 0; i < sizeof r; i++) {
            r[i] = mac_key[i] & clamp[i];
        }
        poly1305_init(&mac, mac_key);
        CHECK(mac.r[0] == load64_le(r) && mac.r[1] == load64_le(r + 8));
        CHECK(mac.s1 == mac.r[1] / 4 * 5);
        CHECK(mac.s[0] == load64_le(mac_key + 16) && mac.s[1] == load64_le(mac_key + 24));
        CHECK(mac.h[0] == 0 && mac.h[1] == 0 && mac.h[2] == 0);
    }
}

typedef void step_function(uint64_t h[static 3], const struct poly1305 *mac,
                           const uint8_t block[static POLY1305_BLOCK]);

static void step_portable(uint64_t h[static 3], const struct poly1305 *mac,
                          const uint8_t block[static POLY1305_BLOCK])
{
    poly1305_step(h, mac->r, mac->s1, block);
}

#if defined(CPU_X86_64)

[[gnu::target("avx2,bmi,bmi2")]]
static void step_avx2(uint64_t h[static 3], const struct poly1305 *mac,
                      const uint8_t block[static POLY1305_BLOCK])
{
    poly1305_step_avx2(h, mac->r, mac->s1, block);
}

#endif

// One block: (h + block + 2^128) * r, as a residue, with the third limb
// left as small as every step expects to find it.
static void test_step(step_function *step)
{
    for (size_t a = 0; a < AUTHENTICATORS; a++) {
        struct poly1305 mac;
        bool right = true;

        authenticator(&mac, a);
        for (size_t i = 0; i < ACCUMULATORS; i++) {
            for (size_t b = 0; b < BLOCKS; b++) {
                uint8_t block[POLY1305_BLOCK];
                uint64_t h[3];

                accumulator(h, i);
                block_of(block, b);
                const number expected =
                    (number_of(h) + number_of_block(block)) * multiplier_of(&mac) % prime();

                step(h, &mac, block);
                right &= number_of(h) % prime() == expected && h[2] <= 4;
            }
        }
        CHECK(right);
    }
}

#if defined(CPU_X86_64)

// The two ways the step is written give the same limbs, and not only the
// same residue.
static void test_steps_agree(void)
{
    for (size_t a = 0; a < AUTHENTICATORS; a++) {
        struct poly1305 mac;
        bool same = true;

        authenticator(&mac, a);
        for (size_t i = 0; i < ACCUMULATORS; i++) {
            for (size_t b = 0; b < BLOCKS; b++) {
                uint8_t block[POLY1305_BLOCK];
                uint64_t h[3];
                uint64_t other[3];

                accumulator(h, i);
                memcpy(other, h, sizeof other);
                block_of(block, b);
                step_portable(h, &mac, block);
                step_avx2(other, &mac, block);
                same &= memcmp(h, other, sizeof h) == 0;
            }
        }
        CHECK(same);
    }
}

#endif

// The vectors of the RFC for the authenticator alone, which it wrote for
// these edges.
static void test_vectors(void)
{
    for (size_t v = 0; v < COUNT(poly1305_vectors); v++) {
        struct poly1305 mac;
        uint8_t mac_key[32];
        uint8_t message[64];
        uint8_t expected[CHACHAPOLY_TAG_BYTES];
        uint8_t tag[CHACHAPOLY_TAG_BYTES];

        CHECK(unhex(mac_key, sizeof mac_key, poly1305_vectors[v].key) == sizeof mac_key);
        const size_t len = unhex(message, sizeof message, poly1305_vectors[v].text);
        CHECK(unhex(expected, sizeof expected, poly1305_vectors[v].tag) == sizeof expected);
        CHECK(len % POLY1305_BLOCK == 0);

        poly1305_init(&mac, mac_key);
        poly1305_blocks(&mac, message, len / POLY1305_BLOCK);
        poly1305_tag(&mac, tag);
        CHECK_BYTES(tag, expected, sizeof tag);
    }
}

// The tag of every accumulator: its residue, the one number below the
// modulus, plus s, in 128 bits.
static void test_tag(void)
{
    bool right = true;

    for (size_t i = 0; i < ACCUMULATORS; i++) {
        for (size_t k = 0; k < 3; k++) {
            struct poly1305 mac;
            uint8_t mac_key[32];
            uint8_t tag[CHACHAPOLY_TAG_BYTES];
            uint8_t expected[CHACHAPOLY_TAG_BYTES];

            random_bytes(mac_key, sizeof mac_key);
            if (k < 2) {
                memset(mac_key + 16, k == 0 ? 0 : 0xff, 16);
            }
            poly1305_init(&mac, mac_key);
            accumulator(mac.h, i);
            const uint64_t s[3] = {mac.s[0], mac.s[1], 0};
            const number sum = number_of(mac.h) % prime() + number_of(s);

            store64_le(expected, (uint64_t)sum);
            store64_le(expected + 8, (uint64_t)(sum >> 64));
            poly1305_tag(&mac, tag);
            right &= memcmp(tag, expected, sizeof tag) == 0;
        }
    }
    CHECK(right);
}

// The product in limbs of 44 bits, with the most that its factors may
// hold and with random ones: the residue, and the limbs within what the
// next product takes.
static void test_muladd44(void)
{
    bool right = true;

    for (size_t i = 0; i < 200; i++) {
        // Each of the three at its most with the others random, then all
        // at their most, then all random.
        const bool most_x = i == 0 || i == 3;
        const bool most_w = i == 1 || i == 3;
        const bool most_y = i == 2 || i == 3;
        uint64_t x[3] = {POLY1305_MASK44, POLY1305_MASK44, POLY1305_MASK44 >> 1};
        uint64_t w[3] = {POLY1305_MASK44, POLY1305_MASK44, POLY1305_MASK44};
        uint64_t y[5] = {UINT64_C(1) << 44, UINT64_C(1) << 44, UINT64_C(1) << 44};
        uint64_t z[3];

        for (size_t limb = 0; limb < 3; limb++) {
            if (!most_x) {
                x[limb] &= random_word();
            }
            if (!most_w) {
                w[limb] &= random_word();
            }
            if (!most_y) {
                y[limb] = random_word() & POLY1305_MASK44;
            }
        }
        y[3] = 20 * y[1];
        y[4] = 20 * y[2];
        const number expected =
            (number_of44(x) * number_of44(y) + number_of44(w)) % prime();

        poly1305_muladd44(z, x, y, w);
        right &= number_of44(z) % prime() == expected;
        right &= z[0] <= POLY1305_MASK44 && z[1] <= POLY1305_MASK44 &&
                 z[2] <= UINT64_C(1) << 42;
    }
    CHECK(right);
}

// The power of r that joins the two chains of a batch, and the limbs of 44
// bits that it is kept in.
static void test_join_init(void)
{
    for (size_t a = 0; a < AUTHENTICATORS; a++) {
        struct poly1305 mac;
        number power = 1;

        authenticator(&mac, a);
        for (size_t i = 0; i < POLY1305_HALF; i++) {
            power = power * multiplier_of(&mac) % prime();
        }
        poly1305_join_init(&mac);
        CHECK(number_of44(mac.join) % prime() == power);
        CHECK(mac.join[0] <= POLY1305_MASK44 && mac.join[1] <= POLY1305_MASK44 &&
              mac.join[2] <= UINT64_C(1) << 42);
        CHECK(mac.join[3] == 20 * mac.join[1] && mac.join[4] == 20 * mac.join[2]);
    }
}

// A number in limbs of 64 bits is the same number in limbs of 44.
static void test_split44(void)
{
    bool right = true;

    for (size_t i = 0; i < ACCUMULATORS; i++) {
        uint64_t h[3];
        uint64_t x[3];

        accumulator(h, i);
        poly1305_split44(x, h);
        right &= number_of44(x) == number_of(h);
        right &= x[0] <= POLY1305_MASK44 && x[1] <= POLY1305_MASK44 && x[2] < UINT64_C(1) << 43;
    }
    CHECK(right);
}

// A batch in two chains is the batch block by block.
static void test_pair(void)
{
    for (size_t a = 0; a < AUTHENTICATORS; a++) {
        for (size_t i = 0; i < ACCUMULATORS; i += 7) {
            struct poly1305 mac;
            uint8_t batch[CHACHAPOLY_BATCH];

            authenticator(&mac, a);
            accumulator(mac.h, i);
            random_bytes(batch, sizeof batch);
            if (i % 3 == 0) {
                memset(batch, 0xff, sizeof batch);
            }
            number expected = number_of(mac.h);
            for (size_t b = 0; b < sizeof batch / POLY1305_BLOCK; b++) {
                expected = (expected + number_of_block(batch + b * POLY1305_BLOCK)) *
                           multiplier_of(&mac) % prime();
            }
            struct poly1305 one_chain = mac;

            poly1305_join_init(&mac);
            poly1305_pair(&mac, batch);
            CHECK(number_of(mac.h) % prime() == expected && mac.h[2] <= 4);
            poly1305_blocks(&one_chain, batch, sizeof batch / POLY1305_BLOCK);
            CHECK(number_of(one_chain.h) % prime() == expected && one_chain.h[2] <= 4);
        }
    }
}

// Bytes that are not whole blocks are taken with zeros after them, and no
// bytes are no block.
static void test_pad(void)
{
    for (size_t len = 0; len <= 3 * POLY1305_BLOCK + 1; len++) {
        struct poly1305 mac;
        struct poly1305 whole;
        uint8_t bytes[4 * POLY1305_BLOCK] = {0};

        authenticator(&mac, 20);
        whole = mac;
        random_bytes(bytes, len);
        poly1305_pad(&mac, bytes, len);
        poly1305_blocks(&whole, bytes, (len + POLY1305_BLOCK - 1) / POLY1305_BLOCK);
        CHECK(memcmp(mac.h, whole.h, sizeof mac.h) == 0);
    }
}

void test_chachapoly_parts(void)
{
    static const uint8_t seed[] = "chachapoly_parts";

    // The code written for the processor is the code that runs on it.
#if defined(CPU_X86_64)
    const bool avx2 = (cpu_features() & CPU_AVX2) != 0;

    CHECK(chachapoly_select() == (avx2 ? &chachapoly_avx2 : &chachapoly_portable));
#else
    CHECK(chachapoly_select() == &chachapoly_portable);
#endif

    shake256_init(&stream);
    keccak_absorb(&stream, seed, sizeof seed);

    test_init();
    test_step(step_portable);
#if defined(CPU_X86_64)
    if (avx2) {
        test_step(step_avx2);
        test_steps_agree();
    }
#endif
    test_vectors();
    test_tag();
    test_muladd44();
    test_join_init();
    test_split44();
    test_pair();
    test_pad();
}
