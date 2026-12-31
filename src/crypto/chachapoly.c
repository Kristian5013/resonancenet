// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/chachapoly.h"

#include "crypto/bytes.h"
#include "crypto/cpu.h"

#include <assert.h>
#include <limits.h>
#include <string.h>

#if defined(CPU_X86_64)
#include <immintrin.h>
#endif

// Every implementation of the module is in this file. The rounds of the
// cipher are written once, as macros over the operations of a word type:
// integers of 32 bits hold the words of one block on any processor, 256-bit
// registers hold those of eight blocks with AVX2. The authenticator is
// integer arithmetic and the same code everywhere. Where the cipher runs
// in vector registers the two are woven together, a few blocks of the
// authenticator after each pair of rounds, and a processor then works on
// both at once: the one keeps its vector units busy, the other its
// multipliers. The public functions at the end pick a back end by the
// processor features in use.

enum : size_t {
    // The key stream comes in blocks of this many bytes, and the
    // authenticator takes its input in blocks of this many.
    CHACHA20_BLOCK = 64,
    POLY1305_BLOCK = 16,
    // What the code works through at a time: the eight blocks of key
    // stream that the vector code makes at once.
    CHACHAPOLY_BATCH = 8 * CHACHA20_BLOCK,
    // The blocks of the authenticator in half a batch.
    POLY1305_HALF = CHACHAPOLY_BATCH / 2 / POLY1305_BLOCK,
};

// The state of the cipher is sixteen words (RFC 8439, section 2.3): four
// constants, the eight of the key, the number of the block and the three
// of the nonce.
enum : size_t {
    CHACHA20_WORDS = 16,
    CHACHA20_KEY = 4,
    CHACHA20_COUNTER = 12,
    CHACHA20_NONCE = 13,
};

// "expand 32-byte k".
static const uint32_t chacha20_constants[4] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};

static void chacha20_setup(uint32_t state[static CHACHA20_WORDS],
                           const uint8_t key[static CHACHAPOLY_KEY_BYTES],
                           const uint8_t nonce[static CHACHAPOLY_NONCE_BYTES], uint32_t counter)
{
    for (size_t i = 0; i < 4; i++) {
        state[i] = chacha20_constants[i];
    }
    for (size_t i = 0; i < 8; i++) {
        state[CHACHA20_KEY + i] = load32_le(key + 4 * i);
    }
    state[CHACHA20_COUNTER] = counter;
    for (size_t i = 0; i < 3; i++) {
        state[CHACHA20_NONCE + i] = load32_le(nonce + 4 * i);
    }
}

// The quarter round (RFC 8439, section 2.1) and the two rounds that it
// makes (section 2.3): one down the columns of the state, written as four
// rows of four words, and one down its diagonals. A block is ten such
// pairs.
//
// A back end names its word type WORD and defines ADD, XOR and ROL on it,
// the last a rotation to the left by a constant, and W(i), which names word
// i of the state that it works on. The quarter round reads its third word
// once and writes it once, for the sake of a back end that keeps that word
// in memory.

#define CHACHA20_QUARTER(a, b, c, d)                                                               \
    do {                                                                                           \
        WORD t;                                                                                    \
                                                                                                   \
        a = ADD(a, b);                                                                             \
        d = ROL(XOR(d, a), 16);                                                                    \
        t = ADD(c, d);                                                                             \
        b = ROL(XOR(b, t), 12);                                                                    \
        a = ADD(a, b);                                                                             \
        d = ROL(XOR(d, a), 8);                                                                     \
        t = ADD(t, d);                                                                             \
        c = t;                                                                                     \
        b = ROL(XOR(b, t), 7);                                                                     \
    } while (0)

#define CHACHA20_COLUMNS()                                                                         \
    do {                                                                                           \
        CHACHA20_QUARTER(W(0), W(4), W(8), W(12));                                                 \
        CHACHA20_QUARTER(W(1), W(5), W(9), W(13));                                                 \
        CHACHA20_QUARTER(W(2), W(6), W(10), W(14));                                                \
        CHACHA20_QUARTER(W(3), W(7), W(11), W(15));                                                \
    } while (0)

#define CHACHA20_DIAGONALS()                                                                       \
    do {                                                                                           \
        CHACHA20_QUARTER(W(0), W(5), W(10), W(15));                                                \
        CHACHA20_QUARTER(W(1), W(6), W(11), W(12));                                                \
        CHACHA20_QUARTER(W(2), W(7), W(8), W(13));                                                 \
        CHACHA20_QUARTER(W(3), W(4), W(9), W(14));                                                 \
    } while (0)

#define CHACHA20_DOUBLE_ROUND()                                                                    \
    do {                                                                                           \
        CHACHA20_COLUMNS();                                                                        \
        CHACHA20_DIAGONALS();                                                                      \
    } while (0)

enum { CHACHA20_DOUBLE_ROUNDS = 10 };

// One block at a time, in integers.

static inline uint32_t chacha20_rol(uint32_t word, int n)
{
    return word << n | word >> (32 - n);
}

#define WORD uint32_t
#define ADD(a, b) ((a) + (b))
#define XOR(a, b) ((a) ^ (b))
#define ROL(a, n) chacha20_rol(a, n)
#define W(i) x##i

// XORs the key stream into len bytes, from the block that the state
// numbers on, and leaves the state at the block after the last one it
// used. A block that len ends inside is used up.
static void chacha20_xor_portable(uint32_t state[static CHACHA20_WORDS], uint8_t *out,
                                  const uint8_t *in, size_t len)
{
    while (len != 0) {
        uint32_t x0 = state[0], x1 = state[1], x2 = state[2], x3 = state[3];
        uint32_t x4 = state[4], x5 = state[5], x6 = state[6], x7 = state[7];
        uint32_t x8 = state[8], x9 = state[9], x10 = state[10], x11 = state[11];
        uint32_t x12 = state[12], x13 = state[13], x14 = state[14], x15 = state[15];

        for (int round = 0; round < CHACHA20_DOUBLE_ROUNDS; round++) {
            CHACHA20_DOUBLE_ROUND();
        }

        // A block of key stream is the state after the rounds plus the
        // state before them.
        uint32_t stream[CHACHA20_WORDS] = {x0, x1, x2,  x3,  x4,  x5,  x6,  x7,
                                           x8, x9, x10, x11, x12, x13, x14, x15};
        for (size_t i = 0; i < CHACHA20_WORDS; i++) {
            stream[i] += state[i];
        }
        state[CHACHA20_COUNTER]++;

        if (len < CHACHA20_BLOCK) {
            uint8_t block[CHACHA20_BLOCK];

            for (size_t i = 0; i < CHACHA20_WORDS; i++) {
                store32_le(block + 4 * i, stream[i]);
            }
            for (size_t i = 0; i < len; i++) {
                out[i] = in[i] ^ block[i];
            }
            return;
        }
        for (size_t i = 0; i < CHACHA20_WORDS; i++) {
            store32_le(out + 4 * i, load32_le(in + 4 * i) ^ stream[i]);
        }
        out += CHACHA20_BLOCK;
        in += CHACHA20_BLOCK;
        len -= CHACHA20_BLOCK;
    }
}

#undef WORD
#undef ADD
#undef XOR
#undef ROL
#undef W

// Poly1305 (RFC 8439, section 2.5). The authenticator evaluates a
// polynomial modulo p = 2^130 - 5: for each block of 16 bytes it adds the
// block, read as a number with one more bit set above it, to an
// accumulator h and multiplies h by r, which is half of its key. The tag
// is h plus the other half, s, modulo 2^128.
//
// Only what authenticated encryption needs is here: every block is whole,
// since that construction fills a last one with zeros, so the bit above a
// block is always 2^128.
//
// The products of two numbers of 64 bits take an integer of 128.
static_assert(BITINT_MAXWIDTH >= 128);
typedef unsigned _BitInt(128) poly1305_wide;

struct poly1305 {
    // The accumulator, h[0] + h[1] * 2^64 + h[2] * 2^128: some number with
    // the residue of the accumulator, and with h[2] at most 4.
    uint64_t h[3];
    // r, its two halves, after the clamping that section 2.5.1 prescribes:
    // each half is below 2^60 and the upper one a multiple of 4.
    uint64_t r[2];
    // 5/4 of the upper half.
    uint64_t s1;
    // r^16 as poly1305_muladd44() takes a factor, once
    // poly1305_join_init() has computed it.
    uint64_t join[5];
    uint64_t s[2];
};

static void poly1305_init(struct poly1305 *mac, const uint8_t key[static 32])
{
    const uint64_t r0 = load64_le(key) & UINT64_C(0x0ffffffc0fffffff);
    const uint64_t r1 = load64_le(key + 8) & UINT64_C(0x0ffffffc0ffffffc);

    *mac = (struct poly1305){
        .r = {r0, r1},
        .s1 = r1 + (r1 >> 2),
        .s = {load64_le(key + 16), load64_le(key + 24)},
    };
}

// One block: h = (h + block + 2^128) * r.
//
// The sum is a = a0 + a1 * 2^64 + a2 * 2^128 with a2 at most 6. In the
// product with r = r0 + r1 * 2^64, two terms lie at 2^128 and above with
// r1 in them. 2^130 is 5 modulo p, and r1 is a multiple of 4, so
// r1 * 2^128 = (r1 / 4) * 2^130 has the residue of 5 * r1 / 4 = s1, which
// moves those two terms down by two limbs:
//
//   d0 = a0 * r0 + a1 * s1
//   d1 = a0 * r1 + a1 * r0 + a2 * s1
//   d2 = a2 * r0
//
// With r0 and r1 below 2^60 and s1 below 2^61, d0 and d1 are below 2^126
// and d2 with what is carried into it is at most 2^63 + 1. What d2 holds
// above its two lowest bits is a multiple of 2^130 again and comes back as
// five times itself, which is below 2^64, and the carries of that sum leave
// the third limb at 4 or less.
[[gnu::always_inline]] static inline void poly1305_step(uint64_t h[static 3],
                                                        const uint64_t r[static 2], uint64_t s1,
                                                        const uint8_t block[static POLY1305_BLOCK])
{
    const poly1305_wide t0 = (poly1305_wide)h[0] + load64_le(block);
    const poly1305_wide t1 = (poly1305_wide)h[1] + load64_le(block + 8) + (uint64_t)(t0 >> 64);
    const uint64_t a0 = (uint64_t)t0;
    const uint64_t a1 = (uint64_t)t1;
    const uint64_t a2 = h[2] + 1 + (uint64_t)(t1 >> 64);

    const poly1305_wide d0 = (poly1305_wide)a0 * r[0] + (poly1305_wide)a1 * s1;
    const poly1305_wide d1 = (poly1305_wide)a0 * r[1] + (poly1305_wide)a1 * r[0] + a2 * s1 +
                             (uint64_t)(d0 >> 64);
    const uint64_t d2 = a2 * r[0] + (uint64_t)(d1 >> 64);

    const poly1305_wide u0 = (poly1305_wide)(uint64_t)d0 + ((d2 & ~UINT64_C(3)) + (d2 >> 2));
    const poly1305_wide u1 = (poly1305_wide)(uint64_t)d1 + (uint64_t)(u0 >> 64);

    h[0] = (uint64_t)u0;
    h[1] = (uint64_t)u1;
    h[2] = (d2 & 3) + (uint64_t)(u1 >> 64);
}

static void poly1305_blocks(struct poly1305 *mac, const uint8_t *in, size_t blocks)
{
    uint64_t h[3] = {mac->h[0], mac->h[1], mac->h[2]};

    for (; blocks != 0; blocks--, in += POLY1305_BLOCK) {
        poly1305_step(h, mac->r, mac->s1, in);
    }
    mac->h[0] = h[0];
    mac->h[1] = h[1];
    mac->h[2] = h[2];
}

// Takes len bytes as authenticated encryption has them taken (RFC 8439,
// section 2.8): a last block that they do not fill is filled with zeros.
static void poly1305_pad(struct poly1305 *mac, const uint8_t *in, size_t len)
{
    const size_t whole = len / POLY1305_BLOCK;
    const size_t rest = len % POLY1305_BLOCK;

    poly1305_blocks(mac, in, whole);
    if (rest != 0) {
        uint8_t block[POLY1305_BLOCK] = {0};

        memcpy(block, in + whole * POLY1305_BLOCK, rest);
        poly1305_blocks(mac, block, 1);
    }
}

// A step is a chain: each block waits for the product of the one before
// it, which takes a processor longer than the rounds of the cipher take it
// for the same bytes. So a batch goes into two chains side by side, one
// over each half, and the two are joined: with a the result of the first
// half, begun from h, and b that of the second, begun from zero, the
// accumulator after the batch is a * r^16 + b, sixteen being the blocks of
// the second half.
//
// r^16 is a number like any other below p, with nothing of what clamping
// gives r, so that one product is computed another way, in three limbs of
// 44, 44 and 42 bits. There 2^132 is 20 modulo p, and a term that would
// lie at 2^132 or above is counted twenty times, three limbs down.

enum : uint64_t {
    POLY1305_MASK44 = (UINT64_C(1) << 44) - 1,
    POLY1305_MASK42 = (UINT64_C(1) << 42) - 1,
};

// The limbs of 44 bits of a number given in limbs of 64, the third of them
// with what is left: less than 2^43 while h[2] is at most 4.
[[gnu::always_inline]] static inline void poly1305_split44(uint64_t x[static 3],
                                                           const uint64_t h[static 3])
{
    x[0] = h[0] & POLY1305_MASK44;
    x[1] = (h[0] >> 44 | h[1] << 20) & POLY1305_MASK44;
    x[2] = h[1] >> 24 | h[2] << 40;
}

// z = x * y + w, a number with that residue. x and w are in limbs of 44
// bits, below 2^44 each. y is five numbers: its limbs y0, y1 and y2, at
// most 2^44, then 20 * y1 and 20 * y2. Of z the first two limbs are below
// 2^44 and the third is at most 2^42.
//
// Each sum of products is below 2^95. The carries go up from limb to limb,
// what the third holds above 42 bits comes back to the first as five times
// itself, 2^130 being 5, and two more carries leave the limbs as stated.
[[gnu::always_inline]] static inline void poly1305_muladd44(uint64_t z[static 3],
                                                            const uint64_t x[static 3],
                                                            const uint64_t y[static 5],
                                                            const uint64_t w[static 3])
{
    const poly1305_wide d0 = (poly1305_wide)x[0] * y[0] + (poly1305_wide)x[1] * y[4] +
                             (poly1305_wide)x[2] * y[3] + w[0];
    const poly1305_wide d1 = (poly1305_wide)x[0] * y[1] + (poly1305_wide)x[1] * y[0] +
                             (poly1305_wide)x[2] * y[4] + w[1] + (uint64_t)(d0 >> 44);
    const poly1305_wide d2 = (poly1305_wide)x[0] * y[2] + (poly1305_wide)x[1] * y[1] +
                             (poly1305_wide)x[2] * y[0] + w[2] + (uint64_t)(d1 >> 44);
    const uint64_t z0 = ((uint64_t)d0 & POLY1305_MASK44) + 5 * (uint64_t)(d2 >> 42);
    const uint64_t z1 = ((uint64_t)d1 & POLY1305_MASK44) + (z0 >> 44);

    z[0] = z0 & POLY1305_MASK44;
    z[1] = z1 & POLY1305_MASK44;
    z[2] = ((uint64_t)d2 & POLY1305_MASK42) + (z1 >> 44);
}

// Computes r^16 by squaring r four times.
static_assert(POLY1305_HALF == 1 << 4);

static void poly1305_join_init(struct poly1305 *mac)
{
    static const uint64_t zero[3] = {0, 0, 0};
    const uint64_t r[3] = {mac->r[0], mac->r[1], 0};
    uint64_t y[5];

    poly1305_split44(y, r);
    for (int square = 0; square <= 4; square++) {
        y[3] = 20 * y[1];
        y[4] = 20 * y[2];
        if (square < 4) {
            poly1305_muladd44(y, y, y, zero);
        }
    }
    memcpy(mac->join, y, sizeof y);
}

// h = a * r^16 + b, with the third limb at most 4 as everywhere.
[[gnu::always_inline]] static inline void poly1305_join(uint64_t h[static 3],
                                                        const uint64_t a[static 3],
                                                        const uint64_t b[static 3],
                                                        const uint64_t power[static 5])
{
    uint64_t x[3];
    uint64_t w[3];
    uint64_t z[3];

    poly1305_split44(x, a);
    poly1305_split44(w, b);
    poly1305_muladd44(z, x, power, w);
    h[0] = z[0] | z[1] << 44;
    h[1] = z[1] >> 20 | z[2] << 24;
    h[2] = z[2] >> 40;
}

// Takes a batch of blocks in two chains. poly1305_join_init() comes first.
static void poly1305_pair(struct poly1305 *mac, const uint8_t in[static CHACHAPOLY_BATCH])
{
    uint64_t a[3] = {mac->h[0], mac->h[1], mac->h[2]};
    uint64_t b[3] = {0, 0, 0};

    for (size_t k = 0; k < POLY1305_HALF; k++) {
        poly1305_step(a, mac->r, mac->s1, in + k * POLY1305_BLOCK);
        poly1305_step(b, mac->r, mac->s1, in + (POLY1305_HALF + k) * POLY1305_BLOCK);
    }
    poly1305_join(mac->h, a, b, mac->join);
}

// The tag: the accumulator, reduced to the one number below p with its
// residue, plus s, modulo 2^128.
//
// The accumulator is below 2p. Five more than it reaches 2^130 exactly when
// it is p or more, and then that sum less 2^130 is the reduced number,
// which only the lower 128 bits are wanted of.
static void poly1305_tag(const struct poly1305 *mac, uint8_t tag[static CHACHAPOLY_TAG_BYTES])
{
    const poly1305_wide g0 = (poly1305_wide)mac->h[0] + 5;
    const poly1305_wide g1 = (poly1305_wide)mac->h[1] + (uint64_t)(g0 >> 64);
    const uint64_t g2 = mac->h[2] + (uint64_t)(g1 >> 64);
    // All ones if the sum reached 2^130, zero if not.
    const uint64_t reached = 0 - (g2 >> 2);
    const uint64_t h0 = (mac->h[0] & ~reached) | ((uint64_t)g0 & reached);
    const uint64_t h1 = (mac->h[1] & ~reached) | ((uint64_t)g1 & reached);
    const poly1305_wide t0 = (poly1305_wide)h0 + mac->s[0];

    store64_le(tag, (uint64_t)t0);
    store64_le(tag + 8, h1 + mac->s[1] + (uint64_t)(t0 >> 64));
}

// Authenticated encryption (RFC 8439, section 2.8). The key of the
// authenticator is the first half of block 0 of the key stream, and the
// message is encrypted with the stream from block 1 on. The authenticator
// takes aad, then the ciphertext, each filled up with zeros to whole
// blocks, then the two lengths.

// Starts the authenticator from a state at block 0 and has it take aad.
// Leaves the state at block 1.
static void chachapoly_begin(struct poly1305 *mac, uint32_t state[static CHACHA20_WORDS],
                             const uint8_t *aad, size_t aad_len)
{
    uint8_t block[CHACHA20_BLOCK] = {0};

    chacha20_xor_portable(state, block, block, sizeof block);
    poly1305_init(mac, block);
    poly1305_pad(mac, aad, aad_len);
}

static void chachapoly_end(struct poly1305 *mac, uint8_t tag[static CHACHAPOLY_TAG_BYTES],
                           size_t aad_len, size_t len)
{
    uint8_t lengths[POLY1305_BLOCK];

    store64_le(lengths, aad_len);
    store64_le(lengths + 8, len);
    poly1305_blocks(mac, lengths, 1);
    poly1305_tag(mac, tag);
}

// The two functions of a back end below work through a message batch by
// batch, so that the bytes the cipher wrote, or is about to read, are in
// the cache when the authenticator takes them. Opening authenticates each
// batch before it decrypts it, since out may be in.

static void chachapoly_seal_portable(uint32_t state[static CHACHA20_WORDS], uint8_t *out,
                                     uint8_t tag[static CHACHAPOLY_TAG_BYTES], const uint8_t *in,
                                     size_t len, const uint8_t *aad, size_t aad_len)
{
    struct poly1305 mac;
    size_t done = 0;

    chachapoly_begin(&mac, state, aad, aad_len);
    if (len >= CHACHAPOLY_BATCH) {
        poly1305_join_init(&mac);
    }
    for (; len - done >= CHACHAPOLY_BATCH; done += CHACHAPOLY_BATCH) {
        chacha20_xor_portable(state, out + done, in + done, CHACHAPOLY_BATCH);
        poly1305_pair(&mac, out + done);
    }
    if (done < len) {
        chacha20_xor_portable(state, out + done, in + done, len - done);
        poly1305_pad(&mac, out + done, len - done);
    }
    chachapoly_end(&mac, tag, aad_len, len);
}

static void chachapoly_open_portable(uint32_t state[static CHACHA20_WORDS], uint8_t *out,
                                     uint8_t tag[static CHACHAPOLY_TAG_BYTES], const uint8_t *in,
                                     size_t len, const uint8_t *aad, size_t aad_len)
{
    struct poly1305 mac;
    size_t done = 0;

    chachapoly_begin(&mac, state, aad, aad_len);
    if (len >= CHACHAPOLY_BATCH) {
        poly1305_join_init(&mac);
    }
    for (; len - done >= CHACHAPOLY_BATCH; done += CHACHAPOLY_BATCH) {
        poly1305_pair(&mac, in + done);
        chacha20_xor_portable(state, out + done, in + done, CHACHAPOLY_BATCH);
    }
    if (done < len) {
        poly1305_pad(&mac, in + done, len - done);
        chacha20_xor_portable(state, out + done, in + done, len - done);
    }
    chachapoly_end(&mac, tag, aad_len, len);
}

#if defined(CPU_X86_64)

// Eight blocks in 256-bit registers, each register one word of all eight.

#define CHACHAPOLY_AVX2 [[gnu::always_inline, gnu::target("avx2,bmi,bmi2")]] static inline

// AVX2 has no rotation of 32 bits. One by whole bytes is a byte shuffle;
// any other takes two shifts and an OR.
CHACHAPOLY_AVX2 __m256i chacha20_rol_avx2(__m256i word, int n)
{
    if (n == 16) {
        return _mm256_shuffle_epi8(
            word, _mm256_set_epi8(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2, 13, 12, 15,
                                  14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2));
    }
    if (n == 8) {
        return _mm256_shuffle_epi8(
            word, _mm256_set_epi8(14, 13, 12, 15, 10, 9, 8, 11, 6, 5, 4, 7, 2, 1, 0, 3, 14, 13, 12,
                                  15, 10, 9, 8, 11, 6, 5, 4, 7, 2, 1, 0, 3));
    }
    return _mm256_or_si256(_mm256_slli_epi32(word, n), _mm256_srli_epi32(word, 32 - n));
}

// The states of the eight blocks from the one that `state` numbers on.
CHACHAPOLY_AVX2 void chacha20_load_avx2(__m256i v[static CHACHA20_WORDS],
                                        const uint32_t state[static CHACHA20_WORDS])
{
    for (size_t i = 0; i < CHACHA20_WORDS; i++) {
        v[i] = _mm256_set1_epi32((int)state[i]);
    }
    v[CHACHA20_COUNTER] =
        _mm256_add_epi32(v[CHACHA20_COUNTER], _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

// The states of the eight blocks after those.
CHACHAPOLY_AVX2 void chacha20_next_avx2(__m256i v[static CHACHA20_WORDS])
{
    v[CHACHA20_COUNTER] = _mm256_add_epi32(v[CHACHA20_COUNTER], _mm256_set1_epi32(8));
}

// Four words of the eight blocks, each register one word of all of them,
// into four registers that each hold the four words of two blocks: row[j]
// those of block j in its lower half and those of block j + 4 in its upper
// half.
CHACHAPOLY_AVX2 void chacha20_rows_avx2(__m256i row[static 4], __m256i w0, __m256i w1, __m256i w2,
                                        __m256i w3)
{
    // Words 0 and 1 of blocks 0 and 1, and of blocks 4 and 5 above them;
    // then of blocks 2 and 3, 6 and 7; then the same of words 2 and 3.
    const __m256i first_lower = _mm256_unpacklo_epi32(w0, w1);
    const __m256i first_upper = _mm256_unpackhi_epi32(w0, w1);
    const __m256i second_lower = _mm256_unpacklo_epi32(w2, w3);
    const __m256i second_upper = _mm256_unpackhi_epi32(w2, w3);

    row[0] = _mm256_unpacklo_epi64(first_lower, second_lower);
    row[1] = _mm256_unpackhi_epi64(first_lower, second_lower);
    row[2] = _mm256_unpacklo_epi64(first_upper, second_upper);
    row[3] = _mm256_unpackhi_epi64(first_upper, second_upper);
}

// XORs a block of key stream into the text. The four registers hold its
// sixteen words, each four of them: in their upper halves if `upper`, and
// in their lower halves if not.
CHACHAPOLY_AVX2 void chacha20_xor64_avx2(uint8_t *out, const uint8_t *in, __m256i row0,
                                         __m256i row1, __m256i row2, __m256i row3,
                                         const bool upper)
{
    const __m256i first = upper ? _mm256_permute2x128_si256(row0, row1, 0x31)
                                : _mm256_permute2x128_si256(row0, row1, 0x20);
    const __m256i second = upper ? _mm256_permute2x128_si256(row2, row3, 0x31)
                                 : _mm256_permute2x128_si256(row2, row3, 0x20);

    _mm256_storeu_si256((__m256i *)out,
                        _mm256_xor_si256(first, _mm256_loadu_si256((const __m256i *)in)));
    _mm256_storeu_si256((__m256i *)(out + 32),
                        _mm256_xor_si256(second, _mm256_loadu_si256((const __m256i *)(in + 32))));
}

// poly1305_step() again, with its instructions named: MULX for the products
// and additions with carry for the sums. The compiler makes of the step
// above code that moves its numbers about more than it computes with them.
// That costs nothing where the authenticator runs alone, and a tenth of the
// time of a batch where it runs between the rounds of the cipher.
//
// What the first limb carries into the second is below 2^62 and the product
// of the third limb with s1 below 2^63, so the two are added as one number.
CHACHAPOLY_AVX2 void poly1305_step_avx2(uint64_t h[static 3], const uint64_t r[static 2],
                                        uint64_t s1, const uint8_t block[static POLY1305_BLOCK])
{
    unsigned long long a0, a1, d0, d0_high, d1, d1_high, d2, product, product_high, h0, h1;
    unsigned char carry;

    carry = _addcarry_u64(0, h[0], load64_le(block), &a0);
    carry = _addcarry_u64(carry, h[1], load64_le(block + 8), &a1);
    const unsigned long long a2 = h[2] + 1 + carry;

    d0 = _mulx_u64(a0, r[0], &d0_high);
    product = _mulx_u64(a1, s1, &product_high);
    carry = _addcarry_u64(0, d0, product, &d0);
    (void)_addcarry_u64(carry, d0_high, product_high, &d0_high);

    d1 = _mulx_u64(a0, r[1], &d1_high);
    product = _mulx_u64(a1, r[0], &product_high);
    carry = _addcarry_u64(0, d1, product, &d1);
    (void)_addcarry_u64(carry, d1_high, product_high, &d1_high);

    carry = _addcarry_u64(0, d1, d0_high + a2 * s1, &d1);
    (void)_addcarry_u64(carry, d1_high, a2 * r[0], &d2);

    carry = _addcarry_u64(0, d0, (d2 & ~3ull) + (d2 >> 2), &h0);
    carry = _addcarry_u64(carry, d1, 0, &h1);
    h[0] = h0;
    h[1] = h1;
    h[2] = (d2 & 3) + carry;
}

#define WORD __m256i
#define ADD(a, b) _mm256_add_epi32(a, b)
#define XOR(a, b) _mm256_xor_si256(a, b)
#define ROL(a, n) chacha20_rol_avx2(a, n)
#define W(i) x##i

// XORs a batch of key stream, the eight blocks whose states are v, into
// the 512 bytes at `in`.
//
// If `woven`, the authenticator takes the 512 bytes at mac_in meanwhile, in
// two chains as poly1305_pair() does: a block of each after each of the
// first sixteen rounds, and the two are joined after the next. It has read
// all of them before the first byte of out is written, so they may be the
// bytes at `in` with out the same place.
//
// The sixteen words, a word in the making and the two byte shuffles of the
// rotations are more than the sixteen registers hold. The third row of the
// state is the one to keep in memory: a quarter round uses its third word
// last and finishes it first, so the way through memory to the next
// quarter round delays nothing. The row is volatile to tell the compiler
// so, which left to itself keeps the shuffles in registers and moves the
// words that every operation waits for.
//
// The rounds are written out and not a loop, which the compiler turns into
// code that carries the state through memory from one pass to the next.
CHACHAPOLY_AVX2 void chacha20_batch_avx2(const __m256i v[static CHACHA20_WORDS], uint8_t *out,
                                         const uint8_t *in, const bool woven,
                                         struct poly1305 *mac, const uint8_t *mac_in)
{
    __m256i x0 = v[0], x1 = v[1], x2 = v[2], x3 = v[3];
    __m256i x4 = v[4], x5 = v[5], x6 = v[6], x7 = v[7];
    volatile __m256i x8 = v[8], x9 = v[9], x10 = v[10], x11 = v[11];
    __m256i x12 = v[12], x13 = v[13], x14 = v[14], x15 = v[15];
    __m256i row0[4];
    __m256i row1[4];
    __m256i row2[4];
    __m256i row3[4];
    uint64_t a[3] = {0, 0, 0};
    uint64_t b[3] = {0, 0, 0};

    if (woven) {
        a[0] = mac->h[0];
        a[1] = mac->h[1];
        a[2] = mac->h[2];
    }

#define CHACHAPOLY_BLOCKS(k)                                                                       \
    do {                                                                                           \
        if (woven) {                                                                               \
            const uint8_t *block = mac_in + (k) * POLY1305_BLOCK;                                  \
                                                                                                   \
            poly1305_step_avx2(a, mac->r, mac->s1, block);                                         \
            poly1305_step_avx2(b, mac->r, mac->s1, block + POLY1305_HALF * POLY1305_BLOCK);        \
        }                                                                                          \
    } while (0)

#define CHACHAPOLY_ROUNDS_AND_BLOCKS(k)                                                            \
    do {                                                                                           \
        CHACHA20_COLUMNS();                                                                        \
        CHACHAPOLY_BLOCKS(2 * (k));                                                                \
        CHACHA20_DIAGONALS();                                                                      \
        CHACHAPOLY_BLOCKS(2 * (k) + 1);                                                            \
    } while (0)

    CHACHAPOLY_ROUNDS_AND_BLOCKS(0);
    CHACHAPOLY_ROUNDS_AND_BLOCKS(1);
    CHACHAPOLY_ROUNDS_AND_BLOCKS(2);
    CHACHAPOLY_ROUNDS_AND_BLOCKS(3);
    CHACHAPOLY_ROUNDS_AND_BLOCKS(4);
    CHACHAPOLY_ROUNDS_AND_BLOCKS(5);
    CHACHAPOLY_ROUNDS_AND_BLOCKS(6);
    CHACHAPOLY_ROUNDS_AND_BLOCKS(7);
    CHACHA20_COLUMNS();
    if (woven) {
        poly1305_join(mac->h, a, b, mac->join);
    }
    CHACHA20_DIAGONALS();
    CHACHA20_DOUBLE_ROUND();

#undef CHACHAPOLY_BLOCKS
#undef CHACHAPOLY_ROUNDS_AND_BLOCKS

    // A block of key stream is the state after the rounds plus the state
    // before them.
    chacha20_rows_avx2(row0, ADD(x0, v[0]), ADD(x1, v[1]), ADD(x2, v[2]), ADD(x3, v[3]));
    chacha20_rows_avx2(row1, ADD(x4, v[4]), ADD(x5, v[5]), ADD(x6, v[6]), ADD(x7, v[7]));
    chacha20_rows_avx2(row2, ADD(x8, v[8]), ADD(x9, v[9]), ADD(x10, v[10]), ADD(x11, v[11]));
    chacha20_rows_avx2(row3, ADD(x12, v[12]), ADD(x13, v[13]), ADD(x14, v[14]), ADD(x15, v[15]));
    chacha20_xor64_avx2(out, in, row0[0], row1[0], row2[0], row3[0], false);
    chacha20_xor64_avx2(out + 64, in + 64, row0[1], row1[1], row2[1], row3[1], false);
    chacha20_xor64_avx2(out + 128, in + 128, row0[2], row1[2], row2[2], row3[2], false);
    chacha20_xor64_avx2(out + 192, in + 192, row0[3], row1[3], row2[3], row3[3], false);
    chacha20_xor64_avx2(out + 256, in + 256, row0[0], row1[0], row2[0], row3[0], true);
    chacha20_xor64_avx2(out + 320, in + 320, row0[1], row1[1], row2[1], row3[1], true);
    chacha20_xor64_avx2(out + 384, in + 384, row0[2], row1[2], row2[2], row3[2], true);
    chacha20_xor64_avx2(out + 448, in + 448, row0[3], row1[3], row2[3], row3[3], true);
}

#undef WORD
#undef ADD
#undef XOR
#undef ROL
#undef W

[[gnu::noinline, gnu::target("avx2,bmi,bmi2")]]
static void chacha20_plain_avx2(const __m256i v[static CHACHA20_WORDS], uint8_t *out,
                                const uint8_t *in)
{
    chacha20_batch_avx2(v, out, in, false, nullptr, nullptr);
}

[[gnu::noinline, gnu::target("avx2,bmi,bmi2")]]
static void chacha20_woven_avx2(const __m256i v[static CHACHA20_WORDS], uint8_t *out,
                                const uint8_t *in, struct poly1305 *mac, const uint8_t *mac_in)
{
    chacha20_batch_avx2(v, out, in, true, mac, mac_in);
}

// XORs key stream into the last bytes of a text, fewer than a batch has,
// through a buffer that holds a batch. `woven` and what follows it are
// those of chacha20_batch_avx2().
CHACHAPOLY_AVX2 void chacha20_tail_avx2(const __m256i v[static CHACHA20_WORDS], uint8_t *out,
                                        const uint8_t *in, size_t len, const bool woven,
                                        struct poly1305 *mac, const uint8_t *mac_in)
{
    uint8_t buffer[CHACHAPOLY_BATCH] = {0};

    memcpy(buffer, in, len);
    if (woven) {
        chacha20_woven_avx2(v, buffer, buffer, mac, mac_in);
    } else {
        chacha20_plain_avx2(v, buffer, buffer);
    }
    memcpy(out, buffer, len);
}

// A batch costs about what two blocks cost one after another.
[[gnu::target("avx2,bmi,bmi2")]]
static void chacha20_xor_avx2(uint32_t state[static CHACHA20_WORDS], uint8_t *out,
                              const uint8_t *in, size_t len)
{
    __m256i v[CHACHA20_WORDS];
    size_t done = 0;

    if (len <= CHACHA20_BLOCK) {
        chacha20_xor_portable(state, out, in, len);
        return;
    }
    chacha20_load_avx2(v, state);
    for (; len - done >= CHACHAPOLY_BATCH; done += CHACHAPOLY_BATCH) {
        chacha20_plain_avx2(v, out + done, in + done);
        chacha20_next_avx2(v);
    }
    if (done < len) {
        chacha20_tail_avx2(v, out + done, in + done, len - done, false, nullptr, nullptr);
    }
}

// A message that one batch has the key stream for, block 0 included, takes
// the key of the authenticator from that batch as well.
enum : size_t { CHACHAPOLY_SHORT = CHACHAPOLY_BATCH - CHACHA20_BLOCK };

// The ciphertext of a batch exists only once the batch is done, so the
// authenticator runs one batch behind the cipher: woven into each batch it
// takes the ciphertext of the batch before.
[[gnu::target("avx2,bmi,bmi2")]]
static void chachapoly_seal_avx2(uint32_t state[static CHACHA20_WORDS], uint8_t *out,
                                 uint8_t tag[static CHACHAPOLY_TAG_BYTES], const uint8_t *in,
                                 size_t len, const uint8_t *aad, size_t aad_len)
{
    struct poly1305 mac;
    __m256i v[CHACHA20_WORDS];

    if (len <= CHACHAPOLY_SHORT) {
        uint8_t buffer[CHACHAPOLY_BATCH] = {0};

        if (len != 0) {
            memcpy(buffer + CHACHA20_BLOCK, in, len);
        }
        chacha20_load_avx2(v, state);
        chacha20_plain_avx2(v, buffer, buffer);
        poly1305_init(&mac, buffer);
        poly1305_pad(&mac, aad, aad_len);
        poly1305_pad(&mac, buffer + CHACHA20_BLOCK, len);
        if (len != 0) {
            memcpy(out, buffer + CHACHA20_BLOCK, len);
        }
    } else {
        size_t done = 0;

        chachapoly_begin(&mac, state, aad, aad_len);
        chacha20_load_avx2(v, state);
        if (len >= CHACHAPOLY_BATCH) {
            poly1305_join_init(&mac);
            chacha20_plain_avx2(v, out, in);
            chacha20_next_avx2(v);
            done = CHACHAPOLY_BATCH;
        }
        for (; len - done >= CHACHAPOLY_BATCH; done += CHACHAPOLY_BATCH) {
            chacha20_woven_avx2(v, out + done, in + done, &mac, out + done - CHACHAPOLY_BATCH);
            chacha20_next_avx2(v);
        }
        if (done < len) {
            if (done != 0) {
                chacha20_tail_avx2(v, out + done, in + done, len - done, true, &mac,
                                   out + done - CHACHAPOLY_BATCH);
            } else {
                chacha20_tail_avx2(v, out, in, len, false, nullptr, nullptr);
            }
            poly1305_pad(&mac, out + done, len - done);
        } else {
            poly1305_pair(&mac, out + done - CHACHAPOLY_BATCH);
        }
    }
    chachapoly_end(&mac, tag, aad_len, len);
}

// The ciphertext is all there, so each batch is authenticated while it is
// decrypted.
[[gnu::target("avx2,bmi,bmi2")]]
static void chachapoly_open_avx2(uint32_t state[static CHACHA20_WORDS], uint8_t *out,
                                 uint8_t tag[static CHACHAPOLY_TAG_BYTES], const uint8_t *in,
                                 size_t len, const uint8_t *aad, size_t aad_len)
{
    struct poly1305 mac;
    __m256i v[CHACHA20_WORDS];

    if (len <= CHACHAPOLY_SHORT) {
        uint8_t buffer[CHACHAPOLY_BATCH] = {0};

        if (len != 0) {
            memcpy(buffer + CHACHA20_BLOCK, in, len);
        }
        chacha20_load_avx2(v, state);
        chacha20_plain_avx2(v, buffer, buffer);
        poly1305_init(&mac, buffer);
        poly1305_pad(&mac, aad, aad_len);
        poly1305_pad(&mac, in, len);
        if (len != 0) {
            memcpy(out, buffer + CHACHA20_BLOCK, len);
        }
    } else {
        size_t done = 0;

        chachapoly_begin(&mac, state, aad, aad_len);
        chacha20_load_avx2(v, state);
        if (len >= CHACHAPOLY_BATCH) {
            poly1305_join_init(&mac);
        }
        for (; len - done >= CHACHAPOLY_BATCH; done += CHACHAPOLY_BATCH) {
            chacha20_woven_avx2(v, out + done, in + done, &mac, in + done);
            chacha20_next_avx2(v);
        }
        if (done < len) {
            poly1305_pad(&mac, in + done, len - done);
            chacha20_tail_avx2(v, out + done, in + done, len - done, false, nullptr, nullptr);
        }
    }
    chachapoly_end(&mac, tag, aad_len, len);
}

#undef CHACHAPOLY_AVX2

#endif

#undef CHACHA20_QUARTER
#undef CHACHA20_COLUMNS
#undef CHACHA20_DIAGONALS
#undef CHACHA20_DOUBLE_ROUND

// The functions of a back end. Each starts from a state that
// chacha20_setup() has made and uses it up.
struct chachapoly_backend {
    // XORs the key stream into len bytes, from the block that the state
    // numbers on.
    void (*xor)(uint32_t state[static CHACHA20_WORDS], uint8_t *out, const uint8_t *in,
                size_t len);
    // Encrypts and authenticates, and decrypts and computes the tag that
    // the ciphertext ought to have come with. The state is at block 0.
    void (*seal)(uint32_t state[static CHACHA20_WORDS], uint8_t *out,
                 uint8_t tag[static CHACHAPOLY_TAG_BYTES], const uint8_t *in, size_t len,
                 const uint8_t *aad, size_t aad_len);
    void (*open)(uint32_t state[static CHACHA20_WORDS], uint8_t *out,
                 uint8_t tag[static CHACHAPOLY_TAG_BYTES], const uint8_t *in, size_t len,
                 const uint8_t *aad, size_t aad_len);
};

static const struct chachapoly_backend chachapoly_portable = {
    .xor = chacha20_xor_portable,
    .seal = chachapoly_seal_portable,
    .open = chachapoly_open_portable,
};

#if defined(CPU_X86_64)

static const struct chachapoly_backend chachapoly_avx2 = {
    .xor = chacha20_xor_avx2,
    .seal = chachapoly_seal_avx2,
    .open = chachapoly_open_avx2,
};

#endif

static const struct chachapoly_backend *chachapoly_select(void)
{
#if defined(CPU_X86_64)
    if (cpu_features() & CPU_AVX2) {
        return &chachapoly_avx2;
    }
#endif
    return &chachapoly_portable;
}

void chacha20(uint8_t *out, const uint8_t *in, size_t len,
              const uint8_t key[static CHACHAPOLY_KEY_BYTES],
              const uint8_t nonce[static CHACHAPOLY_NONCE_BYTES], uint32_t counter)
{
    uint32_t state[CHACHA20_WORDS];

    // The last block of a stream is number 2^32 - 1.
    assert((uint64_t)(len / CHACHA20_BLOCK) + (len % CHACHA20_BLOCK != 0) <=
           (UINT64_C(1) << 32) - counter);

    chacha20_setup(state, key, nonce, counter);
    chachapoly_select()->xor(state, out, in, len);
}

void chachapoly_seal(uint8_t *ciphertext, uint8_t tag[static CHACHAPOLY_TAG_BYTES],
                     const uint8_t *plaintext, size_t len, const uint8_t *aad, size_t aad_len,
                     const uint8_t nonce[static CHACHAPOLY_NONCE_BYTES],
                     const uint8_t key[static CHACHAPOLY_KEY_BYTES])
{
    uint32_t state[CHACHA20_WORDS];

    assert((uint64_t)len <= CHACHAPOLY_MESSAGE_MAX);

    chacha20_setup(state, key, nonce, 0);
    chachapoly_select()->seal(state, ciphertext, tag, plaintext, len, aad, aad_len);
}

// Whether two tags are equal, found in the same time wherever they differ:
// an attacker who could tell how many bytes of a forged tag were right
// would find the right tag byte by byte. The function stays out of line so
// that it is compiled as it is written, whatever its caller does with the
// answer.
[[gnu::noinline]] static bool chachapoly_equal(const uint8_t a[static CHACHAPOLY_TAG_BYTES],
                                               const uint8_t b[static CHACHAPOLY_TAG_BYTES])
{
    const uint64_t difference =
        (load64_le(a) ^ load64_le(b)) | (load64_le(a + 8) ^ load64_le(b + 8));

    return difference == 0;
}

bool chachapoly_open(uint8_t *plaintext, const uint8_t *ciphertext, size_t len,
                     const uint8_t tag[static CHACHAPOLY_TAG_BYTES], const uint8_t *aad,
                     size_t aad_len, const uint8_t nonce[static CHACHAPOLY_NONCE_BYTES],
                     const uint8_t key[static CHACHAPOLY_KEY_BYTES])
{
    uint32_t state[CHACHA20_WORDS];
    uint8_t expected[CHACHAPOLY_TAG_BYTES];

    assert((uint64_t)len <= CHACHAPOLY_MESSAGE_MAX);

    chacha20_setup(state, key, nonce, 0);
    chachapoly_select()->open(state, plaintext, expected, ciphertext, len, aad, aad_len);
    if (!chachapoly_equal(expected, tag)) {
        if (len != 0) {
            memset(plaintext, 0, len);
        }
        return false;
    }
    return true;
}
