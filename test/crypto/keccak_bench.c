// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/keccak.h"
#include "test/bench.h"

enum {
    LONG_LEN = 1 << 20,
    // A short input of 96 bytes, which is three values of 32.
    SHORT_LEN = 96,
    DIGEST_LEN = 32,
    // Enough short inputs to fill the widest code eight times over.
    BATCH = 64,
};

static uint64_t state[25];
static uint8_t message[LONG_LEN];
static uint8_t digest[DIGEST_LEN];
static const uint8_t *batch_in[BATCH];
static uint8_t *batch_out[BATCH];

static void permutation(void)
{
    keccak_f1600(state);
}

static void shake256_long(void)
{
    shake256(digest, DIGEST_LEN, message, LONG_LEN);
}

static void shake256_sponge(void)
{
    struct keccak sponge;

    shake256_init(&sponge);
    keccak_absorb(&sponge, message, LONG_LEN);
    keccak_squeeze(&sponge, digest, DIGEST_LEN);
}

// Each hash takes the digest of the one before it, as a hash chain does:
// the digest replaces the last 32 bytes of the input.
static void shake256_short(void)
{
    shake256(message + SHORT_LEN - DIGEST_LEN, DIGEST_LEN, message, SHORT_LEN);
}

static void shake256_chains(void)
{
    shake256_batch(batch_out, DIGEST_LEN, batch_in, SHORT_LEN, BATCH);
}

void bench_keccak(void)
{
    // Memory that was never written reads as one shared page of zeros,
    // which is slower to walk than memory in use: 30% for a megabyte on
    // the machine this was measured on.
    for (size_t i = 0; i < LONG_LEN; i++) {
        message[i] = (uint8_t)(167 * i + 13);
    }
    // One step of 64 hash chains side by side.
    for (size_t k = 0; k < BATCH; k++) {
        batch_in[k] = message + k * SHORT_LEN;
        batch_out[k] = message + k * SHORT_LEN + SHORT_LEN - DIGEST_LEN;
    }

    bench("keccak_f1600", permutation, 1, 0);
    bench("shake256, 1 MiB", shake256_long, 1, LONG_LEN);
    bench("shake256 through a sponge, 1 MiB", shake256_sponge, 1, LONG_LEN);
    bench("shake256, 96 bytes", shake256_short, 1, SHORT_LEN);
    bench("shake256_batch, 96 bytes, per hash", shake256_chains, BATCH, BATCH * SHORT_LEN);
}
