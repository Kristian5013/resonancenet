// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/chachapoly.h"
#include "test/bench.h"

#include <stdlib.h>

enum : size_t {
    LONG_LEN = (size_t)1 << 20,
    // What a packet has before its contents: the three bytes of its length.
    AAD_LEN = 3,
};

static uint8_t key[CHACHAPOLY_KEY_BYTES];
static uint8_t nonce[CHACHAPOLY_NONCE_BYTES];
static uint8_t text[LONG_LEN];
static uint8_t sealed[LONG_LEN];
static uint8_t opened[LONG_LEN];
static uint8_t tag[CHACHAPOLY_TAG_BYTES];
static size_t len;

static void stream(void)
{
    chacha20(sealed, text, len, key, nonce, 1);
}

static void seal(void)
{
    chachapoly_seal(sealed, tag, text, len, text, AAD_LEN, nonce, key);
}

static void open(void)
{
    if (!chachapoly_open(opened, sealed, len, tag, text, AAD_LEN, nonce, key)) {
        abort();
    }
}

void bench_chachapoly(void)
{
    static const struct {
        const char *stream, *seal, *open;
        size_t len;
    } sizes[] = {
        {"chacha20, 64 bytes", "chachapoly_seal, 64 bytes", "chachapoly_open, 64 bytes", 64},
        {nullptr, "chachapoly_seal, 256 bytes", "chachapoly_open, 256 bytes", 256},
        {nullptr, "chachapoly_seal, 1 KiB", "chachapoly_open, 1 KiB", 1024},
        {nullptr, "chachapoly_seal, 16 KiB", "chachapoly_open, 16 KiB", 16384},
        {"chacha20, 1 MiB", "chachapoly_seal, 1 MiB", "chachapoly_open, 1 MiB", LONG_LEN},
    };

    // Memory in use, as in keccak_bench.c.
    for (size_t i = 0; i < LONG_LEN; i++) {
        text[i] = (uint8_t)(167 * i + 13);
        sealed[i] = 1;
        opened[i] = 1;
    }
    for (size_t i = 0; i < sizeof key; i++) {
        key[i] = (uint8_t)(167 * i + 13);
    }
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        len = sizes[s].len;
        if (sizes[s].stream != nullptr) {
            bench(sizes[s].stream, stream, 1, len);
        }
        bench(sizes[s].seal, seal, 1, len);
        bench(sizes[s].open, open, 1, len);
    }
}
