// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef TEST_BENCH_H
#define TEST_BENCH_H

#include "engine/card.h"

#include <stddef.h>

// Times `run` and prints a line with the time per item and, where bytes is
// not zero, the throughput. One call of `run` processes `items` items,
// `bytes` bytes in all. The time reported is the least of several
// measurements, each of as many calls as take 50 ms.
void bench(const char *name, void (*run)(void), size_t items, size_t bytes);

// One function per benchmark file, listed in bench.c.
void bench_chachapoly(void);
void bench_corpus(void);
void bench_float32(void);
void bench_keccak(void);
void bench_model(void);
void bench_nvfp4(void);
void bench_tree(void);

// And one for what a file measures on a graphics card, which is open and
// stays so.
void bench_float32_card(struct card *card);
void bench_model_card(struct card *card);
void bench_nvfp4_card(struct card *card);

#endif
