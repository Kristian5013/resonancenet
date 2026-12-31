// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/cpu.h"
#include "test/bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double seconds(void)
{
    struct timespec now;

#if defined(TIME_MONOTONIC)
    timespec_get(&now, TIME_MONOTONIC);
#else
    timespec_get(&now, TIME_UTC);
#endif
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

static double time_calls(void (*run)(void), unsigned long calls)
{
    const double start = seconds();

    for (unsigned long i = 0; i < calls; i++) {
        run();
    }
    return seconds() - start;
}

void bench(const char *name, void (*run)(void), size_t items, size_t bytes)
{
    // Enough calls for a measurement to last 50 ms, or one call where a
    // call takes longer.
    unsigned long calls = 1;
    double best = time_calls(run, calls);
    while (best < 0.05) {
        calls *= 2;
        best = time_calls(run, calls);
    }
    for (int repeat = 0; repeat < 6; repeat++) {
        const double elapsed = time_calls(run, calls);

        if (elapsed < best) {
            best = elapsed;
        }
    }

    const double per_call = best / (double)calls;
    const double per_item = per_call / (double)items;
    if (per_item < 1e-12) {
        printf("  %-48s %10.2f fs", name, per_item * 1e15);
    } else if (per_item < 1e-9) {
        printf("  %-48s %10.2f ps", name, per_item * 1e12);
    } else if (per_item < 1e-5) {
        printf("  %-48s %10.1f ns", name, per_item * 1e9);
    } else if (per_item < 1e-2) {
        printf("  %-48s %10.2f us", name, per_item * 1e6);
    } else {
        printf("  %-48s %10.2f ms", name, per_item * 1e3);
    }
    if (bytes != 0) {
        printf(" %9.1f MB/s", (double)bytes / per_call * 1e-6);
    }
    printf("\n");
}

// Runs every benchmark, or only those whose name contains the argument,
// once per level, like the tests, and then those of every graphics card,
// which the level makes no difference to. Pin the process to one core for
// steady numbers, for example with taskset. RESONANCENET_CARD_KINDS in the
// environment gives the kinds of card that the machine is taken to have,
// as it does for the tests (check.h).
int main(int argc, char **argv)
{
    static const struct {
        const char *name;
        void (*run)(void);
    } benchmarks[] = {
        {"keccak", bench_keccak},
        {"chachapoly", bench_chachapoly},
        {"float32", bench_float32},
        {"model", bench_model},
        {"nvfp4", bench_nvfp4},
        {"tree", bench_tree},
        {"corpus", bench_corpus},
    };
    static const struct {
        const char *name;
        void (*run)(struct card *);
    } on_cards[] = {
        {"float32", bench_float32_card},
        {"model", bench_model_card},
        {"nvfp4", bench_nvfp4_card},
    };
    // As in the tests: a level is run where the processor has its
    // features, and with what it has of `beside`.
    static const struct {
        const char *name;
        unsigned features;
        unsigned beside;
    } levels[] = {
        {"portable", 0, 0},
        {"avx2", CPU_AVX2, CPU_ADX},
        {"avx512", CPU_AVX2 | CPU_AVX512, CPU_ADX},
    };
    const char *filter = argc > 1 ? argv[1] : "";
    const char *const kinds = getenv("RESONANCENET_CARD_KINDS");
    bool cards = false;

    cpu_limit(~0u);
    const unsigned supported = cpu_features();

    for (size_t l = 0; l < sizeof levels / sizeof levels[0]; l++) {
        if ((levels[l].features & supported) != levels[l].features) {
            continue;
        }
        cpu_limit(levels[l].features | levels[l].beside);
        printf("%s\n", levels[l].name);
        for (size_t b = 0; b < sizeof benchmarks / sizeof benchmarks[0]; b++) {
            if (strstr(benchmarks[b].name, filter) != nullptr) {
                benchmarks[b].run();
            }
        }
    }

    // The cards are not looked for where nothing is asked of them: the
    // first look starts the driver, which takes a while.
    cpu_limit(~0u);
    for (size_t b = 0; b < sizeof on_cards / sizeof on_cards[0]; b++) {
        cards |= strstr(on_cards[b].name, filter) != nullptr;
    }
    if (cards && kinds != nullptr) {
        card_limit((unsigned)strtoul(kinds, nullptr, 10));
    }
    for (size_t index = 0; cards && index < card_count(); index++) {
        struct card card;

        if (!card_open(&card, index)) {
            continue;
        }
        printf("card %zu, %s, programs in %s\n", index, card.name,
               card.kind == CARD_PTX ? "PTX" : "SPIR-V");
        for (size_t b = 0; b < sizeof on_cards / sizeof on_cards[0]; b++) {
            if (strstr(on_cards[b].name, filter) != nullptr) {
                on_cards[b].run(&card);
            }
        }
        card_close(&card);
    }
    return 0;
}
