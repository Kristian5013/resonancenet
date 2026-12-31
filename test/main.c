// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/cpu.h"
#include "test/check.h"
#include "test/suites.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct suite {
    const char *name;
    void (*run)(void);
};

static const struct suite suites[] = {
    {"bytes", test_bytes},
    {"cpu", test_cpu},
    {"card", test_card},
    {"card_parts", test_card_parts},
    {"keccak", test_keccak},
    {"chachapoly", test_chachapoly},
    {"chachapoly_parts", test_chachapoly_parts},
    {"float32", test_float32},
    {"float32_parts", test_float32_parts},
    {"model", test_model},
    {"model_parts", test_model_parts},
    {"nvfp4", test_nvfp4},
    {"nvfp4_parts", test_nvfp4_parts},
    {"tree", test_tree},
    {"corpus", test_corpus},
};

// The suites run once per level: with the portable code alone, then with
// each set of processor features that has code of its own. A level is run
// where the processor has its features, and with them it is given what the
// processor has of `beside`: the features that came to processors after
// those of the level and that no level is named for.
struct level {
    const char *name;
    unsigned features;
    unsigned beside;
};

static const struct level levels[] = {
    {"portable", 0, 0},
    {"avx2", CPU_AVX2, CPU_ADX},
    {"avx512", CPU_AVX2 | CPU_AVX512, CPU_ADX},
};

#if defined(__SANITIZE_ADDRESS__)

#include <sanitizer/asan_interface.h>
#include <sanitizer/lsan_interface.h>

// What AddressSanitizer is told about this program, which calls the
// drivers of graphics cards. The library of NVIDIA's driver does not start
// where the gap between the tables of the sanitizer is kept from every
// use. And that library, like the two through which the same driver
// serves Vulkan, keeps memory for as long as the process runs, which is
// reported as a leak of the tests if they are not named here.
const char *__asan_default_options(void)
{
    return "protect_shadow_gap=0";
}

const char *__lsan_default_options(void)
{
    return "print_suppressions=0";
}

const char *__lsan_default_suppressions(void)
{
    return "leak:libcuda.so\nleak:libnvidia-glcore.so\nleak:libnvidia-glsi.so\n";
}

#endif

// Whether a level is one to run: every level is, unless the environment
// names levels in RESONANCENET_TEST_LEVELS, and then those that it names. A
// mutation run of code that has none of its own for a level runs its
// suites once so.
static bool level_chosen(const char *name)
{
    const char *const only = getenv("RESONANCENET_TEST_LEVELS");

    return only == nullptr || strstr(only, name) != nullptr;
}

// Whether a suite is one to run: every suite is, unless there are
// arguments, and then those whose name contains one of them.
static bool chosen(const char *name, int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        if (strstr(name, argv[i]) != nullptr) {
            return true;
        }
    }
    return argc <= 1;
}

int main(int argc, char **argv)
{
    unsigned long suites_run = 0;

    // The first query of a process is the one that detects the features,
    // and no suite sees it, since a limit is set before each of them. So it
    // is checked here: the next query and a limit that removes nothing both
    // leave the same features.
    const unsigned supported = cpu_features();
    CHECK(cpu_features() == supported);
    cpu_limit(~0u);
    CHECK(cpu_features() == supported);

    for (size_t l = 0; l < sizeof levels / sizeof levels[0]; l++) {
        if (!level_chosen(levels[l].name)) {
            continue;
        }
        if ((levels[l].features & supported) != levels[l].features) {
            printf("skip %s: not supported by this processor\n", levels[l].name);
            continue;
        }
        for (size_t s = 0; s < sizeof suites / sizeof suites[0]; s++) {
            if (!chosen(suites[s].name, argc, argv)) {
                continue;
            }
            const unsigned long failures = check_failures;
            const unsigned long checks = check_count;

            cpu_limit(levels[l].features | levels[l].beside);
            suites[s].run();
            suites_run++;
            printf("%s %s [%s] %lu checks\n", check_failures == failures ? "ok  " : "FAIL",
                   suites[s].name, levels[l].name, check_count - checks);
        }
    }

    printf("%lu suites run, %lu checks, %lu failed\n", suites_run, check_count, check_failures);
    return check_failures == 0 && suites_run != 0 ? 0 : 1;
}
