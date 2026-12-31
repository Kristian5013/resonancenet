// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Whether a product on a card reads nothing but its two matrices. A block
// of the program has warps for two times 32 vectors of the first matrix,
// so where the records of that matrix are an odd number, the last block
// has two warps without a record: they have to end before they load. What
// they would load lies behind the matrix, and no result tells whether they
// did. But a read where the card has no memory fails every card of the
// process (card.h).
//
// So a matrix is put where the memory of a card ends, in the last bytes of
// the piece that was allocated last, and multiplied there: the first of
// the two, and the second, of which every warp has a record. That the
// memory does end there is shown afterwards by the same product on a
// matrix that is said to have 32 vectors more than it has: its warps read
// behind the piece, and the card has to fail.
//
// No test does this unasked. The driver notes the fault in the log of the
// system, as error 31 of the card, and there is no way back from it within
// a process. So this is a program of its own, and it starts itself once
// more for each case.
//
// That a card fails over such a read is what card.h says of the cards of
// the PTX kind, and those alone are tried here. The program in SPIR-V has
// threads that are to load nothing as well, those for the vectors that a
// matrix has no record of, and of a card of that kind nothing is promised:
// none of the four that this was tried with through Vulkan, under three
// drivers, failed over a read right behind a piece. Where the programs are
// computed on the processor, though, the memory of the card is memory of
// the process, and there the tests multiply between pages that may not be
// touched (nvfp4_tests.c).
//
// Usage: nvfp4_faults              every case on every card
//        nvfp4_faults CARD CASE    one case, in this process

#include "engine/nvfp4.h"
#include "engine/nvfp4_card.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

enum : size_t {
    // The most vectors of a matrix, with the 32 that one is said to have
    // more, and the longest of them.
    ROWS = 128,
    LENGTH = 192,
    // The piece that is allocated last. The driver gives a piece of this
    // size memory of its own, which ends where the piece ends.
    LAST = (size_t)2 << 20,
};

// The cases: the vectors of the two matrices, their length, and which of
// the two lies where the memory ends.
static const struct shape {
    size_t rows_a;
    size_t rows_b;
    size_t length;
    bool second;
} shapes[] = {
    {1, 1, 64, false},  {32, 16, 128, false}, {65, 40, 192, false},
    {96, 17, 128, false}, {64, 1, 128, true},  {40, 33, 192, true},
};

static_assert(96 + NVFP4_CARD_VECTORS <= ROWS && 40 + NVFP4_CARD_VECTORS <= ROWS);

static uint8_t elements[2][ROWS * LENGTH / 2];
static uint8_t scales[2][ROWS * LENGTH / NVFP4_BLOCK];
static float values[ROWS * LENGTH];
static int64_t sums[ROWS * ROWS];
static int64_t card_sums[ROWS * ROWS];
static float product[ROWS * ROWS];
static float card_product[ROWS * ROWS];

static int wrong;

#define EXPECT(condition) expect(condition, #condition, __LINE__)

static void expect(bool condition, const char *text, int line)
{
    if (!condition) {
        printf("nvfp4_faults.c:%d: not so: %s\n", line, text);
        wrong++;
    }
}

// A matrix of numbers of every size up to 2048, which a sequence gives.
static struct nvfp4 made(size_t which, size_t rows, size_t length)
{
    struct nvfp4 matrix = {elements[which], scales[which], rows, length, 0};
    uint64_t state = 1 + which;

    for (size_t i = 0; i < rows * length; i++) {
        state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        values[i] = (float)(int32_t)(state >> 32) * 0x1p-20f;
    }
    nvfp4_quantize(&matrix, values);
    return matrix;
}

static int reads(size_t index, size_t number)
{
    if (index >= card_count() || number >= sizeof shapes / sizeof shapes[0]) {
        printf("nvfp4_faults: no such card or case\n");
        return 2;
    }
    const struct shape *const shape = &shapes[number];
    const struct nvfp4 a = made(0, shape->rows_a, shape->length);
    const struct nvfp4 b = made(1, shape->rows_b, shape->length);
    const size_t count = a.rows * b.rows;
    // The sums of the product that has 32 vectors more on one side.
    const size_t most = (a.rows + NVFP4_CARD_VECTORS) * (b.rows + NVFP4_CARD_VECTORS);
    const size_t bytes_a = nvfp4_card_bytes(a.rows, a.length);
    const size_t bytes_b = nvfp4_card_bytes(b.rows, b.length);
    struct card card;
    struct nvfp4_card on_a = {0};
    struct nvfp4_card on_b = {0};
    struct card_memory out_sums;
    struct card_memory out_product;
    struct card_memory last;

    nvfp4_sums(sums, &a, &b);
    nvfp4_product(product, &a, &b);
    if (!card_open(&card, index)) {
        printf("nvfp4_faults: the driver does not give the card out\n");
        return 2;
    }
    if (!card_allocate(&card, shape->second ? &on_a.memory : &on_b.memory,
                       shape->second ? bytes_a : bytes_b) ||
        !card_allocate(&card, &out_sums, most * sizeof(int64_t)) ||
        !card_allocate(&card, &out_product, most * sizeof(float)) ||
        !card_allocate(&card, &last, LAST)) {
        printf("nvfp4_faults: the card has no memory for the matrices\n");
        return 2;
    }
    if (shape->second) {
        on_b.memory = card_part(last, LAST - bytes_b, bytes_b);
    } else {
        on_a.memory = card_part(last, LAST - bytes_a, bytes_a);
    }

    // The product as it is: the card computes what the processor does,
    // and is none the worse for it.
    EXPECT(nvfp4_card_put(&card, &on_a, &a) && nvfp4_card_put(&card, &on_b, &b));
    EXPECT(nvfp4_card_sums(&card, out_sums, &on_a, &on_b));
    EXPECT(nvfp4_card_product(&card, out_product, &on_a, &on_b));
    EXPECT(card_read(&card, card_sums, out_sums, count * sizeof(int64_t)));
    EXPECT(card_read(&card, card_product, out_product, count * sizeof(float)));
    EXPECT(memcmp(card_sums, sums, count * sizeof(int64_t)) == 0);
    EXPECT(memcmp(card_product, product, count * sizeof(float)) == 0);
    EXPECT(card.failure == 0);
    if (wrong != 0) {
        return 1;
    }

    // The same with 32 vectors more than the matrix at the end has: the
    // warps of the product read behind it.
    struct nvfp4_card *const longer = shape->second ? &on_b : &on_a;

    longer->rows += NVFP4_CARD_VECTORS;
    longer->memory.bytes = nvfp4_card_bytes(longer->rows, longer->length);
    if (nvfp4_card_sums(&card, out_sums, &on_a, &on_b) && card_wait(&card)) {
        printf("nvfp4_faults: the card did not fail over a read behind the piece that was "
               "allocated last, so nothing was shown\n");
        return 3;
    }
    return 0;
}

int main(int argc, char **argv)
{
    int failed = 0;

    card_limit(CARD_PTX);
    if (argc == 3) {
        return reads(strtoul(argv[1], nullptr, 10), strtoul(argv[2], nullptr, 10));
    }
    const size_t count = card_count();

    if (count == 0) {
        printf("nvfp4_faults: the machine has no card to try\n");
        return 0;
    }
    for (size_t index = 0; index < count; index++) {
        for (size_t number = 0; number < sizeof shapes / sizeof shapes[0]; number++) {
            const struct shape *const shape = &shapes[number];
            char card[24];
            char which[24];
            int status = 0;

            snprintf(card, sizeof card, "%zu", index);
            snprintf(which, sizeof which, "%zu", number);
            fflush(stdout);
            const pid_t child = fork();

            if (child == 0) {
                execl("/proc/self/exe", argv[0], card, which, (char *)nullptr);
                _exit(127);
            }
            const bool good = child > 0 && waitpid(child, &status, 0) == child &&
                              WIFEXITED(status) && WEXITSTATUS(status) == 0;

            printf("%s card %zu, %zu by %zu vectors of %zu, the %s where the memory ends\n",
                   good ? "ok  " : "FAIL", index, shape->rows_a, shape->rows_b, shape->length,
                   shape->second ? "second" : "first");
            failed += !good;
        }
    }
    return failed == 0 ? 0 : 1;
}
