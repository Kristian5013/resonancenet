// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// What becomes of the cards of a process when a program reads or writes
// where its card has no memory. card.h says it for the cards of the PTX
// kind: the card fails, and with it every such card of the process, and
// none of them opens again. For a card of the other kind it promises
// nothing, so those are left out here.
//
// No test does this unasked. The driver notes every such fault in the log
// of the system, as error 31 of the card, and there is no way back from it
// within a process. So this is a program of its own, and it starts itself
// once more for each case.
//
// Usage: card_faults             every case on every card
//        card_faults CARD CASE   one case, in this process

#include "engine/card.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

// The number at one address goes to another.
static const char moved_text[] =
    ".version 8.8\n"
    ".target sm_120a\n"
    ".address_size 64\n"
    ".visible .entry moved(.param .u64 p_to, .param .u64 p_from)\n"
    "{\n"
    ".reg .u64 %to, %from, %x;\n"
    "ld.param.u64 %to, [p_to];\n"
    "ld.param.u64 %from, [p_from];\n"
    "ld.global.u64 %x, [%from];\n"
    "st.global.u64 [%to], %x;\n"
    "ret;\n"
    "}\n";

static const struct card_program program = {.ptx = moved_text};

// An address at which no card has memory.
enum : uint64_t { NOWHERE = 4096 };

static const char *const cases[] = {"reads", "writes"};

static int wrong;

#define EXPECT(condition) expect(condition, #condition, __LINE__)

static void expect(bool condition, const char *text, int line)
{
    if (!condition) {
        printf("card_faults.c:%d: not so: %s\n", line, text);
        wrong++;
    }
}

// Whether a card moves a number within memory of its own.
static bool moves(struct card *card, uint64_t number)
{
    struct card_memory memory;
    uint64_t numbers[2] = {number, ~number};

    if (!card_allocate(card, &memory, sizeof numbers)) {
        return false;
    }
    const uint64_t parameters[2] = {memory.address + sizeof number, memory.address};
    const bool moved = card_write(card, memory, numbers, sizeof numbers) &&
                       card_run(card, &program, "moved", 1, 1, parameters, 2) &&
                       card_read(card, numbers, memory, sizeof numbers) && numbers[1] == number;

    card_free(card, memory);
    return moved;
}

// Whether every function refuses a card.
static bool refuses(struct card *card)
{
    struct card_memory memory = {.address = NOWHERE, .bytes = 8};
    struct card_memory piece = memory;
    uint64_t number = 0;
    const uint64_t parameters[2] = {NOWHERE, NOWHERE};
    const int failure = card->failure;
    bool refused = !card_allocate(card, &piece, 8) && piece.bytes == 0;

    refused &= !card_write(card, memory, &number, sizeof number);
    refused &= !card_read(card, &number, memory, sizeof number);
    refused &= !card_run(card, &program, "moved", 1, 1, parameters, 2);
    refused &= !card_wait(card);
    card_free(card, memory);
    return refused && card->failure == failure;
}

// One case: a card of the given index, a second object for the same card
// and a third for the card after it, which is the same again where the
// machine has one card.
static int faults(size_t index, size_t what)
{
    const size_t count = card_count();
    struct card faulty;
    struct card beside;
    struct card far;
    struct card again;
    struct card_memory memory;

    if (index >= count || what >= sizeof cases / sizeof cases[0]) {
        printf("card_faults: no such card or case\n");
        return 2;
    }
    if (!card_open(&faulty, index) || !card_open(&beside, index) ||
        !card_open(&far, (index + 1) % count)) {
        printf("card_faults: the driver does not give the cards out\n");
        return 2;
    }
    EXPECT(moves(&faulty, 11) && moves(&beside, 12) && moves(&far, 13));
    EXPECT(card_allocate(&faulty, &memory, sizeof(uint64_t)));

    // The program is started like any other. That it failed shows when
    // the card is waited for.
    const uint64_t parameters[2] = {what == 1 ? NOWHERE : memory.address,
                                    what == 0 ? NOWHERE : memory.address};

    EXPECT(card_run(&faulty, &program, "moved", 1, 1, parameters, 2));
    EXPECT(!card_wait(&faulty));
    EXPECT(faulty.failure != 0);
    EXPECT(refuses(&faulty));

    // The cards that had no part in it have failed as well.
    EXPECT(!card_wait(&beside) && beside.failure != 0);
    EXPECT(refuses(&beside));
    EXPECT(!card_wait(&far) && far.failure != 0);
    EXPECT(refuses(&far));
    card_close(&faulty);
    card_close(&beside);
    card_close(&far);

    // And none opens again.
    for (size_t i = 0; i < count; i++) {
        const bool opened = card_open(&again, i);

        EXPECT(!opened);
        if (opened) {
            card_close(&again);
        }
    }
    return wrong == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    int failed = 0;

    card_limit(CARD_PTX);
    if (argc == 3) {
        return faults(strtoul(argv[1], nullptr, 10), strtoul(argv[2], nullptr, 10));
    }
    const size_t count = card_count();

    if (count == 0) {
        printf("card_faults: the machine has no card to try\n");
        return 0;
    }
    for (size_t index = 0; index < count; index++) {
        for (size_t what = 0; what < sizeof cases / sizeof cases[0]; what++) {
            char card[24];
            char number[24];
            int status = 0;

            snprintf(card, sizeof card, "%zu", index);
            snprintf(number, sizeof number, "%zu", what);
            fflush(stdout);
            const pid_t child = fork();

            if (child == 0) {
                execl("/proc/self/exe", argv[0], card, number, (char *)nullptr);
                _exit(127);
            }
            const bool good = child > 0 && waitpid(child, &status, 0) == child &&
                              WIFEXITED(status) && WEXITSTATUS(status) == 0;

            printf("%s card %zu, a program that %s where no memory is\n", good ? "ok  " : "FAIL",
                   index, cases[what]);
            failed += !good;
        }
    }
    return failed == 0 ? 0 : 1;
}
