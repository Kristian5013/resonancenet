// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// For what POSIX adds to C: threads, which give a function a stack that can
// be read afterwards, processes, which a call that aborts ends one of, and
// pages of memory that the process may not touch.
#define _POSIX_C_SOURCE 200809L

#include "test/check.h"

#include "crypto/cpu.h"
#include "engine/card.h"

#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

unsigned long check_count;
unsigned long check_failures;

void check_true(bool condition, const char *expression, const char *file, int line)
{
    check_count++;
    if (!condition) {
        check_failures++;
        printf("%s:%d: check failed: %s\n", file, line, expression);
    }
}

static void print_bytes(const char *label, const uint8_t *bytes, size_t len)
{
    printf("  %s ", label);
    for (size_t i = 0; i < len; i++) {
        printf("%02x", bytes[i]);
    }
    printf("\n");
}

void check_bytes(const uint8_t *actual, const uint8_t *expected, size_t len,
                 const char *expression, const char *file, int line)
{
    check_count++;
    if (len != 0 && memcmp(actual, expected, len) != 0) {
        check_failures++;
        printf("%s:%d: check failed: %s\n", file, line, expression);
        print_bytes("actual  ", actual, len);
        print_bytes("expected", expected, len);
    }
}

static unsigned hex_digit(char digit)
{
    if (digit >= '0' && digit <= '9') {
        return (unsigned)(digit - '0');
    }
    assert(digit >= 'a' && digit <= 'f');
    return (unsigned)(digit - 'a') + 10;
}

size_t unhex(uint8_t *out, size_t capacity, const char *hex)
{
    const size_t len = strlen(hex) / 2;

    assert(strlen(hex) % 2 == 0 && len <= capacity);
    for (size_t i = 0; i < len; i++) {
        out[i] = (uint8_t)(hex_digit(hex[2 * i]) << 4 | hex_digit(hex[2 * i + 1]));
    }
    return len;
}

void fill_pattern(uint8_t *out, size_t len)
{
    for (size_t i = 0; i < len; i++) {
        out[i] = (uint8_t)(167 * i + 13);
    }
}

bool all_bytes(const uint8_t *bytes, size_t len, uint8_t value)
{
    for (size_t i = 0; i < len; i++) {
        if (bytes[i] != value) {
            return false;
        }
    }
    return true;
}

// The stack that check_stack() runs a function on. Before a run every byte
// of it holds STACK_FILL, so the bytes that still do afterwards are those
// the run did not reach. It has room for an unoptimized build, in which the
// vector code of Keccak alone takes half a megabyte.
enum : size_t { STACK_BYTES = (size_t)1 << 21 };
enum : uint8_t { STACK_FILL = 0xa5 };

alignas(4096) static uint8_t stack_memory[STACK_BYTES];
static uint8_t stack_copy[STACK_BYTES];

struct stack_call {
    void (*run)(void *);
    void *argument;
    // The frame that `run` is called from.
    const uint8_t *frame;
};

// AddressSanitizer would not let the frames that are in use be read, nor
// would it let a memcpy do so, which is what a plain loop becomes.
[[gnu::noinline, gnu::no_sanitize("address")]] static void stack_copy_all(void)
{
    const volatile uint8_t *from = stack_memory;

    for (size_t i = 0; i < STACK_BYTES; i++) {
        stack_copy[i] = from[i];
    }
}

static void *stack_start(void *start)
{
    struct stack_call *call = start;

    // Not the address of a variable: AddressSanitizer keeps the variables
    // of a function away from its stack.
    call->frame = __builtin_frame_address(0);
    call->run(call->argument);
    // Before the thread ends, since ending it takes stack as well.
    stack_copy_all();
    return nullptr;
}

struct stack_use check_stack(void (*run)(void *), void *argument)
{
    struct stack_call call = {run, argument, nullptr};
    pthread_attr_t attributes;
    pthread_t thread;
    size_t lowest = 0;

    memset(stack_memory, STACK_FILL, sizeof stack_memory);
    int failed = pthread_attr_init(&attributes);
    failed |= pthread_attr_setstack(&attributes, stack_memory, sizeof stack_memory);
    failed |= pthread_create(&thread, &attributes, stack_start, &call);
    assert(failed == 0);
    failed = pthread_join(thread, nullptr);
    failed |= pthread_attr_destroy(&attributes);
    assert(failed == 0);

    while (stack_copy[lowest] == STACK_FILL) {
        lowest++;
    }
    const size_t frame = (size_t)(call.frame - stack_memory);
    assert(lowest <= frame && frame < STACK_BYTES);
    return (struct stack_use){stack_copy + lowest, frame - lowest, (uintptr_t)call.frame};
}

bool check_stack_holds(struct stack_use use, const uint8_t *bytes, size_t len)
{
    for (size_t i = 0; i + 8 <= use.len; i++) {
        for (size_t piece = 0; piece + 8 <= len; piece += 8) {
            if (memcmp(use.bytes + i, bytes + piece, 8) == 0) {
                return true;
            }
        }
    }
    return false;
}

enum {
    // The status that the process of check_aborts() ends with if abort()
    // was called in it.
    ABORTED = 86,
    // How long that process may run. An assertion stops a call at once, so
    // a call that is still running after as many seconds is not one that
    // aborts, and is ended: a mistake that puts an endless loop where the
    // assertion was fails a check and does not hold up the tests.
    ABORT_SECONDS = 10,
};

static void aborted(int)
{
    _exit(ABORTED);
}

bool check_aborts(void (*run)(void *), void *argument)
{
    int status = 0;
    const pid_t child = fork();

    assert(child >= 0);
    if (child == 0) {
        // abort() ends in the handler: were it left to end the process, the
        // system would record a crash. And what a failed assertion prints
        // would read as a failure of the tests, so it goes nowhere.
        const int nowhere = open("/dev/null", O_WRONLY);

        if (nowhere < 0 || dup2(nowhere, STDERR_FILENO) < 0 ||
            signal(SIGABRT, aborted) == SIG_ERR) {
            _exit(EXIT_FAILURE);
        }
        alarm(ABORT_SECONDS);
        run(argument);
        _exit(EXIT_SUCCESS);
    }
    const pid_t ended = waitpid(child, &status, 0);
    assert(ended == child);
    return WIFEXITED(status) && WEXITSTATUS(status) == ABORTED;
}

enum {
    // The pages that may not be touched, on either side.
    FENCE_PAGES = 16,
    // The status that the tests end with if memory was touched that the
    // process may not touch.
    TOUCHED = 87,
};

static void touched(int)
{
    static const char said[] = "memory that the process may not touch was touched\n";
    const ssize_t written = write(STDERR_FILENO, said, sizeof said - 1);

    (void)written;
    _exit(TOUCHED);
}

// From here on a read or a write where the process has no access ends the
// tests, with a line that says so: were it left to end the process, the
// system would record a crash.
static void watch_touches(void)
{
    struct sigaction action = {.sa_handler = touched};

    sigemptyset(&action.sa_mask);
    const int set = sigaction(SIGSEGV, &action, nullptr);

    assert(set == 0);
}

uint8_t *check_fenced(size_t bytes, size_t *len)
{
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t fence = FENCE_PAGES * page;
    // Pages of zeros that are this process's alone.
    const int zeros = open("/dev/zero", O_RDWR);

    assert(zeros >= 0);
    *len = (bytes + page - 1) / page * page;
    uint8_t *const all = mmap(nullptr, *len + 2 * fence, PROT_NONE, MAP_PRIVATE, zeros, 0);

    assert(all != MAP_FAILED);
    const int allowed = mprotect(all + fence, *len, PROT_READ | PROT_WRITE);

    assert(allowed == 0);
    close(zeros);
    watch_touches();
    return all + fence;
}

void check_unfenced(uint8_t *memory, size_t len)
{
    const size_t fence = FENCE_PAGES * (size_t)sysconf(_SC_PAGESIZE);
    const int unmapped = munmap(memory - fence, len + 2 * fence);

    assert(unmapped == 0);
}

struct check_piece check_piece(size_t bytes, bool before)
{
    struct check_piece piece = {0};

    if (bytes != 0) {
        piece.memory = check_fenced(bytes, &piece.len);
        piece.at = before ? piece.memory : piece.memory + piece.len - bytes;
    }
    return piece;
}

void check_piece_free(struct check_piece *piece)
{
    if (piece->memory != nullptr) {
        check_unfenced(piece->memory, piece->len);
    }
    *piece = (struct check_piece){0};
}

bool check_card_here(struct card *card)
{
    struct card_memory memory;
    uint8_t written[64];
    uint8_t found[64];

    if (card->kind != CARD_SPIRV || !card_allocate(card, &memory, sizeof written)) {
        return false;
    }
    bool here = true;

    for (size_t round = 0; round < 2 && here; round++) {
        for (size_t i = 0; i < sizeof written; i++) {
            written[i] = (uint8_t)(151 * i + 89 * round + 7);
        }
        here = card_write(card, memory, written, sizeof written) && card_wait(card) &&
               check_peek(found, (uintptr_t)memory.address, sizeof found) &&
               memcmp(found, written, sizeof written) == 0;
    }
    card_free(card, memory);
    return here;
}

bool check_peek(uint8_t *to, uintptr_t address, size_t len)
{
    int ends[2];
    bool there = false;

    // A pipe takes so many bytes at once on every system.
    assert(len <= 512);
    if (pipe(ends) != 0) {
        return false;
    }
    // The system copies the bytes into the pipe, and refuses where the
    // process has none.
    if (write(ends[1], (const void *)address, len) == (ssize_t)len) {
        there = read(ends[0], to, len) == (ssize_t)len;
    }
    close(ends[0]);
    close(ends[1]);
    return there;
}

size_t check_cards(void)
{
    const char *const said = getenv("RESONANCENET_CARDS");
    const char *const kinds = getenv("RESONANCENET_CARD_KINDS");
    const size_t wanted = said != nullptr ? strtoul(said, nullptr, 10) : SIZE_MAX;

    if (wanted == 0) {
        return 0;
    }
    // The cards are first counted here, in every suite that works with
    // them, and a limit after that changes nothing.
    if (kinds != nullptr) {
        const unsigned limit = (unsigned)strtoul(kinds, nullptr, 10);

        card_limit(limit);
        // What computes the programs on the processor does so in this
        // process, and a program that reads or writes where it has no
        // memory ends the process there.
        if ((limit & CARD_SOFTWARE) != 0) {
            watch_touches();
        }
    }
    const size_t count = card_count();

    if (said != nullptr) {
        CHECK(count >= wanted);
    }
    return count < wanted ? count : wanted;
}

#if defined(CPU_X86_64)

// Each of these stores the registers before it does anything else, and is
// compiled without the checks of AddressSanitizer, whose code at the start
// of a function could use them. They store to memory that is not on the
// stack, which is left as it is for check_stack() as far as can be.
static uint8_t registers[32 * 64 + 8 * 8];

[[gnu::noinline, gnu::no_sanitize("address"), gnu::target("avx512f,avx512bw")]]
static bool registers_avx512(void)
{
    __asm__ volatile("vmovdqu64 %%zmm0, 0(%0)\n\t"
                     "vmovdqu64 %%zmm1, 64(%0)\n\t"
                     "vmovdqu64 %%zmm2, 128(%0)\n\t"
                     "vmovdqu64 %%zmm3, 192(%0)\n\t"
                     "vmovdqu64 %%zmm4, 256(%0)\n\t"
                     "vmovdqu64 %%zmm5, 320(%0)\n\t"
                     "vmovdqu64 %%zmm6, 384(%0)\n\t"
                     "vmovdqu64 %%zmm7, 448(%0)\n\t"
                     "vmovdqu64 %%zmm8, 512(%0)\n\t"
                     "vmovdqu64 %%zmm9, 576(%0)\n\t"
                     "vmovdqu64 %%zmm10, 640(%0)\n\t"
                     "vmovdqu64 %%zmm11, 704(%0)\n\t"
                     "vmovdqu64 %%zmm12, 768(%0)\n\t"
                     "vmovdqu64 %%zmm13, 832(%0)\n\t"
                     "vmovdqu64 %%zmm14, 896(%0)\n\t"
                     "vmovdqu64 %%zmm15, 960(%0)\n\t"
                     "vmovdqu64 %%zmm16, 1024(%0)\n\t"
                     "vmovdqu64 %%zmm17, 1088(%0)\n\t"
                     "vmovdqu64 %%zmm18, 1152(%0)\n\t"
                     "vmovdqu64 %%zmm19, 1216(%0)\n\t"
                     "vmovdqu64 %%zmm20, 1280(%0)\n\t"
                     "vmovdqu64 %%zmm21, 1344(%0)\n\t"
                     "vmovdqu64 %%zmm22, 1408(%0)\n\t"
                     "vmovdqu64 %%zmm23, 1472(%0)\n\t"
                     "vmovdqu64 %%zmm24, 1536(%0)\n\t"
                     "vmovdqu64 %%zmm25, 1600(%0)\n\t"
                     "vmovdqu64 %%zmm26, 1664(%0)\n\t"
                     "vmovdqu64 %%zmm27, 1728(%0)\n\t"
                     "vmovdqu64 %%zmm28, 1792(%0)\n\t"
                     "vmovdqu64 %%zmm29, 1856(%0)\n\t"
                     "vmovdqu64 %%zmm30, 1920(%0)\n\t"
                     "vmovdqu64 %%zmm31, 1984(%0)\n\t"
                     "kmovq %%k0, 2048(%0)\n\t"
                     "kmovq %%k1, 2056(%0)\n\t"
                     "kmovq %%k2, 2064(%0)\n\t"
                     "kmovq %%k3, 2072(%0)\n\t"
                     "kmovq %%k4, 2080(%0)\n\t"
                     "kmovq %%k5, 2088(%0)\n\t"
                     "kmovq %%k6, 2096(%0)\n\t"
                     "kmovq %%k7, 2104(%0)"
                     :
                     : "r"(registers)
                     : "memory");
    return all_bytes(registers, 32 * 64 + 8 * 8, 0);
}

[[gnu::noinline, gnu::no_sanitize("address"), gnu::target("avx")]]
static bool registers_avx(void)
{
    __asm__ volatile("vmovdqu %%ymm0, 0(%0)\n\t"
                     "vmovdqu %%ymm1, 32(%0)\n\t"
                     "vmovdqu %%ymm2, 64(%0)\n\t"
                     "vmovdqu %%ymm3, 96(%0)\n\t"
                     "vmovdqu %%ymm4, 128(%0)\n\t"
                     "vmovdqu %%ymm5, 160(%0)\n\t"
                     "vmovdqu %%ymm6, 192(%0)\n\t"
                     "vmovdqu %%ymm7, 224(%0)\n\t"
                     "vmovdqu %%ymm8, 256(%0)\n\t"
                     "vmovdqu %%ymm9, 288(%0)\n\t"
                     "vmovdqu %%ymm10, 320(%0)\n\t"
                     "vmovdqu %%ymm11, 352(%0)\n\t"
                     "vmovdqu %%ymm12, 384(%0)\n\t"
                     "vmovdqu %%ymm13, 416(%0)\n\t"
                     "vmovdqu %%ymm14, 448(%0)\n\t"
                     "vmovdqu %%ymm15, 480(%0)"
                     :
                     : "r"(registers)
                     : "memory");
    return all_bytes(registers, 16 * 32, 0);
}

[[gnu::noinline, gnu::no_sanitize("address")]] static bool registers_sse(void)
{
    __asm__ volatile("movdqu %%xmm0, 0(%0)\n\t"
                     "movdqu %%xmm1, 16(%0)\n\t"
                     "movdqu %%xmm2, 32(%0)\n\t"
                     "movdqu %%xmm3, 48(%0)\n\t"
                     "movdqu %%xmm4, 64(%0)\n\t"
                     "movdqu %%xmm5, 80(%0)\n\t"
                     "movdqu %%xmm6, 96(%0)\n\t"
                     "movdqu %%xmm7, 112(%0)\n\t"
                     "movdqu %%xmm8, 128(%0)\n\t"
                     "movdqu %%xmm9, 144(%0)\n\t"
                     "movdqu %%xmm10, 160(%0)\n\t"
                     "movdqu %%xmm11, 176(%0)\n\t"
                     "movdqu %%xmm12, 192(%0)\n\t"
                     "movdqu %%xmm13, 208(%0)\n\t"
                     "movdqu %%xmm14, 224(%0)\n\t"
                     "movdqu %%xmm15, 240(%0)"
                     :
                     : "r"(registers)
                     : "memory");
    return all_bytes(registers, 16 * 16, 0);
}

#endif

bool check_registers(void)
{
#if defined(CPU_X86_64)
    // The branches use no vector register, so they come before the stores
    // without changing what is stored.
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        return registers_avx512();
    }
    if (__builtin_cpu_supports("avx")) {
        return registers_avx();
    }
    return registers_sse();
#else
    return true;
#endif
}
