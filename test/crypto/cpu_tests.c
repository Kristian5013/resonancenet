// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/cpu.h"

#include "test/check.h"
#include "test/suites.h"

#include <stdint.h>

enum : uint8_t { STACK_MARK = 0xff };

#if defined(CPU_X86_64)

// Where the stack pointer was when one of the two functions below called
// the function that it tests.
[[gnu::used]] static uintptr_t stack_pointer __asm__("test_cpu_stack_pointer");

// Calls `wipe` on a stack that holds marks twice as deep as `wipe` clears,
// with marks in the frame pointer as well, which `wipe` saves above what
// it clears. The call is made 1024 bytes further down the stack, deeper
// than anything that check_stack() runs there afterwards, before it reads
// the stack. In assembly, because only so is it known where the stack
// pointer is when the call is made.
//
// The marks are pushed 8 bytes at a time, `pushes` times: over the two
// values that the call and `wipe` push first, over the bytes that `wipe`
// clears, and over as many below them.
#define MARKED_AND_WIPED(pushes, wipe)                                                             \
    __asm__("pushq %rbp\n\t"                                                                       \
            "movq $-1, %rbp\n\t"                                                                   \
            "subq $1024, %rsp\n\t"                                                                 \
            "movl $" #pushes ", %ecx\n"                                                            \
            "1:\n\t"                                                                               \
            "pushq $-1\n\t"                                                                        \
            "decl %ecx\n\t"                                                                        \
            "jnz 1b\n\t"                                                                           \
            "addq $8*" #pushes ", %rsp\n\t"                                                        \
            "movq %rsp, test_cpu_stack_pointer(%rip)\n\t"                                          \
            "call " #wipe "\n\t"                                                                   \
            "addq $1024, %rsp\n\t"                                                                 \
            "popq %rbp\n\t"                                                                        \
            "ret")

static_assert(16 + 2 * CPU_WIPE_STACK == 8 * 16386);

[[gnu::naked]] static void stack_marked_and_wiped(void *)
{
    MARKED_AND_WIPED(16386, cpu_wipe);
}

static_assert(16 + 2 * CPU_WIPE_SHALLOW == 8 * 1026);

[[gnu::naked]] static void stack_marked_and_wiped_shallow(void *)
{
    MARKED_AND_WIPED(1026, cpu_wipe_shallow);
}

// A wipe clears the stack below its caller as deep as it says, `wiped`
// bytes: from the frame pointer that it saves next to its return address,
// so that nothing lies between, down to the last byte, and not one further.
static void test_wipe_stack(void (*marked_and_wiped)(void *), size_t wiped)
{
    const struct stack_use use = check_stack(marked_and_wiped, nullptr);
    // From the frame that check_stack() called from down to the lowest
    // mark, which has to be the lowest byte written.
    const size_t depth = (size_t)(use.frame - stack_pointer) + 16 + 2 * wiped;

    CHECK(use.len == depth);
    if (use.len != depth) {
        return;
    }
    const uint8_t *kept = use.bytes;
    const uint8_t *cleared = kept + wiped;
    const uint8_t *frame_pointer = cleared + wiped;

    CHECK(all_bytes(kept, wiped, STACK_MARK));
    CHECK(all_bytes(cleared, wiped, 0));
    CHECK(all_bytes(frame_pointer, 8, STACK_MARK));
}

#else

// As far above and below the stretch of stack that a wipe clears as the
// frames of the functions around it may shift it.
enum : size_t { STACK_SLACK = 256 };

// Marks every byte of the stack that either wipe is to clear, and as many
// below them.
[[gnu::noinline]] static void stack_mark(void)
{
    volatile uint8_t marks[2 * CPU_WIPE_STACK];

    for (size_t i = 0; i < sizeof marks; i++) {
        marks[i] = STACK_MARK;
    }
}

static void mark_and_wipe(void *argument)
{
    void (*const *wipe)(void) = argument;

    // The first call of a function in a shared library is resolved where
    // it is made, on the stack below the caller, which would leave bytes
    // there that this test takes for cleared or kept ones.
    (*wipe)();
    stack_mark();
    (*wipe)();
}

// A wipe clears the stack below its caller as deep as it says, `wiped`
// bytes, and no deeper. Where the compiler places its frame is known only
// roughly.
static void test_wipe_stack(void (*wipe)(void), size_t wiped)
{
    const struct stack_use use = check_stack(mark_and_wipe, &wipe);
    const uint8_t *end = use.bytes + use.len;

    CHECK(use.len >= 2 * CPU_WIPE_STACK);
    if (use.len < 2 * CPU_WIPE_STACK) {
        return;
    }
    // Counted down from the frame that check_stack() called from: cleared
    // bytes as deep as the wipe goes and marks from there to twice as
    // deep, less the slack at the top of either stretch.
    CHECK(all_bytes(end - wiped, wiped - STACK_SLACK, 0));
    CHECK(all_bytes(end - 2 * wiped, wiped - STACK_SLACK, STACK_MARK));
}

#endif

#if defined(CPU_X86_64)

// The value that the general registers are filled with before cpu_wipe()
// is to clear them. The vector and mask registers are filled with ones.
enum : uint64_t { GENERAL_FILL = 0x5a5a5a5a5a5a5a5a };

// The functions that fill vector registers have to return with every
// register filled in its full width. A function that the compiler knows to
// use the wide registers has their upper halves cleared before it returns,
// so these are not declared as such: the instructions are in them all the
// same, and they are called only where the processor has them.

static void registers_fill_avx512(void)
{
    __asm__ volatile("vpternlogd $0xff, %%zmm0, %%zmm0, %%zmm0\n\t"
                     "vpternlogd $0xff, %%zmm1, %%zmm1, %%zmm1\n\t"
                     "vpternlogd $0xff, %%zmm2, %%zmm2, %%zmm2\n\t"
                     "vpternlogd $0xff, %%zmm3, %%zmm3, %%zmm3\n\t"
                     "vpternlogd $0xff, %%zmm4, %%zmm4, %%zmm4\n\t"
                     "vpternlogd $0xff, %%zmm5, %%zmm5, %%zmm5\n\t"
                     "vpternlogd $0xff, %%zmm6, %%zmm6, %%zmm6\n\t"
                     "vpternlogd $0xff, %%zmm7, %%zmm7, %%zmm7\n\t"
                     "vpternlogd $0xff, %%zmm8, %%zmm8, %%zmm8\n\t"
                     "vpternlogd $0xff, %%zmm9, %%zmm9, %%zmm9\n\t"
                     "vpternlogd $0xff, %%zmm10, %%zmm10, %%zmm10\n\t"
                     "vpternlogd $0xff, %%zmm11, %%zmm11, %%zmm11\n\t"
                     "vpternlogd $0xff, %%zmm12, %%zmm12, %%zmm12\n\t"
                     "vpternlogd $0xff, %%zmm13, %%zmm13, %%zmm13\n\t"
                     "vpternlogd $0xff, %%zmm14, %%zmm14, %%zmm14\n\t"
                     "vpternlogd $0xff, %%zmm15, %%zmm15, %%zmm15\n\t"
                     "vpternlogd $0xff, %%zmm16, %%zmm16, %%zmm16\n\t"
                     "vpternlogd $0xff, %%zmm17, %%zmm17, %%zmm17\n\t"
                     "vpternlogd $0xff, %%zmm18, %%zmm18, %%zmm18\n\t"
                     "vpternlogd $0xff, %%zmm19, %%zmm19, %%zmm19\n\t"
                     "vpternlogd $0xff, %%zmm20, %%zmm20, %%zmm20\n\t"
                     "vpternlogd $0xff, %%zmm21, %%zmm21, %%zmm21\n\t"
                     "vpternlogd $0xff, %%zmm22, %%zmm22, %%zmm22\n\t"
                     "vpternlogd $0xff, %%zmm23, %%zmm23, %%zmm23\n\t"
                     "vpternlogd $0xff, %%zmm24, %%zmm24, %%zmm24\n\t"
                     "vpternlogd $0xff, %%zmm25, %%zmm25, %%zmm25\n\t"
                     "vpternlogd $0xff, %%zmm26, %%zmm26, %%zmm26\n\t"
                     "vpternlogd $0xff, %%zmm27, %%zmm27, %%zmm27\n\t"
                     "vpternlogd $0xff, %%zmm28, %%zmm28, %%zmm28\n\t"
                     "vpternlogd $0xff, %%zmm29, %%zmm29, %%zmm29\n\t"
                     "vpternlogd $0xff, %%zmm30, %%zmm30, %%zmm30\n\t"
                     "vpternlogd $0xff, %%zmm31, %%zmm31, %%zmm31\n\t"
                     "kxnorq %%k0, %%k0, %%k0\n\t"
                     "kxnorq %%k1, %%k1, %%k1\n\t"
                     "kxnorq %%k2, %%k2, %%k2\n\t"
                     "kxnorq %%k3, %%k3, %%k3\n\t"
                     "kxnorq %%k4, %%k4, %%k4\n\t"
                     "kxnorq %%k5, %%k5, %%k5\n\t"
                     "kxnorq %%k6, %%k6, %%k6\n\t"
                     "kxnorq %%k7, %%k7, %%k7"
                     :
                     :
                     : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
                       "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
}

// A comparison that is true of any two numbers gives ones in every bit.
static void registers_fill_avx(void)
{
    __asm__ volatile("vcmpps $15, %%ymm0, %%ymm0, %%ymm0\n\t"
                     "vcmpps $15, %%ymm1, %%ymm1, %%ymm1\n\t"
                     "vcmpps $15, %%ymm2, %%ymm2, %%ymm2\n\t"
                     "vcmpps $15, %%ymm3, %%ymm3, %%ymm3\n\t"
                     "vcmpps $15, %%ymm4, %%ymm4, %%ymm4\n\t"
                     "vcmpps $15, %%ymm5, %%ymm5, %%ymm5\n\t"
                     "vcmpps $15, %%ymm6, %%ymm6, %%ymm6\n\t"
                     "vcmpps $15, %%ymm7, %%ymm7, %%ymm7\n\t"
                     "vcmpps $15, %%ymm8, %%ymm8, %%ymm8\n\t"
                     "vcmpps $15, %%ymm9, %%ymm9, %%ymm9\n\t"
                     "vcmpps $15, %%ymm10, %%ymm10, %%ymm10\n\t"
                     "vcmpps $15, %%ymm11, %%ymm11, %%ymm11\n\t"
                     "vcmpps $15, %%ymm12, %%ymm12, %%ymm12\n\t"
                     "vcmpps $15, %%ymm13, %%ymm13, %%ymm13\n\t"
                     "vcmpps $15, %%ymm14, %%ymm14, %%ymm14\n\t"
                     "vcmpps $15, %%ymm15, %%ymm15, %%ymm15"
                     :
                     :
                     : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
                       "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
}

static void registers_fill_sse(void)
{
    __asm__ volatile("pcmpeqd %%xmm0, %%xmm0\n\t"
                     "pcmpeqd %%xmm1, %%xmm1\n\t"
                     "pcmpeqd %%xmm2, %%xmm2\n\t"
                     "pcmpeqd %%xmm3, %%xmm3\n\t"
                     "pcmpeqd %%xmm4, %%xmm4\n\t"
                     "pcmpeqd %%xmm5, %%xmm5\n\t"
                     "pcmpeqd %%xmm6, %%xmm6\n\t"
                     "pcmpeqd %%xmm7, %%xmm7\n\t"
                     "pcmpeqd %%xmm8, %%xmm8\n\t"
                     "pcmpeqd %%xmm9, %%xmm9\n\t"
                     "pcmpeqd %%xmm10, %%xmm10\n\t"
                     "pcmpeqd %%xmm11, %%xmm11\n\t"
                     "pcmpeqd %%xmm12, %%xmm12\n\t"
                     "pcmpeqd %%xmm13, %%xmm13\n\t"
                     "pcmpeqd %%xmm14, %%xmm14\n\t"
                     "pcmpeqd %%xmm15, %%xmm15"
                     :
                     :
                     : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
                       "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
}

// Called from the assembly below, by this name.
[[gnu::used]] static void registers_fill(void) __asm__("test_cpu_registers_fill");

static void registers_fill(void)
{
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        registers_fill_avx512();
    } else if (__builtin_cpu_supports("avx")) {
        registers_fill_avx();
    } else {
        registers_fill_sse();
    }
}

enum { GENERAL_REGISTERS = 9 };

// The general registers that cpu_wipe() clears, as the functions below
// found them.
[[gnu::used]] static uint64_t general[GENERAL_REGISTERS] __asm__("test_cpu_general");

// Fills every register that cpu_wipe() clears, calls the function given or
// none, and stores the general registers. This is in assembly because
// code from the compiler has uses of its own for these registers between
// one call and the next.
#define FILL_AND_STORE(call)                                                                       \
    "subq $8, %rsp\n\t"                                                                            \
    "call test_cpu_registers_fill\n\t"                                                             \
    "movabsq $0x5a5a5a5a5a5a5a5a, %rax\n\t"                                                        \
    "movq %rax, %rcx\n\t"                                                                          \
    "movq %rax, %rdx\n\t"                                                                          \
    "movq %rax, %rsi\n\t"                                                                          \
    "movq %rax, %rdi\n\t"                                                                          \
    "movq %rax, %r8\n\t"                                                                           \
    "movq %rax, %r9\n\t"                                                                           \
    "movq %rax, %r10\n\t"                                                                          \
    "movq %rax, %r11\n\t"                                                                          \
    call                                                                                           \
    "movq %rax, test_cpu_general+0(%rip)\n\t"                                                      \
    "movq %rcx, test_cpu_general+8(%rip)\n\t"                                                      \
    "movq %rdx, test_cpu_general+16(%rip)\n\t"                                                     \
    "movq %rsi, test_cpu_general+24(%rip)\n\t"                                                     \
    "movq %rdi, test_cpu_general+32(%rip)\n\t"                                                     \
    "movq %r8, test_cpu_general+40(%rip)\n\t"                                                      \
    "movq %r9, test_cpu_general+48(%rip)\n\t"                                                      \
    "movq %r10, test_cpu_general+56(%rip)\n\t"                                                     \
    "movq %r11, test_cpu_general+64(%rip)\n\t"                                                     \
    "addq $8, %rsp\n\t"                                                                            \
    "ret"

[[gnu::naked]] static void registers_filled(void)
{
    __asm__(FILL_AND_STORE(""));
}

[[gnu::naked]] static void registers_wiped(void)
{
    __asm__(FILL_AND_STORE("call cpu_wipe\n\t"));
}

[[gnu::naked]] static void registers_wiped_shallow(void)
{
    __asm__(FILL_AND_STORE("call cpu_wipe_shallow\n\t"));
}

// Both wipes clear the same registers.
static void test_wipe_registers(void (*filled_and_wiped)(void))
{
    // The checks see registers that are not clear.
    registers_filled();
    const bool filled = !check_registers();
    CHECK(filled);
    for (size_t i = 0; i < GENERAL_REGISTERS; i++) {
        CHECK(general[i] == GENERAL_FILL);
    }

    filled_and_wiped();
    const bool clear = check_registers();
    CHECK(clear);
    for (size_t i = 0; i < GENERAL_REGISTERS; i++) {
        CHECK(general[i] == 0);
    }
}

#endif

void test_cpu(void)
{
    const unsigned in_use = cpu_features();

    // A limit of everything leaves what the processor supports, and that
    // holds no feature this code does not know.
    cpu_limit(~0u);
    const unsigned supported = cpu_features();
    CHECK((supported & ~(unsigned)(CPU_AVX2 | CPU_AVX512 | CPU_ADX)) == 0);
    CHECK((in_use & ~supported) == 0);

#if defined(__x86_64__) && !defined(CPU_GENERIC)
    // A feature stands for several instruction sets and is reported exactly
    // where the compiler's own check finds all of them.
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi") &&
                      __builtin_cpu_supports("bmi2");
    const bool avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
                        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq");
    const bool adx = __builtin_cpu_supports("adx") && __builtin_cpu_supports("bmi2");
    CHECK(((supported & CPU_AVX2) != 0) == avx2);
    CHECK(((supported & CPU_AVX512) != 0) == (avx2 && avx512));
    CHECK(((supported & CPU_ADX) != 0) == adx);
#else
    // Another architecture or a generic build: there is only portable code.
    CHECK(supported == 0);
#endif

    cpu_limit(0);
    CHECK(cpu_features() == 0);

    // A limit removes features and never adds one.
    cpu_limit(supported);
    CHECK(cpu_features() == supported);
    cpu_limit(~supported);
    CHECK(cpu_features() == 0);

    cpu_limit(in_use);
    CHECK(cpu_features() == in_use);

#if defined(CPU_X86_64)
    test_wipe_stack(stack_marked_and_wiped, CPU_WIPE_STACK);
    test_wipe_stack(stack_marked_and_wiped_shallow, CPU_WIPE_SHALLOW);
    test_wipe_registers(registers_wiped);
    test_wipe_registers(registers_wiped_shallow);
#else
    test_wipe_stack(cpu_wipe, CPU_WIPE_STACK);
    test_wipe_stack(cpu_wipe_shallow, CPU_WIPE_SHALLOW);
#endif
}
