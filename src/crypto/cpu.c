// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/cpu.h"

#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

// The value of cpu_features_in_use before the first detection.
enum : unsigned { CPU_UNDETECTED = ~0u };

static atomic_uint cpu_features_in_use = CPU_UNDETECTED;

static unsigned cpu_detect(void)
{
    unsigned features = 0;
#if defined(CPU_X86_64)
    // The compiler's run-time check reports a vector instruction set only
    // if the operating system preserves its registers across context
    // switches.
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi") &&
        __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("popcnt")) {
        features |= CPU_AVX2;
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
            __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq")) {
            features |= CPU_AVX512;
        }
    }
    if (__builtin_cpu_supports("adx") && __builtin_cpu_supports("bmi2")) {
        features |= CPU_ADX;
    }
#endif
    return features;
}

unsigned cpu_features(void)
{
    unsigned features = atomic_load_explicit(&cpu_features_in_use, memory_order_relaxed);
    if (features == CPU_UNDETECTED) {
        // A limit set by another thread in the meantime wins: the exchange
        // fails and leaves that limit in `features`.
        const unsigned detected = cpu_detect();
        if (atomic_compare_exchange_strong_explicit(&cpu_features_in_use, &features, detected,
                                                    memory_order_relaxed, memory_order_relaxed)) {
            features = detected;
        }
    }
    return features;
}

void cpu_limit(unsigned features)
{
    atomic_store_explicit(&cpu_features_in_use, cpu_detect() & features, memory_order_relaxed);
}

#if defined(CPU_X86_64)

// The vector and mask registers. How many vector registers there are, and
// how wide, depends on the processor, so there is a function for each
// kind. Which one runs goes by what the processor has and not by the
// features in use: the compiler and the C library move bytes through these
// registers whichever code this library runs.

// 32 registers of 512 bits and 8 mask registers. VZEROALL clears the first
// 16 in full.
[[gnu::target("avx512f")]] static void cpu_wipe_avx512(void)
{
    __asm__ volatile("vzeroall\n\t"
                     "vpxord %%zmm16, %%zmm16, %%zmm16\n\t"
                     "vpxord %%zmm17, %%zmm17, %%zmm17\n\t"
                     "vpxord %%zmm18, %%zmm18, %%zmm18\n\t"
                     "vpxord %%zmm19, %%zmm19, %%zmm19\n\t"
                     "vpxord %%zmm20, %%zmm20, %%zmm20\n\t"
                     "vpxord %%zmm21, %%zmm21, %%zmm21\n\t"
                     "vpxord %%zmm22, %%zmm22, %%zmm22\n\t"
                     "vpxord %%zmm23, %%zmm23, %%zmm23\n\t"
                     "vpxord %%zmm24, %%zmm24, %%zmm24\n\t"
                     "vpxord %%zmm25, %%zmm25, %%zmm25\n\t"
                     "vpxord %%zmm26, %%zmm26, %%zmm26\n\t"
                     "vpxord %%zmm27, %%zmm27, %%zmm27\n\t"
                     "vpxord %%zmm28, %%zmm28, %%zmm28\n\t"
                     "vpxord %%zmm29, %%zmm29, %%zmm29\n\t"
                     "vpxord %%zmm30, %%zmm30, %%zmm30\n\t"
                     "vpxord %%zmm31, %%zmm31, %%zmm31\n\t"
                     "kxorw %%k0, %%k0, %%k0\n\t"
                     "kxorw %%k1, %%k1, %%k1\n\t"
                     "kxorw %%k2, %%k2, %%k2\n\t"
                     "kxorw %%k3, %%k3, %%k3\n\t"
                     "kxorw %%k4, %%k4, %%k4\n\t"
                     "kxorw %%k5, %%k5, %%k5\n\t"
                     "kxorw %%k6, %%k6, %%k6\n\t"
                     "kxorw %%k7, %%k7, %%k7"
                     :
                     :
                     : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
                       "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16",
                       "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24",
                       "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30", "xmm31", "k0", "k1",
                       "k2", "k3", "k4", "k5", "k6", "k7");
}

// 16 registers of 256 bits.
[[gnu::target("avx")]] static void cpu_wipe_avx(void)
{
    __asm__ volatile("vzeroall"
                     :
                     :
                     : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
                       "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
}

// 16 registers of 128 bits.
static void cpu_wipe_sse(void)
{
    __asm__ volatile("pxor %%xmm0, %%xmm0\n\t"
                     "pxor %%xmm1, %%xmm1\n\t"
                     "pxor %%xmm2, %%xmm2\n\t"
                     "pxor %%xmm3, %%xmm3\n\t"
                     "pxor %%xmm4, %%xmm4\n\t"
                     "pxor %%xmm5, %%xmm5\n\t"
                     "pxor %%xmm6, %%xmm6\n\t"
                     "pxor %%xmm7, %%xmm7\n\t"
                     "pxor %%xmm8, %%xmm8\n\t"
                     "pxor %%xmm9, %%xmm9\n\t"
                     "pxor %%xmm10, %%xmm10\n\t"
                     "pxor %%xmm11, %%xmm11\n\t"
                     "pxor %%xmm12, %%xmm12\n\t"
                     "pxor %%xmm13, %%xmm13\n\t"
                     "pxor %%xmm14, %%xmm14\n\t"
                     "pxor %%xmm15, %%xmm15"
                     :
                     :
                     : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
                       "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
}

// Called by cpu_wipe() below, by this name.
[[gnu::used]] static void cpu_wipe_vectors(void) __asm__("cpu_wipe_vectors");

static void cpu_wipe_vectors(void)
{
    if (__builtin_cpu_supports("avx512f")) {
        cpu_wipe_avx512();
    } else if (__builtin_cpu_supports("avx")) {
        cpu_wipe_avx();
    } else {
        cpu_wipe_sse();
    }
}

// The two functions below are one piece of assembly: the registers, then 64
// bytes of the stack, `blocks` times over.
//
// In assembly, because only so is it certain what gets cleared and in which
// order. The compiler puts nothing between the return address of such a
// function and the stack that it clears, so that is all of the stack below
// the call. And the registers come first: whatever interrupts the rest, a
// signal for one, saves the registers on this very stack, below the part
// that has been cleared by then.
//
// The frame pointer is saved for the sake of the unwind information, which
// names it while the stack pointer moves. Then the vector registers; the
// general registers that a function need not preserve, but for the counter
// of the loop; and the stack, from the top down, so that a stack too small
// for this ends at its guard page and not beyond it.
//
// The zeros for the stack come from a vector register, which is clear by
// then, 16 bytes at a time: every processor has a store of that size, and
// it takes no longer than one of 8 bytes. The stack pointer goes down
// ahead of them, so what a signal saves in the meantime lies below the
// bytes that are being cleared, and is cleared in its turn.
#define CPU_WIPE(blocks)                                                                           \
    __asm__("pushq %rbp\n\t"                                                                       \
            ".cfi_def_cfa_offset 16\n\t"                                                           \
            ".cfi_offset %rbp, -16\n\t"                                                            \
            "movq %rsp, %rbp\n\t"                                                                  \
            ".cfi_def_cfa_register %rbp\n\t"                                                       \
            "call cpu_wipe_vectors\n\t"                                                            \
            "xorl %eax, %eax\n\t"                                                                  \
            "xorl %edx, %edx\n\t"                                                                  \
            "xorl %esi, %esi\n\t"                                                                  \
            "xorl %edi, %edi\n\t"                                                                  \
            "xorl %r8d, %r8d\n\t"                                                                  \
            "xorl %r9d, %r9d\n\t"                                                                  \
            "xorl %r10d, %r10d\n\t"                                                                \
            "xorl %r11d, %r11d\n\t"                                                                \
            "movl $" #blocks ", %ecx\n"                                                            \
            "1:\n\t"                                                                               \
            "subq $64, %rsp\n\t"                                                                   \
            "movups %xmm0, 48(%rsp)\n\t"                                                           \
            "movups %xmm0, 32(%rsp)\n\t"                                                           \
            "movups %xmm0, 16(%rsp)\n\t"                                                           \
            "movups %xmm0, (%rsp)\n\t"                                                             \
            "decl %ecx\n\t"                                                                        \
            "jnz 1b\n\t"                                                                           \
            "leave\n\t"                                                                            \
            ".cfi_def_cfa %rsp, 8\n\t"                                                             \
            "ret")

static_assert(CPU_WIPE_STACK == 64 * 1024);

[[gnu::naked]] void cpu_wipe(void)
{
    CPU_WIPE(1024);
}

static_assert(CPU_WIPE_SHALLOW == 64 * 64);

[[gnu::naked]] void cpu_wipe_shallow(void)
{
    CPU_WIPE(64);
}

#undef CPU_WIPE

#else

// The stack only, and of that not the few bytes that the compiler may
// leave unused between the return address of such a function and its
// array. Its own frame is the stack that it clears, so it must not become
// part of its caller.
[[gnu::noinline]] void cpu_wipe(void)
{
    uint8_t stack[CPU_WIPE_STACK];

    memset_explicit(stack, 0, sizeof stack);
}

[[gnu::noinline]] void cpu_wipe_shallow(void)
{
    uint8_t stack[CPU_WIPE_SHALLOW];

    memset_explicit(stack, 0, sizeof stack);
}

#endif
