// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CPU_H
#define CPU_H

#include <stddef.h>

// The architecture this build has optimized code for, if any. A build with
// CPU_GENERIC defined has none: it holds only the portable code, as a
// build for any other architecture does.
#if defined(__x86_64__) && !defined(CPU_GENERIC)
#define CPU_X86_64
#endif

// Instruction sets that optimized code paths are compiled for. Each such
// path has a portable equivalent that returns the same results, so the
// features in use change speed and nothing else.
enum cpu_feature : unsigned {
    // x86-64: AVX2 together with BMI1, BMI2 and POPCNT.
    CPU_AVX2 = 1u << 0,
    // x86-64: AVX-512 F, VL, BW and DQ, on a processor that has all of
    // CPU_AVX2 as well.
    CPU_AVX512 = 1u << 1,
    // x86-64: ADX together with BMI2, whose instructions multiply and add
    // numbers of many limbs along two carries at a time.
    CPU_ADX = 1u << 2,
};

// Returns the features in use: those that the processor and the operating
// system support, less any that cpu_limit() has removed.
unsigned cpu_features(void);

// Restricts the features in use to those given, as far as they are
// supported; zero selects the portable code wherever a feature decides.
// Safe to call at any time: every path computes the same results.
void cpu_limit(unsigned features);

// How many bytes of the stack cpu_wipe() clears, and how many
// cpu_wipe_shallow() does.
enum : size_t {
    CPU_WIPE_STACK = 65536,
    CPU_WIPE_SHALLOW = 4096,
};

// Clears what a computation on secrets leaves where the code that ran it
// cannot reach: the stack that the functions it called worked on, and the
// registers.
//
// The stack is cleared from the frame of the caller downwards,
// CPU_WIPE_STACK bytes deep, which the stack has to have room for. So a
// function calls this last, when the functions that did the work have
// returned, and it has not let the compiler make them part of itself: the
// variables of a function that was inlined into the caller lie in the
// frame of the caller and stay.
//
// Of the registers, those are cleared that compiled code moves data
// through and need not restore before it returns. On x86-64 these are the
// vector registers in their full width, the mask registers and nine of
// the general registers.
//
// On another architecture, and in a generic build, the registers are left
// as they are, and so may be a few bytes at the top of that stack: this
// needs code written for the architecture.
//
// CPU_WIPE_STACK is more than the code of this library uses when it is
// compiled with optimization; the tests measure that. Compiled without,
// the vector code of Keccak alone takes half a megabyte of stack, and
// most of that stays as it was. Such a build is for debugging.
void cpu_wipe(void);

// The same for work that is done often and on little stack, as the
// encryption of a packet is: the registers, and CPU_WIPE_SHALLOW bytes of
// the stack below the caller. A wipe takes the time of the bytes that it
// clears, and this one clears a sixteenth of what the other does.
//
// CPU_WIPE_SHALLOW is more than ChaCha20-Poly1305 uses when it is compiled
// with optimization, which the tests measure as well. AddressSanitizer
// makes its frames several times as large, and what lies deeper stays:
// that build, too, is for finding mistakes.
void cpu_wipe_shallow(void);

#endif
