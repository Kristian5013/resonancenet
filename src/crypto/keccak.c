// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/keccak.h"

#include "crypto/bytes.h"
#include "crypto/cpu.h"

#include <assert.h>
#include <string.h>

#if defined(CPU_X86_64)
#include <immintrin.h>
#endif

// Every implementation of the module is in this file. The round of the
// permutation and the sponge around it are written once, as macros over
// the operations of a lane type. A back end defines those operations for
// its lanes and expands the macros into functions: 64-bit integers hold
// one state on any processor, 256-bit registers hold four states with
// AVX2, 512-bit registers eight with AVX-512. The public functions at the
// end pick a back end by the processor features in use.

// The bytes of a block: the 200 of the state less the capacity of the
// function.
enum : uint8_t {
    SHAKE128_RATE = 168,
    SHAKE256_RATE = 136,
    SHA3_256_RATE = 136,
    SHA3_512_RATE = 72,
};

// The domain separation bits of each family, least significant first,
// with the first bit of the padding after them (FIPS 202, section 6, and
// for cSHAKE SP 800-185, section 3.3).
enum : uint8_t {
    SHAKE_SUFFIX = 0x1f,
    SHA3_SUFFIX = 0x06,
    CSHAKE_SUFFIX = 0x04,
};

// What iota adds to the first lane in each round (FIPS 202, section 3.2.5).
static const uint64_t keccak_round_constants[24] = {
    UINT64_C(0x0000000000000001), UINT64_C(0x0000000000008082), UINT64_C(0x800000000000808a),
    UINT64_C(0x8000000080008000), UINT64_C(0x000000000000808b), UINT64_C(0x0000000080000001),
    UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008009), UINT64_C(0x000000000000008a),
    UINT64_C(0x0000000000000088), UINT64_C(0x0000000080008009), UINT64_C(0x000000008000000a),
    UINT64_C(0x000000008000808b), UINT64_C(0x800000000000008b), UINT64_C(0x8000000000008089),
    UINT64_C(0x8000000000008003), UINT64_C(0x8000000000008002), UINT64_C(0x8000000000000080),
    UINT64_C(0x000000000000800a), UINT64_C(0x800000008000000a), UINT64_C(0x8000000080008081),
    UINT64_C(0x8000000000008080), UINT64_C(0x0000000080000001), UINT64_C(0x8000000080008008),
};

// The round (FIPS 202, section 3.3).
//
// The state is 25 lanes of 64 bits. Lane (x, y) of the standard is lane
// x + 5y of a state in memory and is held here in a variable named by its
// row and column, a<y><x>. A round reads the lanes prefixed `a` and writes
// those prefixed `e`, and successive rounds swap the two sets, so no lane
// is ever copied.
//
// The five steps of a round are merged. Theta comes first as the column
// parities c and the offsets d they give. Then, one output row at a time:
// the five lanes that rho and pi move into the row are offset and rotated
// into b, chi combines them, and iota adds the round constant to the first
// lane of the first row.
//
// A back end names its lane type LANE and defines these operations on it:
//
//   SET1(value)            a lane with the 64-bit value in every state
//   XOR(a, b)              a ^ b
//   XOR5(a, b, c, d, e)    a ^ b ^ c ^ d ^ e
//   ROL(a, n)              a rotated left by the constant n, 0 < n < 64
//   THETA(p, n)            the offset of a column, from the parities p and
//                          n of the columns before and after it
//   ADD(a, p, d)           lane a with the offset d of its column applied
//   ROW(y, e0, ..., e4)    chi of row y: the lanes b0..b4 into e0..e4
//
// THETA and ADD together compute a ^ p ^ ROL(n, 1). The offset is either
// that whole sum of parities, which ADD then XORs in, or only the rotated
// half where one instruction can XOR three lanes.

#define KECCAK_F1600_ROUND(a, e, r)                                                                \
    do {                                                                                           \
        c0 = XOR5(a##00, a##10, a##20, a##30, a##40);                                              \
        c1 = XOR5(a##01, a##11, a##21, a##31, a##41);                                              \
        c2 = XOR5(a##02, a##12, a##22, a##32, a##42);                                              \
        c3 = XOR5(a##03, a##13, a##23, a##33, a##43);                                              \
        c4 = XOR5(a##04, a##14, a##24, a##34, a##44);                                              \
        d0 = THETA(c4, c1);                                                                        \
        d1 = THETA(c0, c2);                                                                        \
        d2 = THETA(c1, c3);                                                                        \
        d3 = THETA(c2, c4);                                                                        \
        d4 = THETA(c3, c0);                                                                        \
                                                                                                   \
        b0 = ADD(a##00, c4, d0);                                                                   \
        b1 = ROL(ADD(a##11, c0, d1), 44);                                                          \
        b2 = ROL(ADD(a##22, c1, d2), 43);                                                          \
        b3 = ROL(ADD(a##33, c2, d3), 21);                                                          \
        b4 = ROL(ADD(a##44, c3, d4), 14);                                                          \
        ROW(0, e##00, e##01, e##02, e##03, e##04);                                                 \
        e##00 = XOR(e##00, SET1(keccak_round_constants[r]));                                       \
                                                                                                   \
        b0 = ROL(ADD(a##03, c2, d3), 28);                                                          \
        b1 = ROL(ADD(a##14, c3, d4), 20);                                                          \
        b2 = ROL(ADD(a##20, c4, d0), 3);                                                           \
        b3 = ROL(ADD(a##31, c0, d1), 45);                                                          \
        b4 = ROL(ADD(a##42, c1, d2), 61);                                                          \
        ROW(1, e##10, e##11, e##12, e##13, e##14);                                                 \
                                                                                                   \
        b0 = ROL(ADD(a##01, c0, d1), 1);                                                           \
        b1 = ROL(ADD(a##12, c1, d2), 6);                                                           \
        b2 = ROL(ADD(a##23, c2, d3), 25);                                                          \
        b3 = ROL(ADD(a##34, c3, d4), 8);                                                           \
        b4 = ROL(ADD(a##40, c4, d0), 18);                                                          \
        ROW(2, e##20, e##21, e##22, e##23, e##24);                                                 \
                                                                                                   \
        b0 = ROL(ADD(a##04, c3, d4), 27);                                                          \
        b1 = ROL(ADD(a##10, c4, d0), 36);                                                          \
        b2 = ROL(ADD(a##21, c0, d1), 10);                                                          \
        b3 = ROL(ADD(a##32, c1, d2), 15);                                                          \
        b4 = ROL(ADD(a##43, c2, d3), 56);                                                          \
        ROW(3, e##30, e##31, e##32, e##33, e##34);                                                 \
                                                                                                   \
        b0 = ROL(ADD(a##02, c1, d2), 62);                                                          \
        b1 = ROL(ADD(a##13, c2, d3), 55);                                                          \
        b2 = ROL(ADD(a##24, c3, d4), 39);                                                          \
        b3 = ROL(ADD(a##30, c4, d0), 41);                                                          \
        b4 = ROL(ADD(a##41, c0, d1), 2);                                                           \
        ROW(4, e##40, e##41, e##42, e##43, e##44);                                                 \
    } while (0)

// The 24 rounds. The count is even, so the result is back in the `a` lanes.
#define KECCAK_F1600_ROUNDS()                                                                      \
    do {                                                                                           \
        KECCAK_F1600_ROUND(a, e, 0);                                                               \
        KECCAK_F1600_ROUND(e, a, 1);                                                               \
        KECCAK_F1600_ROUND(a, e, 2);                                                               \
        KECCAK_F1600_ROUND(e, a, 3);                                                               \
        KECCAK_F1600_ROUND(a, e, 4);                                                               \
        KECCAK_F1600_ROUND(e, a, 5);                                                               \
        KECCAK_F1600_ROUND(a, e, 6);                                                               \
        KECCAK_F1600_ROUND(e, a, 7);                                                               \
        KECCAK_F1600_ROUND(a, e, 8);                                                               \
        KECCAK_F1600_ROUND(e, a, 9);                                                               \
        KECCAK_F1600_ROUND(a, e, 10);                                                              \
        KECCAK_F1600_ROUND(e, a, 11);                                                              \
        KECCAK_F1600_ROUND(a, e, 12);                                                              \
        KECCAK_F1600_ROUND(e, a, 13);                                                              \
        KECCAK_F1600_ROUND(a, e, 14);                                                              \
        KECCAK_F1600_ROUND(e, a, 15);                                                              \
        KECCAK_F1600_ROUND(a, e, 16);                                                              \
        KECCAK_F1600_ROUND(e, a, 17);                                                              \
        KECCAK_F1600_ROUND(a, e, 18);                                                              \
        KECCAK_F1600_ROUND(e, a, 19);                                                              \
        KECCAK_F1600_ROUND(a, e, 20);                                                              \
        KECCAK_F1600_ROUND(e, a, 21);                                                              \
        KECCAK_F1600_ROUND(a, e, 22);                                                              \
        KECCAK_F1600_ROUND(e, a, 23);                                                              \
    } while (0)

// Chi where the lane type has an and-not, as CHI(a, b, c) = a ^ (~b & c).
#define KECCAK_F1600_ROW(e0, e1, e2, e3, e4)                                                       \
    e0 = CHI(b0, b1, b2);                                                                          \
    e1 = CHI(b1, b2, b3);                                                                          \
    e2 = CHI(b2, b3, b4);                                                                          \
    e3 = CHI(b3, b4, b0);                                                                          \
    e4 = CHI(b4, b0, b1)

// Declares the variables a round works on.
#define KECCAK_F1600_LANES()                                                                       \
    LANE a00, a01, a02, a03, a04, a10, a11, a12, a13, a14, a20, a21, a22, a23, a24, a30, a31,      \
        a32, a33, a34, a40, a41, a42, a43, a44;                                                    \
    LANE e00, e01, e02, e03, e04, e10, e11, e12, e13, e14, e20, e21, e22, e23, e24, e30, e31,      \
        e32, e33, e34, e40, e41, e42, e43, e44;                                                    \
    LANE b0, b1, b2, b3, b4, c0, c1, c2, c3, c4, d0, d1, d2, d3, d4;                               \
    [[maybe_unused]] LANE t

// The sponge, with the state kept in the variables of the round for a
// whole call: lanes go from the inputs into registers, through the rounds
// and out to the outputs, and the state is never stored in between.
//
// For that a back end defines how lanes cross between registers and the
// memory of its inputs and outputs, one lane of every state at a time:
//
//   IN1(x, at)             XORs the lane at byte `at` of the inputs into x
//   IN2(x, y, at)          the same for the two lanes there, into x and y
//   LAST(at, n)            the lane that ends the inputs: their last n
//                          bytes, fewer than eight, read at `at`, with the
//                          suffix after them
//   OUT1(x, at, n)         writes the first n bytes, at most eight, of
//                          lane x at byte `at` of the outputs
//   OUT2(x, y, at)         writes lanes x and y there
//   FLIP(lane)             the lane as the rounds hold it, or back; see
//                          lane complementing below

// Lanes go in and out two at a time because a pair is what the wide back
// ends move with one shuffle per lane. The lanes of a state in the order
// of memory, as the pairs the lists below use:
//
//   (a00, a01) (a02, a03) (a04, a10) (a11, a12) (a13, a14) (a20, a21)
//   (a22, a23) (a24, a30) (a31, a32) (a33, a34) (a40, a41)
//
// which is as far as the widest rate, 21 lanes, reaches.

// Starts from the state of all zeros.
#define KECCAK_F1600_ZERO()                                                                        \
    do {                                                                                           \
        a00 = a03 = a04 = a10 = a11 = a12 = a14 = a20 = a21 = a23 = a24 = a30 = a31 = a33 =        \
            a34 = a41 = a42 = a43 = a44 = SET1(UINT64_C(0));                                       \
        a01 = a02 = a13 = a22 = a32 = a40 = FLIP(SET1(UINT64_C(0)));                               \
    } while (0)

// One pair of a block being absorbed. The pair that holds lane `whole` is
// where the switch below enters; every pair before it is whole.
#define KECCAK_F1600_ABSORB2(whole, last, i, x, y)                                                 \
    if ((whole) >= (i) + 2) {                                                                      \
        IN2(x, y, pos + 8 * (i));                                                                  \
    } else if ((whole) > (i)) {                                                                    \
        IN1(x, pos + 8 * (i));                                                                     \
        y = XOR(y, last);                                                                          \
    } else {                                                                                       \
        x = XOR(x, last);                                                                          \
    }

// XORs a block into the state: its first `whole` lanes are read from the
// inputs at `pos`, and `last` goes into the lane after them.
#define KECCAK_F1600_ABSORB(whole, last)                                                           \
    do {                                                                                           \
        switch ((whole) / 2) {                                                                     \
        case 10:                                                                                   \
            KECCAK_F1600_ABSORB2(whole, last, 20, a40, a41)                                        \
            [[fallthrough]];                                                                       \
        case 9:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 18, a33, a34)                                        \
            [[fallthrough]];                                                                       \
        case 8:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 16, a31, a32)                                        \
            [[fallthrough]];                                                                       \
        case 7:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 14, a24, a30)                                        \
            [[fallthrough]];                                                                       \
        case 6:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 12, a22, a23)                                        \
            [[fallthrough]];                                                                       \
        case 5:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 10, a20, a21)                                        \
            [[fallthrough]];                                                                       \
        case 4:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 8, a13, a14)                                         \
            [[fallthrough]];                                                                       \
        case 3:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 6, a11, a12)                                         \
            [[fallthrough]];                                                                       \
        case 2:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 4, a04, a10)                                         \
            [[fallthrough]];                                                                       \
        case 1:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 2, a02, a03)                                         \
            [[fallthrough]];                                                                       \
        case 0:                                                                                    \
            KECCAK_F1600_ABSORB2(whole, last, 0, a00, a01)                                         \
        }                                                                                          \
    } while (0)

// Sets the last bit of the padding: the top bit of the last lane of a
// block, for the three rates in use.
#define KECCAK_F1600_FINAL(lanes)                                                                  \
    do {                                                                                           \
        const LANE top = SET1(UINT64_C(1) << 63);                                                  \
                                                                                                   \
        if ((lanes) == 21) {                                                                       \
            a40 = XOR(a40, top);                                                                   \
        } else if ((lanes) == 17) {                                                                \
            a31 = XOR(a31, top);                                                                   \
        } else {                                                                                   \
            a13 = XOR(a13, top);                                                                   \
        }                                                                                          \
    } while (0)

// One pair of a block being squeezed. The pair that holds the last lane
// wanted is where the switch below enters; every pair before it is whole.
#define KECCAK_F1600_EXTRACT2(whole, i, x, y)                                                      \
    if ((whole) >= (i) + 2) {                                                                      \
        OUT2(x, y, done + 8 * (i));                                                                \
    } else {                                                                                       \
        OUT1(x, done + 8 * (i), 8);                                                                \
    }

// Writes the first `whole` lanes of the state to the outputs at `done`.
#define KECCAK_F1600_EXTRACT(whole)                                                                \
    do {                                                                                           \
        switch (((whole) + 1) / 2) {                                                               \
        case 11:                                                                                   \
            KECCAK_F1600_EXTRACT2(whole, 20, FLIP(a40), a41)                                       \
            [[fallthrough]];                                                                       \
        case 10:                                                                                   \
            KECCAK_F1600_EXTRACT2(whole, 18, a33, a34)                                             \
            [[fallthrough]];                                                                       \
        case 9:                                                                                    \
            KECCAK_F1600_EXTRACT2(whole, 16, a31, FLIP(a32))                                       \
            [[fallthrough]];                                                                       \
        case 8:                                                                                    \
            KECCAK_F1600_EXTRACT2(whole, 14, a24, a30)                                             \
            [[fallthrough]];                                                                       \
        case 7:                                                                                    \
            KECCAK_F1600_EXTRACT2(whole, 12, FLIP(a22), a23)                                       \
            [[fallthrough]];                                                                       \
        case 6:                                                                                    \
            KECCAK_F1600_EXTRACT2(whole, 10, a20, a21)                                             \
            [[fallthrough]];                                                                       \
        case 5:                                                                                    \
            KECCAK_F1600_EXTRACT2(whole, 8, FLIP(a13), a14)                                        \
            [[fallthrough]];                                                                       \
        case 4:                                                                                    \
            KECCAK_F1600_EXTRACT2(whole, 6, a11, a12)                                              \
            [[fallthrough]];                                                                       \
        case 3:                                                                                    \
            KECCAK_F1600_EXTRACT2(whole, 4, a04, a10)                                              \
            [[fallthrough]];                                                                       \
        case 2:                                                                                    \
            KECCAK_F1600_EXTRACT2(whole, 2, FLIP(a02), a03)                                        \
            [[fallthrough]];                                                                       \
        case 1:                                                                                    \
            KECCAK_F1600_EXTRACT2(whole, 0, a00, FLIP(a01))                                        \
            [[fallthrough]];                                                                       \
        case 0:                                                                                    \
            break;                                                                                 \
        }                                                                                          \
    } while (0)

// Writes the first n bytes, fewer than eight, of lane `index` of the state
// as the last bytes of the outputs. A call does this once at most, so the
// lane is found in a copy of the state rather than through a third list.
#define KECCAK_F1600_TAIL(index, n)                                                                \
    do {                                                                                           \
        const LANE ordered[21] = {a00, FLIP(a01), FLIP(a02), a03, a04, a10, a11,                   \
                                  a12, FLIP(a13), a14, a20, a21, FLIP(a22), a23,                   \
                                  a24, a30, a31, FLIP(a32), a33, a34, FLIP(a40)};                  \
                                                                                                   \
        OUT1(ordered[index], out_len - (n), n);                                                    \
    } while (0)

// The body of a function that hashes in one call. It takes out, out_len,
// in, in_len, rate and suffix, where in and out are as many inputs and
// outputs as the lanes of the back end hold states.
//
// Each pass of the outer loop absorbs a block: a whole one, or the one that
// the inputs end in, which is completed by the padding. Each pass of the
// inner loop is one permutation. After the last block has gone in, the
// inner loop keeps going and squeezes the whole lanes of a block after
// every permutation, until the outputs are full but for the bytes of a
// lane they may end inside.
#define KECCAK_SPONGE()                                                                            \
    const size_t lanes = rate / 8;                                                                 \
    size_t blocks = in_len / rate;                                                                 \
    size_t pos = 0;                                                                                \
    size_t done = 0;                                                                               \
    bool absorbing = true;                                                                         \
    KECCAK_F1600_LANES();                                                                          \
                                                                                                   \
    KECCAK_F1600_ZERO();                                                                           \
    do {                                                                                           \
        size_t whole = lanes;                                                                      \
        LANE last = SET1(UINT64_C(0));                                                             \
                                                                                                   \
        if (blocks == 0) {                                                                         \
            whole = (in_len - pos) / 8;                                                            \
            last = LAST(pos + 8 * whole, (in_len - pos) % 8);                                      \
            KECCAK_F1600_FINAL(lanes);                                                             \
            absorbing = false;                                                                     \
        } else {                                                                                   \
            blocks--;                                                                              \
        }                                                                                          \
        KECCAK_F1600_ABSORB(whole, last);                                                          \
        pos += rate;                                                                               \
        do {                                                                                       \
            KECCAK_F1600_ROUNDS();                                                                 \
            if (absorbing) {                                                                       \
                break;                                                                             \
            }                                                                                      \
            const size_t n = out_len - done < rate ? out_len - done : rate;                        \
                                                                                                   \
            KECCAK_F1600_EXTRACT(n / 8);                                                           \
            done += n;                                                                             \
        } while (done != out_len);                                                                 \
    } while (absorbing);                                                                           \
    if (out_len % 8 != 0) {                                                                        \
        KECCAK_F1600_TAIL(out_len % rate / 8, out_len % 8);                                        \
    }

// The body of a function that works on a state in memory, which is what
// a sponge kept between calls needs. It takes state, whole, in and blocks,
// and applies the permutation `blocks` times, at least once, each time
// after XORing the next `whole` lanes of `in` into the state. With no
// lanes it is the permutation alone.
#define KECCAK_PERMUTE()                                                                           \
    size_t pos = 0;                                                                                \
    KECCAK_F1600_LANES();                                                                          \
                                                                                                   \
    a00 = state[0], a01 = FLIP(state[1]), a02 = FLIP(state[2]), a03 = state[3];                    \
    a04 = state[4], a10 = state[5], a11 = state[6], a12 = state[7];                                \
    a13 = FLIP(state[8]), a14 = state[9], a20 = state[10], a21 = state[11];                        \
    a22 = FLIP(state[12]), a23 = state[13], a24 = state[14], a30 = state[15];                      \
    a31 = state[16], a32 = FLIP(state[17]), a33 = state[18], a34 = state[19];                      \
    a40 = FLIP(state[20]), a41 = state[21], a42 = state[22], a43 = state[23];                      \
    a44 = state[24];                                                                               \
    do {                                                                                           \
        if (whole != 0) {                                                                          \
            KECCAK_F1600_ABSORB(whole, SET1(UINT64_C(0)));                                         \
            pos += 8 * whole;                                                                      \
        }                                                                                          \
        KECCAK_F1600_ROUNDS();                                                                     \
    } while (--blocks != 0);                                                                       \
    state[0] = a00, state[1] = FLIP(a01), state[2] = FLIP(a02), state[3] = a03;                    \
    state[4] = a04, state[5] = a10, state[6] = a11, state[7] = a12;                                \
    state[8] = FLIP(a13), state[9] = a14, state[10] = a20, state[11] = a21;                        \
    state[12] = FLIP(a22), state[13] = a23, state[14] = a24, state[15] = a30;                      \
    state[16] = a31, state[17] = FLIP(a32), state[18] = a33, state[19] = a34;                      \
    state[20] = FLIP(a40), state[21] = a41, state[22] = a42, state[23] = a43;                      \
    state[24] = a44

// The lane that ends an input: its last n bytes, fewer than eight, read at
// `at`, with the suffix after them.
static inline uint64_t keccak_last_lane(const uint8_t *in, size_t at, size_t n, uint8_t suffix)
{
    uint64_t lane = (uint64_t)suffix << (8 * n);

    for (size_t i = 0; i < n; i++) {
        lane |= (uint64_t)in[at + i] << (8 * i);
    }
    return lane;
}

// One state in 64-bit integers.

// Writes the first n bytes, at most eight, of a lane. Where the length is
// a constant only the store of that length is left.
[[gnu::always_inline]] static inline void keccak_store1(uint8_t *out, uint64_t lane, size_t n)
{
    uint8_t bytes[8];

    store64_le(bytes, lane);
    memcpy(out, bytes, n);
}

#define LANE uint64_t
#define SET1(value) (value)
#define XOR(a, b) ((a) ^ (b))
#define XOR5(a, b, c, d, e) ((((a) ^ (b)) ^ ((c) ^ (d))) ^ (e))
#define ROL(a, n) ((a) << (n) | (a) >> (64 - (n)))
#define THETA(p, n) ((p) ^ ROL(n, 1))
#define ADD(a, p, d) ((a) ^ (d))
#define IN1(x, at) x ^= load64_le(in + (at))
#define IN2(x, y, at)                                                                              \
    do {                                                                                           \
        IN1(x, at);                                                                                \
        IN1(y, (at) + 8);                                                                          \
    } while (0)
#define LAST(at, n) keccak_last_lane(in, at, n, suffix)
#define OUT1(x, at, n) keccak_store1(out + (at), x, n)
#define OUT2(x, y, at)                                                                             \
    do {                                                                                           \
        OUT1(x, at, 8);                                                                            \
        OUT1(y, (at) + 8, 8);                                                                      \
    } while (0)

#if defined(CPU_X86_64)

// Lane complementing. x86-64 had no and-not instruction before BMI, so
// chi as written costs a NOT for each of its 25 lanes. The transform
// (Keccak implementation overview, section 2.2) keeps lanes 1, 2, 8, 12,
// 17 and 20 complemented from one round to the next, which lets De
// Morgan's laws trade the and-nots of a row for ANDs and ORs around a
// single NOT. FLIP complements those six lanes where a state enters or
// leaves the registers; XORing data into a complemented lane needs
// nothing.

#define FLIP(lane) (~(lane))
#define ROW(y, e0, e1, e2, e3, e4) ROW##y(e0, e1, e2, e3, e4)
#define ROW0(e0, e1, e2, e3, e4)                                                                   \
    e0 = b0 ^ (b1 | b2);                                                                           \
    e1 = b1 ^ (~b2 | b3);                                                                          \
    e2 = b2 ^ (b3 & b4);                                                                           \
    e3 = b3 ^ (b4 | b0);                                                                           \
    e4 = b4 ^ (b0 & b1)
#define ROW1(e0, e1, e2, e3, e4)                                                                   \
    e0 = b0 ^ (b1 | b2);                                                                           \
    e1 = b1 ^ (b2 & b3);                                                                           \
    e2 = b2 ^ (b3 | ~b4);                                                                          \
    e3 = b3 ^ (b4 | b0);                                                                           \
    e4 = b4 ^ (b0 & b1)
#define ROW2(e0, e1, e2, e3, e4)                                                                   \
    t = ~b3;                                                                                       \
    e0 = b0 ^ (b1 | b2);                                                                           \
    e1 = b1 ^ (b2 & b3);                                                                           \
    e2 = b2 ^ (t & b4);                                                                            \
    e3 = t ^ (b4 | b0);                                                                            \
    e4 = b4 ^ (b0 & b1)
#define ROW3(e0, e1, e2, e3, e4)                                                                   \
    t = ~b3;                                                                                       \
    e0 = b0 ^ (b1 & b2);                                                                           \
    e1 = b1 ^ (b2 | b3);                                                                           \
    e2 = b2 ^ (t | b4);                                                                            \
    e3 = t ^ (b4 & b0);                                                                            \
    e4 = b4 ^ (b0 | b1)
#define ROW4(e0, e1, e2, e3, e4)                                                                   \
    t = ~b1;                                                                                       \
    e0 = b0 ^ (t & b2);                                                                            \
    e1 = t ^ (b2 | b3);                                                                            \
    e2 = b2 ^ (b3 & b4);                                                                           \
    e3 = b3 ^ (b4 | b0);                                                                           \
    e4 = b4 ^ (b0 & b1)

static void keccak_permute_x86_64(uint64_t state[static 25], size_t whole, const uint8_t *in,
                                  size_t blocks)
{
    KECCAK_PERMUTE();
}

static void keccak_hash_x86_64(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len,
                               size_t rate, uint8_t suffix)
{
    KECCAK_SPONGE();
}

#undef FLIP
#undef ROW
#undef ROW0
#undef ROW1
#undef ROW2
#undef ROW3
#undef ROW4

// The code below is compiled for BMI, whose and-not and three-operand
// rotate make it half as fast again as the same code without them.
#define KECCAK_ANDN [[gnu::target("bmi,bmi2")]]

#else

#define KECCAK_ANDN

#endif

// Every back end from here on has an and-not, so it holds the lanes as
// they are and takes chi as written.
#define FLIP(lane) (lane)
#define ROW(y, e0, e1, e2, e3, e4) KECCAK_F1600_ROW(e0, e1, e2, e3, e4)

#define CHI(a, b, c) ((a) ^ (~(b) & (c)))

KECCAK_ANDN static void keccak_permute_andn(uint64_t state[static 25], size_t whole,
                                            const uint8_t *in, size_t blocks)
{
    KECCAK_PERMUTE();
}

KECCAK_ANDN static void keccak_hash_andn(uint8_t *out, size_t out_len, const uint8_t *in,
                                         size_t in_len, size_t rate, uint8_t suffix)
{
    KECCAK_SPONGE();
}

#undef LANE
#undef SET1
#undef XOR
#undef XOR5
#undef ROL
#undef THETA
#undef ADD
#undef CHI
#undef IN1
#undef IN2
#undef LAST
#undef OUT1
#undef OUT2
#undef KECCAK_ANDN

#if defined(CPU_X86_64)

// Four states in 256-bit registers, each register one lane of all four.

#define KECCAK_AVX2 [[gnu::always_inline, gnu::target("avx2,bmi,bmi2")]] static inline

// AVX2 has no 64-bit rotation. A rotation by whole bytes is one byte
// shuffle; any other takes two shifts and an OR.
KECCAK_AVX2 __m256i keccak_rol_avx2(__m256i lane, int n)
{
    if (n == 8) {
        return _mm256_shuffle_epi8(
            lane, _mm256_set_epi64x(0x0e0d0c0b0a09080f, 0x0605040302010007, 0x0e0d0c0b0a09080f,
                                    0x0605040302010007));
    }
    if (n == 56) {
        return _mm256_shuffle_epi8(
            lane, _mm256_set_epi64x(0x080f0e0d0c0b0a09, 0x0007060504030201, 0x080f0e0d0c0b0a09,
                                    0x0007060504030201));
    }
    return _mm256_or_si256(_mm256_slli_epi64(lane, n), _mm256_srli_epi64(lane, 64 - n));
}

// Two lanes of two inputs: 16 bytes at `lower` and 16 at `upper`, each in
// its half of the result. Unpacking two such registers, of inputs 0 and 2
// and of inputs 1 and 3, gives the two lanes of all four.
KECCAK_AVX2 __m256i keccak_load2_avx2(const uint8_t *lower, const uint8_t *upper)
{
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)lower)),
                                   _mm_loadu_si128((const __m128i *)upper), 1);
}

KECCAK_AVX2 __m256i keccak_load1_avx2(const uint8_t *const in[static 4], size_t at)
{
    return _mm256_set_epi64x((long long)load64_le(in[3] + at), (long long)load64_le(in[2] + at),
                             (long long)load64_le(in[1] + at), (long long)load64_le(in[0] + at));
}

KECCAK_AVX2 __m256i keccak_last_avx2(const uint8_t *const in[static 4], size_t at, size_t n,
                                     uint8_t suffix)
{
    return _mm256_set_epi64x((long long)keccak_last_lane(in[3], at, n, suffix),
                             (long long)keccak_last_lane(in[2], at, n, suffix),
                             (long long)keccak_last_lane(in[1], at, n, suffix),
                             (long long)keccak_last_lane(in[0], at, n, suffix));
}

// Writes the first n bytes, at most eight, of lane x of each state at byte
// `at` of its output.
KECCAK_AVX2 void keccak_store1_avx2(uint8_t *const out[static 4], size_t at, __m256i x, size_t n)
{
    uint8_t lanes[32];

    _mm256_storeu_si256((__m256i *)lanes, x);
    for (size_t j = 0; j < 4; j++) {
        memcpy(out[j] + at, lanes + 8 * j, n);
    }
}

// Writes lanes x and y of each state at byte `at` of its output.
KECCAK_AVX2 void keccak_store2_avx2(uint8_t *const out[static 4], size_t at, __m256i x, __m256i y)
{
    // The two lanes of outputs 0 and 2, and of outputs 1 and 3.
    const __m256i even = _mm256_unpacklo_epi64(x, y);
    const __m256i odd = _mm256_unpackhi_epi64(x, y);

    _mm_storeu_si128((__m128i *)(out[0] + at), _mm256_castsi256_si128(even));
    _mm_storeu_si128((__m128i *)(out[1] + at), _mm256_castsi256_si128(odd));
    _mm_storeu_si128((__m128i *)(out[2] + at), _mm256_extracti128_si256(even, 1));
    _mm_storeu_si128((__m128i *)(out[3] + at), _mm256_extracti128_si256(odd, 1));
}

#define LANE __m256i
#define SET1(value) _mm256_set1_epi64x((long long)(value))
#define XOR(a, b) _mm256_xor_si256(a, b)
#define XOR5(a, b, c, d, e) XOR(XOR(XOR(a, b), XOR(c, d)), e)
#define ROL(a, n) keccak_rol_avx2(a, n)
#define THETA(p, n) XOR(p, ROL(n, 1))
#define ADD(a, p, d) XOR(a, d)
#define CHI(a, b, c) XOR(a, _mm256_andnot_si256(b, c))
#define IN1(x, at) x = XOR(x, keccak_load1_avx2(in, at))
#define IN2(x, y, at)                                                                              \
    do {                                                                                           \
        const __m256i even = keccak_load2_avx2(in[0] + (at), in[2] + (at));                        \
        const __m256i odd = keccak_load2_avx2(in[1] + (at), in[3] + (at));                         \
                                                                                                   \
        x = XOR(x, _mm256_unpacklo_epi64(even, odd));                                              \
        y = XOR(y, _mm256_unpackhi_epi64(even, odd));                                              \
    } while (0)
#define LAST(at, n) keccak_last_avx2(in, at, n, suffix)
#define OUT1(x, at, n) keccak_store1_avx2(out, at, x, n)
#define OUT2(x, y, at) keccak_store2_avx2(out, at, x, y)

[[gnu::target("avx2,bmi,bmi2")]]
static void keccak_hash_avx2(uint8_t *const out[static 4], size_t out_len,
                             const uint8_t *const in[static 4], size_t in_len, size_t rate,
                             uint8_t suffix)
{
    KECCAK_SPONGE();
}

#undef KECCAK_AVX2
#undef LANE
#undef SET1
#undef XOR
#undef XOR5
#undef ROL
#undef THETA
#undef ADD
#undef CHI
#undef IN1
#undef IN2
#undef LAST
#undef OUT1
#undef OUT2

// Eight states in 512-bit registers. AVX-512 rotates lanes and computes
// any function of three of them in one instruction, so a round is half the
// operations of the AVX2 one: chi is one instruction per lane, a column
// parity two, and theta is applied by XORing three lanes at once.

#define KECCAK_AVX512                                                                              \
    [[gnu::always_inline, gnu::target("avx512f,avx512vl,avx512bw,avx512dq,bmi,bmi2")]]             \
    static inline

// Two lanes of four inputs, the 16 bytes of each in its quarter of the
// result. Unpacking two such registers, of the even inputs and of the odd
// ones, gives the two lanes of all eight.
KECCAK_AVX512 __m512i keccak_load2_avx512(const uint8_t *q0, const uint8_t *q1, const uint8_t *q2,
                                          const uint8_t *q3)
{
    __m512i lanes = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)q0));

    lanes = _mm512_inserti64x2(lanes, _mm_loadu_si128((const __m128i *)q1), 1);
    lanes = _mm512_inserti64x2(lanes, _mm_loadu_si128((const __m128i *)q2), 2);
    return _mm512_inserti64x2(lanes, _mm_loadu_si128((const __m128i *)q3), 3);
}

KECCAK_AVX512 __m512i keccak_load1_avx512(const uint8_t *const in[static 8], size_t at)
{
    return _mm512_set_epi64((long long)load64_le(in[7] + at), (long long)load64_le(in[6] + at),
                            (long long)load64_le(in[5] + at), (long long)load64_le(in[4] + at),
                            (long long)load64_le(in[3] + at), (long long)load64_le(in[2] + at),
                            (long long)load64_le(in[1] + at), (long long)load64_le(in[0] + at));
}

KECCAK_AVX512 __m512i keccak_last_avx512(const uint8_t *const in[static 8], size_t at, size_t n,
                                         uint8_t suffix)
{
    return _mm512_set_epi64((long long)keccak_last_lane(in[7], at, n, suffix),
                            (long long)keccak_last_lane(in[6], at, n, suffix),
                            (long long)keccak_last_lane(in[5], at, n, suffix),
                            (long long)keccak_last_lane(in[4], at, n, suffix),
                            (long long)keccak_last_lane(in[3], at, n, suffix),
                            (long long)keccak_last_lane(in[2], at, n, suffix),
                            (long long)keccak_last_lane(in[1], at, n, suffix),
                            (long long)keccak_last_lane(in[0], at, n, suffix));
}

// Writes the first n bytes, at most eight, of lane x of each state at byte
// `at` of its output.
KECCAK_AVX512 void keccak_store1_avx512(uint8_t *const out[static 8], size_t at, __m512i x,
                                        size_t n)
{
    uint8_t lanes[64];

    _mm512_storeu_si512(lanes, x);
    for (size_t j = 0; j < 8; j++) {
        memcpy(out[j] + at, lanes + 8 * j, n);
    }
}

// Writes lanes x and y of each state at byte `at` of its output.
KECCAK_AVX512 void keccak_store2_avx512(uint8_t *const out[static 8], size_t at, __m512i x,
                                        __m512i y)
{
    // The two lanes of the even outputs, and of the odd ones.
    const __m512i even = _mm512_unpacklo_epi64(x, y);
    const __m512i odd = _mm512_unpackhi_epi64(x, y);

    _mm_storeu_si128((__m128i *)(out[0] + at), _mm512_castsi512_si128(even));
    _mm_storeu_si128((__m128i *)(out[1] + at), _mm512_castsi512_si128(odd));
    _mm_storeu_si128((__m128i *)(out[2] + at), _mm512_extracti64x2_epi64(even, 1));
    _mm_storeu_si128((__m128i *)(out[3] + at), _mm512_extracti64x2_epi64(odd, 1));
    _mm_storeu_si128((__m128i *)(out[4] + at), _mm512_extracti64x2_epi64(even, 2));
    _mm_storeu_si128((__m128i *)(out[5] + at), _mm512_extracti64x2_epi64(odd, 2));
    _mm_storeu_si128((__m128i *)(out[6] + at), _mm512_extracti64x2_epi64(even, 3));
    _mm_storeu_si128((__m128i *)(out[7] + at), _mm512_extracti64x2_epi64(odd, 3));
}

#define LANE __m512i
#define SET1(value) _mm512_set1_epi64((long long)(value))
#define XOR(a, b) _mm512_xor_si512(a, b)
#define XOR3(a, b, c) _mm512_ternarylogic_epi64(a, b, c, 0x96)
#define XOR5(a, b, c, d, e) XOR3(XOR3(a, b, c), d, e)
#define ROL(a, n) _mm512_rol_epi64(a, n)
#define THETA(p, n) ROL(n, 1)
#define ADD(a, p, d) XOR3(a, p, d)
#define CHI(a, b, c) _mm512_ternarylogic_epi64(a, b, c, 0xd2)
#define IN1(x, at) x = XOR(x, keccak_load1_avx512(in, at))
#define IN2(x, y, at)                                                                              \
    do {                                                                                           \
        const __m512i even =                                                                       \
            keccak_load2_avx512(in[0] + (at), in[2] + (at), in[4] + (at), in[6] + (at));           \
        const __m512i odd =                                                                        \
            keccak_load2_avx512(in[1] + (at), in[3] + (at), in[5] + (at), in[7] + (at));           \
                                                                                                   \
        x = XOR(x, _mm512_unpacklo_epi64(even, odd));                                              \
        y = XOR(y, _mm512_unpackhi_epi64(even, odd));                                              \
    } while (0)
#define LAST(at, n) keccak_last_avx512(in, at, n, suffix)
#define OUT1(x, at, n) keccak_store1_avx512(out, at, x, n)
#define OUT2(x, y, at) keccak_store2_avx512(out, at, x, y)

[[gnu::target("avx512f,avx512vl,avx512bw,avx512dq,bmi,bmi2")]]
static void keccak_hash_avx512(uint8_t *const out[static 8], size_t out_len,
                               const uint8_t *const in[static 8], size_t in_len, size_t rate,
                               uint8_t suffix)
{
    KECCAK_SPONGE();
}

#undef KECCAK_AVX512
#undef LANE
#undef SET1
#undef XOR
#undef XOR3
#undef XOR5
#undef ROL
#undef THETA
#undef ADD
#undef CHI
#undef IN1
#undef IN2
#undef LAST
#undef OUT1
#undef OUT2

#endif

#undef FLIP
#undef ROW
#undef KECCAK_F1600_ROUND
#undef KECCAK_F1600_ROUNDS
#undef KECCAK_F1600_ROW
#undef KECCAK_F1600_LANES
#undef KECCAK_F1600_ZERO
#undef KECCAK_F1600_ABSORB2
#undef KECCAK_F1600_ABSORB
#undef KECCAK_F1600_FINAL
#undef KECCAK_F1600_EXTRACT2
#undef KECCAK_F1600_EXTRACT
#undef KECCAK_F1600_TAIL
#undef KECCAK_SPONGE
#undef KECCAK_PERMUTE

// The most states that any back end holds in its lanes.
enum { KECCAK_WIDTH_MAX = 8 };

// The functions of a back end.
struct keccak_backend {
    const char *name;
    // The permutation of a state in memory, absorbing as KECCAK_PERMUTE
    // describes.
    void (*permute)(uint64_t state[static 25], size_t whole, const uint8_t *in, size_t blocks);
    // One input into one output.
    void (*hash)(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len, size_t rate,
                 uint8_t suffix);
    // `width` inputs into as many outputs at once, where the back end has
    // lanes that wide. `least` is how many inputs make a call worth more
    // than hashing them one by one.
    size_t width;
    size_t least;
    void (*hash_wide)(uint8_t *const out[], size_t out_len, const uint8_t *const in[],
                      size_t in_len, size_t rate, uint8_t suffix);
};

#if defined(CPU_X86_64)

static const struct keccak_backend keccak_portable = {
    .name = "portable",
    .permute = keccak_permute_x86_64,
    .hash = keccak_hash_x86_64,
};

static const struct keccak_backend keccak_avx2 = {
    .name = "avx2",
    .permute = keccak_permute_andn,
    .hash = keccak_hash_andn,
    .width = 4,
    .least = 3,
    .hash_wide = keccak_hash_avx2,
};

static const struct keccak_backend keccak_avx512 = {
    .name = "avx512",
    .permute = keccak_permute_andn,
    .hash = keccak_hash_andn,
    .width = 8,
    .least = 3,
    .hash_wide = keccak_hash_avx512,
};

#else

static const struct keccak_backend keccak_portable = {
    .name = "portable",
    .permute = keccak_permute_andn,
    .hash = keccak_hash_andn,
};

#endif

static const struct keccak_backend *keccak_select(void)
{
#if defined(CPU_X86_64)
    const unsigned features = cpu_features();

    if (features & CPU_AVX512) {
        return &keccak_avx512;
    }
    if (features & CPU_AVX2) {
        return &keccak_avx2;
    }
#endif
    return &keccak_portable;
}

const char *keccak_implementation(void)
{
    return keccak_select()->name;
}

void keccak_f1600(uint64_t state[static 25])
{
    keccak_select()->permute(state, 0, nullptr, 1);
}

// The two functions below address a state in memory by byte: byte k of a
// state is bits 8 * (k % 8) and up of its lane k / 8. Whole lanes are moved
// at once wherever the range allows it.

// XORs len bytes into the state, starting at its byte `offset`.
static void keccak_xor_in(uint64_t state[static 25], size_t offset, const uint8_t *data,
                          size_t len)
{
    for (; len != 0 && offset % 8 != 0; offset++, len--) {
        state[offset / 8] ^= (uint64_t)*data++ << (8 * (offset % 8));
    }
    for (; len >= 8; offset += 8, len -= 8, data += 8) {
        state[offset / 8] ^= load64_le(data);
    }
    for (; len != 0; offset++, len--) {
        state[offset / 8] ^= (uint64_t)*data++ << (8 * (offset % 8));
    }
}

// Copies len bytes out of the state, starting at its byte `offset`.
static void keccak_copy_out(const uint64_t state[static 25], size_t offset, uint8_t *out,
                            size_t len)
{
    for (; len != 0 && offset % 8 != 0; offset++, len--) {
        *out++ = (uint8_t)(state[offset / 8] >> (8 * (offset % 8)));
    }
    for (; len >= 8; offset += 8, len -= 8, out += 8) {
        store64_le(out, state[offset / 8]);
    }
    for (; len != 0; offset++, len--) {
        *out++ = (uint8_t)(state[offset / 8] >> (8 * (offset % 8)));
    }
}

void shake128_init(struct keccak *sponge)
{
    *sponge = (struct keccak){.rate = SHAKE128_RATE, .suffix = SHAKE_SUFFIX};
}

void shake256_init(struct keccak *sponge)
{
    *sponge = (struct keccak){.rate = SHAKE256_RATE, .suffix = SHAKE_SUFFIX};
}

void keccak_absorb(struct keccak *sponge, const uint8_t *data, size_t len)
{
    const struct keccak_backend *backend = keccak_select();
    const size_t rate = sponge->rate;
    size_t offset = sponge->offset;

    assert(rate == SHAKE128_RATE || rate == SHAKE256_RATE);
    assert(!sponge->squeezing);

    // A block in progress is completed first.
    if (offset != 0 && len >= rate - offset) {
        const size_t room = rate - offset;

        keccak_xor_in(sponge->state, offset, data, room);
        backend->permute(sponge->state, 0, nullptr, 1);
        data += room;
        len -= room;
        offset = 0;
    }
    // Whole blocks go from the data straight into the permutation. With a
    // block still in progress there are none: the data ends inside it.
    if (len >= rate) {
        const size_t blocks = len / rate;

        backend->permute(sponge->state, rate / 8, data, blocks);
        data += blocks * rate;
        len -= blocks * rate;
    }
    keccak_xor_in(sponge->state, offset, data, len);
    sponge->offset = (uint8_t)(offset + len);
}

void keccak_squeeze(struct keccak *sponge, uint8_t *out, size_t len)
{
    const struct keccak_backend *backend = keccak_select();
    const size_t rate = sponge->rate;
    size_t offset = sponge->offset;

    assert(rate == SHAKE128_RATE || rate == SHAKE256_RATE);

    if (!sponge->squeezing) {
        // The input ends: the suffix follows its last byte, and the final
        // bit of the padding is the top bit of the last byte of the block.
        sponge->state[offset / 8] ^= (uint64_t)sponge->suffix << (8 * (offset % 8));
        sponge->state[(rate - 1) / 8] ^= UINT64_C(0x80) << (8 * ((rate - 1) % 8));
        sponge->squeezing = true;
        // No output is available until the padded block is permuted, which
        // is the state of a block squeezed to its end.
        offset = rate;
    }
    while (len != 0) {
        if (offset == rate) {
            backend->permute(sponge->state, 0, nullptr, 1);
            offset = 0;
        }
        const size_t available = len < rate - offset ? len : rate - offset;

        keccak_copy_out(sponge->state, offset, out, available);
        out += available;
        len -= available;
        offset += available;
    }
    sponge->offset = (uint8_t)offset;
}

// KMAC256 is cSHAKE256 under the name "KMAC", and cSHAKE256 is the sponge
// of SHAKE256 with other domain separation bits and a first block that
// holds the name and the customization string (SP 800-185, sections 3.3
// and 4.3). Lengths go into the sponge through the encodings below.

// left_encode and right_encode (SP 800-185, section 2.3.1): a number in
// the fewest bytes that hold it, the most significant first, with the
// count of those bytes before them, or after them if `count_last`. Returns
// how many bytes were written.
static size_t keccak_encode(uint8_t out[static 9], uint64_t value, bool count_last)
{
    size_t count = 1;

    while (count < 8 && value >> (8 * count) != 0) {
        count++;
    }
    for (size_t i = 0; i < count; i++) {
        out[(count_last ? 0 : 1) + i] = (uint8_t)(value >> (8 * (count - 1 - i)));
    }
    out[count_last ? count : 0] = (uint8_t)count;
    return count + 1;
}

// Absorbs encode_string (section 2.3.2): the length of a string in bits,
// then the string.
static void keccak_absorb_string(struct keccak *sponge, const uint8_t *string, size_t len)
{
    uint8_t encoded[9];

    assert((uint64_t)len <= UINT64_MAX / 8);
    keccak_absorb(sponge, encoded, keccak_encode(encoded, (uint64_t)len * 8, false));
    keccak_absorb(sponge, string, len);
}

// bytepad (section 2.3.3) puts the length of a block before a string and
// zeros after it, up to the end of a block.
static void keccak_bytepad_begin(struct keccak *sponge)
{
    uint8_t encoded[9];

    keccak_absorb(sponge, encoded, keccak_encode(encoded, sponge->rate, false));
}

static void keccak_bytepad_end(struct keccak *sponge)
{
    static const uint8_t zeros[SHAKE256_RATE] = {0};

    if (sponge->offset != 0) {
        keccak_absorb(sponge, zeros, (size_t)sponge->rate - sponge->offset);
    }
}

// Starts a sponge of cSHAKE256 with its first block, or blocks: the name
// of a function and a customization string.
static void keccak_cshake256(struct keccak *sponge, const uint8_t *name, size_t name_len,
                             const uint8_t *custom, size_t custom_len)
{
    *sponge = (struct keccak){.rate = SHAKE256_RATE, .suffix = CSHAKE_SUFFIX};
    keccak_bytepad_begin(sponge);
    keccak_absorb_string(sponge, name, name_len);
    keccak_absorb_string(sponge, custom, custom_len);
    keccak_bytepad_end(sponge);
}

void cshake256_init(struct keccak *sponge, const uint8_t *custom, size_t custom_len)
{
    // Without a name and without a string the function is SHAKE256
    // (section 3.3).
    if (custom_len == 0) {
        shake256_init(sponge);
        return;
    }
    keccak_cshake256(sponge, nullptr, 0, custom, custom_len);
}

void kmac256_init(struct keccak *sponge, const uint8_t *key, size_t key_len,
                  const uint8_t *custom, size_t custom_len)
{
    static const uint8_t name[4] = {'K', 'M', 'A', 'C'};

    keccak_cshake256(sponge, name, sizeof name, custom, custom_len);
    // The key is a block of its own, or several, before the message.
    keccak_bytepad_begin(sponge);
    keccak_absorb_string(sponge, key, key_len);
    keccak_bytepad_end(sponge);
}

void kmac256_finish(struct keccak *sponge, uint8_t *out, size_t out_len)
{
    uint8_t encoded[9];

    // The message ends with right_encode of the length of the output in
    // bits.
    assert((uint64_t)out_len <= UINT64_MAX / 8);
    keccak_absorb(sponge, encoded, keccak_encode(encoded, (uint64_t)out_len * 8, true));
    keccak_squeeze(sponge, out, out_len);
}

static void keccak_hash(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len,
                        size_t rate, uint8_t suffix)
{
    keccak_select()->hash(out, out_len, in, in_len, rate, suffix);
}

void shake128(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len)
{
    keccak_hash(out, out_len, in, in_len, SHAKE128_RATE, SHAKE_SUFFIX);
}

void shake256(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len)
{
    keccak_hash(out, out_len, in, in_len, SHAKE256_RATE, SHAKE_SUFFIX);
}

void sha3_256(uint8_t out[static 32], const uint8_t *in, size_t in_len)
{
    keccak_hash(out, 32, in, in_len, SHA3_256_RATE, SHA3_SUFFIX);
}

void sha3_512(uint8_t out[static 64], const uint8_t *in, size_t in_len)
{
    keccak_hash(out, 64, in, in_len, SHA3_512_RATE, SHA3_SUFFIX);
}

static void keccak_batch(uint8_t *const out[], size_t out_len, const uint8_t *const in[],
                         size_t in_len, size_t count, size_t rate, uint8_t suffix)
{
    const struct keccak_backend *backend = keccak_select();
    const size_t width = backend->width;
    size_t done = 0;

    if (width != 0) {
        for (; count - done >= width; done += width) {
            backend->hash_wide(out + done, out_len, in + done, in_len, rate, suffix);
        }
        if (count - done >= backend->least) {
            // What is left is less than the lanes hold. Its last input
            // fills the group, and the output of that input is written
            // once per copy, with the same bytes.
            uint8_t *group_out[KECCAK_WIDTH_MAX];
            const uint8_t *group_in[KECCAK_WIDTH_MAX];

            for (size_t j = 0; j < width; j++) {
                const size_t k = done + j < count ? done + j : count - 1;

                group_out[j] = out[k];
                group_in[j] = in[k];
            }
            backend->hash_wide(group_out, out_len, group_in, in_len, rate, suffix);
            done = count;
        }
    }
    for (; done < count; done++) {
        backend->hash(out[done], out_len, in[done], in_len, rate, suffix);
    }
}

void shake128_batch(uint8_t *const out[], size_t out_len, const uint8_t *const in[], size_t in_len,
                    size_t count)
{
    keccak_batch(out, out_len, in, in_len, count, SHAKE128_RATE, SHAKE_SUFFIX);
}

void shake256_batch(uint8_t *const out[], size_t out_len, const uint8_t *const in[], size_t in_len,
                    size_t count)
{
    keccak_batch(out, out_len, in, in_len, count, SHAKE256_RATE, SHAKE_SUFFIX);
}
