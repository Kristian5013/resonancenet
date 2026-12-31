// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/nvfp4_backend.h"

// The product on the cards of the PTX kind.
//
// A card of the RTX 50 series multiplies numbers of this format in its
// tensor cores, by an instruction that the 32 threads of a warp execute
// together. It takes one group of sixteen vectors and of eight others,
// elements and scales, from the registers of the threads, and leaves in
// them the 128 sums of the products of each of the sixteen with each of
// the eight, as floats. A sum is exact: the scales of a group lie close
// enough together for it to fit a float, which is what the rule of
// NVFP4_GROUP is for. A product of matrices is what is built around that
// instruction: where its bytes come from, how its results add up, and how
// the work is shared out.
//
// The bytes. A thread holds, of one vector of the sixteen and of one of
// the eight, two words of four bytes in each of two registers, and so do
// the three threads beside it; of the scales, the four of one vector in
// one register. Loaded from the arrays of a matrix, where a vector follows
// the other, every register of a warp would be gathered from eight places,
// and the loads would take longer than the multiplication. The records in
// which a card keeps a matrix put next to each other the two words that
// one thread takes, so one load fills a register of every thread of a warp
// from 128 or 256 bytes in a row.
//
// The work. A warp multiplies 32 vectors of the one matrix, a record of it,
// with sixteen of the other, half a record: four instructions to a group,
// after ten loads. The loads all come first: a thread that waits for bytes
// between two instructions keeps the tensor cores waiting. A block is four
// warps, two times 32 vectors by two times sixteen, so that each record
// that a warp loads is loaded by its neighbour as well; of the blocks that
// were tried, these were the fastest. The blocks of a product are numbered
// along the second matrix first.
//
// The sums. A sum over a whole vector fits no float, and to take the
// integer of every result from its bits and add it in 64 bits makes a
// product take about half as long again. So a thread adds the results of a
// pair of vectors as floats for as long as that is exact, and it knows when
// it is not: it adds twice, rounding down and rounding up, and the two sums
// are the same float if and only if the exact sum is one. Where they
// differ, for any pair of an instruction in any thread of the warp, the
// whole warp takes the floats of that instruction's pairs, as they were
// before, to integers of 64 bits, and their sums start again from the new
// results. At the end a sum is its integer and what its float holds. On
// numbers that are spread as the weights of a layer are, many near zero
// and few far from it, nearly every sum stays a float throughout; on
// numbers that are made to spread widely nearly every instruction goes to
// the integers, and the product takes up to a quarter longer than it would
// with integers alone. The result is the same sum whichever way it went.
//
// A float is turned into its integer, and a sum into the nearest float,
// with shifts and additions on their bits, as nvfp4_nearest() does it. The
// conversions of the card are not used: the one to 64 bits takes the time
// of several instructions of the tensor cores.
//
// The registers. A card runs as many warps at a time as it has registers
// for, so what a thread keeps through the loop is what the loop needs and
// nothing else: the place of the tile, which only the end needs again, is
// worked out a second time there.

enum : size_t {
    // The vectors of the two matrices that a warp multiplies, and the
    // warps of a block along each.
    NVFP4_CARD_TILE_A = NVFP4_CARD_VECTORS,
    NVFP4_CARD_TILE_B = NVFP4_CARD_VECTORS / 2,
    NVFP4_CARD_WARPS = 2,
};

const struct nvfp4_card_block nvfp4_card_ptx_block = {
    .vectors_a = NVFP4_CARD_WARPS * NVFP4_CARD_TILE_A,
    .vectors_b = NVFP4_CARD_WARPS * NVFP4_CARD_TILE_B,
    .threads = NVFP4_CARD_WARPS * NVFP4_CARD_WARPS * 32,
};

// The program names the parts of a record by their distance in bytes.
static_assert(NVFP4_CARD_VECTORS == 32 && NVFP4_CARD_ELEMENTS == 32 && NVFP4_CARD_SCALES == 4);
static_assert(NVFP4_CARD_RECORD == 1152);

// The instruction of the tensor cores: sixteen vectors by eight over 64
// elements of four bits, a scale of one byte to each sixteen.
#define NVFP4_CARD_MULTIPLY                                                                   \
    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"              \
    ".f32.e2m1.e2m1.f32.ue4m3 "

// The registers of a thread.
//
// Its place: the lane of the thread in its warp and the warp in its block;
// the vector of eight that the thread holds two words of, and which two;
// the tiles of the warp; the first vectors of the tile, and later those of
// the thread's own results.
//
// What it loads for a group: for each half of the 32 vectors, %a0 and %a1,
// four registers of elements and one of scales; for each half of the
// sixteen, %b0 and %b1, two and one.
//
// Its sums: an instruction leaves the thread four results in %d, those of
// two vectors with two. %f and %n are the float and the integer of each of
// the sixteen pairs that the four instructions of a group give it, named by
// the halves that the instruction took, and %g is a float on its way to
// %f.
#define NVFP4_CARD_REGISTERS                                                                  \
    ".reg .u32 %lane, %warp, %vector, %quarter, %tile_a, %tile_b, %half, %left;\n"            \
    ".reg .u64 %rows_a, %rows_b, %row, %column, %at_a, %at_b, %at_sa, %at_sb, %out;\n"        \
    ".reg .b32 %a0_<4>, %a1_<4>, %sa<2>, %b0_<2>, %b1_<2>, %sb<2>;\n"                         \
    ".reg .f32 %zero, %low, %d<4>, %g<4>;\n"                                                  \
    ".reg .f32 %f00_<4>, %f01_<4>, %f10_<4>, %f11_<4>;\n"                                     \
    ".reg .s64 %n00_<4>, %n01_<4>, %n10_<4>, %n11_<4>;\n"                                     \
    ".reg .pred %p, %p2, %inexact, %any;\n"                                                   \
    ".reg .u32 %t32, %u32, %bits, %up, %exponent;\n"                                          \
    ".reg .u64 %t64, %u64, %sign, %magnitude, %dropped;\n"                                    \
    ".reg .b32 %w, %e, %m, %h, %s, %c;\n"                                                     \
    ".reg .s64 %v;\n"

// The place of a thread. The blocks of a product are numbered along the
// second matrix first, p_across of them, and the four warps of a block
// likewise. A tile is 32 vectors of the first matrix and sixteen of the
// second. BLOCK leaves in %t32 the number that the block has among those
// of its product.
#define NVFP4_CARD_PLACE(BLOCK)                                                               \
    "mov.u32 %t32, %tid.x;\n"                                                                 \
    "and.b32 %lane, %t32, 31;\n"                                                              \
    "shr.u32 %warp, %t32, 5;\n"                                                               \
    "shr.u32 %vector, %lane, 2;\n"                                                            \
    "and.b32 %quarter, %lane, 3;\n"                                                           \
    "ld.param.u64 %t64, [p_across];\n"                                                        \
    "cvt.u32.u64 %u32, %t64;\n"                                                               \
    BLOCK                                                                                     \
    "div.u32 %tile_a, %t32, %u32;\n"                                                          \
    "rem.u32 %tile_b, %t32, %u32;\n"                                                          \
    "shl.b32 %tile_a, %tile_a, 1;\n"                                                          \
    "shr.u32 %t32, %warp, 1;\n"                                                               \
    "add.u32 %tile_a, %tile_a, %t32;\n"                                                       \
    "shl.b32 %tile_b, %tile_b, 1;\n"                                                          \
    "and.b32 %t32, %warp, 1;\n"                                                               \
    "add.u32 %tile_b, %tile_b, %t32;\n"                                                       \
    "ld.param.u64 %rows_a, [p_rows_a];\n"                                                     \
    "ld.param.u64 %rows_b, [p_rows_b];\n"                                                     \
    "cvt.u64.u32 %row, %tile_a;\n"                                                            \
    "shl.b64 %row, %row, 5;\n"                                                                \
    "cvt.u64.u32 %column, %tile_b;\n"                                                         \
    "shl.b64 %column, %column, 4;\n"

// Where a thread reads. The records of the tile begin at the tile's number
// times the bytes of all groups of a record, for the second matrix at half
// its tile's number, of which the tile is the first half or the second.
// Within a record the thread takes its two words of the vectors of each
// eight, 256 bytes from one eight to the next, and the scales of one
// vector of each sixteen: the threads of a vector take those of the
// vector itself and of the one eight further on by turns, as the
// instruction wants them, and for the eight of the second matrix those of
// the vector itself. OF_A and OF_B come after the address of a matrix is
// loaded, and go on from it to the matrix of the product.
#define NVFP4_CARD_ADDRESSES(OF_A, OF_B)                                                      \
    "ld.param.u64 %t64, [p_groups];\n"                                                        \
    "cvt.u32.u64 %left, %t64;\n"                                                              \
    "mul.lo.u64 %t64, %t64, 1152;\n"                                                          \
    "ld.param.u64 %at_a, [p_a];\n"                                                            \
    OF_A                                                                                      \
    "cvt.u64.u32 %u64, %tile_a;\n"                                                            \
    "mad.lo.u64 %at_a, %u64, %t64, %at_a;\n"                                                  \
    "ld.param.u64 %at_b, [p_b];\n"                                                            \
    OF_B                                                                                      \
    "shr.u32 %t32, %tile_b, 1;\n"                                                             \
    "cvt.u64.u32 %u64, %t32;\n"                                                               \
    "mad.lo.u64 %at_b, %u64, %t64, %at_b;\n"                                                  \
    "and.b32 %t32, %quarter, 1;\n"                                                            \
    "shl.b32 %t32, %t32, 5;\n"                                                                \
    "shl.b32 %u32, %vector, 2;\n"                                                             \
    "add.u32 %t32, %t32, %u32;\n"                                                             \
    "add.u32 %t32, %t32, 1024;\n"                                                             \
    "cvt.u64.u32 %u64, %t32;\n"                                                               \
    "add.u64 %at_sa, %at_a, %u64;\n"                                                          \
    "and.b32 %half, %tile_b, 1;\n"                                                            \
    "shl.b32 %t32, %half, 6;\n"                                                               \
    "add.u32 %t32, %t32, %u32;\n"                                                             \
    "add.u32 %t32, %t32, 1024;\n"                                                             \
    "cvt.u64.u32 %u64, %t32;\n"                                                               \
    "add.u64 %at_sb, %at_b, %u64;\n"                                                          \
    "shl.b32 %t32, %lane, 3;\n"                                                               \
    "cvt.u64.u32 %u64, %t32;\n"                                                               \
    "add.u64 %at_a, %at_a, %u64;\n"                                                           \
    "shl.b32 %t32, %half, 9;\n"                                                               \
    "cvt.u64.u32 %t64, %t32;\n"                                                               \
    "add.u64 %at_b, %at_b, %t64;\n"                                                           \
    "add.u64 %at_b, %at_b, %u64;\n"

// The ten loads of a group.
#define NVFP4_CARD_LOADS                                                                      \
    "ld.global.v2.b32 {%b0_0, %b0_1}, [%at_b];\n"                                             \
    "ld.global.v2.b32 {%b1_0, %b1_1}, [%at_b+256];\n"                                         \
    "ld.global.b32 %sb0, [%at_sb];\n"                                                         \
    "ld.global.b32 %sb1, [%at_sb+32];\n"                                                      \
    "ld.global.v2.b32 {%a0_0, %a0_2}, [%at_a];\n"                                             \
    "ld.global.v2.b32 {%a0_1, %a0_3}, [%at_a+256];\n"                                         \
    "ld.global.b32 %sa0, [%at_sa];\n"                                                         \
    "ld.global.v2.b32 {%a1_0, %a1_2}, [%at_a+512];\n"                                         \
    "ld.global.v2.b32 {%a1_1, %a1_3}, [%at_a+768];\n"                                         \
    "ld.global.b32 %sa1, [%at_sa+64];\n"

// A result is added to the float of its pair twice: rounded down, and
// rounded up into %g.
#define NVFP4_CARD_ADD(i, j, r)                                                               \
    "add.rm.f32 %low, %f" #i #j "_" #r ", %d" #r ";\n"                                        \
    "add.rp.f32 %g" #r ", %f" #i #j "_" #r ", %d" #r ";\n"

// One instruction, on half i of the 32 vectors and half j of the sixteen,
// and its four results. A comparison is true where the two sums differ,
// and the vote is true in every thread if it is in one: then the warp goes
// to the end of the program, where the floats of these four pairs are
// taken to the integers and %g becomes the result alone, and comes back.
// %g is the new float of the pair either way.
#define NVFP4_CARD_STEP(i, j)                                                                 \
    NVFP4_CARD_MULTIPLY                                                                       \
    "{%d0, %d1, %d2, %d3}, {%a" #i "_0, %a" #i "_1, %a" #i "_2, %a" #i "_3}, "                \
    "{%b" #j "_0, %b" #j "_1}, {%zero, %zero, %zero, %zero}, "                                \
    "%sa" #i ", {0, 0}, %sb" #j ", {0, 0};\n"                                                 \
    NVFP4_CARD_ADD(i, j, 0)                                                                   \
    "setp.neu.f32 %inexact, %low, %g0;\n"                                                     \
    NVFP4_CARD_ADD(i, j, 1)                                                                   \
    "setp.neu.f32 %p, %low, %g1;\n"                                                           \
    "or.pred %inexact, %inexact, %p;\n"                                                       \
    NVFP4_CARD_ADD(i, j, 2)                                                                   \
    "setp.neu.f32 %p, %low, %g2;\n"                                                           \
    "or.pred %inexact, %inexact, %p;\n"                                                       \
    NVFP4_CARD_ADD(i, j, 3)                                                                   \
    "setp.neu.f32 %p, %low, %g3;\n"                                                           \
    "or.pred %inexact, %inexact, %p;\n"                                                       \
    "vote.sync.any.pred %any, %inexact, 0xffffffff;\n"                                        \
    "@%any bra L_integers" #i #j ";\n"                                                        \
    "L_floats" #i #j ":\n"                                                                    \
    "mov.f32 %f" #i #j "_0, %g0;\n"                                                           \
    "mov.f32 %f" #i #j "_1, %g1;\n"                                                           \
    "mov.f32 %f" #i #j "_2, %g2;\n"                                                           \
    "mov.f32 %f" #i #j "_3, %g3;\n"

// The integer of a float, into %v. A float here is a whole number of units
// of 2^-20 and below 2^42, so it is its mantissa of 24 bits, the highest
// of which is not stored, 38 places up and then down by 168 less its
// exponent field: no bit is lost on the way down. The sign is given to the
// mantissa while it has 32 bits. A zero has the field zero and no highest
// bit.
#define NVFP4_CARD_INTEGER(from)                                                              \
    "mov.b32 %w, " from ";\n"                                                                 \
    "shr.u32 %e, %w, 23;\n"                                                                   \
    "and.b32 %e, %e, 255;\n"                                                                  \
    "and.b32 %m, %w, 0x7fffff;\n"                                                             \
    "setp.ne.u32 %p, %e, 0;\n"                                                                \
    "selp.b32 %h, 0x800000, 0, %p;\n"                                                         \
    "or.b32 %m, %m, %h;\n"                                                                    \
    "shr.s32 %s, %w, 31;\n"                                                                   \
    "xor.b32 %m, %m, %s;\n"                                                                   \
    "sub.s32 %m, %m, %s;\n"                                                                   \
    "cvt.s64.s32 %v, %m;\n"                                                                   \
    "shl.b64 %v, %v, 38;\n"                                                                   \
    "sub.s32 %c, 168, %e;\n"                                                                  \
    "shr.s64 %v, %v, %c;\n"

// Where a warp goes when a sum of an instruction was not exact.
#define NVFP4_CARD_KEEP(i, j, r)                                                              \
    NVFP4_CARD_INTEGER("%f" #i #j "_" #r)                                                     \
    "add.s64 %n" #i #j "_" #r ", %n" #i #j "_" #r ", %v;\n"                                   \
    "mov.f32 %g" #r ", %d" #r ";\n"

#define NVFP4_CARD_INTEGERS(i, j)                                                             \
    "L_integers" #i #j ":\n"                                                                  \
    NVFP4_CARD_KEEP(i, j, 0)                                                                  \
    NVFP4_CARD_KEEP(i, j, 1)                                                                  \
    NVFP4_CARD_KEEP(i, j, 2)                                                                  \
    NVFP4_CARD_KEEP(i, j, 3)                                                                  \
    "bra L_floats" #i #j ";\n"

// The sum of a pair, into %v, and where it belongs. Result r of the
// instruction on the halves i and j is that of vector 16 i + 8 (r / 2) of
// the thread's eight with vector 8 j + r % 2 of its two. %p is whether the
// two matrices have these vectors, and %t64 is the number of the sum among
// those of the product.
#define NVFP4_CARD_SUM(i, j, r)                                                               \
    NVFP4_CARD_INTEGER("%f" #i #j "_" #r)                                                     \
    "add.s64 %v, %n" #i #j "_" #r ", %v;\n"                                                   \
    "add.u64 %t64, %row, 16*" #i "+8*(" #r "/2);\n"                                           \
    "setp.lt.u64 %p, %t64, %rows_a;\n"                                                        \
    "add.u64 %u64, %column, 8*" #j "+(" #r "&1);\n"                                           \
    "setp.lt.u64 %p2, %u64, %rows_b;\n"                                                       \
    "and.pred %p, %p, %p2;\n"                                                                 \
    "mad.lo.u64 %t64, %t64, %rows_b, %u64;\n"

#define NVFP4_CARD_STORE_SUM(i, j, r)                                                         \
    NVFP4_CARD_SUM(i, j, r)                                                                   \
    "shl.b64 %t64, %t64, 3;\n"                                                                \
    "add.u64 %t64, %out, %t64;\n"                                                             \
    "@%p st.global.s64 [%t64], %v;\n"

// The float of a sum, as nvfp4_nearest() computes it: the magnitude with
// its highest bit at the top of 64 bits, of which the upper 24 are the
// mantissa and the 40 below are dropped; up by one from more than half of
// the last place, and from half of it to an even mantissa. The mantissa is
// added to the exponent field with its highest bit, so %exponent is the
// field of a sum whose highest bit is bit 63, less one.
#define NVFP4_CARD_STORE_FLOAT(i, j, r)                                                       \
    NVFP4_CARD_SUM(i, j, r)                                                                   \
    "shl.b64 %t64, %t64, 2;\n"                                                                \
    "add.u64 %t64, %out, %t64;\n"                                                             \
    "shr.s64 %sign, %v, 63;\n"                                                                \
    "xor.b64 %magnitude, %v, %sign;\n"                                                        \
    "sub.u64 %magnitude, %magnitude, %sign;\n"                                                \
    "clz.b64 %c, %magnitude;\n"                                                               \
    "shl.b64 %u64, %magnitude, %c;\n"                                                         \
    "shr.u64 %dropped, %u64, 40;\n"                                                           \
    "cvt.u32.u64 %m, %dropped;\n"                                                             \
    "and.b64 %dropped, %u64, 0xffffffffff;\n"                                                 \
    "and.b32 %up, %m, 1;\n"                                                                   \
    "cvt.u64.u32 %u64, %up;\n"                                                                \
    "add.u64 %dropped, %dropped, %u64;\n"                                                     \
    "setp.gt.u64 %p2, %dropped, 0x8000000000;\n"                                              \
    "selp.u32 %up, 1, 0, %p2;\n"                                                              \
    "sub.u32 %bits, %exponent, %c;\n"                                                         \
    "shl.b32 %bits, %bits, 23;\n"                                                             \
    "add.u32 %bits, %bits, %m;\n"                                                             \
    "add.u32 %bits, %bits, %up;\n"                                                            \
    "cvt.u32.u64 %t32, %sign;\n"                                                              \
    "and.b32 %t32, %t32, 0x80000000;\n"                                                       \
    "or.b32 %bits, %bits, %t32;\n"                                                            \
    "setp.eq.u64 %p2, %magnitude, 0;\n"                                                       \
    "selp.u32 %bits, 0, %bits, %p2;\n"                                                        \
    "@%p st.global.u32 [%t64], %bits;\n"

// Something for each of the sixteen pairs of a thread.
#define NVFP4_CARD_PAIRS(PAIR)                                                                \
    PAIR(0, 0, 0) PAIR(0, 0, 1) PAIR(0, 0, 2) PAIR(0, 0, 3)                                   \
    PAIR(0, 1, 0) PAIR(0, 1, 1) PAIR(0, 1, 2) PAIR(0, 1, 3)                                   \
    PAIR(1, 0, 0) PAIR(1, 0, 1) PAIR(1, 0, 2) PAIR(1, 0, 3)                                   \
    PAIR(1, 1, 0) PAIR(1, 1, 1) PAIR(1, 1, 2) PAIR(1, 1, 3)

#define NVFP4_CARD_CLEAR(i, j, r)                                                             \
    "mov.s64 %n" #i #j "_" #r ", 0;\n"                                                        \
    "mov.f32 %f" #i #j "_" #r ", 0f00000000;\n"

// An entry. A block has four warps whatever the product, so a warp whose
// tile lies outside the product ends at once: beyond the vectors of the
// first matrix it has no record to load, and what it loaded would lie
// behind the memory of the matrix. A warp of a product without groups
// stores its zeros. `parameter`, `registers` and `prepare` are what the
// entry has for itself, the last of them before it stores; BLOCK, OF_A and
// OF_B are for its place and its addresses, as above; and STORE is how it
// stores a sum.
#define NVFP4_CARD_ENTRY(name, parameter, registers, BLOCK, OF_A, OF_B, prepare, STORE)       \
    ".visible .entry " name "(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out, "          \
    ".param .u64 p_rows_a, .param .u64 p_rows_b, .param .u64 p_groups, "                      \
    ".param .u64 p_across" parameter ")\n"                                                    \
    "{\n"                                                                                     \
    NVFP4_CARD_REGISTERS                                                                      \
    registers                                                                                 \
    NVFP4_CARD_PLACE(BLOCK)                                                                   \
    "setp.ge.u64 %p, %row, %rows_a;\n"                                                        \
    "@%p bra L_end;\n"                                                                        \
    "setp.ge.u64 %p, %column, %rows_b;\n"                                                     \
    "@%p bra L_end;\n"                                                                        \
    NVFP4_CARD_ADDRESSES(OF_A, OF_B)                                                          \
    "mov.f32 %zero, 0f00000000;\n"                                                            \
    NVFP4_CARD_PAIRS(NVFP4_CARD_CLEAR)                                                        \
    "setp.eq.u32 %p, %left, 0;\n"                                                             \
    "@%p bra L_sums;\n"                                                                       \
    "L_group:\n"                                                                              \
    NVFP4_CARD_LOADS                                                                          \
    NVFP4_CARD_STEP(0, 0)                                                                     \
    NVFP4_CARD_STEP(0, 1)                                                                     \
    NVFP4_CARD_STEP(1, 0)                                                                     \
    NVFP4_CARD_STEP(1, 1)                                                                     \
    "add.u64 %at_a, %at_a, 1152;\n"                                                           \
    "add.u64 %at_sa, %at_sa, 1152;\n"                                                         \
    "add.u64 %at_b, %at_b, 1152;\n"                                                           \
    "add.u64 %at_sb, %at_sb, 1152;\n"                                                         \
    "sub.u32 %left, %left, 1;\n"                                                              \
    "setp.ne.u32 %p, %left, 0;\n"                                                             \
    "@%p bra L_group;\n"                                                                      \
    "L_sums:\n"                                                                               \
    NVFP4_CARD_PLACE(BLOCK)                                                                   \
    "cvt.u64.u32 %t64, %vector;\n"                                                            \
    "add.u64 %row, %row, %t64;\n"                                                             \
    "shl.b32 %t32, %quarter, 1;\n"                                                            \
    "cvt.u64.u32 %t64, %t32;\n"                                                               \
    "add.u64 %column, %column, %t64;\n"                                                       \
    "ld.param.u64 %out, [p_out];\n"                                                           \
    prepare                                                                                   \
    NVFP4_CARD_PAIRS(STORE)                                                                   \
    "L_end:\n"                                                                                \
    "ret;\n"                                                                                  \
    NVFP4_CARD_INTEGERS(0, 0)                                                                 \
    NVFP4_CARD_INTEGERS(0, 1)                                                                 \
    NVFP4_CARD_INTEGERS(1, 0)                                                                 \
    NVFP4_CARD_INTEGERS(1, 1)                                                                 \
    "}\n"

// The program is one string, and longer than the 4095 characters that the
// standard obliges a compiler to take in one.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverlength-strings"

// The block of an entry for one product: its number in the run.
#define NVFP4_CARD_BLOCK "mov.u32 %t32, %ctaid.x;\n"

// Many products in one run, each of the matrix that has its number among
// those of the one kind with the one that has it among the other. The
// blocks of a product follow each other, p_blocks of them, so the number of
// a block says which product it is of, %pair, and which block of that. The
// matrices of a kind lie one after another, each in p_bytes_a or p_bytes_b
// bytes, and so do the products, each of all its sums. The exponent of a
// matrix is a word in the memory of the card, at four times its number
// from p_exponents_a or p_exponents_b: with the two of a product, %exponent
// is what the entry for one product is given.
#define NVFP4_CARD_MANY_PARAMETERS                                                            \
    ", .param .u64 p_blocks, .param .u64 p_bytes_a, .param .u64 p_bytes_b, "                  \
    ".param .u64 p_exponents_a, .param .u64 p_exponents_b"

#define NVFP4_CARD_MANY_REGISTERS                                                             \
    ".reg .u32 %pair, %per;\n"                                                                \
    ".reg .u64 %each;\n"

#define NVFP4_CARD_MANY_BLOCK                                                                 \
    "ld.param.u64 %t64, [p_blocks];\n"                                                        \
    "cvt.u32.u64 %per, %t64;\n"                                                               \
    "mov.u32 %t32, %ctaid.x;\n"                                                               \
    "div.u32 %pair, %t32, %per;\n"                                                            \
    "rem.u32 %t32, %t32, %per;\n"

#define NVFP4_CARD_MANY_OF(bytes, at)                                                         \
    "cvt.u64.u32 %u64, %pair;\n"                                                              \
    "ld.param.u64 %each, [" bytes "];\n"                                                      \
    "mad.lo.u64 " at ", %u64, %each, " at ";\n"

// The field of a float is its exponent and 127, and that of a sum whose
// highest bit is bit 63, less one, is 169 more than the two exponents:
// 127 + 63 - 1, and the -20 of the unit that a sum counts in.
static_assert(NVFP4_SUM_EXPONENT + 127 + 63 - 1 == 169);

#define NVFP4_CARD_MANY_PREPARE                                                               \
    "cvt.u64.u32 %u64, %pair;\n"                                                              \
    "mul.lo.u64 %t64, %rows_a, %rows_b;\n"                                                    \
    "mul.lo.u64 %t64, %t64, %u64;\n"                                                          \
    "shl.b64 %t64, %t64, 2;\n"                                                                \
    "add.u64 %out, %out, %t64;\n"                                                             \
    "shl.b64 %u64, %u64, 2;\n"                                                                \
    "ld.param.u64 %t64, [p_exponents_a];\n"                                                   \
    "add.u64 %t64, %t64, %u64;\n"                                                             \
    "ld.global.u32 %exponent, [%t64];\n"                                                      \
    "ld.param.u64 %t64, [p_exponents_b];\n"                                                   \
    "add.u64 %t64, %t64, %u64;\n"                                                             \
    "ld.global.u32 %t32, [%t64];\n"                                                           \
    "add.u32 %exponent, %exponent, %t32;\n"                                                   \
    "add.u32 %exponent, %exponent, 169;\n"

const char nvfp4_card_ptx[] =
    ".version 8.8\n"
    ".target sm_120a\n"
    ".address_size 64\n"
    NVFP4_CARD_ENTRY("nvfp4_sums", "", "", NVFP4_CARD_BLOCK, "", "", "", NVFP4_CARD_STORE_SUM)
    NVFP4_CARD_ENTRY("nvfp4_product", ", .param .u64 p_exponent", "", NVFP4_CARD_BLOCK, "", "",
                     "ld.param.u64 %t64, [p_exponent];\n"
                     "cvt.u32.u64 %exponent, %t64;\n",
                     NVFP4_CARD_STORE_FLOAT)
    NVFP4_CARD_ENTRY("nvfp4_products", NVFP4_CARD_MANY_PARAMETERS, NVFP4_CARD_MANY_REGISTERS,
                     NVFP4_CARD_MANY_BLOCK, NVFP4_CARD_MANY_OF("p_bytes_a", "%at_a"),
                     NVFP4_CARD_MANY_OF("p_bytes_b", "%at_b"), NVFP4_CARD_MANY_PREPARE,
                     NVFP4_CARD_STORE_FLOAT);

#pragma GCC diagnostic pop
