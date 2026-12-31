// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef NVFP4_CARD_H
#define NVFP4_CARD_H

#include "engine/card.h"
#include "engine/nvfp4.h"

#include <stddef.h>
#include <stdint.h>

// The products of nvfp4.h on a graphics card (card.h), which multiplies
// many times as fast as a processor and returns the same bytes. The
// matrices lie in the memory of the card, and so do the results: what a
// model computes from them next, it computes there.
//
// These functions return false if the card has failed, and from then on.
// They call its driver, which allocates memory of its own; what they use
// of the stack themselves is less than 32 KiB.

// The vectors that a card keeps together: a matrix takes memory there as
// if the number of its vectors were a multiple of this.
enum : size_t { NVFP4_CARD_VECTORS = 32 };

// The most vectors of a matrix that a card multiplies. A card numbers
// them in 32 bits, on to the end of a block of 64.
enum : size_t { NVFP4_CARD_ROWS_MAX = UINT32_MAX - 63 };

// A matrix in the memory of a card.
struct nvfp4_card {
    // At least nvfp4_card_bytes() bytes of the card. They hold what the
    // two arrays of a matrix hold, in the order in which the card reads
    // it.
    struct card_memory memory;
    size_t rows;
    size_t length;
    int exponent;
};

// The bytes that a matrix takes in the memory of a card.
static inline size_t nvfp4_card_bytes(size_t rows, size_t length)
{
    const size_t kept = (rows + NVFP4_CARD_VECTORS - 1) / NVFP4_CARD_VECTORS * NVFP4_CARD_VECTORS;

    return nvfp4_elements_bytes(kept, length) + nvfp4_scales_bytes(kept, length);
}

// Copies a valid matrix to a card. The caller sets the memory, which has
// at least nvfp4_card_bytes() bytes for the matrix; the sizes and the
// exponent are written.
[[nodiscard]] bool nvfp4_card_put(struct card *card, struct nvfp4_card *to,
                                  const struct nvfp4 *matrix);

// Copies a matrix from a card. The caller sets the arrays and the two
// sizes, which are those of the matrix on the card; the exponent is
// written.
[[nodiscard]] bool nvfp4_card_get(struct card *card, struct nvfp4 *matrix,
                                  const struct nvfp4_card *from);

// Starts the computation of what nvfp4_sums() computes, from two matrices
// of one length on a card, of NVFP4_CARD_ROWS_MAX vectors each at most,
// into memory of that card: a->rows * b->rows integers of 64 bits, the
// lowest byte first, at an address that is a multiple of eight. The memory
// is none that a matrix lies in.
//
// The call does not wait for the card. The sums are there when a function
// that waits for it has returned true: card_wait(), or the card_read()
// that fetches them.
[[nodiscard]] bool nvfp4_card_sums(struct card *card, struct card_memory sums,
                                   const struct nvfp4_card *a, const struct nvfp4_card *b);

// The same for what nvfp4_product() computes: a->rows * b->rows floats, at
// an address that is a multiple of four.
[[nodiscard]] bool nvfp4_card_product(struct card *card, struct card_memory product,
                                      const struct nvfp4_card *a, const struct nvfp4_card *b);

// Matrices of one shape in the memory of a card, one after another, each
// laid out as nvfp4_card_put() lays a matrix out, with their exponents in
// the memory of the card as well. So a card multiplies matrices whose
// exponents the processor has never seen, as those are that the card has
// made of floats itself; and many small products, as the heads of a model
// have them, are one program on the card.
struct nvfp4_card_matrices {
    // At least count * nvfp4_card_bytes() bytes.
    struct card_memory memory;
    // The exponent of each matrix: count numbers of 32 bits with a sign,
    // the lowest byte first, at an address that is a multiple of four.
    struct card_memory exponents;
    size_t count;
    size_t rows;
    size_t length;
};

// Copies a valid matrix to a card as number `index` of such matrices,
// whose sizes it has, with its exponent; and copies that matrix from a
// card. The caller sets the arrays and the two sizes of a matrix that is
// fetched; its exponent is written.
[[nodiscard]] bool nvfp4_card_put_at(struct card *card, const struct nvfp4_card_matrices *to,
                                     size_t index, const struct nvfp4 *matrix);
[[nodiscard]] bool nvfp4_card_get_at(struct card *card, struct nvfp4 *matrix,
                                     const struct nvfp4_card_matrices *from, size_t index);

// Starts the computation of what nvfp4_product() computes for each matrix
// of `a` with the matrix of `b` that has its number: a->count times
// a->rows * b->rows floats, one product after another, at an address that
// is a multiple of four. The two have as many matrices, of one length and
// of NVFP4_CARD_ROWS_MAX vectors each at most, and the memory is none that
// a matrix or an exponent lies in. The call does not wait for the card.
[[nodiscard]] bool nvfp4_card_products(struct card *card, struct card_memory product,
                                       const struct nvfp4_card_matrices *a,
                                       const struct nvfp4_card_matrices *b);

// The matrices of floats. What nvfp4.h writes for floats in the memory of
// this machine, a card writes for floats in memory of its own, to the same
// bytes, for `count` arrays of floats at a time, one after another: the
// matrices of the heads of a model are made by one program. The floats lie
// at an address that is a multiple of four, as the four bytes of each, the
// lowest first, and a matrix has NVFP4_CARD_ROWS_MAX vectors at most. These
// calls do not wait for the card either.

// The exponents first, which every other number of a matrix depends on:
// starts the computation of the exponent that nvfp4_quantize() gives the
// matrix of each of `count` arrays of `floats` floats, which is that of
// the other two functions for floats as well, into `exponents`. `floats`
// is not zero, and `spare` is nvfp4_card_exponents_bytes() bytes of the
// card at a multiple of four, which the programs work in: none that the
// floats or the exponents lie in.
[[nodiscard]] size_t nvfp4_card_exponents_bytes(size_t count, size_t floats);
[[nodiscard]] bool nvfp4_card_exponents(struct card *card, struct card_memory exponents,
                                        struct card_memory values, size_t count, size_t floats,
                                        struct card_memory spare);

// Starts the computation of the matrices that nvfp4_quantize() writes for
// the floats, to->count arrays of to->rows * to->length of them. The
// exponents of `to` are those that nvfp4_card_exponents() computes for the
// floats: a caller that makes more than one matrix of the same floats has
// them computed once. With `turned` the floats of a matrix are its vectors
// the other way round: to->length vectors of to->rows floats, element j of
// vector i of the matrix being float i of vector j. The memory of the
// matrices is at a multiple of four, and none that the floats or the
// exponents lie in.
[[nodiscard]] bool nvfp4_card_quantize(struct card *card, const struct nvfp4_card_matrices *to,
                                       struct card_memory values, bool turned);

// The same for the matrices that nvfp4_quantize_transposable() writes: the
// vectors of a matrix and their length are multiples of NVFP4_GROUP, the
// vectors NVFP4_LENGTH_MAX at most.
[[nodiscard]] bool nvfp4_card_quantize_transposable(struct card *card,
                                                    const struct nvfp4_card_matrices *to,
                                                    struct card_memory values);

// The same for the matrices that nvfp4_quantize_random() writes under a
// key: matrix m of them under the number `number` + m * `step`, so that
// the matrices of one call are wrong independently of each other where
// `step` is not zero.
[[nodiscard]] bool nvfp4_card_quantize_random(struct card *card,
                                              const struct nvfp4_card_matrices *to,
                                              struct card_memory values, bool turned,
                                              const uint8_t key[static NVFP4_KEY_BYTES],
                                              uint64_t number, uint64_t step);

// Starts the computation of the transposes that nvfp4_transpose() writes
// for matrices whose transposes are matrices, as those are that
// nvfp4_card_quantize_transposable() made: `to` has the sizes of `from`
// the other way round, memory of its own, and for its exponents the memory
// of those of `from`, since a transpose has the exponent of its matrix.
[[nodiscard]] bool nvfp4_card_transpose(struct card *card, const struct nvfp4_card_matrices *to,
                                        const struct nvfp4_card_matrices *from);

// Starts the computation of what nvfp4_values() writes for each of the
// matrices, one after another: the floats that their values are, by the
// vectors of a matrix, or with `turned` by its vectors the other way
// round, as nvfp4_card_quantize() reads them.
[[nodiscard]] bool nvfp4_card_values(struct card *card, struct card_memory values,
                                     const struct nvfp4_card_matrices *from, bool turned);

// The same for chosen vectors of one matrix: `chosen` of them, one after
// another, each the vector whose number `which` has for it, a number of
// 32 bits below the vectors of the matrix, the lowest byte first, at an
// address that is a multiple of four. So the vectors of the tokens of a
// text are looked up. The floats overlap neither the numbers nor the
// matrix and its exponent.
[[nodiscard]] bool nvfp4_card_values_of(struct card *card, struct card_memory values,
                                        const struct nvfp4_card_matrices *from,
                                        struct card_memory which, size_t chosen);

#endif
