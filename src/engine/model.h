// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef MODEL_H
#define MODEL_H

#include "engine/nvfp4.h"

#include <stddef.h>
#include <stdint.h>

// The model of text that the engine trains and runs: from the tokens
// before a place it says which token is likely to follow there. This is
// its way forward, from tokens to what the model says, and its way back,
// from what it said to the gradients of its weights, on the processor.
// Every result is defined to the bit, by the operations of nvfp4.h and of
// float32.h in the order that is given below, and every machine returns
// the same bytes.
//
// A model is matrices of the format: one with a vector of `width` numbers
// for every token, then `blocks` blocks of six matrices each, and one that
// turns a vector into a score for every token. Every place of a sequence
// has a vector of `width` floats. It starts as the vector of the token at
// the place, each half of each block adds to it, and after the last block
// it gives the scores of the tokens that may follow.
//
// The first half of a block is attention: a place reads from itself and
// from the places before it, in width / 64 heads of 64 numbers each. The
// second half computes on what was read, with two matrices and the square
// of what is above zero between them. What goes into either half is first
// divided by its root mean square.
//
// The functions allocate no memory and use less than 32 KiB of stack.

enum : size_t {
    // The numbers of a head of attention.
    MODEL_HEAD = 64,
    // The terms that a place has at most.
    MODEL_TERMS_MAX = 2,
    // The limits of a shape. A width, a hidden width, a number of tokens
    // and a context are multiples of MODEL_HEAD.
    MODEL_WIDTH_MAX = (size_t)1 << 16,
    MODEL_HIDDEN_MAX = (size_t)1 << 19,
    MODEL_TOKENS_MAX = (size_t)1 << 19,
    MODEL_BLOCKS_MAX = (size_t)1 << 16,
    // The most places that are computed at a time, in all sequences
    // together.
    MODEL_PLACES_MAX = (size_t)1 << 19,
};

// Where the numbers of a model are in the format: its matrices, and what
// is multiplied with them and with each other on the way. A place has one
// term, or two: then the second is a matrix of what the first left of the
// numbers, and a product with the place is taken with both and added up.
enum model_kind {
    // The matrices: the vectors of the tokens, the six of a block, and the
    // one that gives the scores of the tokens.
    MODEL_EMBEDDING,
    MODEL_QUERY,
    MODEL_KEY,
    MODEL_VALUE,
    MODEL_READ,
    MODEL_FIRST,
    MODEL_SECOND,
    MODEL_OUTPUT,
    // What the first half of a block is given, and of each head the
    // queries, the keys, the shares and the values.
    MODEL_GIVEN,
    MODEL_QUERIES,
    MODEL_KEYS,
    MODEL_SHARES,
    MODEL_VALUES,
    // What the heads read, what the second half is given, the squares,
    // and what the last matrix is given.
    MODEL_READING,
    MODEL_GIVEN_AGAIN,
    MODEL_SQUARES,
    MODEL_GIVEN_LAST,
    // What training brings back, wherever the way back multiplies it.
    MODEL_GRADIENTS,
    MODEL_KINDS,
};

struct model_shape {
    // The tokens that the model tells apart.
    size_t tokens;
    // The numbers of the vector of a place, and of what stands between the
    // two matrices of the second half of a block.
    size_t width;
    size_t hidden;
    size_t blocks;
    // The terms of each kind of place: 1 or 2.
    uint8_t terms[MODEL_KINDS];
};

// Whether a shape is within the limits.
[[nodiscard]] bool model_shape_valid(const struct model_shape *shape);

// The matrices of a block, each as the terms that its kind has. A matrix
// is given by its vectors, as nvfp4.h multiplies: one vector for each
// number that it writes.
struct model_block {
    // What a place asks, what it answers to and what it gives: `width`
    // vectors of `width` each.
    struct nvfp4 query[MODEL_TERMS_MAX];
    struct nvfp4 key[MODEL_TERMS_MAX];
    struct nvfp4 value[MODEL_TERMS_MAX];
    // What the heads read goes through this one: `width` vectors of
    // `width`.
    struct nvfp4 read[MODEL_TERMS_MAX];
    // The two of the second half: `hidden` vectors of `width`, then
    // `width` vectors of `hidden`.
    struct nvfp4 first[MODEL_TERMS_MAX];
    struct nvfp4 second[MODEL_TERMS_MAX];
};

struct model {
    struct model_shape shape;
    // `tokens` vectors of `width`: the vector of each token.
    struct nvfp4 embedding[MODEL_TERMS_MAX];
    // `tokens` vectors of `width`: the score of each token.
    struct nvfp4 output[MODEL_TERMS_MAX];
    // shape.blocks blocks.
    struct model_block *blocks;
};

// Whether a model is one that the way forward takes: its shape is valid,
// every matrix has the sizes that the shape gives it, the terms of the
// embedding are valid matrices and those of every other matrix are
// transposable, as nvfp4.h says.
[[nodiscard]] bool model_valid(const struct model *model);

// The bytes of memory that model_forward() works in, for `sequences`
// sequences of `context` tokens each.
[[nodiscard]] size_t model_forward_bytes(const struct model_shape *shape, size_t sequences,
                                         size_t context);

// Computes what a valid model says of `sequences` sequences of `context`
// tokens each, which are given one sequence after another. `context` is a
// multiple of MODEL_HEAD, and the places of all sequences together are at
// most MODEL_PLACES_MAX. A token is below shape.tokens.
//
// `shares` is written with shape.tokens floats for every place: the share
// of each token in what the model expects to follow the tokens of the
// sequence up to that place. `vectors` is written with the vectors of all
// places, `width` floats each, shape.blocks + 1 times: as they go into
// each block, and as they come out of the last. `memory` is
// model_forward_bytes() bytes that are aligned as memory for any object
// is; nothing is read from them before it is written.
//
// The steps, with n the places of all sequences. To quantize floats is to
// write the matrix nearest to them whose transpose is a matrix as well,
// nvfp4_quantize_transposable(), and with a second term another such
// matrix of the floats less the values of the first, by float32_add().
// The product of two places is nvfp4_product() of their matrices. With
// more terms it is that of each term of the first place with each term of
// the second, every term of the second with one of the first before any
// with the next, each product added to the sum of those before it by
// float32_add().
//
// - The vector of a place is the vector that the embedding has for its
//   token, the values of the first term plus those of the second.
// - In each block the vectors go through float32_norm() and are
//   quantized as n vectors of `width`. Their products with the query, the
//   key and the value matrix are the queries, the keys and the values, n
//   vectors of `width` each. The queries and the keys are turned by
//   float32_turn(), each by the place that it has in its sequence, from
//   zero on.
// - For each sequence and each head, which has the numbers 64h to
//   64h + 63 of every vector: the queries, the keys and the values of the
//   head are quantized, each as `context` vectors of 64. The product of
//   the queries and the keys is the scores, of every place for every
//   place. float32_softmax() with the power -3 and `causal` makes them the
//   shares, which are quantized as `context` vectors of `context`. Their
//   product with the transposes of the values, 64 vectors of `context`
//   by nvfp4_transpose(), is what the head reads at every place.
// - What all heads read is quantized as n vectors of `width`. Its product
//   with the read matrix is added to the vectors by float32_add().
// - The vectors go through float32_norm() again and are quantized. Their
//   product with the first matrix, n vectors of `hidden`, goes through
//   float32_square() and is quantized, and the product of that with the
//   second matrix is added to the vectors.
// - After the last block the vectors go through float32_norm() and are
//   quantized. Their product with the output matrix is the scores of the
//   tokens, and float32_softmax() with the power 0 makes them the shares.
//
// Sequences are computed alike in whatever order they are given. A matrix
// shares each scale among sixteen of its vectors and has one exponent for
// all its numbers, so what is written for a place depends, a little, on
// the places that share its scales, later ones among them, and on the
// largest numbers of the other sequences.
void model_forward(float *shares, float *vectors, const struct model *model,
                   const uint32_t *tokens, size_t sequences, size_t context, void *memory);

// A float for every weight of a model, each matrix as its vectors one
// after another: the weights that are kept exactly while a model is
// trained, and their gradients.
struct model_block_floats {
    float *query;
    float *key;
    float *value;
    float *read;
    float *first;
    float *second;
};

struct model_floats {
    float *embedding;
    float *output;
    // shape.blocks blocks.
    const struct model_block_floats *blocks;
};

// Writes the matrices of a model from its weights. The caller sets the
// shape, and the arrays and the two sizes of every term of every matrix.
// The embedding is the matrix nearest to its weights, nvfp4_quantize(),
// and every other matrix the nearest whose transpose is a matrix as well,
// nvfp4_quantize_transposable(); a second term is such a matrix of the
// weights less the values of the first, by float32_add(). The model is
// valid then. `memory` is as many floats as the largest matrix has
// weights, which a model with a second term needs.
void model_set(struct model *model, const struct model_floats *weights, float *memory);

// The bytes of memory that model_back() works in.
[[nodiscard]] size_t model_back_bytes(const struct model_shape *shape, size_t sequences,
                                      size_t context);

// The way back: writes the gradient of every weight of a valid model, how
// much the loss changes with it. The loss is the sum, over all places, of
// minus the natural logarithm of the share that the model gave the token
// in `targets` for the place: the token that follows there. `tokens`,
// `sequences` and `context` are those of model_forward(), and `shares`
// and `vectors` are what it wrote. `key` decides how gradients are
// rounded: one key gives one result, and a step of training takes a key
// of its own. `memory` is model_back_bytes() bytes, aligned as memory for
// any object is.
//
// The steps. A gradient is quantized at random: with one term by
// nvfp4_quantize_random() under the key and a number that is given below,
// and with two terms as the matrix nearest to it, nvfp4_quantize(), and
// then at random what that leaves of it. Floats that are given as r
// vectors of l are quantized as they are, or the other way round: as l
// vectors of r, element j of vector i as element i of vector j.
//
// - The gradient of the scores of the tokens is the shares, less one at
//   the token of `targets`, by float32_add().
// - The way back through the product of a matrix of the model with what
//   it was given, from the gradient of the product, which is n vectors of
//   as many floats as the matrix has vectors. The gradient of the matrix
//   is the product of that gradient, quantized the other way round, with
//   the transposes of the terms of what was given. The gradient of what
//   was given is the product of that gradient, quantized as it is, with
//   the transposes of the terms of the matrix.
// - So through the output matrix, and float32_norm_back() of the
//   gradient of what it was given is the gradient of the vectors that
//   come out of the last block.
// - A block is computed again from the vectors that went into it, and
//   the way back goes through its second half first. Through the second
//   matrix; float32_square_back(); through the first matrix; and
//   float32_norm_back() of that, added to the gradient of the vectors
//   that come out, is the gradient of the vectors between the halves.
// - Then through the read matrix, to the gradient of what the heads
//   read. For each sequence and each head, with the queries, keys, shares
//   and values that the head has on the way forward, and with d the
//   gradient of what it read, `context` vectors of 64: the gradient of
//   the shares is the product of d, quantized as it is, with the values;
//   that of the values is the product of the transposes of the shares
//   with d, quantized the other way round. float32_softmax_back() with
//   the power -3 and `causal` makes the gradient of the shares that of
//   the scores. That of the queries is the product of it, quantized as it
//   is, with the transposes of the keys, and that of the keys the product
//   of it, quantized the other way round, with the transposes of the
//   queries.
// - The gradients of the queries and of the keys of all heads are turned
//   back by float32_turn(). Through the query, the key and the value
//   matrix; the three gradients of what they were given are added up in
//   this order, and float32_norm_back() of the sum, added to the gradient
//   of the vectors between the halves, is that of the vectors that go
//   into the block.
// - The gradient of the vector of a token is the sum of those of the
//   places where the token stands, added up in the order of the places.
//
// The number under which a gradient is quantized at random is
// block * 2^40 + part * 2^8 + which. `block` is the number of the block,
// from zero, and for the output matrix the number of blocks. `part` is
// zero for a product with a matrix of the model, and one more than
// sequence * heads + head within a head. `which` is, as the gradient is
// and the other way round: 0 and 1 for the second matrix and for the
// output matrix, 2 and 3 for the first, 4 and 5 for the read matrix, 6
// and 7 for the query, 8 and 9 for the key, 10 and 11 for the value
// matrix; and within a head 0 and 1 for what it read, 2 and 3 for its
// scores.
void model_back(const struct model_floats *gradients, const struct model *model,
                const uint32_t *tokens, const uint32_t *targets, const float *shares,
                const float *vectors, size_t sequences, size_t context,
                const uint8_t key[static NVFP4_KEY_BYTES], void *memory);

#endif
