// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef MODEL_CARD_H
#define MODEL_CARD_H

#include "engine/card.h"
#include "engine/model.h"
#include "engine/nvfp4_card.h"

#include <stddef.h>
#include <stdint.h>

// The model of model.h on a graphics card (card.h): its way forward, its
// way back and its matrices from its weights, with everything that they
// read and write in the memory of the card, to the bytes that the
// processor computes. A card gets there sooner, and nothing passes through
// the processor on the way but the tokens.
//
// What a function of model.h writes for arrays in the memory of this
// machine, the function here that is named after it has a card write for
// pieces of its own memory: floats as their four bytes, the lowest first,
// at an address that is a multiple of four, and the matrices of a model
// as nvfp4_card.h keeps matrices, each with its exponent. The steps are
// those of model.h, and so are the limits of a shape and of a run.
//
// A call starts programs and does not wait for the card. What they write
// is there when a function that waits for it has returned true:
// card_wait(), or the card_read() that fetches it. No two pieces that a
// call is given overlap. The functions return false if the card has
// failed, and from then on. They call its driver, which allocates memory
// of its own; what they use of the stack themselves is less than 32 KiB.

// The matrices of a block and of a model on a card, each as the terms that
// its kind has, with the sizes that model.h gives them.
struct model_card_block {
    struct nvfp4_card_matrices query[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices key[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices value[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices read[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices first[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices second[MODEL_TERMS_MAX];
};

struct model_card {
    struct model_shape shape;
    struct nvfp4_card_matrices embedding[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices output[MODEL_TERMS_MAX];
    // shape.blocks blocks.
    struct model_card_block *blocks;
};

// A float for every weight of a model on a card, each matrix as its
// vectors one after another: the weights, and their gradients.
struct model_card_block_floats {
    struct card_memory query;
    struct card_memory key;
    struct card_memory value;
    struct card_memory read;
    struct card_memory first;
    struct card_memory second;
};

struct model_card_floats {
    struct card_memory embedding;
    struct card_memory output;
    // shape.blocks blocks.
    const struct model_card_block_floats *blocks;
};

// The bytes that the matrices of a model of a shape take on a card, and
// those of a float for each of its weights.
[[nodiscard]] size_t model_card_bytes(const struct model_shape *shape);
[[nodiscard]] size_t model_card_floats_bytes(const struct model_shape *shape);

// Lays the matrices of a model out in a piece of the memory of a card that
// has model_card_bytes() bytes at a multiple of 64, and floats for its
// weights in one of model_card_floats_bytes() bytes. The caller sets the
// shape of the model, which is valid, and the blocks; of the floats the
// blocks are written to the array that is given, which has as many.
void model_card_lay(struct model_card *model, struct card_memory memory);
void model_card_floats_lay(struct model_card_floats *floats,
                           struct model_card_block_floats *blocks,
                           const struct model_shape *shape, struct card_memory memory);

// model_set() on a card: starts the computation of the matrices of a model
// from its weights. `memory` is model_card_set_bytes() bytes of the card
// at a multiple of 64, which the programs work in.
[[nodiscard]] size_t model_card_set_bytes(const struct model_shape *shape);
[[nodiscard]] bool model_card_set(struct card *card, const struct model_card *model,
                                  const struct model_card_floats *weights,
                                  struct card_memory memory);

// model_forward() on a card. `tokens` are in the memory of this machine,
// as there. `shares` is a piece for shape.tokens floats of every place,
// `vectors` one for the vectors of all places shape.blocks + 1 times, and
// `memory` is model_card_forward_bytes() bytes at a multiple of 64.
[[nodiscard]] size_t model_card_forward_bytes(const struct model_shape *shape, size_t sequences,
                                              size_t context);
[[nodiscard]] bool model_card_forward(struct card *card, struct card_memory shares,
                                      struct card_memory vectors, const struct model_card *model,
                                      const uint32_t *tokens, size_t sequences, size_t context,
                                      struct card_memory memory);

// model_back() on a card: starts the computation of the gradient of every
// weight. `tokens` and `targets` are in the memory of this machine;
// `shares` and `vectors` are what model_card_forward() wrote for the
// tokens, and the shares are not kept: the programs work in their memory.
// `memory` is model_card_back_bytes() bytes of the card at a multiple of
// 64, and `spare` is model_card_back_spare() numbers of 32 bits in the
// memory of this machine, which the function works in.
[[nodiscard]] size_t model_card_back_bytes(const struct model_shape *shape, size_t sequences,
                                           size_t context);
[[nodiscard]] size_t model_card_back_spare(const struct model_shape *shape, size_t sequences,
                                           size_t context);
[[nodiscard]] bool model_card_back(struct card *card, const struct model_card_floats *gradients,
                                   const struct model_card *model, const uint32_t *tokens,
                                   const uint32_t *targets, struct card_memory shares,
                                   struct card_memory vectors, size_t sequences, size_t context,
                                   const uint8_t key[static NVFP4_KEY_BYTES],
                                   struct card_memory memory, uint32_t *spare);

#endif
