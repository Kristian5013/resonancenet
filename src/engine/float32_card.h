// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef FLOAT32_CARD_H
#define FLOAT32_CARD_H

#include "engine/card.h"

#include <stddef.h>
#include <stdint.h>

// The functions of float32.h on a graphics card (card.h).
//
// What a function of float32.h writes for floats in the memory of this
// machine, the function here that is named after it has a card write for
// floats in memory of its own, to the same bytes: add, square and
// square_back for the floats of a layer, norm, norm_back and turn for its
// vectors, softmax and softmax_back for rows of scores, adam for a step of
// the weights. A float lies in the memory of a card as its four bytes, the
// lowest first, at an address that is a multiple of four, and an array of
// floats is the first of the piece that is given for it. An array that is
// written may be one that is read, and overlaps it in no other way; the
// four arrays of float32_card_adam() overlap in no way at all, and the
// scales of vectors overlap nothing that is written with them or beside
// them.
//
// A call starts a program and does not wait for the card. The floats are
// there when a function that waits for it has returned true: card_wait(),
// or the card_read() that fetches them. The functions return false if the
// card has failed, and from then on. They call its driver, which allocates
// memory of its own; what they use of the stack themselves is less than
// 32 KiB.
[[nodiscard]] bool float32_card_add(struct card *card, struct card_memory sums,
                                    struct card_memory a, struct card_memory b, size_t count);
[[nodiscard]] bool float32_card_square(struct card *card, struct card_memory squares,
                                       struct card_memory values, size_t count);
[[nodiscard]] bool float32_card_square_back(struct card *card, struct card_memory back,
                                            struct card_memory values,
                                            struct card_memory gradients, size_t count);

// float32_add() of one float of every row with a number, where the float
// lies: of each of `rows` rows of `length` floats the one whose place in
// the row `at` has, a number of 32 bits below `length` for each row, the
// lowest byte first, at an address that is a multiple of four. So what a
// model said of the token that follows becomes the gradient of that.
[[nodiscard]] bool float32_card_add_at(struct card *card, struct card_memory floats,
                                       struct card_memory at, size_t rows, size_t length,
                                       float value);

// Writes `rows` sums of rows of `length` floats: each begins as nothing,
// and the rows of `values` that are its own are added to it one after
// another by float32_add(), the row to the sum. `values` has `added` rows,
// and `order` the numbers of the rows that are added, `added` numbers of
// 32 bits below that, those of one sum after those of another; `starts`
// has for each sum where its numbers begin there, and one number more at
// the end, which is `added`. So the gradients of the places of a text come
// to those of its tokens. The sums overlap none of the other arrays.
[[nodiscard]] bool float32_card_add_rows(struct card *card, struct card_memory sums,
                                         struct card_memory values, struct card_memory order,
                                         struct card_memory starts, size_t rows, size_t length,
                                         size_t added);

// float32_norm() for `rows` vectors of `length` floats, one after
// another: `normed` and `values` are pieces for the floats of all of them,
// and `scales` is one for a float of every vector, or a piece of no bytes
// where no scales are asked for. length is from 1 to FLOAT32_LENGTH_MAX.
[[nodiscard]] bool float32_card_norm(struct card *card, struct card_memory normed,
                                     struct card_memory scales, struct card_memory values,
                                     size_t rows, size_t length);

// float32_norm_back() for such vectors: `back`, `normed` and `gradients`
// are pieces for all their floats, and `scales` is one for a float of
// every vector.
[[nodiscard]] bool float32_card_norm_back(struct card *card, struct card_memory back,
                                          struct card_memory normed, struct card_memory scales,
                                          struct card_memory gradients, size_t rows,
                                          size_t length);

// float32_turn() for such vectors: `turned` and `values` are pieces for
// all their floats. length is a multiple of FLOAT32_HEAD, and period is
// not zero.
[[nodiscard]] bool float32_card_turn(struct card *card, struct card_memory turned,
                                     struct card_memory values, size_t rows, size_t length,
                                     uint64_t first, size_t period, bool back);

// float32_softmax() for `rows` rows of `length` scores, one after another:
// `shares` and `scores` are pieces for the floats of all of them. length is
// from 1 to FLOAT32_ROW_MAX, and power from -64 to 64.
[[nodiscard]] bool float32_card_softmax(struct card *card, struct card_memory shares,
                                        struct card_memory scores, size_t rows, size_t length,
                                        int power, bool causal);

// float32_softmax_back() for such rows: `back`, `shares` and `gradients`
// are pieces for all their floats.
[[nodiscard]] bool float32_card_softmax_back(struct card *card, struct card_memory back,
                                             struct card_memory shares,
                                             struct card_memory gradients, size_t rows,
                                             size_t length, int power, bool causal);

[[nodiscard]] bool float32_card_adam(struct card *card, struct card_memory weights,
                                     struct card_memory first, struct card_memory second,
                                     struct card_memory gradients, size_t count, float rate,
                                     float first_part, float second_part, float floor);

#endif
