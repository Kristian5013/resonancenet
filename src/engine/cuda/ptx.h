// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CARD_PTX_H
#define CARD_PTX_H

#include "engine/card_backend.h"

#include <stddef.h>

// An entry in PTX, for the cards of the RTX 50 series: the text that the
// driver of such a card is given, written from the description of the
// entry (card_code.h).
//
// In the text what a step of the description makes is a register, named by
// the number that the description has for it: %w for a word, %d for a wide
// number, %p for what is true or false. A variable is such a register as
// well, written whenever it is set. A number that the entry declares is
// moved into its register where the entry begins, the words that a block
// shares are an array of the block, and a table is an array of the text
// that begins as its words.

enum : size_t {
    // The most bytes of a text, the zero at its end included. No step of
    // a description becomes more than 128 bytes of text: the longest is a
    // choice between two values that are true or false, 105 bytes. What a
    // text begins and ends with is fewer than 500 bytes and the name of
    // the entry. A word of a table is twelve bytes more.
    CARD_PTX_BYTES = 128 * CARD_CODE_STEPS + 12 * CARD_TABLES + 4096,
};

// Writes the text of an entry and returns the bytes of it without the zero
// at its end. `text` has room for CARD_PTX_BYTES.
size_t card_ptx(char *text, const struct card_code *code);

#endif
