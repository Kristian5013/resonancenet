// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CARD_SPIRV_H
#define CARD_SPIRV_H

#include "engine/card_backend.h"

#include <stddef.h>
#include <stdint.h>

// An entry in SPIR-V, for the cards that Vulkan drives: the module that
// such a card is given, written from the description of the entry
// (card_code.h).

enum : size_t {
    // The most words of a module. A step of a description becomes 50
    // words at most, in all parts of a module, a word of a table 14 more,
    // and what every module begins with and declares is fewer than 8192.
    CARD_SPIRV_WORDS = 50 * CARD_CODE_STEPS + 14 * CARD_TABLES + 8192,
};

enum : uint32_t {
    // The blocks in a row of a run. A run has two dimensions of up to
    // 65535 blocks each on every card, and its blocks are numbered row by
    // row.
    CARD_VULKAN_ROW = 65535,
};

// Writes the module of an entry and returns how many words it is. `words`
// has room for CARD_SPIRV_WORDS.
//
// The description is one that card_code_take() gave and that is not given
// back yet: a module is put together in memory that is taken with the
// description.
size_t card_spirv(uint32_t *words, const struct card_code *code);

#endif
