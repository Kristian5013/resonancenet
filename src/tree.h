// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef TREE_H
#define TREE_H

#include <stddef.h>
#include <stdint.h>

// A tree of digests: what names many things by one digest, its root.
//
// The digests that a root is of are its leaves. Two of them are joined in
// a digest, as many pairs as there are, and a leaf without one beside it
// goes up as it is; and so on with what came of that, until one digest is
// left. No digest is taken twice to fill a pair, and what joins two is a
// digest of another kind than a leaf is, so two lists of leaves do not
// come to one root.

enum : size_t {
    TREE_DIGEST_BYTES = 64,
};

// A tree in the making: leaves are added one by one, and the root of
// those that were added is there to ask for after each. `leaves` is how
// many were added. Where that number has bit n set, kept[n] is the root
// of 2^n of them, which waits for as many more to be joined with; the
// leaves that came first are in the highest such place. So a tree of
// fewer than 2^32 leaves takes memory for 32 digests, and no more.
struct tree {
    uint64_t leaves;
    uint8_t kept[32][TREE_DIGEST_BYTES];
};

// A tree is begun, and a leaf is added to one that has fewer than
// 2^32 - 1: an assertion stops one more.
void tree_begin(struct tree *tree);
void tree_add(struct tree *tree, const uint8_t leaf[static TREE_DIGEST_BYTES]);

// The root of the leaves that were added, which are one at least: an
// assertion stops a tree without a leaf.
void tree_root(uint8_t root[static TREE_DIGEST_BYTES], const struct tree *tree);

#endif
