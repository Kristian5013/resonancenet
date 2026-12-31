// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "tree.h"

#include "crypto/keccak.h"

#include <assert.h>
#include <string.h>

// The name of the digest that joins two: cSHAKE256 under it is a function
// of its own, so what joins two digests in a tree is none of the digests
// that it joins.
static const uint8_t tree_named[] = "ResonanceNet tree";

// Joins two digests of a tree. The result may be written where either
// lies.
static void tree_join(uint8_t joined[static TREE_DIGEST_BYTES],
                      const uint8_t left[static TREE_DIGEST_BYTES],
                      const uint8_t right[static TREE_DIGEST_BYTES])
{
    struct keccak sponge;

    // The name is a string of C, and the zero that ends it no part of it.
    cshake256_init(&sponge, tree_named, sizeof tree_named - 1);
    keccak_absorb(&sponge, left, TREE_DIGEST_BYTES);
    keccak_absorb(&sponge, right, TREE_DIGEST_BYTES);
    keccak_squeeze(&sponge, joined, TREE_DIGEST_BYTES);
}

void tree_begin(struct tree *tree)
{
    tree->leaves = 0;
}

void tree_add(struct tree *tree, const uint8_t leaf[static TREE_DIGEST_BYTES])
{
    uint8_t joined[TREE_DIGEST_BYTES];
    size_t level = 0;

    assert(tree->leaves < UINT32_MAX);
    // The leaf is joined with what waits in the lowest place, the result
    // with what waits above that, and so on up to the first place where
    // nothing waits.
    memcpy(joined, leaf, sizeof joined);
    for (; (tree->leaves >> level & 1) != 0; level++) {
        tree_join(joined, tree->kept[level], joined);
    }
    memcpy(tree->kept[level], joined, sizeof joined);
    tree->leaves++;
}

void tree_root(uint8_t root[static TREE_DIGEST_BYTES], const struct tree *tree)
{
    size_t level = 0;

    assert(tree->leaves != 0);
    // What waits lowest is the right of every join that is left to make,
    // and goes up as it is where nothing waits beside it.
    while ((tree->leaves >> level & 1) == 0) {
        level++;
    }
    memcpy(root, tree->kept[level], TREE_DIGEST_BYTES);
    for (level++; tree->leaves >> level != 0; level++) {
        if ((tree->leaves >> level & 1) != 0) {
            tree_join(root, tree->kept[level], root);
        }
    }
}
