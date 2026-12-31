// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "test/bench.h"
#include "tree.h"

#include <string.h>

// The root of a tree of as many leaves as a piece of the corpus has
// chunks: what joining digests costs, for each leaf.

enum : size_t {
    COUNT = 16384,
};

static uint8_t leaves[COUNT][TREE_DIGEST_BYTES];

static void root(void)
{
    struct tree tree;
    uint8_t to[TREE_DIGEST_BYTES];

    tree_begin(&tree);
    for (size_t n = 0; n < COUNT; n++) {
        tree_add(&tree, leaves[n]);
    }
    tree_root(to, &tree);
}

void bench_tree(void)
{
    for (size_t n = 0; n < COUNT; n++) {
        memset(leaves[n], (int)(n % 251), TREE_DIGEST_BYTES);
    }
    bench("the root of a tree, a leaf", root, COUNT, 0);
}
