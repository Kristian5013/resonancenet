// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "tree.h"

#include "crypto/bytes.h"
#include "crypto/keccak.h"
#include "test/check.h"
#include "test/suites.h"
#include "test/tree_vectors.h"

#include <string.h>

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

enum : size_t {
    TREES = COUNT(tree_vectors),
    DIGEST = 64,
    // Every output of a call is followed by this many bytes that hold
    // UNWRITTEN before it. One that no longer does was written by mistake.
    GUARD = 16,
};

enum { UNWRITTEN = 0x5c };

static bool unwritten(const uint8_t *bytes, size_t len)
{
    return all_bytes(bytes, len, UNWRITTEN);
}

// What joins two digests of a tree, by the words of tree.h: cSHAKE256
// under the name of a tree, over the one and then the other.
static void joined(uint8_t to[static DIGEST], const uint8_t *left, const uint8_t *right)
{
    static const uint8_t name[] = "ResonanceNet tree";
    struct keccak sponge;

    cshake256_init(&sponge, name, sizeof name - 1);
    keccak_absorb(&sponge, left, DIGEST);
    keccak_absorb(&sponge, right, DIGEST);
    keccak_squeeze(&sponge, to, DIGEST);
}

// Leaf n of the trees of the tests, as tree_vectors.py makes it.
static void leaf(uint8_t to[static DIGEST], uint32_t n)
{
    static const char label[] = "ResonanceNet tree test leaf";
    uint8_t named[sizeof label - 1 + 4];

    memcpy(named, label, sizeof label - 1);
    store32_le(named + sizeof label - 1, n);
    shake256(to, DIGEST, named, sizeof named);
}

static void run_root_of_none(void *argument)
{
    struct tree tree;
    uint8_t root[DIGEST];

    (void)argument;
    tree_begin(&tree);
    tree_root(root, &tree);
}

static void run_add(void *argument)
{
    const uint8_t digest[DIGEST] = {0};

    tree_add(argument, digest);
}

// The roots of the model, and the places of a tree that so few leaves do
// not reach.
static void test_trees(void)
{
    // The tree lies up against memory that may not be touched: a digest
    // that is kept beyond its last place ends the tests.
    struct check_piece piece = check_piece(sizeof(struct tree), false);
    struct tree *tree = (struct tree *)(void *)piece.at;
    uint8_t expected[DIGEST];
    uint8_t root[DIGEST + GUARD];
    uint8_t digest[DIGEST];
    uint8_t other[DIGEST];
    size_t seen = 0;
    uint32_t added = 0;

    // One tree that grows: its root after every number of leaves that
    // the model has the answer for, asked for twice.
    tree_begin(tree);
    while (seen < TREES) {
        leaf(digest, added);
        tree_add(tree, digest);
        added++;
        CHECK(tree->leaves == added);
        if (tree_vectors[seen].leaves != added) {
            continue;
        }
        CHECK(unhex(expected, sizeof expected, tree_vectors[seen].root) ==
              sizeof expected);
        for (int again = 0; again < 2; again++) {
            memset(root, UNWRITTEN, sizeof root);
            tree_root(root, tree);
            CHECK(unwritten(root + DIGEST, GUARD));
            CHECK_BYTES(root, expected, sizeof expected);
        }
        seen++;
    }
    CHECK(added == 1000);

    // A tree that is begun again holds nothing of the one before it.
    for (size_t v = 0; v < TREES && tree_vectors[v].leaves <= 65; v++) {
        tree_begin(tree);
        CHECK(tree->leaves == 0);
        for (uint32_t n = 0; n < tree_vectors[v].leaves; n++) {
            leaf(digest, n);
            tree_add(tree, digest);
        }
        tree_root(root, tree);
        CHECK(unhex(expected, sizeof expected, tree_vectors[v].root) == sizeof expected);
        CHECK_BYTES(root, expected, sizeof expected);
    }
    // One leaf is its own root, and two are joined, the first on the left.
    tree_begin(tree);
    leaf(digest, 0);
    tree_add(tree, digest);
    tree_root(root, tree);
    CHECK_BYTES(root, digest, sizeof digest);
    leaf(other, 1);
    tree_add(tree, other);
    tree_root(root, tree);
    joined(expected, digest, other);
    CHECK_BYTES(root, expected, sizeof expected);
    joined(expected, other, digest);
    CHECK(memcmp(root, expected, sizeof expected) != 0);

    // The high places, which leaves reach after millions of them: a tree
    // is put together as tree.h says that one is kept. A leaf that comes
    // to 2^31 - 1 others is joined with what waits in every place below
    // the last, from the lowest up, and the result waits in the last.
    for (uint32_t level = 0; level < 32; level++) {
        leaf(tree->kept[level], 1000 + level);
    }
    tree->leaves = 0x7fffffff;
    leaf(digest, 2000);
    memcpy(expected, digest, sizeof expected);
    for (uint32_t level = 0; level < 31; level++) {
        joined(expected, tree->kept[level], expected);
    }
    tree_add(tree, digest);
    CHECK(tree->leaves == 0x80000000);
    CHECK_BYTES(tree->kept[31], expected, sizeof expected);
    tree_root(root, tree);
    CHECK_BYTES(root, expected, sizeof expected);

    // The root of a tree with something in every place, and of one with
    // something in three of them: what waits lowest is on the right of
    // what waits above it.
    for (uint32_t level = 0; level < 32; level++) {
        leaf(tree->kept[level], 3000 + level);
    }
    tree->leaves = 0xffffffff;
    memcpy(expected, tree->kept[0], sizeof expected);
    for (uint32_t level = 1; level < 32; level++) {
        joined(expected, tree->kept[level], expected);
    }
    tree_root(root, tree);
    CHECK_BYTES(root, expected, sizeof expected);
    tree->leaves = 0x80000021;
    joined(expected, tree->kept[5], tree->kept[0]);
    joined(expected, tree->kept[31], expected);
    tree_root(root, tree);
    CHECK_BYTES(root, expected, sizeof expected);
    tree->leaves = 0x80000000;
    tree_root(root, tree);
    CHECK_BYTES(root, tree->kept[31], DIGEST);

    // A tree takes fewer than 2^32 leaves, and one without a leaf has no
    // root: an assertion stops the leaf too many, and the question.
    tree->leaves = 0xfffffffe;
    CHECK(!check_aborts(run_add, tree));
    tree_add(tree, digest);
    CHECK(tree->leaves == 0xffffffff);
    CHECK_BYTES(tree->kept[0], digest, sizeof digest);
    CHECK(check_aborts(run_add, tree));
    CHECK(check_aborts(run_root_of_none, nullptr));
    check_piece_free(&piece);
}

void test_tree(void)
{
    // The number of tree.h, written here once more.
    CHECK(TREE_DIGEST_BYTES == 64);
    test_trees();
}
