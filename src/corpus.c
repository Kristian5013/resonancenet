// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "corpus.h"

#include "tree.h"
#include "crypto/keccak.h"

#include <assert.h>
#include <string.h>

// A digest here is a leaf and a root of the tree of tree.h.
static_assert((size_t)CORPUS_DIGEST_BYTES == (size_t)TREE_DIGEST_BYTES);

// The name of the digest of a chunk: cSHAKE256 under it is a function of
// its own, so the digest of a chunk is none of what joins two digests in a
// tree, and no other digest of the same bytes.
static const uint8_t corpus_named[] = "ResonanceNet chunk";

uint64_t corpus_chunks(uint64_t bytes)
{
    return bytes / CORPUS_CHUNK_BYTES + (bytes % CORPUS_CHUNK_BYTES != 0);
}

uint64_t corpus_pieces(uint64_t bytes)
{
    return bytes / CORPUS_PIECE_BYTES + (bytes % CORPUS_PIECE_BYTES != 0);
}

// The digest of one chunk. `named` is a sponge that has absorbed the name,
// from which the digest of every chunk goes on: the name is absorbed once
// for all the chunks of a string.
static void corpus_chunk(uint8_t digest[static CORPUS_DIGEST_BYTES], const struct keccak *named,
                         const uint8_t *bytes, size_t len)
{
    struct keccak sponge = *named;

    keccak_absorb(&sponge, bytes, len);
    keccak_squeeze(&sponge, digest, CORPUS_DIGEST_BYTES);
}

// The lesser of two numbers.
static size_t corpus_least(size_t one, size_t other)
{
    return one < other ? one : other;
}

// Whether a tree of `count` leaves has a level above this one: more than
// one node stands at it.
static bool corpus_above(uint64_t count, unsigned level)
{
    return (count - 1) >> level != 0;
}

void corpus_digest(uint8_t digest[static CORPUS_DIGEST_BYTES], const uint8_t *bytes, size_t len)
{
    struct keccak named;
    struct tree tree;

    cshake256_init(&named, corpus_named, sizeof corpus_named - 1);
    tree_begin(&tree);
    for (size_t at = 0; at < len; at += CORPUS_CHUNK_BYTES) {
        corpus_chunk(digest, &named, bytes + at, corpus_least(len - at, CORPUS_CHUNK_BYTES));
        tree_add(&tree, digest);
    }
    tree_root(digest, &tree);
}

void corpus_digests(uint8_t *digests, const uint8_t *bytes, size_t len)
{
    struct keccak named;

    cshake256_init(&named, corpus_named, sizeof corpus_named - 1);
    for (size_t at = 0; at < len; at += CORPUS_CHUNK_BYTES) {
        corpus_chunk(digests, &named, bytes + at, corpus_least(len - at, CORPUS_CHUNK_BYTES));
        digests += CORPUS_DIGEST_BYTES;
    }
}

void corpus_root(uint8_t root[static CORPUS_DIGEST_BYTES], const uint8_t *digests, size_t count)
{
    struct tree tree;

    tree_begin(&tree);
    for (size_t leaf = 0; leaf < count; leaf++) {
        tree_add(&tree, digests + leaf * CORPUS_DIGEST_BYTES);
    }
    tree_root(root, &tree);
}

size_t corpus_way(uint8_t *way, const uint8_t *digests, size_t count, size_t index)
{
    size_t beside = 0;

    assert(index < count);
    // At a level, a node stands for a power of two of leaves in a row, or
    // for those that are left of the last such row. The node on the way
    // has an odd number where the other stands before it, and an even one
    // where the other stands after it, if there are leaves for one.
    for (unsigned level = 0; corpus_above(count, level); level++) {
        const size_t first = ((index >> level) ^ 1) << level;

        if (first < count) {
            corpus_root(way + beside * CORPUS_DIGEST_BYTES, digests + first * CORPUS_DIGEST_BYTES,
                        corpus_least(count - first, (size_t)1 << level));
            beside++;
        }
    }
    return beside;
}

// What two digests are joined into: the root of the tree of the two.
static void corpus_join(uint8_t joined[static CORPUS_DIGEST_BYTES], const uint8_t *before,
                        const uint8_t *after)
{
    struct tree tree;

    tree_begin(&tree);
    tree_add(&tree, before);
    tree_add(&tree, after);
    tree_root(joined, &tree);
}

bool corpus_proved(const uint8_t root[static CORPUS_DIGEST_BYTES], uint64_t bytes, uint64_t index,
                   const uint8_t *chunk, size_t len, const uint8_t *way, size_t count)
{
    const uint64_t chunks = corpus_chunks(bytes);
    struct keccak named;
    uint8_t digest[CORPUS_DIGEST_BYTES];
    size_t used = 0;

    // The chunk is one of the part, and as long as that one is: every
    // chunk but the last is whole, and the last is what is left.
    if (index >= chunks ||
        len != (index + 1 < chunks ? CORPUS_CHUNK_BYTES : bytes - index * CORPUS_CHUNK_BYTES)) {
        return false;
    }
    cshake256_init(&named, corpus_named, sizeof corpus_named - 1);
    corpus_chunk(digest, &named, chunk, len);
    for (unsigned level = 0; corpus_above(chunks, level); level++) {
        const uint64_t node = index >> level;

        // The last node of a level goes up as it is where its number is
        // even: nothing stands after it.
        if ((node & 1) == 0 && node == (chunks - 1) >> level) {
            continue;
        }
        if (used == count) {
            return false;
        }
        if ((node & 1) != 0) {
            corpus_join(digest, way + used * CORPUS_DIGEST_BYTES, digest);
        } else {
            corpus_join(digest, digest, way + used * CORPUS_DIGEST_BYTES);
        }
        used++;
    }
    return used == count && memcmp(digest, root, CORPUS_DIGEST_BYTES) == 0;
}
