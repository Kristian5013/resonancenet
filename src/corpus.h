// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CORPUS_H
#define CORPUS_H

#include <stddef.h>
#include <stdint.h>

// The corpus: how the bytes that the model is trained on are named.
//
// The corpus is made of parts, and a part is a string of bytes. A part is
// cut into chunks of CORPUS_CHUNK_BYTES; the last is as long as what is
// left. The digest of a part is the root of a tree whose leaves are the
// digests of its chunks, in their order. The tree is that of tree.h: two
// digests are joined, one without another beside it goes up as it is, and
// what joins two is a digest of another kind than a leaf is. The chain
// names a part by that root and by the number of its bytes.
//
// CORPUS_PIECE_CHUNKS chunks in a row, from a multiple of that number on,
// are a piece, and the last piece of a part is what is left. The digest of
// a piece is the root of the tree of its chunks, and so a node of the tree
// of its part: the root of a part is as well the root of the tree whose
// leaves are the digests of its pieces. Whoever holds the digests of the
// pieces of a part, 64 bytes for 16 MiB, checks them against the root
// once, and after that every piece that reaches it against its own, in
// whatever order they come. A piece is a power of two long, as a piece of
// BitTorrent is, by whose protocol the pieces travel.
//
// One chunk is shown to be of a part without the rest of the part: by the
// digests beside its way to the root. At every level of the tree where the
// node on the way is joined with another, that other is one of them, the
// lowest first. For a part of eight terabytes they are 33.
//
// Nothing here reads a file or keeps anything: the caller has the bytes.

enum : size_t {
    CORPUS_DIGEST_BYTES = 64,
    CORPUS_CHUNK_BYTES = 1024,
    CORPUS_PIECE_CHUNKS = 16384,
    CORPUS_PIECE_BYTES = CORPUS_CHUNK_BYTES * CORPUS_PIECE_CHUNKS,
    // The most digests beside a way: a part has fewer than 2^64 bytes, and
    // so 2^54 chunks at most.
    CORPUS_WAY_MAX = 54,
};

// How many chunks a string of `bytes` bytes is cut into, and how many
// pieces.
uint64_t corpus_chunks(uint64_t bytes);
uint64_t corpus_pieces(uint64_t bytes);

// The digest of a string of `len` bytes: the root of the tree of its
// chunks. Of the bytes of a piece it is the digest of the piece, and of
// the bytes of a part that of the part. The string has a byte at least and
// fewer than 2^32 - 1 chunks: an assertion stops any other.
void corpus_digest(uint8_t digest[static CORPUS_DIGEST_BYTES], const uint8_t *bytes, size_t len);

// The digests of the chunks of a string of `len` bytes, one after the
// other: corpus_chunks(len) of them, of CORPUS_DIGEST_BYTES each.
void corpus_digests(uint8_t *digests, const uint8_t *bytes, size_t len);

// The root of the tree that has `count` digests for its leaves, which lie
// one after the other. Of the digests of the chunks of a string it is the
// digest of the string, and of the digests of the pieces of a part that of
// the part. The leaves are one at least and fewer than 2^32 - 1: an
// assertion stops any other number.
void corpus_root(uint8_t root[static CORPUS_DIGEST_BYTES], const uint8_t *digests, size_t count);

// The digests beside the way from leaf `index` of `count`, which lie as
// corpus_root() takes them, to their root: written to `way`, the lowest
// first. Returns how many they are, which is at most the number of bits
// that count - 1 is written in. An assertion stops an index that is not
// below `count`.
//
// The way from a chunk to the root of its part is its way among the chunks
// of its piece, and after that the way of the piece among the pieces of
// the part.
size_t corpus_way(uint8_t *way, const uint8_t *digests, size_t count, size_t index);

// Whether `len` bytes are chunk `index` of a part of `bytes` bytes with
// this root. `way` holds `count` digests: those beside the way of the
// chunk, no more of them and no fewer.
//
// The root of a part does not say how long the part is. A chunk that is of
// a part is found to be of it as well with another number for `bytes`, if
// the chunk has its number and its length there too and is joined at the
// same levels on its way. So the root and the number of bytes are taken
// from the same place, where the chain names the part.
[[nodiscard]] bool corpus_proved(const uint8_t root[static CORPUS_DIGEST_BYTES], uint64_t bytes,
                                 uint64_t index, const uint8_t *chunk, size_t len,
                                 const uint8_t *way, size_t count);

#endif
