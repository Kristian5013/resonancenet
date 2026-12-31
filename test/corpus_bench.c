// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "corpus.h"
#include "test/bench.h"

#include <stdlib.h>
#include <string.h>

// What a node does with the corpus: the digest of a piece that reached
// it, the digests of the pieces of a part against the root of the part,
// and a chunk shown to be of a part. The part is one of eight terabytes:
// 476 838 pieces, of which one has bytes here and the others only a
// digest, and a chunk of it has 33 digests beside its way.

enum : size_t {
    PIECES = 476838,
    PIECE = 7,
    CHUNK = 12345,
};

static uint8_t *bytes;
static uint8_t *leaves;
static uint8_t *table;
static uint8_t root[CORPUS_DIGEST_BYTES];
static uint8_t way[CORPUS_WAY_MAX * CORPUS_DIGEST_BYTES];
static size_t beside;

static void digest_piece(void)
{
    uint8_t digest[CORPUS_DIGEST_BYTES];

    corpus_digest(digest, bytes, CORPUS_PIECE_BYTES);
}

static void digests_piece(void)
{
    corpus_digests(leaves, bytes, CORPUS_PIECE_BYTES);
}

static void root_part(void)
{
    corpus_root(root, table, PIECES);
}

static void way_chunk(void)
{
    beside = corpus_way(way, leaves, CORPUS_PIECE_CHUNKS, CHUNK);
}

static void way_piece(void)
{
    beside += corpus_way(way + beside * CORPUS_DIGEST_BYTES, table, PIECES, PIECE);
}

static void way_both(void)
{
    way_chunk();
    way_piece();
}

static void prove(void)
{
    if (!corpus_proved(root, (uint64_t)PIECES * CORPUS_PIECE_BYTES,
                       (uint64_t)PIECE * CORPUS_PIECE_CHUNKS + CHUNK,
                       bytes + CHUNK * CORPUS_CHUNK_BYTES, CORPUS_CHUNK_BYTES, way, beside)) {
        abort();
    }
}

void bench_corpus(void)
{
    bytes = malloc(CORPUS_PIECE_BYTES);
    leaves = malloc(CORPUS_PIECE_CHUNKS * CORPUS_DIGEST_BYTES);
    table = malloc(PIECES * CORPUS_DIGEST_BYTES);
    if (bytes == nullptr || leaves == nullptr || table == nullptr) {
        abort();
    }
    for (size_t at = 0; at < CORPUS_PIECE_BYTES; at++) {
        bytes[at] = (uint8_t)(at * 167 + (at >> 10) + 13);
    }
    for (size_t at = 0; at < PIECES * CORPUS_DIGEST_BYTES; at++) {
        table[at] = (uint8_t)(at * 151 + (at >> 6) + 89);
    }
    corpus_digest(table + PIECE * CORPUS_DIGEST_BYTES, bytes, CORPUS_PIECE_BYTES);

    bench("corpus_digest, a piece of 16 MiB", digest_piece, 1, CORPUS_PIECE_BYTES);
    bench("corpus_digests, a piece of 16 MiB", digests_piece, 1, CORPUS_PIECE_BYTES);
    bench("corpus_root, the pieces of 8 TB", root_part, 1, 0);
    bench("corpus_way, a chunk in its piece", way_chunk, 1, 0);
    bench("corpus_way, a chunk and its piece in 8 TB", way_both, 1, 0);
    if (beside != 33) {
        abort();
    }
    bench("corpus_proved, a chunk of 8 TB", prove, 1, 0);
    free(table);
    free(leaves);
    free(bytes);
}
