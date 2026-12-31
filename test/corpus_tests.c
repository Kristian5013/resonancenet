// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "corpus.h"

#include "crypto/bytes.h"
#include "crypto/keccak.h"
#include "test/check.h"
#include "test/corpus_vectors.h"
#include "test/suites.h"

#include <stdio.h>
#include <string.h>

// The numbers of corpus.h, as the tests count with them, and the stack
// that no function of this code goes beyond.
enum : size_t {
    DIGEST = 64,
    CHUNK = 1024,
    PIECE_CHUNKS = 16384,
    MOST_STACK = 32768,
};

static void test_numbers(void)
{
    CHECK(CORPUS_DIGEST_BYTES == 64);
    CHECK(CORPUS_CHUNK_BYTES == 1024);
    CHECK(CORPUS_PIECE_CHUNKS == 16384);
    CHECK(CORPUS_PIECE_BYTES == 16777216);
    CHECK(CORPUS_WAY_MAX == 54);
    for (size_t n = 0; n < sizeof corpus_counted / sizeof corpus_counted[0]; n++) {
        CHECK(corpus_chunks(corpus_counted[n].bytes) == corpus_counted[n].chunks);
        CHECK(corpus_pieces(corpus_counted[n].bytes) == corpus_counted[n].pieces);
    }
}

// A string of the tests, as corpus_vectors.h describes one: the pattern,
// in which some chunks of the first `bytes` bytes carry their number.
// `len` bytes are written, which may be more than the string has.
static void fill_string(uint8_t *out, size_t len, size_t bytes, size_t stride)
{
    const size_t count = (bytes + CHUNK - 1) / CHUNK;

    fill_pattern(out, len);
    for (size_t chunk = 0; chunk < count; chunk++) {
        const size_t within = chunk % PIECE_CHUNKS;

        if ((chunk % stride == 0 || chunk + 2 >= count || within < 2 ||
             within + 2 >= PIECE_CHUNKS) &&
            CHUNK * chunk + 8 <= bytes) {
            store64_le(out + CHUNK * chunk, chunk);
        }
    }
}

static void digest_of(uint8_t digest[static DIGEST], const char *hex)
{
    CHECK(unhex(digest, DIGEST, hex) == DIGEST);
}

// How many bytes a chunk of a string has.
static size_t chunk_bytes(size_t bytes, size_t index)
{
    return bytes - CHUNK * index < CHUNK ? bytes - CHUNK * index : CHUNK;
}

// How many digests stand beside the way of a leaf: one at every level
// where its node has an odd number, or another after it.
static size_t beside_of(size_t count, size_t index)
{
    size_t beside = 0;

    for (; count > 1; count = (count + 1) / 2) {
        beside += index % 2 != 0 || index + 1 < count;
        index /= 2;
    }
    return beside;
}

// The short strings: the digest of each, by its bytes and by the digests
// of its chunks, and the way of every chunk, by which the chunk is found
// to be of the string. Every piece of memory ends where the process may
// not read or write, so nothing is read past a string and nothing written
// past what a function is to write.
static void test_short(void)
{
    for (size_t n = 0; n < sizeof corpus_short / sizeof corpus_short[0]; n++) {
        const size_t bytes = corpus_short[n].bytes;
        const size_t count = (bytes + CHUNK - 1) / CHUNK;
        struct check_piece data = check_piece(bytes, false);
        struct check_piece leaves = check_piece(DIGEST * count, false);
        struct keccak ways;
        uint8_t expected[DIGEST];
        uint8_t digest[DIGEST];
        size_t beside = 0;

        fill_string(data.at, bytes, bytes, CORPUS_SHORT_STRIDE);
        digest_of(expected, corpus_short[n].root);
        memset(digest, 0, sizeof digest);
        corpus_digest(digest, data.at, bytes);
        CHECK_BYTES(digest, expected, DIGEST);
        corpus_digests(leaves.at, data.at, bytes);
        memset(digest, 0, sizeof digest);
        corpus_root(digest, leaves.at, count);
        CHECK_BYTES(digest, expected, DIGEST);

        shake256_init(&ways);
        for (size_t index = 0; index < count; index++) {
            const size_t levels = beside_of(count, index);
            struct check_piece way = check_piece(DIGEST * levels, index % 2 != 0);

            CHECK(corpus_way(way.at, leaves.at, count, index) == levels);
            keccak_absorb(&ways, way.at, DIGEST * levels);
            beside += levels;
            CHECK(corpus_proved(expected, bytes, index, data.at + CHUNK * index,
                                chunk_bytes(bytes, index), way.at, levels));
            check_piece_free(&way);
        }
        CHECK(beside == corpus_short[n].beside);
        digest_of(expected, corpus_short[n].ways);
        keccak_squeeze(&ways, digest, DIGEST);
        CHECK_BYTES(digest, expected, DIGEST);
        check_piece_free(&leaves);
        check_piece_free(&data);
    }
}

// The long string, of two pieces and a part of a third. The digest of
// each piece is that of its bytes; the digest of the string is that of
// its bytes, the root of the digests of its chunks and the root of the
// digests of its pieces; and the way of a chunk is its way among the
// chunks of its piece and then the way of the piece among the pieces.
static void test_long(void)
{
    const size_t bytes = CORPUS_LONG_BYTES;
    const size_t count = (bytes + CHUNK - 1) / CHUNK;
    const size_t pieces = CORPUS_LONG_PIECES;
    struct check_piece data = check_piece(bytes, false);
    struct check_piece leaves = check_piece(DIGEST * count, false);
    struct check_piece table = check_piece(DIGEST * pieces, false);
    uint8_t expected[DIGEST];
    uint8_t digest[DIGEST];
    uint8_t of_pieces[CORPUS_LONG_PIECES * DIGEST];

    CHECK(pieces == (count + PIECE_CHUNKS - 1) / PIECE_CHUNKS);
    fill_string(data.at, bytes, bytes, CORPUS_LONG_STRIDE);
    digest_of(expected, corpus_long_root);
    corpus_digest(digest, data.at, bytes);
    CHECK_BYTES(digest, expected, DIGEST);
    corpus_digests(leaves.at, data.at, bytes);
    corpus_root(digest, leaves.at, count);
    CHECK_BYTES(digest, expected, DIGEST);

    CHECK(unhex(of_pieces, sizeof of_pieces, corpus_long_pieces) == sizeof of_pieces);
    for (size_t piece = 0; piece < pieces; piece++) {
        const size_t whole = CHUNK * PIECE_CHUNKS;
        const size_t from = whole * piece;
        const size_t len = bytes - from < whole ? bytes - from : whole;

        corpus_digest(table.at + DIGEST * piece, data.at + from, len);
        CHECK_BYTES(table.at + DIGEST * piece, of_pieces + DIGEST * piece, DIGEST);
    }
    corpus_root(digest, table.at, pieces);
    CHECK_BYTES(digest, expected, DIGEST);

    for (size_t n = 0; n < sizeof corpus_long_shown / sizeof corpus_long_shown[0]; n++) {
        const size_t index = corpus_long_shown[n].index;
        const size_t piece = index / PIECE_CHUNKS;
        const size_t within = count - PIECE_CHUNKS * piece < PIECE_CHUNKS
                                  ? count - PIECE_CHUNKS * piece
                                  : PIECE_CHUNKS;
        const size_t levels = corpus_long_shown[n].beside;
        struct check_piece way = check_piece(DIGEST * levels, false);
        uint8_t hashed[DIGEST];
        const size_t low = corpus_way(way.at, leaves.at + DIGEST * PIECE_CHUNKS * piece, within,
                                      index % PIECE_CHUNKS);

        CHECK(low == beside_of(within, index % PIECE_CHUNKS));
        CHECK(low + beside_of(pieces, piece) == levels);
        CHECK(low + corpus_way(way.at + DIGEST * low, table.at, pieces, piece) == levels);
        shake256(hashed, DIGEST, way.at, DIGEST * levels);
        digest_of(digest, corpus_long_shown[n].way);
        CHECK_BYTES(hashed, digest, DIGEST);
        CHECK(corpus_proved(expected, bytes, index, data.at + CHUNK * index,
                            chunk_bytes(bytes, index), way.at, levels));
        check_piece_free(&way);
    }
    check_piece_free(&table);
    check_piece_free(&leaves);
    check_piece_free(&data);
}

// What the model says of each case: a chunk of the string of the cases
// with the digests beside its way is found to be of the string, and with
// a bit, a length, a number, a digest or a number of bytes that is another
// it is found so only where the model finds it so.
static void test_cases(void)
{
    enum : size_t { WAY_MOST = 5 };
    const size_t bytes = CORPUS_CASED_BYTES;
    uint8_t string[CORPUS_CASED_BYTES + 1];
    uint8_t root[DIGEST];
    uint8_t ways[CORPUS_CASED_CHUNKS][WAY_MOST * DIGEST];

    fill_string(string, sizeof string, bytes, CORPUS_CASED_STRIDE);
    digest_of(root, corpus_cased_root);
    CHECK(sizeof corpus_cased_ways / sizeof corpus_cased_ways[0] == CORPUS_CASED_CHUNKS);
    for (size_t chunk = 0; chunk < CORPUS_CASED_CHUNKS; chunk++) {
        const size_t count = corpus_cased_ways[chunk].count;

        CHECK(count < WAY_MOST);
        CHECK(unhex(ways[chunk], DIGEST * count, corpus_cased_ways[chunk].way) == DIGEST * count);
    }
    for (size_t n = 0; n < sizeof corpus_cases / sizeof corpus_cases[0]; n++) {
        const struct corpus_case *one = &corpus_cases[n];
        const size_t of = one->from / CHUNK;
        size_t count = corpus_cased_ways[of].count;
        uint8_t shown[WAY_MOST * DIGEST];

        memcpy(shown, ways[of], DIGEST * count);
        switch (one->change) {
        case CORPUS_CASE_CHANGED:
            shown[DIGEST * one->at] ^= 1;
            break;
        case CORPUS_CASE_SHORT_LAST:
            count--;
            break;
        case CORPUS_CASE_SHORT_FIRST:
            count--;
            memmove(shown, shown + DIGEST, DIGEST * count);
            break;
        case CORPUS_CASE_WITH_ROOT:
            memcpy(shown + DIGEST * count, root, DIGEST);
            count++;
            break;
        case CORPUS_CASE_WITH_LAST:
            memcpy(shown + DIGEST * count, shown + DIGEST * (count - 1), DIGEST);
            count++;
            break;
        case CORPUS_CASE_TURNED:
            memcpy(shown, ways[of] + DIGEST, DIGEST);
            memcpy(shown + DIGEST, ways[of], DIGEST);
            break;
        default:
            CHECK(one->change == CORPUS_CASE_SAME);
            break;
        }
        // The chunk and the digests each lie in memory of their own, the
        // one up against what follows it and the other against what
        // follows or what comes before it.
        struct check_piece chunk = check_piece(one->len, false);
        struct check_piece way = check_piece(DIGEST * count, n % 2 != 0);

        memcpy(chunk.at, string + one->from, one->len);
        if (one->flipped >= 0) {
            chunk.at[one->flipped / 8] ^= (uint8_t)(1 << one->flipped % 8);
        }
        if (count != 0) {
            memcpy(way.at, shown, DIGEST * count);
        }
        const bool proved =
            corpus_proved(root, one->bytes, one->index, chunk.at, one->len, way.at, count);

        CHECK(proved == one->proved);
        if (proved != one->proved) {
            printf("  case %zu of the corpus\n", n);
        }
        check_piece_free(&way);
        check_piece_free(&chunk);
    }
}

// A digest that the model drew for a way: SHAKE256 of a label and a byte.
static void drawn(uint8_t digest[static DIGEST], const char *label, size_t n)
{
    struct keccak sponge;
    const uint8_t byte = (uint8_t)n;

    shake256_init(&sponge);
    keccak_absorb(&sponge, (const uint8_t *)"ResonanceNet corpus test ", 25);
    keccak_absorb(&sponge, (const uint8_t *)label, strlen(label));
    keccak_absorb(&sponge, &byte, 1);
    keccak_squeeze(&sponge, digest, DIGEST);
}

// Chunks of parts that nobody has, of eight terabytes and of as many bytes
// as a number of 64 bits counts: a way of every length up to the longest,
// with the other digest before the node and after it.
static void test_far(void)
{
    uint8_t chunk[CHUNK];

    fill_pattern(chunk, sizeof chunk);
    for (size_t n = 0; n < sizeof corpus_far / sizeof corpus_far[0]; n++) {
        const struct corpus_far *one = &corpus_far[n];
        uint8_t way[(CORPUS_WAY_MAX + 1) * DIGEST];
        uint8_t root[DIGEST];
        size_t count = one->count;

        CHECK(count <= CORPUS_WAY_MAX && one->len <= sizeof chunk);
        for (size_t at = 0; at < count; at++) {
            drawn(way + DIGEST * at, "way", at);
        }
        switch (one->change) {
        case CORPUS_FAR_FEWER:
            count--;
            break;
        case CORPUS_FAR_MORE:
            drawn(way + DIGEST * count, "more", 0);
            count++;
            break;
        case CORPUS_FAR_OTHER:
            drawn(way + DIGEST * one->at, "other", one->at);
            break;
        default:
            CHECK(one->change == CORPUS_FAR_AS_DRAWN);
            break;
        }
        digest_of(root, one->root);
        const bool proved =
            corpus_proved(root, one->bytes, one->index, chunk, one->len, way, count);

        CHECK(proved == one->proved);
        if (proved != one->proved) {
            printf("  far case %zu of the corpus\n", n);
        }
    }
}

// What an assertion stops: the digest of no bytes, the root of no digests,
// and the way of a leaf that the tree has not.
static void run_no_bytes(void *argument)
{
    uint8_t digest[DIGEST];

    corpus_digest(digest, argument, 0);
}

static void run_no_digests(void *argument)
{
    uint8_t root[DIGEST];

    corpus_root(root, argument, 0);
}

static void run_no_leaf(void *argument)
{
    uint8_t way[2 * DIGEST];

    (void)corpus_way(way, argument, 3, 3);
}

static void run_last_leaf(void *argument)
{
    uint8_t way[2 * DIGEST];

    (void)corpus_way(way, argument, 3, 2);
}

static void test_stops(void)
{
    uint8_t digests[3 * DIGEST];

    fill_pattern(digests, sizeof digests);
    CHECK(check_aborts(run_no_bytes, digests));
    CHECK(check_aborts(run_no_digests, digests));
    CHECK(check_aborts(run_no_leaf, digests));
    CHECK(!check_aborts(run_last_leaf, digests));
}

// What the functions take of the stack, on a string of a piece and a
// half.
struct call {
    uint8_t *bytes;
    size_t len;
    uint8_t *digests;
    size_t count;
    uint8_t root[DIGEST];
    uint8_t way[CORPUS_WAY_MAX * DIGEST];
    size_t beside;
    bool proved;
};

static void run_digest(void *argument)
{
    struct call *call = argument;

    corpus_digest(call->root, call->bytes, call->len);
}

static void run_digests(void *argument)
{
    struct call *call = argument;

    corpus_digests(call->digests, call->bytes, call->len);
}

static void run_root(void *argument)
{
    struct call *call = argument;

    corpus_root(call->root, call->digests, call->count);
}

static void run_way(void *argument)
{
    struct call *call = argument;

    call->beside = corpus_way(call->way, call->digests, call->count, call->count - 1);
}

static void run_proved(void *argument)
{
    struct call *call = argument;
    const size_t last = call->count - 1;

    call->proved = corpus_proved(call->root, call->len, last, call->bytes + CHUNK * last,
                                 chunk_bytes(call->len, last), call->way, call->beside);
}

static void test_stack(void)
{
    static struct call call;
    const size_t bytes = CHUNK * PIECE_CHUNKS * 3 / 2 + 77;
    struct check_piece data = check_piece(bytes, false);
    struct check_piece leaves;

    fill_string(data.at, bytes, bytes, 5);
    call.bytes = data.at;
    call.len = bytes;
    call.count = (bytes + CHUNK - 1) / CHUNK;
    leaves = check_piece(DIGEST * call.count, false);
    call.digests = leaves.at;
    CHECK(check_stack(run_digests, &call).len < MOST_STACK);
    CHECK(check_stack(run_digest, &call).len < MOST_STACK);
    CHECK(check_stack(run_way, &call).len < MOST_STACK);
    CHECK(call.beside == beside_of(call.count, call.count - 1));
    CHECK(check_stack(run_proved, &call).len < MOST_STACK);
    CHECK(call.proved);
    memset(call.root, 0, sizeof call.root);
    CHECK(check_stack(run_proved, &call).len < MOST_STACK);
    CHECK(!call.proved);
    CHECK(check_stack(run_root, &call).len < MOST_STACK);
    CHECK(check_stack(run_proved, &call).len < MOST_STACK);
    CHECK(call.proved);
    check_piece_free(&leaves);
    check_piece_free(&data);
}

void test_corpus(void)
{
    test_numbers();
    test_short();
    test_long();
    test_cases();
    test_far();
    test_stops();
    test_stack();
}
