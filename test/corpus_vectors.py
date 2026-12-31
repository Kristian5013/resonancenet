#!/usr/bin/env python3
# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""Writes corpus_vectors.h, the known answers of the tests of the corpus.

The answers are from a model that shares nothing with the code under test.
It cuts a string into chunks and joins their digests level by level, as
the words of corpus.h and of tree.h say, with every level of the tree in
memory: the way of a leaf is read off those levels, and a chunk is found
to be of a part by going up as many levels as the part has. The digest
under a name is the transcription of SP 800-185 in the generator of
Keccak's answers, and what joins two digests is from the model of blocks.

That transcription takes a fortieth of a second for a chunk. So the model
remembers the digest of every chunk that it has seen, and a long string
of the tests repeats one chunk except where a chunk carries its number.

Usage: corpus_vectors.py > corpus_vectors.h
"""

import os
import sys
from hashlib import shake_256

# The models that the corpus stands on. Importing them is not to leave
# their compiled form in the tree.
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tree_vectors as tree  # noqa: E402

CHUNK = 1024
PIECE_CHUNKS = 16384
PIECE = CHUNK * PIECE_CHUNKS
WAY_MAX = 54

digest = tree.digest
join = tree.join
c_hex = tree.c_hex

# The bytes that the tests fill memory with (check.h).
PATTERN = bytes((167 * i + 13) % 256 for i in range(256))


def chunks_of(total):
    return -(-total // CHUNK)


def pieces_of(total):
    return -(-total // PIECE)


def marked(chunk, count, stride):
    """Whether a chunk of a string of the tests carries its number: where
    the number is a multiple of `stride`, and the first two and the last
    two chunks of every piece and of the string."""
    return (chunk % stride == 0 or chunk + 2 >= count or
            chunk % PIECE_CHUNKS in (0, 1, PIECE_CHUNKS - 2, PIECE_CHUNKS - 1))


def string(length, stride):
    """A string of the tests: the pattern, in which a chunk that carries
    its number has it in its first eight bytes, if it has eight."""
    data = bytearray((PATTERN * (length // 256 + 1))[:length])
    count = chunks_of(length)
    for chunk in range(count):
        if marked(chunk, count, stride) and CHUNK * chunk + 8 <= length:
            data[CHUNK * chunk:CHUNK * chunk + 8] = chunk.to_bytes(8, "little")
    return bytes(data)


SEEN = {}


def chunk_digest(chunk):
    if chunk not in SEEN:
        SEEN[chunk] = digest(b"ResonanceNet chunk", chunk)
    return SEEN[chunk]


def leaves(data):
    """The digests of the chunks of a string."""
    assert data
    return [chunk_digest(data[at:at + CHUNK]) for at in range(0, len(data), CHUNK)]


def levels(row):
    """Every level of a tree, from its leaves to its root: two digests are
    joined, as many pairs as there are, and one that has none beside it
    goes up as it is."""
    rows = [list(row)]
    while len(rows[-1]) > 1:
        row = rows[-1]
        odd = len(row) % 2
        rows.append([join(row[n], row[n + 1]) for n in range(0, len(row) - odd, 2)] +
                    row[len(row) - odd:])
    return rows


def way(rows, index):
    """The digests beside the way of a leaf, the lowest first."""
    beside = []
    for row in rows[:-1]:
        other = index - 1 if index % 2 else index + 1
        if other < len(row):
            beside.append(row[other])
        index //= 2
    return beside


def proved(root, total, index, chunk, beside):
    """Whether a chunk is the chunk of a number of a part with a root and
    so many bytes, by the digests beside its way."""
    count = chunks_of(total)
    if not 0 <= index < count:
        return False
    if len(chunk) != (CHUNK if index + 1 < count else total - CHUNK * index):
        return False
    node = chunk_digest(chunk)
    beside = list(beside)
    width = count
    while width > 1:
        if index % 2:
            if not beside:
                return False
            node = join(beside.pop(0), node)
        elif index + 1 < width:
            if not beside:
                return False
            node = join(node, beside.pop(0))
        index //= 2
        width = (width + 1) // 2
    return not beside and node == root


def hashed(digests):
    """Digests in a row as one: SHAKE256 of them all."""
    return shake_256(b"".join(digests)).digest(64)


# The numbers of bytes whose chunks and pieces the tests count.
COUNTED = [0, 1, 64, CHUNK - 64, CHUNK - 1, CHUNK, CHUNK + 1, CHUNK + 64, PIECE - CHUNK,
           PIECE - 1, PIECE, PIECE + 1, PIECE + CHUNK, 8 * 10 ** 12, 2 ** 64 - 1]

# The short strings: every number of chunks up to 33, with a last chunk of
# every kind. Each chunk carries its number.
SHORT = ([1, 2, 7, 8, 9, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK - 1, 2 * CHUNK, 2 * CHUNK + 1] +
         [CHUNK * (n - 1) + 1 + 211 * n % CHUNK for n in range(3, 34)] +
         [CHUNK * n for n in (3, 5, 8, 16, 17)])

# The long string: two pieces and a part of a third. One chunk in 1021
# carries its number, and those at the ends of the pieces.
LONG = 2 * PIECE + 5000
LONG_STRIDE = 1021
LONG_SHOWN = [0, 1, 1021, PIECE_CHUNKS - 1, PIECE_CHUNKS, 20420, 2 * PIECE_CHUNKS - 1,
              2 * PIECE_CHUNKS, 2 * PIECE_CHUNKS + 3, 2 * PIECE_CHUNKS + 4]

# The string of the cases: five chunks, the last of 300 bytes.
CASED = 4 * CHUNK + 300


# How the digests that are shown with a chunk differ from those beside its
# way: not at all, one of them changed in its lowest bit, the last or the
# first left out, the root or the last once more after them, the first two
# the other way round.
SAME, CHANGED, SHORT_LAST, SHORT_FIRST, WITH_ROOT, WITH_LAST, TURNED = range(7)


def shown(beside, root, change, at):
    """The digests beside a way, as a case shows them."""
    if change == CHANGED:
        return beside[:at] + [bytes([beside[at][0] ^ 1]) + beside[at][1:]] + beside[at + 1:]
    if change == SHORT_LAST:
        return beside[:-1]
    if change == SHORT_FIRST:
        return beside[1:]
    if change == WITH_ROOT:
        return beside + [root]
    if change == WITH_LAST:
        return beside + beside[-1:]
    if change == TURNED:
        return [beside[1], beside[0]] + beside[2:]
    return beside


def cases():
    """Chunks that are shown to be of the string of the cases and chunks
    that are not: what the part is said to have of bytes, the number of the
    chunk, where the chunk begins in the string and how long it is, the bit
    of it that is changed, how the digests differ from those beside the way
    of the chunk that begins there, and the answer. The string is followed
    by one more byte of the pattern, for a chunk that is said to be a byte
    longer than the last."""
    data = string(CASED, 1)
    longer = data + PATTERN[CASED % 256:CASED % 256 + 1]
    count = chunks_of(CASED)
    rows = levels(leaves(data))
    root = rows[-1][0]
    ways = [way(rows, index) for index in range(count)]
    made = []

    def case(total, index, start, length, flipped=-1, change=SAME, at=0):
        chunk = bytearray(longer[start:start + length])
        assert len(chunk) == length
        if flipped >= 0:
            chunk[flipped // 8] ^= 1 << flipped % 8
        beside = shown(ways[start // CHUNK], root, change, at)
        made.append((total, index, start, length, flipped, change, at,
                     proved(root, total, index, bytes(chunk), beside)))

    for index in range(count):
        start = CHUNK * index
        length = len(data) - start if index + 1 == count else CHUNK
        case(CASED, index, start, length)
        assert made[-1][-1]
        # The chunk is another: a bit of it, or its length.
        case(CASED, index, start, length, 0)
        case(CASED, index, start, length, 8 * length - 1)
        case(CASED, index, start, length - 1)
        case(CASED, index, start, length + 1)
        # The digests are others.
        for at in range(len(ways[index])):
            case(CASED, index, start, length, change=CHANGED, at=at)
        for change in (SHORT_LAST, SHORT_FIRST, WITH_ROOT, WITH_LAST):
            case(CASED, index, start, length, change=change)
        if len(ways[index]) > 1:
            case(CASED, index, start, length, change=TURNED)
        # The number is another.
        for other in list(range(count)) + [count, count + 1, 2 ** 63, 2 ** 64 - 1]:
            if other != index:
                case(CASED, other, start, length)
        # The part is said to have another number of bytes: one that it is
        # cut in the same way with, and others.
        for total in dict.fromkeys((
                0, 1, CHUNK, start, start + 1, start + length - 1, start + length + 1,
                start + CHUNK, start + CHUNK + 1, CASED - 1, CASED + 1, CHUNK * count,
                CHUNK * count + 1, CHUNK * (count + 1), CHUNK * (count + 3) + 1, CHUNK * 8,
                CHUNK * 8 + 1, 2 ** 64 - 1)):
            if total != CASED:
                case(total, index, start, length)
    assert sum(one[-1] for one in made) > count
    return root, ways, made


def drawn(label, n):
    return shake_256(b"ResonanceNet corpus test " + label + bytes([n])).digest(64)


# How a way that is shown of a part that nobody has differs from the one
# that was drawn: not at all, the last digest left out, one more after
# them, one of them another.
AS_DRAWN, FEWER, MORE, OTHER = range(4)


def far():
    """Chunks of parts that nobody has: the chunk is the first bytes of the
    pattern, the digests beside its way are drawn, and the root is what
    they come to. With each the same with one digest fewer, with one more
    and with one of them another."""
    made = []
    for total, index in ((8 * 10 ** 12, 0), (8 * 10 ** 12, 5 * 10 ** 9 + 1),
                         (8 * 10 ** 12, chunks_of(8 * 10 ** 12) - 1), (2 ** 64 - 1, 0),
                         (2 ** 64 - 1, 2 ** 54 - 1), (2 ** 64 - 1, 0x2aaaaaaaaaaaaa),
                         (2 ** 64 - 1, 2 ** 53), (CHUNK * 2 ** 33, 2 ** 33 - 1),
                         (CHUNK * 2 ** 33 + 1, 2 ** 33), (CHUNK * 2 ** 33 + 1, 2 ** 33 - 1)):
        count = chunks_of(total)
        length = CHUNK if index + 1 < count else total - CHUNK * index
        chunk = (PATTERN * 5)[:length]
        node = chunk_digest(chunk)
        beside = []
        at = index
        width = count
        while width > 1:
            if at % 2:
                beside.append(drawn(b"way", len(beside)))
                node = join(beside[-1], node)
            elif at + 1 < width:
                beside.append(drawn(b"way", len(beside)))
                node = join(node, beside[-1])
            at //= 2
            width = (width + 1) // 2
        assert 0 < len(beside) <= WAY_MAX
        first = len(made)
        for change, place in ([(AS_DRAWN, 0), (FEWER, 0), (MORE, 0)] +
                              [(OTHER, n) for n in sorted({0, len(beside) // 2,
                                                           len(beside) - 1})]):
            other = {AS_DRAWN: beside, FEWER: beside[:-1],
                     MORE: beside + [drawn(b"more", 0)],
                     OTHER: beside[:place] + [drawn(b"other", place)] +
                     beside[place + 1:]}[change]
            made.append((total, index, length, len(beside), change, place, node,
                         proved(node, total, index, chunk, other)))
        assert made[first][-1] and not any(one[-1] for one in made[first + 1:])
    # A chunk after the last of a part whose chunks are all whole: it would
    # have no bytes. The root is what a chunk of no bytes would come to with
    # the digests that are drawn, were it joined at every level where it
    # is not the last of the part.
    for total in (CHUNK, 2 * CHUNK, 4 * CHUNK, 5 * CHUNK, 2 ** 33 * CHUNK):
        index = chunks_of(total)
        node = chunk_digest(b"")
        last = index - 1
        at = index
        count = 0
        while last:
            if at % 2:
                node = join(drawn(b"way", count), node)
                count += 1
            elif at != last:
                node = join(node, drawn(b"way", count))
                count += 1
            at //= 2
            last //= 2
        made.append((total, index, 0, count, AS_DRAWN, 0, node,
                     proved(node, total, index, b"", [drawn(b"way", n) for n in range(count)])))
        assert not made[-1][-1]
    return made


def main():
    out = ["""// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Known answers for the tests of the corpus, written by corpus_vectors.py:
// do not edit. The model there joins the digests of the chunks of a string
// level by level, with the models of blocks and of Keccak.

#ifndef TEST_CORPUS_VECTORS_H
#define TEST_CORPUS_VECTORS_H

#include <stddef.h>
#include <stdint.h>

// How many chunks and how many pieces a string of so many bytes has.
struct corpus_counted {
    uint64_t bytes;
    uint64_t chunks;
    uint64_t pieces;
};

static const struct corpus_counted corpus_counted[] = {"""]
    for total in COUNTED:
        out.append("    {UINT64_C(%d), UINT64_C(%d), UINT64_C(%d)}," %
                   (total, chunks_of(total), pieces_of(total)))
    out.append("""};

// A string of the tests is so many bytes of the pattern (check.h), in
// which some chunks carry their number: in their first eight bytes, the
// lowest first, where they have eight. They are the chunks whose number
// is a multiple of `stride`, and the first two and the last two of every
// piece and of the string.
//
// The short strings: the digest of each, how many digests stand beside
// the ways of all its chunks together, and SHAKE256 of those digests in a
// row, from the way of the first chunk on. In hex, as every digest here.
struct corpus_short {
    size_t bytes;
    size_t beside;
    const char *root;
    const char *ways;
};

enum : size_t { CORPUS_SHORT_STRIDE = 1 };

static const struct corpus_short corpus_short[] = {""")
    for total in SHORT:
        rows = levels(leaves(string(total, 1)))
        ways = [way(rows, index) for index in range(len(rows[0]))]
        out.append("    {%d, %d,\n     %s,\n     %s}," %
                   (total, sum(len(one) for one in ways), c_hex(rows[-1][0], 5),
                    c_hex(hashed(sum(ways, [])), 5)))
    data = string(LONG, LONG_STRIDE)
    rows = levels(leaves(data))
    count = pieces_of(LONG)
    of_pieces = [levels(leaves(data[PIECE * n:PIECE * (n + 1)]))[-1][0] for n in range(count)]
    # The digest of a piece is a node of the tree of the string.
    assert of_pieces[:-1] == rows[14][:-1] and levels(of_pieces)[-1] == rows[-1]
    out.append("""};

// The long string: its digest, and the digests of its pieces in a row.
enum : size_t { CORPUS_LONG_BYTES = %d, CORPUS_LONG_STRIDE = %d, CORPUS_LONG_PIECES = %d };

static const char corpus_long_root[] =
    %s;
static const char corpus_long_pieces[] =
    %s;

// Chunks of the long string: the number of each, how many digests stand
// beside its way, and SHAKE256 of them in a row.
struct corpus_shown {
    size_t index;
    size_t beside;
    const char *way;
};

static const struct corpus_shown corpus_long_shown[] = {""" %
               (LONG, LONG_STRIDE, count, c_hex(rows[-1][0], 4),
                c_hex(b"".join(of_pieces), 4)))
    for index in LONG_SHOWN:
        beside = way(rows, index)
        assert proved(rows[-1][0], LONG, index, data[CHUNK * index:CHUNK * (index + 1)], beside)
        out.append("    {%d, %d,\n     %s}," % (index, len(beside), c_hex(hashed(beside), 5)))
    root, ways, made = cases()
    out.append("""};

// The string of the cases, in which every chunk carries its number, and
// its digest. The string is followed by one more byte of the pattern.
enum : size_t { CORPUS_CASED_BYTES = %d, CORPUS_CASED_STRIDE = 1, CORPUS_CASED_CHUNKS = %d };

static const char corpus_cased_root[] =
    %s;

// The digests beside the way of each of its chunks, the lowest first.
struct corpus_way {
    size_t count;
    const char *way;
};

static const struct corpus_way corpus_cased_ways[] = {""" % (CASED, len(ways), c_hex(root, 4)))
    for beside in ways:
        out.append("    {%d,\n     %s}," % (len(beside), c_hex(b"".join(beside), 5)))
    out.append("""};

// What is shown of the string, and whether that is a chunk of a part with
// the digest above: the bytes that the part is said to have, the number
// that the chunk is said to have, where the chunk begins in the string
// and how long it is, the bit of it that is changed, counted from the
// lowest bit of its first byte, or -1 where none is, and how the digests
// that are shown differ from those beside the way of the chunk that
// begins there.
enum {
    // Not at all.
    CORPUS_CASE_SAME,
    // The digest `at` is changed in the lowest bit of its first byte.
    CORPUS_CASE_CHANGED,
    // The last is left out, or the first.
    CORPUS_CASE_SHORT_LAST,
    CORPUS_CASE_SHORT_FIRST,
    // The digest of the string follows them, or the last once more.
    CORPUS_CASE_WITH_ROOT,
    CORPUS_CASE_WITH_LAST,
    // The first two stand the other way round.
    CORPUS_CASE_TURNED,
};

struct corpus_case {
    uint64_t bytes;
    uint64_t index;
    size_t from;
    size_t len;
    int flipped;
    int change;
    size_t at;
    bool proved;
};

static const struct corpus_case corpus_cases[] = {""")
    for total, index, start, length, flipped, change, at, answer in made:
        out.append("    {UINT64_C(%d), UINT64_C(%d), %d, %d, %d, %d, %d, %s}," %
                   (total, index, start, length, flipped, change, at,
                    "true" if answer else "false"))
    out.append("""};

// Chunks of parts that nobody has. The chunk is the first `len` bytes of
// the pattern. Beside its way stand `count` digests, and they are drawn:
// digest n is SHAKE256 of "ResonanceNet corpus test way" and the byte n.
// `root` is what the chunk comes to with them. What is shown differs from
// them as `change` says, and `proved` is the answer.
enum {
    // Not at all.
    CORPUS_FAR_AS_DRAWN,
    // The last is left out.
    CORPUS_FAR_FEWER,
    // One more follows them: SHAKE256 of "ResonanceNet corpus test more" and
    // the byte 0.
    CORPUS_FAR_MORE,
    // The digest `at` is another: SHAKE256 of "ResonanceNet corpus test
    // other" and the byte `at`.
    CORPUS_FAR_OTHER,
};

struct corpus_far {
    uint64_t bytes;
    uint64_t index;
    size_t len;
    size_t count;
    int change;
    size_t at;
    const char *root;
    bool proved;
};

static const struct corpus_far corpus_far[] = {""")
    for total, index, length, count, change, at, root, answer in far():
        out.append("    {UINT64_C(%d), UINT64_C(%d), %d, %d, %d, %d,\n     %s, %s}," %
                   (total, index, length, count, change, at, c_hex(root, 5),
                    "true" if answer else "false"))
    out.append("""};

#endif""")
    print("\n".join(out))


if __name__ == "__main__":
    main()
