# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of the corpus for mutate.py: corpus.c, changed
mechanically."""

import mutate

STAGES = [mutate.RELEASE, mutate.SANITIZERS, mutate.GENERIC]
SUITES = "corpus"

# One name put for another of its kind.
NAMES = {
    # The sizes of a digest, of a chunk and of a piece.
    "CORPUS_DIGEST_BYTES": ["CORPUS_CHUNK_BYTES"],
    "CORPUS_CHUNK_BYTES": ["CORPUS_DIGEST_BYTES", "CORPUS_PIECE_BYTES"],
    "CORPUS_PIECE_BYTES": ["CORPUS_CHUNK_BYTES"],
    # The two digests of a join, and the two numbers of leaves that the
    # node beside a way may stand for.
    "before": ["after"],
    "after": ["before"],
    "left": ["all"],
    "all": ["left"],
    # The numbers of a way: of leaves and of a leaf, of a level and of
    # what was written or used.
    "count": ["index", "used"],
    "index": ["count", "node", "level"],
    "node": ["index"],
    "level": ["index"],
    "used": ["count", "level"],
    "chunks": ["index", "bytes"],
    "first": ["index", "left"],
    "beside": ["level"],
    "leaf": ["count"],
    # Where a string is read and how much of it.
    "at": ["len"],
    "len": ["at"],
    # The digests that a function is given and those that it makes.
    "digest": ["root"],
    "root": ["digest"],
    "digests": ["way"],
    "way": ["digests"],
    "true": ["false"],
    "false": ["true"],
}

# The mutants that are expected to pass, with the reason for each.
HIGHER = ("the way goes a level higher than the tree has, or two: there its node is the root, "
          "which has the number 0 and is the last, so that nothing stands beside it")

EQUIVALENT = [
    ("return one < other ? one : other;", "< -> <=",
     "of two numbers that are the same either is the lesser"),
    ("return (count - 1) >> level != 0;", "1 -> 0", HIGHER),
    ("return (count - 1) >> level != 0;", "- -> +", HIGHER),
    ("uint8_t digest[CORPUS_DIGEST_BYTES];", "CORPUS_DIGEST_BYTES -> CORPUS_CHUNK_BYTES",
     "a larger place for the same digest"),
    ("corpus_join(digest, digest, way + used * CORPUS_DIGEST_BYTES);", "used -> level",
     "a node that has another after it was joined at every level below: one that went up as "
     "it was is the last of its level, and what the last is joined into is the last again"),
]

mutate.mechanical("src/corpus.c", STAGES, SUITES, NAMES, EQUIVALENT)

# The numbers of the interface.
HEADER = mutate.Region("src/corpus.h")
for name, value, others in (("CORPUS_CHUNK_BYTES", 1024, (1023, 1025, 2048)),
                            ("CORPUS_PIECE_CHUNKS", 16384, (16383, 16385, 8192)),
                            ("CORPUS_WAY_MAX", 54, (53, 55))):
    for other in others:
        mutate.add("corpus.h: %s = %d" % (name, other), "src/corpus.h",
                   HEADER.sub("%s = %d," % (name, value), "%s = %d," % (name, other)), STAGES,
                   SUITES)
