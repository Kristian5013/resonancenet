# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of the tree for mutate.py: tree.c, changed mechanically, and
the numbers in tree.h."""

import mutate

STAGES = [mutate.RELEASE, mutate.SANITIZERS, mutate.GENERIC]
SUITES = "tree"

# One name put for another of its kind.
NAMES = {
    "left": ["right"],
    "right": ["left"],
}

# The mutants that are expected to pass, with the reason for each.
EQUIVALENT = []

mutate.mechanical("src/tree.c", STAGES, SUITES, NAMES, EQUIVALENT)

# The numbers of the interface.
HEADER = mutate.Region("src/tree.h")
for other in (65, 63):
    mutate.add("tree.h: TREE_DIGEST_BYTES = %d" % other, "src/tree.h",
               HEADER.sub("TREE_DIGEST_BYTES = 64,", "TREE_DIGEST_BYTES = %d," % other), STAGES,
               SUITES)
mutate.add("tree.h: a tree of 31 places", "src/tree.h",
           HEADER.sub("uint8_t kept[32][TREE_DIGEST_BYTES];",
                      "uint8_t kept[31][TREE_DIGEST_BYTES];"),
           STAGES, SUITES)
mutate.add("tree.h: a tree of 33 places", "src/tree.h",
           HEADER.sub("uint8_t kept[32][TREE_DIGEST_BYTES];",
                      "uint8_t kept[33][TREE_DIGEST_BYTES];"),
           STAGES, SUITES, "a larger array")
