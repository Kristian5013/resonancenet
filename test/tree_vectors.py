#!/usr/bin/env python3
# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""Writes tree_vectors.h, the known answers of the tests of the tree.

The answers are from a model that shares nothing with the code under test.
It joins a tree level by level, as the words of tree.h say, and not as the
code keeps it. cSHAKE256 is from the transcription of SP 800-185 in the
generator of Keccak's answers. The models of what stands on the tree take
their digest and their join from here.

Usage: tree_vectors.py > tree_vectors.h
"""

import os
import sys
from hashlib import shake_256

# The model that the tree stands on. Importing it is not to leave its
# compiled form in the tree of files.
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from crypto import keccak_vectors as keccak  # noqa: E402

# How many leaves the trees of the tests have. Leaf n is 64 bytes of
# SHAKE256 over "ResonanceNet tree test leaf" and the number n in four
# bytes.
TREES = list(range(1, 34)) + [63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 513, 1000]

JOINED = {}


def digest(name, data):
    """A digest: cSHAKE256 under a name, 64 bytes."""
    return keccak.cshake256_named(data, 64, name)


def number(value, size):
    return value.to_bytes(size, "little")


def join(left, right):
    if (left, right) not in JOINED:
        JOINED[left, right] = digest(b"ResonanceNet tree", left + right)
    return JOINED[left, right]


def root(leaves):
    """The root of a tree: the leaves are joined two by two, one that has
    none beside it goes up as it is, and so on until one is left."""
    level = list(leaves)
    assert level
    while len(level) > 1:
        odd = len(level) % 2
        level = ([join(level[n], level[n + 1]) for n in range(0, len(level) - odd, 2)] +
                 level[len(level) - odd:])
    return level[0]


def root_of_bitcoin(leaves):
    """The root that Bitcoin's rule gives, which takes a leaf twice where
    it has none beside it."""
    level = list(leaves)
    while len(level) > 1:
        level += level[-1:] * (len(level) % 2)
        level = [join(level[n], level[n + 1]) for n in range(0, len(level), 2)]
    return level[0]


def leaf(n):
    return shake_256(b"ResonanceNet tree test leaf" + number(n, 4)).digest(64)


def c_hex(data, indent, width=88):
    text = data.hex()
    lines = [text[i:i + width] for i in range(0, len(text), width)] or [""]
    return ("\n" + " " * indent).join(f'"{line}"' for line in lines)


def main():
    out = ["""// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Known answers for the tests of the tree, written by tree_vectors.py:
// do not edit. The model there joins a tree level by level, as tree.h
// says, with the transcription of SP 800-185 that gives the answers of
// Keccak.

#ifndef TEST_TREE_VECTORS_H
#define TEST_TREE_VECTORS_H

#include <stdint.h>

// The root of the tree of so many leaves. Leaf n is 64 bytes of SHAKE256
// over "ResonanceNet tree test leaf" and the number n in four bytes, its
// lowest byte first.
struct tree_vector {
    uint32_t leaves;
    const char *root;
};

static const struct tree_vector tree_vectors[] = {"""]
    for many in TREES:
        leaves = [leaf(n) for n in range(many)]
        out.append("    {%d,\n     %s}," % (many, c_hex(root(leaves), 5)))
        if many > 2 and many & (many - 1) != 0:
            assert root(leaves) != root_of_bitcoin(leaves) or many % 2 == 0
    # A tree of three is the first two joined, and that joined with the
    # third; and one leaf is its own root.
    three = [leaf(n) for n in range(3)]
    name = b"ResonanceNet tree"
    assert root(three) == digest(name, digest(name, three[0] + three[1]) + three[2])
    assert root(three[:1]) == three[0]
    out.append("""};

#endif""")
    print("\n".join(out))


if __name__ == "__main__":
    main()
