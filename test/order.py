#!/usr/bin/env python3
# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""Looks for entries of programs for the cards that the compiler would have
a say in.

A program describes an entry by calls of the functions of
engine/card_code.h, and the steps of the entry are in the order of the
calls. C does not say in which order the values that one call is given are
computed, nor those of one initializer. Where two of them are computed on
the spot by calls that add steps, the order of those steps is the
compiler's: the entry computes the same, and is another module and another
text from one compiler to the next, which the digests that the tests know
an entry by would refuse.

This finds such places in the files that it is given: two calls that are
given the entry (`code` is the first thing in their brackets), neither
within the other, inside one pair of brackets or braces or in one
statement, with nothing between them that says which comes first. A file
whose entries are known by their digests has none.

Usage: order.py FILE...

The exit status is 0 if no such place is found."""

import re
import sys

OPEN = "([{"
CLOSE = ")]}"


def plain(text):
    """The text without its comments and with nothing in its strings and
    in its characters."""
    text = re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), text)
    text = re.sub(r'"(?:\\.|[^"\\\n])*"', lambda m: '"' + " " * (len(m.group(0)) - 2) + '"',
                  text)
    return re.sub(r"'(?:\\.|[^'\\\n])+'", lambda m: "'" + " " * (len(m.group(0)) - 2) + "'",
                  text)


def scan(path):
    """Prints the places of a file, and returns how many there are."""
    text = plain(open(path, encoding="utf-8").read())
    builds = {m.end(1) for m in re.finditer(r"\b(\w+)\(code\b", text)}
    found = 0
    ordered = 0

    def another(group, first, last):
        """One more value that is built directly in a group: `first` and
        `last` are where its text begins and ends."""
        nonlocal found, ordered
        if group[2] is not None:
            # These say which of their sides is computed first, and of the
            # two after a question mark one alone is computed.
            if re.search(r"&&|\|\||\?|:", text[group[2]:first]):
                ordered += 1
            else:
                found += 1
                print("%s:%d: a second value built on the spot" % (
                    path, text.count("\n", 0, first) + 1))
        group[2] = last

    # A group that is open: what it is, where it began, and where the last
    # value ended that is built directly in it. A building call counts in
    # the group around it, and what is in its own brackets in it alone.
    stack = [["top", 0, None]]
    for at, char in enumerate(text):
        if char in OPEN:
            if char == "(" and at in builds:
                stack.append(["build", at, None])
            elif char == "{" and stack[-1][0] in ("top", "block"):
                stack.append(["block", at, None])
            else:
                stack.append(["group", at, None])
        elif char in CLOSE:
            group = stack.pop()
            if group[0] == "build":
                name = re.search(r"\w+$", text[:group[1]])
                another(stack[-1], name.start(), at + 1)
            elif group[0] == "group" and group[2] is not None:
                # Brackets and braces alone order nothing: what such a group
                # holds is as if it stood in the group around it.
                another(stack[-1], group[1], at + 1)
        elif char == ";" and stack[-1][0] in ("top", "block"):
            stack[-1][2] = None
    assert len(stack) == 1, path
    print("%s: %d calls that build, %d places found, %d more where C says the order" % (
        path, len(builds), found, ordered))
    return found


if len(sys.argv) < 2:
    sys.exit(__doc__)
sys.exit(1 if sum([scan(path) for path in sys.argv[1:]]) != 0 else 0)
