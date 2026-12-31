#!/usr/bin/env python3
# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""Writes model_vectors.h, the known answers of the tests of the model.

The answers are from a model that shares nothing with the code under test.
It follows the words of model.h step by step, on the way forward and on the
way back, and takes each step from the models of the two modules below it:
a matrix of the format is the one that the model of nvfp4 writes, in exact
fractions, and a function of floats is what the model of float32 computes
in whole numbers. Only a product is computed here anew, as a sum of whole
numbers, since the fractions of the other model take too long for the
matrices of a model; the two are compared on two products before anything
is written. And before the gradients of a model are written, the loss of
one model is computed with the weights of each matrix moved a little
against their gradient: it comes down by what the gradient says.

Usage: model_vectors.py > model_vectors.h
"""

import math
import os
import sys
from fractions import Fraction
from hashlib import shake_256
from operator import mul

# The models of the modules that the model stands on. Importing them is not
# to leave their compiled form in the tree.
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from engine import float32_vectors as floats  # noqa: E402
from engine import nvfp4_vectors as matrices  # noqa: E402

HEAD = 64

# The kinds of place, in the order of model.h.
KINDS = ["EMBEDDING", "QUERY", "KEY", "VALUE", "READ", "FIRST", "SECOND", "OUTPUT", "GIVEN",
         "QUERIES", "KEYS", "SHARES", "VALUES", "READING", "GIVEN_AGAIN", "SQUARES",
         "GIVEN_LAST", "GRADIENTS"]
(EMBEDDING, QUERY, KEY, VALUE, READ, FIRST, SECOND, OUTPUT, GIVEN, QUERIES, KEYS, SHARES, VALUES,
 READING, GIVEN_AGAIN, SQUARES, GIVEN_LAST, GRADIENTS) = range(len(KINDS))

MINUS = 1 << 31
ONE = 0x3F800000


# Products.

# What is worked out once for a matrix, by the matrix itself, which is kept
# with it for as long as its number may be asked for.
AS_WHOLE = {}
AS_FLOATS = {}


def whole(matrix, known=AS_WHOLE):
    """The values of a matrix as whole numbers of 2^(exponent - 11): an
    element counts in halves, and a scale in units of 2^-10."""
    if id(matrix) not in known:
        table = {}
        result = []
        for i in range(matrix.rows * matrix.length):
            key = (matrix.code(i), matrix.scales[i // matrices.BLOCK])
            if key not in table:
                number = (matrices.element_value(key[0]) * matrices.scale_value(key[1])
                          * matrices.power(11))
                assert number.denominator == 1
                table[key] = int(number)
            result.append(table[key])
        known[id(matrix)] = (matrix, result)
    return known[id(matrix)][1]


def product_of(a, b):
    """The floats of the product of two matrices: each vector of the first
    with each vector of the second."""
    assert a.valid() and b.valid() and a.length == b.length
    left, right = whole(a), whole(b)
    unit = matrices.power(a.exponent + b.exponent - 22)
    result = []
    for i in range(a.rows):
        x = left[i * a.length:(i + 1) * a.length]
        for j in range(b.rows):
            total = sum(map(mul, x, right[j * b.length:(j + 1) * b.length]))
            result.append(matrices.float_bits(total * unit))
    return result


def product(a, b):
    """The product of two places: that of each term of the first with each
    term of the second, in this order, added up one after another."""
    total = None
    for one in a:
        for other in b:
            pair = product_of(one, other)
            total = pair if total is None else [floats.add(x, y) for x, y in zip(total, pair)]
    return total


def values_of(matrix, known=AS_FLOATS):
    """The values of a matrix as the bits of floats."""
    if id(matrix) not in known:
        known[id(matrix)] = (matrix, [matrices.float_bits(value) for value in matrix.values()])
    return known[id(matrix)][1]


def rest_of(bits, first):
    """What a first term leaves of floats: the floats less its values."""
    return [floats.add(one, value ^ MINUS) for one, value in zip(bits, values_of(first))]


def quantized(bits, rows, length, terms):
    """The terms of a place for its floats: the matrix nearest to them whose
    transpose is one as well, and with a second term such a matrix of the
    floats less the values of the first."""
    first = matrices.quantize_transposable(bits, rows, length)
    if terms == 1:
        return [first]
    return [first, matrices.quantize_transposable(rest_of(bits, first), rows, length)]


# The way forward.

class Model:
    def __init__(self, tokens, width, hidden, terms, embedding, blocks, output):
        self.tokens, self.width, self.hidden, self.terms = tokens, width, hidden, terms
        self.embedding, self.blocks, self.output = embedding, blocks, output


def rows_of(numbers, length):
    return [numbers[at:at + length] for at in range(0, len(numbers), length)]


def normed(vectors, width):
    return [bits for row in rows_of(vectors, width) for bits in floats.norm(row)[0]]


def turned(vectors, width, context):
    """Each vector turned by the place that it has in its sequence."""
    return [bits for place, row in enumerate(rows_of(vectors, width))
            for bits in floats.turn(row, place % context, False)]


def head_of(vectors, width, context, sequence, head):
    """The numbers of one head of one sequence, `context` vectors of 64."""
    starts = [(sequence * context + place) * width + head * HEAD for place in range(context)]
    return [bits for start in starts for bits in vectors[start:start + HEAD]]


def block_forward(vectors, model, block, sequences, context, kept=None):
    """The vectors that come out of a block. What the way back takes from
    the way forward goes into `kept`, if that is given."""
    terms, width = model.terms, model.width
    places = sequences * context
    given = quantized(normed(vectors, width), places, width, terms[GIVEN])
    queries = turned(product(given, block[QUERY]), width, context)
    keys = turned(product(given, block[KEY]), width, context)
    values = product(given, block[VALUE])
    heads = {}
    reading = [None] * (places * width)
    for sequence in range(sequences):
        for head in range(width // HEAD):
            asked = quantized(head_of(queries, width, context, sequence, head), context, HEAD,
                              terms[QUERIES])
            offered = quantized(head_of(keys, width, context, sequence, head), context, HEAD,
                                terms[KEYS])
            scores = rows_of(product(asked, offered), context)
            shares = [bits for place, row in enumerate(scores)
                      for bits in floats.softmax(row, -3, place + 1)]
            shared = quantized(shares, context, context, terms[SHARES])
            given_there = quantized(head_of(values, width, context, sequence, head), context,
                                    HEAD, terms[VALUES])
            read = product(shared, [term.transposed() for term in given_there])
            for place in range(context):
                at = (sequence * context + place) * width + head * HEAD
                reading[at:at + HEAD] = read[place * HEAD:(place + 1) * HEAD]
            heads[sequence, head] = (asked, offered, shares, shared, given_there)
    all_read = quantized(reading, places, width, terms[READING])
    between = [floats.add(x, y) for x, y in zip(vectors, product(all_read, block[READ]))]
    again = quantized(normed(between, width), places, width, terms[GIVEN_AGAIN])
    hidden = product(again, block[FIRST])
    squared = quantized([floats.square(bits) for bits in hidden], places, model.hidden,
                        terms[SQUARES])
    if kept is not None:
        kept.update(given=given, heads=heads, all_read=all_read, between=between, again=again,
                    hidden=hidden, squared=squared)
    return [floats.add(x, y) for x, y in zip(between, product(squared, block[SECOND]))]


def forward(model, tokens, sequences, context):
    """The vectors as they go into each block and come out of the last, and
    the shares of the tokens at every place."""
    width = model.width
    vectors = []
    for token in tokens:
        assert token < model.tokens
        row = values_of(model.embedding[0])[token * width:(token + 1) * width]
        for term in model.embedding[1:]:
            more = values_of(term)[token * width:(token + 1) * width]
            row = [floats.add(x, y) for x, y in zip(row, more)]
        vectors += row
    kept = [vectors]
    for block in model.blocks:
        vectors = block_forward(vectors, model, block, sequences, context)
        kept.append(vectors)
    last = quantized(normed(vectors, width), sequences * context, width, model.terms[GIVEN_LAST])
    scores = rows_of(product(last, model.output), model.tokens)
    shares = [bits for row in scores for bits in floats.softmax(row, 0, model.tokens)]
    return [bits for vectors in kept for bits in vectors], shares


# The way back.

def other_way(numbers, rows, length):
    """`rows` vectors of `length` the other way round: `length` vectors of
    `rows`."""
    return [numbers[i * length + j] for j in range(length) for i in range(rows)]


def at_random(bits, rows, length, terms, key, number):
    """The terms of a gradient: a matrix that is its floats on average, and
    with two terms the nearest matrix and then such a matrix of what that
    leaves."""
    if terms == 1:
        return [matrices.quantize_random(bits, rows, length, key, number)]
    first = matrices.quantize(bits, rows, length)
    return [first, matrices.quantize_random(rest_of(bits, first), rows, length, key, number)]


def number_of(block, part, which):
    """The number under which a gradient is quantized at random."""
    return block << 40 | part << 8 | which


def through(gradient, rows, given, matrix, terms, key, block, which):
    """The way back through the product of a matrix of a model with what it
    was given: the gradient of the matrix and that of what was given, from
    the gradient of the product, `rows` vectors of as many floats as the
    matrix has vectors."""
    count = matrix[0].rows
    along = at_random(other_way(gradient, rows, count), count, rows, terms, key,
                      number_of(block, 0, which + 1))
    of_matrix = product(along, [term.transposed() for term in given])
    across = at_random(gradient, rows, count, terms, key, number_of(block, 0, which))
    return of_matrix, product(across, [term.transposed() for term in matrix])


def norm_back(vectors, gradients, width):
    """The way back through float32_norm() of vectors."""
    out = []
    for row, gradient in zip(rows_of(vectors, width), rows_of(gradients, width)):
        out += floats.norm_back(*floats.norm(row), gradient)
    return out


def block_back(vectors, gradient, model, block, at, sequences, context, key):
    """The gradients of the six matrices of a block and that of the vectors
    that go into it, from that of the vectors that come out."""
    terms, width = model.terms, model.width
    places = sequences * context
    count = terms[GRADIENTS]
    kept = {}
    block_forward(vectors, model, block, sequences, context, kept)
    out = {}

    # The second half.
    out[SECOND], of_squares = through(gradient, places, kept["squared"], block[SECOND], count,
                                      key, at, 0)
    of_hidden = [floats.square_back(u, g) for u, g in zip(kept["hidden"], of_squares)]
    out[FIRST], of_again = through(of_hidden, places, kept["again"], block[FIRST], count, key,
                                   at, 2)
    of_between = [floats.add(x, y)
                  for x, y in zip(gradient, norm_back(kept["between"], of_again, width))]

    # The first half.
    out[READ], of_reading = through(of_between, places, kept["all_read"], block[READ], count,
                                    key, at, 4)
    of_queries = [None] * (places * width)
    of_keys = [None] * (places * width)
    of_values = [None] * (places * width)
    for sequence in range(sequences):
        for head in range(width // HEAD):
            asked, offered, shares, shared, given_there = kept["heads"][sequence, head]
            part = sequence * (width // HEAD) + head + 1
            of_read = head_of(of_reading, width, context, sequence, head)
            across = at_random(of_read, context, HEAD, count, key, number_of(at, part, 0))
            along = at_random(other_way(of_read, context, HEAD), HEAD, context, count, key,
                              number_of(at, part, 1))
            of_shares = rows_of(product(across, given_there), context)
            head_values = product([term.transposed() for term in shared], along)
            of_scores = [bits for place, row in enumerate(rows_of(shares, context))
                         for bits in floats.softmax_back(row, of_shares[place], -3, place + 1)]
            across = at_random(of_scores, context, context, count, key, number_of(at, part, 2))
            along = at_random(other_way(of_scores, context, context), context, context, count,
                              key, number_of(at, part, 3))
            head_queries = product(across, [term.transposed() for term in offered])
            head_keys = product(along, [term.transposed() for term in asked])
            for place in range(context):
                start = (sequence * context + place) * width + head * HEAD
                of_queries[start:start + HEAD] = head_queries[place * HEAD:(place + 1) * HEAD]
                of_keys[start:start + HEAD] = head_keys[place * HEAD:(place + 1) * HEAD]
                of_values[start:start + HEAD] = head_values[place * HEAD:(place + 1) * HEAD]
    of_queries = [bits for place, row in enumerate(rows_of(of_queries, width))
                  for bits in floats.turn(row, place % context, True)]
    of_keys = [bits for place, row in enumerate(rows_of(of_keys, width))
               for bits in floats.turn(row, place % context, True)]
    out[QUERY], of_given = through(of_queries, places, kept["given"], block[QUERY], count, key,
                                   at, 6)
    out[KEY], more = through(of_keys, places, kept["given"], block[KEY], count, key, at, 8)
    of_given = [floats.add(x, y) for x, y in zip(of_given, more)]
    out[VALUE], more = through(of_values, places, kept["given"], block[VALUE], count, key, at,
                               10)
    of_given = [floats.add(x, y) for x, y in zip(of_given, more)]
    return out, [floats.add(x, y)
                 for x, y in zip(of_between, norm_back(vectors, of_given, width))]


def backward(model, tokens, targets, kept, shares, sequences, context, key):
    """The gradients of every matrix of a model, for the loss that is the
    sum over all places of minus the logarithm of the share of the token
    that follows: of the embedding, of the blocks, of the output matrix."""
    terms, width = model.terms, model.width
    places = sequences * context
    blocks = len(model.blocks)
    vectors = rows_of(kept, places * width)
    of_scores = list(shares)
    for place, target in enumerate(targets):
        assert target < model.tokens
        at = place * model.tokens + target
        of_scores[at] = floats.add(of_scores[at], ONE | MINUS)
    last = quantized(normed(vectors[blocks], width), places, width, terms[GIVEN_LAST])
    of_output, of_last = through(of_scores, places, last, model.output, terms[GRADIENTS], key,
                                 blocks, 0)
    gradient = norm_back(vectors[blocks], of_last, width)
    of_blocks = [None] * blocks
    for at in reversed(range(blocks)):
        of_blocks[at], gradient = block_back(vectors[at], gradient, model, model.blocks[at], at,
                                             sequences, context, key)
    of_embedding = [0] * (model.tokens * width)
    for place, token in enumerate(tokens):
        row = of_embedding[token * width:(token + 1) * width]
        more = gradient[place * width:(place + 1) * width]
        of_embedding[token * width:(token + 1) * width] = [floats.add(x, y)
                                                           for x, y in zip(row, more)]
    return of_embedding, of_blocks, of_output


# The inputs of the tests.

def stream(label, numbers, count):
    return shake_256(label + bytes(numbers)).digest(count)


def drawn_floats(case, kind, block, term, count, power):
    """Floats of a matrix of a case, by their bits: whole numbers of 16 bits
    with a sign, from -32768 on, times 2^(power - 15)."""
    data = stream(b"ResonanceNet model test floats", [case, kind, block, term], 2 * count)
    return [floats.made((int.from_bytes(data[2 * i:2 * i + 2], "little") - 32768)
                        * floats.power(power - 15)) for i in range(count)]


def drawn_tokens(case, count, tokens):
    data = stream(b"ResonanceNet model test tokens", [case], 2 * count)
    return [int.from_bytes(data[2 * i:2 * i + 2], "little") % tokens for i in range(count)]


# How large the floats of each matrix are, as a power of two: its first
# term, and its second 4 below that.
POWERS = {EMBEDDING: 0, QUERY: -2, KEY: -2, VALUE: -2, READ: -3, FIRST: -2, SECOND: -3,
          OUTPUT: -2}


def drawn_matrix(case, kind, block, terms, rows, length):
    """The terms of a matrix of a model: the embedding as the nearest
    matrices, every other as the nearest whose transpose is a matrix."""
    quantize = matrices.quantize if kind == EMBEDDING else matrices.quantize_transposable
    return [quantize(drawn_floats(case, kind, block, term, rows * length,
                                  POWERS[kind] - 4 * term), rows, length)
            for term in range(terms)]


def drawn_model(case, tokens, width, hidden, blocks, terms):
    sizes = sizes_of(width, hidden)
    return Model(tokens, width, hidden, terms,
                 drawn_matrix(case, EMBEDDING, 0, terms[EMBEDDING], tokens, width),
                 [{kind: drawn_matrix(case, kind, block, terms[kind], *sizes[kind])
                   for kind in sizes} for block in range(blocks)],
                 drawn_matrix(case, OUTPUT, 0, terms[OUTPUT], tokens, width))


def drawn_targets(case, count, tokens):
    data = stream(b"ResonanceNet model test targets", [case], 2 * count)
    return [int.from_bytes(data[2 * i:2 * i + 2], "little") % tokens for i in range(count)]


def drawn_key(case):
    return stream(b"ResonanceNet model test key", [case], 32)


def sizes_of(width, hidden):
    return {QUERY: (width, width), KEY: (width, width), VALUE: (width, width),
            READ: (width, width), FIRST: (hidden, width), SECOND: (width, hidden)}


def drawn_weights(case, tokens, width, hidden, blocks):
    """The weights of a model: for each matrix the floats that are drawn for
    its first term."""
    sizes = sizes_of(width, hidden)
    return {
        EMBEDDING: drawn_floats(case, EMBEDDING, 0, 0, tokens * width, POWERS[EMBEDDING]),
        OUTPUT: drawn_floats(case, OUTPUT, 0, 0, tokens * width, POWERS[OUTPUT]),
        "blocks": [{kind: drawn_floats(case, kind, block, 0, rows * length, POWERS[kind])
                    for kind, (rows, length) in sizes.items()} for block in range(blocks)],
    }


def set_matrix(bits, rows, length, terms, by_vectors):
    """The terms of a matrix of a model from its weights, as model_set() is
    to write them."""
    quantize = matrices.quantize if by_vectors else matrices.quantize_transposable
    first = quantize(bits, rows, length)
    if terms == 1:
        return [first]
    return [first, quantize(rest_of(bits, first), rows, length)]


def set_model(weights, tokens, width, hidden, terms):
    sizes = sizes_of(width, hidden)
    return Model(tokens, width, hidden, terms,
                 set_matrix(weights[EMBEDDING], tokens, width, terms[EMBEDDING], True),
                 [{kind: set_matrix(block[kind], *sizes[kind], terms[kind], False)
                   for kind in sizes} for block in weights["blocks"]],
                 set_matrix(weights[OUTPUT], tokens, width, terms[OUTPUT], False))


def digest(bits):
    return shake_256(b"".join(one.to_bytes(4, "little") for one in bits)).hexdigest(32)


def terms_of(pattern):
    """The terms of every kind from a number: 1, and 2 where its bit of the
    kind is set."""
    return [1 + (pattern >> kind & 1) for kind in range(len(KINDS))]


# The cases of the way forward: number, tokens, width, hidden, blocks,
# sequences, context and the pattern of the terms. The first is the
# smallest model there is. Then two heads, two sequences and two blocks,
# with sizes that all differ; a context of 128 tokens; and every kind of
# the way forward with two terms. The next ten have two terms where a bit
# of the number of the kind is set, and where it is not: any two kinds
# differ in one of them. The last two have three of what the others have
# one or two of: heads and a context of three times 64 tokens, then blocks
# and sequences.
FORWARD = (1 << GRADIENTS) - 1
CASES = [
    (1, 64, 64, 64, 1, 1, 64, 0),
    (2, 192, 128, 256, 2, 2, 64, 0),
    (3, 128, 64, 192, 1, 1, 128, 0),
    (4, 64, 64, 128, 2, 1, 64, FORWARD),
    (5, 128, 128, 64, 1, 2, 64, FORWARD),
] + [(6 + 2 * bit + other, 64, 64, 64, 1, 1, 64,
      sum(1 << kind for kind in range(GRADIENTS) if (kind >> bit & 1) != other))
     for bit in range(5) for other in range(2)] + [
    (16, 64, 192, 64, 1, 1, 192, 0),
    (17, 128, 64, 128, 3, 3, 64, 0x0a5a5),
]

# The cases of both ways, in which the model is set from its weights: the
# smallest model; sizes that all differ, with two heads, sequences and
# blocks; every kind with two terms; the ten patterns again, now over all
# kinds; two blocks and two sequences with terms of both numbers; a
# context of 128 tokens, where the scores of a head are more than what it
# reads; and sizes that all differ with two terms for every second kind,
# and for the others, so that a matrix and what it is given never have as
# many.
ALL = (1 << len(KINDS)) - 1
BOTH = [
    (18, 64, 64, 64, 1, 1, 64, 0),
    (19, 192, 128, 256, 2, 2, 64, 0),
    (20, 64, 64, 128, 2, 1, 64, ALL),
] + [(21 + 2 * bit + other, 64, 64, 64, 1, 1, 64,
      sum(1 << kind for kind in range(len(KINDS)) if (kind >> bit & 1) != other))
     for bit in range(5) for other in range(2)] + [
    (31, 64, 64, 64, 2, 2, 64, 0x2a5a5),
    (32, 64, 64, 64, 1, 1, 128, 0),
    (33, 128, 64, 192, 1, 1, 64, 0x15555),
    (34, 128, 64, 192, 1, 1, 64, 0x2aaaa),
]


def check_products():
    """The products of whole numbers are those of the other model."""
    a = matrices.quantize_transposable(drawn_floats(0, 0, 0, 0, 64 * 64, 0), 64, 64)
    b = matrices.quantize_transposable(drawn_floats(0, 1, 0, 0, 128 * 64, -30), 128, 64)
    exact = [matrices.rounded(total, a.exponent + b.exponent - 20)
             for total in matrices.sums(a, b)]
    assert product_of(a, b) == exact
    assert product_of(b, a) == [exact[i * 128 + j] for j in range(128) for i in range(64)]


def as_float(bits):
    return float(floats.value(bits))


def loss_of(shares, targets, tokens):
    """The sum over all places of minus the logarithm of the share of the
    token that follows."""
    return -sum(math.log(as_float(shares[place * tokens + target]))
                for place, target in enumerate(targets))


def check_gradients():
    """The gradients are how the loss changes. The smallest model with two
    terms of every kind, which is its weights nearly to their last bits:
    with the weights of one matrix a fiftieth of their size further against
    their gradient, the loss comes down by the step times the square of the
    size of the gradient. The loss bends on that way and the matrices of a
    model are not its weights, for which a seventh either way is left: with
    this step the eight matrices come to between 0.93 and 1.10 of it."""
    case, tokens, width, hidden, blocks, sequences, context = 0, 64, 64, 64, 1, 1, 64
    terms = terms_of(ALL)
    weights = drawn_weights(case, tokens, width, hidden, blocks)
    inputs = drawn_tokens(case, sequences * context, tokens)
    targets = drawn_targets(case, sequences * context, tokens)
    model = set_model(weights, tokens, width, hidden, terms)
    kept, shares = forward(model, inputs, sequences, context)
    loss = loss_of(shares, targets, tokens)
    of_embedding, of_blocks, of_output = backward(model, inputs, targets, kept, shares,
                                                  sequences, context, drawn_key(case))
    named = [(weights, EMBEDDING, of_embedding), (weights, OUTPUT, of_output)] + [
        (weights["blocks"][0], kind, of_blocks[0][kind])
        for kind in (QUERY, KEY, VALUE, READ, FIRST, SECOND)]
    for holder, kind, gradient in named:
        before = holder[kind]
        g = [as_float(bits) for bits in gradient]
        w = [as_float(bits) for bits in before]
        square = sum(x * x for x in g)
        step = 0.02 * math.sqrt(sum(x * x for x in w) / square)
        holder[kind] = [floats.float_of(Fraction(x) - Fraction(step) * Fraction(y))
                        for x, y in zip(w, g)]
        moved = set_model(weights, tokens, width, hidden, terms)
        change = loss_of(forward(moved, inputs, sequences, context)[1], targets, tokens) - loss
        holder[kind] = before
        assert -8 / 7 * step * square < change < -6 / 7 * step * square, (KINDS[kind], change,
                                                                          step * square)
    AS_WHOLE.clear()
    AS_FLOATS.clear()


def all_gradients(of_embedding, of_blocks, of_output):
    """The gradients of a model in the order in which they are hashed: of
    the embedding, of the output matrix, and of the matrices of each block
    as model.h has them."""
    out = of_embedding + of_output
    for block in of_blocks:
        for kind in (QUERY, KEY, VALUE, READ, FIRST, SECOND):
            out += block[kind]
    return out


def main():
    check_products()
    check_gradients()
    out = ["""// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Known answers for the tests of the model, written by model_vectors.py:
// do not edit. The model there follows the words of model.h with the
// models of nvfp4 and of float32.

#ifndef TEST_MODEL_VECTORS_H
#define TEST_MODEL_VECTORS_H

#include <stddef.h>
#include <stdint.h>

// A model and its tokens are drawn from SHAKE256. The floats of a term of
// a matrix are the stream over "ResonanceNet model test floats" and four
// bytes: the number of the case, the kind of the matrix as model.h counts
// it, the number of the block, which is zero for the two matrices outside
// the blocks, and the term. Two bytes give a float, the lowest first: the
// number that they are less 32768, times 2^(power - 15), where the power
// of a first term is by its kind 0 for the embedding, -3 for the read and
// the second matrix and -2 for the others, and that of a second term is 4
// less. The embedding is quantized by nvfp4_quantize() and every other
// matrix by nvfp4_quantize_transposable(). The tokens are the stream over
// "ResonanceNet model test tokens" and the number of the case, two bytes for
// each, the lowest first, as a number modulo the tokens of the model.
//
// A kind has two terms where its bit of `two` is set. `vectors` and
// `shares` are SHAKE256 of what model_forward() writes, four bytes for
// each float with the lowest first, 32 bytes of it in hexadecimal.
//
// With `gradients` the model is not drawn term by term. Its weights are
// the floats that are drawn for the first term of each matrix, and
// model_set() makes the model of them. The targets are drawn as the
// tokens are, over "ResonanceNet model test targets", and the key is 32 bytes
// of the stream over "ResonanceNet model test key" and the number of the
// case. `gradients` is SHAKE256 of what model_back() writes: the gradient
// of the embedding, of the output matrix, and of the six matrices of each
// block in the order of model.h.
struct model_case {
    uint8_t number;
    size_t tokens;
    size_t width;
    size_t hidden;
    size_t blocks;
    size_t sequences;
    size_t context;
    uint32_t two;
    const char *vectors;
    const char *shares;
    const char *gradients;
};

static const struct model_case model_cases[] = {"""]
    for number, tokens, width, hidden, blocks, sequences, context, pattern in CASES + BOTH:
        terms = terms_of(pattern)
        inputs = drawn_tokens(number, sequences * context, tokens)
        both = number >= BOTH[0][0]
        if both:
            model = set_model(drawn_weights(number, tokens, width, hidden, blocks), tokens,
                              width, hidden, terms)
        else:
            model = drawn_model(number, tokens, width, hidden, blocks, terms)
        vectors, shares = forward(model, inputs, sequences, context)
        out.append(f"    {{{number}, {tokens}, {width}, {hidden}, {blocks}, {sequences}, "
                   f"{context}, 0x{pattern:05x},")
        out.append(f'     "{digest(vectors)}",')
        if both:
            gradients = backward(model, inputs, drawn_targets(number, sequences * context, tokens),
                                 vectors, shares, sequences, context, drawn_key(number))
            out.append(f'     "{digest(shares)}",')
            out.append(f'     "{digest(all_gradients(*gradients))}"}},')
        else:
            out.append(f'     "{digest(shares)}", nullptr}},')
        AS_WHOLE.clear()
        AS_FLOATS.clear()
    out.append("};\n")
    out.append("#endif")
    print("\n".join(out))


if __name__ == "__main__":
    main()
