# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of the code of the model for a graphics card, for mutate.py:
model_card.c, changed mechanically.

A mutant of the code that describes one of its two entries changes a word
of the entry or changes none, and model_parts.c knows the entries by their
digests. The other mutants start other programs, or the same on other
pieces, and are caught by what a card holds afterwards: the matrices, the
shares, the vectors and the gradients of the processor. A card that
computes on the processor serves for that, in memory of the mutant's own
process: the software device of Vulkan, which the environment is set to
here unless it says otherwise (see test/check.h). There a program that
reads or writes beside a piece of its own ends the tests, which model_parts.c
gives every piece of a run memory of its own for. No mutant runs on a card
of the machine."""

import os

import mutate

os.environ.setdefault("VK_LOADER_DRIVERS_SELECT", "*lvp*")
os.environ.setdefault("RESONANCENET_CARD_KINDS", "6")
os.environ.setdefault("RESONANCENET_CARDS", "1")

# The code is the same for every processor.
STAGES = [mutate.RELEASE, mutate.SANITIZERS]
SUITES = "model"


def pairs(*names):
    """Each name of a pair put for the other."""
    swaps = {}
    for one, other in names:
        swaps[one] = [other]
        swaps[other] = [one]
    return swaps


# One name put for another of its kind.
NAMES = pairs(
    ("CARD_WORD", "CARD_WIDE"),
    ("CARD_OP_U_DIV", "CARD_OP_U_MOD"),
    ("CARD_OP_SHIFT_LEFT_LOGICAL", "CARD_OP_SHIFT_RIGHT_LOGICAL"),
    ("model_card_code_wide", "model_card_code_word"),
    ("model_card_heads", "model_card_minus"),
    ("model_card_quantize", "model_card_quantize_random"),
    ("model_card_forward_bytes", "model_card_back_bytes"),
    ("float32_card_norm", "float32_card_norm_back"),
    ("float32_card_square", "float32_card_square_back"),
    ("float32_card_softmax", "float32_card_softmax_back"),
    ("nvfp4_card_quantize", "nvfp4_card_quantize_transposable"),
    ("in", "out"),
    ("from", "to"),
    ("head", "place"),
    ("sequence", "at"),
    ("rows", "length"),
    ("scales", "scales_again"),
    ("hidden", "squares"),
    ("order", "starts"),
    ("tokens", "targets"),
    ("back_terms", "back_turned_terms"),
    ("matrix_turned", "given_turned"),
    ("of_matrix", "of_given"),
    ("as_is", "turned"),
    ("weights", "rest"),
    ("sequences", "context"),
    ("true", "false"),
    ("a", "b"),
    ("a_count", "b_count"),
)
NAMES.update({
    # The kinds of place.
    "MODEL_EMBEDDING": ["MODEL_OUTPUT"],
    "MODEL_QUERY": ["MODEL_KEY"],
    "MODEL_KEY": ["MODEL_VALUE"],
    "MODEL_VALUE": ["MODEL_QUERY"],
    "MODEL_READ": ["MODEL_SECOND"],
    "MODEL_FIRST": ["MODEL_SECOND"],
    "MODEL_SECOND": ["MODEL_READ"],
    "MODEL_OUTPUT": ["MODEL_READ"],
    "MODEL_GIVEN": ["MODEL_GIVEN_AGAIN", "MODEL_GIVEN_LAST"],
    "MODEL_GIVEN_AGAIN": ["MODEL_GIVEN"],
    "MODEL_GIVEN_LAST": ["MODEL_GIVEN"],
    "MODEL_QUERIES": ["MODEL_KEYS"],
    "MODEL_KEYS": ["MODEL_QUERIES", "MODEL_VALUES"],
    "MODEL_VALUES": ["MODEL_KEYS", "MODEL_SHARES"],
    "MODEL_SHARES": ["MODEL_VALUES"],
    "MODEL_READING": ["MODEL_GIVEN"],
    "MODEL_SQUARES": ["MODEL_GIVEN_AGAIN"],
    "MODEL_GRADIENTS": ["MODEL_GIVEN"],
    "CARD_BOOL": ["CARD_WORD"],
    "CARD_OP_I_MUL": ["CARD_OP_I_ADD"],
    "CARD_OP_I_ADD": ["CARD_OP_I_MUL"],
    "CARD_OP_U_CONVERT": ["CARD_OP_S_CONVERT"],
    "CARD_OP_BITWISE_AND": ["CARD_OP_BITWISE_OR"],
    "CARD_OP_BITWISE_XOR": ["CARD_OP_BITWISE_OR"],
    "CARD_OP_I_NOT_EQUAL": ["CARD_OP_I_EQUAL"],
    "CARD_OP_U_LESS_THAN": ["CARD_OP_U_GREATER_THAN"],
    # The matrices of a block, and the arrays of a run.
    "query": ["key"],
    "key": ["value"],
    "value": ["query"],
    "read": ["second"],
    "first": ["second"],
    "second": ["read"],
    "embedding": ["output"],
    "output": ["embedding"],
    "queries": ["keys", "values"],
    "keys": ["queries"],
    "values": ["keys"],
    "head_queries": ["head_keys"],
    "head_keys": ["head_values"],
    "head_values": ["head_queries"],
    "head_reading": ["head_values"],
    "given": ["given_again"],
    "given_again": ["given"],
    "between": ["added"],
    "added": ["between"],
    "reading": ["values"],
    "scores": ["back_shares"],
    "back_shares": ["scores"],
    "spare": ["scores"],
    "work": ["spare"],
    "given_terms": ["given_again_terms", "given_last_terms"],
    "given_again_terms": ["given_terms"],
    "given_last_terms": ["given_terms"],
    "queries_terms": ["keys_terms"],
    "keys_terms": ["queries_terms", "values_terms"],
    "values_terms": ["keys_terms"],
    "shares_terms": ["values_terms"],
    "across_terms": ["values_terms"],
    "reading_terms": ["given_terms"],
    "squares_terms": ["given_again_terms"],
    "queries_turned": ["keys_turned"],
    "keys_turned": ["queries_turned"],
    "shares_turned": ["shares_terms"],
    "back": ["back_between", "back_part"],
    "back_between": ["back"],
    "back_part": ["back_given"],
    "back_given": ["back_part"],
    "back_queries": ["back_keys"],
    "back_keys": ["back_values"],
    "back_values": ["back_queries"],
    "back_hidden": ["hidden"],
    "head_back": ["head_back_values"],
    "head_back_queries": ["head_back_keys"],
    "head_back_keys": ["head_back_values"],
    "head_back_values": ["head_back_queries"],
    "width": ["hidden"],
    "wide": ["hidden", "square"],
    "square": ["wide"],
    "places": ["all"],
    "all": ["places"],
    "count": ["terms_count"],
    "matrix": ["given"],
    "gradient": ["turned"],
    "shares": ["vectors"],
    "vectors": ["shares"],
    "number": ["step"],
    "most": ["work"],
    "floats": ["count"],
    "block": ["place"],
    "memory": ["exponents"],
    "exponents": ["memory"],
    "largest": ["floats"],
})

FOURS = "the bytes of every piece are a multiple of four, which the two bring to the same 64"
COUNTED = "where the pieces are only counted, the memory is not looked at"
ONE_MATRIX = "the step is from one matrix to the next, and there is one"
NO_BIT_SHARED = "the two have no bit in common"
LAY_SPACE = ("return model_card_lay_space(&space, shape, sequences, context, "
             "(struct card_memory){0}, true,")

EQUIVALENT = [
    ("from->taken += (bytes + 63) / 64 * 64;", "63 -> 62", FOURS),
    ("return (floats * sizeof(float) + 63) / 64 * 64 + nvfp4_card_exponents_bytes(1, floats);",
     "63 -> 62", FOURS),
    ("const size_t rest_bytes = (floats * sizeof(float) + 63) / 64 * 64;", "63 -> 62", FOURS),
    ("return model_card_lay_model(&model, shape, (struct card_memory){0}, true);", "0 -> 1",
     COUNTED),
    ("return model_card_lay_floats(&floats, nullptr, shape, (struct card_memory){0}, true);",
     "0 -> 1", COUNTED),
    (LAY_SPACE, "0 -> 1", COUNTED),
    ("return float32_card_norm(card, space->given, (struct card_memory){0},", "0 -> 1",
     "a piece of no bytes is no scales, wherever it lies"),
    ("key, number + 1, 0) ||", "0 -> 1", ONE_MATRIX),
    ("number, 0) &&", "0 -> 1", ONE_MATRIX),
    ("size_t most = 1;", "1 -> 0", "every kind has a term, so the most are one at least"),
    ("return a > b ? a : b;", "> -> >=",
     "where the two are equal, either of them is the result"),
    ("return (uint64_t)block << 40 | (uint64_t)part << 8 | which;", "| -> ^", NO_BIT_SHARED),
    ("all * context, context, -3, true) &&", "true -> false",
     "the shares of the places that a place does not read are zero, and add nothing to the "
     "sum that the way back takes"),
    ("const size_t floats = a[0].count * a[0].rows * b[0].rows;", "a -> b #1",
     "nvfp4_card_products() refuses two that have not as many matrices"),
    ("model_card_larger(nvfp4_card_exponents_bytes(1, wide),", "wide -> square",
     "where a head has as many places as numbers, the scores of the heads are as many floats "
     "as the vectors; where it has more, their exponents one head at a time take no less"),
    ("for (size_t token = 0; token < shape->tokens; token++) {", "< -> <=",
     "what the loop then writes behind the last token is what is written there next in any "
     "case, and what it adds up is not read again"),
    ("memory.bytes >= model_card_back_bytes(shape, sequences, context));",
     "model_card_back_bytes -> model_card_forward_bytes",
     "the last piece of the way back ends where its bytes end, and card_part() refuses a "
     "piece that the memory has not"),
]

mutate.mechanical("src/engine/model_card.c", STAGES, SUITES, NAMES, EQUIVALENT)
mutate.mechanical("src/engine/model_card.h", STAGES, SUITES, {}, [])
