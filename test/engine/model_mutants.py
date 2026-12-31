# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of the model for mutate.py: model.c, changed mechanically,
and the limits in model.h."""

import mutate

STAGES = [mutate.RELEASE, mutate.SANITIZERS, mutate.GENERIC]
SUITES = "model"

# One name put for another of its kind.
NAMES = {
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
    # The limits that differ.
    "MODEL_WIDTH_MAX": ["MODEL_HIDDEN_MAX"],
    "MODEL_HIDDEN_MAX": ["MODEL_WIDTH_MAX"],
    "MODEL_TOKENS_MAX": ["MODEL_WIDTH_MAX"],
    "MODEL_PLACES_MAX": ["MODEL_WIDTH_MAX"],
    "MODEL_BLOCKS_MAX": ["MODEL_HIDDEN_MAX"],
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
    "squares": ["hidden"],
    "reading": ["added"],
    "given_terms": ["given_again_terms", "reading_terms"],
    "given_again_terms": ["given_terms"],
    "given_last_terms": ["given_terms"],
    "reading_terms": ["given_terms"],
    "squares_terms": ["given_again_terms"],
    "queries_terms": ["keys_terms"],
    "keys_terms": ["queries_terms"],
    "shares_terms": ["values_terms"],
    "values_terms": ["across_terms"],
    "across_terms": ["values_terms"],
    "scales": ["scales_again"],
    "scales_again": ["scales"],
    # The arrays of the way back.
    "back": ["back_between", "back_part"],
    "back_between": ["back"],
    "back_part": ["back_given", "back_between"],
    "back_given": ["back_part"],
    "back_queries": ["back_keys"],
    "back_keys": ["back_values"],
    "back_values": ["back_queries"],
    "back_hidden": ["hidden"],
    "back_scores": ["back_shares"],
    "back_shares": ["scores"],
    "scores": ["back_shares"],
    "head_back": ["head_reading"],
    "head_back_queries": ["head_back_keys"],
    "head_back_keys": ["head_back_values"],
    "head_back_values": ["head_back_queries"],
    "back_terms": ["back_turned_terms"],
    "back_turned_terms": ["back_terms"],
    "matrix_turned": ["given_turned"],
    "given_turned": ["matrix_turned"],
    "queries_turned": ["keys_turned"],
    "keys_turned": ["queries_turned"],
    "shares_turned": ["shares_terms"],
    "given_count": ["matrix_count"],
    "matrix_count": ["given_count"],
    "gradient": ["matrix"],
    "matrix": ["gradient"],
    "vectors": ["length"],
    # Sizes and counters.
    "rows": ["length"],
    "length": ["rows"],
    "sequences": ["context"],
    "context": ["sequences"],
    "places": ["context"],
    "wide": ["hidden"],
    "hidden": ["wide", "width"],
    "width": ["hidden"],
    "square": ["head"],
    "sequence": ["head"],
    "a": ["b"],
    "b": ["a"],
    "a_count": ["b_count"],
    "b_count": ["a_count"],
    "in": ["out"],
    # What is called.
    "nvfp4_quantize_transposable": ["nvfp4_quantize"],
    "nvfp4_quantize": ["nvfp4_quantize_transposable"],
    "true": ["false"],
    "false": ["true"],
    "nvfp4_valid": ["nvfp4_transposable"],
    "nvfp4_transposable": ["nvfp4_valid"],
    "nvfp4_elements_bytes": ["nvfp4_scales_bytes"],
    "nvfp4_scales_bytes": ["nvfp4_elements_bytes"],
    "float32_norm": ["float32_turn"],
}

# The mutants that are expected to pass, with the reason for each.
NO_BIT = "the three have no bit in common"
EQUIVALENT = [
    ("return a > b ? a : b;", "> -> >=", "the two are the same where it differs"),
    ("uint8_t most = 1;", "1 -> 0", "every kind has one term at least, and the most are no fewer"),
    ("most = shape->terms[kind] > most ? shape->terms[kind] : most;", "> -> >=",
     "assigns the value that is there"),
    ("return (uint64_t)block << 40 | (uint64_t)part << 8 | which;", "| -> ^ #1", NO_BIT),
    ("return (uint64_t)block << 40 | (uint64_t)part << 8 | which;", "| -> ^ #2", NO_BIT),
    ("-3, true);", "true -> false",
     "the shares of the scores that a row does not have are zero on the way forward, so they "
     "add nothing to the sum and what comes back to them is nothing either way",
     "static void model_head_back("),
    ("model_lay(&space, shape, sequences, context, memory, false);", "false -> true",
     "lays out the arrays of the way back as well, behind those of the way forward, which is "
     "all that the way forward touches"),
]

mutate.mechanical("src/engine/model.c", STAGES, SUITES, NAMES, EQUIVALENT)

# The limits of the interface.
HEADER = mutate.Region("src/engine/model.h")
for name, bits in (("MODEL_WIDTH_MAX", 16), ("MODEL_HIDDEN_MAX", 19), ("MODEL_TOKENS_MAX", 19),
                   ("MODEL_BLOCKS_MAX", 16), ("MODEL_PLACES_MAX", 19)):
    for other in (bits + 1, bits - 1):
        mutate.add("model.h: %s = 1 << %d" % (name, other), "src/engine/model.h",
                   HEADER.sub("%s = (size_t)1 << %d," % (name, bits),
                              "%s = (size_t)1 << %d," % (name, other)), STAGES, SUITES)
for other in (32, 128):
    mutate.add("model.h: MODEL_HEAD = %d" % other, "src/engine/model.h",
               HEADER.sub("MODEL_HEAD = 64,", "MODEL_HEAD = %d," % other), STAGES, SUITES)
for other in (1, 3):
    mutate.add("model.h: MODEL_TERMS_MAX = %d" % other, "src/engine/model.h",
               HEADER.sub("MODEL_TERMS_MAX = 2,", "MODEL_TERMS_MAX = %d," % other), STAGES,
               SUITES)
