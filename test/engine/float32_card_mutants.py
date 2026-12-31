# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of the code of float32 for a graphics card, for mutate.py:
float32_card.c, changed mechanically.

No card is needed to catch them. A mutant of the code that describes an
entry changes a word of the entry or changes none, and float32_parts.c
knows the entries by their digests. A mutant of what starts an entry asks
a card for something else, and card_run() is a function of float32_parts.c
there, which notes what it is asked. And what a function refuses,
float32_tests.c asks of a card that has failed. So the tests find no card
here unless RESONANCENET_CARDS in the environment gives a number (see
test/check.h): many mutants run at a time, and a mutant of an entry would
run on a card what no test has seen.

What an entry computes is set against the processor on cards, in
float32_tests.c: a digest says that an entry is the one that was measured
there, not what it computes."""

import os

import mutate

os.environ.setdefault("RESONANCENET_CARDS", "0")

# The code is the same for every processor.
STAGES = [mutate.RELEASE, mutate.SANITIZERS]
SUITES = "float32"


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
    ("CARD_OP_U_CONVERT", "CARD_OP_S_CONVERT"),
    ("CARD_OP_I_ADD", "CARD_OP_I_SUB"),
    ("CARD_OP_LOGICAL_OR", "CARD_OP_LOGICAL_AND"),
    ("CARD_OP_I_EQUAL", "CARD_OP_I_NOT_EQUAL"),
    ("CARD_OP_S_GREATER_THAN", "CARD_OP_S_LESS_THAN"),
    ("CARD_OP_SHIFT_RIGHT_LOGICAL", "CARD_OP_SHIFT_RIGHT_ARITHMETIC"),
    ("CARD_OP_BITWISE_OR", "CARD_OP_BITWISE_AND"),
    ("float32_card_holds", "float32_card_apart"),
    ("float32_code_word", "float32_code_wide"),
    ("float32_code_widen", "float32_code_low"),
    ("float32_code_make", "float32_code_make_signed"),
    ("float32_code_sum", "float32_code_product"),
    ("a", "b"),
    ("zero", "one"),
    ("upper", "lower"),
    ("top_upper", "top_lower"),
    ("high", "low"),
    ("large", "small"),
    ("large_field", "small_field"),
    ("large_negative", "small_negative"),
    ("first", "second"),
    ("mean", "squares"),
    ("mean_now", "squares_now"),
    ("more", "more_squares"),
    ("to_mean", "to_squares"),
    ("first_part", "second_part"),
    ("before", "with"),
    ("start", "step"),
    ("normed", "gradients"),
    ("rows", "length"),
    ("FLOAT32_CARD_THREADS", "FLOAT32_CARD_TOLD"),
    ("true", "false"),
    ("cosine", "sine"),
    ("cosine_negative", "sine_negative"),
    ("float32_sine", "float32_cosine"),
    ("FLOAT32_LOG2_E", "FLOAT32_LN_2"),
    ("lower_at", "upper_at"),
    ("told_low", "told_high"),
    ("shares", "scores"),
    ("float32_card_shift", "float32_card_turn_shift"),
    ("order", "starts"),
    ("row", "column"),
    ("now", "end"),
)
NAMES.update({
    "CARD_BOOL": ["CARD_WORD"],
    "CARD_OP_U_GREATER_THAN": ["CARD_OP_U_LESS_THAN", "CARD_OP_S_GREATER_THAN"],
    "CARD_OP_U_LESS_THAN": ["CARD_OP_U_GREATER_THAN"],
    "CARD_OP_SHIFT_LEFT_LOGICAL": ["CARD_OP_SHIFT_RIGHT_LOGICAL"],
    "CARD_OP_I_MUL": ["CARD_OP_I_ADD"],
    "CARD_OP_U_DIV": ["CARD_OP_U_MOD"],
    "CARD_OP_LOGICAL_NOT_EQUAL": ["CARD_OP_LOGICAL_OR"],
    "float32_card_writes": ["float32_card_apart"],
    "float32_code_root_of": ["float32_code_take"],
    "weights": ["first"],
    "gradients": ["second"],
    "sums": ["a"],
    "squares": ["values"],
    "back": ["values"],
    "rate": ["least"],
    "least": ["rate"],
    "weight": ["mean"],
    "negative": ["nothing"],
    "field": ["mantissa"],
    "mantissa": ["field"],
    "count": ["index"],
    "index": ["count"],
    "nothing": ["beyond"],
    "beyond": ["nothing"],
    "magnitude": ["number"],
    "root": ["bit"],
    "bit": ["root"],
    "odd": ["even"],
    "blocks": ["parameters"],
    "threads": ["count"],
    "there": ["first"],
    "most": ["held"],
    "scales": ["normed"],
    "total": ["sum"],
    "shift": ["each"],
    "largest": ["false"],
    "a_cosine": ["a_sine", "b_cosine"],
    "a_sine": ["a_cosine", "b_sine"],
    "b_cosine": ["b_sine", "a_cosine"],
    "b_sine": ["b_cosine", "a_sine"],
    "had": ["rows"],
    "period": ["first"],
    "turned": ["values"],
    "even": ["odd"],
    "causal": ["length"],
    "near": ["some"],
    "CARD_OP_U_MOD": ["CARD_OP_U_DIV"],
    "CARD_OP_BITWISE_XOR": ["CARD_OP_BITWISE_OR"],
    "added": ["rows"],
    "within": ["index"],
    "place": ["index"],
    "which": ["now"],
    "next": ["row"],
})

EQUIVALENT = [
]

mutate.mechanical("src/engine/float32_card.c", STAGES, SUITES, NAMES, EQUIVALENT)
