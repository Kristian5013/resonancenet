# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of nvfp4 for mutate.py: the code for the processor, changed
mechanically, and the numbers of the format in nvfp4.h. The code for a
graphics card has its own in nvfp4_card_mutants.py.

None of these is caught on a card, so the tests may as well leave the cards
alone, which RESONANCENET_CARDS=0 in the environment tells them to: a run then
takes a fraction of the time."""

import mutate

# The Nehalem has no AVX2, so there a mutant is caught that runs the AVX2
# code without asking.
STAGES = [mutate.RELEASE, mutate.SANITIZERS, mutate.GENERIC, mutate.NEHALEM]
SUITES = "nvfp4"

# One name put for another of its kind.
NAMES = {
    # The instructions of the AVX2 code.
    "_mm256_add_epi8": ["_mm256_sub_epi8"],
    "_mm256_add_epi32": ["_mm256_sub_epi32"],
    "_mm256_sub_epi32": ["_mm256_add_epi32"],
    "_mm256_add_epi64": ["_mm256_sub_epi64"],
    "_mm_add_epi8": ["_mm_sub_epi8"],
    "_mm_add_epi32": ["_mm_sub_epi32"],
    "_mm_add_epi64": ["_mm_sub_epi64"],
    "_mm256_and_si256": ["_mm256_or_si256"],
    "_mm256_or_si256": ["_mm256_and_si256", "_mm256_xor_si256"],
    "_mm256_andnot_si256": ["_mm256_and_si256"],
    "_mm_and_si128": ["_mm_or_si128"],
    "_mm_or_si128": ["_mm_and_si128", "_mm_xor_si128"],
    "_mm256_min_epu8": ["_mm256_max_epu8"],
    "_mm256_max_epu8": ["_mm256_min_epu8"],
    "_mm256_max_epu32": ["_mm256_min_epu32"],
    "_mm_min_epu8": ["_mm_max_epu8"],
    "_mm_max_epu8": ["_mm_min_epu8"],
    "_mm_max_epu32": ["_mm_min_epu32"],
    "_mm256_cmpgt_epi8": ["_mm256_cmpeq_epi8"],
    "_mm256_cmpeq_epi8": ["_mm256_cmpgt_epi8"],
    "_mm256_cmpgt_epi32": ["_mm256_cmpeq_epi32"],
    "_mm_cmpgt_epi8": ["_mm_cmpeq_epi8"],
    "_mm_cmpeq_epi8": ["_mm_cmpgt_epi8"],
    "_mm256_srli_epi16": ["_mm256_slli_epi16"],
    "_mm256_slli_epi16": ["_mm256_srli_epi16"],
    "_mm256_srli_epi32": ["_mm256_slli_epi32", "_mm256_srai_epi32"],
    "_mm256_slli_epi32": ["_mm256_srli_epi32"],
    "_mm_srli_epi16": ["_mm_slli_epi16"],
    "_mm_srli_epi32": ["_mm_slli_epi32"],
    "_mm_srli_si128": ["_mm_slli_si128"],
    "_mm256_sllv_epi64": ["_mm256_srlv_epi64"],
    "_mm256_subs_epu8": ["_mm256_sub_epi8"],
    "_mm256_unpacklo_epi32": ["_mm256_unpackhi_epi32"],
    "_mm256_unpackhi_epi32": ["_mm256_unpacklo_epi32"],
    "_mm256_unpacklo_epi64": ["_mm256_unpackhi_epi64"],
    "_mm256_unpackhi_epi64": ["_mm256_unpacklo_epi64"],
    "_mm_unpacklo_epi16": ["_mm_unpackhi_epi16"],
    "_mm256_cvtepu8_epi32": ["_mm256_cvtepi8_epi32"],
    "_mm256_cvtepu8_epi64": ["_mm256_cvtepi8_epi64"],
    "_mm256_cvtepu32_epi64": ["_mm256_cvtepi32_epi64"],
    "_mm256_cvtepi32_epi64": ["_mm256_cvtepu32_epi64"],
    "_mm256_packs_epi32": ["_mm256_packus_epi32"],
    "_mm256_madd_epi16": ["_mm256_mullo_epi16"],
    "_mm256_maddubs_epi16": ["_mm256_mullo_epi16"],
    "_mm256_castsi256_si128": ["_mm256_extracti128_si256"],
    "_mm256_loadu_si256": ["_mm256_load_si256"],
    "_mm_loadu_si128": ["_mm_load_si128"],
    "_mm256_set1_epi8": ["_mm256_set1_epi16"],
    "_mm256_set1_epi32": ["_mm256_set1_epi16"],
    "_mm_set1_epi8": ["_mm_set1_epi16"],
    "_mm_set1_epi32": ["_mm_set1_epi16"],
    "_mm256_setr_epi32": ["_mm256_set_epi32"],
    "_mm_setr_epi8": ["_mm_set_epi8"],
    "_mm256_setr_epi8": ["_mm256_set_epi8"],
    "_mm_cvtsi128_si64": ["_mm_cvtsi128_si32"],
    # The numbers of the format and of the code.
    "NVFP4_BLOCK": ["NVFP4_GROUP"],
    "NVFP4_GROUP": ["NVFP4_BLOCK", "NVFP4_QUAD"],
    "NVFP4_QUAD": ["NVFP4_GROUP", "NVFP4_PIECE"],
    "NVFP4_PIECE": ["NVFP4_QUAD"],
    "NVFP4_TILE": ["NVFP4_MIDDLES"],
    "NVFP4_MIDDLES": ["NVFP4_TILE"],
    "NVFP4_LENGTH_MAX": ["NVFP4_PIECE"],
    "NVFP4_SCALE_MAX": ["NVFP4_BLOCK"],
    "NVFP4_EXPONENT_MIN": ["NVFP4_EXPONENT_MAX"],
    "NVFP4_EXPONENT_MAX": ["NVFP4_EXPONENT_MIN"],
    "NVFP4_FLOAT_EXPONENT_MIN": ["NVFP4_FLOAT_EXPONENT_MAX"],
    "NVFP4_FLOAT_EXPONENT_MAX": ["NVFP4_FLOAT_EXPONENT_MIN"],
    "NVFP4_SUM_EXPONENT": ["NVFP4_EXPONENT_MIN"],
    # The parts of a scale, and the functions of a back end as they are
    # called and as they are listed.
    "nvfp4_scale_mantissa": ["nvfp4_scale_exponent"],
    "nvfp4_scale_exponent": ["nvfp4_scale_mantissa"],
    "nvfp4_magnitude": ["nvfp4_negative"],
    "nvfp4_scales_valid_portable": ["nvfp4_scales_valid_avx2"],
    "nvfp4_scales_valid_avx2": ["nvfp4_scales_valid_portable"],
    "nvfp4_quantize_portable": ["nvfp4_quantize_avx2"],
    "nvfp4_quantize_avx2": ["nvfp4_quantize_portable"],
    "nvfp4_tile_portable": ["nvfp4_tile_avx2"],
    "nvfp4_tile_avx2": ["nvfp4_tile_portable"],
    "nvfp4_portable": ["nvfp4_avx2"],
    "nvfp4_avx2": ["nvfp4_portable"],
    "nvfp4_fold_quad_avx2": ["nvfp4_fold_group_avx2"],
    "nvfp4_fold_group_avx2": ["nvfp4_fold_quad_avx2"],
    "nvfp4_pairs4_avx2": ["nvfp4_pairs1_avx2"],
    "nvfp4_pairs1_avx2": ["nvfp4_pairs4_avx2"],
    "scales_valid": ["quantize"],
    "quantize": ["quantize_transposable"],
    "quantize_transposable": ["quantize"],
    "nvfp4_quantize_transposable_portable": ["nvfp4_quantize_transposable_avx2"],
    "nvfp4_quantize_transposable_avx2": ["nvfp4_quantize_transposable_portable"],
    "nvfp4_elements_portable": ["nvfp4_elements_avx2"],
    "nvfp4_elements_avx2": ["nvfp4_elements_portable"],
    "NVFP4_SIXTEENS": ["NVFP4_SQUARE"],
    "NVFP4_SQUARE": ["NVFP4_SIXTEENS"],
    "NVFP4_STREAM": ["NVFP4_GROUP"],
    # What random rounding computes with.
    "above": ["!above"],
    "way": ["chance"],
    "chance": ["way"],
    "quarter": ["unit"],
    "unit": ["quarter"],
    "drawn": ["stream"],
    "length": ["rows"],
    "transpose": ["matrix"],
    # The steps of the loops in assembly.
    "NVFP4_STEP4": ["NVFP4_STEP1"],
    "NVFP4_STEPS4": ["NVFP4_STEPS1"],
    # Variables that stand side by side.
    "a": ["b"],
    "b": ["a"],
    "a_row": ["b_row", "a_rows"],
    "b_row": ["a_row", "b_rows"],
    "a_rows": ["b_rows"],
    "b_rows": ["a_rows"],
    "left": ["right"],
    "right": ["left"],
    "i": ["j"],
    "j": ["i"],
    "x": ["y"],
    "y": ["x"],
    "d0": ["d1"],
    "d1": ["d0", "d2"],
    "d2": ["d3"],
    "d3": ["d2"],
    "u0": ["u1"],
    "u1": ["u0"],
    "row": ["rows", "r"],
    "rows": ["row"],
    "r": ["row"],
    "at": ["len"],
    "len": ["at"],
    "block": ["group"],
    "group": ["block"],
    "groups": ["group"],
    "blocks": ["block"],
    "first": ["second"],
    "second": ["first"],
    "low": ["high"],
    "high": ["low"],
    "lows": ["highs"],
    "highs": ["lows"],
    "even": ["odd"],
    "odd": ["even"],
    "low01": ["high01", "low23"],
    "high01": ["low01", "high23"],
    "low23": ["high23"],
    "high23": ["low23"],
    "group0": ["group1"],
    "group1": ["group0", "group2"],
    "group2": ["group3"],
    "group3": ["group2"],
    "factors02": ["factors13"],
    "factors13": ["factors02"],
    "lowest": ["highest"],
    "highest": ["lowest"],
    "mantissas": ["exponents"],
    "exponents": ["mantissas"],
    "mantissa": ["exponent", "whole"],
    "exponent": ["scale_exponent"],
    "scale_exponent": ["exponent"],
    "field": ["power"],
    "power": ["field"],
    "whole": ["floor"],
    "floor": ["whole"],
    "rest": ["half"],
    "half": ["rest"],
    "largest": ["largest_here"],
    "largest_here": ["largest"],
    "elements": ["scales"],
    "scales": ["elements"],
    "fields": ["bytes"],
    "none": ["ones"],
    "ones": ["none"],
    "sign": ["zero"],
    "sums": ["product"],
    "total": ["totals"],
    "quad": ["!quad"],
    "true": ["false"],
    "false": ["true"],
    "nullptr": ["sums"],
}

# The mutants that are expected to pass, with the reason for each. A fourth
# member names the function that a line is meant in.
GROUP_VALID = "nvfp4_group_valid"
GATHER = "nvfp4_gather"

SCALE_POWER = "const int power = field - 128 - (mantissa < 0xc00000 ? 1 : 0);"
SCALE_LOWEST = "scale_exponent = scale_exponent < 1 ? 1 : scale_exponent;"
A_TILES = "for (size_t a_row = 0; a_row < a->rows; a_row += NVFP4_TILE) {"
B_TILES = "for (size_t b_row = 0; b_row < b->rows; b_row += NVFP4_TILE) {"
PIECES = "for (size_t at = 0; at < a->length; at += NVFP4_PIECE) {"
PIECE = "const size_t len = a->length - at < NVFP4_PIECE ? a->length - at : NVFP4_PIECE;"
QUADS = "for (; a->length - at >= NVFP4_QUAD; at += NVFP4_QUAD) {"
FOURS = "for (; j + 4 <= b_rows; j += 4) {"
EIGHTS = "for (; group + GROUPS <= groups; group += GROUPS) {"
READ = ': [x] "r"(x), [y] "r"(y), "m"(*left), "m"(*right))'
SCRATCH = ': [d0] "+x"(d0), [d1] "+x"(d1), [u0] "=&x"(u0), [u1] "=&x"(u1)'

EITHER = "where the two are equal, either of them is the result"
NO_BIT_SHARED = "the two have no bit in common"
NO_SIGN = "the numbers are far below the one that a sign would be read from"
SAME_LENGTH = "the vectors of the two matrices have one length where this is reached"
ON_THE_LINE = ("the mantissa on that line, or the one next to it, is then taken with the other "
               "exponent, where its quotient rounds to 16 and not to 8, or to 8 and not to 16: "
               "the same byte")
TILES = "the vectors are multiplied in tiles of another size, with the same sums"
OVERLAP = ("the tiles then lie over each other: the sums of some vectors are computed again "
           "and written again, the same")
NO_VECTORS = "a last tile without vectors, which writes nothing"
BY_GROUPS = ("fewer quads are then taken whole: what is left goes a group at a time, with the "
             "same sums")
FEWER_FOURS = ("fewer vectors, or none, then go four at a time and the others one at a time, "
               "with the same sums")
PAST_THE_LAST = ("four at a time then go past the last vector at times, into vectors that the "
                 "piece has room for and that nobody set: their sums are not read, and the "
                 "sums of the others are the same")
LEFT_TO_PORTABLE = ("the vector code then leaves more groups, or all, to the portable code "
                    "after it, which gives the same answer")
LOW_BYTE = ("the two shifts differ in the upper half of the 32 bits, and only the lowest byte "
            "of what is made of them is used")
SIGN_BIT = "the one bit that is kept of the shifted word is the same after either shift"
PROMISE = ("the operand tells the compiler which memory the instructions read, and no code is "
           "made of it: with the promise broken the compiler still makes the same code here")
NOT_READ = ("the two registers are for the instructions alone: nothing reads the variable "
            "that either is put to")
LARGER = "a larger array"
BEYOND_AT_14 = ("at fourteen bits apart the lines after it find the float beyond the largest "
                "value as well")
BELOW_AT_23 = ("at 23 bits apart the lines inside find every value above zero beyond the float "
               "as well")
NO_PLACE = "with no place to shift by, either side may be the one that is shifted"
MANY_PLACES = ("from 24 places on, the side that is shifted is above every way unless it is "
               "zero, however many places it is shifted by")
PIECES_OF_STREAM = "the key stream is made in pieces of another size, the same bytes"
MORE_STREAM = ("more of the key stream is then made than the vector takes, in memory that has "
               "room for it")
NEXT_VECTOR = ("the block after the last is the first of the next vector, which has the scales "
               "of its sixteen")
ON_A_VALUE = ("a float on a value is then the whole way from the value below it, and goes up to "
              "it whatever r is")
TRANSPOSABLE = "bool nvfp4_transposable"
NAME_ONLY = ("the name of a parameter where a function is declared, or a pointer to one, which "
             "nothing refers to")

# In nvfp4_backend.h.
EQUIVALENT_SHARED = [
    # The magnitudes of an element, which random rounding and a card take.
    ("static const uint8_t nvfp4_quarters[8] = {0, 2, 4, 6, 8, 12, 16, 24};", "8 -> 9 #1", LARGER),
    # The exponent of a scale.
    ("return scale >> 3 != 0 ? scale >> 3 : 1;", "3 -> 4 #1",
     "the answer could change for the bytes 8 to 15 alone, whose exponent is one either way"),
    ("int highest = 1;", "1 -> 2",
     "the highest then comes out as 2 where it is 1, and a scale is raised from two below the "
     "highest: none is with either", GATHER),
    ("int highest = 1;", "1 -> 0", "the first scale makes it 1 at least", GATHER),
    # The scale of a block.
    (SCALE_POWER, "0xc00000 -> 0xc00001", ON_THE_LINE),
    (SCALE_POWER, "0xc00000 -> 0xbfffff", ON_THE_LINE),
    (SCALE_POWER, "< -> <=", ON_THE_LINE),
    (SCALE_LOWEST, "1 -> 2 #1", "an exponent of 1 is then set to 1"),
    ("if (shift > 23) {", "23 -> 24",
     "with a shift of 24 the lines after it come to the same: the quotient is below a half, "
     "which is the scale zero where the nearest is asked for and the smallest scale where "
     "one above the magnitude is"),
    # Where two numbers are equal.
    ("if (exponent < NVFP4_EXPONENT_MIN) {", "< -> <=", EITHER),
    ("return exponent > NVFP4_EXPONENT_MAX ? NVFP4_EXPONENT_MAX : exponent;", "> -> >=", EITHER),
    (SCALE_LOWEST, "< -> <=", EITHER),
    ("return byte > NVFP4_SCALE_MAX ? NVFP4_SCALE_MAX : (uint8_t)byte;", "> -> >=", EITHER),
    ("highest = exponent > highest ? exponent : highest;", "> -> >=", EITHER),
    # Parts of a word that do not overlap.
    ("const uint32_t mantissa = (largest & 0x7fffff) | 0x800000;", "| -> ^", NO_BIT_SHARED),
    # The sizes that the work is cut into, which are chosen for speed.
    ("NVFP4_TILE = 16", "16 -> 17", TILES),
    ("NVFP4_TILE = 16", "16 -> 15", TILES),
    # The declarations of the functions of a back end.
    ("bool (*scales_valid)(const uint8_t *scales, size_t groups);", "groups -> group",
     NAME_ONLY),
    ("bool (*scales_valid)(const uint8_t *scales, size_t groups);", "scales -> elements",
     NAME_ONLY),
    ("void (*tile)(int64_t sums[static NVFP4_TILE * NVFP4_TILE], const struct nvfp4 *a,",
     "sums -> product", NAME_ONLY),
    ("bool nvfp4_scales_valid_portable(const uint8_t *scales, size_t groups);",
     "groups -> group", NAME_ONLY),
    ("bool nvfp4_scales_valid_portable(const uint8_t *scales, size_t groups);",
     "scales -> elements", NAME_ONLY),
    # Arrays with an element more than is used.
    ("static const int8_t nvfp4_halves[16] = {", "16 -> 17", LARGER),
    ("static const uint32_t nvfp4_middles[15][NVFP4_MIDDLES] = {", "15 -> 16", LARGER),
]

# In nvfp4.c.
EQUIVALENT_PORTABLE = [
    # Where the search for the lowest and the highest exponent of a group
    # starts.
    ("int lowest = 15;", "15 -> 16",
     "the lowest of a group with scales is the same, and a group without any is valid with "
     "either"),
    ("int lowest = 15;", "15 -> 14",
     "the lowest then comes out as 14 where it is 15: the highest is 15 there, and the group "
     "is valid with either"),
    ("int highest = 1;", "1 -> 2",
     "the highest then comes out as 2 where it is 1: the lowest is 1 there, and the group is "
     "valid with either", GROUP_VALID),
    ("int highest = 1;", "1 -> 0",
     "the highest of a group with scales is the same, and a group without any is valid with "
     "either", GROUP_VALID),
    ("uint32_t largest = 0;", "0 -> 1",
     "the smallest magnitude above zero is below every other, and gets the scale zero as "
     "zero does where the scale is the nearest", "nvfp4_square_portable"),
    ("lowest = exponent < lowest ? exponent : lowest;", "< -> <=", EITHER),
    ("highest = exponent > highest ? exponent : highest;", "> -> >=", EITHER),
    ("largest = magnitude > largest ? magnitude : largest;", "> -> >=", EITHER),
    ("largest = here > largest ? here : largest;", "> -> >=", EITHER),
    (PIECE, "< -> <=", EITHER),
    ("const size_t a_rows = a->rows - a_row < NVFP4_TILE ? a->rows - a_row : NVFP4_TILE;",
     "< -> <=", EITHER),
    ("const size_t b_rows = b->rows - b_row < NVFP4_TILE ? b->rows - b_row : NVFP4_TILE;",
     "< -> <=", EITHER),
    ("return (uint8_t)(code != 0 && nvfp4_negative(value) ? code | 8 : code);", "| -> ^",
     NO_BIT_SHARED),
    ("bytes[i / 2] = (uint8_t)(first | second << 4);", "| -> ^", NO_BIT_SHARED),
    ("elements[i / 2] = (uint8_t)(pair[0] | pair[1] << 4);", "| -> ^", NO_BIT_SHARED),
    ("bytes[i / 2] = (uint8_t)((first >> shift & 15) | (second >> shift & 15) << 4);", "| -> ^",
     NO_BIT_SHARED),
    # Random rounding: what it keeps on the stack, the lines at which two
    # ways through the code meet, and the pieces of the key stream.
    ("uint8_t stream[4 * NVFP4_STREAM];", "4 -> 5", LARGER),
    ("uint8_t stream[4 * NVFP4_GROUP];", "4 -> 5",
     "more of the key stream is then made than the group takes, the same from its first byte "
     "on"),
    ("uint8_t pair[2] = {0, 0};", "2 -> 3", LARGER),
    ("const uint32_t mantissa = field != 0 ? (magnitude & 0x7fffff) | 0x800000 : magnitude;",
     "| -> ^", NO_BIT_SHARED),
    ("if (apart < 15) {", "15 -> 14", BEYOND_AT_14),
    ("low += nvfp4_quarters[i] * unit <= mantissa;", "<= -> <", ON_A_VALUE),
    ("if (apart < 23) {", "23 -> 24", BELOW_AT_23),
    ("if (apart < 23) {", "< -> <=", BELOW_AT_23),
    ("const bool up = places <= 0 ? chance < (uint64_t)way << -places", "<= -> <", NO_PLACE),
    (": chance << (places < 32 ? places : 32) < way;", "32 -> 33", MANY_PLACES),
    (": chance << (places < 32 ? places : 32) < way;", "32 -> 31", MANY_PLACES),
    (": chance << (places < 32 ? places : 32) < way;", "< -> <= #1", MANY_PLACES),
    ("enum : size_t { NVFP4_STREAM = 16 * NVFP4_GROUP };", "16 -> 17", PIECES_OF_STREAM),
    ("enum : size_t { NVFP4_STREAM = 16 * NVFP4_GROUP };", "16 -> 15", PIECES_OF_STREAM),
    ("enum : size_t { NVFP4_STREAM = 16 * NVFP4_GROUP };", "NVFP4_GROUP -> NVFP4_BLOCK",
     PIECES_OF_STREAM),
    ("const size_t some = length - at < NVFP4_STREAM ? length - at : NVFP4_STREAM;", "- -> + #1",
     MORE_STREAM),
    ("const size_t some = length - at < NVFP4_STREAM ? length - at : NVFP4_STREAM;", "< -> <=",
     EITHER),
    ("const size_t some = length - at < NVFP4_STREAM ? length - at : NVFP4_STREAM;",
     "NVFP4_STREAM -> NVFP4_GROUP #1", MORE_STREAM),
    # What is transposable.
    ("uint8_t down[NVFP4_SIXTEENS];", "NVFP4_SIXTEENS -> NVFP4_SQUARE", LARGER),
    ("for (size_t i = 0; i < NVFP4_GROUP; i++) {", "0 -> 1",
     "the first vector of a sixteen is compared with itself", TRANSPOSABLE),
    ("for (size_t block = 0; block < blocks; block++) {", "< -> <=", NEXT_VECTOR, TRANSPOSABLE),
    # Bits that are not looked at, and bits that are the same.
    ("const uint64_t dropped = aligned & ((UINT64_C(1) << 40) - 1);", "1 -> 2 #2",
     "the bit that is then left out is zero: a magnitude is moved up by one place at least, "
     "but for 2^63, which has no other bit"),
    (A_TILES, "NVFP4_TILE -> NVFP4_MIDDLES", OVERLAP),
    (B_TILES, "NVFP4_TILE -> NVFP4_MIDDLES", OVERLAP),
    (A_TILES, "< -> <=", NO_VECTORS),
    (B_TILES, "< -> <=", NO_VECTORS),
    (PIECES, "< -> <=", "a last piece without elements, which adds nothing"),
    # The length of the vectors, which a product asks to be the same on
    # both sides.
    (PIECES, "a -> b", SAME_LENGTH),
    (PIECE, "a -> b", SAME_LENGTH),
]

# In cpu/nvfp4_avx2.c.
EQUIVALENT_AVX2 = [
    ("codes[0] = _mm256_or_si256(", "_mm256_or_si256 -> _mm256_xor_si256", NO_BIT_SHARED),
    ("codes[1] = _mm256_or_si256(", "_mm256_or_si256 -> _mm256_xor_si256", NO_BIT_SHARED),
    ("const __m256i even = _mm256_or_si256(factors, _mm256_slli_epi32(factors, 16));",
     "_mm256_or_si256 -> _mm256_xor_si256", NO_BIT_SHARED),
    ("*mantissas = _mm_or_si128(", "_mm_or_si128 -> _mm_xor_si128", NO_BIT_SHARED),
    ("wrong = _mm256_or_si256(wrong, _mm256_and_si256(apart, _mm256_set1_epi32(255)));",
     "255 -> 254",
     "what the comparison leaves in a byte is all ones or nothing, and seven ones tell as "
     "much as eight"),
    ("lowest = _mm256_min_epu8(lowest, _mm256_srli_epi32(lowest, 16));",
     "_mm256_srli_epi32 -> _mm256_srai_epi32", LOW_BYTE),
    ("highest = _mm256_max_epu8(highest, _mm256_srli_epi32(highest, 16));",
     "_mm256_srli_epi32 -> _mm256_srai_epi32", LOW_BYTE),
    ("codes[0], _mm256_and_si256(_mm256_and_si256(_mm256_srli_epi32(first, 28), sign),",
     "_mm256_srli_epi32 -> _mm256_srai_epi32", SIGN_BIT),
    ("codes[1], _mm256_and_si256(_mm256_and_si256(_mm256_srli_epi32(second, 28), sign),",
     "_mm256_srli_epi32 -> _mm256_srai_epi32", SIGN_BIT),
    ("const __m256i sign = _mm256_set1_epi32(8);", "_mm256_set1_epi32 -> _mm256_set1_epi16",
     "what it is set against holds its lowest four bits alone"),
    ("_mm_unpacklo_epi16(_mm256_castsi256_si128(bytes),",
     "_mm_unpacklo_epi16 -> _mm_unpackhi_epi16",
     "the shuffle before it puts the same four bytes into every 32 bits of a half of the "
     "register, into the upper ones as into the lower"),
    ("__m128i lowest = _mm_or_si128(exponents, _mm_cmpeq_epi8(bytes, _mm_setzero_si128()));",
     "_mm_or_si128 -> _mm_xor_si128",
     "a scale of zero then counts as 254 and not as 255: above every exponent as well, and "
     "a group of nothing else has only zeros for its power of two to shift"),
    # Numbers too small for the difference to show.
    ("const __m256i pairs = _mm256_madd_epi16(_mm256_packs_epi32(codes[0], codes[1]),",
     "_mm256_packs_epi32 -> _mm256_packus_epi32",
     "the codes are below 16, and either instruction packs such numbers as they are"),
    ("_mm256_add_epi64(_mm256_cvtepu32_epi64(lowest),",
     "_mm256_cvtepu32_epi64 -> _mm256_cvtepi32_epi64", NO_SIGN),
    ("const __m256i factors02 = _mm256_cvtepu8_epi32(order);",
     "_mm256_cvtepu8_epi32 -> _mm256_cvtepi8_epi32", NO_SIGN),
    ("const __m256i factors13 = _mm256_cvtepu8_epi32(_mm_srli_si128(order, 8));",
     "_mm256_cvtepu8_epi32 -> _mm256_cvtepi8_epi32", NO_SIGN),
    ("_mm256_cvtepu8_epi32(_mm_shuffle_epi32(mantissas, 0)));",
     "_mm256_cvtepu8_epi32 -> _mm256_cvtepi8_epi32", NO_SIGN),
    ("_mm256_add_epi64(_mm256_cvtepu8_epi64(exponents),",
     "_mm256_cvtepu8_epi64 -> _mm256_cvtepi8_epi64", NO_SIGN),
    (QUADS, ">= -> >", BY_GROUPS),
    (QUADS, "NVFP4_QUAD -> NVFP4_PIECE #1", BY_GROUPS),
    (FOURS, "4 -> 5 #1", FEWER_FOURS),
    (FOURS, "<= -> <", FEWER_FOURS),
    (FOURS, "+ -> -", FEWER_FOURS),
    (FOURS, "4 -> 3 #1", PAST_THE_LAST),
    (FOURS, "b_rows -> a_rows", PAST_THE_LAST),
    (EIGHTS, "+ -> -", LEFT_TO_PORTABLE),
    (EIGHTS, "<= -> <", LEFT_TO_PORTABLE),
    (EIGHTS, "groups -> group", LEFT_TO_PORTABLE),
    (QUADS, "a -> b", SAME_LENGTH),
    ("for (; at < a->length; at += NVFP4_GROUP) {", "a -> b", SAME_LENGTH),
    # The table of the halves as the vector code loads it.
    ("_mm_loadu_si128((const __m128i *)nvfp4_halves));", "_mm_loadu_si128 -> _mm_load_si128",
     "the table is an array of sixteen bytes, which the ABI puts at a multiple of sixteen, "
     "and the load becomes part of the instruction that spreads it, which asks for no "
     "alignment"),
    # What the instructions in assembly are given.
    (READ, "left -> right", PROMISE),
    (READ, "right -> left", PROMISE),
    (SCRATCH, "u0 -> u1 #2", NOT_READ),
    (SCRATCH, "u1 -> u0 #2", NOT_READ),
    ("__m256i codes[2] = {zero, zero};", "2 -> 3", LARGER),
]

mutate.mechanical("src/engine/nvfp4_backend.h", STAGES, SUITES, NAMES, EQUIVALENT_SHARED,
                  end="// The code for a card.")
mutate.mechanical("src/engine/nvfp4.c", STAGES, SUITES, NAMES, EQUIVALENT_PORTABLE)
mutate.mechanical("src/engine/cpu/nvfp4_avx2.c", STAGES, SUITES, NAMES, EQUIVALENT_AVX2)

# The numbers of the format.
PATH = "src/engine/nvfp4.h"
HEADER = mutate.Region(PATH)
for name, value in (("NVFP4_BLOCK", "16"), ("NVFP4_GROUP", "64"),
                    ("NVFP4_LENGTH_MAX", "(size_t)1 << 19"), ("NVFP4_EXPONENT_MIN", "-48"),
                    ("NVFP4_EXPONENT_MAX", "40"), ("NVFP4_SCALE_MAX", "0x7e")):
    for change in ("+ 1", "- 1"):
        mutate.add("nvfp4.h: %s = %s %s" % (name, value, change), PATH,
                   HEADER.sub("%s = %s" % (name, value), "%s = %s %s" % (name, value, change)),
                   STAGES, SUITES)
mutate.add("nvfp4.h: the bytes of the elements, a byte for each", PATH,
           HEADER.sub("return rows * (length / 2);", "return rows * length;"), STAGES, SUITES)
mutate.add("nvfp4.h: the bytes of the scales, one for a group", PATH,
           HEADER.sub("return rows * (length / NVFP4_BLOCK);",
                      "return rows * (length / NVFP4_GROUP);"), STAGES, SUITES)
