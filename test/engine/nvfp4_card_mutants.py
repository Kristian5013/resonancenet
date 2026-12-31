# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of the code of nvfp4 for a graphics card, for mutate.py: what
puts matrices on a card and starts its programs, changed mechanically, and
the programs that a card runs. Those in SPIR-V, and those that are described
once for both kinds of card, are built by code, which is changed as the rest
is. The products in PTX are text in strings, of which statements of every
kind are changed.

A mutant of the code that builds or describes a program changes a word of an
entry or changes none, and a mutant of the text in PTX is another text.
nvfp4_parts.c knows every entry and the text by their digests, on any machine,
without a card. The tests on cards would let many of these pass, because a
driver takes modules that the rules of SPIR-V refuse and computes the same
sums with them. And a changed statement of the text is not tried on a card
at all: one that reads or writes where a card has no memory ends the driver
for every program of its process.

The other mutants, of what puts a matrix on a card and of what asks a card
for a program, are caught by what a card holds afterwards. A card that
computes on the processor serves for that, in memory of the mutant's own
process: the software device of Vulkan, which the environment is set to
here unless it says otherwise (see test/check.h). No mutant runs on a card
of the machine."""

import os

import mutate

os.environ.setdefault("VK_LOADER_DRIVERS_SELECT", "*lvp*")
os.environ.setdefault("RESONANCENET_CARD_KINDS", "6")
os.environ.setdefault("RESONANCENET_CARDS", "1")

# The code is the same for every processor.
STAGES = [mutate.RELEASE, mutate.SANITIZERS]
SUITES = "nvfp4"
# The program in PTX.
PATH = "src/engine/cuda/nvfp4.c"

# One name put for another of its kind.
NAMES = {
    "NVFP4_CARD_ELEMENTS": ["NVFP4_CARD_SCALES"],
    "NVFP4_CARD_SCALES": ["NVFP4_CARD_ELEMENTS"],
    "NVFP4_CARD_RECORD": ["NVFP4_CARD_RECORDS"],
    "NVFP4_CARD_RECORDS": ["NVFP4_CARD_RECORD"],
    "NVFP4_CARD_VECTORS": ["NVFP4_CARD_SCALES"],
    "NVFP4_CARD_TILE_A": ["NVFP4_CARD_TILE_B"],
    "NVFP4_CARD_TILE_B": ["NVFP4_CARD_TILE_A"],
    "NVFP4_CARD_WARPS": ["NVFP4_CARD_TILE_B"],
    "NVFP4_GROUP": ["NVFP4_BLOCK"],
    "NVFP4_BLOCK": ["NVFP4_GROUP"],
    "NVFP4_CARD_STORE_SUM": ["NVFP4_CARD_STORE_FLOAT"],
    "NVFP4_CARD_STORE_FLOAT": ["NVFP4_CARD_STORE_SUM"],
    "nvfp4_card_elements": ["nvfp4_card_scales"],
    "nvfp4_card_scales": ["nvfp4_card_elements"],
    "nvfp4_elements_bytes": ["nvfp4_scales_bytes"],
    "nvfp4_scales_bytes": ["nvfp4_elements_bytes"],
    "elements": ["scales"],
    "scales": ["elements"],
    "a": ["b"],
    "b": ["a"],
    "i": ["j"],
    "j": ["i"],
    "r": ["i"],
    "rows": ["length"],
    "length": ["rows"],
    "row": ["group"],
    "group": ["row"],
    "groups": ["count"],
    "count": ["groups"],
    "first": ["some"],
    "some": ["first"],
    "down": ["across"],
    "across": ["down"],
    "word": ["v"],
    "vectors_a": ["vectors_b"],
    "vectors_b": ["vectors_a"],
    "CARD_SPIRV": ["CARD_PTX"],
    "true": ["false"],
    "false": ["true"],
}


def pairs(*names):
    """Each name of a pair put for the other."""
    swaps = {}
    for one, other in names:
        swaps[one] = [other]
        swaps[other] = [one]
    return swaps


# The same for the code that builds the program in SPIR-V. Two pairs of its
# names are one number each in every entry that is built, and are not put
# for each other: vectors_a and vectors_b, of which either shape has 64,
# and NVFP4_CODE_BLOCK and NVFP4_CODE_BLOCKS, the four words of bytes of a
# block and the four blocks of a group.
NAMES_BUILT = pairs(
    ("CARD_WORD", "CARD_WIDE"),
    ("CARD_OP_BITWISE_AND", "CARD_OP_BITWISE_OR"),
    ("CARD_OP_I_ADD", "CARD_OP_I_SUB"),
    ("CARD_OP_U_DIV", "CARD_OP_U_MOD"),
    ("CARD_OP_SHIFT_LEFT_LOGICAL", "CARD_OP_SHIFT_RIGHT_LOGICAL"),
    ("CARD_OP_U_CONVERT", "CARD_OP_S_CONVERT"),
    ("CARD_OP_U_LESS_THAN", "CARD_OP_U_GREATER_THAN"),
    ("NVFP4_CODE_BYTES", "NVFP4_CODE_BLOCKS"),
    ("NVFP4_CARD_ELEMENTS", "NVFP4_CARD_SCALES"),
    ("nvfp4_code_and", "nvfp4_code_or"),
    ("nvfp4_code_add", "nvfp4_code_sub"),
    ("nvfp4_code_left", "nvfp4_code_right"),
    ("nvfp4_code_wide", "nvfp4_code_low"),
    ("card_code_shared_load", "card_code_get"),
    ("along_a", "along_b"),
    ("tile_a", "tile_b"),
    ("rows_a", "rows_b"),
    ("at_a", "at_b"),
    ("first_a", "first_b"),
    ("tile_at_a", "tile_at_b"),
    ("word_a", "word_b"),
    ("factor_a", "factor_b"),
    ("up_a", "up_b"),
    ("bytes", "factors"),
    ("bytes_at", "factors_at"),
    ("bytes_from", "factors_from"),
    ("place", "part"),
    ("down", "along"),
    ("low", "high"),
    ("a", "b"),
    ("i", "j"),
    ("true", "false"),
)
NAMES_BUILT.update({
    "CARD_BOOL": ["CARD_WORD"],
    "CARD_OP_BITWISE_XOR": ["CARD_OP_BITWISE_OR"],
    "CARD_OP_I_MUL": ["CARD_OP_I_ADD"],
    "CARD_OP_SHIFT_RIGHT_ARITHMETIC": ["CARD_OP_SHIFT_RIGHT_LOGICAL"],
    "CARD_OP_I_EQUAL": ["CARD_OP_I_NOT_EQUAL"],
    "CARD_OP_LOGICAL_AND": ["CARD_OP_LOGICAL_OR"],
    "NVFP4_CODE_WORDS": ["NVFP4_CODE_BLOCK"],
    "nvfp4_code_mul": ["nvfp4_code_add"],
    "nvfp4_code_times": ["nvfp4_code_left"],
    "mine": ["place"],
    "vector": ["mine"],
    "within": ["vector"],
    "mantissa": ["some"],
    "twice": ["mantissa"],
    "minus": ["twice"],
    "scale": ["exponent"],
    "counted": ["lowest"],
    "above": ["mantissa"],
    "magnitude": ["sum"],
    "aligned": ["magnitude"],
    "dropped": ["aligned"],
    "upper": ["top"],
    "up": ["odd"],
    "field": ["mantissa"],
    "exists": ["of_a"],
    "codes_at": ["scales_at"],
    "group": ["zero"],
    "record": ["group"],
    "which": ["word"],
    "own": ["word"],
    "of_block": ["word"],
    "scaled": ["dot"],
    "total": ["sum"],
    "floats": ["true"],
    "smaller": ["shape"],
})

EITHER = "where the two are equal, either of them is the result"
NO_BIT_SHARED = "the two have no bit in common"
SAME_LENGTH = "the assertion before it says that the vectors of the two matrices have one length"
PORTIONS = "the records pass through the stack in portions of another size, the same records"
NO_RECORDS = ("a last portion without records, for which card_write() and card_read() do "
              "nothing but say whether the card is good, as the function asks next")
BLOCKS = ("card_run() refuses more blocks than CARD_BLOCKS as well, and the product of the "
          "two numbers does not overflow on the way to it: the sums fit their memory")

LONGER = "the array is longer by what nothing reads or writes"
SAME_COUNT = "the assertion before it says that the two have as many matrices"
FEW_BLOCKS = ("card_run() refuses more blocks than CARD_BLOCKS as well, and what the changed "
              "assertion lets through is too little for its blocks to overflow a number")
POINTER = ("a parameter that is written as an array is a pointer, whatever number its brackets"
           " hold")
SQUARE = "the smaller shape has as many threads along either matrix"

EQUIVALENT_BUILT = [
    ("const uint32_t values[2] = {a, b};", "2 -> 3", LONGER),
    ("const uint32_t values[3] = {condition, a, b};", "3 -> 4", LONGER),
    ("static void nvfp4_code_halves(struct card_code *code, uint32_t codes, uint32_t halves[2])",
     "2 -> 3", POINTER),
    ("static void nvfp4_code_halves(struct card_code *code, uint32_t codes, uint32_t halves[2])",
     "2 -> 1", POINTER),
    ("uint32_t factors[NVFP4_CODE_BLOCKS])", "NVFP4_CODE_BLOCKS -> NVFP4_CODE_BYTES", POINTER),
    ("uint32_t scale[NVFP4_CODE_BLOCKS];", "NVFP4_CODE_BLOCKS -> NVFP4_CODE_BYTES", LONGER),
    ("uint32_t exponent[NVFP4_CODE_BLOCKS];", "NVFP4_CODE_BLOCKS -> NVFP4_CODE_BYTES", LONGER),
    ("uint32_t exponent = floats && !many ? nvfp4_code_low(code, card_code_parameter(code, 7)) : 0;",
     "0 -> 1", "the number stands where no float is made, or where the exponents of the "
     "matrices are put in its place: nothing reads it"),
    ("uint32_t factors_at[NVFP4_CODE_BLOCKS];", "NVFP4_CODE_BLOCKS -> NVFP4_CODE_BYTES", LONGER),
    ("uint32_t factors_of[NVFP4_CODE_BLOCKS];", "NVFP4_CODE_BLOCKS -> NVFP4_CODE_BYTES", LONGER),
    ("uint32_t halves[2];", "2 -> 3", LONGER),
    ("return card->maker == CARD_NVIDIA || card->threads < smaller->along_a * smaller->along_b",
     "along_a -> along_b", SQUARE),
    ("return card->maker == CARD_NVIDIA || card->threads < smaller->along_a * smaller->along_b",
     "along_b -> along_a", SQUARE),
]

EQUIVALENT_CARD = [
    ("NVFP4_CARD_RECORDS = 16", "16 -> 17", PORTIONS),
    ("NVFP4_CARD_RECORDS = 16", "16 -> 15", PORTIONS),
    ("for (size_t first = 0; first < count; first += NVFP4_CARD_RECORDS) {", "< -> <=",
     NO_RECORDS),
    ("const size_t some = count - first < NVFP4_CARD_RECORDS ? count - first", "< -> <=",
     EITHER),
    ("assert(memory.bytes >= nvfp4_card_bytes(matrix->rows, matrix->length));", "removed",
     "card_part() refuses the same memory, where the last records are written"),
    ("assert(a->memory.bytes >= nvfp4_card_bytes(a->rows, a->length));", "a -> b #3",
     SAME_LENGTH),
    ("assert(b->memory.bytes >= nvfp4_card_bytes(b->rows, b->length));", "b -> a #3",
     SAME_LENGTH),
    ("a->length / NVFP4_GROUP,", "a -> b", SAME_LENGTH),
    ("assert(down <= CARD_BLOCKS / across);", "/ -> *", BLOCKS),
    ("assert(down <= CARD_BLOCKS / across);", "removed", BLOCKS),
    # Many products.
    ("if (a->count == 0 || a->rows == 0 || b->rows == 0) {", "a -> b #1", SAME_COUNT),
    ("assert(a->count <= CARD_BLOCKS / (down * across));", "a -> b", SAME_COUNT),
    ("assert(a->count <= CARD_BLOCKS / (down * across));", "* -> +", FEW_BLOCKS),
    ("card_part(product, 0, a->count * a->rows * b->rows * sizeof(float));", "a -> b #1",
     SAME_COUNT),
    ("nvfp4_card_bytes(a->rows, a->length),", "a -> b #2", SAME_LENGTH),
    ("nvfp4_card_bytes(b->rows, b->length),", "b -> a #2", SAME_LENGTH),
    ('return card_run(card, &nvfp4_card_program, "nvfp4_products", a->count * down * across,',
     "a -> b", SAME_COUNT),
    # Matrices of floats.
    ("uint32_t halves[16];", "16 -> 17", LONGER),
    ("uint32_t scales[NVFP4_GROUP / NVFP4_BLOCK];", "/ -> *", LONGER),
    ("static const uint32_t constants[4] = {", "4 -> 5", LONGER),
    ("uint32_t key[8];", "8 -> 9", LONGER),
    ("uint32_t magnitudes[7];", "7 -> 8", LONGER),
    ("uint32_t distances[7];", "7 -> 8", LONGER),
    ("uint32_t state[16];", "16 -> 17", LONGER),
    ("uint32_t first[16];", "16 -> 17", LONGER),
    ("for (size_t level = 0; nvfp4_card_level(floats, level, &size, &per) && per > 1; level++) {",
     "size -> per",
     "the function writes the numbers of an array before it reads them for the pieces, "
     "and what counts the bytes takes the pieces alone"),
    ("assert(chosen <= (size_t)CARD_BLOCKS * each / groups);", "* -> +", FEW_BLOCKS),
    ("assert(chosen <= (size_t)CARD_BLOCKS * each / groups);", "/ -> *", FEW_BLOCKS),
    ("const size_t blocks = nvfp4_card_squares(from);", "from -> to",
     "a transpose has as many squares as its matrix"),
    ("nvfp4_card_apart(to->memory, from->exponents));", "from -> to",
     "the assertion before it says that the two have their exponents at one address"),
]

# The names of nvfp4_card.c: those above, and those of the code that
# describes its entries.
NAMES_CARD = pairs(
    ("CARD_WORD", "CARD_WIDE"),
    ("CARD_OP_BITWISE_AND", "CARD_OP_BITWISE_OR"),
    ("CARD_OP_I_ADD", "CARD_OP_I_SUB"),
    ("CARD_OP_U_DIV", "CARD_OP_U_MOD"),
    ("CARD_OP_SHIFT_LEFT_LOGICAL", "CARD_OP_SHIFT_RIGHT_LOGICAL"),
    ("CARD_OP_U_LESS_THAN", "CARD_OP_U_GREATER_THAN"),
    ("CARD_OP_S_LESS_THAN", "CARD_OP_S_GREATER_THAN"),
    ("CARD_OP_I_EQUAL", "CARD_OP_I_NOT_EQUAL"),
    ("nvfp4_entry_left", "nvfp4_entry_right"),
    ("nvfp4_entry_widen", "nvfp4_entry_low"),
    ("nvfp4_entry_word", "nvfp4_entry_wide"),
    ("nvfp4_entry_op", "nvfp4_entry_far"),
    ("nvfp4_entry_scale_mantissa", "nvfp4_entry_scale_exponent"),
    ("nvfp4_card_matrices_right", "nvfp4_card_matrices_held"),
    ("zero", "one"),
    ("least", "most"),
    ("below", "above"),
    ("exists", "there"),
    ("memory", "exponents"),
    ("to", "from"),
    ("matrix", "within"),
    ("near", "far"),
    ("low", "high"),
    ("quarters", "steps"),
    ("nonce_low", "nonce_high"),
    ("written", "read"),
)
NAMES_CARD.update({
    "CARD_BOOL": ["CARD_WORD"],
    "CARD_OP_BITWISE_XOR": ["CARD_OP_BITWISE_OR"],
    "CARD_OP_I_MUL": ["CARD_OP_I_ADD"],
    "CARD_OP_LOGICAL_AND": ["CARD_OP_LOGICAL_OR"],
    "nvfp4_entry_is": ["nvfp4_entry_op"],
    "nvfp4_entry_plus": ["nvfp4_entry_masked"],
    "nvfp4_card_matrices_square": ["nvfp4_card_matrices_right"],
    "vector": ["group"],
    "record": ["vector"],
    "values": ["records"],
    "records": ["values"],
    "exponent": ["largest"],
    "largest": ["exponent"],
    "turned": ["count"],
    "block": ["thread"],
    "thread": ["block"],
    "scale": ["exponent"],
    "mantissa": ["field"],
    "field": ["mantissa"],
    "chosen": ["groups"],
    "which": ["values"],
    "number": ["step"],
    "step": ["number"],
    "per": ["size"],
    "size": ["per"],
    "spare": ["values"],
    "worked": ["written"],
    "floats": ["count"],
    "product": ["a"],
    "half": ["block"],
    "set": ["within"],
    "along": ["each"],
    "each": ["along"],
    "down": ["across"],
})
for name, others in NAMES.items():
    NAMES_CARD.setdefault(name, others)

mutate.mechanical("src/engine/nvfp4_backend.h", STAGES, SUITES, NAMES, [],
                  begin="// The code for a card.")
mutate.mechanical("src/engine/nvfp4_card.c", STAGES, SUITES, NAMES_CARD, EQUIVALENT_CARD)
mutate.mechanical(PATH, STAGES, SUITES, NAMES, [])
mutate.mechanical("src/engine/vulkan/nvfp4.c", STAGES, SUITES, NAMES_BUILT, EQUIVALENT_BUILT)
mutate.mechanical("src/engine/nvfp4_card.h", STAGES, SUITES, {}, [])

# The text of the products. A statement of it is a line of the source,
# between quotes: of every kind of them one is changed, as is the
# instruction of the tensor cores in its operands, and what the entry for
# many products adds to the text. The digest of the text sees each.
PROGRAM = mutate.Region(PATH, "// The instruction of the tensor cores",
                        "#pragma GCC diagnostic pop")


def add(name, change):
    mutate.add("program: " + name, PATH, change, STAGES, SUITES)


add("the scales of the two matrices changed over",
    PROGRAM.sub('"%sa" #i ", {0, 0}, %sb" #j ", {0, 0};\\n"',
                '"%sb" #j ", {0, 0}, %sa" #i ", {0, 0};\\n"'))
add("the scales of the first matrix from other threads",
    PROGRAM.sub('"%sa" #i ", {0, 0}, %sb" #j ", {0, 0};\\n"',
                '"%sa" #i ", {1, 0}, %sb" #j ", {0, 0};\\n"'))
add("the results in another order",
    PROGRAM.sub('"{%d0, %d1, %d2, %d3}, {%a"', '"{%d1, %d0, %d2, %d3}, {%a"'))
add("the words of the sixteen vectors in another order",
    PROGRAM.sub('#i "_0, %a" #i "_1, %a" #i "_2, %a" #i "_3}, "',
                '#i "_1, %a" #i "_0, %a" #i "_2, %a" #i "_3}, "'))
add("the words of the eight vectors in another order",
    PROGRAM.sub('"{%b" #j "_0, %b" #j "_1}, {%zero', '"{%b" #j "_1, %b" #j "_0}, {%zero'))
add("the instruction adds to its last results",
    PROGRAM.sub("{%zero, %zero, %zero, %zero}, ", "{%d0, %d1, %d2, %d3}, "))
add("a float of a pair is that of another result",
    PROGRAM.sub('"mov.f32 %f" #i #j "_0, %g0;\\n"', '"mov.f32 %f" #i #j "_0, %g1;\\n"'))
add("a sum rounded the other way",
    PROGRAM.sub('"add.rm.f32 %low, %f" #i #j "_" #r ", %d" #r ";\\n"',
                '"add.rp.f32 %low, %f" #i #j "_" #r ", %d" #r ";\\n"'))
add("a warp goes on behind the first matrix",
    PROGRAM.sub('"setp.ge.u64 %p, %row, %rows_a;\\n"', '"setp.gt.u64 %p, %row, %rows_a;\\n"'))
add("an entry of another name",
    PROGRAM.sub('NVFP4_CARD_ENTRY("nvfp4_sums", ', 'NVFP4_CARD_ENTRY("nvfp4_sum", '))
add("a parameter fewer", PROGRAM.sub('".param .u64 p_across" parameter ")\\n"',
                                    '"" parameter ")\\n"'))
add("for another generation of cards",
    PROGRAM.sub('".target sm_120a\\n"', '".target sm_100a\\n"'))
add("many products: the product of a block is the remainder of its number",
    PROGRAM.sub('"div.u32 %pair, %t32, %per;\\n"', '"rem.u32 %pair, %t32, %per;\\n"'))
add("many products: every product is of the first matrices",
    PROGRAM.sub('"mad.lo.u64 " at ", %u64, %each, " at ";\\n"', '""'))
add("many products: the floats of a product one place further",
    PROGRAM.sub('"mul.lo.u64 %t64, %t64, %u64;\\n"                                         '
                '                 \\\n    "shl.b64 %t64, %t64, 2;\\n"',
                '"mul.lo.u64 %t64, %t64, %u64;\\n"                                         '
                '                 \\\n    "shl.b64 %t64, %t64, 3;\\n"'))
add("many products: the exponents of the second matrices for the first",
    PROGRAM.sub('"ld.param.u64 %t64, [p_exponents_a];\\n"',
                '"ld.param.u64 %t64, [p_exponents_b];\\n"'))
add("many products: every float half as large",
    PROGRAM.sub('"add.u32 %exponent, %exponent, 169;\\n"',
                '"add.u32 %exponent, %exponent, 168;\\n"'))
