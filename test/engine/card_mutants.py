# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of the graphics cards for mutate.py: card.c, what describes an
entry of a program, the back ends with what each writes of a description,
and the numbers of their headers, changed mechanically.

They are caught by the tests that put drivers of their own under the code,
and libraries of their own where it looks for the drivers of the machine:
no card is needed. The other tests of the suite work with the cards of the
machine, and are told how many to find and of which kinds by RESONANCENET_CARDS
and RESONANCENET_CARD_KINDS, see test/check.h. Here they find none unless the
environment gives a number: many mutants run at a time, each of which
would take the memory of a card for itself, and a mutant of what writes a
program would run on the card what no test has seen."""

import os

import mutate

os.environ.setdefault("RESONANCENET_CARDS", "0")

# The code is the same for every processor.
STAGES = [mutate.RELEASE, mutate.SANITIZERS]
SUITES = "card"


def pairs(*names):
    """Each name of a pair put for the other."""
    swaps = {}
    for one, other in names:
        swaps[one] = [other]
        swaps[other] = [one]
    return swaps


# One name put for another of its kind, in each file. In the headers none
# is: a declaration says the same under any names of its parameters.
NAMES_CODE = pairs(
    ("CARD_WORD", "CARD_WIDE"),
    ("CARD_CODE_STEPS", "CARD_CODE_NEST"),
    ("CARD_CODE_NUMBER", "CARD_CODE_SHARED"),
    ("CARD_CODE_DOT", "CARD_CODE_TOP"),
    ("CARD_CODE_THREAD", "CARD_CODE_BLOCK"),
    ("CARD_CODE_GET", "CARD_CODE_SET"),
    ("CARD_CODE_LOAD", "CARD_CODE_STORE"),
    ("CARD_CODE_SHARED_LOAD", "CARD_CODE_SHARED_STORE"),
    ("CARD_CODE_LOOP", "CARD_CODE_IF"),
    ("CARD_CODE_WHILE", "CARD_CODE_END"),
    ("address", "index"),
    ("variable", "value"),
    ("parameters", "shared"),
    ("nest", "tested"),
    ("count", "nested"),
    ("innermost", "began"),
    ("a", "b"),
    ("true", "false"),
)
NAMES_CODE.update({
    "CARD_BOOL": ["CARD_WORD"],
    "CARD_CODE_DO": ["CARD_CODE_DOT"],
    "CARD_CODE_PARAMETER": ["CARD_CODE_THREAD"],
    "CARD_CODE_VARIABLE": ["CARD_CODE_SHARED"],
    "CARD_CODE_BARRIER": ["CARD_CODE_END"],
    "CARD_PARAMETERS": ["CARD_CODE_NEST"],
    "CARD_SHARED": ["CARD_CODE_STEPS"],
    "CARD_THREADS": ["CARD_PARAMETERS"],
    "words": ["count"],
    "condition": ["innermost"],
})

NAMES_SPIRV = pairs(
    ("CARD_WORD", "CARD_WIDE"),
    ("CARD_SPIRV_NOTES", "CARD_SPIRV_TYPES"),
    ("CARD_SPIRV_OP_LOAD", "CARD_SPIRV_OP_STORE"),
    ("CARD_SPIRV_OP_LOOP_MERGE", "CARD_SPIRV_OP_SELECTION_MERGE"),
    ("CARD_SPIRV_OP_TYPE_ARRAY", "CARD_SPIRV_OP_TYPE_RUNTIME_ARRAY"),
    ("CARD_SPIRV_OP_DECORATE", "CARD_SPIRV_OP_MEMBER_DECORATE"),
    ("CARD_SPIRV_CLASS_INPUT", "CARD_SPIRV_CLASS_WORKGROUP"),
    ("CARD_SPIRV_CLASS_FUNCTION", "CARD_SPIRV_CLASS_PUSH_CONSTANT"),
    ("CARD_SPIRV_DECORATION_BLOCK", "CARD_SPIRV_DECORATION_BUILT_IN"),
    ("CARD_SPIRV_DECORATION_ARRAY_STRIDE", "CARD_SPIRV_DECORATION_OFFSET"),
    ("CARD_SPIRV_BUILT_IN_WORKGROUP_ID", "CARD_SPIRV_BUILT_IN_LOCAL_INVOCATION_ID"),
    ("CARD_OP_U_CONVERT", "CARD_OP_S_CONVERT"),
    ("CARD_OP_I_ADD", "CARD_OP_I_MUL"),
    ("CARD_CODE_LOOP", "CARD_CODE_IF"),
    ("notes", "types"),
    ("notes_count", "types_count"),
    ("thread", "block"),
    ("arguments", "argument"),
    ("memory", "number"),
    ("nothing", "triple"),
    ("function_made", "function_type"),
    ("head", "step"),
    ("body", "after"),
    ("zero", "bytes"),
    ("rows", "along"),
    ("of_block", "of_shared"),
    ("true", "false"),
)
NAMES_SPIRV.update({
    "CARD_BOOL": ["CARD_WORD"],
    "CARD_SPIRV_VARIABLES": ["CARD_SPIRV_TYPES"],
    "CARD_SPIRV_FUNCTION": ["CARD_SPIRV_TYPES"],
    "CARD_SPIRV_GLOBALS": ["CARD_SPIRV_NOTES"],
    "CARD_SPIRV_VALUES": ["CARD_PARAMETERS"],
    "CARD_SPIRV_WORDS": ["CARD_SPIRV_FUNCTION"],
    "CARD_SPIRV_OP_BRANCH": ["CARD_SPIRV_OP_LABEL"],
    "CARD_SPIRV_CLASS_PHYSICAL_STORAGE_BUFFER": ["CARD_SPIRV_CLASS_WORKGROUP"],
    "variables": ["types"],
    "variables_count": ["types_count"],
    "variable": ["shared_word"],
    "start": ["function_made"],
    "library": ["function_made"],
    "wide": ["index"],
    "array": ["pointer"],
    "condition": ["place"],
})

NAMES_CUDA = pairs(
    ("card_cuda_enter", "card_cuda_leave"),
    ("module", "function"),
    ("blocks", "threads"),
    ("context", "current"),
    ("offset", "bytes"),
    ("CARD_CUDA_GENERATION", "CARD_CUDA_REVISION"),
    ("CARD_GENERATION", "CARD_REVISION"),
    ("generation", "revision"),
    ("true", "false"),
)
NAMES_CUDA.update({
    "program": ["name"],
    "address": ["bytes"],
    "count": ["parameters"],
    "CARD_THREADS": ["CARD_PARAMETERS"],
    "CARD_PTX": ["CARD_SPIRV"],
    "CARD_DEVICES": ["CARD_ID_BYTES"],
    "ordinal": ["devices"],
})

NAMES_PTX = pairs(
    ("CARD_WORD", "CARD_WIDE"),
    ("CARD_OP_U_CONVERT", "CARD_OP_S_CONVERT"),
    ("CARD_OP_I_EQUAL", "CARD_OP_I_NOT_EQUAL"),
    ("CARD_OP_U_GREATER_THAN", "CARD_OP_S_GREATER_THAN"),
    ("CARD_OP_U_LESS_THAN", "CARD_OP_S_LESS_THAN"),
    ("CARD_OP_SHIFT_RIGHT_LOGICAL", "CARD_OP_SHIFT_RIGHT_ARITHMETIC"),
    ("CARD_OP_LOGICAL_NOT_EQUAL", "CARD_OP_LOGICAL_OR"),
    ("CARD_CODE_GET", "CARD_CODE_SET"),
    ("CARD_CODE_LOOP", "CARD_CODE_IF"),
    ("CARD_CODE_NUMBER", "CARD_CODE_SHARED"),
    ("type", "of"),
    ("to", "from"),
    ("index", "shift"),
    ("true", "false"),
)
NAMES_PTX.update({
    "CARD_BOOL": ["CARD_WORD"],
    "made": ["at"],
    "parameters": ["count"],
})

NAMES_VULKAN = pairs(
    ("CARD_VULKAN_USAGE_TRANSFER_SRC", "CARD_VULKAN_USAGE_TRANSFER_DST"),
    ("CARD_VULKAN_USAGE_STORAGE_BUFFER", "CARD_VULKAN_USAGE_SHADER_DEVICE_ADDRESS"),
    ("CARD_VULKAN_MEMORY_HOST_VISIBLE", "CARD_VULKAN_MEMORY_HOST_CACHED"),
    ("CARD_VULKAN_ERROR_OUT_OF_HOST_MEMORY", "CARD_VULKAN_ERROR_OUT_OF_DEVICE_MEMORY"),
    ("CARD_VULKAN_ACCESS_SHADER_READ", "CARD_VULKAN_ACCESS_SHADER_WRITE"),
    ("CARD_VULKAN_ACCESS_TRANSFER_READ", "CARD_VULKAN_ACCESS_TRANSFER_WRITE"),
    ("CARD_VULKAN_STAGE_COMPUTE_SHADER", "CARD_VULKAN_STAGE_TRANSFER"),
    ("CARD_VULKAN_AT_MAX_COMPUTE_WORK_GROUP_INVOCATIONS",
     "CARD_VULKAN_AT_MAX_COMPUTE_WORK_GROUP_SIZE"),
    ("CARD_VULKAN_AT_API_VERSION", "CARD_VULKAN_AT_DEVICE_TYPE"),
    ("CARD_VULKAN_TYPE_VULKAN_1_2_FEATURES", "CARD_VULKAN_TYPE_VULKAN_1_3_FEATURES"),
    ("CARD_VULKAN_TYPE_FEATURES_2", "CARD_VULKAN_TYPE_PROPERTIES_2"),
    ("CARD_VULKAN_SHADER_INT64", "CARD_VULKAN_BUFFER_DEVICE_ADDRESS"),
    ("CARD_RUNS", "CARD_PIECES"),
    ("staging", "staging_memory"),
    ("staged_used", "staged_step"),
    ("commands_used", "pieces_count"),
    ("buffer", "memory"),
    ("pool", "layout"),
    ("device", "physical"),
    ("wanted", "otherwise"),
    ("most", "along"),
    ("rows", "beyond"),
    ("products", "addresses"),
    ("done", "some"),
    ("from", "to"),
    ("version", "kind"),
    ("properties", "more"),
    ("true", "false"),
)
NAMES_VULKAN.update({
    "CARD_VULKAN_SHADER_INTEGER_DOT_PRODUCT": ["CARD_VULKAN_SHADER_INT64"],
    "CARD_VULKAN_MEMORY_DEVICE_LOCAL": ["CARD_VULKAN_MEMORY_HOST_VISIBLE"],
    "CARD_VULKAN_MEMORY_PROTECTED": ["CARD_VULKAN_MEMORY_DEVICE_LOCAL"],
    "CARD_VULKAN_SHADER_STAGE_COMPUTE": ["CARD_VULKAN_STAGE_COMPUTE_SHADER"],
    "CARD_VULKAN_AT_VENDOR_ID": ["CARD_VULKAN_AT_DEVICE_TYPE"],
    "CARD_VULKAN_AT_DEVICE_NAME": ["CARD_VULKAN_AT_DEVICE_TYPE"],
    "CARD_VULKAN_TYPE_ID_PROPERTIES": ["CARD_VULKAN_TYPE_PROPERTIES_2"],
    "CARD_PTX": ["CARD_SPIRV"],
    "CARD_SPIRV": ["CARD_PTX"],
    "CARD_DEVICES": ["CARD_VULKAN_FAMILIES"],
    "step": ["version"],
    "CARD_VULKAN_AT_NON_COHERENT_ATOM_SIZE": ["CARD_VULKAN_AT_MAX_COMPUTE_WORK_GROUP_SIZE"],
    "CARD_THREADS": ["CARD_VULKAN_THREADS_LEAST"],
    "CARD_STAGING": ["CARD_VULKAN_ROW"],
    "features": ["addresses"],
    "queue": ["device"],
    "staged": ["staging"],
    "piece_most": ["bytes"],
    "room": ["bytes"],
    "which": ["pieces_count"],
    "count": ["threads", "software"],
    "made": ["module"],
})

NAMES_CARD = pairs(
    ("CARD_PTX", "CARD_SPIRV"),
    ("card_cuda_backend", "card_vulkan_backend"),
    ("CARD_BLOCKS", "CARD_THREADS"),
    ("blocks", "threads"),
    ("at", "bytes"),
    ("true", "false"),
)
NAMES_CARD.update({
    "CARD_SOFTWARE": ["CARD_SPIRV"],
    "CARD_PARAMETERS": ["CARD_RUNS"],
    "address": ["bytes"],
    "count": ["threads"],
})

# The mutants that change nothing, and why, file by file. First the reasons
# that several of them share.
NO_BIT = "the two have no bit in common, and either operation joins such alike"
BY_ZERO = "a shift by no bits is none in either direction"
LONGER = "the array is longer by what nothing reads or writes"
SAME_SIZE = "every element of the array is as long as the first"
EQUAL = "of two that are equal either is the smaller"
INSTRUCTION = "the number of an instruction is below 65536, and its length lies above that"
HEAD = ("the words of a module before its function are fewer than 110000, with the most"
        " that an entry declares: below either limit")
LOCKED = ("the lock is made when an entry is first described, and no test has a way to make"
          " the C library refuse it")
POPPED = "the context that the driver takes off the thread is the one that it has just made"
SHIFTED = "a number is shifted to one of its own type"
ROOMY = "the longest text has room in less than this many bytes, and so in more"
WORDY = ("the parts of a module have room in fewer words than this, and an assertion of"
         " spirv.c holds every value to that")
DECLARED = ("the entry that declares the most outside its function, 4096 shared words, 1024"
            " tables of a word and wide numbers, takes 86125 words of this room")
FULL = ("no description comes to more words than a part has room for: the assertion has"
        " nothing to refuse")
SHARED = ("an entry has a variable for each of its shared words at most, 4096 of them, beside"
          " the three of every module")
OWN = "the instructions are written by this file alone, none with more values than three"

EQUIVALENT_VULKAN_API = [
    ("CARD_VULKAN_PROPERTIES_BYTES = 824,", "824 -> 823",
     "the bytes are aligned to eight, so the structure is as long without the last of them,"
     " which nothing reads"),
    ("CARD_VULKAN_FLAGS = 55,", "55 -> 56",
     "the structure holds a pointer, so it ends at a multiple of eight bytes, which one flag"
     " more fills"),
    ("uint8_t local[8];", "8 -> 7",
     "the number behind these bytes is aligned to four and stays where it is"),
    ("CARD_VULKAN_VERSION_1_3 = 1u << 22 | 3u << 12,", "| -> ^", NO_BIT),
    ("CARD_VULKAN_MEMORY_DEVICE_LOCAL = 1u << 0,", "<< -> >>", BY_ZERO),
    ("CARD_VULKAN_USAGE_TRANSFER_SRC = 1u << 0,", "<< -> >>", BY_ZERO),
    ("CARD_VULKAN_COMMANDS_ONE_TIME_SUBMIT = 1u << 0,", "<< -> >>", BY_ZERO),
]

EQUIVALENT_CODE = [
    ("const uint32_t halves[2] = {(uint32_t)value, (uint32_t)(value >> 32)};", "2 -> 3", LONGER),
    ("enum card_type of[3];", "3 -> 4", LONGER),
    ("assert(count == 2 && type == CARD_BOOL && card_code_counts(of[0]) && of[1] == of[0]);",
     "0 -> 1 #1", "the two are of one type, so either says whether they are numbers"),
    ("const uint32_t values[2] = {a, b};", "2 -> 3", LONGER),
    ("const uint32_t values[2] = {variable, value};", "2 -> 3", LONGER),
    ("const uint32_t values[2] = {address, index};", "2 -> 3", LONGER),
    ("const uint32_t values[3] = {address, index, value};", "3 -> 4", LONGER),
    ("const uint32_t values[2] = {shared, index};", "2 -> 3", LONGER),
    ("const uint32_t values[3] = {shared, index, value};", "3 -> 4", LONGER),
    ("const uint32_t values[2] = {condition, code->nest[innermost]};", "2 -> 3", LONGER),
    ("const uint32_t values[2] = {(uint32_t)code->tables_count, (uint32_t)count};", "2 -> 3",
     LONGER),
    ("memcpy(code->tables + code->tables_count, words, count * sizeof words[0]);", "0 -> 1",
     SAME_SIZE),
    ("const uint32_t values[2] = {table, index};", "2 -> 3", LONGER),
    ("assert(made == thrd_success);", "removed", LOCKED),
    ("call_once(&card_code_lockable, card_code_lock);", "removed",
     "with the C library that the tests run on, a lock of zeros is one that has been made"),
    ("assert(taken == thrd_success);", "removed", LOCKED),
    ("assert(given == thrd_success);", "removed", LOCKED),
]

EQUIVALENT_CODE_HEADER = [
    ("const uint32_t values[2] = {a, b};", "2 -> 3", LONGER),
    ("const uint32_t values[3] = {a, b, c};", "3 -> 4", LONGER),
]

EQUIVALENT_BACKEND = [
    ("uint32_t values[3];", "3 -> 4", LONGER),
]

EQUIVALENT_SPIRV = [
    ("CARD_SPIRV_NOTES = 115,", "115 -> 116", LONGER),
    ("CARD_SPIRV_TYPES = 12 * CARD_CODE_STEPS + 1024 + 13 * CARD_TABLES,", "12 -> 13", DECLARED),
    ("CARD_SPIRV_TYPES = 12 * CARD_CODE_STEPS + 1024 + 13 * CARD_TABLES,", "12 -> 11", DECLARED),
    ("CARD_SPIRV_TYPES = 12 * CARD_CODE_STEPS + 1024 + 13 * CARD_TABLES,", "1024 -> 1025", DECLARED),
    ("CARD_SPIRV_TYPES = 12 * CARD_CODE_STEPS + 1024 + 13 * CARD_TABLES,", "1024 -> 1023", DECLARED),
    ("CARD_SPIRV_TYPES = 12 * CARD_CODE_STEPS + 1024 + 13 * CARD_TABLES,", "+ -> - #1",
     DECLARED),
    ("CARD_SPIRV_TYPES = 12 * CARD_CODE_STEPS + 1024 + 13 * CARD_TABLES,", "13 -> 14", DECLARED),
    ("CARD_SPIRV_TYPES = 12 * CARD_CODE_STEPS + 1024 + 13 * CARD_TABLES,", "13 -> 12", DECLARED),
    ("CARD_SPIRV_TYPES = 12 * CARD_CODE_STEPS + 1024 + 13 * CARD_TABLES,", "* -> + #2",
     DECLARED),
    ("uint32_t table[2 + CARD_TABLES];", "2 -> 3", LONGER),
    ("CARD_SPIRV_FUNCTION = 30 * CARD_CODE_STEPS,", "30 -> 31", LONGER),
    ("CARD_SPIRV_VALUES = 3,", "3 -> 4", LONGER),
    ("uint32_t notes[CARD_SPIRV_NOTES];", "CARD_SPIRV_NOTES -> CARD_SPIRV_TYPES", LONGER),
    ("uint32_t variables[CARD_SPIRV_VARIABLES];", "CARD_SPIRV_VARIABLES -> CARD_SPIRV_TYPES",
     LONGER),
    ("uint32_t made[CARD_CODE_STEPS + 1];", "1 -> 2", LONGER),
    ("uint32_t type[3];", "3 -> 4", LONGER),
    ("uint32_t memory[3];", "3 -> 4", LONGER),
    ("uint32_t number[3];", "3 -> 4", LONGER),
    ("uint32_t variable[3];", "3 -> 4", LONGER),
    ("CARD_SPIRV_SEMANTICS_OF_SHARED = 0x8 | 0x100,", "| -> ^", NO_BIT),
    ("assert(*count + operands_count < room);", "< -> <=", FULL),
    ("assert(*count + operands_count < room);", "removed", FULL),
    ("words[(*count)++] = (uint32_t)(operands_count + 1) << 16 | instruction;", "| -> ^",
     INSTRUCTION),
    ("uint32_t all[2 + CARD_SPIRV_VALUES] = {type, spirv->next++};", "2 -> 3", LONGER),
    ("uint32_t all[2 + CARD_SPIRV_VALUES] = {type, spirv->next++};",
     "CARD_SPIRV_VALUES -> CARD_PARAMETERS", LONGER),
    ("assert(count <= CARD_SPIRV_VALUES);", "CARD_SPIRV_VALUES -> CARD_PARAMETERS", OWN),
    ("assert(count <= CARD_SPIRV_VALUES);", "removed", OWN),
    ("uint32_t all[1 + CARD_PARAMETERS] = {spirv->next++};", "1 -> 2", LONGER),
    ("assert(count <= CARD_PARAMETERS);", "removed",
     "the types are declared by this file alone, none with more members than a program has"
     " parameters", "card_spirv_type"),
    ("assert(spirv->globals_count < CARD_SPIRV_GLOBALS);", "< -> <=", SHARED),
    ("assert(spirv->globals_count < CARD_SPIRV_GLOBALS);", "removed", SHARED),
    ("card_spirv_put(spirv->notes, &spirv->notes_count, CARD_SPIRV_NOTES, instruction,",
     "CARD_SPIRV_NOTES -> CARD_SPIRV_TYPES",
     "what a module says about its numbers is the same 115 words in every module, below"
     " either limit"),
    ("static uint32_t list[4 + CARD_SPIRV_GLOBALS];", "4 -> 5", LONGER),
    ("for (size_t i = 0; i < sizeof needs / sizeof needs[0]; i++) {", "0 -> 1 #2", SAME_SIZE),
    ("card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_CAPABILITY,",
     "CARD_SPIRV_WORDS -> CARD_SPIRV_FUNCTION", HEAD),
    ("card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_EXT_INST_IMPORT,",
     "CARD_SPIRV_WORDS -> CARD_SPIRV_FUNCTION", HEAD),
    ("card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_MEMORY_MODEL,",
     "CARD_SPIRV_WORDS -> CARD_SPIRV_FUNCTION", HEAD),
    ("card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_ENTRY_POINT,",
     "CARD_SPIRV_WORDS -> CARD_SPIRV_FUNCTION", HEAD),
    ("card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_EXECUTION_MODE,",
     "CARD_SPIRV_WORDS -> CARD_SPIRV_FUNCTION", HEAD),
    ("card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_FUNCTION,",
     "CARD_SPIRV_WORDS -> CARD_SPIRV_FUNCTION", HEAD),
    ("card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_LABEL,",
     "CARD_SPIRV_WORDS -> CARD_SPIRV_FUNCTION", HEAD),
    ("* sizeof words[0]);", "0 -> 1", SAME_SIZE),
    ("const uint32_t words[2] = {(uint32_t)value, (uint32_t)(value >> 32)};", "2 -> 3", LONGER),
    ("if (declared[0] == ((uint32_t)(count + 3) << 16 | CARD_SPIRV_OP_CONSTANT) &&", "| -> ^",
     INSTRUCTION),
    ("const uint32_t declaration[4] = {spirv->type[type], constant, words[0], words[1]};",
     "4 -> 5", LONGER),
    ("made[number] = card_spirv_number(spirv, type, (uint64_t)of[1] << 32 | of[0]);", "| -> ^",
     NO_BIT),
    ("uint32_t values[CARD_SPIRV_VALUES];", "CARD_SPIRV_VALUES -> CARD_PARAMETERS", LONGER),
    ("card_spirv_put(spirv->variables, &spirv->variables_count, CARD_SPIRV_VARIABLES,",
     "CARD_SPIRV_VARIABLES -> CARD_SPIRV_TYPES",
     "an entry has no more variables than steps, four words each: the smaller of the two"
     " limits"),
]

EQUIVALENT_SPIRV_HEADER = [
    ("CARD_SPIRV_WORDS = 50 * CARD_CODE_STEPS + 14 * CARD_TABLES + 8192,", "50 -> 51", WORDY),
    ("CARD_SPIRV_WORDS = 50 * CARD_CODE_STEPS + 14 * CARD_TABLES + 8192,", "50 -> 49", WORDY),
    ("CARD_SPIRV_WORDS = 50 * CARD_CODE_STEPS + 14 * CARD_TABLES + 8192,", "8192 -> 8193", WORDY),
    ("CARD_SPIRV_WORDS = 50 * CARD_CODE_STEPS + 14 * CARD_TABLES + 8192,", "8192 -> 8191", WORDY),
    ("CARD_SPIRV_WORDS = 50 * CARD_CODE_STEPS + 14 * CARD_TABLES + 8192,", "+ -> -", WORDY),
    ("CARD_SPIRV_WORDS = 50 * CARD_CODE_STEPS + 14 * CARD_TABLES + 8192,", "14 -> 15", WORDY),
    ("CARD_SPIRV_WORDS = 50 * CARD_CODE_STEPS + 14 * CARD_TABLES + 8192,", "14 -> 13", WORDY),
    ("CARD_SPIRV_WORDS = 50 * CARD_CODE_STEPS + 14 * CARD_TABLES + 8192,", "* -> + #2", WORDY),
]

EQUIVALENT_PTX = [
    ("char digits[10];", "10 -> 11", LONGER),
    ("va_end(arguments);", "removed",
     "with the compiler and the processor that the tests run on, the end of a list of"
     " arguments is no instruction"),
    ("type, made, values[0]);", "type -> of", SHIFTED),
    ('card_ptx_write(ptx, "$s$b $r, $r, $r;\\n", name, type, made, values[0], values[1]);',
     "type -> of", SHIFTED, "card_ptx_do", 1),
    ('card_ptx_write(ptx, "$s$b $r, $r, $r;\\n", name, type, made, values[0], values[1]);',
     "type -> of", "what these operations give is of the type of what they take",
     "card_ptx_do", 2),
    ("(uint64_t)step->values[1] << 32 | step->values[0]);", "| -> ^", NO_BIT),
]

EQUIVALENT_PTX_HEADER = [
    ("CARD_PTX_BYTES = 128 * CARD_CODE_STEPS + 12 * CARD_TABLES + 4096,", "128 -> 129", ROOMY),
    ("CARD_PTX_BYTES = 128 * CARD_CODE_STEPS + 12 * CARD_TABLES + 4096,", "12 -> 13", ROOMY),
    ("CARD_PTX_BYTES = 128 * CARD_CODE_STEPS + 12 * CARD_TABLES + 4096,", "4096 -> 4097", ROOMY),
    ("CARD_PTX_BYTES = 128 * CARD_CODE_STEPS + 12 * CARD_TABLES + 4096,", "4096 -> 4095", ROOMY),
]

EQUIVALENT_CUDA = [
    ("if (card_cuda.context_pop(&current) != 0) {", "current -> context", POPPED,
     "card_cuda_open"),
    ("card->context = context;", "context -> current #2", POPPED, "card_cuda_open"),
    ("for (size_t i = 0; i < count; i++) {", "count -> parameters",
     "the assert before the loop has the two equal", "card_cuda_prepare"),
    (".names_count = sizeof card_cuda_names / sizeof card_cuda_names[0],", "0 -> 1", SAME_SIZE),
]

EQUIVALENT_VULKAN = [
    ("(memory->types[i].flags & (wanted | CARD_VULKAN_MEMORY_PROTECTED)) == wanted) {",
     "| -> ^", "nothing asks for memory that is kept from the processor's side of the driver"),
    ("CARD_VULKAN_USAGE_TRANSFER_SRC | CARD_VULKAN_USAGE_TRANSFER_DST", "| -> ^", NO_BIT),
    ("CARD_VULKAN_MEMORY_HOST_VISIBLE | CARD_VULKAN_MEMORY_HOST_CACHED,", "| -> ^", NO_BIT),
    ("card->threads = most < along ? most : along;", "< -> <=", EQUAL),
    ("if (card->threads > CARD_THREADS) {", "> -> >=",
     "as many threads as the most are set to as many"),
    ("sizeof card->staged_step);", "staged_step -> staged_used",
     "the two numbers are of one type"),
    (".from = CARD_VULKAN_ACCESS_SHADER_WRITE | CARD_VULKAN_ACCESS_TRANSFER_WRITE,", "| -> ^",
     NO_BIT),
    (".to = CARD_VULKAN_ACCESS_SHADER_READ | CARD_VULKAN_ACCESS_SHADER_WRITE |", "| -> ^",
     NO_BIT),
    ("CARD_VULKAN_ACCESS_TRANSFER_READ | CARD_VULKAN_ACCESS_TRANSFER_WRITE,", "| -> ^", NO_BIT),
    ("CARD_VULKAN_STAGE_COMPUTE_SHADER | CARD_VULKAN_STAGE_TRANSFER,", "| -> ^", NO_BIT),
    ("CARD_VULKAN_USAGE_STORAGE_BUFFER | CARD_VULKAN_USAGE_SHADER_DEVICE_ADDRESS,", "| -> ^",
     NO_BIT),
    ("if (memory.address >= one->address && memory.address - one->address <= one->bytes &&",
     "<= -> <",
     "a part that is copied has a byte at least, so one that begins where a piece ends fails"
     " the condition after this one"),
    ("const size_t some = bytes - done < room ? bytes - done : room;", "< -> <=", EQUAL),
    (".bytes = card_spirv(words, code) * sizeof words[0],", "0 -> 1", SAME_SIZE),
    (".names_count = sizeof card_vulkan_names / sizeof card_vulkan_names[0],", "0 -> 1",
     SAME_SIZE),
]

EQUIVALENT_CARD = [
    ("static atomic_uint card_kinds = CARD_PTX | CARD_SPIRV;", "| -> ^", NO_BIT),
    ("void *const library = dlopen(backend->library, RTLD_NOW | RTLD_LOCAL);", "| -> ^", NO_BIT),
    ("*card = (struct card){0};", "0 -> 1",
     "a card begins with its name, whose first byte whatever opens the card writes, and a"
     " card that does not open is cleared once more", "bool card_open", 1),
]

EQUIVALENT_HEADER = [
    ("CARD_PTX = 1u << 0,", "<< -> >>", BY_ZERO),
]

mutate.mechanical("src/engine/card.c", STAGES, SUITES, NAMES_CARD, EQUIVALENT_CARD)
mutate.mechanical("src/engine/card.h", STAGES, SUITES, {}, EQUIVALENT_HEADER)
mutate.mechanical("src/engine/card_backend.h", STAGES, SUITES, {}, EQUIVALENT_BACKEND)
mutate.mechanical("src/engine/card_code.c", STAGES, SUITES, NAMES_CODE, EQUIVALENT_CODE)
mutate.mechanical("src/engine/card_code.h", STAGES, SUITES, {}, EQUIVALENT_CODE_HEADER)
mutate.mechanical("src/engine/cuda/api.h", STAGES, SUITES, {}, [])
mutate.mechanical("src/engine/cuda/driver.c", STAGES, SUITES, NAMES_CUDA, EQUIVALENT_CUDA)
mutate.mechanical("src/engine/cuda/ptx.c", STAGES, SUITES, NAMES_PTX, EQUIVALENT_PTX)
mutate.mechanical("src/engine/cuda/ptx.h", STAGES, SUITES, {}, EQUIVALENT_PTX_HEADER)
mutate.mechanical("src/engine/vulkan/api.h", STAGES, SUITES, {}, EQUIVALENT_VULKAN_API)
mutate.mechanical("src/engine/vulkan/driver.c", STAGES, SUITES, NAMES_VULKAN, EQUIVALENT_VULKAN)
mutate.mechanical("src/engine/vulkan/spirv.c", STAGES, SUITES, NAMES_SPIRV, EQUIVALENT_SPIRV)
mutate.mechanical("src/engine/vulkan/spirv.h", STAGES, SUITES, {}, EQUIVALENT_SPIRV_HEADER)
