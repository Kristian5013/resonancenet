// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/vulkan/spirv.h"

#include <assert.h>
#include <string.h>

// An entry in SPIR-V, written from its description.
//
// A module of SPIR-V is a row of words: five that say what it is, and then
// instructions. An instruction begins with a word that holds its length in
// words above its number, and what it computes or declares it gives a
// number, by which the later instructions take it. The instructions come
// in a fixed order of parts: what the module needs of a card and where it
// starts, what it says about its numbers, then the types, the constants
// and the variables outside the function, and last the function, whose
// own variables come first in it.
//
// The steps of a description are gone through once, and each adds to
// these parts at once, since a constant or a variable is first asked for
// in the middle of the function. So each part is kept by itself until the
// end, when they are put together.

enum : size_t {
    // The words that each part has room for. What a module says about its
    // numbers is the same 115 words in every module. A step adds 30 words
    // at most to the function, which is a number that is loaded at an
    // index that is a word; the address that it is loaded from is a step
    // that adds fewer, by more than the two words that the function ends
    // in. A step adds 12 words at most to the types, the constants and the
    // variables outside the function, which is words that are shared;
    // beside those the module declares what every module does, the few
    // numbers that its own instructions need, and how many words are
    // shared, in fewer than 91 different numbers: under 1024 words. A
    // table adds 20 words and five for each of its words, which is eight
    // more than the twelve of a step and a word of its own for each: 13
    // for every word that the tables may have. And a variable of the
    // function is four words.
    CARD_SPIRV_NOTES = 115,
    CARD_SPIRV_TYPES = 12 * CARD_CODE_STEPS + 1024 + 13 * CARD_TABLES,
    CARD_SPIRV_VARIABLES = 4 * CARD_CODE_STEPS,
    CARD_SPIRV_FUNCTION = 30 * CARD_CODE_STEPS,
    // The variables outside the function: the three of every module, the
    // words that are shared, of which there are no more than they have
    // words, and the tables likewise.
    CARD_SPIRV_GLOBALS = 3 + CARD_SHARED / 4 + CARD_TABLES,
    // The values that an instruction takes at most.
    CARD_SPIRV_VALUES = 3,
};

static_assert(CARD_SPIRV_NOTES + CARD_SPIRV_TYPES + CARD_SPIRV_VARIABLES + CARD_SPIRV_FUNCTION +
                  CARD_SPIRV_GLOBALS + 64 <=
              CARD_SPIRV_WORDS);

// A loop or a condition that is open: the places of the function that it
// jumps to.
struct card_spirv_nest {
    uint32_t head;
    uint32_t body;
    uint32_t step;
    uint32_t after;
};

// A module while it is written.
struct card_spirv {
    uint32_t function[CARD_SPIRV_FUNCTION];
    size_t count;
    uint32_t notes[CARD_SPIRV_NOTES];
    size_t notes_count;
    uint32_t types[CARD_SPIRV_TYPES];
    size_t types_count;
    uint32_t variables[CARD_SPIRV_VARIABLES];
    size_t variables_count;
    uint32_t globals[CARD_SPIRV_GLOBALS];
    size_t globals_count;
    // The number that the module has for what each step of the
    // description makes, by the number that the description has for it.
    uint32_t made[CARD_CODE_STEPS + 1];
    // The number that the next instruction gives to what it makes.
    uint32_t next;
    // The numbers of what every module declares: the types of the values
    // and the type of nothing; three words in a row, which is how a thread
    // is told its place, and the variables that hold the place in the
    // block and that of the block; the parameters; for each type of
    // number an array of such numbers in the memory of the card, as a
    // pointer to it and to one number of it; pointers to a shared word and
    // to a variable of each type; the library of instructions that the
    // module names; the function, its type and where it starts.
    uint32_t type[3];
    uint32_t nothing;
    uint32_t triple;
    uint32_t thread;
    uint32_t block;
    uint32_t arguments;
    uint32_t argument;
    uint32_t memory[3];
    uint32_t number[3];
    uint32_t shared_word;
    uint32_t variable[3];
    // A pointer to a word of a table, which a module declares where it
    // first loads one, or nothing; and what a table is declared from, its
    // type, its number and the numbers of its words.
    uint32_t table_word;
    uint32_t table[2 + CARD_TABLES];
    uint32_t library;
    uint32_t function_made;
    uint32_t function_type;
    uint32_t start;
    struct card_spirv_nest nest[CARD_CODE_NEST];
    size_t nested;
};

// The numbers of SPIR-V, under the names that it has for them.
enum : uint32_t {
    // The first words of a module: what tells it from other bytes, and
    // version 1.6 of the language.
    CARD_SPIRV_MAGIC = 0x07230203,
    CARD_SPIRV_VERSION_1_6 = 0x00010600,

    // The instructions that an entry is made of besides its operations.
    CARD_SPIRV_OP_EXT_INST_IMPORT = 11,
    CARD_SPIRV_OP_EXT_INST = 12,
    CARD_SPIRV_OP_MEMORY_MODEL = 14,
    CARD_SPIRV_OP_ENTRY_POINT = 15,
    CARD_SPIRV_OP_EXECUTION_MODE = 16,
    CARD_SPIRV_OP_CAPABILITY = 17,
    CARD_SPIRV_OP_TYPE_VOID = 19,
    CARD_SPIRV_OP_TYPE_BOOL = 20,
    CARD_SPIRV_OP_TYPE_INT = 21,
    CARD_SPIRV_OP_TYPE_VECTOR = 23,
    CARD_SPIRV_OP_TYPE_ARRAY = 28,
    CARD_SPIRV_OP_TYPE_RUNTIME_ARRAY = 29,
    CARD_SPIRV_OP_TYPE_STRUCT = 30,
    CARD_SPIRV_OP_TYPE_POINTER = 32,
    CARD_SPIRV_OP_TYPE_FUNCTION = 33,
    CARD_SPIRV_OP_CONSTANT = 43,
    CARD_SPIRV_OP_CONSTANT_COMPOSITE = 44,
    CARD_SPIRV_OP_FUNCTION = 54,
    CARD_SPIRV_OP_FUNCTION_END = 56,
    CARD_SPIRV_OP_VARIABLE = 59,
    CARD_SPIRV_OP_LOAD = 61,
    CARD_SPIRV_OP_STORE = 62,
    CARD_SPIRV_OP_ACCESS_CHAIN = 65,
    CARD_SPIRV_OP_DECORATE = 71,
    CARD_SPIRV_OP_MEMBER_DECORATE = 72,
    CARD_SPIRV_OP_COMPOSITE_EXTRACT = 81,
    CARD_SPIRV_OP_CONVERT_U_TO_PTR = 120,
    CARD_SPIRV_OP_CONTROL_BARRIER = 224,
    CARD_SPIRV_OP_LOOP_MERGE = 246,
    CARD_SPIRV_OP_SELECTION_MERGE = 247,
    CARD_SPIRV_OP_LABEL = 248,
    CARD_SPIRV_OP_BRANCH = 249,
    CARD_SPIRV_OP_BRANCH_CONDITIONAL = 250,
    CARD_SPIRV_OP_RETURN = 253,
    CARD_SPIRV_OP_S_DOT = 4450,

    // What a module needs of a card: programs at all, numbers of 64 bits,
    // memory by its address, and the product of the bytes of two words.
    CARD_SPIRV_CAPABILITY_SHADER = 1,
    CARD_SPIRV_CAPABILITY_INT64 = 11,
    CARD_SPIRV_CAPABILITY_PHYSICAL_STORAGE_BUFFER_ADDRESSES = 5347,
    CARD_SPIRV_CAPABILITY_DOT_PRODUCT = 6019,
    CARD_SPIRV_CAPABILITY_DOT_PRODUCT_INPUT_4X8_BIT_PACKED = 6018,

    // Addresses of 64 bits, the one model of memory that asks nothing
    // more of a card, a program that computes, and the mode that says how
    // many threads its blocks have.
    CARD_SPIRV_ADDRESSING_PHYSICAL_STORAGE_BUFFER_64 = 5348,
    CARD_SPIRV_MEMORY_GLSL450 = 1,
    CARD_SPIRV_MODEL_GL_COMPUTE = 5,
    CARD_SPIRV_MODE_LOCAL_SIZE = 17,

    // Where a variable lies: given to the thread, shared by its block,
    // with the module, in the function, among the parameters, in the
    // memory of the card.
    CARD_SPIRV_CLASS_INPUT = 1,
    CARD_SPIRV_CLASS_WORKGROUP = 4,
    CARD_SPIRV_CLASS_PRIVATE = 6,
    CARD_SPIRV_CLASS_FUNCTION = 7,
    CARD_SPIRV_CLASS_PUSH_CONSTANT = 9,
    CARD_SPIRV_CLASS_PHYSICAL_STORAGE_BUFFER = 5349,

    // What is said about a number: a structure is one that a card lays
    // out, how far the elements of an array lie apart, what a variable
    // tells the thread, where a member of a structure lies; and the two
    // things that a thread is told, the place of its block and its own
    // place in it.
    CARD_SPIRV_DECORATION_BLOCK = 2,
    CARD_SPIRV_DECORATION_ARRAY_STRIDE = 6,
    CARD_SPIRV_DECORATION_BUILT_IN = 11,
    CARD_SPIRV_DECORATION_OFFSET = 35,
    CARD_SPIRV_BUILT_IN_WORKGROUP_ID = 26,
    CARD_SPIRV_BUILT_IN_LOCAL_INVOCATION_ID = 27,

    // A load or a store says how its address is aligned. A barrier is one
    // of the block, behind which what the block shares is as it was
    // written: the two flags of that are AcquireRelease and
    // WorkgroupMemory. The product takes its bytes from words. And the
    // instruction that finds the highest bit, which is one of the library
    // GLSL.std.450.
    CARD_SPIRV_ACCESS_ALIGNED = 2,
    CARD_SPIRV_SCOPE_WORKGROUP = 2,
    CARD_SPIRV_SEMANTICS_OF_SHARED = 0x8 | 0x100,
    CARD_SPIRV_PACKED_VECTOR_FORMAT_4X8_BIT = 0,
    CARD_SPIRV_GLSL_FIND_U_MSB = 75,
};


// The number that SPIR-V has for each operation.
static const uint16_t card_spirv_ops[CARD_OPS] = {
    [CARD_OP_U_CONVERT] = 113,
    [CARD_OP_S_CONVERT] = 114,
    [CARD_OP_I_ADD] = 128,
    [CARD_OP_I_SUB] = 130,
    [CARD_OP_I_MUL] = 132,
    [CARD_OP_U_DIV] = 134,
    [CARD_OP_U_MOD] = 137,
    [CARD_OP_BITWISE_OR] = 197,
    [CARD_OP_BITWISE_XOR] = 198,
    [CARD_OP_BITWISE_AND] = 199,
    [CARD_OP_SHIFT_RIGHT_LOGICAL] = 194,
    [CARD_OP_SHIFT_RIGHT_ARITHMETIC] = 195,
    [CARD_OP_SHIFT_LEFT_LOGICAL] = 196,
    [CARD_OP_I_EQUAL] = 170,
    [CARD_OP_I_NOT_EQUAL] = 171,
    [CARD_OP_U_GREATER_THAN] = 172,
    [CARD_OP_S_GREATER_THAN] = 173,
    [CARD_OP_U_LESS_THAN] = 176,
    [CARD_OP_S_LESS_THAN] = 177,
    [CARD_OP_LOGICAL_NOT_EQUAL] = 165,
    [CARD_OP_LOGICAL_OR] = 166,
    [CARD_OP_LOGICAL_AND] = 167,
    [CARD_OP_LOGICAL_NOT] = 168,
    [CARD_OP_SELECT] = 169,
};

// The operands of an instruction: an array of them, and their number.
#define CARD_SPIRV_LIST(...)                                                                  \
    (const uint32_t[]){__VA_ARGS__}, sizeof((const uint32_t[]){__VA_ARGS__}) / sizeof(uint32_t)

// Adds an instruction to words, of which there are `*count` and room for
// `room`.
static void card_spirv_put(uint32_t *words, size_t *count, size_t room, uint32_t instruction,
                           const uint32_t *operands, size_t operands_count)
{
    assert(*count + operands_count < room);
    words[(*count)++] = (uint32_t)(operands_count + 1) << 16 | instruction;
    for (size_t i = 0; i < operands_count; i++) {
        words[(*count)++] = operands[i];
    }
}

// An instruction of the function that makes nothing.
static void card_spirv_add(struct card_spirv *spirv, uint32_t instruction,
                           const uint32_t *operands, size_t count)
{
    card_spirv_put(spirv->function, &spirv->count, CARD_SPIRV_FUNCTION, instruction, operands,
                   count);
}

// One that makes a value of the type of the given number. Returns the
// number of the value.
static uint32_t card_spirv_value(struct card_spirv *spirv, uint32_t instruction, uint32_t type,
                                 const uint32_t *operands, size_t count)
{
    uint32_t all[2 + CARD_SPIRV_VALUES] = {type, spirv->next++};

    assert(count <= CARD_SPIRV_VALUES);
    for (size_t i = 0; i < count; i++) {
        all[2 + i] = operands[i];
    }
    card_spirv_add(spirv, instruction, all, 2 + count);
    return all[1];
}

// A type. Returns its number.
static uint32_t card_spirv_type(struct card_spirv *spirv, uint32_t instruction,
                                const uint32_t *operands, size_t count)
{
    uint32_t all[1 + CARD_PARAMETERS] = {spirv->next++};

    assert(count <= CARD_PARAMETERS);
    for (size_t i = 0; i < count; i++) {
        all[1 + i] = operands[i];
    }
    card_spirv_put(spirv->types, &spirv->types_count, CARD_SPIRV_TYPES, instruction, all,
                   1 + count);
    return all[0];
}

// A variable outside the function, which lies where `place` says and
// whose pointer is of the given type. Returns its number.
static uint32_t card_spirv_global(struct card_spirv *spirv, uint32_t pointer, uint32_t place)
{
    const uint32_t variable = spirv->next++;

    assert(spirv->globals_count < CARD_SPIRV_GLOBALS);
    card_spirv_put(spirv->types, &spirv->types_count, CARD_SPIRV_TYPES, CARD_SPIRV_OP_VARIABLE,
                   CARD_SPIRV_LIST(pointer, variable, place));
    spirv->globals[spirv->globals_count++] = variable;
    return variable;
}

// What is said about a number.
static void card_spirv_note(struct card_spirv *spirv, uint32_t instruction,
                            const uint32_t *operands, size_t count)
{
    card_spirv_put(spirv->notes, &spirv->notes_count, CARD_SPIRV_NOTES, instruction, operands,
                   count);
}

// The bytes of a number of a type.
static uint32_t card_spirv_bytes(enum card_type type)
{
    return type == CARD_WORD ? 4 : 8;
}

// Begins a module: the parts are empty but for what every module declares.
static void card_spirv_begin(struct card_spirv *spirv)
{
    uint32_t members[CARD_PARAMETERS];

    spirv->count = 0;
    spirv->notes_count = 0;
    spirv->types_count = 0;
    spirv->variables_count = 0;
    spirv->globals_count = 0;
    spirv->next = 1;
    spirv->nested = 0;
    spirv->table_word = 0;

    spirv->nothing = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_VOID, nullptr, 0);
    spirv->type[CARD_BOOL] = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_BOOL, nullptr, 0);
    spirv->type[CARD_WORD] = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_INT,
                                             CARD_SPIRV_LIST(32, 0));
    spirv->type[CARD_WIDE] = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_INT,
                                             CARD_SPIRV_LIST(64, 0));
    spirv->function_type = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_FUNCTION,
                                           CARD_SPIRV_LIST(spirv->nothing));

    // The places of the thread and of its block.
    spirv->triple = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_VECTOR,
                                    CARD_SPIRV_LIST(spirv->type[CARD_WORD], 3));
    const uint32_t given = card_spirv_type(
        spirv, CARD_SPIRV_OP_TYPE_POINTER, CARD_SPIRV_LIST(CARD_SPIRV_CLASS_INPUT, spirv->triple));

    spirv->thread = card_spirv_global(spirv, given, CARD_SPIRV_CLASS_INPUT);
    spirv->block = card_spirv_global(spirv, given, CARD_SPIRV_CLASS_INPUT);
    card_spirv_note(spirv, CARD_SPIRV_OP_DECORATE,
                    CARD_SPIRV_LIST(spirv->thread, CARD_SPIRV_DECORATION_BUILT_IN,
                                    CARD_SPIRV_BUILT_IN_LOCAL_INVOCATION_ID));
    card_spirv_note(spirv, CARD_SPIRV_OP_DECORATE,
                    CARD_SPIRV_LIST(spirv->block, CARD_SPIRV_DECORATION_BUILT_IN,
                                    CARD_SPIRV_BUILT_IN_WORKGROUP_ID));

    // The parameters: a structure of wide numbers, eight bytes apart.
    for (size_t i = 0; i < CARD_PARAMETERS; i++) {
        members[i] = spirv->type[CARD_WIDE];
    }
    const uint32_t structure = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_STRUCT, members,
                                               CARD_PARAMETERS);

    card_spirv_note(spirv, CARD_SPIRV_OP_DECORATE,
                    CARD_SPIRV_LIST(structure, CARD_SPIRV_DECORATION_BLOCK));
    for (size_t i = 0; i < CARD_PARAMETERS; i++) {
        card_spirv_note(spirv, CARD_SPIRV_OP_MEMBER_DECORATE,
                        CARD_SPIRV_LIST(structure, (uint32_t)i, CARD_SPIRV_DECORATION_OFFSET,
                                        (uint32_t)(8 * i)));
    }
    spirv->arguments = card_spirv_global(
        spirv,
        card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_POINTER,
                        CARD_SPIRV_LIST(CARD_SPIRV_CLASS_PUSH_CONSTANT, structure)),
        CARD_SPIRV_CLASS_PUSH_CONSTANT);
    spirv->argument = card_spirv_type(
        spirv, CARD_SPIRV_OP_TYPE_POINTER,
        CARD_SPIRV_LIST(CARD_SPIRV_CLASS_PUSH_CONSTANT, spirv->type[CARD_WIDE]));

    // The memory of the card: at an address, a structure that is one array
    // without an end of numbers of a type.
    for (enum card_type type = CARD_WORD; type <= CARD_WIDE; type++) {
        const uint32_t array = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_RUNTIME_ARRAY,
                                               CARD_SPIRV_LIST(spirv->type[type]));
        const uint32_t whole = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_STRUCT,
                                               CARD_SPIRV_LIST(array));

        card_spirv_note(spirv, CARD_SPIRV_OP_DECORATE,
                        CARD_SPIRV_LIST(array, CARD_SPIRV_DECORATION_ARRAY_STRIDE,
                                        card_spirv_bytes(type)));
        card_spirv_note(spirv, CARD_SPIRV_OP_DECORATE,
                        CARD_SPIRV_LIST(whole, CARD_SPIRV_DECORATION_BLOCK));
        card_spirv_note(spirv, CARD_SPIRV_OP_MEMBER_DECORATE,
                        CARD_SPIRV_LIST(whole, 0, CARD_SPIRV_DECORATION_OFFSET, 0));
        spirv->memory[type] = card_spirv_type(
            spirv, CARD_SPIRV_OP_TYPE_POINTER,
            CARD_SPIRV_LIST(CARD_SPIRV_CLASS_PHYSICAL_STORAGE_BUFFER, whole));
        spirv->number[type] = card_spirv_type(
            spirv, CARD_SPIRV_OP_TYPE_POINTER,
            CARD_SPIRV_LIST(CARD_SPIRV_CLASS_PHYSICAL_STORAGE_BUFFER, spirv->type[type]));
    }

    spirv->shared_word = card_spirv_type(
        spirv, CARD_SPIRV_OP_TYPE_POINTER,
        CARD_SPIRV_LIST(CARD_SPIRV_CLASS_WORKGROUP, spirv->type[CARD_WORD]));
    for (enum card_type type = CARD_BOOL; type <= CARD_WIDE; type++) {
        spirv->variable[type] = card_spirv_type(
            spirv, CARD_SPIRV_OP_TYPE_POINTER,
            CARD_SPIRV_LIST(CARD_SPIRV_CLASS_FUNCTION, spirv->type[type]));
    }
    spirv->library = spirv->next++;
    spirv->function_made = spirv->next++;
    spirv->start = spirv->next++;
}

// The words of a text as a module holds one: four bytes to a word, the
// first of them lowest, and a zero after the last. Returns how many words
// they are.
static size_t card_spirv_text(uint32_t *words, const char *text)
{
    const size_t bytes = strlen(text) + 1;
    const size_t count = (bytes + 3) / 4;

    for (size_t i = 0; i < count; i++) {
        words[i] = 0;
    }
    for (size_t i = 0; i < bytes; i++) {
        words[i / 4] |= (uint32_t)(uint8_t)text[i] << 8 * (i % 4);
    }
    return count;
}

// Ends a module, for blocks of so many threads: its parts are put together
// in `words`. Returns how many they are.
static size_t card_spirv_finish(struct card_spirv *spirv, uint32_t *words, size_t threads)
{
    static const uint32_t needs[] = {
        CARD_SPIRV_CAPABILITY_SHADER,
        CARD_SPIRV_CAPABILITY_INT64,
        CARD_SPIRV_CAPABILITY_PHYSICAL_STORAGE_BUFFER_ADDRESSES,
        CARD_SPIRV_CAPABILITY_DOT_PRODUCT,
        CARD_SPIRV_CAPABILITY_DOT_PRODUCT_INPUT_4X8_BIT_PACKED,
    };
    // The longest list is that of where the module starts: two numbers,
    // the two words of the name, and the variables outside the function.
    static uint32_t list[4 + CARD_SPIRV_GLOBALS];
    size_t count = 0;
    size_t length;

    card_spirv_add(spirv, CARD_SPIRV_OP_RETURN, nullptr, 0);
    card_spirv_add(spirv, CARD_SPIRV_OP_FUNCTION_END, nullptr, 0);

    // What the module is; the third word is for whoever wrote it, and the
    // fourth is above every number that it gives out.
    words[count++] = CARD_SPIRV_MAGIC;
    words[count++] = CARD_SPIRV_VERSION_1_6;
    words[count++] = 0;
    words[count++] = spirv->next;
    words[count++] = 0;
    for (size_t i = 0; i < sizeof needs / sizeof needs[0]; i++) {
        card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_CAPABILITY, &needs[i], 1);
    }
    list[0] = spirv->library;
    length = 1 + card_spirv_text(list + 1, "GLSL.std.450");
    card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_EXT_INST_IMPORT, list, length);
    card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_MEMORY_MODEL,
                   CARD_SPIRV_LIST(CARD_SPIRV_ADDRESSING_PHYSICAL_STORAGE_BUFFER_64,
                                   CARD_SPIRV_MEMORY_GLSL450));
    // Where the module starts, under the name that the pipeline asks for,
    // and the variables outside the function.
    list[0] = CARD_SPIRV_MODEL_GL_COMPUTE;
    list[1] = spirv->function_made;
    length = 2 + card_spirv_text(list + 2, "main");
    for (size_t i = 0; i < spirv->globals_count; i++) {
        list[length++] = spirv->globals[i];
    }
    card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_ENTRY_POINT, list, length);
    card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_EXECUTION_MODE,
                   CARD_SPIRV_LIST(spirv->function_made, CARD_SPIRV_MODE_LOCAL_SIZE,
                                   (uint32_t)threads, 1, 1));
    memcpy(words + count, spirv->notes, spirv->notes_count * sizeof words[0]);
    count += spirv->notes_count;
    memcpy(words + count, spirv->types, spirv->types_count * sizeof words[0]);
    count += spirv->types_count;
    card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_FUNCTION,
                   CARD_SPIRV_LIST(spirv->nothing, spirv->function_made, 0, spirv->function_type));
    card_spirv_put(words, &count, CARD_SPIRV_WORDS, CARD_SPIRV_OP_LABEL,
                   CARD_SPIRV_LIST(spirv->start));
    memcpy(words + count, spirv->variables, spirv->variables_count * sizeof words[0]);
    count += spirv->variables_count;
    memcpy(words + count, spirv->function, spirv->count * sizeof words[0]);
    return count + spirv->count;
}

// A number that the module declares, of the type that is a word or a wide
// number. It is declared once: it is looked for among those that the
// module has.
static uint32_t card_spirv_number(struct card_spirv *spirv, enum card_type type, uint64_t value)
{
    const uint32_t words[2] = {(uint32_t)value, (uint32_t)(value >> 32)};
    const size_t count = type == CARD_WIDE ? 2 : 1;

    for (size_t i = 0; i < spirv->types_count; i += spirv->types[i] >> 16) {
        const uint32_t *const declared = &spirv->types[i];

        if (declared[0] == ((uint32_t)(count + 3) << 16 | CARD_SPIRV_OP_CONSTANT) &&
            declared[1] == spirv->type[type] && memcmp(declared + 3, words, count * 4) == 0) {
            return declared[2];
        }
    }
    const uint32_t constant = spirv->next++;

    const uint32_t declaration[4] = {spirv->type[type], constant, words[0], words[1]};

    card_spirv_put(spirv->types, &spirv->types_count, CARD_SPIRV_TYPES, CARD_SPIRV_OP_CONSTANT,
                   declaration, 2 + count);
    return constant;
}

// An operation of SPIR-V on values, with the result of a type of the
// description.
static uint32_t card_spirv_do(struct card_spirv *spirv, uint32_t op, enum card_type type,
                              const uint32_t *values, size_t count)
{
    return card_spirv_value(spirv, op, spirv->type[type], values, count);
}

// One of the three words of a place that a thread is told.
static uint32_t card_spirv_told(struct card_spirv *spirv, uint32_t variable, uint32_t which)
{
    const uint32_t place = card_spirv_value(spirv, CARD_SPIRV_OP_LOAD, spirv->triple,
                                            CARD_SPIRV_LIST(variable));

    return card_spirv_value(spirv, CARD_SPIRV_OP_COMPOSITE_EXTRACT, spirv->type[CARD_WORD],
                            CARD_SPIRV_LIST(place, which));
}

// Where a number lies in the memory of the card: a pointer to it. `word`
// says that the index is a word and not a wide number.
//
// The module computes the place itself, in wide numbers, and the chain
// that leads to the number has no index but zero. What a driver makes of
// the index of a chain is its own: NVIDIA's counts the bytes that it comes
// to in 32 bits, also where the index is a wide number, and so reaches no
// further than 4 GiB after the address.
static uint32_t card_spirv_at(struct card_spirv *spirv, enum card_type type, uint32_t address,
                              uint32_t index, bool word)
{
    const uint32_t zero = card_spirv_number(spirv, CARD_WORD, 0);
    const uint32_t bytes = card_spirv_number(spirv, CARD_WIDE, card_spirv_bytes(type));
    const uint32_t wide = word ? card_spirv_do(spirv, card_spirv_ops[CARD_OP_U_CONVERT],
                                               CARD_WIDE, &index, 1)
                               : index;
    const uint32_t after = card_spirv_do(spirv, card_spirv_ops[CARD_OP_I_MUL], CARD_WIDE,
                                         CARD_SPIRV_LIST(wide, bytes));
    const uint32_t at = card_spirv_do(spirv, card_spirv_ops[CARD_OP_I_ADD], CARD_WIDE,
                                      CARD_SPIRV_LIST(address, after));
    const uint32_t memory = card_spirv_value(spirv, CARD_SPIRV_OP_CONVERT_U_TO_PTR,
                                             spirv->memory[type], CARD_SPIRV_LIST(at));

    return card_spirv_value(spirv, CARD_SPIRV_OP_ACCESS_CHAIN, spirv->number[type],
                            CARD_SPIRV_LIST(memory, zero, zero));
}

// A place of the function that is jumped to, from here on.
static void card_spirv_place(struct card_spirv *spirv, uint32_t place)
{
    card_spirv_add(spirv, CARD_SPIRV_OP_LABEL, CARD_SPIRV_LIST(place));
}

static void card_spirv_jump(struct card_spirv *spirv, uint32_t place)
{
    card_spirv_add(spirv, CARD_SPIRV_OP_BRANCH, CARD_SPIRV_LIST(place));
}

// What the step of a number of the description becomes. Where the step
// makes something, the number that the module has for that is kept.
static void card_spirv_step(struct card_spirv *spirv, const struct card_code *code,
                            uint32_t number)
{
    const struct card_code_step *const step = &code->steps[number - 1];
    const enum card_type type = (enum card_type)step->type;
    // What the step takes, and the numbers that the module has for the
    // values among that.
    const uint32_t *const of = step->values;
    uint32_t *const made = spirv->made;

    switch (step->kind) {
    case CARD_CODE_NUMBER:
        made[number] = card_spirv_number(spirv, type, (uint64_t)of[1] << 32 | of[0]);
        break;
    case CARD_CODE_DO: {
        uint32_t values[CARD_SPIRV_VALUES];

        for (size_t i = 0; i < step->count; i++) {
            values[i] = made[of[i]];
        }
        made[number] = card_spirv_do(spirv, card_spirv_ops[step->op], type, values, step->count);
        break;
    }
    case CARD_CODE_DOT:
        made[number] = card_spirv_value(
            spirv, CARD_SPIRV_OP_S_DOT, spirv->type[CARD_WORD],
            CARD_SPIRV_LIST(made[of[0]], made[of[1]], CARD_SPIRV_PACKED_VECTOR_FORMAT_4X8_BIT));
        break;
    case CARD_CODE_TOP:
        made[number] = card_spirv_value(
            spirv, CARD_SPIRV_OP_EXT_INST, spirv->type[CARD_WORD],
            CARD_SPIRV_LIST(spirv->library, CARD_SPIRV_GLSL_FIND_U_MSB, made[of[0]]));
        break;
    case CARD_CODE_PARAMETER: {
        const uint32_t index = card_spirv_number(spirv, CARD_WORD, of[0]);
        const uint32_t at = card_spirv_value(spirv, CARD_SPIRV_OP_ACCESS_CHAIN, spirv->argument,
                                             CARD_SPIRV_LIST(spirv->arguments, index));

        made[number] = card_spirv_value(spirv, CARD_SPIRV_OP_LOAD, spirv->type[CARD_WIDE],
                                        CARD_SPIRV_LIST(at));
        break;
    }
    case CARD_CODE_THREAD:
        made[number] = card_spirv_told(spirv, spirv->thread, 0);
        break;
    case CARD_CODE_BLOCK: {
        // The blocks of a run are numbered row by row.
        const uint32_t rows = card_spirv_told(spirv, spirv->block, 1);
        const uint32_t row = card_spirv_number(spirv, CARD_WORD, CARD_VULKAN_ROW);
        const uint32_t before = card_spirv_do(spirv, card_spirv_ops[CARD_OP_I_MUL], CARD_WORD,
                                              CARD_SPIRV_LIST(rows, row));
        const uint32_t along = card_spirv_told(spirv, spirv->block, 0);

        made[number] = card_spirv_do(spirv, card_spirv_ops[CARD_OP_I_ADD], CARD_WORD,
                                     CARD_SPIRV_LIST(before, along));
        break;
    }
    case CARD_CODE_VARIABLE: {
        const uint32_t variable = spirv->next++;

        card_spirv_put(spirv->variables, &spirv->variables_count, CARD_SPIRV_VARIABLES,
                       CARD_SPIRV_OP_VARIABLE,
                       CARD_SPIRV_LIST(spirv->variable[type], variable,
                                       CARD_SPIRV_CLASS_FUNCTION));
        made[number] = variable;
        break;
    }
    case CARD_CODE_GET:
        made[number] = card_spirv_value(spirv, CARD_SPIRV_OP_LOAD, spirv->type[type],
                                        CARD_SPIRV_LIST(made[of[0]]));
        break;
    case CARD_CODE_SET:
        card_spirv_add(spirv, CARD_SPIRV_OP_STORE, CARD_SPIRV_LIST(made[of[0]], made[of[1]]));
        break;
    case CARD_CODE_LOAD: {
        const bool word = code->steps[of[1] - 1].type == CARD_WORD;
        const uint32_t at = card_spirv_at(spirv, type, made[of[0]], made[of[1]], word);

        made[number] = card_spirv_value(
            spirv, CARD_SPIRV_OP_LOAD, spirv->type[type],
            CARD_SPIRV_LIST(at, CARD_SPIRV_ACCESS_ALIGNED, card_spirv_bytes(type)));
        break;
    }
    case CARD_CODE_STORE: {
        const bool word = code->steps[of[1] - 1].type == CARD_WORD;
        const uint32_t at = card_spirv_at(spirv, type, made[of[0]], made[of[1]], word);

        card_spirv_add(spirv, CARD_SPIRV_OP_STORE,
                       CARD_SPIRV_LIST(at, made[of[2]], CARD_SPIRV_ACCESS_ALIGNED,
                                       card_spirv_bytes(type)));
        break;
    }
    case CARD_CODE_SHARED: {
        const uint32_t count = card_spirv_number(spirv, CARD_WORD, of[0]);
        const uint32_t array = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_ARRAY,
                                               CARD_SPIRV_LIST(spirv->type[CARD_WORD], count));
        const uint32_t pointer = card_spirv_type(
            spirv, CARD_SPIRV_OP_TYPE_POINTER, CARD_SPIRV_LIST(CARD_SPIRV_CLASS_WORKGROUP, array));

        made[number] = card_spirv_global(spirv, pointer, CARD_SPIRV_CLASS_WORKGROUP);
        break;
    }
    case CARD_CODE_SHARED_LOAD: {
        const uint32_t at = card_spirv_value(spirv, CARD_SPIRV_OP_ACCESS_CHAIN,
                                             spirv->shared_word,
                                             CARD_SPIRV_LIST(made[of[0]], made[of[1]]));

        made[number] = card_spirv_value(spirv, CARD_SPIRV_OP_LOAD, spirv->type[CARD_WORD],
                                        CARD_SPIRV_LIST(at));
        break;
    }
    case CARD_CODE_SHARED_STORE: {
        const uint32_t at = card_spirv_value(spirv, CARD_SPIRV_OP_ACCESS_CHAIN,
                                             spirv->shared_word,
                                             CARD_SPIRV_LIST(made[of[0]], made[of[1]]));

        card_spirv_add(spirv, CARD_SPIRV_OP_STORE, CARD_SPIRV_LIST(at, made[of[2]]));
        break;
    }
    case CARD_CODE_TABLE: {
        // A table is a variable of the module that begins as its words:
        // their numbers, the whole of them, and the variable.
        const uint32_t *const words = &code->tables[of[0]];
        const uint32_t count = card_spirv_number(spirv, CARD_WORD, of[1]);
        const uint32_t array = card_spirv_type(spirv, CARD_SPIRV_OP_TYPE_ARRAY,
                                               CARD_SPIRV_LIST(spirv->type[CARD_WORD], count));
        const uint32_t pointer = card_spirv_type(
            spirv, CARD_SPIRV_OP_TYPE_POINTER, CARD_SPIRV_LIST(CARD_SPIRV_CLASS_PRIVATE, array));

        for (uint32_t i = 0; i < of[1]; i++) {
            spirv->table[2 + i] = card_spirv_number(spirv, CARD_WORD, words[i]);
        }
        const uint32_t whole = spirv->next++;
        const uint32_t variable = spirv->next++;

        spirv->table[0] = array;
        spirv->table[1] = whole;
        card_spirv_put(spirv->types, &spirv->types_count, CARD_SPIRV_TYPES,
                       CARD_SPIRV_OP_CONSTANT_COMPOSITE, spirv->table, 2 + of[1]);
        assert(spirv->globals_count < CARD_SPIRV_GLOBALS);
        card_spirv_put(spirv->types, &spirv->types_count, CARD_SPIRV_TYPES,
                       CARD_SPIRV_OP_VARIABLE,
                       CARD_SPIRV_LIST(pointer, variable, CARD_SPIRV_CLASS_PRIVATE, whole));
        spirv->globals[spirv->globals_count++] = variable;
        made[number] = variable;
        break;
    }
    case CARD_CODE_TABLE_LOAD: {
        if (spirv->table_word == 0) {
            spirv->table_word = card_spirv_type(
                spirv, CARD_SPIRV_OP_TYPE_POINTER,
                CARD_SPIRV_LIST(CARD_SPIRV_CLASS_PRIVATE, spirv->type[CARD_WORD]));
        }
        const uint32_t at = card_spirv_value(spirv, CARD_SPIRV_OP_ACCESS_CHAIN,
                                             spirv->table_word,
                                             CARD_SPIRV_LIST(made[of[0]], made[of[1]]));

        made[number] = card_spirv_value(spirv, CARD_SPIRV_OP_LOAD, spirv->type[CARD_WORD],
                                        CARD_SPIRV_LIST(at));
        break;
    }
    case CARD_CODE_BARRIER: {
        const uint32_t of_block = card_spirv_number(spirv, CARD_WORD,
                                                    CARD_SPIRV_SCOPE_WORKGROUP);
        const uint32_t of_shared = card_spirv_number(spirv, CARD_WORD,
                                                     CARD_SPIRV_SEMANTICS_OF_SHARED);

        card_spirv_add(spirv, CARD_SPIRV_OP_CONTROL_BARRIER,
                       CARD_SPIRV_LIST(of_block, of_block, of_shared));
        break;
    }
    case CARD_CODE_LOOP: {
        // A loop of SPIR-V has a head, which says where the loop ends and
        // where a turn of it does; from there it goes to the condition,
        // then through the body to the end of the turn, and back to the
        // head.
        struct card_spirv_nest *const nest = &spirv->nest[spirv->nested++];

        nest->head = spirv->next++;
        nest->body = spirv->next++;
        nest->step = spirv->next++;
        nest->after = spirv->next++;
        const uint32_t condition = spirv->next++;

        card_spirv_jump(spirv, nest->head);
        card_spirv_place(spirv, nest->head);
        card_spirv_add(spirv, CARD_SPIRV_OP_LOOP_MERGE,
                       CARD_SPIRV_LIST(nest->after, nest->step, 0));
        card_spirv_jump(spirv, condition);
        card_spirv_place(spirv, condition);
        break;
    }
    case CARD_CODE_WHILE: {
        const struct card_spirv_nest *const nest = &spirv->nest[spirv->nested - 1];

        card_spirv_add(spirv, CARD_SPIRV_OP_BRANCH_CONDITIONAL,
                       CARD_SPIRV_LIST(made[of[0]], nest->body, nest->after));
        card_spirv_place(spirv, nest->body);
        break;
    }
    case CARD_CODE_IF: {
        struct card_spirv_nest *const nest = &spirv->nest[spirv->nested++];

        nest->body = spirv->next++;
        nest->after = spirv->next++;
        card_spirv_add(spirv, CARD_SPIRV_OP_SELECTION_MERGE, CARD_SPIRV_LIST(nest->after, 0));
        card_spirv_add(spirv, CARD_SPIRV_OP_BRANCH_CONDITIONAL,
                       CARD_SPIRV_LIST(made[of[0]], nest->body, nest->after));
        card_spirv_place(spirv, nest->body);
        break;
    }
    default: {
        // The end of the loop or of the condition that began last.
        const struct card_spirv_nest *const nest = &spirv->nest[--spirv->nested];

        if (code->steps[of[0] - 1].kind == CARD_CODE_LOOP) {
            card_spirv_jump(spirv, nest->step);
            card_spirv_place(spirv, nest->step);
            card_spirv_jump(spirv, nest->head);
        } else {
            card_spirv_jump(spirv, nest->after);
        }
        card_spirv_place(spirv, nest->after);
        break;
    }
    }
}

// One module is written at a time, in memory that is too much for a
// stack: that of whoever has the description (spirv.h).
static struct card_spirv card_spirv_written;

size_t card_spirv(uint32_t *words, const struct card_code *code)
{
    struct card_spirv *const spirv = &card_spirv_written;

    card_spirv_begin(spirv);
    for (uint32_t number = 1; number <= code->count; number++) {
        card_spirv_step(spirv, code, number);
    }
    return card_spirv_finish(spirv, words, code->threads);
}
