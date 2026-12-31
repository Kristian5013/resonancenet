// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/card_backend.h"

#include <assert.h>
#include <string.h>

#if defined(CARD_LIBRARIES)
#include <threads.h>
#endif

// An entry while it is described: every function of card_code.h looks at
// what it is given and adds a step. Nothing here is of a language of a
// card.

// A step of an entry, by the number of what it makes.
static const struct card_code_step *card_code_at(const struct card_code *code, uint32_t number)
{
    assert(number >= 1 && number <= code->count);
    return &code->steps[number - 1];
}

// The type of a value that a function is given: the number is one that the
// entry gave to a value, and the value is known here, since no loop and no
// condition that it was computed in has ended.
static enum card_type card_code_value(const struct card_code *code, uint32_t value)
{
    const struct card_code_step *const step = card_code_at(code, value);
    bool known = step->within == 0;

    assert(step->kind == CARD_CODE_NUMBER || step->kind == CARD_CODE_DO ||
           step->kind == CARD_CODE_DOT || step->kind == CARD_CODE_TOP ||
           step->kind == CARD_CODE_PARAMETER || step->kind == CARD_CODE_THREAD ||
           step->kind == CARD_CODE_BLOCK || step->kind == CARD_CODE_GET ||
           step->kind == CARD_CODE_LOAD || step->kind == CARD_CODE_SHARED_LOAD ||
           step->kind == CARD_CODE_TABLE_LOAD);
    for (size_t i = 0; i < code->nested; i++) {
        known |= code->nest[i] == step->within;
    }
    assert(known);
    return (enum card_type)step->type;
}

// Whether a value is a number, of either width.
static bool card_code_counts(enum card_type type)
{
    return type == CARD_WORD || type == CARD_WIDE;
}

// Adds a step, and returns the number of what it makes.
static uint32_t card_code_add(struct card_code *code, enum card_code_kind kind,
                              enum card_type type, const uint32_t *values, size_t count)
{
    struct card_code_step *const step = &code->steps[code->count];

    assert(code->count < CARD_CODE_STEPS);
    *step = (struct card_code_step){
        .kind = kind,
        .type = (uint8_t)type,
        .count = (uint8_t)count,
        .within = code->nested != 0 ? code->nest[code->nested - 1] : 0,
    };
    for (size_t i = 0; i < count; i++) {
        step->values[i] = values[i];
    }
    return (uint32_t)++code->count;
}

uint32_t card_code_number(struct card_code *code, enum card_type type, uint64_t value)
{
    const uint32_t halves[2] = {(uint32_t)value, (uint32_t)(value >> 32)};

    assert(card_code_counts(type));
    assert(type == CARD_WIDE || value <= UINT32_MAX);
    // A number is declared once: it is looked for among those that the
    // entry has.
    for (size_t i = 0; i < code->count; i++) {
        const struct card_code_step *const step = &code->steps[i];

        if (step->kind == CARD_CODE_NUMBER && step->type == type &&
            step->values[0] == halves[0] && step->values[1] == halves[1]) {
            return (uint32_t)(i + 1);
        }
    }
    const uint32_t number = card_code_add(code, CARD_CODE_NUMBER, type, halves, 2);

    // It is known everywhere, wherever it was first asked for.
    code->steps[number - 1].within = 0;
    return number;
}

uint32_t card_code_do(struct card_code *code, enum card_op op, enum card_type type,
                      const uint32_t *values, size_t count)
{
    // The types of the values. Every operation asks how many it is given
    // before it asks for the type of one.
    enum card_type of[3];

    assert(count <= 3);
    for (size_t i = 0; i < count; i++) {
        of[i] = card_code_value(code, values[i]);
    }
    switch (op) {
    case CARD_OP_U_CONVERT:
    case CARD_OP_S_CONVERT:
        assert(count == 1 && card_code_counts(type) && card_code_counts(of[0]) && of[0] != type);
        break;
    case CARD_OP_I_ADD:
    case CARD_OP_I_SUB:
    case CARD_OP_I_MUL:
    case CARD_OP_U_DIV:
    case CARD_OP_U_MOD:
    case CARD_OP_BITWISE_OR:
    case CARD_OP_BITWISE_XOR:
    case CARD_OP_BITWISE_AND:
        assert(count == 2 && card_code_counts(type) && of[0] == type && of[1] == type);
        break;
    case CARD_OP_SHIFT_RIGHT_LOGICAL:
    case CARD_OP_SHIFT_RIGHT_ARITHMETIC:
    case CARD_OP_SHIFT_LEFT_LOGICAL:
        assert(count == 2 && card_code_counts(type) && of[0] == type && card_code_counts(of[1]));
        break;
    case CARD_OP_I_EQUAL:
    case CARD_OP_I_NOT_EQUAL:
    case CARD_OP_U_GREATER_THAN:
    case CARD_OP_S_GREATER_THAN:
    case CARD_OP_U_LESS_THAN:
    case CARD_OP_S_LESS_THAN:
        assert(count == 2 && type == CARD_BOOL && card_code_counts(of[0]) && of[1] == of[0]);
        break;
    case CARD_OP_LOGICAL_NOT_EQUAL:
    case CARD_OP_LOGICAL_OR:
    case CARD_OP_LOGICAL_AND:
        assert(count == 2 && type == CARD_BOOL && of[0] == CARD_BOOL && of[1] == CARD_BOOL);
        break;
    case CARD_OP_LOGICAL_NOT:
        assert(count == 1 && type == CARD_BOOL && of[0] == CARD_BOOL);
        break;
    default:
        assert(op == CARD_OP_SELECT);
        assert(count == 3 && of[0] == CARD_BOOL && of[1] == type && of[2] == type);
        break;
    }
    const uint32_t made = card_code_add(code, CARD_CODE_DO, type, values, count);

    code->steps[made - 1].op = (uint8_t)op;
    return made;
}

uint32_t card_code_dot(struct card_code *code, uint32_t a, uint32_t b)
{
    const uint32_t values[2] = {a, b};

    assert(card_code_value(code, a) == CARD_WORD && card_code_value(code, b) == CARD_WORD);
    return card_code_add(code, CARD_CODE_DOT, CARD_WORD, values, 2);
}

uint32_t card_code_top(struct card_code *code, uint32_t word)
{
    assert(card_code_value(code, word) == CARD_WORD);
    return card_code_add(code, CARD_CODE_TOP, CARD_WORD, &word, 1);
}

uint32_t card_code_parameter(struct card_code *code, size_t index)
{
    const uint32_t which = (uint32_t)index;

    assert(index < CARD_PARAMETERS);
    if (code->parameters <= index) {
        code->parameters = index + 1;
    }
    return card_code_add(code, CARD_CODE_PARAMETER, CARD_WIDE, &which, 1);
}

uint32_t card_code_thread(struct card_code *code)
{
    return card_code_add(code, CARD_CODE_THREAD, CARD_WORD, nullptr, 0);
}

uint32_t card_code_block(struct card_code *code)
{
    return card_code_add(code, CARD_CODE_BLOCK, CARD_WORD, nullptr, 0);
}

uint32_t card_code_variable(struct card_code *code, enum card_type type)
{
    assert(type == CARD_BOOL || card_code_counts(type));
    return card_code_add(code, CARD_CODE_VARIABLE, type, nullptr, 0);
}

uint32_t card_code_get(struct card_code *code, enum card_type type, uint32_t variable)
{
    const struct card_code_step *const of = card_code_at(code, variable);

    assert(of->kind == CARD_CODE_VARIABLE && of->type == type);
    return card_code_add(code, CARD_CODE_GET, type, &variable, 1);
}

void card_code_set(struct card_code *code, uint32_t variable, uint32_t value)
{
    const struct card_code_step *const of = card_code_at(code, variable);
    const uint32_t values[2] = {variable, value};

    assert(of->kind == CARD_CODE_VARIABLE && card_code_value(code, value) == of->type);
    card_code_add(code, CARD_CODE_SET, (enum card_type)of->type, values, 2);
}

uint32_t card_code_load(struct card_code *code, enum card_type type, uint32_t address,
                        uint32_t index)
{
    const uint32_t values[2] = {address, index};

    assert(card_code_counts(type) && card_code_value(code, address) == CARD_WIDE &&
           card_code_counts(card_code_value(code, index)));
    return card_code_add(code, CARD_CODE_LOAD, type, values, 2);
}

void card_code_store(struct card_code *code, enum card_type type, uint32_t address,
                     uint32_t index, uint32_t value)
{
    const uint32_t values[3] = {address, index, value};

    assert(card_code_counts(type) && card_code_value(code, address) == CARD_WIDE &&
           card_code_counts(card_code_value(code, index)) &&
           card_code_value(code, value) == type);
    card_code_add(code, CARD_CODE_STORE, type, values, 3);
}

uint32_t card_code_shared(struct card_code *code, size_t words)
{
    assert(words >= 1 && words <= CARD_SHARED / 4 - code->shared);
    const uint32_t count = (uint32_t)words;

    code->shared += count;
    return card_code_add(code, CARD_CODE_SHARED, CARD_WORD, &count, 1);
}

uint32_t card_code_shared_load(struct card_code *code, uint32_t shared, uint32_t index)
{
    const uint32_t values[2] = {shared, index};

    assert(card_code_at(code, shared)->kind == CARD_CODE_SHARED &&
           card_code_counts(card_code_value(code, index)));
    return card_code_add(code, CARD_CODE_SHARED_LOAD, CARD_WORD, values, 2);
}

void card_code_shared_store(struct card_code *code, uint32_t shared, uint32_t index,
                            uint32_t value)
{
    const uint32_t values[3] = {shared, index, value};

    assert(card_code_at(code, shared)->kind == CARD_CODE_SHARED &&
           card_code_counts(card_code_value(code, index)) &&
           card_code_value(code, value) == CARD_WORD);
    card_code_add(code, CARD_CODE_SHARED_STORE, CARD_WORD, values, 3);
}

uint32_t card_code_table(struct card_code *code, const uint32_t *words, size_t count)
{
    assert(count >= 1 && count <= CARD_TABLES - code->tables_count);
    const uint32_t values[2] = {(uint32_t)code->tables_count, (uint32_t)count};

    memcpy(code->tables + code->tables_count, words, count * sizeof words[0]);
    code->tables_count += count;
    return card_code_add(code, CARD_CODE_TABLE, CARD_WORD, values, 2);
}

uint32_t card_code_table_load(struct card_code *code, uint32_t table, uint32_t index)
{
    const uint32_t values[2] = {table, index};

    assert(card_code_at(code, table)->kind == CARD_CODE_TABLE &&
           card_code_counts(card_code_value(code, index)));
    return card_code_add(code, CARD_CODE_TABLE_LOAD, CARD_WORD, values, 2);
}

void card_code_barrier(struct card_code *code)
{
    card_code_add(code, CARD_CODE_BARRIER, CARD_BOOL, nullptr, 0);
}

// Opens a loop or a condition with the step that was added last.
static void card_code_open(struct card_code *code)
{
    assert(code->nested < CARD_CODE_NEST);
    code->nest[code->nested] = (uint16_t)code->count;
    code->tested[code->nested++] = false;
}

void card_code_loop(struct card_code *code)
{
    card_code_add(code, CARD_CODE_LOOP, CARD_BOOL, nullptr, 0);
    card_code_open(code);
}

void card_code_while(struct card_code *code, uint32_t condition)
{
    assert(code->nested != 0);
    const size_t innermost = code->nested - 1;
    const uint32_t values[2] = {condition, code->nest[innermost]};

    assert(card_code_at(code, values[1])->kind == CARD_CODE_LOOP && !code->tested[innermost]);
    assert(card_code_value(code, condition) == CARD_BOOL);
    code->tested[innermost] = true;
    card_code_add(code, CARD_CODE_WHILE, CARD_BOOL, values, 2);
}

void card_code_if(struct card_code *code, uint32_t condition)
{
    assert(card_code_value(code, condition) == CARD_BOOL);
    card_code_add(code, CARD_CODE_IF, CARD_BOOL, &condition, 1);
    card_code_open(code);
}

void card_code_end(struct card_code *code)
{
    assert(code->nested != 0);
    const size_t innermost = code->nested - 1;
    const uint32_t began = code->nest[innermost];

    // A loop ends after its condition.
    assert(card_code_at(code, began)->kind == CARD_CODE_IF || code->tested[innermost]);
    code->nested--;
    card_code_add(code, CARD_CODE_END, CARD_BOOL, &began, 1);
}

// One entry is described at a time, in memory that is too much for a
// stack: whoever has a program describe one has taken it and gives it
// back. What keeps two threads apart there is made when the memory is
// first taken. Where no library is opened no card has an entry described,
// and one thread at a time may.
static struct card_code card_code_described;

#if defined(CARD_LIBRARIES)
static mtx_t card_code_taken;
static once_flag card_code_lockable = ONCE_FLAG_INIT;

static void card_code_lock(void)
{
    const int made = mtx_init(&card_code_taken, mtx_plain);

    assert(made == thrd_success);
}
#endif

const struct card_code *card_code_take(const struct card_program *program, const char *entry,
                                       size_t threads)
{
    struct card_code *const code = &card_code_described;

    assert(program->build != nullptr && threads >= 1 && threads <= CARD_THREADS);
#if defined(CARD_LIBRARIES)
    call_once(&card_code_lockable, card_code_lock);
    const int taken = mtx_lock(&card_code_taken);

    assert(taken == thrd_success);
#endif
    code->count = 0;
    code->entry = entry;
    code->threads = threads;
    code->parameters = 0;
    code->shared = 0;
    code->tables_count = 0;
    code->nested = 0;
    program->build(code, entry, threads);
    // Every loop and every condition has ended.
    assert(code->nested == 0);
    return code;
}

void card_code_give(void)
{
#if defined(CARD_LIBRARIES)
    const int given = mtx_unlock(&card_code_taken);

    assert(given == thrd_success);
#endif
}
