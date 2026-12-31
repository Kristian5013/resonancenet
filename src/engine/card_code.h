// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CARD_CODE_H
#define CARD_CODE_H

#include "engine/card.h"

#include <stddef.h>
#include <stdint.h>

// An entry of a program for the cards, as its program describes it.
//
// A program that needs nothing of a card but its integers is written once,
// for every kind of card. Its function is given an entry and calls the
// functions below, each of which adds to the entry what it is named for,
// in the order of the calls. That is a description of what a thread
// computes, in the language of no card. Each kind of card has code of its
// own that writes the description out in its language (cuda/ptx.h,
// vulkan/spirv.h), and neither of the two reads what the other wrote.
//
// What an entry computes with are values: every function that computes one
// returns a number for it, by which the later ones take it. A value is
// there for what comes after it in the same part of the entry: one that
// was computed within a loop or under a condition is not known after it,
// and what is to last is kept in a variable. A number that the entry
// declares is known everywhere.
//
// A thread of the entry reads and writes the memory of the card at the
// addresses that it was given as parameters, and words that the threads of
// its block share. A word that one thread wrote is there for another when
// both have passed card_code_barrier() since. It reads tables of words that
// the entry declares, as well.
//
// What a function is given is looked at where the entry is described, on
// whatever machine that is: a value of another type than the function
// takes, one that is not known where it is asked for, and an entry that
// has more of anything than an entry may have end in an assertion. So an
// entry that was described is one that every kind of card has code for.
//
// C leaves open in which order the values that one call is given are
// computed. An entry is the same description whatever compiled its program
// only where that order makes no difference: where a call is given one
// value at most that a function below computes on the spot.

enum : size_t {
    // The steps of an entry: every call of a function below is one, but
    // for a number that the entry has declared before.
    CARD_CODE_STEPS = 8192,
    // The loops and conditions that are open at a time.
    CARD_CODE_NEST = 8,
    // The bytes that the threads of a block share.
    CARD_SHARED = 16384,
    // The words of the tables of an entry.
    CARD_TABLES = 1024,
};

// What a value is: true or false, or a number of 32 or of 64 bits. Whether
// a number has a sign is up to the operation that takes it.
enum card_type : unsigned { CARD_BOOL, CARD_WORD, CARD_WIDE };

// The operations. `type` is what the result of one is.
enum card_op : unsigned {
    // A number made wider or narrower, to the other width: without a sign,
    // and with one.
    CARD_OP_U_CONVERT,
    CARD_OP_S_CONVERT,
    // Of two numbers of one width, which is that of the result. The
    // quotient and the remainder are of numbers without a sign, the second
    // of which is not zero.
    CARD_OP_I_ADD,
    CARD_OP_I_SUB,
    CARD_OP_I_MUL,
    CARD_OP_U_DIV,
    CARD_OP_U_MOD,
    CARD_OP_BITWISE_OR,
    CARD_OP_BITWISE_XOR,
    CARD_OP_BITWISE_AND,
    // A number shifted by fewer bits than it has, which a number of either
    // width says: to the right with zeros coming in, or with copies of the
    // highest bit, and to the left.
    CARD_OP_SHIFT_RIGHT_LOGICAL,
    CARD_OP_SHIFT_RIGHT_ARITHMETIC,
    CARD_OP_SHIFT_LEFT_LOGICAL,
    // Whether two numbers of one width are equal, or are not, and whether
    // the first of them is the greater, or the less: without a sign, and
    // with one. The result is true or false.
    CARD_OP_I_EQUAL,
    CARD_OP_I_NOT_EQUAL,
    CARD_OP_U_GREATER_THAN,
    CARD_OP_S_GREATER_THAN,
    CARD_OP_U_LESS_THAN,
    CARD_OP_S_LESS_THAN,
    // Of values that are true or false: whether just one of two is true,
    // whether either is, whether both are, and whether one is not.
    CARD_OP_LOGICAL_NOT_EQUAL,
    CARD_OP_LOGICAL_OR,
    CARD_OP_LOGICAL_AND,
    CARD_OP_LOGICAL_NOT,
    // Of two values of one type, the first where a third value, which
    // comes before them and is true or false, is true, and the second
    // where it is not.
    CARD_OP_SELECT,
    CARD_OPS,
};

// An entry while it is described.
struct card_code;

// The value of a number, which is a word or a wide number.
uint32_t card_code_number(struct card_code *code, enum card_type type, uint64_t value);

// The result of an operation on the values that it takes, `count` of them.
uint32_t card_code_do(struct card_code *code, enum card_op op, enum card_type type,
                      const uint32_t *values, size_t count);

// The same on one value, on two and on three, each given by itself.
static inline uint32_t card_code_one(struct card_code *code, enum card_op op,
                                     enum card_type type, uint32_t a)
{
    return card_code_do(code, op, type, &a, 1);
}

static inline uint32_t card_code_two(struct card_code *code, enum card_op op,
                                     enum card_type type, uint32_t a, uint32_t b)
{
    const uint32_t values[2] = {a, b};

    return card_code_do(code, op, type, values, 2);
}

static inline uint32_t card_code_three(struct card_code *code, enum card_op op,
                                       enum card_type type, uint32_t a, uint32_t b, uint32_t c)
{
    const uint32_t values[3] = {a, b, c};

    return card_code_do(code, op, type, values, 3);
}

// The sum of the four products of the bytes of two words, each byte a
// number with a sign: a word.
uint32_t card_code_dot(struct card_code *code, uint32_t a, uint32_t b);

// The place of the highest bit of a word that is set, from zero for the
// lowest. Of a word of zeros it is the word of ones.
uint32_t card_code_top(struct card_code *code, uint32_t word);

// Parameter `index` of the entry, a wide number. An entry has as many
// parameters as the highest that it reads, and one more.
uint32_t card_code_parameter(struct card_code *code, size_t index);

// The number of the thread in its block, and of its block in the run:
// words.
uint32_t card_code_thread(struct card_code *code);
uint32_t card_code_block(struct card_code *code);

// A variable of the thread, and what it holds, which is of its type. It
// holds nothing before it is set.
uint32_t card_code_variable(struct card_code *code, enum card_type type);
uint32_t card_code_get(struct card_code *code, enum card_type type, uint32_t variable);
void card_code_set(struct card_code *code, uint32_t variable, uint32_t value);

// A number in the memory of the card, a word or a wide number: the one of
// the given type that is `index` numbers of that type after an address,
// however far that is. The address is a wide number and a multiple of the
// bytes of the type; the index is a number of either width, and a word
// counts without a sign.
uint32_t card_code_load(struct card_code *code, enum card_type type, uint32_t address,
                        uint32_t index);
void card_code_store(struct card_code *code, enum card_type type, uint32_t address,
                     uint32_t index, uint32_t value);

// Words that the threads of a block share, `words` of them, which with all
// others of the entry take CARD_SHARED bytes at most; and the word at an
// index among them, which is a number of either width below `words`. They
// hold nothing before they are stored.
uint32_t card_code_shared(struct card_code *code, size_t words);
uint32_t card_code_shared_load(struct card_code *code, uint32_t shared, uint32_t index);
void card_code_shared_store(struct card_code *code, uint32_t shared, uint32_t index,
                            uint32_t value);

// A table: `count` words that the entry declares, which with all others of
// its tables are CARD_TABLES at most, and the word at an index among them,
// a number of either width below `count`. The words are copied where the
// table is declared, and stay what they are.
uint32_t card_code_table(struct card_code *code, const uint32_t *words, size_t count);
uint32_t card_code_table_load(struct card_code *code, uint32_t table, uint32_t index);

// Where every thread of a block waits for the others. Every thread of a
// block comes to it, and as many times as the others.
void card_code_barrier(struct card_code *code);

// A loop: after card_code_loop() comes what computes its condition, a
// value that is true or false, then card_code_while() with that value,
// what the loop repeats while it is true, and card_code_end().
void card_code_loop(struct card_code *code);
void card_code_while(struct card_code *code, uint32_t condition);

// What runs only where a condition is true: from card_code_if() to
// card_code_end().
void card_code_if(struct card_code *code, uint32_t condition);

// Ends the loop or the condition that was begun last and has not ended.
void card_code_end(struct card_code *code);

#endif
