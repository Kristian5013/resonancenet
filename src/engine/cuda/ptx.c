// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/cuda/ptx.h"

#include <assert.h>
#include <stdarg.h>
#include <string.h>

// The steps of a description are gone through three times: for the words
// that a block shares and for the tables, which a text declares before
// its entry; for the numbers that the entry declares, which are moved into
// their registers where it begins; and then for what each of the other
// steps is in PTX.
// The driver's compiler makes of the registers what it would of any
// others: it keeps those that are needed.

// A text while it is written, and the description that it is written
// from.
struct card_ptx {
    char *bytes;
    size_t count;
    const struct card_code *code;
};

// Adds bytes to the text, which keeps room for the zero at its end.
static void card_ptx_bytes(struct card_ptx *ptx, const char *bytes, size_t count)
{
    assert(count < CARD_PTX_BYTES - ptx->count);
    memcpy(ptx->bytes + ptx->count, bytes, count);
    ptx->count += count;
}

// A word in decimal.
static void card_ptx_decimal(struct card_ptx *ptx, uint32_t number)
{
    char digits[10];
    size_t count = 0;

    do {
        digits[sizeof digits - ++count] = (char)('0' + number % 10);
        number /= 10;
    } while (number != 0);
    card_ptx_bytes(ptx, digits + sizeof digits - count, count);
}

// The type of what the description knows by a number: of a value, of a
// number that the entry declares, or of a variable.
static enum card_type card_ptx_type(const struct card_ptx *ptx, uint32_t number)
{
    return (enum card_type)ptx->code->steps[number - 1].type;
}

// Writes text in which a mark stands for something to put in: $r for the
// register of what the description knows by a number, $n for a word in
// decimal, $x for a wide number in hexadecimal, $b for the bits of a type
// of numbers, 32 or 64, and $s for a text.
static void card_ptx_write(struct card_ptx *ptx, const char *format, ...)
{
    va_list arguments;

    va_start(arguments, format);
    for (const char *at = format; *at != 0; at++) {
        if (*at != '$') {
            card_ptx_bytes(ptx, at, 1);
            continue;
        }
        at++;
        if (*at == 'r') {
            // The two letters of each type, in the order of the types.
            static const char names[] = "%p%w%d";
            const uint32_t number = va_arg(arguments, uint32_t);

            static_assert(CARD_BOOL == 0 && CARD_WORD == 1 && CARD_WIDE == 2);
            card_ptx_bytes(ptx, &names[2 * card_ptx_type(ptx, number)], 2);
            card_ptx_decimal(ptx, number);
        } else if (*at == 'n') {
            card_ptx_decimal(ptx, va_arg(arguments, uint32_t));
        } else if (*at == 'x') {
            static const char digits[] = "0123456789abcdef";
            const uint64_t number = va_arg(arguments, uint64_t);
            int shift = 60;

            // From the highest digit that is not zero on.
            while (shift != 0 && number >> shift == 0) {
                shift -= 4;
            }
            card_ptx_bytes(ptx, "0x", 2);
            for (; shift >= 0; shift -= 4) {
                card_ptx_bytes(ptx, &digits[number >> shift & 15], 1);
            }
        } else if (*at == 'b') {
            card_ptx_bytes(ptx, va_arg(arguments, enum card_type) == CARD_WIDE ? "64" : "32", 2);
        } else {
            const char *const text = va_arg(arguments, const char *);

            assert(*at == 's');
            card_ptx_bytes(ptx, text, strlen(text));
        }
    }
    va_end(arguments);
}

// Leaves in %db how many bytes an index is from where it counts from:
// the index, without a sign, times the bytes of a number, which are two
// to the power of `shift`.
static void card_ptx_from(struct card_ptx *ptx, uint32_t index, uint32_t shift)
{
    if (card_ptx_type(ptx, index) == CARD_WIDE) {
        card_ptx_write(ptx, "shl.b64 %db, $r, $n;\n", index, shift);
    } else {
        card_ptx_write(ptx, "mul.wide.u32 %db, $r, $n;\n", index, UINT32_C(1) << shift);
    }
}

// Leaves in %da the address of a number in the memory of the card, by
// what a step takes: the address that it counts from, and its index.
static void card_ptx_memory(struct card_ptx *ptx, const struct card_code_step *step)
{
    card_ptx_from(ptx, step->values[1], step->type == CARD_WIDE ? 3 : 2);
    card_ptx_write(ptx, "add.s64 %da, $r, %db;\n", step->values[0]);
}

// The same of a word that the block shares: the words, and the index.
static void card_ptx_shared(struct card_ptx *ptx, const struct card_code_step *step)
{
    card_ptx_from(ptx, step->values[1], 2);
    card_ptx_write(ptx, "mov.u64 %da, s$n;\nadd.s64 %da, %da, %db;\n", step->values[0]);
}

// And of a word of a table: the table, and the index.
static void card_ptx_table(struct card_ptx *ptx, const struct card_code_step *step)
{
    card_ptx_from(ptx, step->values[1], 2);
    card_ptx_write(ptx, "mov.u64 %da, t$n;\nadd.s64 %da, %da, %db;\n", step->values[0]);
}

// An operation: the instruction of PTX by its name, with the type that it
// works on. `made` is the number of its result.
static void card_ptx_do(struct card_ptx *ptx, const struct card_code_step *step, uint32_t made)
{
    const enum card_type type = (enum card_type)step->type;
    const uint32_t *const values = step->values;
    // The type of what the operation takes first.
    const enum card_type of = card_ptx_type(ptx, values[0]);
    const char *name;

    switch (step->op) {
    case CARD_OP_U_CONVERT:
    case CARD_OP_S_CONVERT:
        name = step->op == CARD_OP_U_CONVERT ? "u" : "s";
        card_ptx_write(ptx, "cvt.$s$b.$s$b $r, $r;\n", name, type, name, of, made, values[0]);
        return;
    case CARD_OP_LOGICAL_NOT:
        card_ptx_write(ptx, "not.pred $r, $r;\n", made, values[0]);
        return;
    case CARD_OP_SELECT:
        if (type == CARD_BOOL) {
            // PTX selects numbers only. Of two that are true or false:
            // the first where the condition holds, or the second where it
            // does not.
            card_ptx_write(ptx,
                           "and.pred %pt, $r, $r;\nnot.pred %pu, $r;\nand.pred %pu, %pu, $r;\n"
                           "or.pred $r, %pt, %pu;\n",
                           values[0], values[1], values[0], values[2], made);
        } else {
            card_ptx_write(ptx, "selp.b$b $r, $r, $r, $r;\n", type, made, values[1], values[2],
                           values[0]);
        }
        return;
    case CARD_OP_SHIFT_RIGHT_LOGICAL:
    case CARD_OP_SHIFT_RIGHT_ARITHMETIC:
    case CARD_OP_SHIFT_LEFT_LOGICAL:
        // PTX counts the bits of a shift in a word.
        name = step->op == CARD_OP_SHIFT_RIGHT_LOGICAL      ? "shr.u"
               : step->op == CARD_OP_SHIFT_RIGHT_ARITHMETIC ? "shr.s"
                                                            : "shl.b";
        if (card_ptx_type(ptx, values[1]) == CARD_WIDE) {
            card_ptx_write(ptx, "cvt.u32.u64 %wt, $r;\n$s$b $r, $r, %wt;\n", values[1], name,
                           type, made, values[0]);
        } else {
            card_ptx_write(ptx, "$s$b $r, $r, $r;\n", name, type, made, values[0], values[1]);
        }
        return;
    case CARD_OP_I_EQUAL:
    case CARD_OP_I_NOT_EQUAL:
        name = step->op == CARD_OP_I_EQUAL ? "eq.u" : "ne.u";
        card_ptx_write(ptx, "setp.$s$b $r, $r, $r;\n", name, of, made, values[0], values[1]);
        return;
    case CARD_OP_U_GREATER_THAN:
    case CARD_OP_S_GREATER_THAN:
        name = step->op == CARD_OP_U_GREATER_THAN ? "gt.u" : "gt.s";
        card_ptx_write(ptx, "setp.$s$b $r, $r, $r;\n", name, of, made, values[0], values[1]);
        return;
    case CARD_OP_U_LESS_THAN:
    case CARD_OP_S_LESS_THAN:
        name = step->op == CARD_OP_U_LESS_THAN ? "lt.u" : "lt.s";
        card_ptx_write(ptx, "setp.$s$b $r, $r, $r;\n", name, of, made, values[0], values[1]);
        return;
    case CARD_OP_LOGICAL_NOT_EQUAL:
    case CARD_OP_LOGICAL_OR:
    case CARD_OP_LOGICAL_AND:
        name = step->op == CARD_OP_LOGICAL_NOT_EQUAL ? "xor"
               : step->op == CARD_OP_LOGICAL_OR      ? "or"
                                                     : "and";
        card_ptx_write(ptx, "$s.pred $r, $r, $r;\n", name, made, values[0], values[1]);
        return;
    case CARD_OP_I_ADD:
        name = "add.s";
        break;
    case CARD_OP_I_SUB:
        name = "sub.s";
        break;
    case CARD_OP_I_MUL:
        name = "mul.lo.s";
        break;
    case CARD_OP_U_DIV:
        name = "div.u";
        break;
    case CARD_OP_U_MOD:
        name = "rem.u";
        break;
    case CARD_OP_BITWISE_OR:
        name = "or.b";
        break;
    case CARD_OP_BITWISE_XOR:
        name = "xor.b";
        break;
    default:
        name = "and.b";
        break;
    }
    card_ptx_write(ptx, "$s$b $r, $r, $r;\n", name, type, made, values[0], values[1]);
}

// What a step of the function is in PTX. `made` is the number of what it
// makes.
static void card_ptx_step(struct card_ptx *ptx, const struct card_code_step *step, uint32_t made)
{
    const enum card_type type = (enum card_type)step->type;
    const uint32_t *const values = step->values;

    switch (step->kind) {
    case CARD_CODE_DO:
        card_ptx_do(ptx, step, made);
        break;
    case CARD_CODE_DOT:
        card_ptx_write(ptx, "mov.b32 %wt, 0;\ndp4a.s32.s32 $r, $r, $r, %wt;\n", made, values[0],
                       values[1]);
        break;
    case CARD_CODE_TOP:
        // The place of the highest bit that is set: 31 less the zeros
        // above it, and for a word of zeros 31 less 32.
        card_ptx_write(ptx, "clz.b32 %wt, $r;\nmov.b32 %wu, 31;\nsub.s32 $r, %wu, %wt;\n",
                       values[0], made);
        break;
    case CARD_CODE_PARAMETER:
        card_ptx_write(ptx, "ld.param.u64 $r, [p$n];\n", made, values[0]);
        break;
    case CARD_CODE_THREAD:
        card_ptx_write(ptx, "mov.u32 $r, %tid.x;\n", made);
        break;
    case CARD_CODE_BLOCK:
        // The blocks of a run are in one row.
        card_ptx_write(ptx, "mov.u32 $r, %ctaid.x;\n", made);
        break;
    case CARD_CODE_GET:
    case CARD_CODE_SET: {
        // A variable is read into the register of a value, and set from
        // one.
        const uint32_t to = step->kind == CARD_CODE_GET ? made : values[0];
        const uint32_t from = step->kind == CARD_CODE_GET ? values[0] : values[1];

        if (type == CARD_BOOL) {
            card_ptx_write(ptx, "mov.pred $r, $r;\n", to, from);
        } else {
            card_ptx_write(ptx, "mov.b$b $r, $r;\n", type, to, from);
        }
        break;
    }
    case CARD_CODE_LOAD:
        card_ptx_memory(ptx, step);
        card_ptx_write(ptx, "ld.global.u$b $r, [%da];\n", type, made);
        break;
    case CARD_CODE_STORE:
        card_ptx_memory(ptx, step);
        card_ptx_write(ptx, "st.global.u$b [%da], $r;\n", type, values[2]);
        break;
    case CARD_CODE_SHARED_LOAD:
        card_ptx_shared(ptx, step);
        card_ptx_write(ptx, "ld.shared.u32 $r, [%da];\n", made);
        break;
    case CARD_CODE_SHARED_STORE:
        card_ptx_shared(ptx, step);
        card_ptx_write(ptx, "st.shared.u32 [%da], $r;\n", values[2]);
        break;
    case CARD_CODE_TABLE_LOAD:
        card_ptx_table(ptx, step);
        card_ptx_write(ptx, "ld.global.u32 $r, [%da];\n", made);
        break;
    case CARD_CODE_BARRIER:
        card_ptx_write(ptx, "bar.sync 0;\n");
        break;
    case CARD_CODE_LOOP:
        // A loop and a condition have two places in the text, named by
        // the number of the step that begins them: L where a loop goes
        // round, and E where either ends.
        card_ptx_write(ptx, "L$n:\n", made);
        break;
    case CARD_CODE_WHILE:
        card_ptx_write(ptx, "@!$r bra E$n;\n", values[0], values[1]);
        break;
    case CARD_CODE_IF:
        card_ptx_write(ptx, "@!$r bra E$n;\n", values[0], made);
        break;
    case CARD_CODE_END:
        if (ptx->code->steps[values[0] - 1].kind == CARD_CODE_LOOP) {
            card_ptx_write(ptx, "bra L$n;\n", values[0]);
        }
        card_ptx_write(ptx, "E$n:\n", values[0]);
        break;
    default:
        // A number, a variable, shared words and a table are nothing where
        // they stand among the steps.
        break;
    }
}

size_t card_ptx(char *text, const struct card_code *code)
{
    struct card_ptx ptx = {.bytes = text, .code = code};
    const uint32_t count = (uint32_t)code->count;

    card_ptx_write(&ptx, ".version 8.8\n.target sm_120a\n.address_size 64\n");
    for (uint32_t at = 0; at < count; at++) {
        const struct card_code_step *const step = &code->steps[at];

        if (step->kind == CARD_CODE_SHARED) {
            card_ptx_write(&ptx, ".shared .align 4 .b32 s$n[$n];\n", at + 1, step->values[0]);
        } else if (step->kind == CARD_CODE_TABLE) {
            card_ptx_write(&ptx, ".global .align 4 .b32 t$n[$n] = {", at + 1, step->values[1]);
            for (uint32_t i = 0; i < step->values[1]; i++) {
                card_ptx_write(&ptx, "$s$x", i == 0 ? "" : ", ",
                               (uint64_t)code->tables[step->values[0] + i]);
            }
            card_ptx_write(&ptx, "};\n");
        }
    }
    card_ptx_write(&ptx, ".visible .entry $s(", code->entry);
    for (uint32_t i = 0; i < code->parameters; i++) {
        card_ptx_write(&ptx, "$s.param .u64 p$n", i == 0 ? "" : ", ", i);
    }
    // A register of each kind for every number of the description, and
    // those that the instructions of a step share.
    card_ptx_write(&ptx,
                   ")\n{\n.reg .pred %p<$n>;\n.reg .b32 %w<$n>;\n.reg .b64 %d<$n>;\n"
                   ".reg .pred %pt, %pu;\n.reg .b32 %wt, %wu;\n.reg .b64 %da, %db;\n",
                   count + 1, count + 1, count + 1);
    for (uint32_t at = 0; at < count; at++) {
        const struct card_code_step *const step = &code->steps[at];

        if (step->kind == CARD_CODE_NUMBER) {
            card_ptx_write(&ptx, "mov.b$b $r, $x;\n", (enum card_type)step->type, at + 1,
                           (uint64_t)step->values[1] << 32 | step->values[0]);
        }
    }
    for (uint32_t at = 0; at < count; at++) {
        card_ptx_step(&ptx, &code->steps[at], at + 1);
    }
    card_ptx_write(&ptx, "ret;\n}\n");
    text[ptx.count] = 0;
    return ptx.count;
}
