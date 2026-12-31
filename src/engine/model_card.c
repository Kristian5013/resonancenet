// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/model_card.h"

#include "engine/card_code.h"
#include "engine/float32_card.h"

#include <assert.h>
#include <string.h>

// The functions of model_card.h. They compute nothing themselves: each
// starts, one after another, the programs of float32_card.h and of
// nvfp4_card.h that are the steps of model.c, on arrays that it lays out
// in the memory of the card. What model.c does for one head of one
// sequence at a time is done here for all heads of all sequences by one
// program each: a start costs a card more than a head does.

// What the model has for the cards itself: two entries that move floats
// and compute nothing, described by the functions of card_code.h.

enum : size_t {
    // The threads of a block of these entries. Every card has blocks of so
    // many.
    MODEL_CARD_THREADS = 128,
};

static uint32_t model_card_code_wide(struct card_code *code, uint64_t value)
{
    return card_code_number(code, CARD_WIDE, value);
}

static uint32_t model_card_code_word(struct card_code *code, uint32_t value)
{
    return card_code_number(code, CARD_WORD, value);
}

// The number of the thread among all threads of the run, a wide number: a
// thread has the float of that number. The floats of a model are whole
// blocks of threads, so every thread has one.
static uint32_t model_card_code_float(struct card_code *code)
{
    const uint32_t block = card_code_one(code, CARD_OP_U_CONVERT, CARD_WIDE,
                                         card_code_block(code));
    const uint32_t before = card_code_two(code, CARD_OP_I_MUL, CARD_WIDE, block,
                                          model_card_code_wide(code, MODEL_CARD_THREADS));
    const uint32_t thread = card_code_one(code, CARD_OP_U_CONVERT, CARD_WIDE,
                                          card_code_thread(code));

    return card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, before, thread);
}

// The numbers of the heads, out of the vectors of the places or back into
// them. The parameters: the floats that are written and those that are
// read, the context, the heads of a vector, and which way it goes. Among
// the vectors, float j of head h of place i of sequence s follows the
// heads of the place before it; as the heads lie by themselves, the
// places of a head follow each other, 64 floats each, head after head and
// sequence after sequence.
static void model_card_code_heads(struct card_code *code)
{
    const uint32_t out = card_code_parameter(code, 0);
    const uint32_t in = card_code_parameter(code, 1);
    const uint32_t context = card_code_one(code, CARD_OP_U_CONVERT, CARD_WORD,
                                           card_code_parameter(code, 2));
    const uint32_t heads = card_code_one(code, CARD_OP_U_CONVERT, CARD_WORD,
                                         card_code_parameter(code, 3));
    const uint32_t other = card_code_parameter(code, 4);
    const uint32_t into = card_code_two(code, CARD_OP_I_NOT_EQUAL, CARD_BOOL, other,
                                        model_card_code_wide(code, 0));
    const uint32_t number = model_card_code_float(code);
    const uint32_t six = model_card_code_word(code, 6);
    // The number of a head of a place is a word: the limits of a shape and
    // of a run leave no more of them (model.h).
    const uint32_t sixty = card_code_one(
        code, CARD_OP_U_CONVERT, CARD_WORD,
        card_code_two(code, CARD_OP_SHIFT_RIGHT_LOGICAL, CARD_WIDE, number, six));
    const uint32_t low = card_code_one(code, CARD_OP_U_CONVERT, CARD_WORD, number);
    const uint32_t within = card_code_two(code, CARD_OP_BITWISE_AND, CARD_WORD, low,
                                          model_card_code_word(code, MODEL_HEAD - 1));
    const uint32_t head = card_code_two(code, CARD_OP_U_MOD, CARD_WORD, sixty, heads);
    const uint32_t place = card_code_two(code, CARD_OP_U_DIV, CARD_WORD, sixty, heads);
    const uint32_t sequence = card_code_two(code, CARD_OP_U_DIV, CARD_WORD, place, context);
    const uint32_t at = card_code_two(code, CARD_OP_U_MOD, CARD_WORD, place, context);
    const uint32_t of_sequence = card_code_two(code, CARD_OP_I_MUL, CARD_WORD, sequence, heads);
    const uint32_t matrix = card_code_two(code, CARD_OP_I_ADD, CARD_WORD, of_sequence, head);
    const uint32_t of_matrix = card_code_two(code, CARD_OP_I_MUL, CARD_WORD, matrix, context);
    const uint32_t row = card_code_one(
        code, CARD_OP_U_CONVERT, CARD_WIDE,
        card_code_two(code, CARD_OP_I_ADD, CARD_WORD, of_matrix, at));
    const uint32_t before = card_code_two(code, CARD_OP_SHIFT_LEFT_LOGICAL, CARD_WIDE, row, six);
    const uint32_t apart = card_code_two(code, CARD_OP_I_ADD, CARD_WIDE, before,
                                         card_code_one(code, CARD_OP_U_CONVERT, CARD_WIDE, within));
    const uint32_t from = card_code_three(code, CARD_OP_SELECT, CARD_WIDE, into, apart, number);
    const uint32_t to = card_code_three(code, CARD_OP_SELECT, CARD_WIDE, into, number, apart);

    card_code_store(code, CARD_WORD, out, to, card_code_load(code, CARD_WORD, in, from));
}

// Each float with the other sign, where it lies: the bit of the sign
// turned over, of a zero as well.
static void model_card_code_minus(struct card_code *code)
{
    const uint32_t floats = card_code_parameter(code, 0);
    const uint32_t number = model_card_code_float(code);
    const uint32_t bits = card_code_load(code, CARD_WORD, floats, number);

    card_code_store(code, CARD_WORD, floats, number,
                    card_code_two(code, CARD_OP_BITWISE_XOR, CARD_WORD, bits,
                                  model_card_code_word(code, 0x80000000)));
}

static void model_card_build(struct card_code *code, const char *entry, size_t threads)
{
    assert(threads == MODEL_CARD_THREADS);
    if (strcmp(entry, "model_heads") == 0) {
        model_card_code_heads(code);
    } else {
        assert(strcmp(entry, "model_minus") == 0);
        model_card_code_minus(code);
    }
}

static const struct card_program model_card_program = {.build = model_card_build};

// Starts an entry that has a thread for each of so many floats: whole
// blocks of them, since every size of a model is a multiple of 64.
static bool model_card_start(struct card *card, const char *entry, size_t floats,
                             const uint64_t *values, size_t parameters)
{
    assert(floats % MODEL_CARD_THREADS == 0);
    return card_run(card, &model_card_program, entry, floats / MODEL_CARD_THREADS,
                    MODEL_CARD_THREADS, values, parameters);
}

// The floats of the heads out of n vectors of `width`, or with `into` back
// into them.
static bool model_card_heads(struct card *card, struct card_memory out, struct card_memory in,
                             const struct model_shape *shape, size_t sequences, size_t context,
                             bool into)
{
    const uint64_t given[] = {out.address, in.address, context, shape->width / MODEL_HEAD,
                              into ? 1 : 0};

    return model_card_start(card, "model_heads", sequences * context * shape->width, given, 5);
}

static bool model_card_minus(struct card *card, struct card_memory floats, size_t count)
{
    const uint64_t given[] = {floats.address};

    return model_card_start(card, "model_minus", count, given, 1);
}

// Memory of a card that is given out piece by piece, each piece at a
// multiple of 64 bytes. Where it only counts, the pieces are of no bytes.
struct model_card_taken {
    struct card_memory memory;
    size_t taken;
    bool counted;
};

static struct card_memory model_card_take(struct model_card_taken *from, size_t bytes)
{
    struct card_memory piece = {0};

    if (!from->counted) {
        piece = card_part(from->memory, from->taken, bytes);
    }
    from->taken += (bytes + 63) / 64 * 64;
    return piece;
}

static struct card_memory model_card_take_floats(struct model_card_taken *from, size_t count)
{
    return model_card_take(from, count * sizeof(float));
}

// The matrices of the terms of a place: `count` of them for each term, of
// `rows` vectors of `length`, with their exponents.
static void model_card_take_terms(struct model_card_taken *from, struct nvfp4_card_matrices *terms,
                                  size_t terms_count, size_t count, size_t rows, size_t length)
{
    for (size_t term = 0; term < terms_count; term++) {
        terms[term].count = count;
        terms[term].rows = rows;
        terms[term].length = length;
        terms[term].memory = model_card_take(from, count * nvfp4_card_bytes(rows, length));
        terms[term].exponents = model_card_take(from, count * sizeof(int32_t));
    }
}

// Matrices that are to hold others of several sizes, in so many bytes, up
// to `most` of them at a time: the sizes are set where they are used.
static void model_card_take_room(struct model_card_taken *from, struct nvfp4_card_matrices *terms,
                                 size_t terms_count, size_t bytes, size_t most)
{
    for (size_t term = 0; term < terms_count; term++) {
        terms[term].memory = model_card_take(from, bytes);
        terms[term].exponents = model_card_take(from, most * sizeof(int32_t));
    }
}

static void model_card_sizes(struct nvfp4_card_matrices *terms, size_t terms_count, size_t count,
                             size_t rows, size_t length)
{
    for (size_t term = 0; term < terms_count; term++) {
        terms[term].count = count;
        terms[term].rows = rows;
        terms[term].length = length;
    }
}

static size_t model_card_larger(size_t a, size_t b)
{
    return a > b ? a : b;
}

// What a run works in, as struct model_space of model.c has it, in the
// memory of a card: the arrays of one head of one sequence are those of
// all heads of all sequences here, the heads of a sequence one after
// another.
struct model_card_space {
    struct card_memory given;
    struct card_memory queries;
    struct card_memory keys;
    struct card_memory values;
    struct card_memory reading;
    struct card_memory between;
    struct card_memory given_again;
    struct card_memory scales;
    struct card_memory scales_again;
    struct card_memory added;
    struct card_memory hidden;
    struct card_memory squares;
    struct card_memory head_queries;
    struct card_memory head_keys;
    struct card_memory head_values;
    struct card_memory head_reading;
    struct card_memory scores;
    struct card_memory spare;
    // The tokens, a number of 32 bits for each place, and what
    // nvfp4_card_exponents() works in.
    struct card_memory tokens;
    struct card_memory work;
    struct nvfp4_card_matrices given_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices queries_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices keys_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices shares_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices values_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices across_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices reading_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices given_again_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices squares_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices given_last_terms[MODEL_TERMS_MAX];

    // The way back.
    struct card_memory back;
    struct card_memory back_between;
    struct card_memory back_part;
    struct card_memory back_queries;
    struct card_memory back_keys;
    struct card_memory back_values;
    struct card_memory back_given;
    struct card_memory back_hidden;
    struct card_memory head_back;
    struct card_memory head_back_queries;
    struct card_memory head_back_keys;
    struct card_memory head_back_values;
    struct card_memory back_shares;
    // The targets, the places in the order of their tokens, and where
    // those of each token begin: numbers of 32 bits.
    struct card_memory targets;
    struct card_memory order;
    struct card_memory starts;
    struct nvfp4_card_matrices back_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices back_turned_terms[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices matrix_turned[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices given_turned[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices queries_turned[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices keys_turned[MODEL_TERMS_MAX];
    struct nvfp4_card_matrices shares_turned[MODEL_TERMS_MAX];
};

// Whether a number of sequences and a context are such as are computed at
// a time: those of model.c.
static bool model_card_run_valid(size_t sequences, size_t context)
{
    return sequences >= 1 && context != 0 && context % MODEL_HEAD == 0 &&
           sequences <= MODEL_PLACES_MAX / context;
}

// Lays the arrays of a run out in memory of a card, and returns the bytes
// that they take: those of the way forward, and with `back` those of the
// way back behind them. With `counted` it only counts them.
static size_t model_card_lay_space(struct model_card_space *space, const struct model_shape *shape,
                                   size_t sequences, size_t context, struct card_memory memory,
                                   bool counted, bool back)
{
    struct model_card_taken from = {.memory = memory, .counted = counted};
    const uint8_t *const terms = shape->terms;
    const size_t places = sequences * context;
    const size_t width = shape->width;
    const size_t all = sequences * (width / MODEL_HEAD);
    const size_t wide = places * width;
    const size_t hidden = places * shape->hidden;
    const size_t square = all * context * context;
    const size_t scores = places * shape->tokens;
    const size_t most_vectors = model_card_larger(model_card_larger(width, shape->hidden),
                                                  shape->tokens);
    size_t spare = 0;
    size_t most = 1;

    space->given = model_card_take_floats(&from, wide);
    space->queries = model_card_take_floats(&from, wide);
    space->keys = model_card_take_floats(&from, wide);
    space->values = model_card_take_floats(&from, wide);
    space->reading = model_card_take_floats(&from, wide);
    space->between = model_card_take_floats(&from, wide);
    space->given_again = model_card_take_floats(&from, wide);
    space->scales = model_card_take_floats(&from, places);
    space->scales_again = model_card_take_floats(&from, places);
    space->added = model_card_take_floats(&from, wide);
    space->hidden = model_card_take_floats(&from, hidden);
    space->squares = model_card_take_floats(&from, hidden);
    space->head_queries = model_card_take_floats(&from, wide);
    space->head_keys = model_card_take_floats(&from, wide);
    space->head_values = model_card_take_floats(&from, wide);
    space->head_reading = model_card_take_floats(&from, wide);
    space->scores = model_card_take_floats(&from, square);

    // The spare floats, as model.c counts them: for a second term, and for
    // a product of more terms than one, each of the largest that asks.
    if (terms[MODEL_EMBEDDING] > 1 || terms[MODEL_GIVEN] > 1 || terms[MODEL_QUERY] > 1 ||
        terms[MODEL_KEY] > 1 || terms[MODEL_VALUE] > 1 || terms[MODEL_VALUES] > 1 ||
        terms[MODEL_READING] > 1 || terms[MODEL_READ] > 1 || terms[MODEL_GIVEN_AGAIN] > 1 ||
        terms[MODEL_SQUARES] > 1 || terms[MODEL_SECOND] > 1 || terms[MODEL_GIVEN_LAST] > 1) {
        spare = model_card_larger(spare, wide);
    }
    if (terms[MODEL_GIVEN_AGAIN] > 1 || terms[MODEL_FIRST] > 1 || terms[MODEL_SQUARES] > 1) {
        spare = model_card_larger(spare, hidden);
    }
    if (terms[MODEL_QUERIES] > 1 || terms[MODEL_KEYS] > 1 || terms[MODEL_SHARES] > 1) {
        spare = model_card_larger(spare, square);
    }
    if (terms[MODEL_GIVEN_LAST] > 1 || terms[MODEL_OUTPUT] > 1) {
        spare = model_card_larger(spare, scores);
    }
    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        most = model_card_larger(most, terms[kind]);
    }
    // On the way back a second term of any kind takes the largest gradient
    // and the largest matrix: no fewer floats than the way forward takes,
    // of which the vectors are no more than the scores of the heads.
    if (back && most > 1) {
        const size_t gradient = model_card_larger(hidden, model_card_larger(scores, square));

        spare = model_card_larger(gradient, width * most_vectors);
    }
    space->spare = model_card_take_floats(&from, spare);
    space->tokens = model_card_take(&from, places * sizeof(uint32_t));
    // What the exponents of the largest floats take, of those that are
    // quantized together: those of all places, and the scores of every
    // head. What the heads have of the vectors takes no more than the
    // vectors do.
    space->work = model_card_take(
        &from, model_card_larger(
                   model_card_larger(nvfp4_card_exponents_bytes(1, wide),
                                     nvfp4_card_exponents_bytes(1, hidden)),
                   model_card_larger(nvfp4_card_exponents_bytes(1, scores),
                                     nvfp4_card_exponents_bytes(all, context * context))));

    model_card_take_terms(&from, space->given_terms, terms[MODEL_GIVEN], 1, places, width);
    model_card_take_terms(&from, space->queries_terms, terms[MODEL_QUERIES], all, context,
                          MODEL_HEAD);
    model_card_take_terms(&from, space->keys_terms, terms[MODEL_KEYS], all, context, MODEL_HEAD);
    model_card_take_terms(&from, space->shares_terms, terms[MODEL_SHARES], all, context, context);
    model_card_take_terms(&from, space->values_terms, terms[MODEL_VALUES], all, context,
                          MODEL_HEAD);
    // A transpose has the exponents of its matrix.
    for (size_t term = 0; term < terms[MODEL_VALUES]; term++) {
        space->across_terms[term] = (struct nvfp4_card_matrices){
            .memory = model_card_take(&from, all * nvfp4_card_bytes(MODEL_HEAD, context)),
            .exponents = space->values_terms[term].exponents,
            .count = all,
            .rows = MODEL_HEAD,
            .length = context,
        };
    }
    model_card_take_terms(&from, space->reading_terms, terms[MODEL_READING], 1, places, width);
    model_card_take_terms(&from, space->given_again_terms, terms[MODEL_GIVEN_AGAIN], 1, places,
                          width);
    model_card_take_terms(&from, space->squares_terms, terms[MODEL_SQUARES], 1, places,
                          shape->hidden);
    model_card_take_terms(&from, space->given_last_terms, terms[MODEL_GIVEN_LAST], 1, places,
                          width);
    if (!back) {
        return from.taken;
    }

    space->back = model_card_take_floats(&from, wide);
    space->back_between = model_card_take_floats(&from, wide);
    space->back_part = model_card_take_floats(&from, wide);
    space->back_queries = model_card_take_floats(&from, wide);
    space->back_keys = model_card_take_floats(&from, wide);
    space->back_values = model_card_take_floats(&from, wide);
    space->back_given = model_card_take_floats(&from, wide);
    space->back_hidden = model_card_take_floats(&from, hidden);
    space->head_back = model_card_take_floats(&from, wide);
    space->head_back_queries = model_card_take_floats(&from, wide);
    space->head_back_keys = model_card_take_floats(&from, wide);
    space->head_back_values = model_card_take_floats(&from, wide);
    space->back_shares = model_card_take_floats(&from, square);
    space->targets = model_card_take(&from, places * sizeof(uint32_t));
    space->order = model_card_take(&from, places * sizeof(uint32_t));
    space->starts = model_card_take(&from, (shape->tokens + 1) * sizeof(uint32_t));

    // A gradient as matrices, as it is and the other way round, which take
    // the same bytes: that of a product with a matrix of the model, n
    // vectors of as many numbers as the matrix has vectors, and the scores
    // of the heads. What the heads have of the vectors takes no more than
    // the first.
    const size_t room = model_card_larger(nvfp4_card_bytes(places, most_vectors),
                                          all * nvfp4_card_bytes(context, context));

    model_card_take_room(&from, space->back_terms, terms[MODEL_GRADIENTS], room, all);
    model_card_take_room(&from, space->back_turned_terms, terms[MODEL_GRADIENTS], room, all);
    // The transposes of a matrix of the model and of what a matrix was
    // given: room for as many terms as any kind has, and for the largest.
    const size_t of_matrix = nvfp4_card_bytes(width, most_vectors);
    const size_t of_given = nvfp4_card_bytes(model_card_larger(width, shape->hidden), places);

    for (size_t term = 0; term < most; term++) {
        space->matrix_turned[term] =
            (struct nvfp4_card_matrices){.memory = model_card_take(&from, of_matrix)};
        space->given_turned[term] =
            (struct nvfp4_card_matrices){.memory = model_card_take(&from, of_given)};
    }
    for (size_t term = 0; term < terms[MODEL_QUERIES]; term++) {
        space->queries_turned[term] = (struct nvfp4_card_matrices){
            .memory = model_card_take(&from, all * nvfp4_card_bytes(MODEL_HEAD, context)),
            .exponents = space->queries_terms[term].exponents,
            .count = all,
            .rows = MODEL_HEAD,
            .length = context,
        };
    }
    for (size_t term = 0; term < terms[MODEL_KEYS]; term++) {
        space->keys_turned[term] = (struct nvfp4_card_matrices){
            .memory = model_card_take(&from, all * nvfp4_card_bytes(MODEL_HEAD, context)),
            .exponents = space->keys_terms[term].exponents,
            .count = all,
            .rows = MODEL_HEAD,
            .length = context,
        };
    }
    for (size_t term = 0; term < terms[MODEL_SHARES]; term++) {
        space->shares_turned[term] = (struct nvfp4_card_matrices){
            .memory = model_card_take(&from, all * nvfp4_card_bytes(context, context)),
            .exponents = space->shares_terms[term].exponents,
            .count = all,
            .rows = context,
            .length = context,
        };
    }
    return from.taken;
}

// The matrices of a model, one after another: each term of each matrix
// with a word for its exponent.
static void model_card_lay_matrix(struct model_card_taken *from, struct nvfp4_card_matrices *terms,
                                  size_t terms_count, size_t rows, size_t length)
{
    model_card_take_terms(from, terms, terms_count, 1, rows, length);
}

static size_t model_card_lay_model(struct model_card *model, const struct model_shape *shape,
                                   struct card_memory memory, bool counted)
{
    struct model_card_taken from = {.memory = memory, .counted = counted};
    const uint8_t *const terms = shape->terms;
    const size_t width = shape->width;
    struct model_card_block none;

    model_card_lay_matrix(&from, model->embedding, terms[MODEL_EMBEDDING], shape->tokens, width);
    model_card_lay_matrix(&from, model->output, terms[MODEL_OUTPUT], shape->tokens, width);
    for (size_t at = 0; at < shape->blocks; at++) {
        struct model_card_block *const block = counted ? &none : &model->blocks[at];

        model_card_lay_matrix(&from, block->query, terms[MODEL_QUERY], width, width);
        model_card_lay_matrix(&from, block->key, terms[MODEL_KEY], width, width);
        model_card_lay_matrix(&from, block->value, terms[MODEL_VALUE], width, width);
        model_card_lay_matrix(&from, block->read, terms[MODEL_READ], width, width);
        model_card_lay_matrix(&from, block->first, terms[MODEL_FIRST], shape->hidden, width);
        model_card_lay_matrix(&from, block->second, terms[MODEL_SECOND], width, shape->hidden);
    }
    return from.taken;
}

size_t model_card_bytes(const struct model_shape *shape)
{
    struct model_card model;

    assert(model_shape_valid(shape));
    return model_card_lay_model(&model, shape, (struct card_memory){0}, true);
}

void model_card_lay(struct model_card *model, struct card_memory memory)
{
    assert(model_shape_valid(&model->shape) && memory.address % 64 == 0);
    model_card_lay_model(model, &model->shape, memory, false);
}

static size_t model_card_lay_floats(struct model_card_floats *floats,
                                    struct model_card_block_floats *blocks,
                                    const struct model_shape *shape, struct card_memory memory,
                                    bool counted)
{
    struct model_card_taken from = {.memory = memory, .counted = counted};
    const size_t width = shape->width;
    struct model_card_block_floats none;

    floats->embedding = model_card_take_floats(&from, shape->tokens * width);
    floats->output = model_card_take_floats(&from, shape->tokens * width);
    for (size_t at = 0; at < shape->blocks; at++) {
        struct model_card_block_floats *const block = counted ? &none : &blocks[at];

        block->query = model_card_take_floats(&from, width * width);
        block->key = model_card_take_floats(&from, width * width);
        block->value = model_card_take_floats(&from, width * width);
        block->read = model_card_take_floats(&from, width * width);
        block->first = model_card_take_floats(&from, shape->hidden * width);
        block->second = model_card_take_floats(&from, width * shape->hidden);
    }
    return from.taken;
}

size_t model_card_floats_bytes(const struct model_shape *shape)
{
    struct model_card_floats floats;

    assert(model_shape_valid(shape));
    return model_card_lay_floats(&floats, nullptr, shape, (struct card_memory){0}, true);
}

void model_card_floats_lay(struct model_card_floats *floats,
                           struct model_card_block_floats *blocks,
                           const struct model_shape *shape, struct card_memory memory)
{
    assert(model_shape_valid(shape) && memory.address % 64 == 0);
    model_card_lay_floats(floats, blocks, shape, memory, false);
    floats->blocks = blocks;
}

// Writes what a first term leaves of floats: the floats less its values,
// as model_rest() of model.c does. With `turned` the floats are those of
// the matrices the other way round.
static bool model_card_rest(struct card *card, struct card_memory rest, struct card_memory values,
                            const struct nvfp4_card_matrices *first, bool turned)
{
    const size_t floats = first->count * first->rows * first->length;

    return nvfp4_card_values(card, rest, first, turned) && model_card_minus(card, rest, floats) &&
           float32_card_add(card, rest, values, rest, floats);
}

// The exponents of matrices for their floats.
static bool model_card_exponents(struct card *card, const struct model_card_space *space,
                                 const struct nvfp4_card_matrices *to, struct card_memory values)
{
    return nvfp4_card_exponents(card, to->exponents, values, to->count, to->rows * to->length,
                                space->work);
}

// Writes the terms of places for their floats: model_quantize() of
// model.c, for every matrix of the terms at once.
static bool model_card_quantize(struct card *card, const struct model_card_space *space,
                                const struct nvfp4_card_matrices *terms, size_t count,
                                struct card_memory values)
{
    if (!model_card_exponents(card, space, &terms[0], values) ||
        !nvfp4_card_quantize_transposable(card, &terms[0], values)) {
        return false;
    }
    if (count > 1) {
        return model_card_rest(card, space->spare, values, &terms[0], false) &&
               model_card_exponents(card, space, &terms[1], space->spare) &&
               nvfp4_card_quantize_transposable(card, &terms[1], space->spare);
    }
    return true;
}

// Writes the terms of gradients for their floats, as they are or the other
// way round: model_quantize_random() of model.c. Matrix m of a term is
// quantized under the number `number` + m * `step`.
static bool model_card_quantize_random(struct card *card, const struct model_card_space *space,
                                       const struct nvfp4_card_matrices *terms, size_t count,
                                       struct card_memory values, bool turned,
                                       const uint8_t key[static NVFP4_KEY_BYTES], uint64_t number,
                                       uint64_t step)
{
    if (!model_card_exponents(card, space, &terms[0], values)) {
        return false;
    }
    if (count > 1) {
        return nvfp4_card_quantize(card, &terms[0], values, turned) &&
               model_card_rest(card, space->spare, values, &terms[0], turned) &&
               model_card_exponents(card, space, &terms[1], space->spare) &&
               nvfp4_card_quantize_random(card, &terms[1], space->spare, turned, key, number,
                                          step);
    }
    return nvfp4_card_quantize_random(card, &terms[0], values, turned, key, number, step);
}

// Writes the products of two places: model_multiply() of model.c, for
// every pair of matrices of the terms at once.
static bool model_card_multiply(struct card *card, const struct model_card_space *space,
                                struct card_memory product, const struct nvfp4_card_matrices *a,
                                size_t a_count, const struct nvfp4_card_matrices *b,
                                size_t b_count)
{
    const size_t floats = a[0].count * a[0].rows * b[0].rows;

    if (!nvfp4_card_products(card, product, &a[0], &b[0])) {
        return false;
    }
    for (size_t pair = 1; pair < a_count * b_count; pair++) {
        if (!nvfp4_card_products(card, space->spare, &a[pair / b_count], &b[pair % b_count]) ||
            !float32_card_add(card, product, product, space->spare, floats)) {
            return false;
        }
    }
    return true;
}

// The transposes of the terms of a place, each with the exponents of its
// matrix: `to` has room for them.
static bool model_card_transpose(struct card *card, struct nvfp4_card_matrices *to,
                                 const struct nvfp4_card_matrices *from, size_t count)
{
    for (size_t term = 0; term < count; term++) {
        to[term].exponents = from[term].exponents;
        to[term].count = from[term].count;
        to[term].rows = from[term].length;
        to[term].length = from[term].rows;
        if (!nvfp4_card_transpose(card, &to[term], &from[term])) {
            return false;
        }
    }
    return true;
}

// A block up to what its last matrix is given: model_block_most() of
// model.c.
static bool model_card_block_most(struct card *card, struct card_memory in,
                                  const struct model_shape *shape,
                                  const struct model_card_block *block,
                                  struct model_card_space *space, size_t sequences,
                                  size_t context)
{
    const uint8_t *const terms = shape->terms;
    const size_t places = sequences * context;
    const size_t width = shape->width;
    const size_t all = sequences * (width / MODEL_HEAD);

    // The first half. Every place asks, answers and gives.
    if (!float32_card_norm(card, space->given, space->scales, in, places, width) ||
        !model_card_quantize(card, space, space->given_terms, terms[MODEL_GIVEN], space->given) ||
        !model_card_multiply(card, space, space->queries, space->given_terms, terms[MODEL_GIVEN],
                             block->query, terms[MODEL_QUERY]) ||
        !model_card_multiply(card, space, space->keys, space->given_terms, terms[MODEL_GIVEN],
                             block->key, terms[MODEL_KEY]) ||
        !model_card_multiply(card, space, space->values, space->given_terms, terms[MODEL_GIVEN],
                             block->value, terms[MODEL_VALUE]) ||
        !float32_card_turn(card, space->queries, space->queries, places, width, 0, context,
                           false) ||
        !float32_card_turn(card, space->keys, space->keys, places, width, 0, context, false)) {
        return false;
    }
    // The heads of all sequences: what each has of the queries, the keys
    // and the values, its scores and its shares, and what it reads.
    if (!model_card_heads(card, space->head_queries, space->queries, shape, sequences, context,
                          false) ||
        !model_card_heads(card, space->head_keys, space->keys, shape, sequences, context,
                          false) ||
        !model_card_heads(card, space->head_values, space->values, shape, sequences, context,
                          false) ||
        !model_card_quantize(card, space, space->queries_terms, terms[MODEL_QUERIES],
                             space->head_queries) ||
        !model_card_quantize(card, space, space->keys_terms, terms[MODEL_KEYS],
                             space->head_keys) ||
        !model_card_multiply(card, space, space->scores, space->queries_terms,
                             terms[MODEL_QUERIES], space->keys_terms, terms[MODEL_KEYS]) ||
        !float32_card_softmax(card, space->scores, space->scores, all * context, context, -3,
                              true) ||
        !model_card_quantize(card, space, space->shares_terms, terms[MODEL_SHARES],
                             space->scores) ||
        !model_card_quantize(card, space, space->values_terms, terms[MODEL_VALUES],
                             space->head_values) ||
        !model_card_transpose(card, space->across_terms, space->values_terms,
                              terms[MODEL_VALUES]) ||
        !model_card_multiply(card, space, space->head_reading, space->shares_terms,
                             terms[MODEL_SHARES], space->across_terms, terms[MODEL_VALUES]) ||
        !model_card_heads(card, space->reading, space->head_reading, shape, sequences, context,
                          true)) {
        return false;
    }
    if (!model_card_quantize(card, space, space->reading_terms, terms[MODEL_READING],
                             space->reading) ||
        !model_card_multiply(card, space, space->added, space->reading_terms,
                             terms[MODEL_READING], block->read, terms[MODEL_READ]) ||
        !float32_card_add(card, space->between, in, space->added, places * width)) {
        return false;
    }
    // The second half.
    return float32_card_norm(card, space->given_again, space->scales_again, space->between, places,
                             width) &&
           model_card_quantize(card, space, space->given_again_terms, terms[MODEL_GIVEN_AGAIN],
                               space->given_again) &&
           model_card_multiply(card, space, space->hidden, space->given_again_terms,
                               terms[MODEL_GIVEN_AGAIN], block->first, terms[MODEL_FIRST]) &&
           float32_card_square(card, space->squares, space->hidden, places * shape->hidden) &&
           model_card_quantize(card, space, space->squares_terms, terms[MODEL_SQUARES],
                               space->squares);
}

// Whether the matrices of a model on a card have the sizes that its shape
// gives them, and the pieces that a run takes have room for it.
static bool model_card_sized(const struct nvfp4_card_matrices *terms, size_t count, size_t rows,
                             size_t length)
{
    for (size_t term = 0; term < count; term++) {
        if (terms[term].count != 1 || terms[term].rows != rows || terms[term].length != length) {
            return false;
        }
    }
    return true;
}

static bool model_card_valid(const struct model_card *model)
{
    const struct model_shape *const shape = &model->shape;
    const uint8_t *const terms = shape->terms;
    const size_t width = shape->width;

    if (!model_shape_valid(shape) ||
        !model_card_sized(model->embedding, terms[MODEL_EMBEDDING], shape->tokens, width) ||
        !model_card_sized(model->output, terms[MODEL_OUTPUT], shape->tokens, width)) {
        return false;
    }
    for (size_t at = 0; at < shape->blocks; at++) {
        const struct model_card_block *const block = &model->blocks[at];

        if (!model_card_sized(block->query, terms[MODEL_QUERY], width, width) ||
            !model_card_sized(block->key, terms[MODEL_KEY], width, width) ||
            !model_card_sized(block->value, terms[MODEL_VALUE], width, width) ||
            !model_card_sized(block->read, terms[MODEL_READ], width, width) ||
            !model_card_sized(block->first, terms[MODEL_FIRST], shape->hidden, width) ||
            !model_card_sized(block->second, terms[MODEL_SECOND], width, shape->hidden)) {
            return false;
        }
    }
    return true;
}

// Whether a piece has room for so many floats, at a multiple of four.
static bool model_card_holds(struct card_memory memory, size_t floats)
{
    return memory.address % sizeof(float) == 0 && floats <= memory.bytes / sizeof(float);
}

// Whether there is such a piece for every weight of a model.
static bool model_card_floats_valid(const struct model_card_floats *floats,
                                    const struct model_shape *shape)
{
    const size_t width = shape->width;

    if (!model_card_holds(floats->embedding, shape->tokens * width) ||
        !model_card_holds(floats->output, shape->tokens * width)) {
        return false;
    }
    for (size_t at = 0; at < shape->blocks; at++) {
        const struct model_card_block_floats *const block = &floats->blocks[at];

        if (!model_card_holds(block->query, width * width) ||
            !model_card_holds(block->key, width * width) ||
            !model_card_holds(block->value, width * width) ||
            !model_card_holds(block->read, width * width) ||
            !model_card_holds(block->first, shape->hidden * width) ||
            !model_card_holds(block->second, width * shape->hidden)) {
            return false;
        }
    }
    return true;
}

// Whether the shares and the vectors of a run have their pieces.
static bool model_card_run_held(const struct model_shape *shape, struct card_memory shares,
                                struct card_memory vectors, size_t sequences, size_t context)
{
    const size_t places = sequences * context;

    return model_card_holds(shares, places * shape->tokens) &&
           model_card_holds(vectors, (shape->blocks + 1) * places * shape->width);
}

size_t model_card_forward_bytes(const struct model_shape *shape, size_t sequences, size_t context)
{
    struct model_card_space space;

    assert(model_shape_valid(shape) && model_card_run_valid(sequences, context));
    return model_card_lay_space(&space, shape, sequences, context, (struct card_memory){0}, true,
                                false);
}

size_t model_card_back_bytes(const struct model_shape *shape, size_t sequences, size_t context)
{
    struct model_card_space space;

    assert(model_shape_valid(shape) && model_card_run_valid(sequences, context));
    return model_card_lay_space(&space, shape, sequences, context, (struct card_memory){0}, true,
                                true);
}

// The part of the vectors that the places have as they go into a block,
// or as they come out of the last.
static struct card_memory model_card_vectors(struct card_memory vectors,
                                             const struct model_shape *shape, size_t places,
                                             size_t block)
{
    const size_t bytes = places * shape->width * sizeof(float);

    return card_part(vectors, block * bytes, bytes);
}

// The way forward in arrays that are laid out.
static bool model_card_forward_in(struct card *card, struct card_memory shares,
                                  struct card_memory vectors, const struct model_card *model,
                                  const uint32_t *tokens, size_t sequences, size_t context,
                                  struct model_card_space *space)
{
    const struct model_shape *const shape = &model->shape;
    const uint8_t *const terms = shape->terms;
    const size_t places = sequences * context;
    const size_t width = shape->width;
    const struct card_memory first = model_card_vectors(vectors, shape, places, 0);

    for (size_t place = 0; place < places; place++) {
        assert(tokens[place] < shape->tokens);
    }
    // The vector of a place is that of its token, the values of the first
    // term plus those of the second.
    if (!card_write(card, space->tokens, tokens, places * sizeof(uint32_t)) ||
        !nvfp4_card_values_of(card, first, &model->embedding[0], space->tokens, places)) {
        return false;
    }
    if (terms[MODEL_EMBEDDING] > 1 &&
        (!nvfp4_card_values_of(card, space->spare, &model->embedding[1], space->tokens, places) ||
         !float32_card_add(card, first, first, space->spare, places * width))) {
        return false;
    }
    for (size_t block = 0; block < shape->blocks; block++) {
        const struct card_memory in = model_card_vectors(vectors, shape, places, block);
        const struct card_memory out = model_card_vectors(vectors, shape, places, block + 1);

        if (!model_card_block_most(card, in, shape, &model->blocks[block], space, sequences,
                                   context) ||
            !model_card_multiply(card, space, space->added, space->squares_terms,
                                 terms[MODEL_SQUARES], model->blocks[block].second,
                                 terms[MODEL_SECOND]) ||
            !float32_card_add(card, out, space->between, space->added, places * width)) {
            return false;
        }
    }
    return float32_card_norm(card, space->given, (struct card_memory){0},
                             model_card_vectors(vectors, shape, places, shape->blocks), places,
                             width) &&
           model_card_quantize(card, space, space->given_last_terms, terms[MODEL_GIVEN_LAST],
                               space->given) &&
           model_card_multiply(card, space, shares, space->given_last_terms,
                               terms[MODEL_GIVEN_LAST], model->output, terms[MODEL_OUTPUT]) &&
           float32_card_softmax(card, shares, shares, places, shape->tokens, 0, false);
}

bool model_card_forward(struct card *card, struct card_memory shares, struct card_memory vectors,
                        const struct model_card *model, const uint32_t *tokens, size_t sequences,
                        size_t context, struct card_memory memory)
{
    const struct model_shape *const shape = &model->shape;
    struct model_card_space space;

    // model_card_forward_bytes() refuses a run that is none.
    assert(model_card_valid(model));
    assert(memory.address % 64 == 0 &&
           memory.bytes >= model_card_forward_bytes(shape, sequences, context));
    assert(model_card_run_held(shape, shares, vectors, sequences, context));
    model_card_lay_space(&space, shape, sequences, context, memory, false, false);
    return model_card_forward_in(card, shares, vectors, model, tokens, sequences, context,
                                 &space);
}

// The terms of a matrix of a model from its weights: model_set_matrix() of
// model.c.
static bool model_card_set_matrix(struct card *card, const struct nvfp4_card_matrices *terms,
                                  size_t count, struct card_memory weights,
                                  struct card_memory rest, struct card_memory work,
                                  bool both_ways)
{
    for (size_t term = 0; term < count; term++) {
        const struct card_memory from = term == 0 ? weights : rest;
        const size_t floats = terms[term].rows * terms[term].length;

        if (!nvfp4_card_exponents(card, terms[term].exponents, from, 1, floats, work)) {
            return false;
        }
        if (both_ways ? !nvfp4_card_quantize_transposable(card, &terms[term], from)
                      : !nvfp4_card_quantize(card, &terms[term], from, false)) {
            return false;
        }
        if (term + 1 < count && !model_card_rest(card, rest, weights, &terms[term], false)) {
            return false;
        }
    }
    return true;
}

// What model_card_set() works in: the floats of the largest matrix, for a
// second term, and what the exponents of that matrix take.
static size_t model_card_set_floats(const struct model_shape *shape)
{
    return shape->width *
           model_card_larger(model_card_larger(shape->width, shape->hidden), shape->tokens);
}

size_t model_card_set_bytes(const struct model_shape *shape)
{
    const size_t floats = model_card_set_floats(shape);

    assert(model_shape_valid(shape));
    return (floats * sizeof(float) + 63) / 64 * 64 + nvfp4_card_exponents_bytes(1, floats);
}

bool model_card_set(struct card *card, const struct model_card *model,
                    const struct model_card_floats *weights, struct card_memory memory)
{
    const struct model_shape *const shape = &model->shape;
    const uint8_t *const terms = shape->terms;
    const size_t floats = model_card_set_floats(shape);
    const size_t rest_bytes = (floats * sizeof(float) + 63) / 64 * 64;

    assert(model_card_valid(model) && model_card_floats_valid(weights, shape));
    assert(memory.address % 64 == 0);
    // The two parts of the memory, which card_part() refuses unless the
    // piece has model_card_set_bytes() bytes.
    const struct card_memory rest = card_part(memory, 0, floats * sizeof(float));
    const struct card_memory work = card_part(memory, rest_bytes,
                                              nvfp4_card_exponents_bytes(1, floats));

    if (!model_card_set_matrix(card, model->embedding, terms[MODEL_EMBEDDING], weights->embedding,
                               rest, work, false) ||
        !model_card_set_matrix(card, model->output, terms[MODEL_OUTPUT], weights->output, rest,
                               work, true)) {
        return false;
    }
    for (size_t at = 0; at < shape->blocks; at++) {
        const struct model_card_block_floats *const from = &weights->blocks[at];
        const struct model_card_block *const block = &model->blocks[at];

        if (!model_card_set_matrix(card, block->query, terms[MODEL_QUERY], from->query, rest, work,
                                   true) ||
            !model_card_set_matrix(card, block->key, terms[MODEL_KEY], from->key, rest, work,
                                   true) ||
            !model_card_set_matrix(card, block->value, terms[MODEL_VALUE], from->value, rest, work,
                                   true) ||
            !model_card_set_matrix(card, block->read, terms[MODEL_READ], from->read, rest, work,
                                   true) ||
            !model_card_set_matrix(card, block->first, terms[MODEL_FIRST], from->first, rest, work,
                                   true) ||
            !model_card_set_matrix(card, block->second, terms[MODEL_SECOND], from->second, rest,
                                   work, true)) {
            return false;
        }
    }
    return true;
}

// The way back.

// The number under which a gradient is quantized at random: model_number()
// of model.c.
static uint64_t model_card_number(size_t block, size_t part, unsigned which)
{
    return (uint64_t)block << 40 | (uint64_t)part << 8 | which;
}

// The way back through the product of a matrix of the model with what it
// was given: model_through() of model.c.
static bool model_card_through(struct card *card, struct card_memory of_matrix,
                               struct card_memory of_given, struct card_memory gradient,
                               size_t places, const struct nvfp4_card_matrices *given,
                               size_t given_count, const struct nvfp4_card_matrices *matrix,
                               size_t matrix_count, struct model_card_space *space, size_t count,
                               const uint8_t key[static NVFP4_KEY_BYTES], uint64_t number)
{
    const size_t vectors = matrix->rows;

    // A weight is multiplied with one number of what was given, at every
    // place: its gradient is a product of vectors along the places.
    model_card_sizes(space->back_turned_terms, count, 1, vectors, places);
    if (!model_card_quantize_random(card, space, space->back_turned_terms, count, gradient, true,
                                    key, number + 1, 0) ||
        !model_card_transpose(card, space->given_turned, given, given_count) ||
        !model_card_multiply(card, space, of_matrix, space->back_turned_terms, count,
                             space->given_turned, given_count)) {
        return false;
    }
    // A number of what was given is multiplied with a weight of every
    // vector of the matrix: with a vector of the matrix the other way
    // round.
    model_card_sizes(space->back_terms, count, 1, places, vectors);
    return model_card_quantize_random(card, space, space->back_terms, count, gradient, false, key,
                                      number, 0) &&
           model_card_transpose(card, space->matrix_turned, matrix, matrix_count) &&
           model_card_multiply(card, space, of_given, space->back_terms, count,
                               space->matrix_turned, matrix_count);
}

// The way back through the heads of all sequences, whose way forward is in
// the space: model_head_back() of model.c for each of them, by one program
// for all. The number of a head's gradients is that of the first head and
// 256 more for every head after it.
static bool model_card_heads_back(struct card *card, struct model_card_space *space,
                                  const struct model_shape *shape, size_t sequences,
                                  size_t context, const uint8_t key[static NVFP4_KEY_BYTES],
                                  uint64_t number)
{
    const uint8_t *const terms = shape->terms;
    const size_t count = terms[MODEL_GRADIENTS];
    const size_t all = sequences * (shape->width / MODEL_HEAD);
    const uint64_t step = UINT64_C(1) << 8;

    // What a head read at a place is its shares there times the values of
    // all places.
    model_card_sizes(space->back_terms, count, all, context, MODEL_HEAD);
    model_card_sizes(space->back_turned_terms, count, all, MODEL_HEAD, context);
    if (!model_card_heads(card, space->head_back, space->back_part, shape, sequences, context,
                          false) ||
        !model_card_quantize_random(card, space, space->back_terms, count, space->head_back,
                                    false, key, number, step) ||
        !model_card_quantize_random(card, space, space->back_turned_terms, count,
                                    space->head_back, true, key, number + 1, step) ||
        !model_card_multiply(card, space, space->back_shares, space->back_terms, count,
                             space->values_terms, terms[MODEL_VALUES]) ||
        !model_card_transpose(card, space->shares_turned, space->shares_terms,
                              terms[MODEL_SHARES]) ||
        !model_card_multiply(card, space, space->head_back_values, space->shares_turned,
                             terms[MODEL_SHARES], space->back_turned_terms, count)) {
        return false;
    }
    // The scores of a place for all places are its query times the keys.
    model_card_sizes(space->back_terms, count, all, context, context);
    model_card_sizes(space->back_turned_terms, count, all, context, context);
    return float32_card_softmax_back(card, space->back_shares, space->scores, space->back_shares,
                                     all * context, context, -3, true) &&
           model_card_quantize_random(card, space, space->back_terms, count, space->back_shares,
                                      false, key, number + 2, step) &&
           model_card_quantize_random(card, space, space->back_turned_terms, count,
                                      space->back_shares, true, key, number + 3, step) &&
           model_card_transpose(card, space->keys_turned, space->keys_terms, terms[MODEL_KEYS]) &&
           model_card_multiply(card, space, space->head_back_queries, space->back_terms, count,
                               space->keys_turned, terms[MODEL_KEYS]) &&
           model_card_transpose(card, space->queries_turned, space->queries_terms,
                                terms[MODEL_QUERIES]) &&
           model_card_multiply(card, space, space->head_back_keys, space->back_turned_terms, count,
                               space->queries_turned, terms[MODEL_QUERIES]) &&
           model_card_heads(card, space->back_queries, space->head_back_queries, shape, sequences,
                            context, true) &&
           model_card_heads(card, space->back_keys, space->head_back_keys, shape, sequences,
                            context, true) &&
           model_card_heads(card, space->back_values, space->head_back_values, shape, sequences,
                            context, true);
}

// The way back through one block: model_block_back() of model.c.
static bool model_card_block_back(struct card *card,
                                  const struct model_card_block_floats *gradients,
                                  struct card_memory back, struct card_memory in,
                                  const struct model_shape *shape,
                                  const struct model_card_block *block,
                                  struct model_card_space *space, size_t sequences, size_t context,
                                  const uint8_t key[static NVFP4_KEY_BYTES], size_t at)
{
    const uint8_t *const terms = shape->terms;
    const size_t count = terms[MODEL_GRADIENTS];
    const size_t places = sequences * context;
    const size_t width = shape->width;
    const size_t floats = places * width;

    if (!model_card_block_most(card, in, shape, block, space, sequences, context)) {
        return false;
    }
    // The second half.
    if (!model_card_through(card, gradients->second, space->back_hidden, back, places,
                            space->squares_terms, terms[MODEL_SQUARES], block->second,
                            terms[MODEL_SECOND], space, count, key,
                            model_card_number(at, 0, 0)) ||
        !float32_card_square_back(card, space->back_hidden, space->hidden, space->back_hidden,
                                  places * shape->hidden) ||
        !model_card_through(card, gradients->first, space->back_part, space->back_hidden, places,
                            space->given_again_terms, terms[MODEL_GIVEN_AGAIN], block->first,
                            terms[MODEL_FIRST], space, count, key, model_card_number(at, 0, 2)) ||
        !float32_card_norm_back(card, space->back_part, space->given_again, space->scales_again,
                                space->back_part, places, width) ||
        !float32_card_add(card, space->back_between, back, space->back_part, floats)) {
        return false;
    }
    // The first half.
    if (!model_card_through(card, gradients->read, space->back_part, space->back_between, places,
                            space->reading_terms, terms[MODEL_READING], block->read,
                            terms[MODEL_READ], space, count, key, model_card_number(at, 0, 4)) ||
        !model_card_heads_back(card, space, shape, sequences, context, key,
                               model_card_number(at, 1, 0)) ||
        !float32_card_turn(card, space->back_queries, space->back_queries, places, width, 0,
                           context, true) ||
        !float32_card_turn(card, space->back_keys, space->back_keys, places, width, 0, context,
                           true)) {
        return false;
    }
    return model_card_through(card, gradients->query, space->back_given, space->back_queries,
                              places, space->given_terms, terms[MODEL_GIVEN], block->query,
                              terms[MODEL_QUERY], space, count, key,
                              model_card_number(at, 0, 6)) &&
           model_card_through(card, gradients->key, space->back_part, space->back_keys, places,
                              space->given_terms, terms[MODEL_GIVEN], block->key,
                              terms[MODEL_KEY], space, count, key, model_card_number(at, 0, 8)) &&
           float32_card_add(card, space->back_given, space->back_given, space->back_part,
                            floats) &&
           model_card_through(card, gradients->value, space->back_part, space->back_values, places,
                              space->given_terms, terms[MODEL_GIVEN], block->value,
                              terms[MODEL_VALUE], space, count, key,
                              model_card_number(at, 0, 10)) &&
           float32_card_add(card, space->back_given, space->back_given, space->back_part,
                            floats) &&
           float32_card_norm_back(card, space->back_given, space->given, space->scales,
                                  space->back_given, places, width) &&
           float32_card_add(card, back, space->back_between, space->back_given, floats);
}

size_t model_card_back_spare(const struct model_shape *shape, size_t sequences, size_t context)
{
    assert(model_shape_valid(shape) && model_card_run_valid(sequences, context));
    // The places in the order of their tokens, and where those of each
    // token begin, with one number more at the end.
    return sequences * context + shape->tokens + 1;
}

// The way back in arrays that are laid out.
static bool model_card_back_in(struct card *card, const struct model_card_floats *gradients,
                               const struct model_card *model, const uint32_t *tokens,
                               const uint32_t *targets, struct card_memory shares,
                               struct card_memory vectors, size_t sequences, size_t context,
                               const uint8_t key[static NVFP4_KEY_BYTES],
                               struct model_card_space *space, uint32_t *spare)
{
    const struct model_shape *const shape = &model->shape;
    const uint8_t *const terms = shape->terms;
    const size_t places = sequences * context;
    const size_t width = shape->width;
    uint32_t *const order = spare;
    uint32_t *const starts = spare + places;

    uint32_t before = 0;

    // The places of each token, in the order of the places: where those of
    // a token begin among them is the number of the places of the tokens
    // before it.
    memset(starts, 0, shape->tokens * sizeof(uint32_t));
    for (size_t place = 0; place < places; place++) {
        assert(tokens[place] < shape->tokens && targets[place] < shape->tokens);
        starts[tokens[place]]++;
    }
    for (size_t token = 0; token < shape->tokens; token++) {
        const uint32_t count = starts[token];

        starts[token] = before;
        before += count;
    }
    for (size_t place = 0; place < places; place++) {
        order[starts[tokens[place]]++] = (uint32_t)place;
    }
    // Each start has moved on to the next: back by one token, the last of
    // them to where the places end.
    for (size_t token = shape->tokens; token > 0; token--) {
        starts[token] = starts[token - 1];
    }
    starts[0] = 0;
    if (!card_write(card, space->targets, targets, places * sizeof(uint32_t)) ||
        !card_write(card, space->order, order, places * sizeof(uint32_t)) ||
        !card_write(card, space->starts, starts, (shape->tokens + 1) * sizeof(uint32_t))) {
        return false;
    }
    // The loss comes down with the share of the token that follows, and
    // goes up with every share of the place as the shares come to one: by
    // the scores, it changes as the shares less one at that token. The
    // gradient of the scores is made of the shares where they lie.
    if (!float32_card_add_at(card, shares, space->targets, places, shape->tokens, -1) ||
        !float32_card_norm(card, space->given, space->scales,
                           model_card_vectors(vectors, shape, places, shape->blocks), places,
                           width) ||
        !model_card_quantize(card, space, space->given_last_terms, terms[MODEL_GIVEN_LAST],
                             space->given) ||
        !model_card_through(card, gradients->output, space->back_part, shares, places,
                            space->given_last_terms, terms[MODEL_GIVEN_LAST], model->output,
                            terms[MODEL_OUTPUT], space, terms[MODEL_GRADIENTS], key,
                            model_card_number(shape->blocks, 0, 0)) ||
        !float32_card_norm_back(card, space->back, space->given, space->scales, space->back_part,
                                places, width)) {
        return false;
    }
    for (size_t block = shape->blocks; block-- > 0;) {
        if (!model_card_block_back(card, &gradients->blocks[block], space->back,
                                   model_card_vectors(vectors, shape, places, block), shape,
                                   &model->blocks[block], space, sequences, context, key, block)) {
            return false;
        }
    }
    // The vector of a token went into the first block wherever the token
    // stands: its gradient is the sum of those of its places, added up in
    // their order.
    return float32_card_add_rows(card, gradients->embedding, space->back, space->order,
                                 space->starts, shape->tokens, width, places);
}

bool model_card_back(struct card *card, const struct model_card_floats *gradients,
                     const struct model_card *model, const uint32_t *tokens,
                     const uint32_t *targets, struct card_memory shares,
                     struct card_memory vectors, size_t sequences, size_t context,
                     const uint8_t key[static NVFP4_KEY_BYTES], struct card_memory memory,
                     uint32_t *spare)
{
    const struct model_shape *const shape = &model->shape;
    struct model_card_space space;

    // model_card_back_bytes() refuses a run that is none.
    assert(model_card_valid(model));
    assert(memory.address % 64 == 0 &&
           memory.bytes >= model_card_back_bytes(shape, sequences, context));
    assert(model_card_floats_valid(gradients, shape) &&
           model_card_run_held(shape, shares, vectors, sequences, context));
    model_card_lay_space(&space, shape, sequences, context, memory, false, true);
    return model_card_back_in(card, gradients, model, tokens, targets, shares, vectors, sequences,
                              context, key, &space, spare);
}
