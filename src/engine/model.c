// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/model.h"

#include "engine/float32.h"

#include <assert.h>
#include <string.h>

// A head is what float32_turn() turns the pairs of, and one group of the
// format.
static_assert((size_t)MODEL_HEAD == (size_t)FLOAT32_HEAD);
static_assert((size_t)MODEL_HEAD == (size_t)NVFP4_GROUP);
// A vector goes through float32_norm(), and everything that is quantized
// is a matrix of the format both ways round.
static_assert((size_t)MODEL_WIDTH_MAX <= (size_t)FLOAT32_LENGTH_MAX);
static_assert((size_t)MODEL_HIDDEN_MAX <= (size_t)NVFP4_LENGTH_MAX);
static_assert((size_t)MODEL_TOKENS_MAX <= (size_t)NVFP4_LENGTH_MAX);
static_assert((size_t)MODEL_TOKENS_MAX <= (size_t)FLOAT32_ROW_MAX);
static_assert((size_t)MODEL_PLACES_MAX <= (size_t)NVFP4_LENGTH_MAX);

static bool model_size_valid(size_t size, size_t most)
{
    return size != 0 && size % MODEL_HEAD == 0 && size <= most;
}

bool model_shape_valid(const struct model_shape *shape)
{
    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        if (shape->terms[kind] < 1 || shape->terms[kind] > MODEL_TERMS_MAX) {
            return false;
        }
    }
    return model_size_valid(shape->tokens, MODEL_TOKENS_MAX) &&
           model_size_valid(shape->width, MODEL_WIDTH_MAX) &&
           model_size_valid(shape->hidden, MODEL_HIDDEN_MAX) && shape->blocks >= 1 &&
           shape->blocks <= MODEL_BLOCKS_MAX;
}

// Whether the terms of a matrix of a model have the sizes that the shape
// gives it.
static bool model_matrix_sized(const struct nvfp4 *terms, size_t count, size_t rows,
                               size_t length)
{
    for (size_t term = 0; term < count; term++) {
        if (terms[term].rows != rows || terms[term].length != length) {
            return false;
        }
    }
    return true;
}

// Whether they are matrices of these sizes, and such as can be multiplied
// from both sides.
static bool model_matrix_valid(const struct nvfp4 *terms, size_t count, size_t rows,
                               size_t length)
{
    if (!model_matrix_sized(terms, count, rows, length)) {
        return false;
    }
    for (size_t term = 0; term < count; term++) {
        if (!nvfp4_transposable(&terms[term])) {
            return false;
        }
    }
    return true;
}

bool model_valid(const struct model *model)
{
    const struct model_shape *const shape = &model->shape;

    if (!model_shape_valid(shape)) {
        return false;
    }
    // The vector of a token is looked up, and multiplied with nothing.
    if (!model_matrix_sized(model->embedding, shape->terms[MODEL_EMBEDDING], shape->tokens,
                            shape->width)) {
        return false;
    }
    for (size_t term = 0; term < shape->terms[MODEL_EMBEDDING]; term++) {
        if (!nvfp4_valid(&model->embedding[term])) {
            return false;
        }
    }
    if (!model_matrix_valid(model->output, shape->terms[MODEL_OUTPUT], shape->tokens,
                            shape->width)) {
        return false;
    }
    for (size_t at = 0; at < shape->blocks; at++) {
        const struct model_block *const block = &model->blocks[at];
        const size_t width = shape->width;

        if (!model_matrix_valid(block->query, shape->terms[MODEL_QUERY], width, width) ||
            !model_matrix_valid(block->key, shape->terms[MODEL_KEY], width, width) ||
            !model_matrix_valid(block->value, shape->terms[MODEL_VALUE], width, width) ||
            !model_matrix_valid(block->read, shape->terms[MODEL_READ], width, width) ||
            !model_matrix_valid(block->first, shape->terms[MODEL_FIRST], shape->hidden, width) ||
            !model_matrix_valid(block->second, shape->terms[MODEL_SECOND], width,
                                shape->hidden)) {
            return false;
        }
    }
    return true;
}

// What a run works in: arrays of floats, and the matrices that floats are
// quantized into, each as the terms of its kind. All of it lies in the
// memory of the caller, one array after another.
struct model_space {
    // For n places: the vectors as either half is given them, the
    // queries, keys and values, what the heads read, and the vectors
    // between the two halves; n vectors of `width` each.
    float *given;
    float *queries;
    float *keys;
    float *values;
    float *reading;
    float *between;
    float *given_again;
    // One over the root mean square of the vector of every place, as
    // either half is given the vectors: n floats each.
    float *scales;
    float *scales_again;
    // What is added to the vectors: n vectors of `width`.
    float *added;
    // Between the two matrices of the second half: n vectors of `hidden`
    // before the square and after it.
    float *hidden;
    float *squares;
    // Of one head of one sequence: its queries, keys and values and what
    // it reads, `context` vectors of 64 each, and its scores, which
    // become its shares: `context` vectors of `context`.
    float *head_queries;
    float *head_keys;
    float *head_values;
    float *head_reading;
    float *scores;
    // A vector of `width`, for the second term of the vector of a token.
    float *row;
    // As many floats as the largest place with a second term has, and as
    // the largest product that has more terms than one.
    float *spare;
    struct nvfp4 given_terms[MODEL_TERMS_MAX];
    struct nvfp4 queries_terms[MODEL_TERMS_MAX];
    struct nvfp4 keys_terms[MODEL_TERMS_MAX];
    struct nvfp4 shares_terms[MODEL_TERMS_MAX];
    struct nvfp4 values_terms[MODEL_TERMS_MAX];
    // The values the other way round: 64 vectors of `context`.
    struct nvfp4 across_terms[MODEL_TERMS_MAX];
    struct nvfp4 reading_terms[MODEL_TERMS_MAX];
    struct nvfp4 given_again_terms[MODEL_TERMS_MAX];
    struct nvfp4 squares_terms[MODEL_TERMS_MAX];
    struct nvfp4 given_last_terms[MODEL_TERMS_MAX];

    // The way back. The gradients of the vectors, as they come out of a
    // block and then as they go into it; of the vectors between the two
    // halves; of what one product was given; of the queries, the keys and
    // the values; and of what the first half was given: n vectors of
    // `width` each.
    float *back;
    float *back_between;
    float *back_part;
    float *back_queries;
    float *back_keys;
    float *back_values;
    float *back_given;
    // Of what is between the two matrices of the second half, n vectors
    // of `hidden`, and of the scores of the tokens, n vectors of `tokens`.
    float *back_hidden;
    float *back_scores;
    // Of one head of one sequence: of what it read and of its queries,
    // keys and values, `context` vectors of 64 each, and of its shares,
    // which become those of its scores: `context` vectors of `context`.
    float *head_back;
    float *head_back_queries;
    float *head_back_keys;
    float *head_back_values;
    float *back_shares;
    // A gradient the other way round: as many floats as the largest.
    float *turned;
    // A gradient as a matrix, as it is and the other way round, and the
    // transposes of a matrix of the model and of what a matrix was given:
    // each with room for the largest that it is to hold.
    struct nvfp4 back_terms[MODEL_TERMS_MAX];
    struct nvfp4 back_turned_terms[MODEL_TERMS_MAX];
    struct nvfp4 matrix_turned[MODEL_TERMS_MAX];
    struct nvfp4 given_turned[MODEL_TERMS_MAX];
    // The transposes of the queries, the keys and the shares of a head.
    struct nvfp4 queries_turned[MODEL_TERMS_MAX];
    struct nvfp4 keys_turned[MODEL_TERMS_MAX];
    struct nvfp4 shares_turned[MODEL_TERMS_MAX];
};

// Memory that is given out piece by piece, each piece at a multiple of 64
// bytes. Without memory the pieces are counted and nothing is given out.
struct model_memory {
    uint8_t *bytes;
    size_t taken;
};

static void *model_take(struct model_memory *memory, size_t bytes)
{
    void *const piece = memory->bytes == nullptr ? nullptr : memory->bytes + memory->taken;

    memory->taken += (bytes + 63) / 64 * 64;
    return piece;
}

static float *model_take_floats(struct model_memory *memory, size_t count)
{
    return model_take(memory, count * sizeof(float));
}

// The matrices of the terms of a place, of `rows` vectors of `length`.
static void model_take_terms(struct model_memory *memory, struct nvfp4 *terms, size_t count,
                             size_t rows, size_t length)
{
    for (size_t term = 0; term < count; term++) {
        terms[term].rows = rows;
        terms[term].length = length;
        terms[term].elements = model_take(memory, nvfp4_elements_bytes(rows, length));
        terms[term].scales = model_take(memory, nvfp4_scales_bytes(rows, length));
    }
}

static size_t model_larger(size_t a, size_t b)
{
    return a > b ? a : b;
}

// Matrices that are to hold others of several sizes, of so many numbers
// at most: the two sizes are set where they are used.
static void model_take_room(struct model_memory *memory, struct nvfp4 *terms, size_t count,
                            size_t numbers)
{
    model_take_terms(memory, terms, count, numbers / MODEL_HEAD, MODEL_HEAD);
}

static void model_sizes(struct nvfp4 *terms, size_t count, size_t rows, size_t length)
{
    for (size_t term = 0; term < count; term++) {
        terms[term].rows = rows;
        terms[term].length = length;
    }
}

// Lays the arrays of a run out in memory, and returns the bytes that they
// take: those of the way forward, and with `back` those of the way back
// behind them. With no memory it only counts them.
static size_t model_lay(struct model_space *space, const struct model_shape *shape,
                        size_t sequences, size_t context, uint8_t *bytes, bool back)
{
    struct model_memory memory = {bytes, 0};
    const uint8_t *const terms = shape->terms;
    const size_t places = sequences * context;
    const size_t wide = places * shape->width;
    const size_t hidden = places * shape->hidden;
    const size_t head = context * MODEL_HEAD;
    const size_t square = context * context;
    const size_t scores = places * shape->tokens;
    // The most numbers of a gradient that is quantized, and of a matrix
    // of the model.
    const size_t gradient = model_larger(model_larger(wide, hidden), model_larger(scores, square));
    const size_t matrix =
        shape->width * model_larger(model_larger(shape->width, shape->hidden), shape->tokens);
    size_t spare = 0;
    uint8_t most = 1;

    space->given = model_take_floats(&memory, wide);
    space->queries = model_take_floats(&memory, wide);
    space->keys = model_take_floats(&memory, wide);
    space->values = model_take_floats(&memory, wide);
    space->reading = model_take_floats(&memory, wide);
    space->between = model_take_floats(&memory, wide);
    space->given_again = model_take_floats(&memory, wide);
    space->scales = model_take_floats(&memory, places);
    space->scales_again = model_take_floats(&memory, places);
    space->added = model_take_floats(&memory, wide);
    space->hidden = model_take_floats(&memory, hidden);
    space->squares = model_take_floats(&memory, hidden);
    space->head_queries = model_take_floats(&memory, head);
    space->head_keys = model_take_floats(&memory, head);
    space->head_values = model_take_floats(&memory, head);
    space->head_reading = model_take_floats(&memory, head);
    space->scores = model_take_floats(&memory, square);
    space->row = model_take_floats(&memory, shape->width);

    // A second term is a matrix of what the first left, which is as many
    // floats as the place has. And a product of two places with more
    // terms than one in all is added up through a second array of its
    // size. Either takes the spare floats, so a kind with two terms asks
    // for those of its place, if it is not a matrix of the model, and for
    // those of the products that it is in. What a head has in 64 numbers
    // for a place is no more than what it has for every pair of places.
    if (terms[MODEL_GIVEN] > 1 || terms[MODEL_QUERY] > 1 || terms[MODEL_KEY] > 1 ||
        terms[MODEL_VALUE] > 1 || terms[MODEL_READING] > 1 || terms[MODEL_READ] > 1 ||
        terms[MODEL_GIVEN_AGAIN] > 1 || terms[MODEL_SQUARES] > 1 || terms[MODEL_SECOND] > 1 ||
        terms[MODEL_GIVEN_LAST] > 1) {
        spare = model_larger(spare, wide);
    }
    if (terms[MODEL_GIVEN_AGAIN] > 1 || terms[MODEL_FIRST] > 1 || terms[MODEL_SQUARES] > 1) {
        spare = model_larger(spare, hidden);
    }
    if (terms[MODEL_QUERIES] > 1 || terms[MODEL_KEYS] > 1 || terms[MODEL_SHARES] > 1) {
        spare = model_larger(spare, square);
    }
    if (terms[MODEL_VALUES] > 1) {
        spare = model_larger(spare, head);
    }
    if (terms[MODEL_GIVEN_LAST] > 1 || terms[MODEL_OUTPUT] > 1) {
        spare = model_larger(spare, scores);
    }
    // On the way back every product has a gradient in it and is the
    // gradient of a matrix or of what a matrix was given: with a second
    // term anywhere, the spare floats take the largest of them all.
    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        most = shape->terms[kind] > most ? shape->terms[kind] : most;
    }
    if (back && most > 1) {
        spare = model_larger(spare, model_larger(gradient, matrix));
    }
    space->spare = model_take_floats(&memory, spare);

    model_take_terms(&memory, space->given_terms, terms[MODEL_GIVEN], places, shape->width);
    model_take_terms(&memory, space->queries_terms, terms[MODEL_QUERIES], context, MODEL_HEAD);
    model_take_terms(&memory, space->keys_terms, terms[MODEL_KEYS], context, MODEL_HEAD);
    model_take_terms(&memory, space->shares_terms, terms[MODEL_SHARES], context, context);
    model_take_terms(&memory, space->values_terms, terms[MODEL_VALUES], context, MODEL_HEAD);
    model_take_terms(&memory, space->across_terms, terms[MODEL_VALUES], MODEL_HEAD, context);
    model_take_terms(&memory, space->reading_terms, terms[MODEL_READING], places, shape->width);
    model_take_terms(&memory, space->given_again_terms, terms[MODEL_GIVEN_AGAIN], places,
                     shape->width);
    model_take_terms(&memory, space->squares_terms, terms[MODEL_SQUARES], places,
                     shape->hidden);
    model_take_terms(&memory, space->given_last_terms, terms[MODEL_GIVEN_LAST], places,
                     shape->width);
    if (!back) {
        return memory.taken;
    }

    space->back = model_take_floats(&memory, wide);
    space->back_between = model_take_floats(&memory, wide);
    space->back_part = model_take_floats(&memory, wide);
    space->back_queries = model_take_floats(&memory, wide);
    space->back_keys = model_take_floats(&memory, wide);
    space->back_values = model_take_floats(&memory, wide);
    space->back_given = model_take_floats(&memory, wide);
    space->back_hidden = model_take_floats(&memory, hidden);
    space->back_scores = model_take_floats(&memory, scores);
    space->head_back = model_take_floats(&memory, head);
    space->head_back_queries = model_take_floats(&memory, head);
    space->head_back_keys = model_take_floats(&memory, head);
    space->head_back_values = model_take_floats(&memory, head);
    space->back_shares = model_take_floats(&memory, square);
    space->turned = model_take_floats(&memory, gradient);
    model_take_room(&memory, space->back_terms, terms[MODEL_GRADIENTS], gradient);
    model_take_room(&memory, space->back_turned_terms, terms[MODEL_GRADIENTS], gradient);
    // A matrix of the model and what a matrix was given have the terms
    // of their kinds: room for as many as any kind has.
    model_take_room(&memory, space->matrix_turned, most, matrix);
    model_take_room(&memory, space->given_turned, most, model_larger(wide, hidden));
    model_take_terms(&memory, space->queries_turned, terms[MODEL_QUERIES], MODEL_HEAD, context);
    model_take_terms(&memory, space->keys_turned, terms[MODEL_KEYS], MODEL_HEAD, context);
    model_take_terms(&memory, space->shares_turned, terms[MODEL_SHARES], context, context);
    return memory.taken;
}

// Whether a number of sequences and a context are such as are computed at
// a time.
static bool model_run_valid(size_t sequences, size_t context)
{
    return sequences >= 1 && model_size_valid(context, MODEL_PLACES_MAX) &&
           sequences <= MODEL_PLACES_MAX / context;
}

size_t model_forward_bytes(const struct model_shape *shape, size_t sequences, size_t context)
{
    struct model_space space;

    assert(model_shape_valid(shape) && model_run_valid(sequences, context));
    return model_lay(&space, shape, sequences, context, nullptr, false);
}

size_t model_back_bytes(const struct model_shape *shape, size_t sequences, size_t context)
{
    struct model_space space;

    assert(model_shape_valid(shape) && model_run_valid(sequences, context));
    return model_lay(&space, shape, sequences, context, nullptr, true);
}

// Writes what a first term leaves of floats: the floats less its values.
static void model_rest(float *rest, const float *values, const struct nvfp4 *first)
{
    const size_t floats = first->rows * first->length;

    // The values of the term with the other sign, which is one bit of a
    // float.
    nvfp4_values(rest, first);
    for (size_t i = 0; i < floats; i++) {
        uint32_t bits;

        memcpy(&bits, &rest[i], sizeof bits);
        bits ^= UINT32_C(1) << 31;
        memcpy(&rest[i], &bits, sizeof bits);
    }
    float32_add(rest, values, rest, floats);
}

// Writes the terms of a place for its floats: the matrix nearest to them
// whose transpose is a matrix as well, and as a second term such a matrix
// of what the first leaves of the floats.
static void model_quantize(struct nvfp4 *terms, size_t count, const float *values, float *rest)
{
    nvfp4_quantize_transposable(terms, values);
    if (count > 1) {
        model_rest(rest, values, terms);
        nvfp4_quantize_transposable(&terms[1], rest);
    }
}

// Writes the terms of a gradient for its floats: a matrix that is the
// floats on average, and with two terms the matrix nearest to them and
// then such a matrix of what that leaves.
static void model_quantize_random(struct nvfp4 *terms, size_t count, const float *values,
                                  float *rest, const uint8_t key[static NVFP4_KEY_BYTES],
                                  uint64_t number)
{
    if (count > 1) {
        nvfp4_quantize(terms, values);
        model_rest(rest, values, terms);
        nvfp4_quantize_random(&terms[1], rest, key, number);
    } else {
        nvfp4_quantize_random(terms, values, key, number);
    }
}

// Writes the product of two places: each vector of the first with each
// vector of the second. With more terms it is the product of each term of
// the first with each term of the second, every term of the second with
// one of the first before any with the next, added up one after another.
static void model_multiply(float *product, float *other, const struct nvfp4 *a, size_t a_count,
                           const struct nvfp4 *b, size_t b_count)
{
    nvfp4_product(product, &a[0], &b[0]);
    for (size_t pair = 1; pair < a_count * b_count; pair++) {
        nvfp4_product(other, &a[pair / b_count], &b[pair % b_count]);
        float32_add(product, product, other, a[0].rows * b[0].rows);
    }
}

// The vector that a matrix has for one token, as a matrix of one vector.
static struct nvfp4 model_vector(const struct nvfp4 *matrix, size_t token)
{
    return (struct nvfp4){
        .elements = matrix->elements + nvfp4_elements_bytes(token, matrix->length),
        .scales = matrix->scales + nvfp4_scales_bytes(token, matrix->length),
        .rows = 1,
        .length = matrix->length,
        .exponent = matrix->exponent,
    };
}

// Copies the numbers of one head of one sequence out of n vectors of
// `width`, as `context` vectors of 64, or back into them.
static void model_head_of(float *head, const float *vectors, size_t width, size_t context,
                          size_t sequence, size_t number)
{
    for (size_t place = 0; place < context; place++) {
        memcpy(head + place * MODEL_HEAD,
               vectors + (sequence * context + place) * width + number * MODEL_HEAD,
               MODEL_HEAD * sizeof(float));
    }
}

static void model_head_into(float *vectors, const float *head, size_t width, size_t context,
                            size_t sequence, size_t number)
{
    for (size_t place = 0; place < context; place++) {
        memcpy(vectors + (sequence * context + place) * width + number * MODEL_HEAD,
               head + place * MODEL_HEAD, MODEL_HEAD * sizeof(float));
    }
}

// Floats that are given as `rows` vectors of `length`, the other way
// round: as `length` vectors of `rows`.
static void model_turn(float *turned, const float *floats, size_t rows, size_t length)
{
    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < length; j++) {
            turned[j * rows + i] = floats[i * length + j];
        }
    }
}

// One head of one sequence, up to what it multiplies to read: its
// queries, keys and values as matrices, its shares as floats and as
// matrices, and its values the other way round.
static void model_head_shares(struct model_space *space, const struct model_shape *shape,
                              size_t sequence, size_t head, size_t context)
{
    const uint8_t *const terms = shape->terms;
    const size_t width = shape->width;

    model_head_of(space->head_queries, space->queries, width, context, sequence, head);
    model_head_of(space->head_keys, space->keys, width, context, sequence, head);
    model_head_of(space->head_values, space->values, width, context, sequence, head);
    model_quantize(space->queries_terms, terms[MODEL_QUERIES], space->head_queries, space->spare);
    model_quantize(space->keys_terms, terms[MODEL_KEYS], space->head_keys, space->spare);
    // How much of each place a place reads: the scores of a head of 64
    // numbers are taken over the root of 64.
    model_multiply(space->scores, space->spare, space->queries_terms, terms[MODEL_QUERIES],
                   space->keys_terms, terms[MODEL_KEYS]);
    float32_softmax(space->scores, space->scores, context, context, -3, true);
    model_quantize(space->shares_terms, terms[MODEL_SHARES], space->scores, space->spare);
    // What it reads there: the values, as the vectors along the places
    // that the shares are multiplied with.
    model_quantize(space->values_terms, terms[MODEL_VALUES], space->head_values, space->spare);
    for (size_t term = 0; term < terms[MODEL_VALUES]; term++) {
        nvfp4_transpose(&space->across_terms[term], &space->values_terms[term]);
    }
}

// A block up to what its last matrix is given: everything that the way
// back of the block takes from its way forward.
static void model_block_most(const float *in, const struct model_shape *shape,
                             const struct model_block *block, struct model_space *space,
                             size_t sequences, size_t context)
{
    const uint8_t *const terms = shape->terms;
    const size_t places = sequences * context;
    const size_t width = shape->width;

    // The first half. Every place asks, answers and gives.
    float32_norm(space->given, space->scales, in, places, width);
    model_quantize(space->given_terms, terms[MODEL_GIVEN], space->given, space->spare);
    model_multiply(space->queries, space->spare, space->given_terms, terms[MODEL_GIVEN],
                   block->query, terms[MODEL_QUERY]);
    model_multiply(space->keys, space->spare, space->given_terms, terms[MODEL_GIVEN],
                   block->key, terms[MODEL_KEY]);
    model_multiply(space->values, space->spare, space->given_terms, terms[MODEL_GIVEN],
                   block->value, terms[MODEL_VALUE]);
    float32_turn(space->queries, space->queries, places, width, 0, context, false);
    float32_turn(space->keys, space->keys, places, width, 0, context, false);
    for (size_t sequence = 0; sequence < sequences; sequence++) {
        for (size_t head = 0; head < width / MODEL_HEAD; head++) {
            model_head_shares(space, shape, sequence, head, context);
            model_multiply(space->head_reading, space->spare, space->shares_terms,
                           terms[MODEL_SHARES], space->across_terms, terms[MODEL_VALUES]);
            model_head_into(space->reading, space->head_reading, width, context, sequence, head);
        }
    }
    model_quantize(space->reading_terms, terms[MODEL_READING], space->reading, space->spare);
    model_multiply(space->added, space->spare, space->reading_terms, terms[MODEL_READING],
                   block->read, terms[MODEL_READ]);
    float32_add(space->between, in, space->added, places * width);

    // The second half.
    float32_norm(space->given_again, space->scales_again, space->between, places, width);
    model_quantize(space->given_again_terms, terms[MODEL_GIVEN_AGAIN], space->given_again,
                   space->spare);
    model_multiply(space->hidden, space->spare, space->given_again_terms,
                   terms[MODEL_GIVEN_AGAIN], block->first, terms[MODEL_FIRST]);
    float32_square(space->squares, space->hidden, places * shape->hidden);
    model_quantize(space->squares_terms, terms[MODEL_SQUARES], space->squares, space->spare);
}

// One block: writes the vectors that come out of it for those that go in.
static void model_block_forward(float *out, const float *in, const struct model_shape *shape,
                                const struct model_block *block, struct model_space *space,
                                size_t sequences, size_t context)
{
    model_block_most(in, shape, block, space, sequences, context);
    model_multiply(space->added, space->spare, space->squares_terms,
                   shape->terms[MODEL_SQUARES], block->second, shape->terms[MODEL_SECOND]);
    float32_add(out, space->between, space->added, sequences * context * shape->width);
}

void model_forward(float *shares, float *vectors, const struct model *model,
                   const uint32_t *tokens, size_t sequences, size_t context, void *memory)
{
    const struct model_shape *const shape = &model->shape;
    const uint8_t *const terms = shape->terms;
    struct model_space space;

    assert(model_valid(model) && model_run_valid(sequences, context));
    model_lay(&space, shape, sequences, context, memory, false);

    const size_t places = sequences * context;
    const size_t width = shape->width;

    for (size_t place = 0; place < places; place++) {
        float *const vector = vectors + place * width;

        assert(tokens[place] < shape->tokens);
        for (size_t term = 0; term < terms[MODEL_EMBEDDING]; term++) {
            const struct nvfp4 one = model_vector(&model->embedding[term], tokens[place]);

            nvfp4_values(term == 0 ? vector : space.row, &one);
            if (term != 0) {
                float32_add(vector, vector, space.row, width);
            }
        }
    }
    for (size_t block = 0; block < shape->blocks; block++) {
        model_block_forward(vectors + (block + 1) * places * width,
                            vectors + block * places * width, shape, &model->blocks[block],
                            &space, sequences, context);
    }
    float32_norm(space.given, nullptr, vectors + shape->blocks * places * width, places, width);
    model_quantize(space.given_last_terms, terms[MODEL_GIVEN_LAST], space.given, space.spare);
    model_multiply(shares, space.spare, space.given_last_terms, terms[MODEL_GIVEN_LAST],
                   model->output, terms[MODEL_OUTPUT]);
    float32_softmax(shares, shares, places, shape->tokens, 0, false);
}

// The terms of a matrix of a model from its weights: the nearest matrix,
// by its vectors or such that its transpose is one as well, and as a
// second term such a matrix of what the first leaves.
static void model_set_matrix(struct nvfp4 *terms, size_t count, const float *weights,
                             float *rest, bool both_ways)
{
    for (size_t term = 0; term < count; term++) {
        const float *const from = term == 0 ? weights : rest;

        if (both_ways) {
            nvfp4_quantize_transposable(&terms[term], from);
        } else {
            nvfp4_quantize(&terms[term], from);
        }
        if (term + 1 < count) {
            model_rest(rest, weights, &terms[term]);
        }
    }
}

void model_set(struct model *model, const struct model_floats *weights, float *memory)
{
    const struct model_shape *const shape = &model->shape;
    const uint8_t *const terms = shape->terms;
    const size_t width = shape->width;

    assert(model_shape_valid(shape));
    assert(model_matrix_sized(model->embedding, terms[MODEL_EMBEDDING], shape->tokens, width));
    assert(model_matrix_sized(model->output, terms[MODEL_OUTPUT], shape->tokens, width));
    model_set_matrix(model->embedding, terms[MODEL_EMBEDDING], weights->embedding, memory, false);
    model_set_matrix(model->output, terms[MODEL_OUTPUT], weights->output, memory, true);
    for (size_t at = 0; at < shape->blocks; at++) {
        const struct model_block_floats *const from = &weights->blocks[at];
        struct model_block *const block = &model->blocks[at];

        assert(model_matrix_sized(block->query, terms[MODEL_QUERY], width, width));
        assert(model_matrix_sized(block->key, terms[MODEL_KEY], width, width));
        assert(model_matrix_sized(block->value, terms[MODEL_VALUE], width, width));
        assert(model_matrix_sized(block->read, terms[MODEL_READ], width, width));
        assert(model_matrix_sized(block->first, terms[MODEL_FIRST], shape->hidden, width));
        assert(model_matrix_sized(block->second, terms[MODEL_SECOND], width, shape->hidden));
        model_set_matrix(block->query, terms[MODEL_QUERY], from->query, memory, true);
        model_set_matrix(block->key, terms[MODEL_KEY], from->key, memory, true);
        model_set_matrix(block->value, terms[MODEL_VALUE], from->value, memory, true);
        model_set_matrix(block->read, terms[MODEL_READ], from->read, memory, true);
        model_set_matrix(block->first, terms[MODEL_FIRST], from->first, memory, true);
        model_set_matrix(block->second, terms[MODEL_SECOND], from->second, memory, true);
    }
}

// The way back.

// The number under which a gradient is quantized at random.
static uint64_t model_number(size_t block, size_t part, unsigned which)
{
    return (uint64_t)block << 40 | (uint64_t)part << 8 | which;
}

// The way back through the product of a matrix of the model with what it
// was given: writes the gradient of the matrix and that of what it was
// given, from the gradient of the product, which is `places` vectors of
// as many floats as the matrix has vectors. `number` is that of the
// gradient as it is, and the one after it that of it the other way round.
static void model_through(float *of_matrix, float *of_given, const float *gradient,
                          size_t places, const struct nvfp4 *given, size_t given_count,
                          const struct nvfp4 *matrix, size_t matrix_count,
                          struct model_space *space, size_t count,
                          const uint8_t key[static NVFP4_KEY_BYTES], uint64_t number)
{
    const size_t vectors = matrix->rows;
    const size_t length = matrix->length;

    // A weight is multiplied with one number of what was given, at every
    // place: its gradient is a product of vectors along the places.
    model_turn(space->turned, gradient, places, vectors);
    model_sizes(space->back_turned_terms, count, vectors, places);
    model_quantize_random(space->back_turned_terms, count, space->turned, space->spare, key,
                          number + 1);
    model_sizes(space->given_turned, given_count, length, places);
    for (size_t term = 0; term < given_count; term++) {
        nvfp4_transpose(&space->given_turned[term], &given[term]);
    }
    model_multiply(of_matrix, space->spare, space->back_turned_terms, count, space->given_turned,
                   given_count);
    // A number of what was given is multiplied with a weight of every
    // vector of the matrix: with a vector of the matrix the other way
    // round.
    model_sizes(space->back_terms, count, places, vectors);
    model_quantize_random(space->back_terms, count, gradient, space->spare, key, number);
    model_sizes(space->matrix_turned, matrix_count, length, vectors);
    for (size_t term = 0; term < matrix_count; term++) {
        nvfp4_transpose(&space->matrix_turned[term], &matrix[term]);
    }
    model_multiply(of_given, space->spare, space->back_terms, count, space->matrix_turned,
                   matrix_count);
}

// The way back through one head of one sequence, whose way forward is in
// the space: from the gradient of what all heads read to those of the
// queries, the keys and the values of the head, each written to its
// place among those of all heads.
static void model_head_back(struct model_space *space, const struct model_shape *shape,
                            size_t sequence, size_t head, size_t context,
                            const uint8_t key[static NVFP4_KEY_BYTES], uint64_t number)
{
    const uint8_t *const terms = shape->terms;
    const size_t count = terms[MODEL_GRADIENTS];
    const size_t width = shape->width;

    // What the head read at a place is its shares there times the values
    // of all places.
    model_head_of(space->head_back, space->back_part, width, context, sequence, head);
    model_sizes(space->back_terms, count, context, MODEL_HEAD);
    model_quantize_random(space->back_terms, count, space->head_back, space->spare, key, number);
    model_turn(space->turned, space->head_back, context, MODEL_HEAD);
    model_sizes(space->back_turned_terms, count, MODEL_HEAD, context);
    model_quantize_random(space->back_turned_terms, count, space->turned, space->spare, key,
                          number + 1);
    model_multiply(space->back_shares, space->spare, space->back_terms, count,
                   space->values_terms, terms[MODEL_VALUES]);
    for (size_t term = 0; term < terms[MODEL_SHARES]; term++) {
        nvfp4_transpose(&space->shares_turned[term], &space->shares_terms[term]);
    }
    model_multiply(space->head_back_values, space->spare, space->shares_turned,
                   terms[MODEL_SHARES], space->back_turned_terms, count);

    // The scores of a place for all places are its query times the keys.
    float32_softmax_back(space->back_shares, space->scores, space->back_shares, context, context,
                         -3, true);
    model_sizes(space->back_terms, count, context, context);
    model_quantize_random(space->back_terms, count, space->back_shares, space->spare, key,
                          number + 2);
    model_turn(space->turned, space->back_shares, context, context);
    model_sizes(space->back_turned_terms, count, context, context);
    model_quantize_random(space->back_turned_terms, count, space->turned, space->spare, key,
                          number + 3);
    for (size_t term = 0; term < terms[MODEL_KEYS]; term++) {
        nvfp4_transpose(&space->keys_turned[term], &space->keys_terms[term]);
    }
    model_multiply(space->head_back_queries, space->spare, space->back_terms, count,
                   space->keys_turned, terms[MODEL_KEYS]);
    for (size_t term = 0; term < terms[MODEL_QUERIES]; term++) {
        nvfp4_transpose(&space->queries_turned[term], &space->queries_terms[term]);
    }
    model_multiply(space->head_back_keys, space->spare, space->back_turned_terms, count,
                   space->queries_turned, terms[MODEL_QUERIES]);

    model_head_into(space->back_queries, space->head_back_queries, width, context, sequence, head);
    model_head_into(space->back_keys, space->head_back_keys, width, context, sequence, head);
    model_head_into(space->back_values, space->head_back_values, width, context, sequence, head);
}

// The way back through one block: writes the gradients of its six
// matrices, and over the gradient of the vectors that come out of it that
// of the vectors that go in.
static void model_block_back(const struct model_block_floats *gradients, float *back,
                             const float *in, const struct model_shape *shape,
                             const struct model_block *block, struct model_space *space,
                             size_t sequences, size_t context,
                             const uint8_t key[static NVFP4_KEY_BYTES], size_t at)
{
    const uint8_t *const terms = shape->terms;
    const size_t count = terms[MODEL_GRADIENTS];
    const size_t places = sequences * context;
    const size_t width = shape->width;
    const size_t heads = width / MODEL_HEAD;

    model_block_most(in, shape, block, space, sequences, context);

    // The second half.
    model_through(gradients->second, space->back_hidden, back, places, space->squares_terms,
                  terms[MODEL_SQUARES], block->second, terms[MODEL_SECOND], space, count, key,
                  model_number(at, 0, 0));
    float32_square_back(space->back_hidden, space->hidden, space->back_hidden,
                        places * shape->hidden);
    model_through(gradients->first, space->back_part, space->back_hidden, places,
                  space->given_again_terms, terms[MODEL_GIVEN_AGAIN], block->first,
                  terms[MODEL_FIRST], space, count, key, model_number(at, 0, 2));
    float32_norm_back(space->back_part, space->given_again, space->scales_again, space->back_part,
                      places, width);
    float32_add(space->back_between, back, space->back_part, places * width);

    // The first half.
    model_through(gradients->read, space->back_part, space->back_between, places,
                  space->reading_terms, terms[MODEL_READING], block->read, terms[MODEL_READ],
                  space, count, key, model_number(at, 0, 4));
    for (size_t sequence = 0; sequence < sequences; sequence++) {
        for (size_t head = 0; head < heads; head++) {
            model_head_shares(space, shape, sequence, head, context);
            model_head_back(space, shape, sequence, head, context, key,
                            model_number(at, sequence * heads + head + 1, 0));
        }
    }
    float32_turn(space->back_queries, space->back_queries, places, width, 0, context, true);
    float32_turn(space->back_keys, space->back_keys, places, width, 0, context, true);
    model_through(gradients->query, space->back_given, space->back_queries, places,
                  space->given_terms, terms[MODEL_GIVEN], block->query, terms[MODEL_QUERY], space,
                  count, key, model_number(at, 0, 6));
    model_through(gradients->key, space->back_part, space->back_keys, places, space->given_terms,
                  terms[MODEL_GIVEN], block->key, terms[MODEL_KEY], space, count, key,
                  model_number(at, 0, 8));
    float32_add(space->back_given, space->back_given, space->back_part, places * width);
    model_through(gradients->value, space->back_part, space->back_values, places,
                  space->given_terms, terms[MODEL_GIVEN], block->value, terms[MODEL_VALUE], space,
                  count, key, model_number(at, 0, 10));
    float32_add(space->back_given, space->back_given, space->back_part, places * width);
    float32_norm_back(space->back_given, space->given, space->scales, space->back_given, places,
                      width);
    float32_add(back, space->back_between, space->back_given, places * width);
}

void model_back(const struct model_floats *gradients, const struct model *model,
                const uint32_t *tokens, const uint32_t *targets, const float *shares,
                const float *vectors, size_t sequences, size_t context,
                const uint8_t key[static NVFP4_KEY_BYTES], void *memory)
{
    const struct model_shape *const shape = &model->shape;
    const uint8_t *const terms = shape->terms;
    const float less = -1;
    struct model_space space;

    assert(model_valid(model) && model_run_valid(sequences, context));
    model_lay(&space, shape, sequences, context, memory, true);

    const size_t places = sequences * context;
    const size_t width = shape->width;

    // The loss comes down with the share of the token that follows, and
    // goes up with every share of the place as the shares come to one:
    // by the scores, it changes as the shares less one at that token.
    memcpy(space.back_scores, shares, places * shape->tokens * sizeof(float));
    for (size_t place = 0; place < places; place++) {
        assert(targets[place] < shape->tokens);

        float *const share = &space.back_scores[place * shape->tokens + targets[place]];

        float32_add(share, share, &less, 1);
    }
    float32_norm(space.given, space.scales, vectors + shape->blocks * places * width, places,
                 width);
    model_quantize(space.given_last_terms, terms[MODEL_GIVEN_LAST], space.given, space.spare);
    model_through(gradients->output, space.back_part, space.back_scores, places,
                  space.given_last_terms, terms[MODEL_GIVEN_LAST], model->output,
                  terms[MODEL_OUTPUT], &space, terms[MODEL_GRADIENTS], key,
                  model_number(shape->blocks, 0, 0));
    float32_norm_back(space.back, space.given, space.scales, space.back_part, places, width);
    for (size_t block = shape->blocks; block-- > 0;) {
        model_block_back(&gradients->blocks[block], space.back, vectors + block * places * width,
                         shape, &model->blocks[block], &space, sequences, context, key, block);
    }
    // The vector of a token went into the first block wherever the token
    // stands.
    memset(gradients->embedding, 0, shape->tokens * width * sizeof(float));
    for (size_t place = 0; place < places; place++) {
        assert(tokens[place] < shape->tokens);

        float *const row = gradients->embedding + tokens[place] * width;

        float32_add(row, row, space.back + place * width, width);
    }
}
