// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Tests of the parts of model.c, which nothing outside that file can
// call. The answers of the two ways say that the parts work together;
// here each is held against what it is for: where the arrays of a run lie
// and that none of them reaches into the next, a block both ways with
// every array in memory of its own, a second term against the difference
// that the processor computes in doubles, a product of terms against the
// sums of the processor in the order that model.h gives, and the copies
// of a head against the places that they are to take. And of
// model_card.c: where the pieces of a run lie in the memory of a card, its
// two programs by their digests and by what is asked of a card for them,
// and a run with every piece in memory of its own.
//
// So this file is model.c and model_card.c with tests after them, and
// before them what stands in for a card where a test asks for that. The
// functions that the two offer are renamed here, to leave the names to
// the core that the other tests call.
#define model_shape_valid model_parts_shape_valid
#define model_valid model_parts_valid
#define model_forward_bytes model_parts_forward_bytes
#define model_forward model_parts_forward
#define model_set model_parts_set
#define model_back_bytes model_parts_back_bytes
#define model_back model_parts_back
#define model_card_bytes model_parts_card_bytes
#define model_card_floats_bytes model_parts_card_floats_bytes
#define model_card_lay model_parts_card_lay
#define model_card_floats_lay model_parts_card_floats_lay
#define model_card_set_bytes model_parts_card_set_bytes
#define model_card_set model_parts_card_set
#define model_card_forward_bytes model_parts_card_forward_bytes
#define model_card_forward model_parts_card_forward
#define model_card_back_bytes model_parts_card_back_bytes
#define model_card_back_spare model_parts_card_back_spare
#define model_card_back model_parts_card_back

#include "engine/card.h"
#include "engine/float32_card.h"
#include "engine/nvfp4_card.h"

#include <assert.h>
#include <string.h>

// What model_card.c asks of a card goes through the functions below: the
// programs of the two files that it builds on, the bytes that it writes
// to a card itself, and the runs of its own two programs. Each leaves the
// call to the card, unless a test has them answer in its place: the
// first so many calls with true and every later one with false, as by a
// card that fails there. And where a test notes the runs of the model's
// own programs, those are noted and answered as it says.
static struct {
    bool on;
    size_t good;
    size_t calls;
} stood;

enum : size_t { NOTED_MAX = 4 };

struct noted_run {
    struct card *card;
    const struct card_program *program;
    const char *entry;
    size_t blocks;
    size_t threads;
    uint64_t parameters[CARD_PARAMETERS];
    size_t count;
};

static struct {
    bool on;
    bool answer;
    size_t calls;
    struct noted_run runs[NOTED_MAX];
} noted;

// Whether a call is answered here, and with what.
static bool stand_in(struct card *card, bool *answer)
{
    if (!stood.on) {
        return false;
    }
    *answer = stood.calls++ < stood.good;
    if (!*answer) {
        card->failure = 7;
    }
    return true;
}

static bool model_parts_card_run(struct card *card, const struct card_program *program,
                                 const char *entry, size_t blocks, size_t threads,
                                 const uint64_t *parameters, size_t count)
{
    bool answer;

    if (stand_in(card, &answer)) {
        return answer;
    }
    if (!noted.on) {
        return card_run(card, program, entry, blocks, threads, parameters, count);
    }
    assert(count <= CARD_PARAMETERS && noted.calls < NOTED_MAX);
    struct noted_run *const run = &noted.runs[noted.calls++];

    run->card = card;
    run->program = program;
    run->entry = entry;
    run->blocks = blocks;
    run->threads = threads;
    run->count = count;
    memset(run->parameters, 0x5c, sizeof run->parameters);
    memcpy(run->parameters, parameters, count * sizeof parameters[0]);
    return noted.answer;
}

static bool model_parts_card_write(struct card *card, struct card_memory to, const void *from,
                                   size_t bytes)
{
    bool answer;

    return stand_in(card, &answer) ? answer : card_write(card, to, from, bytes);
}

static bool model_parts_add(struct card *card, struct card_memory sums, struct card_memory a,
                            struct card_memory b, size_t count)
{
    bool answer;

    return stand_in(card, &answer) ? answer : float32_card_add(card, sums, a, b, count);
}

static bool model_parts_square(struct card *card, struct card_memory squares,
                               struct card_memory values, size_t count)
{
    bool answer;

    return stand_in(card, &answer) ? answer : float32_card_square(card, squares, values, count);
}

static bool model_parts_square_back(struct card *card, struct card_memory back,
                                    struct card_memory values, struct card_memory gradients,
                                    size_t count)
{
    bool answer;

    return stand_in(card, &answer)
               ? answer
               : float32_card_square_back(card, back, values, gradients, count);
}

static bool model_parts_add_at(struct card *card, struct card_memory floats,
                               struct card_memory at, size_t rows, size_t length, float value)
{
    bool answer;

    return stand_in(card, &answer) ? answer
                                   : float32_card_add_at(card, floats, at, rows, length, value);
}

static bool model_parts_add_rows(struct card *card, struct card_memory sums,
                                 struct card_memory values, struct card_memory order,
                                 struct card_memory starts, size_t rows, size_t length,
                                 size_t added)
{
    bool answer;

    return stand_in(card, &answer)
               ? answer
               : float32_card_add_rows(card, sums, values, order, starts, rows, length, added);
}

static bool model_parts_norm(struct card *card, struct card_memory normed,
                             struct card_memory scales, struct card_memory values, size_t rows,
                             size_t length)
{
    bool answer;

    return stand_in(card, &answer) ? answer
                                   : float32_card_norm(card, normed, scales, values, rows, length);
}

static bool model_parts_norm_back(struct card *card, struct card_memory back,
                                  struct card_memory normed, struct card_memory scales,
                                  struct card_memory gradients, size_t rows, size_t length)
{
    bool answer;

    return stand_in(card, &answer)
               ? answer
               : float32_card_norm_back(card, back, normed, scales, gradients, rows, length);
}

static bool model_parts_turn(struct card *card, struct card_memory turned,
                             struct card_memory values, size_t rows, size_t length,
                             uint64_t first, size_t period, bool back)
{
    bool answer;

    return stand_in(card, &answer)
               ? answer
               : float32_card_turn(card, turned, values, rows, length, first, period, back);
}

static bool model_parts_softmax(struct card *card, struct card_memory shares,
                                struct card_memory scores, size_t rows, size_t length, int power,
                                bool causal)
{
    bool answer;

    return stand_in(card, &answer)
               ? answer
               : float32_card_softmax(card, shares, scores, rows, length, power, causal);
}

static bool model_parts_softmax_back(struct card *card, struct card_memory back,
                                     struct card_memory shares, struct card_memory gradients,
                                     size_t rows, size_t length, int power, bool causal)
{
    bool answer;

    return stand_in(card, &answer) ? answer
                                   : float32_card_softmax_back(card, back, shares, gradients, rows,
                                                               length, power, causal);
}

static bool model_parts_products(struct card *card, struct card_memory product,
                                 const struct nvfp4_card_matrices *a,
                                 const struct nvfp4_card_matrices *b)
{
    bool answer;

    return stand_in(card, &answer) ? answer : nvfp4_card_products(card, product, a, b);
}

static bool model_parts_exponents(struct card *card, struct card_memory exponents,
                                  struct card_memory values, size_t count, size_t floats,
                                  struct card_memory spare)
{
    bool answer;

    return stand_in(card, &answer)
               ? answer
               : nvfp4_card_exponents(card, exponents, values, count, floats, spare);
}

static bool model_parts_quantize(struct card *card, const struct nvfp4_card_matrices *to,
                                 struct card_memory values, bool turned)
{
    bool answer;

    return stand_in(card, &answer) ? answer : nvfp4_card_quantize(card, to, values, turned);
}

static bool model_parts_quantize_transposable(struct card *card,
                                              const struct nvfp4_card_matrices *to,
                                              struct card_memory values)
{
    bool answer;

    return stand_in(card, &answer) ? answer
                                   : nvfp4_card_quantize_transposable(card, to, values);
}

static bool model_parts_quantize_random(struct card *card, const struct nvfp4_card_matrices *to,
                                        struct card_memory values, bool turned,
                                        const uint8_t key[static NVFP4_KEY_BYTES],
                                        uint64_t number, uint64_t step)
{
    bool answer;

    return stand_in(card, &answer)
               ? answer
               : nvfp4_card_quantize_random(card, to, values, turned, key, number, step);
}

static bool model_parts_transpose(struct card *card, const struct nvfp4_card_matrices *to,
                                  const struct nvfp4_card_matrices *from)
{
    bool answer;

    return stand_in(card, &answer) ? answer : nvfp4_card_transpose(card, to, from);
}

static bool model_parts_values(struct card *card, struct card_memory values,
                               const struct nvfp4_card_matrices *from, bool turned)
{
    bool answer;

    return stand_in(card, &answer) ? answer : nvfp4_card_values(card, values, from, turned);
}

static bool model_parts_values_of(struct card *card, struct card_memory values,
                                  const struct nvfp4_card_matrices *from,
                                  struct card_memory which, size_t chosen)
{
    bool answer;

    return stand_in(card, &answer) ? answer
                                   : nvfp4_card_values_of(card, values, from, which, chosen);
}

#define card_run model_parts_card_run
#define card_write model_parts_card_write
#define float32_card_add model_parts_add
#define float32_card_square model_parts_square
#define float32_card_square_back model_parts_square_back
#define float32_card_add_at model_parts_add_at
#define float32_card_add_rows model_parts_add_rows
#define float32_card_norm model_parts_norm
#define float32_card_norm_back model_parts_norm_back
#define float32_card_turn model_parts_turn
#define float32_card_softmax model_parts_softmax
#define float32_card_softmax_back model_parts_softmax_back
#define nvfp4_card_products model_parts_products
#define nvfp4_card_exponents model_parts_exponents
#define nvfp4_card_quantize model_parts_quantize
#define nvfp4_card_quantize_transposable model_parts_quantize_transposable
#define nvfp4_card_quantize_random model_parts_quantize_random
#define nvfp4_card_transpose model_parts_transpose
#define nvfp4_card_values model_parts_values
#define nvfp4_card_values_of model_parts_values_of

#include "engine/model.c"
#include "engine/model_card.c"

#undef card_run
#undef card_write
#undef float32_card_add
#undef float32_card_square
#undef float32_card_square_back
#undef float32_card_add_at
#undef float32_card_add_rows
#undef float32_card_norm
#undef float32_card_norm_back
#undef float32_card_turn
#undef float32_card_softmax
#undef float32_card_softmax_back
#undef nvfp4_card_products
#undef nvfp4_card_exponents
#undef nvfp4_card_quantize
#undef nvfp4_card_quantize_transposable
#undef nvfp4_card_quantize_random
#undef nvfp4_card_transpose
#undef nvfp4_card_values
#undef nvfp4_card_values_of

#include "crypto/bytes.h"
#include "crypto/keccak.h"
#include "engine/cuda/ptx.h"
#include "engine/vulkan/spirv.h"
#include "test/check.h"
#include "test/suites.h"

#include <stdlib.h>

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

enum : uint8_t { UNWRITTEN = 0x5c };

static uint32_t bits_of(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof bits);
    return bits;
}

// Memory of the tests, which is there or the tests end.
static void *taken(size_t bytes)
{
    void *const memory = malloc(bytes);

    if (memory == nullptr) {
        abort();
    }
    return memory;
}

// Floats that are the same in every run: whole numbers of 16 bits from
// SHAKE256 over a label and a byte, with a sign, times a power of two that
// goes through `sizes` of them from 2^-23 on, 64 floats at each.
static void draw(float *values, size_t count, uint8_t number, size_t sizes)
{
    static const char label[] = "ResonanceNet model test parts";
    uint8_t *const stream = taken(2 * count);
    uint8_t input[sizeof label];

    memcpy(input, label, sizeof label - 1);
    input[sizeof label - 1] = number;
    shake256(stream, 2 * count, input, sizeof input);
    for (size_t i = 0; i < count; i++) {
        const int whole = (int)((uint32_t)stream[2 * i] | (uint32_t)stream[2 * i + 1] << 8);

        values[i] = (float)(whole - 32768) * (0x1p-23f * (float)(1u << (i / 64 % sizes)));
    }
    free(stream);
}

// The sizes that are given and those that are not.
static void test_sizes(void)
{
    CHECK(model_size_valid(64, 64) && model_size_valid(128, 192) && model_size_valid(192, 192));
    CHECK(!model_size_valid(0, 64) && !model_size_valid(65, 128) && !model_size_valid(63, 128));
    CHECK(!model_size_valid(128, 64) && !model_size_valid(256, 192));
    CHECK(model_larger(3, 5) == 5 && model_larger(5, 3) == 5 && model_larger(4, 4) == 4);
    CHECK(model_run_valid(1, 64) && model_run_valid(8192, 64) && model_run_valid(1, 524288));
    CHECK(model_run_valid(2, 262144) && !model_run_valid(3, 262144));
    CHECK(!model_run_valid(0, 64) && !model_run_valid(1, 0) && !model_run_valid(1, 100));
    CHECK(!model_run_valid(8193, 64) && !model_run_valid(1, 524288 + 64));
    // Sequences whose places are a number of fewer bits.
    CHECK(!model_run_valid(SIZE_MAX / 64 + 2, 64) && !model_run_valid(SIZE_MAX, 128));
}

// Memory is given out in the order in which it is asked for, each piece
// at a multiple of 64 bytes, and without memory the pieces are counted.
static void test_take(void)
{
    static uint8_t bytes[16384];
    struct model_memory memory = {bytes, 0};
    struct model_memory none = {nullptr, 0};
    struct nvfp4 terms[MODEL_TERMS_MAX] = {{.rows = 7}, {.rows = 7}};

    CHECK(model_take(&memory, 1) == bytes && memory.taken == 64);
    CHECK(model_take(&memory, 64) == bytes + 64 && memory.taken == 128);
    CHECK(model_take(&memory, 0) == bytes + 128 && memory.taken == 128);
    CHECK(model_take(&memory, 65) == bytes + 128 && memory.taken == 256);
    CHECK(model_take_floats(&memory, 17) == (float *)(void *)(bytes + 256) && memory.taken == 384);
    CHECK(model_take(&none, 100) == nullptr && none.taken == 128);
    CHECK(model_take_floats(&none, 16) == nullptr && none.taken == 192);

    // The matrices of a place: their two arrays each, of the sizes that
    // the format gives them, and no more matrices than terms.
    memory = (struct model_memory){bytes, 0};
    model_take_terms(&memory, terms, 1, 64, 128);
    CHECK(terms[0].rows == 64 && terms[0].length == 128 && terms[1].rows == 7);
    CHECK(terms[0].elements == bytes && terms[0].scales == bytes + 4096 && memory.taken == 4608);
    memory = (struct model_memory){bytes, 64};
    model_take_terms(&memory, terms, 2, 128, 64);
    CHECK(terms[0].rows == 128 && terms[0].length == 64);
    CHECK(terms[1].rows == 128 && terms[1].length == 64);
    CHECK(terms[0].elements == bytes + 64 && terms[0].scales == bytes + 64 + 4096);
    CHECK(terms[1].elements == bytes + 64 + 4608 && terms[1].scales == bytes + 64 + 8704);
    CHECK(memory.taken == 64 + 2 * 4608);
}

// An array of a run: where it lies and how many bytes it is to have.
struct span {
    const uint8_t *at;
    size_t bytes;
};

// What the spare floats of the way forward are to have room for, by the
// kinds that have two terms: the largest product with more terms than
// one, and the largest place with a second term. Written out here from
// the steps of model.h.
enum size_kind { NONE, WIDE, HIDDEN, SQUARE, HEAD, TOKENS };

static const struct {
    enum size_kind product;
    enum size_kind place;
} needs[MODEL_KINDS] = {
    [MODEL_EMBEDDING] = {NONE, NONE},   [MODEL_QUERY] = {WIDE, NONE},
    [MODEL_KEY] = {WIDE, NONE},         [MODEL_VALUE] = {WIDE, NONE},
    [MODEL_READ] = {WIDE, NONE},        [MODEL_FIRST] = {HIDDEN, NONE},
    [MODEL_SECOND] = {WIDE, NONE},      [MODEL_OUTPUT] = {TOKENS, NONE},
    [MODEL_GIVEN] = {WIDE, WIDE},       [MODEL_QUERIES] = {SQUARE, HEAD},
    [MODEL_KEYS] = {SQUARE, HEAD},      [MODEL_SHARES] = {HEAD, SQUARE},
    [MODEL_VALUES] = {HEAD, HEAD},      [MODEL_READING] = {WIDE, WIDE},
    [MODEL_GIVEN_AGAIN] = {HIDDEN, WIDE}, [MODEL_SQUARES] = {WIDE, HIDDEN},
    [MODEL_GIVEN_LAST] = {TOKENS, WIDE}, [MODEL_GRADIENTS] = {NONE, NONE},
};

static size_t larger(size_t a, size_t b)
{
    return a > b ? a : b;
}

// The floats that the arrays of a run have, by their kinds; its spare
// floats; and for the way back the most numbers of a gradient, of a
// matrix of the model and of what a matrix was given, and the most terms
// of any kind.
struct sizes {
    size_t of[TOKENS + 1];
    size_t places;
    size_t spare;
    size_t gradient;
    size_t matrix;
    size_t given;
    size_t most;
};

static struct sizes sizes_of(const struct model_shape *shape, size_t sequences, size_t context,
                             bool back)
{
    const size_t places = sequences * context;
    struct sizes sizes = {
        .of = {
            [NONE] = 0,
            [WIDE] = places * shape->width,
            [HIDDEN] = places * shape->hidden,
            [SQUARE] = context * context,
            [HEAD] = context * MODEL_HEAD,
            [TOKENS] = places * shape->tokens,
        },
        .places = places,
        .most = 1,
    };

    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        if (shape->terms[kind] > 1) {
            sizes.spare = larger(sizes.spare, sizes.of[needs[kind].product]);
            sizes.spare = larger(sizes.spare, sizes.of[needs[kind].place]);
            sizes.most = 2;
        }
    }
    sizes.gradient = larger(larger(sizes.of[WIDE], sizes.of[HIDDEN]),
                            larger(sizes.of[TOKENS], sizes.of[SQUARE]));
    sizes.matrix = shape->width * larger(larger(shape->width, shape->hidden), shape->tokens);
    sizes.given = larger(sizes.of[WIDE], sizes.of[HIDDEN]);
    // On the way back a second term of any kind makes the spare floats
    // as many as the largest gradient and the largest matrix.
    if (back && sizes.most > 1) {
        sizes.spare = larger(sizes.spare, larger(sizes.gradient, sizes.matrix));
    }
    return sizes;
}

// A field of the space of a run: an array of floats, or the matrices of
// the terms of a place, with what it is to have room for.
struct field {
    float **floats;
    struct nvfp4 *terms;
    size_t count;
    size_t rows;
    size_t length;
};

enum : size_t { FIELDS_MAX = 64 };

static size_t field_floats(struct field *fields, size_t count, float **floats, size_t room)
{
    fields[count] = (struct field){.floats = floats, .count = room};
    return count + 1;
}

static size_t field_terms(struct field *fields, size_t count, struct nvfp4 *terms, size_t room,
                          size_t rows, size_t length)
{
    fields[count] = (struct field){.terms = terms, .count = room, .rows = rows, .length = length};
    return count + 1;
}

// Matrices that are to hold others of several sizes: so many numbers.
static size_t field_room(struct field *fields, size_t count, struct nvfp4 *terms, size_t room,
                         size_t numbers)
{
    return field_terms(fields, count, terms, room, numbers / MODEL_HEAD, MODEL_HEAD);
}

// The fields of a space in the order in which a run lays them out: those
// of the way forward, and with `back` those of the way back behind them.
// Written out here from the steps of model.h.
static size_t fields_of(struct field *fields, struct model_space *space,
                        const struct model_shape *shape, size_t sequences, size_t context,
                        bool back)
{
    const struct sizes sizes = sizes_of(shape, sequences, context, back);
    const uint8_t *const terms = shape->terms;
    const size_t places = sizes.places;
    const size_t wide = sizes.of[WIDE];
    const size_t hidden = sizes.of[HIDDEN];
    const size_t head = sizes.of[HEAD];
    const size_t square = sizes.of[SQUARE];
    size_t count = 0;

    count = field_floats(fields, count, &space->given, wide);
    count = field_floats(fields, count, &space->queries, wide);
    count = field_floats(fields, count, &space->keys, wide);
    count = field_floats(fields, count, &space->values, wide);
    count = field_floats(fields, count, &space->reading, wide);
    count = field_floats(fields, count, &space->between, wide);
    count = field_floats(fields, count, &space->given_again, wide);
    count = field_floats(fields, count, &space->scales, places);
    count = field_floats(fields, count, &space->scales_again, places);
    count = field_floats(fields, count, &space->added, wide);
    count = field_floats(fields, count, &space->hidden, hidden);
    count = field_floats(fields, count, &space->squares, hidden);
    count = field_floats(fields, count, &space->head_queries, head);
    count = field_floats(fields, count, &space->head_keys, head);
    count = field_floats(fields, count, &space->head_values, head);
    count = field_floats(fields, count, &space->head_reading, head);
    count = field_floats(fields, count, &space->scores, square);
    count = field_floats(fields, count, &space->row, shape->width);
    count = field_floats(fields, count, &space->spare, sizes.spare);
    count = field_terms(fields, count, space->given_terms, terms[MODEL_GIVEN], places,
                        shape->width);
    count = field_terms(fields, count, space->queries_terms, terms[MODEL_QUERIES], context,
                        MODEL_HEAD);
    count = field_terms(fields, count, space->keys_terms, terms[MODEL_KEYS], context, MODEL_HEAD);
    count = field_terms(fields, count, space->shares_terms, terms[MODEL_SHARES], context, context);
    count = field_terms(fields, count, space->values_terms, terms[MODEL_VALUES], context,
                        MODEL_HEAD);
    count = field_terms(fields, count, space->across_terms, terms[MODEL_VALUES], MODEL_HEAD,
                        context);
    count = field_terms(fields, count, space->reading_terms, terms[MODEL_READING], places,
                        shape->width);
    count = field_terms(fields, count, space->given_again_terms, terms[MODEL_GIVEN_AGAIN], places,
                        shape->width);
    count = field_terms(fields, count, space->squares_terms, terms[MODEL_SQUARES], places,
                        shape->hidden);
    count = field_terms(fields, count, space->given_last_terms, terms[MODEL_GIVEN_LAST], places,
                        shape->width);
    if (!back) {
        return count;
    }
    count = field_floats(fields, count, &space->back, wide);
    count = field_floats(fields, count, &space->back_between, wide);
    count = field_floats(fields, count, &space->back_part, wide);
    count = field_floats(fields, count, &space->back_queries, wide);
    count = field_floats(fields, count, &space->back_keys, wide);
    count = field_floats(fields, count, &space->back_values, wide);
    count = field_floats(fields, count, &space->back_given, wide);
    count = field_floats(fields, count, &space->back_hidden, hidden);
    count = field_floats(fields, count, &space->back_scores, sizes.of[TOKENS]);
    count = field_floats(fields, count, &space->head_back, head);
    count = field_floats(fields, count, &space->head_back_queries, head);
    count = field_floats(fields, count, &space->head_back_keys, head);
    count = field_floats(fields, count, &space->head_back_values, head);
    count = field_floats(fields, count, &space->back_shares, square);
    count = field_floats(fields, count, &space->turned, sizes.gradient);
    count = field_room(fields, count, space->back_terms, terms[MODEL_GRADIENTS], sizes.gradient);
    count = field_room(fields, count, space->back_turned_terms, terms[MODEL_GRADIENTS],
                       sizes.gradient);
    count = field_room(fields, count, space->matrix_turned, sizes.most, sizes.matrix);
    count = field_room(fields, count, space->given_turned, sizes.most, sizes.given);
    count = field_terms(fields, count, space->queries_turned, terms[MODEL_QUERIES], MODEL_HEAD,
                        context);
    count = field_terms(fields, count, space->keys_turned, terms[MODEL_KEYS], MODEL_HEAD, context);
    count = field_terms(fields, count, space->shares_turned, terms[MODEL_SHARES], context,
                        context);
    assert(count <= FIELDS_MAX);
    return count;
}

// The arrays of a run of a shape, on the way forward or on both ways:
// each of the size that the steps of model.h take, at a multiple of 64
// bytes, within the bytes that are counted, and none in another.
static void check_laid(const struct model_shape *shape, size_t sequences, size_t context,
                       bool back)
{
    const size_t bytes = back ? model_back_bytes(shape, sequences, context)
                              : model_forward_bytes(shape, sequences, context);
    uint8_t *const memory = taken(bytes);
    struct model_space space;
    struct model_space counted;
    struct field fields[FIELDS_MAX];
    struct span spans[2 * MODEL_TERMS_MAX * FIELDS_MAX];
    size_t count = 0;
    bool right = true;

    memset(&space, UNWRITTEN, sizeof space);
    memset(&counted, UNWRITTEN, sizeof counted);
    CHECK(model_lay(&space, shape, sequences, context, memory, back) == bytes);
    CHECK(model_lay(&counted, shape, sequences, context, nullptr, back) == bytes);

    const size_t fields_count = fields_of(fields, &space, shape, sequences, context, back);

    for (size_t i = 0; i < fields_count; i++) {
        const struct field *const field = &fields[i];

        if (field->floats != nullptr) {
            spans[count++] = (struct span){(const uint8_t *)(const void *)*field->floats,
                                           field->count * sizeof(float)};
        }
        for (size_t term = 0; field->terms != nullptr && term < field->count; term++) {
            const struct nvfp4 *const matrix = &field->terms[term];

            right &= matrix->rows == field->rows && matrix->length == field->length;
            spans[count++] = (struct span){matrix->elements, field->rows * field->length / 2};
            spans[count++] = (struct span){matrix->scales, field->rows * field->length / 16};
        }
    }
    CHECK(right);

    // The arrays lie one after another, in the order in which they were
    // asked for here: each begins no earlier than the one before it ends,
    // and the last ends within the memory.
    right = spans[0].at == memory;
    for (size_t i = 0; i < count; i++) {
        const uint8_t *const end = i + 1 < count ? spans[i + 1].at : memory + bytes;

        right &= (size_t)(spans[i].at - memory) % 64 == 0;
        right &= spans[i].at >= memory && spans[i].at + spans[i].bytes <= end;
        // No more than the 63 bytes that bring the next to its place are
        // left between two.
        right &= (size_t)(end - spans[i].at) < spans[i].bytes + 64;
    }
    CHECK(right);
    free(memory);
}

static void test_laid(void)
{
    // Sizes that all differ: of the arrays for the places, for what is
    // between the two matrices, for a head, for the scores of a head and
    // for those of the tokens.
    struct model_shape shape = {.tokens = 448, .width = 128, .hidden = 320, .blocks = 3};
    // And sizes in another order: there what is between the two matrices
    // and the scores of the tokens take less than the vectors, here more.
    const struct model_shape other = {.tokens = 64, .width = 192, .hidden = 64, .blocks = 1};
    struct model_shape smallest = other;

    // One term for every kind, two for every kind, and two for one kind
    // at a time, which no other kind is to be taken for: on the way
    // forward and on both ways.
    for (size_t two = 0; two <= MODEL_KINDS + 1; two++) {
        for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
            shape.terms[kind] = (uint8_t)(two == MODEL_KINDS + 1 || two == kind ? 2 : 1);
        }
        memcpy(smallest.terms, shape.terms, sizeof smallest.terms);
        for (size_t back = 0; back < 2; back++) {
            check_laid(&shape, 2, 192, back != 0);
            check_laid(&smallest, 5, 128, back != 0);
            check_laid(&smallest, 1, 64, back != 0);
        }
    }
    // The smallest shape, and one whose matrices are larger than what a
    // run of one sequence has for its places.
    smallest.width = 64;
    check_laid(&smallest, 1, 64, false);
    check_laid(&smallest, 1, 64, true);
    // A context whose scores for a head are the largest gradient.
    check_laid(&smallest, 1, 192, true);
    smallest.hidden = 448;
    smallest.tokens = 320;
    check_laid(&smallest, 1, 64, true);

    // The bytes of a shape that are no member of it count for nothing: a
    // shape with all of them set, and then every member as before, takes
    // the same bytes both ways.
    struct model_shape filled;

    memset(&filled, 0xff, sizeof filled);
    filled.tokens = smallest.tokens;
    filled.width = smallest.width;
    filled.hidden = smallest.hidden;
    filled.blocks = smallest.blocks;
    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        filled.terms[kind] = 1;
        smallest.terms[kind] = 1;
    }
    CHECK(model_forward_bytes(&filled, 1, 64) == model_forward_bytes(&smallest, 1, 64));
    CHECK(model_back_bytes(&filled, 1, 64) == model_back_bytes(&smallest, 1, 64));
}

enum : size_t { ROWS = 128, LENGTH = 192, FLOATS = ROWS * LENGTH };

// A matrix of ROWS vectors of LENGTH, in memory of its own, with a byte
// before and after each of its arrays that nothing is to write.
static struct nvfp4 fresh_matrix(size_t rows, size_t length)
{
    uint8_t *const elements = taken(nvfp4_elements_bytes(rows, length) + 2);
    uint8_t *const scales = taken(nvfp4_scales_bytes(rows, length) + 2);

    memset(elements, UNWRITTEN, nvfp4_elements_bytes(rows, length) + 2);
    memset(scales, UNWRITTEN, nvfp4_scales_bytes(rows, length) + 2);
    return (struct nvfp4){
        .elements = elements + 1, .scales = scales + 1, .rows = rows, .length = length};
}

static bool matrix_kept(const struct nvfp4 *matrix)
{
    const size_t elements = nvfp4_elements_bytes(matrix->rows, matrix->length);
    const size_t scales = nvfp4_scales_bytes(matrix->rows, matrix->length);

    return matrix->elements[-1] == UNWRITTEN && matrix->elements[elements] == UNWRITTEN &&
           matrix->scales[-1] == UNWRITTEN && matrix->scales[scales] == UNWRITTEN;
}

static void free_matrix(struct nvfp4 *matrix)
{
    free(matrix->elements - 1);
    free(matrix->scales - 1);
}

static bool same_matrix(const struct nvfp4 *a, const struct nvfp4 *b)
{
    return a->rows == b->rows && a->length == b->length && a->exponent == b->exponent &&
           memcmp(a->elements, b->elements, nvfp4_elements_bytes(a->rows, a->length)) == 0 &&
           memcmp(a->scales, b->scales, nvfp4_scales_bytes(a->rows, a->length)) == 0;
}

// The terms of a place.
static void test_quantize(void)
{
    float *const values = taken(FLOATS * sizeof(float));
    float *const rest = taken((FLOATS + 1) * sizeof(float));
    float *const first_values = taken(FLOATS * sizeof(float));
    float *const second_values = taken(FLOATS * sizeof(float));
    float *const left = taken(FLOATS * sizeof(float));
    struct nvfp4 terms[2] = {fresh_matrix(ROWS, LENGTH), fresh_matrix(ROWS, LENGTH)};
    struct nvfp4 nearest = fresh_matrix(ROWS, LENGTH);
    struct nvfp4 of_rest = fresh_matrix(ROWS, LENGTH);

    for (uint8_t number = 1; number <= 3; number++) {
        double before = 0;
        double after = 0;
        bool right = true;

        draw(values, FLOATS, number, 16);
        if (number == 3) {
            // Vectors of zeros among the others, and zeros in a vector.
            memset(values + 3 * LENGTH, 0, 70 * LENGTH * sizeof(float));
            values[0] = values[100 * LENGTH + 5] = 0;
        }
        nvfp4_quantize_transposable(&nearest, values);

        // One term is the nearest matrix, and nothing else is written.
        memset(rest, UNWRITTEN, (FLOATS + 1) * sizeof(float));
        memset(terms[0].elements, UNWRITTEN, nvfp4_elements_bytes(ROWS, LENGTH));
        memset(terms[1].elements, UNWRITTEN, nvfp4_elements_bytes(ROWS, LENGTH));
        memset(terms[1].scales, UNWRITTEN, nvfp4_scales_bytes(ROWS, LENGTH));
        terms[1].exponent = 77;
        model_quantize(terms, 1, values, rest);
        CHECK(same_matrix(&terms[0], &nearest) && terms[1].exponent == 77);
        CHECK(all_bytes(terms[1].elements, nvfp4_elements_bytes(ROWS, LENGTH), UNWRITTEN));
        CHECK(all_bytes(terms[1].scales, nvfp4_scales_bytes(ROWS, LENGTH), UNWRITTEN));
        CHECK(all_bytes((const uint8_t *)(const void *)rest, (FLOATS + 1) * sizeof(float),
                        UNWRITTEN));

        // Two terms: the first is that matrix again, and the second the
        // nearest matrix of what the first leaves, which is exact as a
        // double and which the processor rounds to a float as float32.h
        // does. Nothing is written beyond the floats of the place.
        memset(terms[0].elements, UNWRITTEN, nvfp4_elements_bytes(ROWS, LENGTH));
        model_quantize(terms, 2, values, rest);
        CHECK(same_matrix(&terms[0], &nearest));
        CHECK(all_bytes((const uint8_t *)(const void *)(rest + FLOATS), sizeof(float), UNWRITTEN));
        nvfp4_values(first_values, &terms[0]);
        for (size_t i = 0; i < FLOATS; i++) {
            volatile double difference = (double)values[i] - (double)first_values[i];
            volatile float rounded = (float)difference;

            left[i] = rounded;
            right &= bits_of(rest[i]) == bits_of(rounded) || (rounded == 0 && rest[i] == 0);
        }
        CHECK(right);
        nvfp4_quantize_transposable(&of_rest, left);
        CHECK(same_matrix(&terms[1], &of_rest));
        // With the second term the floats are nearer than with the first
        // alone: the squares of what is left come to less than a tenth.
        nvfp4_values(second_values, &terms[1]);
        for (size_t i = 0; i < FLOATS; i++) {
            const double one = (double)values[i] - (double)first_values[i];
            const double both = one - (double)second_values[i];

            before += one * one;
            after += both * both;
        }
        CHECK(before > 0 && after < before / 10);
        CHECK(matrix_kept(&terms[0]) && matrix_kept(&terms[1]));
    }

    // Floats that are all zero: two matrices of zeros.
    memset(values, 0, FLOATS * sizeof(float));
    model_quantize(terms, 2, values, rest);
    nvfp4_values(first_values, &terms[0]);
    nvfp4_values(second_values, &terms[1]);
    CHECK(all_bytes((const uint8_t *)(const void *)first_values, FLOATS * sizeof(float), 0));
    CHECK(all_bytes((const uint8_t *)(const void *)second_values, FLOATS * sizeof(float), 0));

    free_matrix(&terms[0]);
    free_matrix(&terms[1]);
    free_matrix(&nearest);
    free_matrix(&of_rest);
    free(values);
    free(rest);
    free(first_values);
    free(second_values);
    free(left);
}

// The sum of two floats as the processor adds them, which is to the
// nearest float as float32.h adds, for floats that are not at its limits.
static float added(float a, float b)
{
    volatile float sum = a + b;

    return sum;
}

// The product of two places.
static void test_multiply(void)
{
    enum : size_t { A_ROWS = 64, B_ROWS = 128, LONG = 64, SUMS = A_ROWS * B_ROWS };
    float *const values = taken(B_ROWS * LONG * sizeof(float));
    float *const product = taken((SUMS + 1) * sizeof(float));
    float *const other = taken((SUMS + 1) * sizeof(float));
    float *const pairs = taken(4 * SUMS * sizeof(float));
    struct nvfp4 a[2] = {fresh_matrix(A_ROWS, LONG), fresh_matrix(A_ROWS, LONG)};
    struct nvfp4 b[2] = {fresh_matrix(B_ROWS, LONG), fresh_matrix(B_ROWS, LONG)};

    // Four matrices of other floats each, and their four products. The
    // second terms are smaller, as what a first term leaves is: by 2^5 and
    // by 2^9, so that the four products count in four units, their sums
    // are rounded, and the order of the additions shows.
    for (uint8_t i = 0; i < 2; i++) {
        draw(values, A_ROWS * LONG, (uint8_t)(10 + i), 1);
        for (size_t at = 0; at < A_ROWS * LONG; at++) {
            values[at] *= i == 0 ? 1 : 0x1p-5f;
        }
        nvfp4_quantize_transposable(&a[i], values);
        draw(values, B_ROWS * LONG, (uint8_t)(20 + i), 1);
        for (size_t at = 0; at < B_ROWS * LONG; at++) {
            values[at] *= i == 0 ? 1 : 0x1p-9f;
        }
        nvfp4_quantize_transposable(&b[i], values);
    }
    for (size_t pair = 0; pair < 4; pair++) {
        nvfp4_product(pairs + pair * SUMS, &a[pair / 2], &b[pair % 2]);
    }

    for (size_t a_count = 1; a_count <= 2; a_count++) {
        for (size_t b_count = 1; b_count <= 2; b_count++) {
            bool right = true;

            memset(product, UNWRITTEN, (SUMS + 1) * sizeof(float));
            memset(other, UNWRITTEN, (SUMS + 1) * sizeof(float));
            model_multiply(product, other, a, a_count, b, b_count);
            // The pairs in the order of model.h: every term of the second
            // place with one of the first, then with the next.
            for (size_t i = 0; i < SUMS; i++) {
                float sum = pairs[i];

                for (size_t first = 0; first < a_count; first++) {
                    for (size_t second = first == 0 ? 1 : 0; second < b_count; second++) {
                        sum = added(sum, pairs[(2 * first + second) * SUMS + i]);
                    }
                }
                right &= bits_of(product[i]) == bits_of(sum);
            }
            CHECK(right);
            CHECK(all_bytes((const uint8_t *)(const void *)(product + SUMS), sizeof(float),
                            UNWRITTEN));
            // The second array is written only where there is more than
            // one pair, and no further than the product.
            CHECK(all_bytes((const uint8_t *)(const void *)other,
                            (a_count * b_count == 1 ? SUMS + 1 : 0) * sizeof(float), UNWRITTEN));
            CHECK(all_bytes((const uint8_t *)(const void *)(other + SUMS), sizeof(float),
                            UNWRITTEN));
        }
    }
    // The four products differ, and so do some of the sums by the order of
    // the pairs: a product of the wrong terms or in another order is seen.
    CHECK(memcmp(pairs + SUMS, pairs + 2 * SUMS, SUMS * sizeof(float)) != 0);
    {
        size_t differ = 0;

        for (size_t i = 0; i < SUMS; i++) {
            const float order = added(added(added(pairs[i], pairs[SUMS + i]), pairs[2 * SUMS + i]),
                                      pairs[3 * SUMS + i]);
            const float other_order = added(
                added(added(pairs[i], pairs[2 * SUMS + i]), pairs[SUMS + i]), pairs[3 * SUMS + i]);

            differ += bits_of(order) != bits_of(other_order) ? 1 : 0;
        }
        CHECK(differ >= 8);
    }

    for (size_t i = 0; i < 2; i++) {
        CHECK(matrix_kept(&a[i]) && matrix_kept(&b[i]));
        free_matrix(&a[i]);
        free_matrix(&b[i]);
    }
    free(values);
    free(product);
    free(other);
    free(pairs);
}

// Memory of its own for an array, followed by bytes that nothing is to
// write.
enum : size_t { OWNED_MAX = 160, AFTER = 256 };

static struct span owned[OWNED_MAX];
static size_t owned_count;

static void *own(size_t bytes)
{
    uint8_t *const at = taken(bytes + AFTER);

    assert(owned_count < OWNED_MAX);
    memset(at, UNWRITTEN, bytes + AFTER);
    owned[owned_count++] = (struct span){at, bytes};
    return at;
}

// Whether the bytes after every such array are as they were, and the end
// of them all.
static bool owned_kept(void)
{
    bool all = true;

    for (size_t i = 0; i < owned_count; i++) {
        all &= all_bytes(owned[i].at + owned[i].bytes, AFTER, UNWRITTEN);
        free((void *)(uintptr_t)owned[i].at);
    }
    owned_count = 0;
    return all;
}

// A space with every array in memory of its own, of the size that the
// steps of model.h take.
static void own_space(struct model_space *space, const struct model_shape *shape,
                      size_t sequences, size_t context, bool back)
{
    struct field fields[FIELDS_MAX];
    const size_t count = fields_of(fields, space, shape, sequences, context, back);

    for (size_t i = 0; i < count; i++) {
        const struct field *const field = &fields[i];

        if (field->floats != nullptr) {
            *field->floats = own(field->count * sizeof(float));
        }
        for (size_t term = 0; field->terms != nullptr && term < field->count; term++) {
            field->terms[term] = (struct nvfp4){
                .elements = own(nvfp4_elements_bytes(field->rows, field->length)),
                .scales = own(nvfp4_scales_bytes(field->rows, field->length)),
                .rows = field->rows,
                .length = field->length,
            };
        }
    }
}

// The terms of a matrix of a model, of drawn floats.
static void make_terms(struct nvfp4 *terms, size_t count, size_t rows, size_t length,
                       uint8_t number, bool embedding)
{
    float *const values = taken(rows * length * sizeof(float));

    for (size_t term = 0; term < count; term++) {
        draw(values, rows * length, (uint8_t)(number + term), 1);
        for (size_t i = 0; i < rows * length; i++) {
            values[i] *= term == 0 ? 0x1p5f : 1;
        }
        terms[term] = fresh_matrix(rows, length);
        if (embedding) {
            nvfp4_quantize(&terms[term], values);
        } else {
            nvfp4_quantize_transposable(&terms[term], values);
        }
    }
    free(values);
}

// A block with every array that it works in in memory of its own, of the
// size that the steps of model.h take: on the way forward it writes what
// the block of a whole run writes, on the way back the gradients that a
// whole way back writes, and nothing after any of the arrays. With the
// sanitizer, which knows where each of them ends, it reads nothing there
// either.
static void test_block_arrays(void)
{
    enum : size_t {
        TOKENS_COUNT = 64,
        WIDTH = 128,
        HIDDEN_WIDTH = 192,
        SEQUENCES = 2,
        CONTEXT = 64,
        PLACES = SEQUENCES * CONTEXT,
        WIDE_FLOATS = PLACES * WIDTH,
    };
    static const uint8_t key[NVFP4_KEY_BYTES] = {7, 1, 3};

    for (uint8_t two = 0; two < 2; two++) {
        struct model_shape shape = {
            .tokens = TOKENS_COUNT, .width = WIDTH, .hidden = HIDDEN_WIDTH, .blocks = 1};
        struct model_block block;
        struct model model;
        struct model_space space;
        struct model_block_floats whole_block;
        struct model_block_floats own_block;
        uint32_t tokens[PLACES];
        uint32_t targets[PLACES];

        for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
            shape.terms[kind] = (uint8_t)(1 + two);
        }
        const size_t count = shape.terms[0];

        make_terms(block.query, count, WIDTH, WIDTH, 40, false);
        make_terms(block.key, count, WIDTH, WIDTH, 42, false);
        make_terms(block.value, count, WIDTH, WIDTH, 44, false);
        make_terms(block.read, count, WIDTH, WIDTH, 46, false);
        make_terms(block.first, count, HIDDEN_WIDTH, WIDTH, 48, false);
        make_terms(block.second, count, WIDTH, HIDDEN_WIDTH, 50, false);
        model = (struct model){.shape = shape, .blocks = &block};
        make_terms(model.embedding, count, TOKENS_COUNT, WIDTH, 52, true);
        make_terms(model.output, count, TOKENS_COUNT, WIDTH, 54, false);
        for (size_t place = 0; place < PLACES; place++) {
            tokens[place] = (uint32_t)(place * 37 % TOKENS_COUNT);
            targets[place] = (uint32_t)((place * 11 + 5) % TOKENS_COUNT);
        }

        // The whole run and the whole way back, in memory that is laid
        // out as a run lays it.
        const size_t sizes[6] = {WIDTH * WIDTH, WIDTH * WIDTH, WIDTH * WIDTH,
                                 WIDTH * WIDTH, HIDDEN_WIDTH * WIDTH, WIDTH * HIDDEN_WIDTH};
        float *const shares = taken(PLACES * TOKENS_COUNT * sizeof(float));
        float *const vectors = taken(2 * WIDE_FLOATS * sizeof(float));
        void *const memory = taken(model_back_bytes(&shape, SEQUENCES, CONTEXT));
        float *whole[8];
        float *alone[8];

        for (size_t i = 0; i < 8; i++) {
            const size_t floats = i < 6 ? sizes[i] : TOKENS_COUNT * WIDTH;

            whole[i] = taken(floats * sizeof(float));
            alone[i] = own(floats * sizeof(float));
        }
        whole_block = (struct model_block_floats){whole[0], whole[1], whole[2],
                                                  whole[3], whole[4], whole[5]};
        own_block = (struct model_block_floats){alone[0], alone[1], alone[2],
                                                alone[3], alone[4], alone[5]};
        const struct model_floats gradients = {
            .embedding = whole[6], .output = whole[7], .blocks = &whole_block};

        CHECK(model_valid(&model));
        model_forward(shares, vectors, &model, tokens, SEQUENCES, CONTEXT, memory);
        model_back(&gradients, &model, tokens, targets, shares, vectors, SEQUENCES, CONTEXT, key,
                   memory);

        // The block alone, on the way forward.
        own_space(&space, &shape, SEQUENCES, CONTEXT, true);

        float *const in = own(WIDE_FLOATS * sizeof(float));
        float *const out = own(WIDE_FLOATS * sizeof(float));

        memcpy(in, vectors, WIDE_FLOATS * sizeof(float));
        model_block_forward(out, in, &shape, &block, &space, SEQUENCES, CONTEXT);
        CHECK(memcmp(out, vectors + WIDE_FLOATS, WIDE_FLOATS * sizeof(float)) == 0);
        CHECK(memcmp(in, vectors, WIDE_FLOATS * sizeof(float)) == 0);

        // And the way back as model_back() goes it: through the output
        // matrix, through the block, and to the vectors of the tokens.
        const uint8_t *const terms = shape.terms;
        const float less = -1;

        memcpy(space.back_scores, shares, PLACES * TOKENS_COUNT * sizeof(float));
        for (size_t place = 0; place < PLACES; place++) {
            float *const share = &space.back_scores[place * TOKENS_COUNT + targets[place]];

            float32_add(share, share, &less, 1);
        }
        float32_norm(space.given, space.scales, out, PLACES, WIDTH);
        model_quantize(space.given_last_terms, terms[MODEL_GIVEN_LAST], space.given, space.spare);
        model_through(alone[7], space.back_part, space.back_scores, PLACES,
                      space.given_last_terms, terms[MODEL_GIVEN_LAST], model.output,
                      terms[MODEL_OUTPUT], &space, terms[MODEL_GRADIENTS], key,
                      model_number(1, 0, 0));
        float32_norm_back(space.back, space.given, space.scales, space.back_part, PLACES, WIDTH);
        model_block_back(&own_block, space.back, in, &shape, &block, &space, SEQUENCES, CONTEXT,
                         key, 0);
        memset(alone[6], 0, TOKENS_COUNT * WIDTH * sizeof(float));
        for (size_t place = 0; place < PLACES; place++) {
            float *const row = alone[6] + tokens[place] * WIDTH;

            float32_add(row, row, space.back + place * WIDTH, WIDTH);
        }
        for (size_t i = 0; i < 8; i++) {
            const size_t floats = i < 6 ? sizes[i] : TOKENS_COUNT * WIDTH;

            CHECK(memcmp(alone[i], whole[i], floats * sizeof(float)) == 0);
            free(whole[i]);
        }
        CHECK(owned_kept());

        free(shares);
        free(vectors);
        free(memory);
        for (size_t term = 0; term < count; term++) {
            free_matrix(&block.query[term]);
            free_matrix(&block.key[term]);
            free_matrix(&block.value[term]);
            free_matrix(&block.read[term]);
            free_matrix(&block.first[term]);
            free_matrix(&block.second[term]);
            free_matrix(&model.embedding[term]);
            free_matrix(&model.output[term]);
        }
    }
}

// Floats the other way round, and the numbers under which gradients are
// quantized at random.
static void test_turn(void)
{
    enum : size_t { TURN_ROWS = 5, TURN_LENGTH = 7 };
    float floats[TURN_ROWS * TURN_LENGTH];
    float turned[TURN_ROWS * TURN_LENGTH + 1];
    bool right = true;

    for (size_t i = 0; i < TURN_ROWS * TURN_LENGTH; i++) {
        floats[i] = (float)(100 * (i / TURN_LENGTH) + i % TURN_LENGTH);
    }
    memset(turned, UNWRITTEN, sizeof turned);
    model_turn(turned, floats, TURN_ROWS, TURN_LENGTH);
    for (size_t j = 0; j < TURN_LENGTH; j++) {
        for (size_t i = 0; i < TURN_ROWS; i++) {
            right &= turned[j * TURN_ROWS + i] == (float)(100 * i + j);
        }
    }
    CHECK(right);
    CHECK(all_bytes((const uint8_t *)(const void *)&turned[TURN_ROWS * TURN_LENGTH],
                    sizeof(float), UNWRITTEN));

    CHECK(model_number(0, 0, 0) == 0 && model_number(0, 0, 11) == 11);
    CHECK(model_number(0, 1, 0) == 256 && model_number(1, 0, 0) == UINT64_C(1) << 40);
    CHECK(model_number(65536, 0x7fffffff, 3) == (UINT64_C(65536) << 40 | UINT64_C(0x7fffffff03)));
}

// The terms of a gradient.
static void test_random(void)
{
    static const uint8_t key[NVFP4_KEY_BYTES] = {9, 9, 9, 1};
    float *const values = taken(FLOATS * sizeof(float));
    float *const rest = taken((FLOATS + 1) * sizeof(float));
    float *const first_values = taken(FLOATS * sizeof(float));
    float *const left = taken(FLOATS * sizeof(float));
    struct nvfp4 terms[2] = {fresh_matrix(ROWS, LENGTH), fresh_matrix(ROWS, LENGTH)};
    struct nvfp4 expected = fresh_matrix(ROWS, LENGTH);
    bool right = true;

    draw(values, FLOATS, 60, 16);
    // One term: the matrix that nvfp4_quantize_random() writes under the
    // key and the number, and nothing else is written.
    memset(rest, UNWRITTEN, (FLOATS + 1) * sizeof(float));
    terms[1].exponent = 77;
    model_quantize_random(terms, 1, values, rest, key, 12345);
    nvfp4_quantize_random(&expected, values, key, 12345);
    CHECK(same_matrix(&terms[0], &expected) && terms[1].exponent == 77);
    CHECK(all_bytes((const uint8_t *)(const void *)rest, (FLOATS + 1) * sizeof(float),
                    UNWRITTEN));
    nvfp4_quantize_random(&expected, values, key, 12346);
    CHECK(!same_matrix(&terms[0], &expected));

    // Two terms: the nearest matrix, and what it leaves of the floats at
    // random, under the same number.
    model_quantize_random(terms, 2, values, rest, key, 12345);
    nvfp4_quantize(&expected, values);
    CHECK(same_matrix(&terms[0], &expected));
    CHECK(all_bytes((const uint8_t *)(const void *)(rest + FLOATS), sizeof(float), UNWRITTEN));
    nvfp4_values(first_values, &terms[0]);
    for (size_t i = 0; i < FLOATS; i++) {
        volatile double difference = (double)values[i] - (double)first_values[i];
        volatile float rounded = (float)difference;

        left[i] = rounded;
        right &= bits_of(rest[i]) == bits_of(rounded) || (rounded == 0 && rest[i] == 0);
    }
    CHECK(right);
    nvfp4_quantize_random(&expected, left, key, 12345);
    CHECK(same_matrix(&terms[1], &expected));
    CHECK(matrix_kept(&terms[0]) && matrix_kept(&terms[1]));

    free_matrix(&terms[0]);
    free_matrix(&terms[1]);
    free_matrix(&expected);
    free(values);
    free(rest);
    free(first_values);
    free(left);
}

// The vector of one token, as a matrix.
static void test_vector(void)
{
    static const size_t tokens[] = {0, 1, 63, 64, 127};
    float *const values = taken(FLOATS * sizeof(float));
    float *const all = taken(FLOATS * sizeof(float));
    float row[LENGTH + 1];
    struct nvfp4 matrix = fresh_matrix(ROWS, LENGTH);

    draw(values, FLOATS, 30, 16);
    nvfp4_quantize(&matrix, values);
    nvfp4_values(all, &matrix);
    for (size_t i = 0; i < COUNT(tokens); i++) {
        const struct nvfp4 one = model_vector(&matrix, tokens[i]);

        CHECK(one.rows == 1 && one.length == LENGTH && one.exponent == matrix.exponent);
        CHECK(nvfp4_valid(&one));
        memset(row, UNWRITTEN, sizeof row);
        nvfp4_values(row, &one);
        CHECK(memcmp(row, all + tokens[i] * LENGTH, LENGTH * sizeof(float)) == 0);
        CHECK(all_bytes((const uint8_t *)(const void *)(row + LENGTH), sizeof(float), UNWRITTEN));
    }
    free_matrix(&matrix);
    free(values);
    free(all);
}

// The numbers of a head, out of the vectors and back into them.
static void test_heads(void)
{
    enum : size_t { WIDTH = 192, CONTEXT = 128, SEQUENCES = 3, ALL = SEQUENCES * CONTEXT * WIDTH };
    float *const vectors = taken(ALL * sizeof(float));
    float *const back = taken(ALL * sizeof(float));
    float *const head = taken((CONTEXT * MODEL_HEAD + 1) * sizeof(float));
    bool right = true;

    // Every float says where it stands.
    for (size_t i = 0; i < ALL; i++) {
        vectors[i] = (float)i;
    }
    memset(back, UNWRITTEN, ALL * sizeof(float));
    for (size_t sequence = 0; sequence < SEQUENCES; sequence++) {
        for (size_t number = 0; number < WIDTH / MODEL_HEAD; number++) {
            memset(head, UNWRITTEN, (CONTEXT * MODEL_HEAD + 1) * sizeof(float));
            model_head_of(head, vectors, WIDTH, CONTEXT, sequence, number);
            for (size_t place = 0; place < CONTEXT; place++) {
                for (size_t i = 0; i < MODEL_HEAD; i++) {
                    const size_t from =
                        (sequence * CONTEXT + place) * WIDTH + number * MODEL_HEAD + i;

                    right &= head[place * MODEL_HEAD + i] == (float)from;
                }
            }
            right &= all_bytes((const uint8_t *)(const void *)(head + CONTEXT * MODEL_HEAD),
                               sizeof(float), UNWRITTEN);
            // Back into other vectors: after the heads of a sequence its
            // vectors are whole, and those of the next are untouched.
            model_head_into(back, head, WIDTH, CONTEXT, sequence, number);
        }
        right &= memcmp(back, vectors, (sequence + 1) * CONTEXT * WIDTH * sizeof(float)) == 0;
        right &= all_bytes((const uint8_t *)(const void *)(back + (sequence + 1) * CONTEXT * WIDTH),
                           (SEQUENCES - 1 - sequence) * CONTEXT * WIDTH * sizeof(float),
                           UNWRITTEN);
    }
    CHECK(right);
    // One head of one sequence alone, and nothing beside it.
    memset(back, UNWRITTEN, ALL * sizeof(float));
    model_head_of(head, vectors, WIDTH, CONTEXT, 1, 2);
    model_head_into(back, head, WIDTH, CONTEXT, 1, 2);
    right = true;
    for (size_t i = 0; i < ALL; i++) {
        const bool written = i / (CONTEXT * WIDTH) == 1 && i % WIDTH / MODEL_HEAD == 2;

        right &= written ? back[i] == (float)i
                         : all_bytes((const uint8_t *)(const void *)&back[i], sizeof(float),
                                     UNWRITTEN);
    }
    CHECK(right);
    free(vectors);
    free(back);
    free(head);
}

// The card.

static void check_card_digest(struct keccak *sponge, const char *hex)
{
    uint8_t expected[32];
    uint8_t digest[32];

    keccak_squeeze(sponge, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, hex) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// The two entries of the program of model_card.c are the same on every
// machine, whatever compiled this file: so many steps for so many
// parameters as the program describes them, and what each kind of card is
// given of that, which is so many words of a module in SPIR-V and so many
// bytes of a text in PTX, with this the SHAKE256 of the module as a file,
// its words in little-endian order, and this that of the text.
//
// They are the modules that the validator of SPIRV-Tools accepted under
// the rules of Vulkan 1.3 and the texts that the driver of the RTX 5090
// translated, and what the cards were measured with. An entry that differs
// from these is another program: it is validated and measured again
// before its digests are written here.
static void test_card_entries(void)
{
    static const struct {
        const char *entry;
        size_t steps;
        size_t parameters;
        size_t words;
        const char *module;
        size_t bytes;
        const char *text;
    } entries[] = {
        {"model_heads", 38, 5, 566,
         "43076c6ab0b8575c0314aebc22da5584b7e398f60d17c355f6ec15357d1385ef", 1312,
         "25e407edf2cf6a978bc65378ac9cbb19cce48f7277c635296483bb34dc32dbff"},
        {"model_minus", 12, 1, 409,
         "bd989941da6b0f6cd4622dfb07af652dfcca46609f2152d6b3080602afbb48cd", 587,
         "b50c590958a70a13fd9073ab926a8cfcbf611d64dd219cbc4aafe2eb13358c5c"},
    };
    static uint32_t words[CARD_SPIRV_WORDS];
    static char text[CARD_PTX_BYTES];

    CHECK(MODEL_CARD_THREADS == 128 && model_card_program.ptx == nullptr);
    for (size_t e = 0; e < COUNT(entries); e++) {
        struct keccak sponge;
        const struct card_code *const code =
            card_code_take(&model_card_program, entries[e].entry, MODEL_CARD_THREADS);
        const size_t count = card_spirv(words, code);
        const size_t bytes = card_ptx(text, code);

        CHECK(code->count == entries[e].steps && code->parameters == entries[e].parameters);
        card_code_give();
        CHECK(count == entries[e].words && bytes == entries[e].bytes);
        shake256_init(&sponge);
        for (size_t i = 0; i < count; i++) {
            uint8_t word[4];

            store32_le(word, words[i]);
            keccak_absorb(&sponge, word, sizeof word);
        }
        check_card_digest(&sponge, entries[e].module);
        shake256_init(&sponge);
        keccak_absorb(&sponge, (const uint8_t *)text, bytes);
        check_card_digest(&sponge, entries[e].text);
    }
}

// What the program does not describe: an entry of another name, and blocks
// of other threads than every card has.
struct card_built {
    const char *entry;
    size_t threads;
};

static void run_card_built(void *argument)
{
    const struct card_built *const built = argument;

    if (card_code_take(&model_card_program, built->entry, built->threads) == nullptr) {
        abort();
    }
    card_code_give();
}

static void test_card_built(void)
{
    static const struct {
        struct card_built built;
        bool refused;
    } cases[] = {
        {{"model_heads", 128}, false}, {{"model_minus", 128}, false},
        {{"model_heads", 64}, true},   {{"model_heads", 129}, true},
        {{"model_minus", 127}, true},  {{"model_minus", 256}, true},
        {{"model_head", 128}, true},   {{"model_headss", 128}, true},
        {{"model_minu", 128}, true},   {{"model_minuss", 128}, true},
        {{"model_other", 128}, true},
    };

    for (size_t c = 0; c < COUNT(cases); c++) {
        struct card_built built = cases[c].built;

        CHECK(check_aborts(run_card_built, &built) == cases[c].refused);
    }
}

// What the two programs ask of a card: one run of the entry in blocks of
// 128 threads, as many as the floats are blocks. For the heads its
// parameters are where the floats go and where they come from, the
// context, the heads of a vector and whether the floats go back into the
// vectors; for the other sign, where the floats lie. The function returns
// what the card answers. Floats that are no whole blocks are refused.
struct card_started {
    size_t floats;
};

static void run_card_started(void *argument)
{
    const struct card_started *const started = argument;
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};

    noted.on = true;
    noted.answer = false;
    noted.calls = 0;
    if (model_card_minus(&card, (struct card_memory){4096, 0}, started->floats)) {
        abort();
    }
}

static void test_card_asked(void)
{
    static const size_t shapes[][3] = {
        // The width, the sequences and the context.
        {64, 1, 64}, {128, 2, 64}, {192, 3, 128}, {64, 1, 2}, {65536, 1, 64}, {64, 8192, 64},
    };
    static const size_t counts[] = {128, 256, 4096, 100096, (size_t)1 << 33};
    static const size_t odd[] = {1, 127, 129, 4160};
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};
    const struct card_memory out = {UINT64_C(0x1235) << 40, 0};
    const struct card_memory in = {UINT64_C(0x1236) << 40, 0};

    noted.on = true;
    for (size_t s = 0; s < COUNT(shapes); s++) {
        const struct model_shape shape = {.width = shapes[s][0]};
        const size_t floats = shapes[s][0] * shapes[s][1] * shapes[s][2];

        for (int way = 0; way < 4; way++) {
            const uint64_t expected[5] = {out.address, in.address, shapes[s][2],
                                          shapes[s][0] / 64, (uint64_t)(way / 2)};

            noted.calls = 0;
            noted.answer = way % 2 != 0;
            CHECK(model_card_heads(&card, out, in, &shape, shapes[s][1], shapes[s][2],
                                   way / 2 != 0) == noted.answer);
            CHECK(noted.calls == 1 && noted.runs[0].card == &card &&
                  noted.runs[0].program == &model_card_program &&
                  strcmp(noted.runs[0].entry, "model_heads") == 0);
            CHECK(noted.runs[0].blocks == floats / 128 && noted.runs[0].threads == 128);
            CHECK(noted.runs[0].count == 5 &&
                  memcmp(noted.runs[0].parameters, expected, sizeof expected) == 0);
        }
    }
    for (size_t c = 0; c < COUNT(counts); c++) {
        const uint64_t expected[1] = {in.address};

        for (int answer = 0; answer < 2; answer++) {
            noted.calls = 0;
            noted.answer = answer != 0;
            CHECK(model_card_minus(&card, in, counts[c]) == noted.answer);
            CHECK(noted.calls == 1 && noted.runs[0].card == &card &&
                  noted.runs[0].program == &model_card_program &&
                  strcmp(noted.runs[0].entry, "model_minus") == 0);
            CHECK(noted.runs[0].blocks == counts[c] / 128 && noted.runs[0].threads == 128);
            CHECK(noted.runs[0].count == 1 &&
                  memcmp(noted.runs[0].parameters, expected, sizeof expected) == 0);
        }
    }
    noted.on = false;
    for (size_t c = 0; c < COUNT(odd); c++) {
        struct card_started started = {odd[c]};

        CHECK(check_aborts(run_card_started, &started));
    }
    CHECK(!check_aborts(run_card_started, &(struct card_started){256}));
}

// A piece of the space of a run on a card, with the bytes that it is to
// have.
struct card_field {
    struct card_memory *memory;
    size_t bytes;
};

enum : size_t { CARD_FIELDS_MAX = 160 };

static size_t card_field(struct card_field *fields, size_t count, struct card_memory *memory,
                         size_t bytes)
{
    assert(count < CARD_FIELDS_MAX);
    fields[count] = (struct card_field){memory, bytes};
    return count + 1;
}

// The bytes of a matrix on a card, whose vectors are whole records here:
// 32 bytes of elements and four scales for every group of each.
static size_t card_matrix_bytes(size_t rows, size_t length)
{
    return rows * (length / 2 + length / 16);
}

// The matrices of the terms of a place, so many of the given sizes for
// each term, each with a word for its exponent.
static size_t card_field_terms(struct card_field *fields, size_t count,
                               struct nvfp4_card_matrices *terms, size_t terms_count,
                               size_t matrices, size_t rows, size_t length)
{
    for (size_t term = 0; term < terms_count; term++) {
        count = card_field(fields, count, &terms[term].memory,
                           matrices * card_matrix_bytes(rows, length));
        count = card_field(fields, count, &terms[term].exponents, matrices * sizeof(int32_t));
    }
    return count;
}

// What the spare floats of a run on a card are to have room for, by the
// kinds that have two terms: the product that is added to another, and
// the place whose second term is a matrix of what the first left. Written
// out here from the steps of model.h, for all heads of all sequences at a
// time: what a head has of the vectors is as many floats as the vectors,
// and the scores of all heads are SQUARE.
static const struct {
    enum size_kind product;
    enum size_kind place;
} card_needs[MODEL_KINDS] = {
    [MODEL_EMBEDDING] = {WIDE, NONE},     [MODEL_QUERY] = {WIDE, NONE},
    [MODEL_KEY] = {WIDE, NONE},           [MODEL_VALUE] = {WIDE, NONE},
    [MODEL_READ] = {WIDE, NONE},          [MODEL_FIRST] = {HIDDEN, NONE},
    [MODEL_SECOND] = {WIDE, NONE},        [MODEL_OUTPUT] = {TOKENS, NONE},
    [MODEL_GIVEN] = {WIDE, WIDE},         [MODEL_QUERIES] = {SQUARE, WIDE},
    [MODEL_KEYS] = {SQUARE, WIDE},        [MODEL_SHARES] = {WIDE, SQUARE},
    [MODEL_VALUES] = {WIDE, WIDE},        [MODEL_READING] = {WIDE, WIDE},
    [MODEL_GIVEN_AGAIN] = {HIDDEN, WIDE}, [MODEL_SQUARES] = {WIDE, HIDDEN},
    [MODEL_GIVEN_LAST] = {TOKENS, WIDE},  [MODEL_GRADIENTS] = {NONE, NONE},
};

// The pieces of a space in the order in which a run lays them out, each
// with the bytes that the steps of model.h take for it: those of the way
// forward, and with `back` those of the way back behind them.
static size_t card_fields_of(struct card_field *fields, struct model_card_space *space,
                             const struct model_shape *shape, size_t sequences, size_t context,
                             bool back)
{
    const uint8_t *const terms = shape->terms;
    const size_t places = sequences * context;
    const size_t width = shape->width;
    const size_t all = sequences * (width / MODEL_HEAD);
    const size_t of[TOKENS + 1] = {
        [NONE] = 0,
        [WIDE] = places * width,
        [HIDDEN] = places * shape->hidden,
        [SQUARE] = all * context * context,
        [HEAD] = 0,
        [TOKENS] = places * shape->tokens,
    };
    const size_t wide = of[WIDE] * sizeof(float);
    const size_t hidden = of[HIDDEN] * sizeof(float);
    const size_t square = of[SQUARE] * sizeof(float);
    const size_t most_vectors = larger(larger(width, shape->hidden), shape->tokens);
    size_t spare = 0;
    size_t most = 1;
    size_t work = 0;
    size_t count = 0;

    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        if (terms[kind] > 1) {
            spare = larger(spare, larger(of[card_needs[kind].product], of[card_needs[kind].place]));
            most = 2;
        }
    }
    // On the way back a second term of any kind makes the spare floats as
    // many as the largest gradient and the largest matrix.
    if (back && most > 1) {
        spare = larger(spare, larger(larger(of[WIDE], of[HIDDEN]), larger(of[TOKENS], of[SQUARE])));
        spare = larger(spare, width * most_vectors);
    }
    // What the exponents take of the floats that are made matrices of
    // together: those of all places, and those of every head.
    work = larger(work, nvfp4_card_exponents_bytes(1, of[WIDE]));
    work = larger(work, nvfp4_card_exponents_bytes(1, of[HIDDEN]));
    work = larger(work, nvfp4_card_exponents_bytes(1, of[TOKENS]));
    work = larger(work, nvfp4_card_exponents_bytes(all, context * MODEL_HEAD));
    work = larger(work, nvfp4_card_exponents_bytes(all, context * context));

    count = card_field(fields, count, &space->given, wide);
    count = card_field(fields, count, &space->queries, wide);
    count = card_field(fields, count, &space->keys, wide);
    count = card_field(fields, count, &space->values, wide);
    count = card_field(fields, count, &space->reading, wide);
    count = card_field(fields, count, &space->between, wide);
    count = card_field(fields, count, &space->given_again, wide);
    count = card_field(fields, count, &space->scales, places * sizeof(float));
    count = card_field(fields, count, &space->scales_again, places * sizeof(float));
    count = card_field(fields, count, &space->added, wide);
    count = card_field(fields, count, &space->hidden, hidden);
    count = card_field(fields, count, &space->squares, hidden);
    count = card_field(fields, count, &space->head_queries, wide);
    count = card_field(fields, count, &space->head_keys, wide);
    count = card_field(fields, count, &space->head_values, wide);
    count = card_field(fields, count, &space->head_reading, wide);
    count = card_field(fields, count, &space->scores, square);
    count = card_field(fields, count, &space->spare, spare * sizeof(float));
    count = card_field(fields, count, &space->tokens, places * sizeof(uint32_t));
    count = card_field(fields, count, &space->work, work);
    count = card_field_terms(fields, count, space->given_terms, terms[MODEL_GIVEN], 1, places,
                             width);
    count = card_field_terms(fields, count, space->queries_terms, terms[MODEL_QUERIES], all,
                             context, MODEL_HEAD);
    count = card_field_terms(fields, count, space->keys_terms, terms[MODEL_KEYS], all, context,
                             MODEL_HEAD);
    count = card_field_terms(fields, count, space->shares_terms, terms[MODEL_SHARES], all,
                             context, context);
    count = card_field_terms(fields, count, space->values_terms, terms[MODEL_VALUES], all,
                             context, MODEL_HEAD);
    // The transposes of the values, which have the exponents of the values.
    for (size_t term = 0; term < terms[MODEL_VALUES]; term++) {
        count = card_field(fields, count, &space->across_terms[term].memory,
                           all * card_matrix_bytes(MODEL_HEAD, context));
    }
    count = card_field_terms(fields, count, space->reading_terms, terms[MODEL_READING], 1, places,
                             width);
    count = card_field_terms(fields, count, space->given_again_terms, terms[MODEL_GIVEN_AGAIN], 1,
                             places, width);
    count = card_field_terms(fields, count, space->squares_terms, terms[MODEL_SQUARES], 1, places,
                             shape->hidden);
    count = card_field_terms(fields, count, space->given_last_terms, terms[MODEL_GIVEN_LAST], 1,
                             places, width);
    if (!back) {
        return count;
    }
    count = card_field(fields, count, &space->back, wide);
    count = card_field(fields, count, &space->back_between, wide);
    count = card_field(fields, count, &space->back_part, wide);
    count = card_field(fields, count, &space->back_queries, wide);
    count = card_field(fields, count, &space->back_keys, wide);
    count = card_field(fields, count, &space->back_values, wide);
    count = card_field(fields, count, &space->back_given, wide);
    count = card_field(fields, count, &space->back_hidden, hidden);
    count = card_field(fields, count, &space->head_back, wide);
    count = card_field(fields, count, &space->head_back_queries, wide);
    count = card_field(fields, count, &space->head_back_keys, wide);
    count = card_field(fields, count, &space->head_back_values, wide);
    count = card_field(fields, count, &space->back_shares, square);
    count = card_field(fields, count, &space->targets, places * sizeof(uint32_t));
    count = card_field(fields, count, &space->order, places * sizeof(uint32_t));
    count = card_field(fields, count, &space->starts, (shape->tokens + 1) * sizeof(uint32_t));

    // A gradient as matrices, as it is and the other way round: n vectors
    // of as many numbers as a matrix of the model has vectors, and those of
    // the heads, with an exponent for each of the most matrices at a time.
    const size_t heads = all * card_matrix_bytes(context, MODEL_HEAD);
    const size_t scores = all * card_matrix_bytes(context, context);
    const size_t as_is = larger(card_matrix_bytes(places, most_vectors), larger(heads, scores));
    const size_t turned = larger(card_matrix_bytes(most_vectors, places), larger(heads, scores));

    for (size_t term = 0; term < terms[MODEL_GRADIENTS]; term++) {
        count = card_field(fields, count, &space->back_terms[term].memory, as_is);
        count = card_field(fields, count, &space->back_terms[term].exponents,
                           all * sizeof(int32_t));
    }
    for (size_t term = 0; term < terms[MODEL_GRADIENTS]; term++) {
        count = card_field(fields, count, &space->back_turned_terms[term].memory, turned);
        count = card_field(fields, count, &space->back_turned_terms[term].exponents,
                           all * sizeof(int32_t));
    }
    // The transposes of a matrix of the model and of what a matrix was
    // given, for as many terms as any kind has.
    for (size_t term = 0; term < most; term++) {
        count = card_field(fields, count, &space->matrix_turned[term].memory,
                           larger(card_matrix_bytes(width, most_vectors),
                                  card_matrix_bytes(shape->hidden, width)));
        count = card_field(fields, count, &space->given_turned[term].memory,
                           larger(card_matrix_bytes(width, places),
                                  card_matrix_bytes(shape->hidden, places)));
    }
    for (size_t term = 0; term < terms[MODEL_QUERIES]; term++) {
        count = card_field(fields, count, &space->queries_turned[term].memory, heads);
    }
    for (size_t term = 0; term < terms[MODEL_KEYS]; term++) {
        count = card_field(fields, count, &space->keys_turned[term].memory, heads);
    }
    for (size_t term = 0; term < terms[MODEL_SHARES]; term++) {
        count = card_field(fields, count, &space->shares_turned[term].memory, scores);
    }
    return count;
}

// Whether matrices have these sizes.
static bool card_sized(const struct nvfp4_card_matrices *terms, size_t terms_count,
                       size_t matrices, size_t rows, size_t length)
{
    bool sized = true;

    for (size_t term = 0; term < terms_count; term++) {
        sized &= terms[term].count == matrices && terms[term].rows == rows &&
                 terms[term].length == length;
    }
    return sized;
}

// Whether pieces lie one after another from where memory begins, each at
// a multiple of 64 bytes and with the bytes that are expected of it, none
// in the next, and no more than the 63 bytes that bring the next to its
// place between two, up to the end of the memory.
static bool card_in_order(const struct card_field *fields, size_t count,
                          struct card_memory memory)
{
    bool right = count != 0 && fields[0].memory->address == memory.address;

    for (size_t i = 0; i < count; i++) {
        const uint64_t at = fields[i].memory->address;
        const uint64_t end = i + 1 < count ? fields[i + 1].memory->address
                                           : memory.address + memory.bytes;

        right &= (at - memory.address) % 64 == 0 && fields[i].memory->bytes == fields[i].bytes;
        right &= at >= memory.address && at + fields[i].bytes <= end;
        right &= end - at < fields[i].bytes + 64;
    }
    return right;
}

// The pieces of a run of a shape on a card, on the way forward or on both
// ways, and the same bytes where they are only counted.
static void check_card_laid(const struct model_shape *shape, size_t sequences, size_t context,
                            bool back)
{
    const uint8_t *const terms = shape->terms;
    const size_t bytes = back ? model_card_back_bytes(shape, sequences, context)
                              : model_card_forward_bytes(shape, sequences, context);
    const struct card_memory memory = {UINT64_C(0x7654321) << 6, bytes};
    const size_t places = sequences * context;
    const size_t all = sequences * (shape->width / MODEL_HEAD);
    struct card_field fields[CARD_FIELDS_MAX];
    struct model_card_space space;
    struct model_card_space counted;

    memset(&space, UNWRITTEN, sizeof space);
    memset(&counted, UNWRITTEN, sizeof counted);
    CHECK(model_card_lay_space(&space, shape, sequences, context, memory, false, back) == bytes);
    CHECK(model_card_lay_space(&counted, shape, sequences, context, (struct card_memory){0}, true,
                               back) == bytes);
    CHECK(counted.given.bytes == 0 && counted.scores.address == 0);
    CHECK(card_in_order(fields,
                        card_fields_of(fields, &space, shape, sequences, context, back),
                        memory));

    // The sizes of the matrices that have theirs from the start, and the
    // exponents that a transpose has from its matrix.
    bool right = card_sized(space.given_terms, terms[MODEL_GIVEN], 1, places, shape->width) &&
                 card_sized(space.queries_terms, terms[MODEL_QUERIES], all, context, MODEL_HEAD) &&
                 card_sized(space.keys_terms, terms[MODEL_KEYS], all, context, MODEL_HEAD) &&
                 card_sized(space.shares_terms, terms[MODEL_SHARES], all, context, context) &&
                 card_sized(space.values_terms, terms[MODEL_VALUES], all, context, MODEL_HEAD) &&
                 card_sized(space.across_terms, terms[MODEL_VALUES], all, MODEL_HEAD, context) &&
                 card_sized(space.reading_terms, terms[MODEL_READING], 1, places, shape->width) &&
                 card_sized(space.given_again_terms, terms[MODEL_GIVEN_AGAIN], 1, places,
                            shape->width) &&
                 card_sized(space.squares_terms, terms[MODEL_SQUARES], 1, places, shape->hidden) &&
                 card_sized(space.given_last_terms, terms[MODEL_GIVEN_LAST], 1, places,
                            shape->width);

    for (size_t term = 0; term < terms[MODEL_VALUES]; term++) {
        right &= space.across_terms[term].exponents.address ==
                 space.values_terms[term].exponents.address;
    }
    if (back) {
        right &= card_sized(space.queries_turned, terms[MODEL_QUERIES], all, MODEL_HEAD, context) &&
                 card_sized(space.keys_turned, terms[MODEL_KEYS], all, MODEL_HEAD, context) &&
                 card_sized(space.shares_turned, terms[MODEL_SHARES], all, context, context);
        for (size_t term = 0; term < terms[MODEL_QUERIES]; term++) {
            right &= space.queries_turned[term].exponents.address ==
                     space.queries_terms[term].exponents.address;
        }
        for (size_t term = 0; term < terms[MODEL_KEYS]; term++) {
            right &= space.keys_turned[term].exponents.address ==
                     space.keys_terms[term].exponents.address;
        }
        for (size_t term = 0; term < terms[MODEL_SHARES]; term++) {
            right &= space.shares_turned[term].exponents.address ==
                     space.shares_terms[term].exponents.address;
        }
    }
    CHECK(right);
}

// A model on a card with its blocks, and floats for its weights.
enum : size_t { CARD_MODEL_BLOCKS = 3 };

struct card_laid {
    struct model_card model;
    struct model_card_block blocks[CARD_MODEL_BLOCKS];
    struct model_card_floats floats;
    struct model_card_block_floats float_blocks[CARD_MODEL_BLOCKS];
};

// The matrices of a model in the order in which it is laid out: the
// terms of each and the piece for its weights, with its kind and its
// sizes.
struct card_listed {
    struct nvfp4_card_matrices *terms;
    struct card_memory *floats;
    enum model_kind kind;
    size_t rows;
    size_t length;
};

enum : size_t { CARD_MATRICES_MAX = 2 + 6 * CARD_MODEL_BLOCKS };

static size_t card_list(struct card_listed *list, struct card_laid *laid,
                        const struct model_shape *shape)
{
    const size_t width = shape->width;
    size_t count = 0;

    assert(shape->blocks <= CARD_MODEL_BLOCKS);
    list[count++] = (struct card_listed){laid->model.embedding, &laid->floats.embedding,
                                         MODEL_EMBEDDING, shape->tokens, width};
    list[count++] = (struct card_listed){laid->model.output, &laid->floats.output, MODEL_OUTPUT,
                                         shape->tokens, width};
    for (size_t at = 0; at < shape->blocks; at++) {
        struct model_card_block *const block = &laid->blocks[at];
        struct model_card_block_floats *const floats = &laid->float_blocks[at];

        list[count++] = (struct card_listed){block->query, &floats->query, MODEL_QUERY, width,
                                             width};
        list[count++] = (struct card_listed){block->key, &floats->key, MODEL_KEY, width, width};
        list[count++] = (struct card_listed){block->value, &floats->value, MODEL_VALUE, width,
                                             width};
        list[count++] = (struct card_listed){block->read, &floats->read, MODEL_READ, width, width};
        list[count++] = (struct card_listed){block->first, &floats->first, MODEL_FIRST,
                                             shape->hidden, width};
        list[count++] = (struct card_listed){block->second, &floats->second, MODEL_SECOND, width,
                                             shape->hidden};
    }
    return count;
}

// The matrices of a model of a shape on a card, and floats for its
// weights: each term with a word for its exponent, one matrix after
// another, in the bytes that are counted.
static void check_card_model_laid(const struct model_shape *shape)
{
    const struct card_memory memory = {UINT64_C(0x1234567) << 6, model_card_bytes(shape)};
    const struct card_memory of_floats = {UINT64_C(0x7123456) << 6,
                                          model_card_floats_bytes(shape)};
    struct card_field fields[CARD_FIELDS_MAX];
    struct card_listed list[CARD_MATRICES_MAX];
    struct card_laid laid;
    size_t fields_count = 0;
    bool right = true;

    memset(&laid, UNWRITTEN, sizeof laid);
    laid.model.shape = *shape;
    laid.model.blocks = laid.blocks;
    model_card_lay(&laid.model, memory);
    model_card_floats_lay(&laid.floats, laid.float_blocks, shape, of_floats);
    CHECK(laid.floats.blocks == laid.float_blocks);

    const size_t count = card_list(list, &laid, shape);

    for (size_t i = 0; i < count; i++) {
        right &= card_sized(list[i].terms, shape->terms[list[i].kind], 1, list[i].rows,
                            list[i].length);
        fields_count = card_field_terms(fields, fields_count, list[i].terms,
                                        shape->terms[list[i].kind], 1, list[i].rows,
                                        list[i].length);
    }
    CHECK(right && card_in_order(fields, fields_count, memory));
    fields_count = 0;
    for (size_t i = 0; i < count; i++) {
        fields_count = card_field(fields, fields_count, list[i].floats,
                                  list[i].rows * list[i].length * sizeof(float));
    }
    CHECK(card_in_order(fields, fields_count, of_floats));
}

static void test_card_laid(void)
{
    // The shapes of test_laid(): sizes that all differ, and sizes in
    // another order.
    struct model_shape shape = {.tokens = 448, .width = 128, .hidden = 320, .blocks = 3};
    const struct model_shape other = {.tokens = 64, .width = 192, .hidden = 64, .blocks = 1};
    struct model_shape smallest = other;

    // One term for every kind, two for every kind, and two for one kind
    // at a time, which no other kind is to be taken for.
    for (size_t two = 0; two <= MODEL_KINDS + 1; two++) {
        for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
            shape.terms[kind] = (uint8_t)(two == MODEL_KINDS + 1 || two == kind ? 2 : 1);
        }
        memcpy(smallest.terms, shape.terms, sizeof smallest.terms);
        for (size_t back = 0; back < 2; back++) {
            check_card_laid(&shape, 2, 192, back != 0);
            check_card_laid(&smallest, 5, 128, back != 0);
            check_card_laid(&smallest, 1, 64, back != 0);
        }
        check_card_model_laid(&shape);
        check_card_model_laid(&smallest);
    }
    // The smallest shape; a context whose scores are the largest gradient;
    // matrices that are larger than what a run of one sequence has for its
    // places; and what is between the two matrices larger than both.
    smallest.width = 64;
    check_card_laid(&smallest, 1, 64, false);
    check_card_laid(&smallest, 1, 64, true);
    check_card_laid(&smallest, 1, 192, true);
    smallest.tokens = 320;
    check_card_laid(&smallest, 1, 64, true);
    smallest.hidden = 448;
    check_card_laid(&smallest, 1, 64, true);
    check_card_model_laid(&smallest);
    // What a set model works in: the floats of the largest matrix at a
    // multiple of 64 bytes, and what the exponents of that matrix take.
    // The largest has the most vectors or the longest: what is between
    // the two matrices of a block, the tokens, or the width itself.
    CHECK(model_card_set_floats(&smallest) == 64 * 448);
    CHECK(model_card_set_floats(&shape) == 128 * 448);
    CHECK(model_card_set_floats(&other) == 192 * 192);
    CHECK(model_card_set_bytes(&smallest) ==
          64 * 448 * 4 + nvfp4_card_exponents_bytes(1, 64 * 448));
    CHECK(model_card_back_spare(&smallest, 3, 128) == 3 * 128 + 320 + 1);

    // The bytes of a shape that are no member of it count for nothing: a
    // shape with all of them set, and then every member as before, takes
    // the same bytes.
    struct model_shape filled;

    memset(&filled, 0xff, sizeof filled);
    filled.tokens = smallest.tokens;
    filled.width = smallest.width;
    filled.hidden = smallest.hidden;
    filled.blocks = smallest.blocks;
    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        filled.terms[kind] = 1;
        smallest.terms[kind] = 1;
    }
    CHECK(model_card_forward_bytes(&filled, 1, 64) == model_card_forward_bytes(&smallest, 1, 64));
    CHECK(model_card_back_bytes(&filled, 1, 64) == model_card_back_bytes(&smallest, 1, 64));
    CHECK(model_card_bytes(&filled) == model_card_bytes(&smallest));
}

// The sizes of matrices, and the room for them, are written to as many
// terms as are asked for and to no more.
static void test_card_terms(void)
{
    struct nvfp4_card_matrices terms[3];
    struct model_card_taken from = {.memory = {UINT64_C(1) << 20, 4096}};

    memset(terms, UNWRITTEN, sizeof terms);
    model_card_sizes(terms, 2, 7, 128, 192);
    CHECK(card_sized(terms, 2, 7, 128, 192));
    CHECK(all_bytes((const uint8_t *)(const void *)&terms[2], sizeof terms[2], UNWRITTEN));
    model_card_sizes(terms, 1, 3, 64, 256);
    CHECK(card_sized(terms, 1, 3, 64, 256) && card_sized(terms + 1, 1, 7, 128, 192));

    // Room: so many bytes for each term, and a word for each of the most
    // matrices at a time, with the sizes left as they are.
    model_card_take_room(&from, terms, 2, 100, 5);
    CHECK(card_sized(terms, 1, 3, 64, 256) && card_sized(terms + 1, 1, 7, 128, 192));
    CHECK(terms[0].memory.address == UINT64_C(1) << 20 && terms[0].memory.bytes == 100);
    CHECK(terms[0].exponents.address == (UINT64_C(1) << 20) + 128 &&
          terms[0].exponents.bytes == 20);
    CHECK(terms[1].memory.address == (UINT64_C(1) << 20) + 192 && terms[1].memory.bytes == 100);
    CHECK(terms[1].exponents.address == (UINT64_C(1) << 20) + 320 &&
          terms[1].exponents.bytes == 20);
    CHECK(from.taken == 384);
    CHECK(all_bytes((const uint8_t *)(const void *)&terms[2], sizeof terms[2], UNWRITTEN));
}

// A card that fails. Every call that model_card.c makes for a card is
// answered here: all of them with true, and then the first so many with
// true and the next with false, for every number that there is of them.
// A function returns true if every call does, and after a call that
// returns false it makes no other and returns false.
static void test_card_fails(void)
{
    enum : size_t { SEQUENCES = 2, CONTEXT = 64, PLACES = SEQUENCES * CONTEXT };
    static uint32_t tokens[PLACES];
    static uint32_t targets[PLACES];
    static uint32_t spare[PLACES + 64 + 1];
    static const uint8_t key[NVFP4_KEY_BYTES] = {5};
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};

    // One term for every kind, and two: every way through the functions.
    for (size_t two = 0; two < 2; two++) {
        struct model_shape shape = {.tokens = 64, .width = 128, .hidden = 192, .blocks = 2};
        struct card_laid on = {0};
        struct card_laid slopes = {0};

        for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
            shape.terms[kind] = (uint8_t)(1 + two);
        }
        // Pieces that there are none of: no call reaches a card.
        const struct card_memory shares = {UINT64_C(1) << 40, PLACES * shape.tokens * 4};
        const struct card_memory vectors = {UINT64_C(2) << 40,
                                            (shape.blocks + 1) * PLACES * shape.width * 4};
        const struct card_memory memory = {UINT64_C(3) << 40,
                                           model_card_back_bytes(&shape, SEQUENCES, CONTEXT)};
        const struct card_memory set = {UINT64_C(4) << 40, model_card_set_bytes(&shape)};

        on.model = (struct model_card){.shape = shape, .blocks = on.blocks};
        model_card_lay(&on.model, (struct card_memory){UINT64_C(5) << 40,
                                                       model_card_bytes(&shape)});
        model_card_floats_lay(&on.floats, on.float_blocks, &shape,
                              (struct card_memory){UINT64_C(6) << 40,
                                                   model_card_floats_bytes(&shape)});
        model_card_floats_lay(&slopes.floats, slopes.float_blocks, &shape,
                              (struct card_memory){UINT64_C(7) << 40,
                                                   model_card_floats_bytes(&shape)});
        for (int function = 0; function < 3; function++) {
            size_t calls = SIZE_MAX;
            bool right = true;

            // All calls, and then one fewer from none on.
            for (size_t good = SIZE_MAX; good == SIZE_MAX || good < calls; good++) {
                bool answered;

                stood.on = true;
                stood.good = good;
                stood.calls = 0;
                card.failure = 0;
                if (function == 0) {
                    answered = model_card_set(&card, &on.model, &on.floats, set);
                } else if (function == 1) {
                    answered = model_card_forward(&card, shares, vectors, &on.model, tokens,
                                                  SEQUENCES, CONTEXT, memory);
                } else {
                    answered = model_card_back(&card, &slopes.floats, &on.model, tokens, targets,
                                               shares, vectors, SEQUENCES, CONTEXT, key, memory,
                                               spare);
                }
                stood.on = false;
                if (good == SIZE_MAX) {
                    calls = stood.calls;
                    // A matrix of the model takes a call at least, and a
                    // way through a block more than twenty.
                    CHECK(answered && calls >= (function == 0 ? 14 : 40));
                } else {
                    right &= !answered && stood.calls == good + 1;
                }
            }
            CHECK(right);
        }
    }
}

// Pieces between pages that may not be touched, each of just the bytes
// that are asked for, up against those pages: as pieces of a card whose
// memory is memory of this process.
enum : size_t { FENCED_MAX = 400 };

static struct check_piece fenced[FENCED_MAX];
static size_t fenced_count;

static struct card_memory fence(size_t bytes, bool before)
{
    assert(fenced_count < FENCED_MAX);
    fenced[fenced_count] = check_piece(bytes, before);
    return (struct card_memory){(uintptr_t)fenced[fenced_count++].at, bytes};
}

static void fences_free(void)
{
    while (fenced_count > 0) {
        check_piece_free(&fenced[--fenced_count]);
    }
}

// Whether such a piece holds these bytes.
static bool fence_holds(struct card_memory piece, const void *bytes)
{
    return memcmp((const void *)(uintptr_t)piece.address, bytes, piece.bytes) == 0;
}

// A model of drawn weights on the processor, with tokens and what its two
// ways write for them.
struct own_model {
    struct model model;
    struct model_block blocks[CARD_MODEL_BLOCKS];
    struct model_floats weights;
    struct model_floats gradients;
    struct model_block_floats weight_blocks[CARD_MODEL_BLOCKS];
    struct model_block_floats gradient_blocks[CARD_MODEL_BLOCKS];
    size_t sequences;
    size_t context;
    uint32_t *tokens;
    uint32_t *targets;
    float *shares;
    float *vectors;
};

// Its matrices, in the order of card_list().
struct own_listed {
    struct nvfp4 *terms;
    float **weights;
    float **gradient;
};

static size_t own_list(struct own_listed *list, struct own_model *made)
{
    size_t count = 0;

    list[count++] = (struct own_listed){made->model.embedding, &made->weights.embedding,
                                        &made->gradients.embedding};
    list[count++] = (struct own_listed){made->model.output, &made->weights.output,
                                        &made->gradients.output};
    for (size_t at = 0; at < made->model.shape.blocks; at++) {
        struct model_block *const block = &made->blocks[at];
        struct model_block_floats *const kept = &made->weight_blocks[at];
        struct model_block_floats *const back = &made->gradient_blocks[at];

        list[count++] = (struct own_listed){block->query, &kept->query, &back->query};
        list[count++] = (struct own_listed){block->key, &kept->key, &back->key};
        list[count++] = (struct own_listed){block->value, &kept->value, &back->value};
        list[count++] = (struct own_listed){block->read, &kept->read, &back->read};
        list[count++] = (struct own_listed){block->first, &kept->first, &back->first};
        list[count++] = (struct own_listed){block->second, &kept->second, &back->second};
    }
    return count;
}

static const uint8_t own_key[NVFP4_KEY_BYTES] = {7, 1, 3};

// Every piece of a model and of a run of it on a card in memory of its
// own, between pages that may not be touched: the weights, each term of
// each matrix and its exponent, what the setting of a matrix works in,
// every array of the space of a run but the numbers that go to the card
// through its driver, the shares, the vectors and each gradient. The
// matrices are those of the processor as a card keeps them, and the
// shares, the vectors and the gradients are the processor's: no program
// reads or writes beside a piece that is its own.
static void card_own(struct card *card, const struct model_shape *shape, size_t sequences,
                     size_t context, uint8_t number, bool before)
{
    const uint8_t *const terms = shape->terms;
    const size_t places = sequences * context;
    const size_t shares_bytes = places * shape->tokens * sizeof(float);
    const size_t vectors_bytes = (shape->blocks + 1) * places * shape->width * sizeof(float);
    struct card_listed on_list[CARD_MATRICES_MAX];
    struct card_listed back_list[CARD_MATRICES_MAX];
    struct own_listed list[CARD_MATRICES_MAX];
    struct card_field fields[CARD_FIELDS_MAX];
    struct own_model made = {
        .model = {.shape = *shape},
        .sequences = sequences,
        .context = context,
    };
    struct card_laid on = {.model = {.shape = *shape}};
    struct card_laid slopes = {.model = {.shape = *shape}};
    struct model_card_space space;
    struct nvfp4_card_matrices kept = {.count = 1};
    size_t largest = 0;
    bool right = true;

    made.model.blocks = made.blocks;
    made.weights.blocks = made.weight_blocks;
    made.gradients.blocks = made.gradient_blocks;
    on.model.blocks = on.blocks;
    on.floats.blocks = on.float_blocks;
    slopes.floats.blocks = slopes.float_blocks;

    // The model on the processor, and what it writes.
    const size_t count = card_list(on_list, &on, shape);

    CHECK(own_list(list, &made) == count && card_list(back_list, &slopes, shape) == count);
    for (size_t i = 0; i < count; i++) {
        const size_t floats = on_list[i].rows * on_list[i].length;

        largest = larger(largest, floats);
        *list[i].weights = taken(floats * sizeof(float));
        *list[i].gradient = taken(floats * sizeof(float));
        draw(*list[i].weights, floats, (uint8_t)(number + i), 3);
        for (size_t term = 0; term < terms[on_list[i].kind]; term++) {
            list[i].terms[term] = fresh_matrix(on_list[i].rows, on_list[i].length);
        }
    }
    float *const rest = taken(largest * sizeof(float));
    void *const memory = taken(model_back_bytes(shape, sequences, context));

    model_set(&made.model, &made.weights, rest);
    made.tokens = taken(places * sizeof(uint32_t));
    made.targets = taken(places * sizeof(uint32_t));
    for (size_t place = 0; place < places; place++) {
        made.tokens[place] = (uint32_t)((place * 7 + number) % shape->tokens);
        made.targets[place] = (uint32_t)((place * 11 + 5) % shape->tokens);
    }
    made.shares = taken(shares_bytes);
    made.vectors = taken(vectors_bytes);
    model_forward(made.shares, made.vectors, &made.model, made.tokens, sequences, context,
                  memory);
    model_back(&made.gradients, &made.model, made.tokens, made.targets, made.shares,
               made.vectors, sequences, context, own_key, memory);

    // The model on the card: each matrix from its weights, with what the
    // setting works in. A piece of the card keeps the processor's matrix
    // for a moment, as a card keeps one.
    const size_t most_bytes = largest / 2 + largest / 16;
    uint8_t *const records = taken(most_bytes);

    if (!card_allocate(card, &kept.memory, most_bytes) ||
        !card_allocate(card, &kept.exponents, sizeof(int32_t))) {
        CHECK(false);
        return;
    }
    for (size_t i = 0; i < count; i++) {
        const size_t rows = on_list[i].rows;
        const size_t length = on_list[i].length;
        const size_t floats = rows * length;
        const size_t terms_count = terms[on_list[i].kind];
        const struct card_memory of_rest =
            fence(terms_count > 1 ? floats * sizeof(float) : 0, before);
        const struct card_memory of_work = fence(nvfp4_card_exponents_bytes(1, floats), before);

        *on_list[i].floats = fence(floats * sizeof(float), before);
        *back_list[i].floats = fence(floats * sizeof(float), before);
        memcpy((void *)(uintptr_t)on_list[i].floats->address, *list[i].weights,
               floats * sizeof(float));
        for (size_t term = 0; term < terms_count; term++) {
            on_list[i].terms[term] = (struct nvfp4_card_matrices){
                .memory = fence(card_matrix_bytes(rows, length), before),
                .exponents = fence(sizeof(int32_t), before),
                .count = 1,
                .rows = rows,
                .length = length,
            };
        }
        CHECK(model_card_set_matrix(card, on_list[i].terms, terms_count, *on_list[i].floats,
                                    of_rest, of_work, on_list[i].kind != MODEL_EMBEDDING) &&
              card_wait(card));
        kept.rows = rows;
        kept.length = length;
        for (size_t term = 0; term < terms_count; term++) {
            uint8_t exponent[sizeof(int32_t)];

            CHECK(nvfp4_card_put_at(card, &kept, 0, &list[i].terms[term]) &&
                  card_read(card, records, kept.memory, card_matrix_bytes(rows, length)) &&
                  card_read(card, exponent, kept.exponents, sizeof exponent));
            right &= fence_holds(on_list[i].terms[term].memory, records) &&
                     fence_holds(on_list[i].terms[term].exponents, exponent);
        }
        // The weights are as they were.
        right &= fence_holds(*on_list[i].floats, *list[i].weights);
    }
    CHECK(right);

    // The space of a run, both ways: the sizes of its matrices as a run
    // lays them out, and each of its pieces in memory of its own.
    const size_t space_bytes = model_card_back_bytes(shape, sequences, context);

    model_card_lay_space(&space, shape, sequences, context,
                         (struct card_memory){UINT64_C(1) << 40, space_bytes}, false, true);

    const size_t fields_count = card_fields_of(fields, &space, shape, sequences, context, true);

    // The numbers that the function itself writes to the card go through
    // the driver, which knows its own pieces alone: those four are pieces
    // of the card.
    struct card_memory *const written[] = {&space.tokens, &space.targets, &space.order,
                                           &space.starts};

    for (size_t i = 0; i < fields_count; i++) {
        bool through = false;

        for (size_t w = 0; w < COUNT(written); w++) {
            through |= fields[i].memory == written[w];
        }
        if (!through) {
            *fields[i].memory = fence(fields[i].bytes, before);
        } else if (!card_allocate(card, fields[i].memory, fields[i].bytes)) {
            CHECK(false);
            return;
        }
    }
    for (size_t term = 0; term < MODEL_TERMS_MAX; term++) {
        space.across_terms[term].exponents = space.values_terms[term].exponents;
        space.queries_turned[term].exponents = space.queries_terms[term].exponents;
        space.keys_turned[term].exponents = space.keys_terms[term].exponents;
        space.shares_turned[term].exponents = space.shares_terms[term].exponents;
    }

    // The way forward, and the way back.
    const struct card_memory shares = fence(shares_bytes, before);
    const struct card_memory vectors = fence(vectors_bytes, before);
    const size_t numbers = model_card_back_spare(shape, sequences, context);
    uint32_t *const spare = own(numbers * sizeof(uint32_t));

    CHECK(model_card_forward_in(card, shares, vectors, &on.model, made.tokens, sequences, context,
                                &space) &&
          card_wait(card));
    CHECK(fence_holds(shares, made.shares) && fence_holds(vectors, made.vectors));
    CHECK(model_card_back_in(card, &slopes.floats, &on.model, made.tokens, made.targets, shares,
                             vectors, sequences, context, own_key, &space, spare) &&
          card_wait(card));
    right = fence_holds(vectors, made.vectors);
    for (size_t i = 0; i < count; i++) {
        right &= fence_holds(*back_list[i].floats, *list[i].gradient);
    }
    CHECK(right && owned_kept() && card->failure == 0);

    fences_free();
    for (size_t w = 0; w < COUNT(written); w++) {
        card_free(card, *written[w]);
    }
    card_free(card, kept.exponents);
    card_free(card, kept.memory);
    free(records);
    free(made.vectors);
    free(made.shares);
    free(made.targets);
    free(made.tokens);
    free(memory);
    free(rest);
    for (size_t i = 0; i < count; i++) {
        for (size_t term = 0; term < terms[on_list[i].kind]; term++) {
            free_matrix(&list[i].terms[term]);
        }
        free(*list[i].weights);
        free(*list[i].gradient);
    }
}

// Where the memory of a card is memory of this process: models whose
// sizes all differ, with one term for each kind, with two, and with two
// for every second kind.
static void test_card_own(struct card *card)
{
    static const struct {
        struct model_shape shape;
        size_t sequences;
        size_t context;
        uint32_t two;
    } cases[] = {
        {{.tokens = 192, .width = 128, .hidden = 256, .blocks = 2}, 2, 64, 0},
        {{.tokens = 128, .width = 64, .hidden = 192, .blocks = 1}, 3, 128, 0x3ffff},
        {{.tokens = 64, .width = 192, .hidden = 64, .blocks = 1}, 1, 64, 0x2a5a5},
        {{.tokens = 64, .width = 64, .hidden = 128, .blocks = 3}, 1, 64, 0x15a5a},
    };

    for (size_t c = 0; c < COUNT(cases); c++) {
        struct model_shape shape = cases[c].shape;

        for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
            shape.terms[kind] = (cases[c].two >> kind & 1) != 0 ? 2 : 1;
        }
        card_own(card, &shape, cases[c].sequences, cases[c].context, (uint8_t)(40 * c + 1), false);
        card_own(card, &shape, cases[c].sequences, cases[c].context, (uint8_t)(40 * c + 1), true);
    }
}

void test_model_parts(void)
{
    test_sizes();
    test_take();
    test_laid();
    test_quantize();
    test_multiply();
    test_block_arrays();
    test_turn();
    test_random();
    test_vector();
    test_heads();
    test_card_entries();
    test_card_built();
    test_card_asked();
    test_card_laid();
    test_card_terms();
    test_card_fails();
    // Whether a card that is to be there opens is for the tests of the
    // cards to say.
    const size_t cards = check_cards();

    for (size_t index = 0; index < cards; index++) {
        struct card card;

        if (card_open(&card, index)) {
            if (check_card_here(&card)) {
                test_card_own(&card);
            }
            card_close(&card);
        }
    }
}
