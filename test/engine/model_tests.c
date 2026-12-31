// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/model.h"
#include "engine/model_card.h"

#include "crypto/bytes.h"
#include "crypto/keccak.h"
#include "engine/float32.h"
#include "test/check.h"
#include "test/engine/model_vectors.h"
#include "test/suites.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The numbers of the header.
static_assert(MODEL_HEAD == 64 && MODEL_TERMS_MAX == 2 && MODEL_KINDS == 18);
static_assert(MODEL_WIDTH_MAX == 65536 && MODEL_HIDDEN_MAX == 524288);
static_assert(MODEL_TOKENS_MAX == 524288 && MODEL_BLOCKS_MAX == 65536);
static_assert(MODEL_PLACES_MAX == 524288);

enum : size_t {
    // The most blocks of a model of the tests, and the most floats of one
    // of its matrices.
    BLOCKS_MAX = 4,
    FLOATS_MAX = 65536,
    // An array that a function writes is followed by this many bytes that
    // hold UNWRITTEN before the call.
    GUARD = 256,
    DIGEST_LEN = 32,
};

enum : uint8_t { UNWRITTEN = 0x5c };

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

static float float_of(uint32_t bits)
{
    float value;

    memcpy(&value, &bits, sizeof value);
    return value;
}

static uint32_t bits_of(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof bits);
    return bits;
}

// Memory of the tests, which is there or the tests end: so many bytes and
// GUARD more, all of them zero. After a matrix that is what the format has
// for vectors of zeros, so that a vector past the last one is read as one
// and refused by no other check than that of its number.
static void *taken(size_t bytes)
{
    void *const memory = calloc(bytes + GUARD, 1);

    if (memory == nullptr) {
        abort();
    }
    return memory;
}

// A number of two bytes, the lowest first.
static uint32_t two_bytes(const uint8_t *bytes)
{
    return (uint32_t)bytes[0] | (uint32_t)bytes[1] << 8;
}

// The floats of a term of a matrix, as model_vectors.h describes them.
static float drawn[FLOATS_MAX];

static void draw_floats(size_t count, uint8_t number, uint8_t kind, uint8_t block, uint8_t term,
                        int power)
{
    static const char label[] = "ResonanceNet model test floats";
    static uint8_t stream[2 * FLOATS_MAX];
    uint8_t input[sizeof label + 3];
    // Two to the power less 15, which a whole number of 16 bits is
    // multiplied with exactly.
    const float unit = float_of((uint32_t)(127 + power - 15) << 23);

    assert(count <= FLOATS_MAX);
    memcpy(input, label, sizeof label - 1);
    input[sizeof label - 1] = number;
    input[sizeof label] = kind;
    input[sizeof label + 1] = block;
    input[sizeof label + 2] = term;
    shake256(stream, 2 * count, input, sizeof input);
    for (size_t i = 0; i < count; i++) {
        drawn[i] = (float)((int)two_bytes(stream + 2 * i) - 32768) * unit;
    }
}

// How large the floats of the first term of a matrix are, by its kind.
static int power_of(enum model_kind kind)
{
    return kind == MODEL_EMBEDDING ? 0 : kind == MODEL_READ || kind == MODEL_SECOND ? -3 : -2;
}

// A model of the tests and what the two ways of it take and write. A model
// that is set from weights has them, and a gradient for each.
struct made {
    struct model model;
    struct model_block blocks[BLOCKS_MAX];
    struct model_floats weights;
    struct model_floats gradients;
    struct model_block_floats weight_blocks[BLOCKS_MAX];
    struct model_block_floats gradient_blocks[BLOCKS_MAX];
    size_t sequences;
    size_t context;
    uint32_t *tokens;
    uint32_t *targets;
    uint8_t key[NVFP4_KEY_BYTES];
    float *shares;
    float *vectors;
    uint8_t *memory;
    uint8_t *back_memory;
    float *set_memory;
    size_t shares_count;
    size_t vectors_count;
    size_t memory_bytes;
    size_t back_bytes;
};

// A matrix of such a model: its terms, where its weights and its gradient
// are kept, and what it is.
struct matrix {
    struct nvfp4 *terms;
    float **weights;
    float **gradient;
    enum model_kind kind;
    size_t block;
    size_t rows;
    size_t length;
};

enum : size_t { MATRICES_MAX = 2 + 6 * BLOCKS_MAX };

// The matrices of a model in the order in which model_vectors.h hashes
// their gradients: the embedding, the output matrix, and the six of each
// block. With `all`, those of the blocks that the model does not have as
// well.
static size_t list_matrices(struct matrix *list, struct made *made, bool all)
{
    const struct model_shape *const shape = &made->model.shape;
    const size_t width = shape->width;
    size_t count = 0;

    list[count++] = (struct matrix){made->model.embedding, &made->weights.embedding,
                                    &made->gradients.embedding, MODEL_EMBEDDING, 0,
                                    shape->tokens, width};
    list[count++] = (struct matrix){made->model.output, &made->weights.output,
                                    &made->gradients.output, MODEL_OUTPUT, 0, shape->tokens,
                                    width};
    for (size_t at = 0; at < (all ? BLOCKS_MAX : shape->blocks); at++) {
        struct model_block *const block = &made->blocks[at];
        struct model_block_floats *const kept = &made->weight_blocks[at];
        struct model_block_floats *const back = &made->gradient_blocks[at];

        list[count++] = (struct matrix){block->query, &kept->query, &back->query, MODEL_QUERY,
                                        at, width, width};
        list[count++] = (struct matrix){block->key, &kept->key, &back->key, MODEL_KEY, at, width,
                                        width};
        list[count++] = (struct matrix){block->value, &kept->value, &back->value, MODEL_VALUE,
                                        at, width, width};
        list[count++] = (struct matrix){block->read, &kept->read, &back->read, MODEL_READ, at,
                                        width, width};
        list[count++] = (struct matrix){block->first, &kept->first, &back->first, MODEL_FIRST,
                                        at, shape->hidden, width};
        list[count++] = (struct matrix){block->second, &kept->second, &back->second,
                                        MODEL_SECOND, at, width, shape->hidden};
    }
    return count;
}

static struct model_shape shape_of(const struct model_case *made)
{
    struct model_shape shape = {
        .tokens = made->tokens,
        .width = made->width,
        .hidden = made->hidden,
        .blocks = made->blocks,
    };

    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        shape.terms[kind] = (made->two >> kind & 1) != 0 ? 2 : 1;
    }
    return shape;
}

// Tokens of a case, or its targets: two bytes each from the stream over a
// label and the number of the case.
static uint32_t *draw_tokens(const char *label, uint8_t number, size_t count, size_t tokens)
{
    uint32_t *const drawn_tokens = taken(count * sizeof(uint32_t));
    uint8_t *const stream = taken(2 * count);
    uint8_t input[64];
    const size_t len = strlen(label);

    assert(len < sizeof input);
    memcpy(input, label, len);
    input[len] = number;
    shake256(stream, 2 * count, input, len + 1);
    for (size_t i = 0; i < count; i++) {
        drawn_tokens[i] = two_bytes(stream + 2 * i) % (uint32_t)tokens;
    }
    free(stream);
    return drawn_tokens;
}

// The model of a case. One with gradients is set from weights, which are
// the floats of the first term of each matrix; any other has every term
// of every matrix drawn and quantized by itself.
static void make_model(struct made *made, const struct model_case *from)
{
    static const char key_label[] = "ResonanceNet model test key";
    const struct model_shape shape = shape_of(from);
    const size_t places = from->sequences * from->context;
    const bool set = from->gradients != nullptr;
    struct matrix list[MATRICES_MAX];
    uint8_t input[sizeof key_label];
    size_t largest = 0;

    assert(shape.blocks <= BLOCKS_MAX);
    *made = (struct made){
        .model = {.shape = shape, .blocks = made->blocks},
        .weights = {.blocks = made->weight_blocks},
        .gradients = {.blocks = made->gradient_blocks},
        .sequences = from->sequences,
        .context = from->context,
    };

    const size_t count = list_matrices(list, made, false);

    for (size_t i = 0; i < count; i++) {
        const struct matrix *const matrix = &list[i];
        const size_t floats = matrix->rows * matrix->length;
        const size_t terms = shape.terms[matrix->kind];

        largest = floats > largest ? floats : largest;
        for (size_t term = 0; term < terms; term++) {
            matrix->terms[term] = (struct nvfp4){
                .elements = taken(nvfp4_elements_bytes(matrix->rows, matrix->length)),
                .scales = taken(nvfp4_scales_bytes(matrix->rows, matrix->length)),
                .rows = matrix->rows,
                .length = matrix->length,
            };
            if (set) {
                continue;
            }
            draw_floats(floats, from->number, (uint8_t)matrix->kind, (uint8_t)matrix->block,
                        (uint8_t)term, power_of(matrix->kind) - 4 * (int)term);
            if (matrix->kind == MODEL_EMBEDDING) {
                nvfp4_quantize(&matrix->terms[term], drawn);
            } else {
                nvfp4_quantize_transposable(&matrix->terms[term], drawn);
            }
        }
        if (set) {
            draw_floats(floats, from->number, (uint8_t)matrix->kind, (uint8_t)matrix->block, 0,
                        power_of(matrix->kind));
            *matrix->weights = taken(floats * sizeof(float));
            memcpy(*matrix->weights, drawn, floats * sizeof(float));
            *matrix->gradient = taken(floats * sizeof(float));
        }
    }
    if (set) {
        made->set_memory = taken(largest * sizeof(float));
        model_set(&made->model, &made->weights, made->set_memory);
        made->targets = draw_tokens("ResonanceNet model test targets", from->number, places,
                                    shape.tokens);
        memcpy(input, key_label, sizeof key_label - 1);
        input[sizeof key_label - 1] = from->number;
        shake256(made->key, sizeof made->key, input, sizeof input);
        made->back_bytes = model_back_bytes(&shape, from->sequences, from->context);
        made->back_memory = taken(made->back_bytes);
    }
    made->tokens = draw_tokens("ResonanceNet model test tokens", from->number, places,
                               shape.tokens);
    made->shares_count = places * shape.tokens;
    made->vectors_count = (shape.blocks + 1) * places * shape.width;
    made->memory_bytes = model_forward_bytes(&shape, from->sequences, from->context);
    made->shares = taken(made->shares_count * sizeof(float));
    made->vectors = taken(made->vectors_count * sizeof(float));
    made->memory = taken(made->memory_bytes);
}

static void free_model(struct made *made)
{
    struct matrix list[MATRICES_MAX];
    const size_t count = list_matrices(list, made, true);

    for (size_t i = 0; i < count; i++) {
        for (size_t term = 0; term < MODEL_TERMS_MAX; term++) {
            free(list[i].terms[term].elements);
            free(list[i].terms[term].scales);
        }
        free(*list[i].weights);
        free(*list[i].gradient);
    }
    free(made->tokens);
    free(made->targets);
    free(made->shares);
    free(made->vectors);
    free(made->memory);
    free(made->back_memory);
    free(made->set_memory);
}

// Runs a model with every byte that it is to write, and those that follow,
// set to `fill` before, and checks that those that follow are kept.
static void run(struct made *made, uint8_t fill)
{
    const size_t shares_bytes = made->shares_count * sizeof(float);
    const size_t vectors_bytes = made->vectors_count * sizeof(float);

    memset(made->shares, fill, shares_bytes + GUARD);
    memset(made->vectors, fill, vectors_bytes + GUARD);
    memset(made->memory, fill, made->memory_bytes + GUARD);
    model_forward(made->shares, made->vectors, &made->model, made->tokens, made->sequences,
                  made->context, made->memory);
    CHECK(all_bytes((const uint8_t *)(const void *)made->shares + shares_bytes, GUARD, fill));
    CHECK(all_bytes((const uint8_t *)(const void *)made->vectors + vectors_bytes, GUARD, fill));
    CHECK(all_bytes(made->memory + made->memory_bytes, GUARD, fill));
}

// The way back of a model that was run, in the same way.
static void run_back(struct made *made, uint8_t fill)
{
    struct matrix list[MATRICES_MAX];
    const size_t count = list_matrices(list, made, false);
    bool kept = true;

    for (size_t i = 0; i < count; i++) {
        memset(*list[i].gradient, fill, list[i].rows * list[i].length * sizeof(float) + GUARD);
    }
    memset(made->back_memory, fill, made->back_bytes + GUARD);
    model_back(&made->gradients, &made->model, made->tokens, made->targets, made->shares,
               made->vectors, made->sequences, made->context, made->key, made->back_memory);
    for (size_t i = 0; i < count; i++) {
        kept &= all_bytes((const uint8_t *)(const void *)(*list[i].gradient +
                                                          list[i].rows * list[i].length),
                          GUARD, fill);
    }
    CHECK(kept && all_bytes(made->back_memory + made->back_bytes, GUARD, fill));
}

// The digest of floats as model_vectors.h gives it: four bytes each, the
// lowest first. Floats are added to what is hashed, array by array.
static void hash_floats(struct keccak *sponge, const float *values, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        uint8_t bytes[4];

        store32_le(bytes, bits_of(values[i]));
        keccak_absorb(sponge, bytes, sizeof bytes);
    }
}

static void check_digest(struct keccak *sponge, const char *hex)
{
    uint8_t digest[DIGEST_LEN];
    uint8_t expected[DIGEST_LEN];

    keccak_squeeze(sponge, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, hex) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

static void check_floats_digest(const float *values, size_t count, const char *hex)
{
    struct keccak sponge;

    shake256_init(&sponge);
    hash_floats(&sponge, values, count);
    check_digest(&sponge, hex);
}

// The answers of the model of model_vectors.py: the way forward of every
// case, and the way back of those that have one.
static void test_cases(void)
{
    for (size_t i = 0; i < COUNT(model_cases); i++) {
        struct made made;

        make_model(&made, &model_cases[i]);
        CHECK(model_valid(&made.model));
        run(&made, UNWRITTEN);
        check_floats_digest(made.vectors, made.vectors_count, model_cases[i].vectors);
        check_floats_digest(made.shares, made.shares_count, model_cases[i].shares);
        if (model_cases[i].gradients != nullptr) {
            struct matrix list[MATRICES_MAX];
            const size_t count = list_matrices(list, &made, false);
            struct keccak sponge;

            run_back(&made, UNWRITTEN);
            shake256_init(&sponge);
            for (size_t at = 0; at < count; at++) {
                hash_floats(&sponge, *list[at].gradient, list[at].rows * list[at].length);
            }
            check_digest(&sponge, model_cases[i].gradients);
        }
        free_model(&made);
    }
}

static bool same(const float *a, const float *b, size_t count)
{
    return memcmp(a, b, count * sizeof(float)) == 0;
}

// A copy of floats, in memory of its own.
static float *copy_of(const float *values, size_t count)
{
    float *const copy = taken(count * sizeof(float));

    memcpy(copy, values, count * sizeof(float));
    return copy;
}

// What follows from the words of model.h.
static void test_kinds(void)
{
    struct made made;
    bool right = true;

    // The case of two sequences, two heads and two blocks.
    make_model(&made, &model_cases[1]);

    const size_t context = made.context;
    const size_t tokens = made.model.shape.tokens;
    const size_t width = made.model.shape.width;
    const size_t blocks = made.model.shape.blocks;
    const size_t places = made.sequences * context;

    assert(made.sequences == 2 && blocks == 2 && width == 2 * MODEL_HEAD);
    run(&made, UNWRITTEN);

    float *const shares = copy_of(made.shares, made.shares_count);
    float *const vectors = copy_of(made.vectors, made.vectors_count);

    // Nothing is read from the memory that a run works in, nor from what
    // it writes: whatever is there before, the floats are the same. And a
    // run changes nothing that the next one takes.
    run(&made, 0xa3);
    CHECK(same(made.shares, shares, made.shares_count));
    CHECK(same(made.vectors, vectors, made.vectors_count));
    run(&made, 0);
    CHECK(same(made.shares, shares, made.shares_count));
    CHECK(same(made.vectors, vectors, made.vectors_count));

    // The shares of a place are none below zero and come to one, as
    // float32.h says of them.
    for (size_t place = 0; place < places; place++) {
        double sum = 0;

        for (size_t token = 0; token < tokens; token++) {
            const double share = (double)shares[place * tokens + token];

            right &= share >= 0;
            sum += share;
        }
        right &= sum >= 1 - 0x1p-23 && sum <= 1 + 0x1p-23;
    }
    CHECK(right);
    // The vectors that go into the first block are those that the
    // embedding has for the tokens.
    float *const embedded = taken(tokens * width * sizeof(float));

    assert(made.model.shape.terms[MODEL_EMBEDDING] == 1);
    nvfp4_values(embedded, &made.model.embedding[0]);
    right = true;
    for (size_t place = 0; place < places; place++) {
        right &= same(vectors + place * width, embedded + made.tokens[place] * width, width);
    }
    CHECK(right);
    free(embedded);

    // The two sequences in the other order: so what is written for them.
    for (size_t place = 0; place < context; place++) {
        const uint32_t token = made.tokens[place];

        made.tokens[place] = made.tokens[context + place];
        made.tokens[context + place] = token;
    }
    run(&made, UNWRITTEN);
    for (size_t block = 0; block <= blocks; block++) {
        const float *const now = made.vectors + block * places * width;
        const float *const then = vectors + block * places * width;

        CHECK(same(now, then + context * width, context * width));
        CHECK(same(now + context * width, then, context * width));
    }
    CHECK(same(made.shares, shares + context * tokens, context * tokens));
    CHECK(same(made.shares + context * tokens, shares, context * tokens));
    memcpy(made.tokens, made.tokens + context, context * sizeof(uint32_t));

    // Two sequences of the same tokens are computed alike, and as one of
    // them is by itself: the first sequence here, twice.
    run(&made, UNWRITTEN);
    for (size_t block = 0; block <= blocks; block++) {
        const float *const both = made.vectors + block * places * width;

        CHECK(same(both, both + context * width, context * width));
        CHECK(same(both, vectors + block * places * width, context * width));
    }
    CHECK(same(made.shares, made.shares + context * tokens, context * tokens));
    CHECK(same(made.shares, shares, context * tokens));
    made.sequences = 1;
    made.shares_count = context * tokens;
    made.vectors_count = (blocks + 1) * context * width;
    made.memory_bytes = model_forward_bytes(&made.model.shape, 1, context);
    run(&made, UNWRITTEN);
    for (size_t block = 0; block <= blocks; block++) {
        CHECK(same(made.vectors + block * context * width, vectors + block * places * width,
                   context * width));
    }
    CHECK(same(made.shares, shares, context * tokens));

    // With matrices of zeros where the two halves of a block end, the
    // blocks add nothing: the vectors come out of each as they went in.
    memset(drawn, 0, sizeof drawn);
    for (size_t block = 0; block < blocks; block++) {
        for (size_t term = 0; term < made.model.shape.terms[MODEL_READ]; term++) {
            nvfp4_quantize_transposable(&made.blocks[block].read[term], drawn);
        }
        for (size_t term = 0; term < made.model.shape.terms[MODEL_SECOND]; term++) {
            nvfp4_quantize_transposable(&made.blocks[block].second[term], drawn);
        }
    }
    CHECK(model_valid(&made.model));
    run(&made, UNWRITTEN);
    for (size_t block = 0; block <= blocks; block++) {
        CHECK(same(made.vectors + block * context * width, vectors, context * width));
    }
    free(shares);
    free(vectors);
    free_model(&made);
}

// The case of model_vectors.h with a number.
static const struct model_case *case_of(uint8_t number)
{
    for (size_t i = 0; i < COUNT(model_cases); i++) {
        if (model_cases[i].number == number) {
            return &model_cases[i];
        }
    }
    abort();
}

static bool same_matrix(const struct nvfp4 *a, const struct nvfp4 *b)
{
    return a->rows == b->rows && a->length == b->length && a->exponent == b->exponent &&
           memcmp(a->elements, b->elements, nvfp4_elements_bytes(a->rows, a->length)) == 0 &&
           memcmp(a->scales, b->scales, nvfp4_scales_bytes(a->rows, a->length)) == 0;
}

// A model from its weights.
static void test_set(void)
{
    // Sizes that all differ with one term for each kind, then two terms.
    for (size_t which = 0; which < 2; which++) {
        struct model_case from = *case_of(19);
        struct matrix list[MATRICES_MAX];
        struct made made;

        from.two = which == 0 ? 0 : (UINT32_C(1) << MODEL_KINDS) - 1;
        make_model(&made, &from);

        const size_t count = list_matrices(list, &made, false);

        CHECK(model_valid(&made.model));
        for (size_t i = 0; i < count; i++) {
            const struct matrix *const matrix = &list[i];
            const size_t floats = matrix->rows * matrix->length;
            const float *const weights = *matrix->weights;
            float *const values = taken(floats * sizeof(float));
            struct nvfp4 nearest = {
                .elements = taken(nvfp4_elements_bytes(matrix->rows, matrix->length)),
                .scales = taken(nvfp4_scales_bytes(matrix->rows, matrix->length)),
                .rows = matrix->rows,
                .length = matrix->length,
            };
            bool right = true;

            // The first term is the matrix nearest to the weights: the
            // embedding by its vectors, every other both ways round. The
            // second is such a matrix of what the first leaves, which is
            // exact as a double and which the processor rounds to a float
            // as float32.h does.
            for (size_t term = 0; term <= which; term++) {
                if (matrix->kind == MODEL_EMBEDDING) {
                    nvfp4_quantize(&nearest, term == 0 ? weights : drawn);
                    CHECK(nvfp4_valid(&matrix->terms[term]));
                } else {
                    nvfp4_quantize_transposable(&nearest, term == 0 ? weights : drawn);
                    CHECK(nvfp4_transposable(&matrix->terms[term]));
                }
                right &= same_matrix(&matrix->terms[term], &nearest);
                nvfp4_values(values, &matrix->terms[0]);
                for (size_t at = 0; at < floats; at++) {
                    volatile double rest = (double)weights[at] - (double)values[at];
                    volatile float rounded = (float)rest;

                    drawn[at] = rounded;
                }
            }
            CHECK(right);
            free(values);
            free(nearest.elements);
            free(nearest.scales);
        }

        // The same model when it is set again, and with one term for each
        // kind also without the memory that a second term takes.
        struct made again;

        make_model(&again, &from);
        model_set(&again.model, &again.weights, which == 0 ? nullptr : again.set_memory);
        CHECK(model_valid(&again.model));
        for (size_t i = 0; i < count; i++) {
            struct matrix other[MATRICES_MAX];

            list_matrices(other, &again, false);
            for (size_t term = 0; term <= which; term++) {
                CHECK(same_matrix(&list[i].terms[term], &other[i].terms[term]));
            }
        }
        free_model(&again);
        free_model(&made);
    }
}

// The loss that the way back takes the gradients of: the sum over all
// places of minus the logarithm of the share of the token that follows.
static double loss_of(const struct made *made)
{
    const size_t tokens = made->model.shape.tokens;
    double loss = 0;

    for (size_t place = 0; place < made->sequences * made->context; place++) {
        loss -= log((double)made->shares[place * tokens + made->targets[place]]);
    }
    return loss;
}

// What follows from the words of model.h for the way back.
static void test_back_kinds(void)
{
    struct matrix list[MATRICES_MAX];
    struct made made;

    // Two sequences, two heads and two blocks, with one term for each kind.
    make_model(&made, case_of(19));

    const size_t count = list_matrices(list, &made, false);
    const size_t tokens = made.model.shape.tokens;
    const size_t width = made.model.shape.width;
    const size_t places = made.sequences * made.context;
    float *kept[MATRICES_MAX];
    bool right = true;

    run(&made, UNWRITTEN);

    float *const shares = copy_of(made.shares, made.shares_count);
    float *const vectors = copy_of(made.vectors, made.vectors_count);

    run_back(&made, UNWRITTEN);
    for (size_t i = 0; i < count; i++) {
        kept[i] = copy_of(*list[i].gradient, list[i].rows * list[i].length);
    }
    // The way back changes nothing of what it is given.
    CHECK(same(made.shares, shares, made.shares_count));
    CHECK(same(made.vectors, vectors, made.vectors_count));

    // Nothing is read from the memory that the way back works in, nor
    // from the gradients: whatever is there before, the floats are the
    // same, and under one key the gradients are.
    run_back(&made, 0xa3);
    for (size_t i = 0; i < count; i++) {
        right &= same(*list[i].gradient, kept[i], list[i].rows * list[i].length);
    }
    run_back(&made, 0);
    for (size_t i = 0; i < count; i++) {
        right &= same(*list[i].gradient, kept[i], list[i].rows * list[i].length);
    }
    CHECK(right);

    // The gradient of the vector of a token that stands nowhere is
    // nothing, and that of one that stands somewhere is something.
    right = true;
    for (size_t token = 0; token < tokens; token++) {
        const float *const row = made.gradients.embedding + token * width;
        bool stands = false;

        for (size_t place = 0; place < places; place++) {
            stands |= made.tokens[place] == token;
        }
        right &= all_bytes((const uint8_t *)(const void *)row, width * sizeof(float), 0) ==
                 !stands;
    }
    CHECK(right);

    // Under another key every gradient is another one, and like the
    // first: the two are rounded by other numbers, and what they have in
    // common is more than half of each. For the output matrix it is 0.97
    // of each, and it is less the further back a matrix lies, 0.68 for
    // the first one, as the rounding of every step on the way adds up.
    made.key[5] ^= 0x40;
    run_back(&made, UNWRITTEN);
    right = true;
    for (size_t i = 0; i < count; i++) {
        const float *const now = *list[i].gradient;
        const size_t floats = list[i].rows * list[i].length;
        double both = 0;
        double first = 0;
        double second = 0;

        for (size_t at = 0; at < floats; at++) {
            both += (double)now[at] * (double)kept[i][at];
            first += (double)kept[i][at] * (double)kept[i][at];
            second += (double)now[at] * (double)now[at];
        }
        right &= !same(now, kept[i], floats) && both * both > 0.5 * first * second;
    }
    CHECK(right);
    made.key[5] ^= 0x40;

    // Two sequences in the other order: the same gradients but for the
    // numbers that their rounding is drawn from, so again like the first.
    for (size_t place = 0; place < made.context; place++) {
        const uint32_t token = made.tokens[place];
        const uint32_t target = made.targets[place];

        made.tokens[place] = made.tokens[made.context + place];
        made.targets[place] = made.targets[made.context + place];
        made.tokens[made.context + place] = token;
        made.targets[made.context + place] = target;
    }
    run(&made, UNWRITTEN);
    run_back(&made, UNWRITTEN);
    right = true;
    for (size_t i = 0; i < count; i++) {
        const float *const now = *list[i].gradient;
        const size_t floats = list[i].rows * list[i].length;
        double both = 0;
        double first = 0;
        double second = 0;

        for (size_t at = 0; at < floats; at++) {
            both += (double)now[at] * (double)kept[i][at];
            first += (double)kept[i][at] * (double)kept[i][at];
            second += (double)now[at] * (double)now[at];
        }
        right &= both * both > 0.5 * first * second;
    }
    CHECK(right);

    for (size_t i = 0; i < count; i++) {
        free(kept[i]);
    }
    free(shares);
    free(vectors);
    free_model(&made);
}

// The gradients are how the loss changes: with the weights of one matrix
// a fiftieth of their size further against their gradient, the loss comes
// down by the step times the square of the size of the gradient. The loss
// bends on that way, and the matrices of a model are not its weights, so
// a quarter either way is left. With two terms for each kind, which is
// the weights nearly to their last bits.
static void test_downhill(void)
{
    struct matrix list[MATRICES_MAX];
    struct made made;

    make_model(&made, case_of(20));

    const size_t count = list_matrices(list, &made, false);
    bool right = true;

    run(&made, UNWRITTEN);
    run_back(&made, UNWRITTEN);

    const double loss = loss_of(&made);

    for (size_t i = 0; i < count; i++) {
        const size_t floats = list[i].rows * list[i].length;
        float *const weights = *list[i].weights;
        const float *const gradient = *list[i].gradient;
        float *const before = copy_of(weights, floats);
        double of_gradient = 0;
        double of_weights = 0;

        for (size_t at = 0; at < floats; at++) {
            of_gradient += (double)gradient[at] * (double)gradient[at];
            of_weights += (double)weights[at] * (double)weights[at];
        }
        const double step = 0.02 * sqrt(of_weights / of_gradient);

        for (size_t at = 0; at < floats; at++) {
            weights[at] = (float)((double)weights[at] - step * (double)gradient[at]);
        }
        model_set(&made.model, &made.weights, made.set_memory);
        run(&made, UNWRITTEN);

        const double change = loss_of(&made) - loss;

        right &= of_gradient > 0 && change < -0.75 * step * of_gradient &&
                 change > -1.25 * step * of_gradient;
        memcpy(weights, before, floats * sizeof(float));
        free(before);
    }
    CHECK(right);
    free_model(&made);
}

// A model learns: steps of the way forward, the way back and
// float32_adam() on the same sequence bring its loss there down, from that
// of a guess among all tokens to less than a third of it.
static void test_learns(void)
{
    enum : size_t { STEPS = 60 };
    struct matrix list[MATRICES_MAX];
    struct made made;
    float *means[MATRICES_MAX];
    float *squares[MATRICES_MAX];

    // The smallest model, with one term for each kind.
    make_model(&made, case_of(18));

    const size_t count = list_matrices(list, &made, false);
    const double places = (double)(made.sequences * made.context);
    double first = 0;
    double last = 0;

    for (size_t i = 0; i < count; i++) {
        means[i] = taken(list[i].rows * list[i].length * sizeof(float));
        squares[i] = taken(list[i].rows * list[i].length * sizeof(float));
    }
    for (size_t step = 0; step <= STEPS; step++) {
        run(&made, UNWRITTEN);
        last = loss_of(&made) / places;
        first = step == 0 ? last : first;
        if (step == STEPS) {
            break;
        }
        // A key for each step.
        made.key[0] = (uint8_t)step;
        run_back(&made, UNWRITTEN);
        for (size_t i = 0; i < count; i++) {
            float32_adam(*list[i].weights, means[i], squares[i], *list[i].gradient,
                         list[i].rows * list[i].length, 0x1p-6f, 0.1f, 0.05f, 0x1p-20f);
        }
        model_set(&made.model, &made.weights, made.set_memory);
    }
    CHECK(first > 3.5 && first < 5.5 && last < first / 3);
    for (size_t i = 0; i < count; i++) {
        free(means[i]);
        free(squares[i]);
    }
    free_model(&made);
}

// The shapes that are within the limits.
static void test_shapes(void)
{
    static const size_t sizes[] = {0, 1, 63, 65, 96, 127, 64 + 32};
    const struct model_shape good = shape_of(&model_cases[1]);
    struct model_shape shape = good;

    CHECK(model_shape_valid(&good));
    // The smallest, and the largest.
    shape.tokens = shape.width = shape.hidden = MODEL_HEAD;
    shape.blocks = 1;
    CHECK(model_shape_valid(&shape));
    shape.tokens = MODEL_TOKENS_MAX;
    shape.width = MODEL_WIDTH_MAX;
    shape.hidden = MODEL_HIDDEN_MAX;
    shape.blocks = MODEL_BLOCKS_MAX;
    CHECK(model_shape_valid(&shape));
    // One size beyond its limit, each in turn, and no block.
    shape.tokens += MODEL_HEAD;
    CHECK(!model_shape_valid(&shape));
    shape.tokens -= MODEL_HEAD;
    shape.width += MODEL_HEAD;
    CHECK(!model_shape_valid(&shape));
    shape.width -= MODEL_HEAD;
    shape.hidden += MODEL_HEAD;
    CHECK(!model_shape_valid(&shape));
    shape.hidden -= MODEL_HEAD;
    shape.blocks += 1;
    CHECK(!model_shape_valid(&shape));
    shape.blocks = 0;
    CHECK(!model_shape_valid(&shape));
    shape.blocks = 1;
    CHECK(model_shape_valid(&shape));
    // Sizes that are not whole heads, and none.
    for (size_t i = 0; i < COUNT(sizes); i++) {
        shape = good;
        shape.tokens = sizes[i];
        CHECK(!model_shape_valid(&shape));
        shape = good;
        shape.width = sizes[i];
        CHECK(!model_shape_valid(&shape));
        shape = good;
        shape.hidden = sizes[i];
        CHECK(!model_shape_valid(&shape));
    }
    // No term and three terms, of each kind in turn.
    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        shape = good;
        shape.terms[kind] = 0;
        CHECK(!model_shape_valid(&shape));
        shape.terms[kind] = 2;
        CHECK(model_shape_valid(&shape));
        shape.terms[kind] = 3;
        CHECK(!model_shape_valid(&shape));
    }
}

// The models that the way forward takes.
static void test_valid(void)
{
    // Two blocks with one term for each kind, with two, and with two for
    // every second kind and for the others.
    static const uint32_t two[] = {0, (UINT32_C(1) << MODEL_KINDS) - 1, 0x15555, 0x2aaaa};

    for (size_t which = 0; which < COUNT(two); which++) {
        struct model_case from = model_cases[1];
        struct matrix names[MATRICES_MAX];
        struct made made;

        from.two = two[which];
        make_model(&made, &from);

        const size_t count = list_matrices(names, &made, false);

        CHECK(model_valid(&made.model));
        for (size_t i = 0; i < count; i++) {
            const size_t terms = made.model.shape.terms[names[i].kind];

            for (size_t term = 0; term < MODEL_TERMS_MAX; term++) {
                struct nvfp4 *const matrix = &names[i].terms[term];
                const struct nvfp4 kept = *matrix;
                const bool counts = term < terms;
                uint8_t *const scale = counts ? &matrix->scales[matrix->rows / 2 *
                                                                (matrix->length / NVFP4_BLOCK)]
                                              : nullptr;

                // Other sizes than the shape gives: of a term that the
                // kind has, not of one that it has not.
                matrix->rows += MODEL_HEAD;
                CHECK(model_valid(&made.model) == !counts);
                matrix->rows = kept.rows;
                matrix->length += MODEL_HEAD;
                CHECK(model_valid(&made.model) == !counts);
                matrix->length = kept.length;
                if (!counts) {
                    continue;
                }
                // A matrix of the two sizes the other way round.
                if (kept.rows != kept.length) {
                    matrix->rows = kept.length;
                    matrix->length = kept.rows;
                    CHECK(!model_valid(&made.model));
                    *matrix = kept;
                }
                // An exponent beyond the limits, and a scale that the
                // format does not have.
                matrix->exponent = NVFP4_EXPONENT_MAX + 1;
                CHECK(!model_valid(&made.model));
                matrix->exponent = kept.exponent;
                const uint8_t scale_kept = *scale;

                *scale = NVFP4_SCALE_MAX + 1;
                CHECK(!model_valid(&made.model));
                // A scale that the vectors beside its own do not have,
                // with the same exponent: a valid matrix, whose transpose
                // is none. The embedding may be one, and no other matrix.
                *scale = scale_kept ^ 1;
                CHECK(nvfp4_valid(matrix) && !nvfp4_transposable(matrix));
                CHECK(model_valid(&made.model) == (names[i].kind == MODEL_EMBEDDING));
                *scale = scale_kept;
                CHECK(model_valid(&made.model));
            }
        }
        // A shape that is not valid.
        made.model.shape.blocks = 0;
        CHECK(!model_valid(&made.model));
        made.model.shape.blocks = from.blocks;
        made.model.shape.width += 1;
        CHECK(!model_valid(&made.model));
        made.model.shape.width -= 1;
        CHECK(model_valid(&made.model));
        free_model(&made);
    }
}

// What a call is made with, for the tests that make it on a stack of its
// own or in a process of its own.
struct call {
    struct made *made;
    struct model_shape shape;
    size_t sequences;
    size_t context;
};

static void run_forward(void *argument)
{
    const struct call *const call = argument;
    struct made *const made = call->made;

    model_forward(made->shares, made->vectors, &made->model, made->tokens, call->sequences,
                  call->context, made->memory);
}

static void run_bytes(void *argument)
{
    const struct call *const call = argument;
    volatile size_t bytes = model_forward_bytes(&call->shape, call->sequences, call->context);

    (void)bytes;
}

// What the functions refuse ends in abort().
static void test_refused(void)
{
    struct made made;
    struct call call;

    make_model(&made, &model_cases[0]);
    call = (struct call){&made, made.model.shape, made.sequences, made.context};
    CHECK(!check_aborts(run_forward, &call));
    CHECK(!check_aborts(run_bytes, &call));

    // No sequence, no place, a context that is not whole heads.
    call.sequences = 0;
    CHECK(check_aborts(run_forward, &call) && check_aborts(run_bytes, &call));
    call.sequences = 1;
    call.context = 0;
    CHECK(check_aborts(run_forward, &call) && check_aborts(run_bytes, &call));
    call.context = MODEL_HEAD + 1;
    CHECK(check_aborts(run_forward, &call) && check_aborts(run_bytes, &call));
    call.context = MODEL_HEAD / 2;
    CHECK(check_aborts(run_forward, &call) && check_aborts(run_bytes, &call));
    // More places than are computed at a time: in one sequence, and in
    // many. As many as that are counted.
    call.context = MODEL_PLACES_MAX + MODEL_HEAD;
    CHECK(check_aborts(run_forward, &call) && check_aborts(run_bytes, &call));
    call.context = MODEL_PLACES_MAX;
    CHECK(!check_aborts(run_bytes, &call));
    call.sequences = 2;
    CHECK(check_aborts(run_forward, &call) && check_aborts(run_bytes, &call));
    call.context = MODEL_HEAD;
    call.sequences = MODEL_PLACES_MAX / MODEL_HEAD;
    CHECK(!check_aborts(run_bytes, &call));
    call.sequences += 1;
    CHECK(check_aborts(run_forward, &call) && check_aborts(run_bytes, &call));
    // So many sequences that their places are a number of fewer bits.
    call.sequences = SIZE_MAX / MODEL_HEAD + 2;
    CHECK(check_aborts(run_forward, &call) && check_aborts(run_bytes, &call));
    call.sequences = made.sequences;
    call.context = made.context;

    // A shape that is not valid, and a model that is not.
    call.shape.hidden = 0;
    CHECK(check_aborts(run_bytes, &call));
    made.model.shape.terms[MODEL_SHARES] = 3;
    CHECK(check_aborts(run_forward, &call));
    made.model.shape.terms[MODEL_SHARES] = 1;
    made.model.output[0].exponent -= 100;
    CHECK(check_aborts(run_forward, &call));
    made.model.output[0].exponent += 100;
    CHECK(!check_aborts(run_forward, &call));

    // A token that the model does not have: the first, and the last.
    made.tokens[0] = (uint32_t)made.model.shape.tokens;
    CHECK(check_aborts(run_forward, &call));
    made.tokens[0] = (uint32_t)made.model.shape.tokens - 1;
    CHECK(!check_aborts(run_forward, &call));
    made.tokens[made.context - 1] = UINT32_MAX;
    CHECK(check_aborts(run_forward, &call));
    free_model(&made);
}

// The arrays of a call where the process has no memory behind them, and
// then none before them: nothing is read or written outside them.
static void test_fenced(void)
{
    enum : size_t { SPANS = 4 };

    for (size_t which = 0; which < 2; which++) {
        // One term for each kind, and two.
        const struct model_case *const from = &model_cases[which == 0 ? 1 : 4];
        struct made made;

        make_model(&made, from);
        run(&made, UNWRITTEN);

        const size_t places = made.sequences * made.context;
        const size_t bytes[SPANS] = {
            made.shares_count * sizeof(float),
            made.vectors_count * sizeof(float),
            places * sizeof(uint32_t),
            made.memory_bytes,
        };

        for (size_t before = 0; before < 2; before++) {
            uint8_t *spans[SPANS];
            uint8_t *at[SPANS];
            size_t lens[SPANS];

            for (size_t i = 0; i < SPANS; i++) {
                spans[i] = check_fenced(bytes[i], &lens[i]);
                at[i] = before != 0 ? spans[i] : spans[i] + lens[i] - bytes[i];
            }
            float *const shares = (float *)(void *)at[0];
            float *const vectors = (float *)(void *)at[1];
            uint32_t *const tokens = (uint32_t *)(void *)at[2];

            memcpy(tokens, made.tokens, bytes[2]);
            model_forward(shares, vectors, &made.model, tokens, made.sequences, made.context,
                          at[3]);
            CHECK(same(shares, made.shares, made.shares_count));
            CHECK(same(vectors, made.vectors, made.vectors_count));
            for (size_t i = 0; i < SPANS; i++) {
                check_unfenced(spans[i], lens[i]);
            }
        }
        free_model(&made);
    }
}

static void run_back_call(void *argument)
{
    const struct call *const call = argument;
    struct made *const made = call->made;

    model_back(&made->gradients, &made->model, made->tokens, made->targets, made->shares,
               made->vectors, call->sequences, call->context, made->key, made->back_memory);
}

static void run_back_bytes(void *argument)
{
    const struct call *const call = argument;
    volatile size_t bytes = model_back_bytes(&call->shape, call->sequences, call->context);

    (void)bytes;
}

static void run_set(void *argument)
{
    const struct call *const call = argument;

    model_set(&call->made->model, &call->made->weights, call->made->set_memory);
}

// What the way back and the setting of a model refuse.
static void test_back_refused(void)
{
    struct matrix list[MATRICES_MAX];
    struct made made;
    struct call call;

    make_model(&made, case_of(18));
    run(&made, UNWRITTEN);
    call = (struct call){&made, made.model.shape, made.sequences, made.context};
    CHECK(!check_aborts(run_back_call, &call) && !check_aborts(run_back_bytes, &call));
    CHECK(!check_aborts(run_set, &call));

    // No sequence, a context that is not whole heads, and more places
    // than are computed at a time.
    call.sequences = 0;
    CHECK(check_aborts(run_back_call, &call) && check_aborts(run_back_bytes, &call));
    call.sequences = 1;
    call.context = MODEL_HEAD + 1;
    CHECK(check_aborts(run_back_call, &call) && check_aborts(run_back_bytes, &call));
    call.context = MODEL_PLACES_MAX + MODEL_HEAD;
    CHECK(check_aborts(run_back_call, &call) && check_aborts(run_back_bytes, &call));
    call.context = MODEL_PLACES_MAX;
    CHECK(!check_aborts(run_back_bytes, &call));
    call.sequences = 2;
    CHECK(check_aborts(run_back_call, &call) && check_aborts(run_back_bytes, &call));
    call.sequences = made.sequences;
    call.context = made.context;

    // A shape that is not valid, for the bytes, for the way back and for
    // the setting of a model.
    call.shape.width = 0;
    CHECK(check_aborts(run_back_bytes, &call));
    made.model.shape.terms[MODEL_GRADIENTS] = 3;
    CHECK(check_aborts(run_back_call, &call) && check_aborts(run_set, &call));
    made.model.shape.terms[MODEL_GRADIENTS] = 1;
    made.model.shape.blocks = 0;
    CHECK(check_aborts(run_back_call, &call) && check_aborts(run_set, &call));
    made.model.shape.blocks = 1;
    CHECK(!check_aborts(run_back_call, &call) && !check_aborts(run_set, &call));

    // A model that is not valid for the way back, and matrices of other
    // sizes than the shape gives for the setting, each in turn.
    const size_t count = list_matrices(list, &made, false);

    for (size_t i = 0; i < count; i++) {
        struct nvfp4 *const matrix = &list[i].terms[0];

        matrix->rows += MODEL_HEAD;
        CHECK(check_aborts(run_set, &call) && check_aborts(run_back_call, &call));
        matrix->rows -= MODEL_HEAD;
        matrix->length += MODEL_HEAD;
        CHECK(check_aborts(run_set, &call));
        matrix->length -= MODEL_HEAD;
        matrix->exponent += 200;
        CHECK(check_aborts(run_back_call, &call));
        matrix->exponent -= 200;
    }
    CHECK(!check_aborts(run_back_call, &call) && !check_aborts(run_set, &call));

    // A token or a target that the model does not have: at the first
    // place, and at the last.
    made.targets[0] = (uint32_t)made.model.shape.tokens;
    CHECK(check_aborts(run_back_call, &call));
    made.targets[0] = (uint32_t)made.model.shape.tokens - 1;
    CHECK(!check_aborts(run_back_call, &call));
    made.targets[made.context - 1] = UINT32_MAX;
    CHECK(check_aborts(run_back_call, &call));
    made.targets[made.context - 1] = 0;
    made.tokens[0] = (uint32_t)made.model.shape.tokens;
    CHECK(check_aborts(run_back_call, &call));
    made.tokens[0] = 0;
    made.tokens[made.context - 1] = (uint32_t)made.model.shape.tokens;
    CHECK(check_aborts(run_back_call, &call));
    free_model(&made);
}

// The arrays of the way back where the process has no memory behind
// them, and then none before them.
static void test_back_fenced(void)
{
    enum : size_t { SPANS = 5 };

    for (size_t which = 0; which < 2; which++) {
        // One term for each kind, and two.
        struct matrix list[MATRICES_MAX];
        struct made made;

        make_model(&made, case_of(which == 0 ? 18 : 20));
        run(&made, UNWRITTEN);
        run_back(&made, UNWRITTEN);

        const size_t count = list_matrices(list, &made, false);
        const size_t places = made.sequences * made.context;
        const size_t bytes[SPANS] = {
            made.shares_count * sizeof(float),
            made.vectors_count * sizeof(float),
            places * sizeof(uint32_t),
            places * sizeof(uint32_t),
            made.back_bytes,
        };

        for (size_t before = 0; before < 2; before++) {
            uint8_t *fences[MATRICES_MAX];
            size_t fence_lens[MATRICES_MAX];
            uint8_t *spans[SPANS];
            uint8_t *at[SPANS];
            size_t lens[SPANS];
            bool right = true;

            for (size_t i = 0; i < SPANS; i++) {
                spans[i] = check_fenced(bytes[i], &lens[i]);
                at[i] = before != 0 ? spans[i] : spans[i] + lens[i] - bytes[i];
            }
            // The gradients: the arrays of a model of the same shape,
            // each at a fence.
            struct made other = made;
            struct matrix others[MATRICES_MAX];

            other.gradients.blocks = other.gradient_blocks;
            list_matrices(others, &other, false);
            for (size_t i = 0; i < count; i++) {
                const size_t floats = list[i].rows * list[i].length * sizeof(float);

                fences[i] = check_fenced(floats, &fence_lens[i]);
                *others[i].gradient = (float *)(void *)(
                    before != 0 ? fences[i] : fences[i] + fence_lens[i] - floats);
            }
            memcpy(at[0], made.shares, bytes[0]);
            memcpy(at[1], made.vectors, bytes[1]);
            memcpy(at[2], made.tokens, bytes[2]);
            memcpy(at[3], made.targets, bytes[3]);
            model_back(&other.gradients, &made.model, (const uint32_t *)(const void *)at[2],
                       (const uint32_t *)(const void *)at[3], (const float *)(const void *)at[0],
                       (const float *)(const void *)at[1], made.sequences, made.context, made.key,
                       at[4]);
            for (size_t i = 0; i < count; i++) {
                right &= same(*others[i].gradient, *list[i].gradient,
                              list[i].rows * list[i].length);
                check_unfenced(fences[i], fence_lens[i]);
            }
            CHECK(right);
            for (size_t i = 0; i < SPANS; i++) {
                check_unfenced(spans[i], lens[i]);
            }
        }
        free_model(&made);
    }
}

#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)

// The functions use less of the stack than model.h says.
static void test_stack(void)
{
    enum : size_t { MOST = 32 * 1024 };

    for (size_t which = 0; which < 2; which++) {
        struct made made;
        struct call call;

        make_model(&made, &model_cases[which == 0 ? 1 : 4]);
        call = (struct call){&made, made.model.shape, made.sequences, made.context};
        CHECK(check_stack(run_forward, &call).len < MOST);
        CHECK(check_stack(run_bytes, &call).len < MOST);
        free_model(&made);
        // And the way back, with the setting of the model before it.
        make_model(&made, case_of(which == 0 ? 19 : 20));
        call = (struct call){&made, made.model.shape, made.sequences, made.context};
        CHECK(check_stack(run_set, &call).len < MOST);
        run(&made, UNWRITTEN);
        CHECK(check_stack(run_back_call, &call).len < MOST);
        CHECK(check_stack(run_back_bytes, &call).len < MOST);
        free_model(&made);
    }
}

#endif

// On a card. What the functions of model_card.h leave in the memory of a
// card is what their namesakes write on the processor, bit for bit: the
// matrices of a model from its weights, the shares and the vectors of the
// way forward, and the gradients of the way back, for every case of
// model_vectors.h.

// A piece of the memory of a card at a multiple of 64 bytes, between bytes
// that hold UNWRITTEN: GUARD of them at least before it, and GUARD behind
// it.
struct piece {
    struct card_memory all;
    struct card_memory part;
};

static bool piece_take(struct card *card, struct piece *piece, size_t bytes)
{
    uint8_t guard[GUARD + 64];

    *piece = (struct piece){0};
    if (!card_allocate(card, &piece->all, GUARD + 64 + bytes + GUARD)) {
        return false;
    }
    const size_t lead = GUARD + (size_t)((64 - (piece->all.address + GUARD) % 64) % 64);

    piece->part = card_part(piece->all, lead, bytes);
    memset(guard, UNWRITTEN, sizeof guard);
    return card_write(card, piece->all, guard, lead) &&
           card_write(card, card_part(piece->all, lead + bytes, GUARD), guard, GUARD);
}

// Whether the bytes around a piece are as they were.
static bool piece_kept(struct card *card, const struct piece *piece)
{
    const size_t lead = (size_t)(piece->part.address - piece->all.address);
    uint8_t guard[GUARD + 64];

    return card_read(card, guard, piece->all, lead) && all_bytes(guard, lead, UNWRITTEN) &&
           card_read(card, guard, card_part(piece->all, lead + piece->part.bytes, GUARD),
                     GUARD) &&
           all_bytes(guard, GUARD, UNWRITTEN);
}

// A model of the tests on a card, and the pieces of what its functions
// take and write there.
enum : size_t {
    ON_MODEL,
    ON_WEIGHTS,
    ON_GRADIENTS,
    ON_SET,
    ON_SHARES,
    ON_VECTORS,
    ON_MEMORY,
    ON_PIECES,
};

struct on_card {
    struct model_card model;
    struct model_card_block blocks[BLOCKS_MAX];
    struct model_card_floats weights;
    struct model_card_floats gradients;
    struct model_card_block_floats weight_blocks[BLOCKS_MAX];
    struct model_card_block_floats gradient_blocks[BLOCKS_MAX];
    struct piece pieces[ON_PIECES];
};

// A matrix of such a model: its terms, and where its weights and its
// gradient lie.
struct card_matrix {
    struct nvfp4_card_matrices *terms;
    struct card_memory *weights;
    struct card_memory *gradient;
};

// The matrices of a model on a card, in the order of list_matrices().
static size_t list_card(struct card_matrix *list, struct on_card *on)
{
    size_t count = 0;

    list[count++] = (struct card_matrix){on->model.embedding, &on->weights.embedding,
                                         &on->gradients.embedding};
    list[count++] = (struct card_matrix){on->model.output, &on->weights.output,
                                         &on->gradients.output};
    for (size_t at = 0; at < on->model.shape.blocks; at++) {
        struct model_card_block *const block = &on->blocks[at];
        struct model_card_block_floats *const kept = &on->weight_blocks[at];
        struct model_card_block_floats *const back = &on->gradient_blocks[at];

        list[count++] = (struct card_matrix){block->query, &kept->query, &back->query};
        list[count++] = (struct card_matrix){block->key, &kept->key, &back->key};
        list[count++] = (struct card_matrix){block->value, &kept->value, &back->value};
        list[count++] = (struct card_matrix){block->read, &kept->read, &back->read};
        list[count++] = (struct card_matrix){block->first, &kept->first, &back->first};
        list[count++] = (struct card_matrix){block->second, &kept->second, &back->second};
    }
    return count;
}

// The bytes of the pieces of a model on a card and of a run of it.
static void card_bytes(size_t bytes[static ON_PIECES], const struct made *made)
{
    const struct model_shape *const shape = &made->model.shape;

    bytes[ON_MODEL] = model_card_bytes(shape);
    bytes[ON_WEIGHTS] = model_card_floats_bytes(shape);
    bytes[ON_GRADIENTS] = model_card_floats_bytes(shape);
    bytes[ON_SET] = model_card_set_bytes(shape);
    bytes[ON_SHARES] = made->shares_count * sizeof(float);
    bytes[ON_VECTORS] = made->vectors_count * sizeof(float);
    bytes[ON_MEMORY] = model_card_back_bytes(shape, made->sequences, made->context);
}

// Lays a model out in the pieces that it has.
static void card_lay(struct on_card *on, const struct model_shape *shape)
{
    on->model = (struct model_card){.shape = *shape, .blocks = on->blocks};
    model_card_lay(&on->model, on->pieces[ON_MODEL].part);
    model_card_floats_lay(&on->weights, on->weight_blocks, shape, on->pieces[ON_WEIGHTS].part);
    model_card_floats_lay(&on->gradients, on->gradient_blocks, shape,
                          on->pieces[ON_GRADIENTS].part);
}

// A case on a card: the model as the processor has it, from its weights
// where the case has gradients and term by term where it has none; what
// the model says; and its gradients. The memory that the programs work in
// holds `fill` in every byte before the way forward, and the other bits
// before the way back: nothing is read from it that was not written.
static void card_case(struct card *card, const struct model_case *from, uint8_t fill)
{
    const bool set = from->gradients != nullptr;
    struct matrix list[MATRICES_MAX];
    struct card_matrix on_list[MATRICES_MAX];
    size_t bytes[ON_PIECES];
    struct made made;
    struct on_card on = {0};
    size_t largest = 0;
    bool right = true;

    make_model(&made, from);
    run(&made, UNWRITTEN);
    if (set) {
        run_back(&made, UNWRITTEN);
    }
    card_bytes(bytes, &made);
    for (size_t i = 0; i < ON_PIECES; i++) {
        if (!piece_take(card, &on.pieces[i], bytes[i])) {
            CHECK(false);
            free_model(&made);
            return;
        }
    }
    card_lay(&on, &made.model.shape);

    const size_t count = list_matrices(list, &made, false);

    CHECK(list_card(on_list, &on) == count);
    for (size_t i = 0; i < count; i++) {
        const size_t floats = list[i].rows * list[i].length;

        largest = floats > largest ? floats : largest;
        if (set) {
            CHECK(card_write(card, *on_list[i].weights, *list[i].weights,
                             floats * sizeof(float)));
            continue;
        }
        for (size_t term = 0; term < made.model.shape.terms[list[i].kind]; term++) {
            CHECK(nvfp4_card_put_at(card, &on_list[i].terms[term], 0, &list[i].terms[term]));
        }
    }
    if (set) {
        CHECK(model_card_set(card, &on.model, &on.weights, on.pieces[ON_SET].part));
    }

    // The matrices of the model.
    struct nvfp4 fetched = {.elements = taken(largest / 2), .scales = taken(largest / 16)};

    for (size_t i = 0; i < count; i++) {
        for (size_t term = 0; term < made.model.shape.terms[list[i].kind]; term++) {
            fetched.rows = list[i].rows;
            fetched.length = list[i].length;
            fetched.exponent = 12345;
            CHECK(nvfp4_card_get_at(card, &fetched, &on_list[i].terms[term], 0));
            right &= same_matrix(&fetched, &list[i].terms[term]);
        }
    }
    CHECK(right);

    // The way forward.
    const size_t most = made.shares_count > made.vectors_count ? made.shares_count
                                                               : made.vectors_count;
    float *const got = taken((most > largest ? most : largest) * sizeof(float));
    uint8_t *const filled = taken(bytes[ON_MEMORY]);

    memset(filled, fill, bytes[ON_MEMORY]);
    CHECK(card_write(card, on.pieces[ON_MEMORY].part, filled, bytes[ON_MEMORY]));
    CHECK(model_card_forward(card, on.pieces[ON_SHARES].part, on.pieces[ON_VECTORS].part,
                             &on.model, made.tokens, made.sequences, made.context,
                             on.pieces[ON_MEMORY].part));
    CHECK(card_read(card, got, on.pieces[ON_VECTORS].part, bytes[ON_VECTORS]));
    CHECK(same(got, made.vectors, made.vectors_count));
    CHECK(card_read(card, got, on.pieces[ON_SHARES].part, bytes[ON_SHARES]));
    CHECK(same(got, made.shares, made.shares_count));

    // The way back.
    if (set) {
        const size_t numbers = model_card_back_spare(&made.model.shape, made.sequences,
                                                     made.context);
        uint32_t *const spare = taken(numbers * sizeof(uint32_t));

        memset(spare, fill, numbers * sizeof(uint32_t) + GUARD);
        memset(filled, (uint8_t)~fill, bytes[ON_MEMORY]);
        CHECK(card_write(card, on.pieces[ON_MEMORY].part, filled, bytes[ON_MEMORY]));
        CHECK(model_card_back(card, &on.gradients, &on.model, made.tokens, made.targets,
                              on.pieces[ON_SHARES].part, on.pieces[ON_VECTORS].part,
                              made.sequences, made.context, made.key,
                              on.pieces[ON_MEMORY].part, spare));
        right = true;
        for (size_t i = 0; i < count; i++) {
            const size_t floats = list[i].rows * list[i].length;

            CHECK(card_read(card, got, *on_list[i].gradient, floats * sizeof(float)));
            right &= same(got, *list[i].gradient, floats);
        }
        CHECK(right);
        // The vectors are as the way forward left them.
        CHECK(card_read(card, got, on.pieces[ON_VECTORS].part, bytes[ON_VECTORS]));
        CHECK(same(got, made.vectors, made.vectors_count));
        CHECK(all_bytes((const uint8_t *)(const void *)(spare + numbers), GUARD, fill));
        free(spare);
    }
    // Nothing was written beside a piece, and the card is good.
    right = true;
    for (size_t i = 0; i < ON_PIECES; i++) {
        right &= piece_kept(card, &on.pieces[i]);
    }
    CHECK(right && card->failure == 0);
    for (size_t i = ON_PIECES; i-- > 0;) {
        card_free(card, on.pieces[i].all);
    }
    free(filled);
    free(got);
    free(fetched.elements);
    free(fetched.scales);
    free_model(&made);
}

static void test_card_cases(struct card *card)
{
    for (size_t i = 0; i < COUNT(model_cases); i++) {
        card_case(card, &model_cases[i], i % 2 == 0 ? UNWRITTEN : (uint8_t)~UNWRITTEN);
    }
}

// The calls on a card that are refused, and those that a card which has
// failed answers with false. Neither reaches the driver, so they are made
// with a card that is none, for a model in pieces that there are none of.
enum card_function {
    CARD_BYTES,
    CARD_FLOATS_BYTES,
    CARD_SET_BYTES,
    CARD_FORWARD_BYTES,
    CARD_BACK_BYTES,
    CARD_BACK_SPARE,
    CARD_LAY,
    CARD_FLOATS_LAY,
    CARD_SET,
    CARD_FORWARD,
    CARD_BACK,
    CARD_FUNCTIONS,
};

struct card_call {
    enum card_function function;
    struct on_card *on;
    struct made *made;
    struct model_shape shape;
    size_t sequences;
    size_t context;
};

static void run_card_call(void *argument)
{
    const struct card_call *const call = argument;
    struct on_card *const on = call->on;
    struct made *const made = call->made;
    struct card card = {.failure = 1, .threads = CARD_THREADS};
    // More numbers than the way back of any model here works in. A call
    // that is to be refused may ask for more, and is refused before one is
    // written.
    static uint32_t spare[2048];
    volatile size_t bytes = 0;
    bool answered = false;

    switch (call->function) {
    case CARD_BYTES:
        bytes = model_card_bytes(&call->shape);
        break;
    case CARD_FLOATS_BYTES:
        bytes = model_card_floats_bytes(&call->shape);
        break;
    case CARD_SET_BYTES:
        bytes = model_card_set_bytes(&call->shape);
        break;
    case CARD_FORWARD_BYTES:
        bytes = model_card_forward_bytes(&call->shape, call->sequences, call->context);
        break;
    case CARD_BACK_BYTES:
        bytes = model_card_back_bytes(&call->shape, call->sequences, call->context);
        break;
    case CARD_BACK_SPARE:
        bytes = model_card_back_spare(&call->shape, call->sequences, call->context);
        break;
    case CARD_LAY:
        on->model.shape = call->shape;
        model_card_lay(&on->model, on->pieces[ON_MODEL].part);
        break;
    case CARD_FLOATS_LAY:
        model_card_floats_lay(&on->weights, on->weight_blocks, &call->shape,
                              on->pieces[ON_WEIGHTS].part);
        break;
    case CARD_SET:
        answered = model_card_set(&card, &on->model, &on->weights, on->pieces[ON_SET].part);
        break;
    case CARD_FORWARD:
        answered = model_card_forward(&card, on->pieces[ON_SHARES].part,
                                      on->pieces[ON_VECTORS].part, &on->model, made->tokens,
                                      call->sequences, call->context,
                                      on->pieces[ON_MEMORY].part);
        break;
    default:
        answered = model_card_back(&card, &on->gradients, &on->model, made->tokens,
                                   made->targets, on->pieces[ON_SHARES].part,
                                   on->pieces[ON_VECTORS].part, call->sequences, call->context,
                                   made->key, on->pieces[ON_MEMORY].part, spare);
        break;
    }
    (void)bytes;
    if (answered) {
        abort();
    }
}

// Whether each of the given functions refuses a call.
static bool card_refused(struct card_call *call, const enum card_function *functions,
                         size_t count)
{
    bool refused = true;

    for (size_t i = 0; i < count; i++) {
        call->function = functions[i];
        refused &= check_aborts(run_card_call, call);
    }
    return refused;
}

static void test_card_refused(void)
{
    static const enum card_function of_shape[] = {CARD_BYTES,         CARD_FLOATS_BYTES,
                                                  CARD_SET_BYTES,     CARD_FORWARD_BYTES,
                                                  CARD_BACK_BYTES,    CARD_BACK_SPARE,
                                                  CARD_LAY,           CARD_FLOATS_LAY};
    static const enum card_function of_run[] = {CARD_FORWARD_BYTES, CARD_BACK_BYTES,
                                                CARD_BACK_SPARE,    CARD_FORWARD, CARD_BACK};
    static const enum card_function of_model[] = {CARD_SET, CARD_FORWARD, CARD_BACK};
    static const enum card_function both_ways[] = {CARD_FORWARD, CARD_BACK};
    static const enum card_function setting[] = {CARD_SET};
    static const enum card_function forward[] = {CARD_FORWARD};
    static const enum card_function back[] = {CARD_BACK};
    static const enum card_function laying[] = {CARD_LAY};
    static const enum card_function floats_laying[] = {CARD_FLOATS_LAY};
    struct card_matrix on_list[MATRICES_MAX];
    size_t bytes[ON_PIECES];
    struct made made;
    struct on_card on = {0};
    struct card_call call;

    // Two blocks, two sequences, and sizes that all differ.
    make_model(&made, case_of(19));
    card_bytes(bytes, &made);
    for (size_t i = 0; i < ON_PIECES; i++) {
        on.pieces[i].part = (struct card_memory){(uint64_t)(i + 1) << 36, bytes[i]};
    }
    card_lay(&on, &made.model.shape);
    call = (struct card_call){0, &on, &made, made.model.shape, made.sequences, made.context};

    const size_t count = list_card(on_list, &on);

    for (size_t function = 0; function < CARD_FUNCTIONS; function++) {
        call.function = (enum card_function)function;
        CHECK(!check_aborts(run_card_call, &call));
    }

    // A shape that is not valid.
    call.shape.width += 1;
    CHECK(card_refused(&call, of_shape, COUNT(of_shape)));
    call.shape.width -= 1;
    call.shape.terms[MODEL_VALUES] = 3;
    CHECK(card_refused(&call, of_shape, COUNT(of_shape)));
    call.shape.terms[MODEL_VALUES] = 1;
    // No sequence, a context that is not whole heads, and more places than
    // are computed at a time.
    call.sequences = 0;
    CHECK(card_refused(&call, of_run, COUNT(of_run)));
    call.sequences = made.sequences;
    call.context = MODEL_HEAD + 1;
    CHECK(card_refused(&call, of_run, COUNT(of_run)));
    call.context = 0;
    CHECK(card_refused(&call, of_run, COUNT(of_run)));
    call.context = MODEL_PLACES_MAX;
    CHECK(card_refused(&call, of_run, COUNT(of_run)));
    call.sequences = 1;
    call.function = CARD_FORWARD_BYTES;
    CHECK(!check_aborts(run_card_call, &call));
    call.sequences = made.sequences;
    call.context = made.context;

    // Pieces that are not at a multiple of 64 bytes: of the model, of
    // floats for its weights, and of what the programs work in.
    on.pieces[ON_MODEL].part.address += 32;
    CHECK(card_refused(&call, laying, 1));
    on.pieces[ON_MODEL].part.address -= 32;
    on.pieces[ON_WEIGHTS].part.address += 32;
    CHECK(card_refused(&call, floats_laying, 1));
    on.pieces[ON_WEIGHTS].part.address -= 32;
    on.pieces[ON_SET].part.address += 32;
    CHECK(card_refused(&call, setting, 1));
    on.pieces[ON_SET].part.address -= 32;
    on.pieces[ON_MEMORY].part.address += 32;
    CHECK(card_refused(&call, both_ways, 2));
    on.pieces[ON_MEMORY].part.address -= 32;
    // And those with a byte less than the programs work in: the way
    // forward takes fewer than the way back.
    on.pieces[ON_SET].part.bytes -= 1;
    CHECK(card_refused(&call, setting, 1));
    on.pieces[ON_SET].part.bytes += 1;
    on.pieces[ON_MEMORY].part.bytes -= 1;
    CHECK(card_refused(&call, back, 1));
    call.function = CARD_FORWARD;
    CHECK(!check_aborts(run_card_call, &call));
    on.pieces[ON_MEMORY].part.bytes =
        model_card_forward_bytes(&made.model.shape, made.sequences, made.context) - 1;
    CHECK(card_refused(&call, forward, 1));
    on.pieces[ON_MEMORY].part.bytes += 1;
    CHECK(!check_aborts(run_card_call, &call));
    on.pieces[ON_MEMORY].part.bytes = bytes[ON_MEMORY];

    // Shares and vectors where no float lies, and a float too few.
    for (size_t which = ON_SHARES; which <= ON_VECTORS; which++) {
        on.pieces[which].part.address += 2;
        CHECK(card_refused(&call, both_ways, 2));
        on.pieces[which].part.address -= 2;
        on.pieces[which].part.bytes -= 1;
        CHECK(card_refused(&call, both_ways, 2));
        on.pieces[which].part.bytes += 1;
    }

    // A matrix of the model of other sizes than its shape gives it, or
    // more than one of it; and a piece for its weights or for its gradient
    // where no float lies, or with a float too few: each in turn.
    for (size_t i = 0; i < count; i++) {
        struct nvfp4_card_matrices *const matrix = &on_list[i].terms[0];

        matrix->rows += MODEL_HEAD;
        CHECK(card_refused(&call, of_model, COUNT(of_model)));
        matrix->rows -= MODEL_HEAD;
        matrix->length += MODEL_HEAD;
        CHECK(card_refused(&call, of_model, COUNT(of_model)));
        matrix->length -= MODEL_HEAD;
        matrix->count += 1;
        CHECK(card_refused(&call, of_model, COUNT(of_model)));
        matrix->count -= 1;
        on_list[i].weights->address += 2;
        CHECK(card_refused(&call, setting, 1));
        on_list[i].weights->address -= 2;
        on_list[i].weights->bytes -= 64;
        CHECK(card_refused(&call, setting, 1));
        on_list[i].weights->bytes += 64;
        on_list[i].gradient->address += 2;
        CHECK(card_refused(&call, back, 1));
        on_list[i].gradient->address -= 2;
        on_list[i].gradient->bytes -= 64;
        CHECK(card_refused(&call, back, 1));
        on_list[i].gradient->bytes += 64;
    }
    for (size_t function = CARD_SET; function < CARD_FUNCTIONS; function++) {
        call.function = (enum card_function)function;
        CHECK(!check_aborts(run_card_call, &call));
    }

    // The second term of a matrix as well, in a model with two terms for
    // every kind.
    struct card_matrix other_list[MATRICES_MAX];
    struct on_card other = {0};
    struct made two;

    make_model(&two, case_of(20));
    card_bytes(bytes, &two);
    for (size_t i = 0; i < ON_PIECES; i++) {
        other.pieces[i].part = (struct card_memory){(uint64_t)(i + 1) << 36, bytes[i]};
    }
    card_lay(&other, &two.model.shape);
    call = (struct card_call){0, &other, &two, two.model.shape, two.sequences, two.context};
    for (size_t function = CARD_SET; function < CARD_FUNCTIONS; function++) {
        call.function = (enum card_function)function;
        CHECK(!check_aborts(run_card_call, &call));
    }
    for (size_t i = 0; i < list_card(other_list, &other); i++) {
        struct nvfp4_card_matrices *const matrix = &other_list[i].terms[1];

        matrix->rows += MODEL_HEAD;
        CHECK(card_refused(&call, of_model, COUNT(of_model)));
        matrix->rows -= MODEL_HEAD;
    }
    free_model(&two);
    card_bytes(bytes, &made);
    call = (struct card_call){0, &on, &made, made.model.shape, made.sequences, made.context};

    // A token or a target that the model does not have: at the first
    // place, and at the last.
    const size_t last = made.sequences * made.context - 1;

    made.tokens[0] = (uint32_t)made.model.shape.tokens;
    CHECK(card_refused(&call, both_ways, 2));
    made.tokens[0] = 0;
    made.tokens[last] = UINT32_MAX;
    CHECK(card_refused(&call, both_ways, 2));
    made.tokens[last] = 0;
    made.targets[0] = (uint32_t)made.model.shape.tokens;
    CHECK(card_refused(&call, back, 1));
    made.targets[0] = (uint32_t)made.model.shape.tokens - 1;
    made.targets[last] = (uint32_t)made.model.shape.tokens;
    CHECK(card_refused(&call, back, 1));
    made.targets[last] = 0;
    for (size_t function = CARD_SET; function < CARD_FUNCTIONS; function++) {
        call.function = (enum card_function)function;
        CHECK(!check_aborts(run_card_call, &call));
    }
    free_model(&made);
}

#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)

// The stack that the functions for a card take themselves, which
// model_card.h puts below 32 KiB: with a card that has failed, which no
// driver is called for.
static void test_card_stack(void)
{
    enum : size_t { MOST = 32 * 1024 };
    size_t bytes[ON_PIECES];
    struct made made;
    struct on_card on = {0};
    struct card_call call;

    // Two terms for every kind.
    make_model(&made, case_of(20));
    card_bytes(bytes, &made);
    for (size_t i = 0; i < ON_PIECES; i++) {
        on.pieces[i].part = (struct card_memory){(uint64_t)(i + 1) << 36, bytes[i]};
    }
    card_lay(&on, &made.model.shape);
    call = (struct card_call){0, &on, &made, made.model.shape, made.sequences, made.context};
    for (size_t function = 0; function < CARD_FUNCTIONS; function++) {
        call.function = (enum card_function)function;
        CHECK(check_stack(run_card_call, &call).len < MOST);
    }
    free_model(&made);
}

#endif

static void test_cards(void)
{
    const size_t count = check_cards();

    test_card_refused();
#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)
    test_card_stack();
#endif
    if (count == 0) {
        printf("skip the model on a card: there is none to test with\n");
    }
    for (size_t index = 0; index < count; index++) {
        struct card card;

        // Whether a card is to open is for the tests of the cards to say.
        if (!card_open(&card, index)) {
            printf("skip the model on card %zu: its driver does not give it out\n", index);
            continue;
        }
        test_card_cases(&card);
        CHECK(card.failure == 0);
        card_close(&card);
    }
}

void test_model(void)
{
    test_cases();
    test_kinds();
    test_set();
    test_back_kinds();
    test_downhill();
    test_learns();
    test_shapes();
    test_valid();
    test_refused();
    test_back_refused();
    test_fenced();
    test_back_fenced();
#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__)
    test_stack();
#endif
    test_cards();
}
