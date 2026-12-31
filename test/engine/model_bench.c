// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/model.h"
#include "engine/model_card.h"
#include "test/bench.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum : size_t {
    // A small model, and the sequences that it is given at a time.
    TOKENS = 256,
    WIDTH = 256,
    HIDDEN = 1024,
    BLOCKS = 2,
    SEQUENCES = 4,
    CONTEXT = 256,
    PLACES = SEQUENCES * CONTEXT,
    // The most floats of one of its matrices.
    FLOATS = WIDTH * HIDDEN,
};

static struct model model;
static struct model_block blocks[BLOCKS];
static struct model_block_floats gradient_blocks[BLOCKS];
static struct model_floats gradients = {.blocks = gradient_blocks};
static uint32_t tokens[PLACES];
static uint32_t targets[PLACES];
static const uint8_t key[NVFP4_KEY_BYTES] = {1};
static float floats[FLOATS];
static float *shares;
static float *vectors;
static void *memory;
static uint64_t state = 1;

static void *taken(size_t bytes)
{
    void *const got = malloc(bytes);

    if (got == nullptr) {
        abort();
    }
    return got;
}

// Floats that are spread as the weights of a layer are: many near zero
// and few far from it, `size` at the most.
static void fill_floats(float *values, size_t count, float size)
{
    for (size_t i = 0; i < count; i++) {
        int sum = 0;

        for (int k = 0; k < 4; k++) {
            state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
            sum += (int)(state >> 56);
        }
        values[i] = (float)(sum - 510) * size / 510;
    }
}

// A matrix of such floats.
static void fill_matrix(struct nvfp4 *matrix, size_t rows, size_t length, float size)
{
    *matrix = (struct nvfp4){
        .elements = taken(nvfp4_elements_bytes(rows, length)),
        .scales = taken(nvfp4_scales_bytes(rows, length)),
        .rows = rows,
        .length = length,
    };
    fill_floats(floats, rows * length, size);
    nvfp4_quantize_transposable(matrix, floats);
}

static void run_forward(void)
{
    model_forward(shares, vectors, &model, tokens, SEQUENCES, CONTEXT, memory);
}

static void run_back(void)
{
    model_back(&gradients, &model, tokens, targets, shares, vectors, SEQUENCES, CONTEXT, key,
               memory);
}

static float *floats_for(size_t rows, size_t length)
{
    return taken(rows * length * sizeof(float));
}

// The times are given for one place: one token of one sequence, through
// every block and to its shares, and from there back to the gradients of
// every weight.
void bench_model(void)
{
    model = (struct model){
        .shape = {.tokens = TOKENS, .width = WIDTH, .hidden = HIDDEN, .blocks = BLOCKS},
        .blocks = blocks,
    };
    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        model.shape.terms[kind] = 1;
    }
    fill_matrix(&model.embedding[0], TOKENS, WIDTH, 1);
    fill_matrix(&model.output[0], TOKENS, WIDTH, 0.25f);
    for (size_t block = 0; block < BLOCKS; block++) {
        fill_matrix(&blocks[block].query[0], WIDTH, WIDTH, 0.25f);
        fill_matrix(&blocks[block].key[0], WIDTH, WIDTH, 0.25f);
        fill_matrix(&blocks[block].value[0], WIDTH, WIDTH, 0.25f);
        fill_matrix(&blocks[block].read[0], WIDTH, WIDTH, 0.125f);
        fill_matrix(&blocks[block].first[0], HIDDEN, WIDTH, 0.25f);
        fill_matrix(&blocks[block].second[0], WIDTH, HIDDEN, 0.125f);
    }
    for (size_t place = 0; place < PLACES; place++) {
        state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        tokens[place] = (uint32_t)(state >> 40) % TOKENS;
        targets[place] = (uint32_t)(state >> 20) % TOKENS;
    }
    gradients.embedding = floats_for(TOKENS, WIDTH);
    gradients.output = floats_for(TOKENS, WIDTH);
    for (size_t block = 0; block < BLOCKS; block++) {
        gradient_blocks[block] = (struct model_block_floats){
            .query = floats_for(WIDTH, WIDTH),
            .key = floats_for(WIDTH, WIDTH),
            .value = floats_for(WIDTH, WIDTH),
            .read = floats_for(WIDTH, WIDTH),
            .first = floats_for(HIDDEN, WIDTH),
            .second = floats_for(WIDTH, HIDDEN),
        };
    }
    shares = taken(PLACES * TOKENS * sizeof(float));
    vectors = taken((BLOCKS + 1) * PLACES * WIDTH * sizeof(float));
    memory = taken(model_back_bytes(&model.shape, SEQUENCES, CONTEXT));
    bench("model_forward, 4 of 256, width 256", run_forward, PLACES, 0);
    bench("model_back, 4 of 256, width 256", run_back, PLACES, 0);
}

// On a card.

enum : size_t {
    // The blocks of the larger of the two models on a card, and the floats
    // of its largest matrix.
    CARD_MODEL_BLOCKS = 4,
    CARD_FLOATS = 4096 * 256,
};

static struct card *card;
static struct model_card on_model;
static struct model_card_block on_blocks[CARD_MODEL_BLOCKS];
static struct model_card_floats on_weights;
static struct model_card_floats on_gradients;
static struct model_card_block_floats on_weight_blocks[CARD_MODEL_BLOCKS];
static struct model_card_block_floats on_gradient_blocks[CARD_MODEL_BLOCKS];
static struct card_memory on_set;
static struct card_memory on_shares;
static struct card_memory on_vectors;
static struct card_memory on_memory;
static size_t on_sequences;
static size_t on_context;
static uint32_t *on_tokens;
static uint32_t *on_targets;
static uint32_t *on_spare;

// A piece of a card at a multiple of 64 bytes, and one more that says
// whether every piece so far was given.
static struct card_memory piece(size_t bytes, bool *given)
{
    struct card_memory all = {0};

    *given = *given && card_allocate(card, &all, bytes + 64);
    return *given ? card_part(all, (size_t)((64 - all.address % 64) % 64), bytes) : all;
}

// The weights of a matrix on the card.
static void fill_weights(struct card_memory to, size_t rows, size_t length, float size,
                         bool *given)
{
    static float weights[CARD_FLOATS];

    fill_floats(weights, rows * length, size);
    *given = *given && card_write(card, to, weights, rows * length * sizeof(float));
}

// Each is timed from its start until the card has what it writes.
static void run_card_set(void)
{
    if (!model_card_set(card, &on_model, &on_weights, on_set) || !card_wait(card)) {
        abort();
    }
}

static void run_card_forward(void)
{
    if (!model_card_forward(card, on_shares, on_vectors, &on_model, on_tokens, on_sequences,
                            on_context, on_memory) ||
        !card_wait(card)) {
        abort();
    }
}

// Both ways. The way back works in the shares, so each has a way forward
// before it: the two are what a step of training asks of a card.
static void run_card_both(void)
{
    if (!model_card_forward(card, on_shares, on_vectors, &on_model, on_tokens, on_sequences,
                            on_context, on_memory) ||
        !model_card_back(card, &on_gradients, &on_model, on_tokens, on_targets, on_shares,
                         on_vectors, on_sequences, on_context, key, on_memory, on_spare) ||
        !card_wait(card)) {
        abort();
    }
}

// A model of a shape on a card, from weights that are spread as above, and
// its two ways for so many sequences. The pieces that it takes are left to
// the card until it is closed.
static void bench_card_shape(const struct model_shape *shape, size_t sequences, size_t context,
                             const char *of)
{
    const size_t places = sequences * context;
    const size_t width = shape->width;
    size_t weights_count = 2 * shape->tokens * width;
    char name[96];
    bool given = true;

    on_model = (struct model_card){.shape = *shape, .blocks = on_blocks};
    on_sequences = sequences;
    on_context = context;
    model_card_lay(&on_model, piece(model_card_bytes(shape), &given));
    model_card_floats_lay(&on_weights, on_weight_blocks, shape,
                          piece(model_card_floats_bytes(shape), &given));
    model_card_floats_lay(&on_gradients, on_gradient_blocks, shape,
                          piece(model_card_floats_bytes(shape), &given));
    on_set = piece(model_card_set_bytes(shape), &given);
    on_shares = piece(places * shape->tokens * sizeof(float), &given);
    on_vectors = piece((shape->blocks + 1) * places * width * sizeof(float), &given);
    on_memory = piece(model_card_back_bytes(shape, sequences, context), &given);
    fill_weights(on_weights.embedding, shape->tokens, width, 1, &given);
    fill_weights(on_weights.output, shape->tokens, width, 0.25f, &given);
    for (size_t block = 0; block < shape->blocks; block++) {
        const struct model_card_block_floats *const of_block = &on_weight_blocks[block];

        fill_weights(of_block->query, width, width, 0.25f, &given);
        fill_weights(of_block->key, width, width, 0.25f, &given);
        fill_weights(of_block->value, width, width, 0.25f, &given);
        fill_weights(of_block->read, width, width, 0.125f, &given);
        fill_weights(of_block->first, shape->hidden, width, 0.25f, &given);
        fill_weights(of_block->second, width, shape->hidden, 0.125f, &given);
        weights_count += 4 * width * width + 2 * shape->hidden * width;
    }
    if (!given) {
        printf("  skip: the card has no memory for this model\n");
        return;
    }
    on_tokens = taken(places * sizeof(uint32_t));
    on_targets = taken(places * sizeof(uint32_t));
    on_spare = taken(model_card_back_spare(shape, sequences, context) * sizeof(uint32_t));
    for (size_t place = 0; place < places; place++) {
        state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        on_tokens[place] = (uint32_t)((state >> 40) % shape->tokens);
        on_targets[place] = (uint32_t)((state >> 20) % shape->tokens);
    }
    snprintf(name, sizeof name, "model_card_set, %s", of);
    bench(name, run_card_set, weights_count, 0);
    snprintf(name, sizeof name, "model_card_forward, %s", of);
    bench(name, run_card_forward, places, 0);
    snprintf(name, sizeof name, "model_card_both, %s", of);
    bench(name, run_card_both, places, 0);
    free(on_spare);
    free(on_targets);
    free(on_tokens);
}

// The model that the processor was given above, and a larger one: the
// setting of a model by the weight, and its ways by the place.
void bench_model_card(struct card *with)
{
    struct model_shape small = {.tokens = TOKENS, .width = WIDTH, .hidden = HIDDEN,
                                .blocks = BLOCKS};
    struct model_shape larger = {.tokens = 4096, .width = 256, .hidden = 1024,
                                 .blocks = CARD_MODEL_BLOCKS};

    static_assert(TOKENS * WIDTH <= CARD_FLOATS && HIDDEN * WIDTH <= CARD_FLOATS);
    card = with;
    for (size_t kind = 0; kind < MODEL_KINDS; kind++) {
        small.terms[kind] = larger.terms[kind] = 1;
    }
    bench_card_shape(&small, SEQUENCES, CONTEXT, "4 of 256, width 256");
    bench_card_shape(&larger, 16, 256, "16 of 256, 4096 tokens");
}
