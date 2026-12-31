// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/nvfp4.h"
#include "engine/nvfp4_card.h"
#include "test/bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum : size_t {
    // The vectors of a layer and their length, as a model of some size has
    // them; the vectors that one of them is multiplied with at a time, and
    // short vectors, as the heads of attention have them.
    LAYER = 1024,
    LENGTH = 4096,
    BATCH = 64,
    HEADS = 256,
    SHORT = 64,
    // The most sums that a product has here.
    SUMS = BATCH * BATCH > HEADS * HEADS ? BATCH * BATCH : HEADS * HEADS,
};

// A matrix with the memory of its arrays.
struct slot {
    struct nvfp4 matrix;
    uint8_t elements[LAYER * LENGTH / 2];
    uint8_t scales[LAYER * LENGTH / NVFP4_BLOCK];
};

static struct slot layer;
static struct slot batch;
static float floats[LAYER * LENGTH];
static int64_t sums[SUMS];
static float product[SUMS];
static const struct nvfp4 *left;
static const struct nvfp4 *right;

// Floats as the weights of a layer are spread: many near zero, few far
// from it, and of another size from one vector to the next.
static void fill_floats(void)
{
    uint64_t state = 1;

    for (size_t i = 0; i < LAYER * LENGTH; i++) {
        int sum = 0;

        for (int k = 0; k < 4; k++) {
            state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
            sum += (int)(state >> 56);
        }
        floats[i] = (float)(sum - 510) * (float)(1 + i / LENGTH % 7) / 4096;
    }
}

static struct nvfp4 *quantized(struct slot *slot, size_t rows, size_t length)
{
    slot->matrix = (struct nvfp4){
        .elements = slot->elements,
        .scales = slot->scales,
        .rows = rows,
        .length = length,
    };
    nvfp4_quantize(&slot->matrix, floats);
    return &slot->matrix;
}

static void run_sums(void)
{
    nvfp4_sums(sums, left, right);
}

static void run_product(void)
{
    nvfp4_product(product, left, right);
}

static void run_quantize(void)
{
    nvfp4_quantize(&batch.matrix, floats);
}

static void run_quantize_random(void)
{
    static const uint8_t key[NVFP4_KEY_BYTES] = {1};

    nvfp4_quantize_random(&batch.matrix, floats, key, 1);
}

static void run_quantize_transposable(void)
{
    nvfp4_quantize_transposable(&batch.matrix, floats);
}

// The transpose of the matrix that run_quantize_transposable() left.
static void run_transpose(void)
{
    nvfp4_transpose(&layer.matrix, &batch.matrix);
}

static void run_valid(void)
{
    if (!nvfp4_valid(&batch.matrix)) {
        abort();
    }
}

static void run_values(void)
{
    nvfp4_values(floats, &batch.matrix);
}

// The time of a product is given for one multiplication of two elements,
// of which a product of r by s vectors of n elements has r * s * n.
void bench_nvfp4(void)
{
    fill_floats();
    left = quantized(&batch, BATCH, LENGTH);
    right = quantized(&layer, BATCH, LENGTH);
    bench("nvfp4_sums, 64 x 64 of 4096", run_sums, BATCH * BATCH * LENGTH, 0);
    bench("nvfp4_product, 64 x 64 of 4096", run_product, BATCH * BATCH * LENGTH, 0);
    // A layer with one vector, and one vector with a layer.
    left = quantized(&layer, LAYER, LENGTH);
    right = quantized(&batch, 1, LENGTH);
    bench("nvfp4_sums, 1024 x 1 of 4096", run_sums, LAYER * LENGTH, 0);
    left = &batch.matrix;
    right = &layer.matrix;
    bench("nvfp4_sums, 1 x 1024 of 4096", run_sums, LAYER * LENGTH, 0);

    left = quantized(&batch, HEADS, SHORT);
    right = quantized(&layer, HEADS, SHORT);
    bench("nvfp4_sums, 256 x 256 of 64", run_sums, HEADS * HEADS * SHORT, 0);
    bench("nvfp4_product, 256 x 256 of 64", run_product, HEADS * HEADS * SHORT, 0);

    // By the element, and by the byte of the floats.
    quantized(&batch, BATCH, LENGTH);
    bench("nvfp4_quantize, 64 of 4096", run_quantize, BATCH * LENGTH,
          BATCH * LENGTH * sizeof(float));
    bench("nvfp4_quantize_random, 64 of 4096", run_quantize_random, BATCH * LENGTH,
          BATCH * LENGTH * sizeof(float));
    bench("nvfp4_quantize_transposable, 64 of 4096", run_quantize_transposable, BATCH * LENGTH,
          BATCH * LENGTH * sizeof(float));
    layer.matrix.rows = LENGTH;
    layer.matrix.length = BATCH;
    bench("nvfp4_transpose, 64 of 4096", run_transpose, BATCH * LENGTH, 0);
    bench("nvfp4_valid, 64 of 4096", run_valid, BATCH * LENGTH, 0);
    bench("nvfp4_values, 64 of 4096", run_values, BATCH * LENGTH,
          BATCH * LENGTH * sizeof(float));
}

// On a card.

enum : size_t {
    // The vectors of the largest matrix on a card: the layer, eight times.
    WIDE = 8 * LAYER,
};

struct wide {
    struct nvfp4 matrix;
    uint8_t elements[WIDE * LENGTH / 2];
    uint8_t scales[WIDE * LENGTH / NVFP4_BLOCK];
};

static struct wide wide_left;
static struct wide wide_right;
static struct card *card;
static struct nvfp4_card on_left;
static struct nvfp4_card on_right;
static struct card_memory results;
// The floats of the layer on the card, the matrix that the card makes of
// them and its transpose, the same floats as the matrices of 256 heads of
// 256 places, and what the programs work in.
static struct card_memory on_floats;
static struct card_memory on_values;
static struct card_memory spare;
static struct nvfp4_card_matrices made = {.count = 1, .rows = LAYER, .length = LENGTH};
static struct nvfp4_card_matrices across = {.count = 1, .rows = LENGTH, .length = LAYER};
static struct nvfp4_card_matrices heads = {.count = HEADS, .rows = HEADS, .length = SHORT};

// The layer eight times over, with its vectors in their order or from the
// last to the first.
static struct nvfp4 *widened(struct wide *wide, bool reversed)
{
    const size_t elements = LENGTH / 2;
    const size_t scales = LENGTH / NVFP4_BLOCK;

    wide->matrix = (struct nvfp4){
        .elements = wide->elements,
        .scales = wide->scales,
        .rows = WIDE,
        .length = LENGTH,
        .exponent = layer.matrix.exponent,
    };
    for (size_t row = 0; row < WIDE; row++) {
        const size_t from = reversed ? LAYER - 1 - row % LAYER : row % LAYER;

        memcpy(wide->elements + row * elements, layer.elements + from * elements, elements);
        memcpy(wide->scales + row * scales, layer.scales + from * scales, scales);
    }
    return &wide->matrix;
}

// Puts the two matrices of the next products on the card.
static bool placed(const struct nvfp4 *a, const struct nvfp4 *b)
{
    card_free(card, on_left.memory);
    card_free(card, on_right.memory);
    left = a;
    right = b;
    return card_allocate(card, &on_left.memory, nvfp4_card_bytes(a->rows, a->length)) &&
           card_allocate(card, &on_right.memory, nvfp4_card_bytes(b->rows, b->length)) &&
           nvfp4_card_put(card, &on_left, a) && nvfp4_card_put(card, &on_right, b);
}

// A product is timed from its start until the card has it.
static void run_card_sums(void)
{
    if (!nvfp4_card_sums(card, results, &on_left, &on_right) || !card_wait(card)) {
        abort();
    }
}

static void run_card_product(void)
{
    if (!nvfp4_card_product(card, results, &on_left, &on_right) || !card_wait(card)) {
        abort();
    }
}

static void run_card_put(void)
{
    if (!nvfp4_card_put(card, &on_left, left)) {
        abort();
    }
}

static void run_card_get(void)
{
    if (!nvfp4_card_get(card, &layer.matrix, &on_left)) {
        abort();
    }
}

// What a card makes of floats is timed from its start until the card has
// it, as a product is.
static void run_card_exponents(void)
{
    if (!nvfp4_card_exponents(card, made.exponents, on_floats, 1, LAYER * LENGTH, spare) ||
        !card_wait(card)) {
        abort();
    }
}

static void run_card_quantize(void)
{
    if (!nvfp4_card_quantize(card, &made, on_floats, false) || !card_wait(card)) {
        abort();
    }
}

static void run_card_quantize_random(void)
{
    static const uint8_t key[NVFP4_KEY_BYTES] = {1};

    if (!nvfp4_card_quantize_random(card, &made, on_floats, false, key, 1, 0) ||
        !card_wait(card)) {
        abort();
    }
}

static void run_card_quantize_transposable(void)
{
    if (!nvfp4_card_quantize_transposable(card, &made, on_floats) || !card_wait(card)) {
        abort();
    }
}

static void run_card_transpose(void)
{
    if (!nvfp4_card_transpose(card, &across, &made) || !card_wait(card)) {
        abort();
    }
}

static void run_card_values(void)
{
    if (!nvfp4_card_values(card, on_values, &made, false) || !card_wait(card)) {
        abort();
    }
}

// The matrices of the heads, with their exponents, and each multiplied
// with itself.
static void run_card_heads(void)
{
    if (!nvfp4_card_exponents(card, heads.exponents, on_floats, HEADS, HEADS * SHORT, spare) ||
        !nvfp4_card_quantize_transposable(card, &heads, on_floats) || !card_wait(card)) {
        abort();
    }
}

static void run_card_products(void)
{
    if (!nvfp4_card_products(card, results, &heads, &heads) || !card_wait(card)) {
        abort();
    }
}

// The floats of a layer on a card, as a matrix and back, and as the
// matrices of many heads, by the float; and the products of those heads
// by one program, by the multiplication.
static void bench_made(void)
{
    const size_t bytes = LAYER * LENGTH * sizeof(float);
    bool placed = card_allocate(card, &on_floats, bytes) &&
                  card_allocate(card, &on_values, bytes) &&
                  card_allocate(card, &spare,
                                nvfp4_card_exponents_bytes(1, LAYER * LENGTH) + 4) &&
                  card_allocate(card, &made.memory, nvfp4_card_bytes(LAYER, LENGTH)) &&
                  card_allocate(card, &made.exponents, sizeof(int32_t)) &&
                  card_allocate(card, &across.memory, nvfp4_card_bytes(LENGTH, LAYER)) &&
                  card_allocate(card, &heads.memory, HEADS * nvfp4_card_bytes(HEADS, SHORT)) &&
                  card_allocate(card, &heads.exponents, HEADS * sizeof(int32_t)) &&
                  card_write(card, on_floats, floats, bytes);

    static_assert(HEADS * HEADS * SHORT == LAYER * LENGTH);
    across.exponents = made.exponents;
    if (!placed) {
        printf("  skip: the card has no memory for these floats\n");
    } else {
        bench("nvfp4_card_exponents, 1024 of 4096", run_card_exponents, LAYER * LENGTH, bytes);
        bench("nvfp4_card_quantize, 1024 of 4096", run_card_quantize, LAYER * LENGTH, bytes);
        bench("nvfp4_card_quantize_random, 1024 of 4096", run_card_quantize_random,
              LAYER * LENGTH, bytes);
        bench("nvfp4_card_quantize_transposable, 1024 of 4096", run_card_quantize_transposable,
              LAYER * LENGTH, bytes);
        bench("nvfp4_card_transpose, 1024 of 4096", run_card_transpose, LAYER * LENGTH, 0);
        bench("nvfp4_card_values, 1024 of 4096", run_card_values, LAYER * LENGTH, bytes);
        bench("nvfp4_card_quantize_transposable, 256 of 256 x 64", run_card_heads,
              LAYER * LENGTH, bytes);
        bench("nvfp4_card_products, 256 of 256 x 256 of 64", run_card_products,
              HEADS * HEADS * HEADS * SHORT, 0);
    }
    card_free(card, heads.exponents);
    card_free(card, heads.memory);
    card_free(card, across.memory);
    card_free(card, made.exponents);
    card_free(card, made.memory);
    card_free(card, spare);
    card_free(card, on_values);
    card_free(card, on_floats);
}

void bench_nvfp4_card(struct card *with)
{
    const size_t layer_bytes = nvfp4_elements_bytes(LAYER, LENGTH) +
                               nvfp4_scales_bytes(LAYER, LENGTH);

    card = with;
    on_left = on_right = (struct nvfp4_card){0};
    fill_floats();
    quantized(&layer, LAYER, LENGTH);
    if (!card_allocate(card, &results, WIDE * WIDE * sizeof(int64_t)) ||
        !placed(widened(&wide_left, false), widened(&wide_right, true))) {
        printf("  skip: the card has no memory for these products\n");
    } else {
        bench("nvfp4_card_sums, 8192 x 8192 of 4096", run_card_sums, WIDE * WIDE * LENGTH, 0);
        bench("nvfp4_card_product, 8192 x 8192 of 4096", run_card_product,
              WIDE * WIDE * LENGTH, 0);

        // A layer with a batch, and the short vectors: products that leave
        // most of a card idle. Their time is that of a call of the card and
        // of one warp, which goes through its groups one by one.
        if (placed(&layer.matrix, quantized(&batch, BATCH, LENGTH))) {
            bench("nvfp4_card_sums, 1024 x 64 of 4096", run_card_sums, LAYER * BATCH * LENGTH, 0);
            // By the element, and by the byte of the matrix.
            bench("nvfp4_card_put, 1024 of 4096", run_card_put, LAYER * LENGTH, layer_bytes);
            bench("nvfp4_card_get, 1024 of 4096", run_card_get, LAYER * LENGTH, layer_bytes);
        }
        if (placed(quantized(&batch, HEADS, SHORT), quantized(&layer, HEADS, SHORT))) {
            bench("nvfp4_card_sums, 256 x 256 of 64", run_card_sums, HEADS * HEADS * SHORT, 0);
        }
        bench_made();
    }
    card_free(card, on_left.memory);
    card_free(card, on_right.memory);
    card_free(card, results);
}
