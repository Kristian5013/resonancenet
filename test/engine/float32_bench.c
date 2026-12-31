// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "engine/float32.h"
#include "engine/float32_card.h"
#include "test/bench.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum : size_t {
    // The vectors that a model of some size computes at a time and their
    // length, the places that attention reads from at a time, and the
    // tokens that a model tells apart, with the rows of them here.
    BATCH = 64,
    LENGTH = 4096,
    PLACES = 1024,
    TOKENS = 65536,
    ROWS = 16,
};

static_assert(PLACES * PLACES == TOKENS * ROWS);

static float values[BATCH * LENGTH];
static float others[BATCH * LENGTH];
static float results[BATCH * LENGTH];
static float normed[BATCH * LENGTH];
static float scales[BATCH];
static float scores[PLACES * PLACES];
static float shares[PLACES * PLACES];
static float gradients[PLACES * PLACES];
static float backs[PLACES * PLACES];
static float weights[BATCH * LENGTH];
static float means[BATCH * LENGTH];
static float mean_squares[BATCH * LENGTH];

// Floats as what a layer computes is spread: many near zero, few far from
// it, and of another size from one vector to the next. The scores are a
// few units apart, and the gradients are of either sign.
static void fill_floats(void)
{
    uint64_t state = 1;

    for (size_t i = 0; i < PLACES * PLACES; i++) {
        int sum = 0;

        for (int k = 0; k < 4; k++) {
            state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
            sum += (int)(state >> 56);
        }
        scores[i] = (float)(sum - 510) / 64;
        gradients[i] = (float)(510 - (int)(state >> 24 & 1023)) / 4096;
        if (i < BATCH * LENGTH) {
            values[i] = (float)(sum - 510) * (float)(1 + i / LENGTH % 7) / 4096;
            others[i] = (float)(510 - (int)(state >> 40 & 1023)) / 256;
        }
    }
}

static void run_add(void)
{
    float32_add(results, values, others, BATCH * LENGTH);
}

static void run_square(void)
{
    float32_square(results, values, BATCH * LENGTH);
}

static void run_norm(void)
{
    float32_norm(results, scales, values, BATCH, LENGTH);
}

static void run_turn(void)
{
    float32_turn(results, values, BATCH, LENGTH, 0, BATCH, false);
}

static void run_softmax_places(void)
{
    float32_softmax(shares, scores, PLACES, PLACES, -3, false);
}

static void run_softmax_before(void)
{
    float32_softmax(shares, scores, PLACES, PLACES, -3, true);
}

static void run_softmax_tokens(void)
{
    float32_softmax(shares, scores, ROWS, TOKENS, 0, false);
}

static void run_square_back(void)
{
    float32_square_back(results, values, gradients, BATCH * LENGTH);
}

static void run_norm_back(void)
{
    float32_norm_back(results, normed, scales, gradients, BATCH, LENGTH);
}

static void run_softmax_back_places(void)
{
    float32_softmax_back(backs, shares, gradients, PLACES, PLACES, -3, false);
}

static void run_softmax_back_before(void)
{
    float32_softmax_back(backs, shares, gradients, PLACES, PLACES, -3, true);
}

static void run_adam(void)
{
    float32_adam(weights, means, mean_squares, gradients, BATCH * LENGTH, 0x1p-10f, 0.1f, 0.05f,
                 1e-12f);
}

// The times are given for one float of what a function writes. Of the
// rows in which a place reads from those before it, half of the scores
// count. The way back is given what the way forward wrote, and a step
// weights with their means from the step before.
void bench_float32(void)
{
    const size_t bytes = BATCH * LENGTH * sizeof(float);

    fill_floats();
    bench("float32_add, 64 of 4096", run_add, BATCH * LENGTH, bytes);
    bench("float32_square, 64 of 4096", run_square, BATCH * LENGTH, bytes);
    bench("float32_norm, 64 of 4096", run_norm, BATCH * LENGTH, bytes);
    bench("float32_turn, 64 of 4096", run_turn, BATCH * LENGTH, bytes);
    bench("float32_softmax, 1024 of 1024", run_softmax_places, PLACES * PLACES,
          PLACES * PLACES * sizeof(float));
    bench("float32_softmax, 1024 of 1024, before", run_softmax_before, PLACES * PLACES,
          PLACES * PLACES * sizeof(float));
    bench("float32_softmax, 16 of 65536", run_softmax_tokens, ROWS * TOKENS,
          ROWS * TOKENS * sizeof(float));
    bench("float32_square_back, 64 of 4096", run_square_back, BATCH * LENGTH, bytes);
    float32_norm(normed, scales, values, BATCH, LENGTH);
    bench("float32_norm_back, 64 of 4096", run_norm_back, BATCH * LENGTH, bytes);
    float32_softmax(shares, scores, PLACES, PLACES, -3, false);
    bench("float32_softmax_back, 1024 of 1024", run_softmax_back_places, PLACES * PLACES,
          PLACES * PLACES * sizeof(float));
    float32_softmax(shares, scores, PLACES, PLACES, -3, true);
    bench("float32_softmax_back, 1024 of 1024, before", run_softmax_back_before, PLACES * PLACES,
          PLACES * PLACES * sizeof(float));
    for (size_t i = 0; i < BATCH * LENGTH; i++) {
        weights[i] = others[i];
    }
    bench("float32_adam, 64 of 4096", run_adam, BATCH * LENGTH, bytes);
}

// On a card.

enum : size_t {
    // The vectors of the arrays on a card: so many times those above.
    TIMES = 64,
    WIDE = TIMES * BATCH,
};

static struct card *card;
// Floats and others, the two means of weights, their gradients, and what
// a function writes; the scales of vectors, and what comes back to them.
static struct card_memory on[8];
// The floats that the functions are given, of every array, the length of
// the vectors or rows that they are taken as, and whether a row has its
// first scores alone.
static size_t on_card;
static size_t on_card_length;
static bool on_card_before;

// A function is timed from its start until the card has what it wrote.
static void run_card_add(void)
{
    if (!float32_card_add(card, on[5], on[0], on[1], on_card) || !card_wait(card)) {
        abort();
    }
}

static void run_card_square(void)
{
    if (!float32_card_square(card, on[5], on[0], on_card) || !card_wait(card)) {
        abort();
    }
}

static void run_card_square_back(void)
{
    if (!float32_card_square_back(card, on[5], on[0], on[4], on_card) || !card_wait(card)) {
        abort();
    }
}

static void run_card_adam(void)
{
    if (!float32_card_adam(card, on[1], on[2], on[3], on[4], on_card, 0x1p-10f, 0.1f, 0.05f,
                           1e-12f) ||
        !card_wait(card)) {
        abort();
    }
}

static void run_card_norm(void)
{
    if (!float32_card_norm(card, on[5], on[6], on[0], on_card / on_card_length,
                           on_card_length) ||
        !card_wait(card)) {
        abort();
    }
}

static void run_card_norm_back(void)
{
    if (!float32_card_norm_back(card, on[7], on[5], on[6], on[4], on_card / on_card_length,
                                on_card_length) ||
        !card_wait(card)) {
        abort();
    }
}

static void run_card_turn(void)
{
    if (!float32_card_turn(card, on[5], on[0], on_card / on_card_length, on_card_length, 0,
                           PLACES, false) ||
        !card_wait(card)) {
        abort();
    }
}

static void run_card_softmax(void)
{
    if (!float32_card_softmax(card, on[5], on[0], on_card / on_card_length, on_card_length, 3,
                              on_card_before) ||
        !card_wait(card)) {
        abort();
    }
}

static void run_card_softmax_back(void)
{
    if (!float32_card_softmax_back(card, on[7], on[5], on[4], on_card / on_card_length,
                                   on_card_length, 3, on_card_before) ||
        !card_wait(card)) {
        abort();
    }
}

// The floats of the benchmarks above, over and over, in arrays of 4096
// vectors, and then in arrays of the 64 vectors that the processor was
// given: the time of the first is that of the floats, and the time of the
// second is mostly that of a call of the card. The weights of a step are
// the others, with means of nothing before the first step. The norm takes
// the same floats as vectors of other lengths as well, and its way back
// what the norm before it left. So do the turn and the shares, with the
// floats times eight for scores, and the way back of the shares is given
// those that were written before it.
void bench_float32_card(struct card *with)
{
    const size_t bytes = BATCH * LENGTH * sizeof(float);
    const float *const from[5] = {values, others, means, mean_squares, gradients};
    bool placed = true;

    card = with;
    fill_floats();
    for (size_t i = 0; i < BATCH * LENGTH; i++) {
        means[i] = mean_squares[i] = 0;
    }
    for (size_t i = 0; i < 8 && placed; i++) {
        // The shortest vectors of the floats have 64 of them.
        placed = card_allocate(card, &on[i], i == 6 ? TIMES * bytes / 64 : TIMES * bytes);
        for (size_t time = 0; time < TIMES && placed && i < 5; time++) {
            placed = card_write(card, card_part(on[i], time * bytes, bytes), from[i], bytes);
        }
    }
    if (!placed) {
        printf("  skip: the card has no memory for these floats\n");
    } else {
        on_card = WIDE * LENGTH;
        bench("float32_card_add, 4096 of 4096", run_card_add, on_card, TIMES * bytes);
        bench("float32_card_square, 4096 of 4096", run_card_square, on_card, TIMES * bytes);
        bench("float32_card_square_back, 4096 of 4096", run_card_square_back, on_card,
              TIMES * bytes);
        bench("float32_card_adam, 4096 of 4096", run_card_adam, on_card, TIMES * bytes);
        on_card_length = 64;
        bench("float32_card_norm, 262144 of 64", run_card_norm, on_card, TIMES * bytes);
        bench("float32_card_norm_back, 262144 of 64", run_card_norm_back, on_card,
              TIMES * bytes);
        on_card_length = 256;
        bench("float32_card_norm, 65536 of 256", run_card_norm, on_card, TIMES * bytes);
        on_card_length = 1024;
        bench("float32_card_norm, 16384 of 1024", run_card_norm, on_card, TIMES * bytes);
        bench("float32_card_norm_back, 16384 of 1024", run_card_norm_back, on_card,
              TIMES * bytes);
        on_card_length = LENGTH;
        bench("float32_card_norm, 4096 of 4096", run_card_norm, on_card, TIMES * bytes);
        bench("float32_card_norm_back, 4096 of 4096", run_card_norm_back, on_card,
              TIMES * bytes);
        on_card_length = 64;
        bench("float32_card_turn, 262144 of 64", run_card_turn, on_card, TIMES * bytes);
        on_card_length = 256;
        bench("float32_card_turn, 65536 of 256", run_card_turn, on_card, TIMES * bytes);
        on_card_length = 1024;
        bench("float32_card_turn, 16384 of 1024", run_card_turn, on_card, TIMES * bytes);
        on_card_length = LENGTH;
        bench("float32_card_turn, 4096 of 4096", run_card_turn, on_card, TIMES * bytes);
        on_card_before = true;
        on_card_length = 64;
        bench("float32_card_softmax, 262144 of 64, before", run_card_softmax, on_card,
              TIMES * bytes);
        bench("float32_card_softmax_back, 262144 of 64, before", run_card_softmax_back, on_card,
              TIMES * bytes);
        on_card_length = 256;
        bench("float32_card_softmax, 65536 of 256, before", run_card_softmax, on_card,
              TIMES * bytes);
        on_card_length = PLACES;
        bench("float32_card_softmax, 16384 of 1024, before", run_card_softmax, on_card,
              TIMES * bytes);
        bench("float32_card_softmax_back, 16384 of 1024, before", run_card_softmax_back,
              on_card, TIMES * bytes);
        on_card_length = LENGTH;
        bench("float32_card_softmax, 4096 of 4096, before", run_card_softmax, on_card,
              TIMES * bytes);
        bench("float32_card_softmax_back, 4096 of 4096, before", run_card_softmax_back, on_card,
              TIMES * bytes);
        on_card_before = false;
        on_card_length = PLACES;
        bench("float32_card_softmax, 16384 of 1024", run_card_softmax, on_card, TIMES * bytes);
        bench("float32_card_softmax_back, 16384 of 1024", run_card_softmax_back, on_card,
              TIMES * bytes);
        on_card_length = TOKENS;
        bench("float32_card_softmax, 256 of 65536", run_card_softmax, on_card, TIMES * bytes);
        bench("float32_card_softmax_back, 256 of 65536", run_card_softmax_back, on_card,
              TIMES * bytes);
        on_card = BATCH * LENGTH;
        on_card_length = LENGTH;
        bench("float32_card_add, 64 of 4096", run_card_add, on_card, bytes);
        bench("float32_card_adam, 64 of 4096", run_card_adam, on_card, bytes);
        bench("float32_card_norm, 64 of 4096", run_card_norm, on_card, bytes);
        bench("float32_card_turn, 64 of 4096", run_card_turn, on_card, bytes);
        on_card_length = PLACES;
        bench("float32_card_softmax, 256 of 1024", run_card_softmax, on_card, bytes);
    }
    for (size_t i = 0; i < 8; i++) {
        card_free(card, on[i]);
    }
}
