// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Tests of the parts of nvfp4. Every back end returns the same bytes, so
// no test of what the functions return can tell which of them ran: here
// the choice itself is looked at. And the parts that are written twice,
// for every processor and for AVX2, are set against each other directly,
// with every number of groups and of vectors that the code for AVX2 takes
// a way of its own for. The bytes that a matrix has in the memory of a
// card are no one's but the module's, and are looked at here as well, and
// so are the integer that a thread of a card takes a float for, in the
// program in PTX, and the float that it makes of a sum, in the program in
// SPIR-V. Of the programs the words and the texts themselves are looked
// at, which takes no card, with what they refuse to be built as and the
// shape that a card gets. And what a function asks of a card is in no
// result either: card_run() is replaced here by a function that notes what
// it is asked.
//
// So this file is all the files of nvfp4 with tests after them. The names
// that they offer each other and the rest of the library are renamed here,
// to leave them to the core that the other tests call.
#define nvfp4_valid nvfp4_parts_valid
#define nvfp4_quantize nvfp4_parts_quantize
#define nvfp4_quantize_random nvfp4_parts_quantize_random
#define nvfp4_transposable nvfp4_parts_transposable
#define nvfp4_quantize_transposable nvfp4_parts_quantize_transposable
#define nvfp4_exponent_of nvfp4_parts_exponent_of
#define nvfp4_quantize_group nvfp4_parts_quantize_group
#define nvfp4_quantize_random_group nvfp4_parts_quantize_random_group
#define nvfp4_quantize_square nvfp4_parts_quantize_square
#define nvfp4_transpose nvfp4_parts_transpose
#define nvfp4_values nvfp4_parts_values
#define nvfp4_sums nvfp4_parts_sums
#define nvfp4_product nvfp4_parts_product
#define nvfp4_float nvfp4_parts_float
#define nvfp4_card_put nvfp4_parts_card_put
#define nvfp4_card_get nvfp4_parts_card_get
#define nvfp4_card_sums nvfp4_parts_card_sums
#define nvfp4_card_product nvfp4_parts_card_product
#define nvfp4_card_put_at nvfp4_parts_card_put_at
#define nvfp4_card_get_at nvfp4_parts_card_get_at
#define nvfp4_card_products nvfp4_parts_card_products
#define nvfp4_card_exponents_bytes nvfp4_parts_card_exponents_bytes
#define nvfp4_card_exponents nvfp4_parts_card_exponents
#define nvfp4_card_quantize nvfp4_parts_card_quantize
#define nvfp4_card_values nvfp4_parts_card_values
#define nvfp4_card_values_of nvfp4_parts_card_values_of
#define nvfp4_card_quantize_transposable nvfp4_parts_card_quantize_transposable
#define nvfp4_card_transpose nvfp4_parts_card_transpose
#define nvfp4_card_quantize_random nvfp4_parts_card_quantize_random
#define nvfp4_scales_valid_portable nvfp4_parts_scales_valid_portable
#define nvfp4_avx2 nvfp4_parts_avx2
#define nvfp4_card_ptx nvfp4_parts_card_ptx
#define nvfp4_card_ptx_block nvfp4_parts_card_ptx_block
#define nvfp4_card_spirv nvfp4_parts_card_spirv
#define nvfp4_card_spirv_block nvfp4_parts_card_spirv_block

#include "engine/card.h"

// The runs that the functions of nvfp4_card.c start go through this one,
// which notes them where a test asks for that, and has the card run them
// where none does.
static bool nvfp4_parts_card_run(struct card *card, const struct card_program *program,
                                 const char *entry, size_t blocks, size_t threads,
                                 const uint64_t *parameters, size_t count);
#define card_run nvfp4_parts_card_run

#include "engine/cpu/nvfp4_avx2.c"
#include "engine/cuda/nvfp4.c"
#include "engine/nvfp4.c"
#include "engine/nvfp4_card.c"
#include "engine/vulkan/nvfp4.c"

#undef card_run

#include "crypto/bytes.h"
#include "crypto/keccak.h"
#include "engine/cuda/ptx.h"
#include "engine/vulkan/spirv.h"
#include "test/check.h"
#include "test/suites.h"

#include <stdlib.h>

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

// What the functions of nvfp4_card.c asked of a card, run by run, and what
// the card is to answer, while a test notes the runs.
enum : size_t { NOTED_MAX = 6 };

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
    // The runs that the card answers with true, from the first on.
    size_t answered;
    size_t calls;
    struct noted_run runs[NOTED_MAX];
} noted;

static bool nvfp4_parts_card_run(struct card *card, const struct card_program *program,
                                 const char *entry, size_t blocks, size_t threads,
                                 const uint64_t *parameters, size_t count)
{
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
    return noted.calls <= noted.answered;
}

#if defined(CPU_X86_64)

enum : size_t {
    // The scales of a group.
    SCALES = NVFP4_GROUP / NVFP4_BLOCK,
    // The most vectors and the longest that a matrix has here.
    VECTORS = 21,
    LENGTH = 576,
};

// The random inputs: a stream of SHAKE256, the same in every run.
static struct keccak stream;

static unsigned random_byte(void)
{
    uint8_t byte;

    keccak_squeeze(&stream, &byte, 1);
    return byte;
}

// The scales of a group that is valid: scales of one of two exponents next
// to each other, with the exponent bits zero for some of the lowest, and
// scales of zero.
static void valid_group(uint8_t scales[static SCALES])
{
    const unsigned base = 1 + random_byte() % 14;

    for (size_t block = 0; block < SCALES; block++) {
        const unsigned byte = random_byte();
        unsigned scale = (base + (byte >> 7)) << 3 | (byte & 7);

        if (byte < 16) {
            scale = 0;
        } else if (base == 1 && byte < 48) {
            scale = byte & 7;
        } else if (scale > NVFP4_SCALE_MAX) {
            scale = NVFP4_SCALE_MAX;
        }
        scales[block] = (uint8_t)scale;
    }
}

// Makes the scales of a group invalid: a byte that is no scale at one of
// its places, or two scales that are two exponents apart and zeros beside
// them, the lower of them at times with its exponent bits zero.
static void invalid_group(uint8_t scales[static SCALES], unsigned kind)
{
    const size_t one = kind % SCALES;
    const size_t other = (one + 1 + kind / SCALES % 3) % SCALES;

    if (kind / (3 * SCALES) % 2 == 0) {
        scales[one] = (uint8_t)(NVFP4_SCALE_MAX + 1 + random_byte() % 129);
        return;
    }
    const unsigned low = random_byte() % 14;
    const unsigned mantissa = low == 0 ? 1 + random_byte() % 7 : random_byte() % 8;

    memset(scales, 0, SCALES);
    scales[one] = (uint8_t)(low << 3 | mantissa);
    scales[other] = (uint8_t)(((low == 0 ? 1 : low) + 2) << 3 | random_byte() % 7);
}

// The check of the scales in vector code is the check of every group: with
// every number of groups up to more than it takes in five steps, all of
// them valid, and then each of them in turn not.
static void test_scales_valid(void)
{
    enum : size_t { GROUPS = 43 };
    uint8_t scales[SCALES * (GROUPS + 1)];
    unsigned kind = 0;

    for (size_t groups = 0; groups <= GROUPS; groups++) {
        bool right = true;

        for (size_t group = 0; group < groups; group++) {
            valid_group(scales + SCALES * group);
        }
        // What lies behind the last group is not looked at.
        memset(scales + SCALES * groups, 0xff, SCALES);
        right &= nvfp4_scales_valid_portable(scales, groups);
        right &= nvfp4_scales_valid_avx2(scales, groups);

        for (size_t group = 0; group < groups; group++) {
            uint8_t kept[SCALES];

            memcpy(kept, scales + SCALES * group, SCALES);
            for (size_t repeat = 0; repeat < 6; repeat++) {
                invalid_group(scales + SCALES * group, kind++);
                right &= !nvfp4_scales_valid_portable(scales, groups);
                right &= !nvfp4_scales_valid_avx2(scales, groups);
                memcpy(scales + SCALES * group, kept, SCALES);
            }
        }
        CHECK(right);
    }

    // Two groups with the same scales, which are not valid, as many groups
    // apart as the vector code takes in a step, or in several: what a step
    // finds does not undo what another found.
    bool refused = true;

    for (size_t group = 0; group < GROUPS; group++) {
        valid_group(scales + SCALES * group);
    }
    for (size_t group = 0; group + 8 < GROUPS; group++) {
        for (size_t apart = 8; group + apart < GROUPS; apart += 8) {
            uint8_t *const one = scales + SCALES * group;
            uint8_t *const other = one + SCALES * apart;
            uint8_t kept[2][SCALES];

            memcpy(kept[0], one, SCALES);
            memcpy(kept[1], other, SCALES);
            for (size_t repeat = 0; repeat < 6; repeat++) {
                invalid_group(one, kind++);
                memcpy(other, one, SCALES);
                refused &= !nvfp4_scales_valid_portable(scales, GROUPS);
                refused &= !nvfp4_scales_valid_avx2(scales, GROUPS);
                memcpy(one, kept[0], SCALES);
                memcpy(other, kept[1], SCALES);
            }
        }
    }
    CHECK(refused);
    CHECK(nvfp4_scales_valid_avx2(scales, GROUPS));

    // Bytes of every kind: the two give the same answer.
    bool same = true;
    unsigned valid = 0;

    for (size_t repeat = 0; repeat < 2000; repeat++) {
        const size_t groups = 1 + random_byte() % GROUPS;

        for (size_t group = 0; group < groups; group++) {
            valid_group(scales + SCALES * group);
            if (random_byte() < 8) {
                keccak_squeeze(&stream, scales + SCALES * group, SCALES);
            }
        }
        const bool answer = nvfp4_scales_valid_portable(scales, groups);

        same &= nvfp4_scales_valid_avx2(scales, groups) == answer;
        valid += answer;
    }
    CHECK(same);
    // Both answers came up.
    CHECK(valid > 200 && valid < 1800);
}

// A matrix of the tests with the memory of its arrays.
struct slot {
    struct nvfp4 matrix;
    uint8_t elements[VECTORS * LENGTH / 2];
    uint8_t scales[VECTORS * LENGTH / NVFP4_BLOCK];
};

static struct nvfp4 *random_matrix(struct slot *slot, size_t rows, size_t length)
{
    assert(rows <= VECTORS && length <= LENGTH && length % NVFP4_GROUP == 0);
    slot->matrix = (struct nvfp4){
        .elements = slot->elements,
        .scales = slot->scales,
        .rows = rows,
        .length = length,
        .exponent = NVFP4_EXPONENT_MIN + (int)(random_byte() % 89),
    };
    for (size_t group = 0; group < rows * length / NVFP4_GROUP; group++) {
        valid_group(slot->scales + SCALES * group);
    }
    keccak_squeeze(&stream, slot->elements, nvfp4_elements_bytes(rows, length));
    return &slot->matrix;
}

// A tile of a product in vector code is the tile of the portable code:
// with every number of vectors on either side, from any place in their
// matrices, over lengths that are quads, groups, and quads with groups
// after them. Both add to what the sums hold, and leave alone the sums of
// vectors that are not asked for.
static void test_tiles(void)
{
    static const size_t lengths[] = {64, 128, 192, 256, 320, 576};
    static struct slot left;
    static struct slot right;

    for (size_t l = 0; l < COUNT(lengths); l++) {
        const struct nvfp4 *const a = random_matrix(&left, VECTORS, lengths[l]);
        const struct nvfp4 *const b = random_matrix(&right, VECTORS - 2, lengths[l]);
        bool same = true;

        CHECK(nvfp4_parts_valid(a) && nvfp4_parts_valid(b));
        for (size_t a_rows = 1; a_rows <= NVFP4_TILE; a_rows++) {
            for (size_t b_rows = 1; b_rows <= NVFP4_TILE; b_rows++) {
                const size_t a_row = (5 * a_rows + b_rows) % (a->rows - a_rows + 1);
                const size_t b_row = (a_rows + 3 * b_rows) % (b->rows - b_rows + 1);
                int64_t expected[NVFP4_TILE * NVFP4_TILE];
                int64_t sums[NVFP4_TILE * NVFP4_TILE];

                keccak_squeeze(&stream, (uint8_t *)expected, sizeof expected);
                for (size_t i = 0; i < COUNT(expected); i++) {
                    // Small enough to add any sum of these lengths to.
                    expected[i] >>= 2;
                }
                memcpy(sums, expected, sizeof sums);
                nvfp4_tile_portable(expected, a, a_row, a_rows, b, b_row, b_rows);
                nvfp4_tile_avx2(sums, a, a_row, a_rows, b, b_row, b_rows);
                same &= memcmp(sums, expected, sizeof sums) == 0;
            }
        }
        CHECK(same);
    }
}

#endif

// The nonce under which the key stream of a vector is made: the number of
// the matrix and then that of the vector, the lowest byte of each first,
// and nothing behind them.
static void test_random_nonce(void)
{
    static const uint8_t expected[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    static const uint8_t last[] = {0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff};
    uint8_t nonce[CHACHAPOLY_NONCE_BYTES + 1];

    memset(nonce, 0x5c, sizeof nonce);
    nvfp4_random_nonce(nonce, UINT64_C(0x0807060504030201), 0x0c0b0a09);
    CHECK_BYTES(nonce, expected, sizeof expected);
    // The last vector that a matrix may have.
    nvfp4_random_nonce(nonce, 0, UINT32_MAX);
    CHECK_BYTES(nonce, last, sizeof last);
    CHECK(nonce[CHACHAPOLY_NONCE_BYTES] == 0x5c);
}

// A matrix on a card.

enum : size_t {
    // A matrix whose last vectors do not fill their records, and which has
    // more records than pass through the stack at a time: its last ones
    // are put together where full ones were before.
    CARD_ROWS = 70,
    CARD_LENGTH = 448,
    CARD_GROUPS = CARD_LENGTH / NVFP4_GROUP,
    CARD_SETS = 3,
    CARD_BYTES = CARD_SETS * CARD_GROUPS * 1152,
    CARD_GUARD = 64,
};

enum : uint8_t { CARD_UNWRITTEN = 0x5c };

static_assert(CARD_SETS * CARD_GROUPS > NVFP4_CARD_RECORDS &&
              CARD_SETS * CARD_GROUPS % NVFP4_CARD_RECORDS < CARD_GROUPS);

// The bytes of a matrix on a card are its records, laid out here by their
// description alone: a record for each group of each 32 vectors, the
// groups of the same vectors after each other; in it 32 bytes of elements
// for each vector, their eight words in the order of a record, and then
// four scales for each; zeros where the matrix has no vector. Nothing is
// written behind the last record.
static void test_card_records(struct card *card)
{
    static const uint8_t elements_seed[] = "nvfp4_parts elements on a card";
    static const uint8_t scales_seed[] = "nvfp4_parts scales on a card";
    static const size_t order[] = {0, 4, 1, 5, 2, 6, 3, 7};
    static uint8_t elements[CARD_ROWS * CARD_LENGTH / 2];
    static uint8_t scales[CARD_ROWS * CARD_LENGTH / NVFP4_BLOCK];
    static uint8_t expected[CARD_BYTES + CARD_GUARD];
    static uint8_t actual[CARD_BYTES + CARD_GUARD];
    const struct nvfp4 matrix = {elements, scales, CARD_ROWS, CARD_LENGTH, 7};
    struct nvfp4_card on = {0};

    shake256(elements, sizeof elements, elements_seed, sizeof elements_seed);
    shake256(scales, sizeof scales, scales_seed, sizeof scales_seed);
    for (size_t i = 0; i < sizeof scales; i++) {
        // Scales of two exponents next to each other.
        scales[i] = 0x40 | (scales[i] & 15);
    }
    CHECK(nvfp4_parts_valid(&matrix));
    CHECK(nvfp4_card_bytes(CARD_ROWS, CARD_LENGTH) == CARD_BYTES);

    memset(expected, 0, CARD_BYTES);
    memset(expected + CARD_BYTES, CARD_UNWRITTEN, CARD_GUARD);
    for (size_t row = 0; row < CARD_ROWS; row++) {
        for (size_t group = 0; group < CARD_GROUPS; group++) {
            uint8_t *const record = expected + (row / 32 * CARD_GROUPS + group) * 1152;
            const uint8_t *const words = elements + row * (CARD_LENGTH / 2) + 32 * group;

            for (size_t place = 0; place < 8; place++) {
                memcpy(record + 32 * (row % 32) + 4 * place, words + 4 * order[place], 4);
            }
            memcpy(record + 1024 + 4 * (row % 32),
                   scales + row * (CARD_LENGTH / NVFP4_BLOCK) + 4 * group, 4);
        }
    }

    memset(actual, CARD_UNWRITTEN, sizeof actual);
    if (!card_allocate(card, &on.memory, sizeof actual)) {
        CHECK(false);
        return;
    }
    CHECK(card_write(card, on.memory, actual, sizeof actual));
    CHECK(nvfp4_parts_card_put(card, &on, &matrix));
    CHECK(card_read(card, actual, on.memory, sizeof actual));
    CHECK(memcmp(actual, expected, sizeof actual) == 0);
    card_free(card, on.memory);
    CHECK(card->failure == 0);
}

// The integer of a float, as the program of the products takes it, in a
// program of its own: thread t reads float t and writes its integer.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverlength-strings"

static const char integers_text[] =
    ".version 8.8\n"
    ".target sm_120a\n"
    ".address_size 64\n"
    ".visible .entry integers(.param .u64 p_floats, .param .u64 p_integers)\n"
    "{\n"
    NVFP4_CARD_REGISTERS
    "mov.u32 %t32, %tid.x;\n"
    "cvt.u64.u32 %t64, %t32;\n"
    "ld.param.u64 %at_a, [p_floats];\n"
    "shl.b64 %u64, %t64, 2;\n"
    "add.u64 %at_a, %at_a, %u64;\n"
    "ld.global.f32 %low, [%at_a];\n"
    NVFP4_CARD_INTEGER("%low")
    "ld.param.u64 %out, [p_integers];\n"
    "shl.b64 %u64, %t64, 3;\n"
    "add.u64 %out, %out, %u64;\n"
    "st.global.s64 [%out], %v;\n"
    "ret;\n"
    "}\n";

#pragma GCC diagnostic pop

static const struct card_program integers_program = {.ptx = integers_text};

// The floats that a thread may hold are the whole numbers of units of
// 2^-20 below 2^42. Of each power of two among them, in either sign: the
// power itself, the largest float below the next that is such a number,
// and one drawn between the two. And the two zeros: the instruction of the
// tensor cores returned no negative one on the cards that were measured,
// and no program is to depend on it.
static void test_card_integers(struct card *card)
{
    enum : size_t { POWERS = 62, FLOATS = 2 + 6 * POWERS };
    static const uint8_t seed[] = "nvfp4_parts integers on a card";
    uint8_t drawn[3 * POWERS];
    uint32_t floats[FLOATS] = {0, UINT32_C(1) << 31};
    int64_t expected[FLOATS] = {0, 0};
    int64_t integers[FLOATS];
    struct card_memory from = {0};
    struct card_memory to = {0};
    size_t count = 2;

    static_assert((size_t)FLOATS <= CARD_THREADS);
    shake256(drawn, sizeof drawn, seed, sizeof seed);
    for (size_t power = 0; power < POWERS; power++) {
        // The float is mantissa * 2^(power - 43) units, so the mantissas
        // of the lowest powers end in zeros.
        const uint32_t step = power < 23 ? UINT32_C(1) << (23 - power) : 1;
        const uint32_t between = (uint32_t)drawn[3 * power] << 16 |
                                 (uint32_t)drawn[3 * power + 1] << 8 | drawn[3 * power + 2];
        const uint32_t mantissas[3] = {
            UINT32_C(1) << 23,
            (UINT32_C(1) << 24) - step,
            (UINT32_C(1) << 23 | between) / step * step,
        };

        for (size_t i = 0; i < 3; i++) {
            const uint32_t field = (uint32_t)(power + 107);
            const int64_t magnitude = power < 23 ? mantissas[i] >> (23 - power)
                                                 : (int64_t)mantissas[i] << (power - 23);

            floats[count] = field << 23 | (mantissas[i] & 0x7fffff);
            expected[count++] = magnitude;
            floats[count] = UINT32_C(1) << 31 | field << 23 | (mantissas[i] & 0x7fffff);
            expected[count++] = -magnitude;
        }
    }
    assert(count == FLOATS);
    // The smallest of them is one unit, and the largest is 2^62 less 2^38.
    CHECK(floats[2] == 0x35800000 && expected[2] == 1);
    CHECK(floats[FLOATS - 4] == 0x547fffff &&
          expected[FLOATS - 4] == (INT64_C(1) << 62) - (INT64_C(1) << 38));

    memset(integers, CARD_UNWRITTEN, sizeof integers);
    if (!card_allocate(card, &from, sizeof floats) ||
        !card_allocate(card, &to, sizeof integers)) {
        CHECK(false);
        return;
    }
    CHECK(card_write(card, from, floats, sizeof floats));
    CHECK(card_write(card, to, integers, sizeof integers));
    CHECK(card_run(card, &integers_program, "integers", 1, FLOATS,
                   (uint64_t[]){from.address, to.address}, 2));
    CHECK(card_read(card, integers, to, sizeof integers));
    CHECK(memcmp(integers, expected, sizeof integers) == 0);
    card_free(card, to);
    card_free(card, from);
    CHECK(card->failure == 0);
}

// The bits of a float.
static uint32_t bits_of(float value)
{
    uint32_t bits;

    memcpy(&bits, &value, sizeof bits);
    return bits;
}

// The float of a sum, as the program of the products in SPIR-V makes it,
// in a program of its own: thread t of block b reads the sum of that
// place in the run and writes the bits of its float.
static void floats_build(struct card_code *code, const char *entry, size_t threads)
{
    const uint32_t sums = card_code_parameter(code, 0);
    const uint32_t floats = card_code_parameter(code, 1);
    const uint32_t exponent = nvfp4_code_low(code, card_code_parameter(code, 2));
    const uint32_t thread = card_code_thread(code);
    const uint32_t place = nvfp4_code_add(
        code, nvfp4_code_times(code, card_code_block(code), (uint32_t)threads), thread);

    assert(strcmp(entry, "floats") == 0);
    card_code_store(
        code, CARD_WORD, floats, place,
        nvfp4_code_nearest(code, card_code_load(code, CARD_WIDE, sums, place), exponent));
}

static const struct card_program floats_program = {.build = floats_build};

// The sums are those on which the float turns. Of each number of bits
// that a sum has, in either sign: the power of two itself; a mantissa
// that is even and one that is odd, each with half of its last place
// below it, with one less than the half and with one more; the mantissa
// of ones with the half and with all that fits below it, which carry into
// the next power; and numbers drawn between. With them zero, and the two
// ends of 64 bits. All of it under the exponents at both ends of those
// that a product has, and under one between.
static void test_card_floats(struct card *card)
{
    enum : size_t { THREADS = 128, BLOCKS = 9, SUMS = THREADS * BLOCKS, DRAWN = 3 };
    static const uint8_t seed[] = "nvfp4_parts floats on a card";
    static const int exponents[] = {NVFP4_FLOAT_EXPONENT_MIN, -43, NVFP4_FLOAT_EXPONENT_MAX};
    static int64_t sums[SUMS];
    static uint32_t expected[SUMS];
    static uint32_t floats[SUMS + 1];
    uint8_t drawn[63 * DRAWN * 8];
    uint64_t magnitudes[SUMS / 2];
    struct card_memory from = {0};
    struct card_memory to = {0};
    size_t count = 0;

    shake256(drawn, sizeof drawn, seed, sizeof seed);
    for (size_t top = 0; top < 63; top++) {
        const uint64_t power = UINT64_C(1) << top;

        magnitudes[count++] = power;
        for (size_t i = 0; i < DRAWN; i++) {
            uint64_t below;

            memcpy(&below, drawn + 8 * (DRAWN * top + i), sizeof below);
            magnitudes[count++] = power | (below & (power - 1));
        }
        if (top < 24) {
            continue;
        }
        // The last place of the mantissa of a number of so many bits, and
        // the half of it.
        const uint64_t last = UINT64_C(1) << (top - 23);
        const uint64_t half = last / 2;
        const uint64_t even = power | (UINT64_C(0x2a5a5a) << (top - 23));
        const uint64_t odd = even | last;
        const uint64_t ones = (UINT64_C(0xffffff) << (top - 23));

        magnitudes[count++] = even + half;
        magnitudes[count++] = odd + half;
        magnitudes[count++] = ones + half;
        magnitudes[count++] = ones + (last - 1);
        if (half > 1) {
            magnitudes[count++] = even + half - 1;
            magnitudes[count++] = even + half + 1;
            magnitudes[count++] = odd + half - 1;
            magnitudes[count++] = odd + half + 1;
        }
    }
    assert(2 * count + 4 <= SUMS);
    memset(sums, 0, sizeof sums);
    for (size_t i = 0; i < count; i++) {
        sums[2 * i] = (int64_t)magnitudes[i];
        sums[2 * i + 1] = -(int64_t)magnitudes[i];
    }
    sums[2 * count] = INT64_MAX;
    sums[2 * count + 1] = INT64_MIN;
    sums[2 * count + 2] = INT64_MIN + 1;
    // The half of a last place goes to the even mantissa: down from an
    // even one, and up from an odd one.
    CHECK(magnitudes[4 * 24 + 4] == (UINT64_C(0xaa5a5a) << 1) + 1 &&
          magnitudes[4 * 24 + 5] == (UINT64_C(0xaa5a5b) << 1) + 1);
    CHECK(bits_of(nvfp4_parts_float((INT64_C(0xaa5a5a) << 1) + 1, 0)) == 0x4baa5a5a &&
          bits_of(nvfp4_parts_float((INT64_C(0xaa5a5b) << 1) + 1, 0)) == 0x4baa5a5c);

    if (!card_allocate(card, &from, sizeof sums) || !card_allocate(card, &to, sizeof floats)) {
        CHECK(false);
        return;
    }
    CHECK(card_write(card, from, sums, sizeof sums));
    for (size_t e = 0; e < COUNT(exponents); e++) {
        // The exponent field as nvfp4_code_nearest() takes it.
        const uint64_t parameters[3] = {from.address, to.address,
                                        (uint64_t)(exponents[e] + 127 + 63 - 1)};

        for (size_t i = 0; i < SUMS; i++) {
            expected[i] = bits_of(nvfp4_parts_float(sums[i], exponents[e]));
        }
        memset(floats, CARD_UNWRITTEN, sizeof floats);
        CHECK(card_write(card, to, floats, sizeof floats));
        CHECK(card_run(card, &floats_program, "floats", BLOCKS, THREADS, parameters, 3));
        CHECK(card_read(card, floats, to, sizeof floats));
        CHECK(memcmp(floats, expected, sizeof expected) == 0);
        CHECK(all_bytes((const uint8_t *)&floats[SUMS], sizeof floats[SUMS], CARD_UNWRITTEN));
    }
    card_free(card, to);
    card_free(card, from);
    CHECK(card->failure == 0);
}

// The SHAKE256 of a module as a file, its words in little-endian order,
// set against the digest that is expected of it.
static void check_module(const uint32_t *words, size_t count, const char *hex)
{
    struct keccak sponge;
    uint8_t expected[32];
    uint8_t digest[32];

    shake256_init(&sponge);
    for (size_t i = 0; i < count; i++) {
        uint8_t word[4];

        store32_le(word, words[i]);
        keccak_absorb(&sponge, word, sizeof word);
    }
    keccak_squeeze(&sponge, digest, sizeof digest);
    CHECK(unhex(expected, sizeof expected, hex) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// The same for a text.
static void check_text(const char *text, size_t bytes, const char *hex)
{
    uint8_t expected[32];
    uint8_t digest[32];

    shake256(digest, sizeof digest, (const uint8_t *)text, bytes);
    CHECK(unhex(expected, sizeof expected, hex) == sizeof expected);
    CHECK_BYTES(digest, expected, sizeof digest);
}

// The entries of the programs are the same on every machine, whatever
// compiled this file. Those of the products in SPIR-V, for blocks of
// either shape: so many words, and this the SHAKE256 of the module. Those
// that make matrices of floats and floats of matrices, which are described
// once for both kinds of card: so many steps for so many parameters, and
// what each kind is given of that, so many words of a module and so many
// bytes of a text in PTX, with the SHAKE256 of each. And the text of the
// products in PTX, which is written by hand: so many bytes, with this
// digest.
//
// They are the modules that the validator of SPIRV-Tools accepted under the
// rules of Vulkan 1.3 and the texts that the driver of the RTX 5090
// translated, and what the cards were measured with. No test on a card
// stands in for that. Of the modules that mechanical changes to the code
// make, the three drivers that were tried took 26 that the validator
// refuses, each with a value of the wrong type for its operation, and
// computed every sum of the tests with them; and one that reads beyond
// the words that its block shares found zeros there under two of the
// drivers. And a text that reads or writes where a card has no memory ends
// the driver for every program of its process, so a changed statement of
// the text is not tried on a card to see what the tests make of it. An
// entry that differs from these is another program: it is validated and
// measured again before its digest is written here.
static void test_card_entries(void)
{
    static const struct {
        const char *entry;
        size_t threads;
        size_t count;
        const char *digest;
    } products[] = {
        {"nvfp4_sums", 128, 17884,
         "d6f2da0abf8fd20464875207fb283d5c8d4257ecafcb723d6120acfdd1214926"},
        {"nvfp4_product", 128, 22906,
         "e89c783b39f9e314d3aa7a088a7c10d8d9f30f4bd702d1919a6a578796d2388a"},
        {"nvfp4_products", 128, 23086,
         "03a041bd99890bd9e28d73e1dec7d7b4ad1c328a8248ee68d82e0c5bf07325bf"},
        {"nvfp4_sums", 256, 10332,
         "6d52cbf5e23c88a422ec2520ae51c87375732351af1343380595b1b8daa300a0"},
        {"nvfp4_product", 256, 12862,
         "36d3472b62a25e618889a1b62bc5300ff15507b61991e9a0aac0153d351c02b4"},
        {"nvfp4_products", 256, 13042,
         "79882cb87720087d2d63ad10f6cb86b5f5369b2c8b7578852a2652104cdcca9c"},
    };
    static const struct {
        const char *entry;
        size_t steps;
        size_t parameters;
        size_t words;
        const char *module;
        size_t bytes;
        const char *text;
    } described[] = {
        {"nvfp4_largest", 85, 5, 813,
         "b023df301b0f3f853d49c49f49aff6a7392f0291595afb2f446f7fc25fdfb723", 2409,
         "bdb16b14317256fdd4dad71fafc270f74f0319a9903851bdcb210cebd00b4fa1"},
        {"nvfp4_values", 414, 7, 2965,
         "aed67d76750bdf5a609b82c844c187e6f58e204ba9fac715774363f9d6b93aee", 13319,
         "1e817e299c769b64e8abd999a3df26449e0b26a732922b1d518881b1a4bc42ea"},
        {"nvfp4_values_of", 389, 6, 2863,
         "53239e55ddd22c044423df4e4b234be66e16715b8e5769239a6581e8f9668ecd", 12624,
         "ee96669f8fdf33995ed9beb33c113b3ae90648910bcb3e7c9a60a5d7b7ccf155"},
        {"nvfp4_quantize", 1030, 7, 6938,
         "9482d6921affa9a8199a74fb93c495adb8918f08405360a859caa6ecb32a009a", 36106,
         "23b71b5ad7722fa6f7e20b05c103c8bc385a57670786d47eade4b0d7785ac5ae"},
        {"nvfp4_quantize_transposable", 770, 5, 5250,
         "484e18f991ceca81f668508914e5c98dc9a53d4ce542d3c48be9957e0e47aa2f", 28996,
         "99afaa9a6c220d3db4a110f809e3bb485ec775e336cd4877caeed4a8860cfab7"},
        {"nvfp4_transpose", 218, 4, 1705,
         "345a12bdf70417552249f040b5f127261dfb1d11dd46a166b556e99205eace38", 6316,
         "feb2cad219b7fa4228dacf8132bdc26c3dee29209f27587292ff06b096396884"},
        {"nvfp4_quantize_random", 2023, 13, 11438,
         "f853241b7d8b06369204796495d7d5fd85af0f6444ec3981fd12d364fda58ed6", 67525,
         "c665b471d3db0753de9fa1c9424bf9757fbc1a2497f148e4dc091a21c2b03dcb"},
    };
    static uint32_t words[CARD_SPIRV_WORDS];
    static char text[CARD_PTX_BYTES];

    for (size_t e = 0; e < COUNT(products); e++) {
        const size_t count = card_spirv(
            words, card_code_take(&nvfp4_card_program, products[e].entry, products[e].threads));

        card_code_give();
        CHECK(count == products[e].count);
        check_module(words, count, products[e].digest);
    }
    CHECK(NVFP4_ENTRY_THREADS == 128);
    for (size_t e = 0; e < COUNT(described); e++) {
        const struct card_code *const code =
            card_code_take(&nvfp4_card_entries, described[e].entry, NVFP4_ENTRY_THREADS);
        const size_t count = card_spirv(words, code);
        const size_t bytes = card_ptx(text, code);

        CHECK(code->count == described[e].steps && code->parameters == described[e].parameters);
        card_code_give();
        CHECK(count == described[e].words && bytes == described[e].bytes);
        check_module(words, count, described[e].module);
        check_text(text, bytes, described[e].text);
    }
    // The program of the products is run by its text on a card of the PTX
    // kind, and the other program by what is described.
    CHECK(nvfp4_card_program.ptx == nvfp4_card_ptx && nvfp4_card_entries.ptx == nullptr);
    CHECK(strlen(nvfp4_card_ptx) == 90479);
    check_text(nvfp4_card_ptx, strlen(nvfp4_card_ptx),
               "4f8116e2f5ad36ce56ef61e404c3e14c62e43cb1b937a91631b2ecc49ce904d2");
}

// An entry that is asked of a program, and a program that builds the sums
// in the shape that `shaped` holds.
struct asked {
    const struct card_program *program;
    const char *entry;
    size_t threads;
};

static struct nvfp4_code_shape shaped;

static void shaped_build(struct card_code *code, const char *entry, size_t threads)
{
    (void)entry;
    (void)threads;
    nvfp4_code_entry(code, shaped, false, false);
}

static const struct card_program shaped_program = {.build = shaped_build};

static void run_asked(void *argument)
{
    const struct asked *const asked = argument;

    if (card_code_take(asked->program, asked->entry, asked->threads) == nullptr) {
        abort();
    }
    card_code_give();
}

// What the programs are not built as. That of the products has its three
// entries, each for blocks of the threads of one of its two shapes, and no
// other; the other program has its seven, for blocks of 128 threads. And
// the shape of a block gives no thread a tile of more than eight vectors of
// a matrix, of which the arrays of the code have room for no more; it has
// each thread take apart the same number of words of codes, which are all
// those of a vector or half of them.
static void test_card_refused(void)
{
    static const struct {
        const char *entry;
        size_t threads;
        bool refused;
    } entries[] = {
        {"nvfp4_sums", 128, false},     {"nvfp4_sums", 256, false},
        {"nvfp4_product", 128, false},  {"nvfp4_product", 256, false},
        {"nvfp4_products", 128, false}, {"nvfp4_products", 256, false},
        {"other", 128, true},           {"other", 256, true},
        {"nvfp4_sums", 64, true},       {"nvfp4_sums", 255, true},
        {"nvfp4_sums", 257, true},      {"nvfp4_product", 1, true},
        {"nvfp4_product", 127, true},   {"nvfp4_product", CARD_THREADS, true},
        {"nvfp4_products", 64, true},   {"nvfp4_products", 129, true},
        {"nvfp4_productss", 128, true}, {"nvfp4_produc", 128, true},
        {"nvfp4_sum", 256, true},       {"nvfp4_quantize", 128, true},
    }, described[] = {
        {"nvfp4_largest", 128, false},
        {"nvfp4_values", 128, false},
        {"nvfp4_values_of", 128, false},
        {"nvfp4_quantize", 128, false},
        {"nvfp4_quantize_transposable", 128, false},
        {"nvfp4_transpose", 128, false},
        {"nvfp4_quantize_random", 128, false},
        {"nvfp4_largest", 64, true},
        {"nvfp4_values", 127, true},
        {"nvfp4_values_of", 129, true},
        {"nvfp4_quantize", 256, true},
        {"nvfp4_quantize_transposable", 64, true},
        {"nvfp4_transpose", 256, true},
        {"nvfp4_quantize_random", CARD_THREADS, true},
        {"nvfp4_larges", 128, true},
        {"nvfp4_largests", 128, true},
        {"nvfp4_value", 128, true},
        {"nvfp4_values_o", 128, true},
        {"nvfp4_values_off", 128, true},
        {"nvfp4_quantiz", 128, true},
        {"nvfp4_quantize_", 128, true},
        {"nvfp4_quantize_transposabl", 128, true},
        {"nvfp4_quantize_transposables", 128, true},
        {"nvfp4_transpos", 128, true},
        {"nvfp4_transposes", 128, true},
        {"nvfp4_quantize_rando", 128, true},
        {"nvfp4_quantize_randoms", 128, true},
        {"nvfp4_products", 128, true},
        {"other", 128, true},
    };
    static const struct {
        struct nvfp4_code_shape shape;
        bool refused;
    } shapes[] = {
        // The two shapes of the program, and one with a tile of eight
        // vectors of the first matrix.
        {{16, 8, 4, 8}, false},
        {{16, 16, 4, 4}, false},
        {{8, 16, 8, 4}, false},
        // A tile of nine vectors, of either matrix, and nothing else
        // amiss: each thread has a whole vector to take apart.
        {{2, 18, 9, 1}, true},
        {{18, 2, 1, 9}, true},
        // 132 vectors for 128 threads.
        {{32, 4, 4, 1}, true},
        // A quarter of a vector for each thread, and three quarters.
        {{16, 16, 2, 2}, true},
        {{16, 8, 4, 4}, true},
    };

    for (size_t e = 0; e < COUNT(entries); e++) {
        struct asked asked = {&nvfp4_card_program, entries[e].entry, entries[e].threads};

        CHECK(check_aborts(run_asked, &asked) == entries[e].refused);
    }
    for (size_t e = 0; e < COUNT(described); e++) {
        struct asked asked = {&nvfp4_card_entries, described[e].entry, described[e].threads};

        CHECK(check_aborts(run_asked, &asked) == described[e].refused);
    }
    for (size_t s = 0; s < COUNT(shapes); s++) {
        struct asked asked = {&shaped_program, "shaped",
                              shapes[s].shape.along_a * shapes[s].shape.along_b};

        shaped = shapes[s].shape;
        CHECK(check_aborts(run_asked, &asked) == shapes[s].refused);
    }
}

// What the card is asked.

// Whether run `index` of those that were noted is this one.
static bool noted_is(size_t index, const struct card *card, const struct card_program *program,
                     const char *entry, size_t blocks, size_t threads,
                     const uint64_t *parameters, size_t count)
{
    const struct noted_run *const run = &noted.runs[index];

    return index < noted.calls && run->card == card && run->program == program &&
           strcmp(run->entry, entry) == 0 && run->blocks == blocks && run->threads == threads &&
           run->count == count &&
           memcmp(run->parameters, parameters, count * sizeof parameters[0]) == 0;
}

// Notes the runs from here on, for a card that is good and answers as is
// said, or for one that has failed.
static void noted_begin(struct card *card, bool answer, bool failed)
{
    memset(&noted, 0, sizeof noted);
    noted.on = true;
    noted.answered = answer ? SIZE_MAX : 0;
    card->failure = failed ? 7 : 0;
}

// The bytes of a matrix on a card: 32 bytes of elements and four scales
// for every group of each vector that the card keeps.
static size_t on_card_bytes(size_t rows, size_t length)
{
    return (rows + 31) / 32 * 32 * (length / 2 + length / 16);
}

// The kinds of card that the products are laid out for: a block takes 64
// vectors of the first matrix, and of the second so many, in so many
// threads.
static const struct {
    enum card_kind kind;
    uint32_t maker;
    size_t card_threads;
    size_t vectors_b;
    size_t threads;
} noted_cards[] = {
    {CARD_PTX, CARD_NVIDIA, CARD_THREADS, 32, 128},
    {CARD_SPIRV, CARD_NVIDIA, CARD_THREADS, 64, 128},
    {CARD_SPIRV, 0x8086, CARD_THREADS, 64, 256},
    {CARD_SPIRV, 0x8086, 128, 64, 128},
};

// What a product asks of a card: one run of its entry in the program of
// the products, in as many blocks as have room for every vector of the one
// matrix with every vector of the other, by the threads that a block has
// on the card. Its parameters are the addresses of the two matrices and of
// the results, the vectors of each matrix, the groups of a vector, the
// blocks along the second matrix, and for floats the exponent field of a
// sum whose highest bit is bit 63, less one: 169 more than the exponents of
// the two matrices. For many products that last number is the blocks of
// one product, and then follow the bytes of a matrix of either kind and
// where the exponents of either kind lie. The function returns what the
// card answers. A product without floats asks nothing, and returns whether
// the card is good.
static void test_card_products_asked(void)
{
    static const size_t shapes[][4] = {
        // The pairs, the vectors of the two matrices, and their length.
        {1, 1, 1, 64},     {3, 64, 32, 128},  {5, 65, 33, 64},   {2, 129, 65, 192},
        {7, 128, 64, 64},  {4, 1, 100, 320},  {2, 63, 31, 0},    {1, 4294967232, 1, 64},
        {1, 1, 4294967232, 64}, {0, 5, 7, 64}, {3, 0, 7, 64},    {3, 5, 0, 64},
    };
    static const int exponents[][2] = {{-48, -48}, {40, 40}, {-7, 13}, {0, 0}};

    for (size_t k = 0; k < COUNT(noted_cards); k++) {
        struct card card = {.kind = noted_cards[k].kind,
                            .maker = noted_cards[k].maker,
                            .threads = noted_cards[k].card_threads};

        for (size_t s = 0; s < COUNT(shapes); s++) {
            const size_t count = shapes[s][0];
            const size_t rows_a = shapes[s][1];
            const size_t rows_b = shapes[s][2];
            const size_t length = shapes[s][3];
            const size_t down = (rows_a + 63) / 64;
            const size_t across = (rows_b + noted_cards[k].vectors_b - 1) /
                                  noted_cards[k].vectors_b;
            const struct nvfp4_card_matrices a = {
                {UINT64_C(0x1235) << 44, count * on_card_bytes(rows_a, length)},
                {UINT64_C(0x1236) << 44, count * 4}, count, rows_a, length,
            };
            const struct nvfp4_card_matrices b = {
                {UINT64_C(0x1237) << 44, count * on_card_bytes(rows_b, length)},
                {UINT64_C(0x1238) << 44, count * 4}, count, rows_b, length,
            };
            const struct card_memory out = {UINT64_C(0x1239) << 44,
                                            count * rows_a * rows_b * sizeof(int64_t)};
            const int *const of = exponents[(k + s) % COUNT(exponents)];
            const struct nvfp4_card one_a = {a.memory, rows_a, length, of[0]};
            const struct nvfp4_card one_b = {b.memory, rows_b, length, of[1]};
            const uint64_t expected[12] = {
                a.memory.address,
                b.memory.address,
                out.address,
                rows_a,
                rows_b,
                length / 64,
                across,
                down * across,
                on_card_bytes(rows_a, length),
                on_card_bytes(rows_b, length),
                a.exponents.address,
                b.exponents.address,
            };
            uint64_t expected_one[8];
            const bool nothing = count == 0 || rows_a == 0 || rows_b == 0;

            memcpy(expected_one, expected, sizeof expected_one);
            expected_one[7] = (uint64_t)(of[0] + of[1] + 169);
            for (int answer = 0; answer < 2; answer++) {
                noted_begin(&card, answer != 0, nothing && answer == 0);
                CHECK(nvfp4_card_products(&card, out, &a, &b) == (answer != 0));
                CHECK(nothing ? noted.calls == 0
                              : noted.calls == 1 &&
                                    noted_is(0, &card, &nvfp4_card_program, "nvfp4_products",
                                             count * down * across, noted_cards[k].threads,
                                             expected, 12));
                // One product, as integers and as floats: of the first
                // pair, which there is where the count is not zero.
                if (count == 0) {
                    continue;
                }
                const bool none = rows_a == 0 || rows_b == 0;

                noted_begin(&card, answer != 0, none && answer == 0);
                CHECK(nvfp4_card_sums(&card, out, &one_a, &one_b) == (answer != 0));
                CHECK(none ? noted.calls == 0
                           : noted.calls == 1 &&
                                 noted_is(0, &card, &nvfp4_card_program, "nvfp4_sums",
                                          down * across, noted_cards[k].threads, expected_one,
                                          7));
                noted_begin(&card, answer != 0, none && answer == 0);
                CHECK(nvfp4_card_product(&card, out, &one_a, &one_b) == (answer != 0));
                CHECK(none ? noted.calls == 0
                           : noted.calls == 1 &&
                                 noted_is(0, &card, &nvfp4_card_program, "nvfp4_product",
                                          down * across, noted_cards[k].threads, expected_one,
                                          8));
            }
        }
    }
    noted.on = false;
}

// What the exponents of matrices ask of a card: a run of the entry for
// the largest magnitude for every level, each in a block for every piece
// of 4096 numbers of every array. The first level reads the floats, and
// every other what the level before it wrote: a word for each piece, in
// the spare memory, one level after another. The last level, in which an
// array is one piece, writes the exponents. The parameters of a run:
// where it writes, what it reads, the numbers of an array and its pieces
// there, and one for the last level. The function returns true if the
// card answers so every time, and asks no more after a false. For no
// matrices it asks nothing, and returns whether the card is good.
static void test_card_exponents_asked(void)
{
    static const struct {
        size_t count;
        size_t floats;
        size_t levels;
        // The numbers of an array and its pieces, level by level.
        size_t sizes[4];
        size_t pieces[4];
        size_t bytes;
    } cases[] = {
        {1, 1, 1, {1}, {1}, 0},
        {5, 4095, 1, {4095}, {1}, 0},
        {5, 4096, 1, {4096}, {1}, 0},
        {3, 4097, 2, {4097, 2}, {2, 1}, 24},
        {1, 8192, 2, {8192, 2}, {2, 1}, 8},
        {2, 8193, 2, {8193, 3}, {3, 1}, 24},
        {1, 16777216, 2, {16777216, 4096}, {4096, 1}, 16384},
        {2, 16777217, 3, {16777217, 4097, 2}, {4097, 2, 1}, 32792},
        {1, 68719476737, 4, {68719476737, 16777217, 4097, 2}, {16777217, 4097, 2, 1}, 67125264},
        {0, 4097, 0, {0}, {0}, 0},
    };
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};

    for (size_t c = 0; c < COUNT(cases); c++) {
        const size_t count = cases[c].count;
        const size_t floats = cases[c].floats;
        const struct card_memory values = {UINT64_C(0x2235) << 44, count * floats * 4};
        const struct card_memory exponents = {UINT64_C(0x2236) << 44, count * 4};
        const struct card_memory spare = {UINT64_C(0x2237) << 44, cases[c].bytes};

        CHECK(nvfp4_card_exponents_bytes(count, floats) == cases[c].bytes);
        if (count == 0) {
            noted_begin(&card, true, false);
            CHECK(nvfp4_card_exponents(&card, exponents, values, count, floats, spare));
            noted_begin(&card, true, true);
            CHECK(!nvfp4_card_exponents(&card, exponents, values, count, floats, spare));
            CHECK(noted.calls == 0);
            continue;
        }
        // A card that answers every run, and one that fails in each of
        // them in turn.
        for (size_t good = 0; good <= cases[c].levels; good++) {
            const size_t runs = good < cases[c].levels ? good + 1 : cases[c].levels;
            uint64_t from = values.address;
            uint64_t taken = 0;
            bool right = true;

            noted_begin(&card, true, false);
            noted.answered = good;
            CHECK(nvfp4_card_exponents(&card, exponents, values, count, floats, spare) ==
                  (good == cases[c].levels));
            CHECK(noted.calls == runs);
            for (size_t level = 0; level < runs; level++) {
                const bool last = level + 1 == cases[c].levels;
                const uint64_t to = last ? exponents.address : spare.address + taken;
                const uint64_t expected[5] = {to, from, cases[c].sizes[level],
                                              cases[c].pieces[level], last ? 1 : 0};

                right &= noted_is(level, &card, &nvfp4_card_entries, "nvfp4_largest",
                                  count * cases[c].pieces[level], 128, expected, 5);
                taken += count * cases[c].pieces[level] * 4;
                from = to;
            }
            CHECK(right);
        }
    }
    noted.on = false;
}

// What the functions for matrices of floats ask of a card: one run of the
// entry in blocks of 128 threads, as many as have a thread for every group
// of every vector that the matrices have records of, four records to a
// block. The parameters: the floats and the matrices with their exponents,
// the matrices first where they are written; the vectors and the groups of
// a matrix; the matrices; whether the floats are those of the matrices the
// other way round; and at random the key as four numbers of eight bytes,
// the lowest byte first, the number of the first matrix and the step from
// one to the next. The function returns what the card answers. For
// matrices without records it asks nothing, and returns whether the card
// is good.
static void test_card_floats_asked(void)
{
    static const size_t shapes[][4] = {
        // The matrices, their vectors, the length of a vector, the blocks.
        {1, 1, 64, 1},    {3, 5, 64, 1},     {2, 32, 64, 1},    {2, 33, 128, 2},
        {5, 33, 64, 3},   {7, 31, 64, 2},    {129, 1, 64, 33},  {1, 100, 320, 5},
        {1, 4294967232, 64, 33554432},       {4, 64, 524288, 16384},
        {0, 5, 64, 0},    {3, 0, 64, 0},     {3, 5, 0, 0},
    };
    static const char *const entries[3] = {"nvfp4_quantize", "nvfp4_values",
                                           "nvfp4_quantize_random"};
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};
    uint8_t key[NVFP4_KEY_BYTES];

    for (size_t i = 0; i < sizeof key; i++) {
        key[i] = (uint8_t)i;
    }
    for (size_t function = 0; function < 3; function++) {
        for (size_t s = 0; s < COUNT(shapes); s++) {
            const size_t count = shapes[s][0];
            const size_t rows = shapes[s][1];
            const size_t length = shapes[s][2];
            const size_t blocks = shapes[s][3];
            const bool turned = (function + s) % 2 != 0;
            const uint64_t number = UINT64_C(0xfedcba9876543210) + s;
            const uint64_t step = s % 3 == 0 ? 0 : UINT64_C(0x100000001) * s;
            const struct nvfp4_card_matrices on = {
                {UINT64_C(0x3235) << 44, count * on_card_bytes(rows, length)},
                {UINT64_C(0x3236) << 44, count * 4}, count, rows, length,
            };
            const struct card_memory values = {UINT64_C(0x3237) << 44,
                                               count * rows * length * 4};

            for (int answer = 0; answer < 2; answer++) {
                const uint64_t expected[3][13] = {
                    {on.memory.address, on.exponents.address, values.address, rows, length / 64,
                     count, turned ? 1 : 0},
                    {values.address, on.memory.address, on.exponents.address, rows, length / 64,
                     count, turned ? 1 : 0},
                    {on.memory.address, on.exponents.address, values.address, rows, length / 64,
                     count, turned ? 1 : 0, UINT64_C(0x0706050403020100),
                     UINT64_C(0x0f0e0d0c0b0a0908), UINT64_C(0x1716151413121110),
                     UINT64_C(0x1f1e1d1c1b1a1918), number, step},
                };
                bool answered;

                noted_begin(&card, answer != 0, blocks == 0 && answer == 0);
                if (function == 0) {
                    answered = nvfp4_card_quantize(&card, &on, values, turned);
                } else if (function == 1) {
                    answered = nvfp4_card_values(&card, values, &on, turned);
                } else {
                    answered = nvfp4_card_quantize_random(&card, &on, values, turned, key, number,
                                                          step);
                }
                CHECK(answered == (answer != 0));
                CHECK(blocks == 0 ? noted.calls == 0
                                  : noted.calls == 1 &&
                                        noted_is(0, &card, &nvfp4_card_entries, entries[function],
                                                 blocks, 128, expected[function],
                                                 function == 2 ? 13 : 7));
            }
        }
    }
    noted.on = false;
}

// What the functions for matrices both ways ask of a card: one run of the
// entry in blocks of 128 threads, a block for every square of 64 vectors
// by one group in every matrix. The parameters: the matrices that are
// written; for matrices of floats their exponents and the floats, and for
// transposes the matrices that are read; and the vectors and the groups of
// a matrix that is made of floats or read. The function returns what the
// card answers. For matrices without squares it asks nothing, and returns
// whether the card is good.
static void test_card_squares_asked(void)
{
    static const size_t shapes[][4] = {
        // The matrices, their vectors, the length of a vector, the blocks.
        {1, 64, 64, 1},      {4, 64, 64, 4},         {2, 64, 1024, 32},  {3, 192, 128, 18},
        {5, 256, 256, 80},   {1, 524288, 524288, 67108864},              {31, 524288, 524288,
                                                                          2080374784},
        {0, 64, 64, 0},      {2, 0, 64, 0},          {2, 64, 0, 0},
    };
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};

    for (int function = 0; function < 2; function++) {
        for (size_t s = 0; s < COUNT(shapes); s++) {
            const size_t count = shapes[s][0];
            const size_t rows = shapes[s][1];
            const size_t length = shapes[s][2];
            const size_t blocks = shapes[s][3];
            const struct nvfp4_card_matrices on = {
                {UINT64_C(0x4235) << 44, count * on_card_bytes(rows, length)},
                {UINT64_C(0x4236) << 44, count * 4}, count, rows, length,
            };
            const struct nvfp4_card_matrices across = {
                {UINT64_C(0x4237) << 44, count * on_card_bytes(length, rows)},
                on.exponents, count, length, rows,
            };
            const struct card_memory values = {UINT64_C(0x4238) << 44,
                                               count * rows * length * 4};

            for (int answer = 0; answer < 2; answer++) {
                const uint64_t expected[2][5] = {
                    {on.memory.address, on.exponents.address, values.address, rows, length / 64},
                    {across.memory.address, on.memory.address, rows, length / 64},
                };
                bool answered;

                noted_begin(&card, answer != 0, blocks == 0 && answer == 0);
                if (function == 0) {
                    answered = nvfp4_card_quantize_transposable(&card, &on, values);
                } else {
                    answered = nvfp4_card_transpose(&card, &across, &on);
                }
                CHECK(answered == (answer != 0));
                CHECK(blocks == 0 ? noted.calls == 0
                                  : noted.calls == 1 &&
                                        noted_is(0, &card, &nvfp4_card_entries,
                                                 function == 0 ? "nvfp4_quantize_transposable"
                                                               : "nvfp4_transpose",
                                                 blocks, 128, expected[function],
                                                 function == 0 ? 5 : 4));
            }
        }
    }
    noted.on = false;
}

// What the values of chosen vectors ask of a card: one run of the entry in
// blocks of 128 threads, as many as have a thread for every group of every
// chosen vector. The parameters: the floats, the matrix and its exponent,
// the groups of a vector, the number of the chosen, and where their
// numbers lie. The function returns what the card answers. For no vectors,
// and for vectors without groups, it asks nothing, and returns whether the
// card is good.
static void test_card_chosen_asked(void)
{
    static const size_t shapes[][4] = {
        // The vectors of the matrix, their length, the chosen, the blocks.
        {1, 64, 1, 1},        {33, 64, 128, 1},    {33, 64, 129, 2},  {100, 320, 77, 4},
        {64, 1024, 5, 1},     {7, 64, 1000, 8},    {4294967232, 64, 3, 1},
        {5, 524288, 33554431, 2147483584},         {300, 128, 0, 0},  {300, 0, 9, 0},
    };
    struct card card = {.kind = CARD_SPIRV, .threads = CARD_THREADS};

    for (size_t s = 0; s < COUNT(shapes); s++) {
        const size_t rows = shapes[s][0];
        const size_t length = shapes[s][1];
        const size_t chosen = shapes[s][2];
        const size_t blocks = shapes[s][3];
        const struct nvfp4_card_matrices on = {
            {UINT64_C(0x5235) << 48, on_card_bytes(rows, length)},
            {UINT64_C(0x5236) << 48, 4}, 1, rows, length,
        };
        const struct card_memory values = {UINT64_C(0x5237) << 48, chosen * length * 4};
        const struct card_memory which = {UINT64_C(0x5238) << 48, chosen * 4};
        const uint64_t expected[6] = {values.address, on.memory.address, on.exponents.address,
                                      length / 64, chosen, which.address};

        for (int answer = 0; answer < 2; answer++) {
            noted_begin(&card, answer != 0, blocks == 0 && answer == 0);
            CHECK(nvfp4_card_values_of(&card, values, &on, which, chosen) == (answer != 0));
            CHECK(blocks == 0 ? noted.calls == 0
                              : noted.calls == 1 &&
                                    noted_is(0, &card, &nvfp4_card_entries, "nvfp4_values_of",
                                             blocks, 128, expected, 6));
        }
    }
    noted.on = false;
}

// The shape that a card gets is the one of 128 threads on a card of NVIDIA,
// whatever its blocks have room for, and on a card whose blocks have room
// for fewer than 256 threads; and the one of 256 threads on every other.
// The two are as their description says, and so are the blocks of the
// program in PTX.
static void test_card_shape(void)
{
    static const struct {
        uint32_t maker;
        size_t threads;
        size_t shape;
    } cases[] = {
        {CARD_NVIDIA, CARD_THREADS, 0}, {CARD_NVIDIA, 256, 0}, {CARD_NVIDIA, 128, 0},
        {0x8086, CARD_THREADS, 1},      {0x8086, 257, 1},      {0x8086, 256, 1},
        {0x8086, 255, 0},               {0x8086, 128, 0},      {0x1002, CARD_THREADS, 1},
        {0x1002, 128, 0},               {0, 256, 1},           {0, 128, 0},
    };
    static struct card card = {.kind = CARD_SPIRV};
    const struct nvfp4_code_shape *const larger = &nvfp4_code_shapes[0];
    const struct nvfp4_code_shape *const smaller = &nvfp4_code_shapes[1];

    CHECK(COUNT(nvfp4_code_shapes) == 2);
    CHECK(larger->along_a == 16 && larger->along_b == 8 && larger->tile_a == 4 &&
          larger->tile_b == 8);
    CHECK(smaller->along_a == 16 && smaller->along_b == 16 && smaller->tile_a == 4 &&
          smaller->tile_b == 4);
    for (size_t c = 0; c < COUNT(cases); c++) {
        card.maker = cases[c].maker;
        card.threads = cases[c].threads;
        CHECK(nvfp4_code_shape(&card) == &nvfp4_code_shapes[cases[c].shape]);
        const struct nvfp4_card_block block = nvfp4_card_spirv_block(&card);

        CHECK(block.vectors_a == 64 && block.vectors_b == 64 &&
              block.threads == (cases[c].shape == 0 ? 128 : 256));
    }
    CHECK(nvfp4_card_ptx_block.vectors_a == 64 && nvfp4_card_ptx_block.vectors_b == 32 &&
          nvfp4_card_ptx_block.threads == 128);
}

void test_nvfp4_parts(void)
{
    // The code written for the processor is the code that runs on it.
#if defined(CPU_X86_64)
    static const uint8_t seed[] = "nvfp4_parts";
    const bool avx2 = (cpu_features() & CPU_AVX2) != 0;

    CHECK(nvfp4_select() == (avx2 ? &nvfp4_avx2 : &nvfp4_portable));
    // And the back end for AVX2 is the vector code in each of its parts: a
    // portable function in its place would return the same, more slowly.
    CHECK(nvfp4_avx2.scales_valid == nvfp4_scales_valid_avx2 &&
          nvfp4_avx2.quantize == nvfp4_quantize_avx2 &&
          nvfp4_avx2.quantize_transposable == nvfp4_quantize_transposable_avx2 &&
          nvfp4_avx2.tile == nvfp4_tile_avx2);
    if (avx2) {
        shake256_init(&stream);
        keccak_absorb(&stream, seed, sizeof seed);
        test_scales_valid();
        test_tiles();
    }
#else
    CHECK(nvfp4_select() == &nvfp4_portable);
#endif
    test_random_nonce();
    // The program in SPIR-V is looked at where there is no card as well.
    test_card_entries();
    test_card_refused();
    test_card_shape();
    test_card_products_asked();
    test_card_exponents_asked();
    test_card_floats_asked();
    test_card_squares_asked();
    test_card_chosen_asked();
    // Whether a card that is to be there opens is for the tests of the
    // cards to say.
    const size_t cards = check_cards();

    for (size_t index = 0; index < cards; index++) {
        struct card card;

        if (card_open(&card, index)) {
            test_card_records(&card);
            if (card.kind == CARD_PTX) {
                test_card_integers(&card);
            } else {
                test_card_floats(&card);
            }
            card_close(&card);
        }
    }
}
