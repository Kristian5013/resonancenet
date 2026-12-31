// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#include "crypto/bytes.h"

#include "test/check.h"
#include "test/suites.h"

#include <string.h>

enum { BUFFER_LEN = 24 };

// Fills two buffers alike, then puts len bytes into the second at offset:
// what a store of those bytes at that offset must turn the first into.
static void expect_store(uint8_t buffer[static BUFFER_LEN], uint8_t expected[static BUFFER_LEN],
                         size_t offset, const uint8_t *bytes, size_t len)
{
    for (size_t i = 0; i < BUFFER_LEN; i++) {
        buffer[i] = expected[i] = (uint8_t)(0xa0 + i);
    }
    memcpy(expected + offset, bytes, len);
}

void test_bytes(void)
{
    static const uint8_t bytes[8] = {0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef};
    uint8_t buffer[BUFFER_LEN];
    uint8_t expected[BUFFER_LEN];

    CHECK(load64_le(bytes) == 0xefcdab8967452301);
    CHECK(load32_le(bytes) == 0x67452301);
    CHECK(load32_be(bytes) == 0x01234567);
    CHECK(load64_be(bytes) == 0x0123456789abcdef);

    // At every alignment, with the bytes on either side left alone.
    for (size_t offset = 0; offset < 8; offset++) {
        expect_store(buffer, expected, offset, bytes, 8);
        store64_le(buffer + offset, 0xefcdab8967452301);
        CHECK_BYTES(buffer, expected, sizeof buffer);
        CHECK(load64_le(buffer + offset) == 0xefcdab8967452301);

        expect_store(buffer, expected, offset, bytes, 8);
        store64_be(buffer + offset, 0x0123456789abcdef);
        CHECK_BYTES(buffer, expected, sizeof buffer);
        CHECK(load64_be(buffer + offset) == 0x0123456789abcdef);

        expect_store(buffer, expected, offset, bytes, 4);
        store32_le(buffer + offset, 0x67452301);
        CHECK_BYTES(buffer, expected, sizeof buffer);
        CHECK(load32_le(buffer + offset) == 0x67452301);

        expect_store(buffer, expected, offset, bytes, 4);
        store32_be(buffer + offset, 0x01234567);
        CHECK_BYTES(buffer, expected, sizeof buffer);
        CHECK(load32_be(buffer + offset) == 0x01234567);
    }
}
