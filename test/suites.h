// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef TEST_SUITES_H
#define TEST_SUITES_H

// One function per test file. main.c lists them all, so a suite that is
// not in that list does not run.

void test_bytes(void);
void test_card(void);
void test_card_parts(void);
void test_chachapoly(void);
void test_chachapoly_parts(void);
void test_corpus(void);
void test_cpu(void);
void test_float32(void);
void test_float32_parts(void);
void test_keccak(void);
void test_model(void);
void test_model_parts(void);
void test_nvfp4(void);
void test_nvfp4_parts(void);
void test_tree(void);

#endif
