// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef CHACHAPOLY_H
#define CHACHAPOLY_H

#include <stddef.h>
#include <stdint.h>

// ChaCha20 and Poly1305 as RFC 8439 defines them: the stream cipher ChaCha20
// (section 2.4), and the authenticated encryption that the RFC builds from
// the cipher and the authenticator Poly1305 (AEAD_CHACHA20_POLY1305,
// section 2.8). The engine draws from the cipher the numbers by which it
// rounds at random, and the encryption is for what two machines send each
// other under a key that they share.
//
// A key is 256 bits, so a search for it costs a quantum computer 2^128
// steps. A tag is 128 bits and is checked by the receiver alone: a forgery
// can only be tried against a peer, and one that fails ends the connection.
//
// Every function runs the fastest code the processor features in use allow
// (see cpu.h) and returns the same bytes whichever code that is.
//
// Nothing here branches on or indexes by a key, a message or a tag, so the
// time a function takes depends only on the lengths it is given. No
// function erases the stack it used: a caller clears what it must once its
// own operation ends (cpu_wipe_shallow in cpu.h reaches deep enough).

enum : size_t {
    CHACHAPOLY_KEY_BYTES = 32,
    CHACHAPOLY_NONCE_BYTES = 12,
    CHACHAPOLY_TAG_BYTES = 16,
};

// The longest message one key and nonce can seal: the blocks of 64 bytes
// that 32 bits can number, less the one the tag is keyed with.
enum : uint64_t { CHACHAPOLY_MESSAGE_MAX = UINT64_C(64) * UINT32_MAX };

// XORs the key stream of ChaCha20 into len bytes: the cipher encrypts and
// decrypts by the same call. The stream starts at the block numbered
// `counter` and must not run past block 2^32 - 1. A key and a nonce
// together give one stream, so no two messages may be encrypted with the
// same blocks of it.
//
// out may be in itself, and overlaps it in no other way. Both may be null
// if len is zero.
void chacha20(uint8_t *out, const uint8_t *in, size_t len,
              const uint8_t key[static CHACHAPOLY_KEY_BYTES],
              const uint8_t nonce[static CHACHAPOLY_NONCE_BYTES], uint32_t counter);

// Encrypts len bytes and computes the tag that authenticates the
// ciphertext together with aad, bytes that are sent in the clear or known
// to both sides. A nonce is used with one key for one message, ever: a
// second message under both gives away the XOR of the two plaintexts and
// lets tags be forged.
//
// len is at most CHACHAPOLY_MESSAGE_MAX. ciphertext may be plaintext
// itself, and overlaps it in no other way; neither overlaps the tag. A
// pointer may be null if its length is zero.
void chachapoly_seal(uint8_t *ciphertext, uint8_t tag[static CHACHAPOLY_TAG_BYTES],
                     const uint8_t *plaintext, size_t len, const uint8_t *aad, size_t aad_len,
                     const uint8_t nonce[static CHACHAPOLY_NONCE_BYTES],
                     const uint8_t key[static CHACHAPOLY_KEY_BYTES]);

// Checks the tag and decrypts. Returns false if the tag does not belong to
// the ciphertext, aad, nonce and key, and then leaves zeros in plaintext:
// what was received is not what was sealed, and none of it is to be used.
//
// The lengths and the overlaps are those of chachapoly_seal.
[[nodiscard]] bool chachapoly_open(uint8_t *plaintext, const uint8_t *ciphertext, size_t len,
                                   const uint8_t tag[static CHACHAPOLY_TAG_BYTES],
                                   const uint8_t *aad, size_t aad_len,
                                   const uint8_t nonce[static CHACHAPOLY_NONCE_BYTES],
                                   const uint8_t key[static CHACHAPOLY_KEY_BYTES]);

#endif
