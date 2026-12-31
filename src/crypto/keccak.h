// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

#ifndef KECCAK_H
#define KECCAK_H

#include <stddef.h>
#include <stdint.h>

// Keccak as standardized in FIPS 202: the Keccak-f[1600] permutation, the
// sponge built on it, and four functions of the standard. SHAKE256 is the
// hash of everything here that is named by a digest; SHAKE128, SHA3-256
// and SHA3-512 stand beside it as the standard has them. With them are two
// functions of SP 800-185 that are built on SHAKE256: cSHAKE256, which
// computes the digests, each kind under a name of its own, and KMAC256,
// the keyed function.
//
// Every function runs the fastest code the processor features in use allow
// (see cpu.h) and returns the same bytes whichever code that is.
//
// Nothing in this module branches on or indexes by the data it hashes, so
// its timing depends only on the lengths of inputs and outputs. It does
// not erase the stack it used: a caller that hashes secrets clears what it
// must once its own operation ends.

// Applies Keccak-f[1600] to a state. Lane (x, y) of the standard is
// state[x + 5 * y].
void keccak_f1600(uint64_t state[static 25]);

// A sponge: bytes are absorbed, then bytes are squeezed. One is started by
// an _init function below. It is all in its struct: a copy of a sponge
// goes on from where the sponge stands, and what the one is given or
// gives changes nothing for the other.
struct keccak {
    uint64_t state[25];
    // Bytes absorbed or squeezed per permutation.
    uint8_t rate;
    // The domain separation bits of the function followed by the first bit
    // of the padding, as the byte they form.
    uint8_t suffix;
    // How many bytes of the current block have been absorbed or squeezed.
    uint8_t offset;
    bool squeezing;
};

void shake128_init(struct keccak *sponge);
void shake256_init(struct keccak *sponge);

// Absorbs len bytes. Any number of calls may precede the first squeeze,
// none may follow it. data may be null if len is zero.
void keccak_absorb(struct keccak *sponge, const uint8_t *data, size_t len);

// Squeezes the next len bytes of output. The first call ends the input;
// the bytes produced do not depend on how they are split between calls.
void keccak_squeeze(struct keccak *sponge, uint8_t *out, size_t len);

// cSHAKE256 (SP 800-185, section 3): SHAKE256 under a name. cshake256_init
// starts a sponge with a customization string, which says what is hashed;
// bytes are then absorbed and squeezed as those of SHAKE256 are. Two
// strings make two functions that have nothing to do with each other, and
// neither of them with SHAKE256: so a digest of one kind is never the
// digest of another kind for other bytes.
//
// The name of a function, which the standard keeps for functions that NIST
// defines, is empty. Without a customization string as well, cSHAKE256 is
// SHAKE256, as the standard has it. custom may be null if its length is
// zero.
void cshake256_init(struct keccak *sponge, const uint8_t *custom, size_t custom_len);

// KMAC256 (SP 800-185, section 4): a hash under a key. kmac256_init starts
// a sponge with the key and with a customization string, which names what
// the output is for. The message is then absorbed by keccak_absorb, and
// kmac256_finish ends it and writes the output. The length of the output
// is part of what is hashed: another length gives other bytes from the
// first on, and after kmac256_finish nothing more is absorbed or squeezed.
//
// With a secret for the key, a context for the message and a label for the
// customization string, this is how SP 800-108 derives keys (section 4.4).
//
// key and custom may be null if their lengths are zero.
void kmac256_init(struct keccak *sponge, const uint8_t *key, size_t key_len,
                  const uint8_t *custom, size_t custom_len);
void kmac256_finish(struct keccak *sponge, uint8_t *out, size_t out_len);

// The whole function in one call, which is faster than the same work done
// through a sponge. in may be null if in_len is zero. The input is read in
// full before any output is written, so out may overlap in.
void shake128(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len);
void shake256(uint8_t *out, size_t out_len, const uint8_t *in, size_t in_len);
void sha3_256(uint8_t out[static 32], const uint8_t *in, size_t in_len);
void sha3_512(uint8_t out[static 64], const uint8_t *in, size_t in_len);

// SHAKE of `count` inputs of one length into as many outputs of one length:
// out[k] receives what the function above gives for in[k]. This is the call
// for work that has many hashes to do at once: a processor with AVX2 works
// on four inputs at a time and one with AVX-512 on eight.
//
// An output may overlap the input it is computed from and nothing else:
// no other input and no other output. The elements of in may be null if
// in_len is zero.
void shake128_batch(uint8_t *const out[], size_t out_len, const uint8_t *const in[], size_t in_len,
                    size_t count);
void shake256_batch(uint8_t *const out[], size_t out_len, const uint8_t *const in[], size_t in_len,
                    size_t count);

// Names the code that the processor features in use select: "portable",
// "avx2" or "avx512".
const char *keccak_implementation(void);

#endif
