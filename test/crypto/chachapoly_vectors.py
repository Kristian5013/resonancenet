#!/usr/bin/env python3
# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""Writes chachapoly_vectors.h, the known answers of the
ChaCha20-Poly1305 tests.

The answers come from two sources that share nothing with the code under
test. The first is RFC 8439: the test vectors of its appendix A and the
examples of its section 2, copied here with the answers the RFC gives. The
second is the transcription of the RFC below, which follows its pseudocode
in the integers of Python: the accumulator of the authenticator is one
number there, reduced by a division. It computes the answers of the cases
the RFC has none for, and it is checked against every vector of the RFC
before it is used.

Usage: chachapoly_vectors.py > chachapoly_vectors.h
"""

from hashlib import shake_256

MASK = 0xffffffff


def words(data):
    return [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]


def rol(word, n):
    return (word << n | word >> (32 - n)) & MASK


def quarter_round(state, a, b, c, d):
    """Section 2.1."""
    state[a] = (state[a] + state[b]) & MASK
    state[d] = rol(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & MASK
    state[b] = rol(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b]) & MASK
    state[d] = rol(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & MASK
    state[b] = rol(state[b] ^ state[c], 7)


def chacha20_block(key, counter, nonce):
    """Section 2.3.1."""
    assert len(key) == 32 and len(nonce) == 12 and 0 <= counter < 1 << 32
    initial = words(b"expand 32-byte k") + words(key) + [counter] + words(nonce)
    state = list(initial)
    for _ in range(10):
        quarter_round(state, 0, 4, 8, 12)
        quarter_round(state, 1, 5, 9, 13)
        quarter_round(state, 2, 6, 10, 14)
        quarter_round(state, 3, 7, 11, 15)
        quarter_round(state, 0, 5, 10, 15)
        quarter_round(state, 1, 6, 11, 12)
        quarter_round(state, 2, 7, 8, 13)
        quarter_round(state, 3, 4, 9, 14)
    return b"".join(((after + before) & MASK).to_bytes(4, "little")
                    for after, before in zip(state, initial))


def chacha20_encrypt(key, counter, nonce, plaintext):
    """Section 2.4.1."""
    encrypted = bytearray()
    for j in range(0, len(plaintext), 64):
        key_stream = chacha20_block(key, counter + j // 64, nonce)
        encrypted += bytes(x ^ y for x, y in zip(plaintext[j:j + 64], key_stream))
    return bytes(encrypted)


def poly1305_mac(msg, key):
    """Section 2.5.1."""
    assert len(key) == 32
    r = int.from_bytes(key[:16], "little") & 0x0ffffffc0ffffffc0ffffffc0fffffff
    s = int.from_bytes(key[16:], "little")
    a = 0
    p = (1 << 130) - 5
    for i in range(0, len(msg), 16):
        n = int.from_bytes(msg[i:i + 16] + b"\x01", "little")
        a += n
        a = (r * a) % p
    a += s
    return (a % (1 << 128)).to_bytes(16, "little")


def poly1305_key_gen(key, nonce):
    """Section 2.6.1."""
    return chacha20_block(key, 0, nonce)[:32]


def pad16(data):
    """Section 2.8.1."""
    return bytes(-len(data) % 16)


def aead_encrypt(aad, key, nonce, plaintext):
    """Section 2.8.1. Returns the ciphertext and the tag."""
    otk = poly1305_key_gen(key, nonce)
    ciphertext = chacha20_encrypt(key, 1, nonce, plaintext)
    mac_data = aad + pad16(aad)
    mac_data += ciphertext + pad16(ciphertext)
    mac_data += len(aad).to_bytes(8, "little")
    mac_data += len(ciphertext).to_bytes(8, "little")
    return ciphertext, poly1305_mac(mac_data, otk)


# The texts that the RFC encrypts and authenticates more than once.
SUNSCREEN = (
    b"Ladies and Gentlemen of the class of '99: If I could offer you "
    b"only one tip for the future, sunscreen would be it."
)

IETF = (
    b'Any submission to the IETF intended by the Contributor for '
    b'publication as all or part of an IETF Internet-Draft or RFC and any '
    b'statement made within the context of an IETF activity is considered '
    b'an "IETF Contribution". Such statements include oral statements in '
    b'IETF sessions, as well as written and electronic communications '
    b'made at any time or place, which are addressed to'
)

JABBERWOCKY = (
    b"'Twas brillig, and the slithy toves\nDid gyre and gimble in the "
    b'wabe:\nAll mimsy were the borogoves,\nAnd the mome raths outgrabe.'
)

# Appendix A.1: a key, a nonce, the number of a block and that block of the key
# stream.
RFC_BLOCKS = [
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "000000000000000000000000", 0,
     "76b8e0ada0f13d90405d6ae55386bd28bdd219b8a08ded1aa836efcc8b770dc7"
     "da41597c5157488d7724e03fb8d84a376a43b8f41518a11cc387b669b2ee6586"),
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "000000000000000000000000", 1,
     "9f07e7be5551387a98ba977c732d080dcb0f29a048e3656912c6533e32ee7aed"
     "29b721769ce64e43d57133b074d839d531ed1f28510afb45ace10a1f4b794d6f"),
    ("0000000000000000000000000000000000000000000000000000000000000001",
     "000000000000000000000000", 1,
     "3aeb5224ecf849929b9d828db1ced4dd832025e8018b8160b82284f3c949aa5a"
     "8eca00bbb4a73bdad192b5c42f73f2fd4e273644c8b36125a64addeb006c13a0"),
    ("00ff000000000000000000000000000000000000000000000000000000000000",
     "000000000000000000000000", 2,
     "72d54dfbf12ec44b362692df94137f328fea8da73990265ec1bbbea1ae9af0ca"
     "13b25aa26cb4a648cb9b9d1be65b2c0924a66c54d545ec1b7374f4872e99f096"),
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "000000000000000000000002", 0,
     "c2c64d378cd536374ae204b9ef933fcd1a8b2288b3dfa49672ab765b54ee27c7"
     "8a970e0e955c14f3a88e741b97c286f75f8fc299e8148362fa198a39531bed6d"),
]

# Section 2.4.2 and appendix A.2: a key, a nonce, the number of the first block, the
# plaintext and the ciphertext.
RFC_ENCRYPTIONS = [
    ("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "000000000000004a00000000", 1,
     SUNSCREEN.hex(),
     "6e2e359a2568f98041ba0728dd0d6981e97e7aec1d4360c20a27afccfd9fae0b"
     "f91b65c5524733ab8f593dabcd62b3571639d624e65152ab8f530c359f0861d8"
     "07ca0dbf500d6a6156a38e088a22b65e52bc514d16ccf806818ce91ab7793736"
     "5af90bbf74a35be6b40b8eedf2785e42874d"),
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "000000000000000000000000", 0,
     "0000000000000000000000000000000000000000000000000000000000000000"
     "0000000000000000000000000000000000000000000000000000000000000000",
     "76b8e0ada0f13d90405d6ae55386bd28bdd219b8a08ded1aa836efcc8b770dc7"
     "da41597c5157488d7724e03fb8d84a376a43b8f41518a11cc387b669b2ee6586"),
    ("0000000000000000000000000000000000000000000000000000000000000001",
     "000000000000000000000002", 1,
     IETF.hex(),
     "a3fbf07df3fa2fde4f376ca23e82737041605d9f4f4f57bd8cff2c1d4b7955ec"
     "2a97948bd3722915c8f3d337f7d370050e9e96d647b7c39f56e031ca5eb6250d"
     "4042e02785ececfa4b4bb5e8ead0440e20b6e8db09d881a7c6132f420e527950"
     "42bdfa7773d8a9051447b3291ce1411c680465552aa6c405b7764d5e87bea85a"
     "d00f8449ed8f72d0d662ab052691ca66424bc86d2df80ea41f43abf937d3259d"
     "c4b2d0dfb48a6c9139ddd7f76966e928e635553ba76c5c879d7b35d49eb2e62b"
     "0871cdac638939e25e8a1e0ef9d5280fa8ca328b351c3c765989cbcf3daa8b6c"
     "cc3aaf9f3979c92b3720fc88dc95ed84a1be059c6499b9fda236e7e818b04b0b"
     "c39c1e876b193bfe5569753f88128cc08aaa9b63d1a16f80ef2554d7189c411f"
     "5869ca52c5b83fa36ff216b9c1d30062bebcfd2dc5bce0911934fda79a86f6e6"
     "98ced759c3ff9b6477338f3da4f9cd8514ea9982ccafb341b2384dd902f3d1ab"
     "7ac61dd29c6f21ba5b862f3730e37cfdc4fd806c22f221"),
    ("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0",
     "000000000000000000000002", 42,
     JABBERWOCKY.hex(),
     "62e6347f95ed87a45ffae7426f27a1df5fb69110044c0d73118effa95b01e5cf"
     "166d3df2d721caf9b21e5fb14c616871fd84c54f9d65b283196c7fe4f60553eb"
     "f39c6402c42234e32a356b3e764312a61a5532055716ead6962568f87d3f3f77"
     "04c6a8d1bcd1bf4d50d6154b6da731b187b58dfd728afa36757a797ac188d1"),
]

# Section 2.5.2 and appendix A.3: a key of the authenticator, r and then s, a text and
# its tag.
RFC_TAGS = [
    ("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b",
     b"Cryptographic Forum Research Group".hex(),
     "a8061dc1305136c6c22b8baf0c0127a9"),
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "0000000000000000000000000000000000000000000000000000000000000000"
     "0000000000000000000000000000000000000000000000000000000000000000",
     "00000000000000000000000000000000"),
    ("0000000000000000000000000000000036e5f6b5c5e06070f0efca96227a863e",
     IETF.hex(),
     "36e5f6b5c5e06070f0efca96227a863e"),
    ("36e5f6b5c5e06070f0efca96227a863e00000000000000000000000000000000",
     IETF.hex(),
     "f3477e7cd95417af89a6b8794c310cf0"),
    ("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0",
     JABBERWOCKY.hex(),
     "4541669a7eaaee61e708dc7cbcc5eb62"),
    ("0200000000000000000000000000000000000000000000000000000000000000",
     "ffffffffffffffffffffffffffffffff",
     "03000000000000000000000000000000"),
    ("02000000000000000000000000000000ffffffffffffffffffffffffffffffff",
     "02000000000000000000000000000000",
     "03000000000000000000000000000000"),
    ("0100000000000000000000000000000000000000000000000000000000000000",
     "fffffffffffffffffffffffffffffffff0ffffffffffffffffffffffffffffff"
     "11000000000000000000000000000000",
     "05000000000000000000000000000000"),
    ("0100000000000000000000000000000000000000000000000000000000000000",
     "fffffffffffffffffffffffffffffffffbfefefefefefefefefefefefefefefe"
     "01010101010101010101010101010101",
     "00000000000000000000000000000000"),
    ("0200000000000000000000000000000000000000000000000000000000000000",
     "fdffffffffffffffffffffffffffffff",
     "faffffffffffffffffffffffffffffff"),
    ("0100000000000000040000000000000000000000000000000000000000000000",
     "e33594d7505e43b900000000000000003394d7505e4379cd0100000000000000"
     "0000000000000000000000000000000001000000000000000000000000000000",
     "14000000000000005500000000000000"),
    ("0100000000000000040000000000000000000000000000000000000000000000",
     "e33594d7505e43b900000000000000003394d7505e4379cd0100000000000000"
     "00000000000000000000000000000000",
     "13000000000000000000000000000000"),
]

# Appendix A.4: a key, a nonce and the key of the authenticator that they give.
RFC_ONE_TIME_KEYS = [
    ("0000000000000000000000000000000000000000000000000000000000000000",
     "000000000000000000000000",
     "76b8e0ada0f13d90405d6ae55386bd28bdd219b8a08ded1aa836efcc8b770dc7"),
    ("0000000000000000000000000000000000000000000000000000000000000001",
     "000000000000000000000002",
     "ecfa254f845f647473d3cb140da9e87606cb33066c447b87bc2666dde3fbb739"),
    ("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0",
     "000000000000000000000002",
     "965e3bc6f9ec7ed9560808f4d229f94b137ff275ca9b3fcbdd59deaad23310ae"),
]

# Section 2.8.2 and appendix A.5: a key, a nonce, the additional data, the
# plaintext, the ciphertext and the tag.
RFC_SEALED = [
    ("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f",
     "070000004041424344454647", "50515253c0c1c2c3c4c5c6c7",
     SUNSCREEN.hex(),
     "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6"
     "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36"
     "92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc"
     "3ff4def08e4b7a9de576d26586cec64b6116",
     "1ae10b594f09e26a7e902ecbd0600691"),
    ("1c9240a5eb55d38af333888604f6b5f0473917c1402b80099dca5cbc207075c0",
     "000000000102030405060708", "f33388860000000000004e91",
     "496e7465726e65742d4472616674732061726520647261667420646f63756d65"
     "6e74732076616c696420666f722061206d6178696d756d206f6620736978206d"
     "6f6e74687320616e64206d617920626520757064617465642c207265706c6163"
     "65642c206f72206f62736f6c65746564206279206f7468657220646f63756d65"
     "6e747320617420616e792074696d652e20497420697320696e617070726f7072"
     "6961746520746f2075736520496e7465726e65742d4472616674732061732072"
     "65666572656e6365206d6174657269616c206f7220746f206369746520746865"
     "6d206f74686572207468616e206173202fe2809c776f726b20696e2070726f67"
     "726573732e2fe2809d",
     "64a0861575861af460f062c79be643bd5e805cfd345cf389f108670ac76c8cb2"
     "4c6cfc18755d43eea09ee94e382d26b0bdb7b73c321b0100d4f03b7f355894cf"
     "332f830e710b97ce98c8a84abd0b948114ad176e008d33bd60f982b1ff37c855"
     "9797a06ef4f0ef61c186324e2b3506383606907b6a7c02b0f9f6157b53c867e4"
     "b9166c767b804d46a59b5216cde7a4e99040c5a40433225ee282a1b0a06c523e"
     "af4534d7f83fa1155b0047718cbc546a0d072b04b3564eea1b422273f548271a"
     "0bb2316053fa76991955ebd63159434ecebb4e466dae5a1073a6727627097a10"
     "49e617d91d361094fa68f0ff77987130305beaba2eda04df997b714d6c6f2c29"
     "a6ad5cb4022b02709b",
     "eead9d67890cbb22392336fea1851f38"),
]

def check_rfc():
    """Checks the transcription against every vector above."""
    for key, nonce, counter, stream in RFC_BLOCKS:
        key, nonce = bytes.fromhex(key), bytes.fromhex(nonce)
        assert chacha20_block(key, counter, nonce).hex() == stream
    for key, nonce, counter, plaintext, ciphertext in RFC_ENCRYPTIONS:
        key, nonce = bytes.fromhex(key), bytes.fromhex(nonce)
        assert chacha20_encrypt(key, counter, nonce, bytes.fromhex(plaintext)).hex() == ciphertext
    for key, text, tag in RFC_TAGS:
        assert poly1305_mac(bytes.fromhex(text), bytes.fromhex(key)).hex() == tag
    for key, nonce, otk in RFC_ONE_TIME_KEYS:
        assert poly1305_key_gen(bytes.fromhex(key), bytes.fromhex(nonce)).hex() == otk
    for key, nonce, aad, plaintext, ciphertext, tag in RFC_SEALED:
        sealed = aead_encrypt(bytes.fromhex(aad), bytes.fromhex(key), bytes.fromhex(nonce),
                              bytes.fromhex(plaintext))
        assert sealed[0].hex() == ciphertext and sealed[1].hex() == tag


# The sweeps: one digest over what the code returns for every length of a
# text, so that a text ends before, on and after every boundary that an
# implementation may treat in a way of its own. The eight blocks that the
# vector code computes at once are 512 bytes.

# The longest text that the cipher alone is given, 18 blocks, and the blocks
# that it starts from. The last of them leaves 18 blocks to the end of the
# key stream, block 2^32 - 1.
STREAM_SWEEP = 1152
STREAM_COUNTERS = [0, 1, (1 << 32) - 18]
# The longest text that is sealed, and the lengths that the additional data
# of those texts go through.
SEALED_SWEEP = 2100
AAD_LENGTHS = 35
# The longest additional data, for a text of TEXT_OF_AAD bytes.
AAD_SWEEP = 600
TEXT_OF_AAD = 100
# Texts of many batches, with the length of their additional data: one that
# ends with a batch and one that does not.
LONG = [(65536, 0), (70000, 13)]


def pattern(length):
    """The bytes that every test takes its inputs from."""
    return bytes((167 * i + 13) & 0xff for i in range(length))


# A key, a nonce and a text, all from the pattern.
PATTERN = pattern(44 + 70000)
KEY = PATTERN[:32]
NONCE = PATTERN[32:44]
TEXT = PATTERN[44:]


def stream_sweep(counter):
    digest = shake_256()
    for length in range(STREAM_SWEEP + 1):
        digest.update(chacha20_encrypt(KEY, counter, NONCE, TEXT[:length]))
    return digest.digest(64)


def sealed(length, aad_len):
    """A text of the pattern, sealed: the ciphertext and then the tag."""
    ciphertext, tag = aead_encrypt(PATTERN[:aad_len], KEY, NONCE, TEXT[:length])
    return ciphertext + tag


def sealed_sweep():
    digest = shake_256()
    for length in range(SEALED_SWEEP + 1):
        digest.update(sealed(length, length % AAD_LENGTHS))
    return digest.digest(64)


def aad_sweep():
    digest = shake_256()
    for aad_len in range(AAD_SWEEP + 1):
        digest.update(sealed(TEXT_OF_AAD, aad_len))
    return digest.digest(64)


def c_hex(text, indent):
    """A string of hex digits as C string literals of at most 80 digits."""
    lines = [text[i:i + 80] for i in range(0, len(text), 80)] or [""]
    return ("\n" + " " * indent).join(f'"{line}"' for line in lines)


def c_string(name, data):
    return f"static const char {name}[] =\n    {c_hex(data.hex(), 4)};\n"


def c_fields(fields):
    """The initializer of a structure whose members are strings of hex
    digits and numbers."""
    parts = [c_hex(field, 5) if isinstance(field, str) else f"0x{field:08x}" for field in fields]
    return "    {" + ",\n     ".join(parts) + "},"


def main():
    check_rfc()

    print("// Copyright (c) 2026 Kristian Pilatovich")
    print("// Distributed under the MIT software license, see the accompanying")
    print("// file LICENSE or https://opensource.org/license/mit.")
    print()
    print("// Known answers for chachapoly_tests.c and chachapoly_parts.c, written by")
    print("// chachapoly_vectors.py from the test vectors of RFC 8439 and a")
    print("// transcription of the RFC. Do not edit; run the script again.")
    print()
    print("#ifndef TEST_CHACHAPOLY_VECTORS_H")
    print("#define TEST_CHACHAPOLY_VECTORS_H")
    print()
    print("#include <stddef.h>")
    print("#include <stdint.h>")
    print()
    print("// RFC 8439, section 2.4.2 and appendices A.1, A.2 and A.4: a text encrypted with")
    print("// the key stream from the block of the given number on. The bytes are in hex.")
    print("struct chacha20_vector {")
    print("    const char *key;")
    print("    const char *nonce;")
    print("    uint32_t counter;")
    print("    const char *plaintext;")
    print("    const char *ciphertext;")
    print("};")
    print()
    print("static const struct chacha20_vector chacha20_vectors[] = {")
    for key, nonce, counter, stream in RFC_BLOCKS:
        print(c_fields([key, nonce, counter, bytes(64).hex(), stream]))
    for key, nonce, counter, plaintext, ciphertext in RFC_ENCRYPTIONS:
        print(c_fields([key, nonce, counter, plaintext, ciphertext]))
    for key, nonce, otk in RFC_ONE_TIME_KEYS:
        print(c_fields([key, nonce, 0, bytes(32).hex(), otk]))
    print("};")
    print()
    print("// RFC 8439, section 2.8.2 and appendix A.5: a text sealed.")
    print("struct chachapoly_vector {")
    print("    const char *key;")
    print("    const char *nonce;")
    print("    const char *aad;")
    print("    const char *plaintext;")
    print("    const char *ciphertext;")
    print("    const char *tag;")
    print("};")
    print()
    print("static const struct chachapoly_vector chachapoly_vectors[] = {")
    for vector in RFC_SEALED:
        print(c_fields(list(vector)))
    print("};")
    print()
    print("// RFC 8439, appendix A.3: the key of the authenticator, r and then s, a text and")
    print("// its tag. Of the vectors, those whose text is whole blocks of 16 bytes: the code")
    print("// under test authenticates nothing else.")
    print("struct poly1305_vector {")
    print("    const char *key;")
    print("    const char *text;")
    print("    const char *tag;")
    print("};")
    print()
    print("static const struct poly1305_vector poly1305_vectors[] = {")
    for key, text, tag in RFC_TAGS:
        if len(text) % 32 == 0:
            print(c_fields([key, text, tag]))
    print("};")
    print()
    print("// What follows is SHAKE256 with 64 bytes of output over what the transcription")
    print("// returns for many inputs, one after another. The key is the first 32 bytes of")
    print("// the test pattern, the nonce the next 12, a text of n bytes the n bytes after")
    print("// those, and additional data of n bytes the first n bytes of the pattern.")
    print()
    print("enum : size_t {")
    print(f"    CHACHA20_SWEEP_MAX = {STREAM_SWEEP},")
    print(f"    CHACHAPOLY_SWEEP_MAX = {SEALED_SWEEP},")
    print(f"    CHACHAPOLY_SWEEP_AAD_LENGTHS = {AAD_LENGTHS},")
    print(f"    CHACHAPOLY_AAD_SWEEP_MAX = {AAD_SWEEP},")
    print(f"    CHACHAPOLY_AAD_SWEEP_TEXT = {TEXT_OF_AAD},")
    print("};")
    print()
    print("// The ciphertexts of the texts of every length up to CHACHA20_SWEEP_MAX, encrypted")
    print("// from the block of the given number on.")
    print("struct chacha20_sweep {")
    print("    uint32_t counter;")
    print("    const char *digest;")
    print("};")
    print()
    print("static const struct chacha20_sweep chacha20_sweeps[] = {")
    for counter in STREAM_COUNTERS:
        print(c_fields([counter, stream_sweep(counter).hex()]))
    print("};")
    print()
    print("// The ciphertext and the tag of the texts of every length n up to")
    print("// CHACHAPOLY_SWEEP_MAX, each with n % CHACHAPOLY_SWEEP_AAD_LENGTHS bytes of")
    print("// additional data.")
    print(c_string("chachapoly_sweep", sealed_sweep()))
    print("// The ciphertext and the tag of the text of CHACHAPOLY_AAD_SWEEP_TEXT bytes with")
    print("// additional data of every length up to CHACHAPOLY_AAD_SWEEP_MAX.")
    print(c_string("chachapoly_aad_sweep", aad_sweep()))
    print("// The ciphertext and the tag of one long text.")
    print("struct chachapoly_long {")
    print("    size_t len;")
    print("    size_t aad_len;")
    print("    const char *digest;")
    print("};")
    print()
    print("static const struct chachapoly_long chachapoly_long[] = {")
    for length, aad_len in LONG:
        text = shake_256(sealed(length, aad_len)).hexdigest(64)
        print(f"    {{{length}, {aad_len},\n     {c_hex(text, 5)}}},")
    print("};")
    print()
    print("#endif")


if __name__ == "__main__":
    main()
