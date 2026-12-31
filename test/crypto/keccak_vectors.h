// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Known answers for keccak_tests.c, written by keccak_vectors.py from
// Python's hashlib, the samples of NIST for cSHAKE256 and KMAC256 and
// transcriptions of FIPS 202 and SP 800-185. Do not edit; run the script
// again.

#ifndef TEST_KECCAK_VECTORS_H
#define TEST_KECCAK_VECTORS_H

#include <stddef.h>
#include <stdint.h>

// Keccak-f[1600] applied once and twice to the all-zero state.
static const uint64_t keccak_f1600_once[25] = {
    0xf1258f7940e1dde7, 0x84d5ccf933c0478a, 0xd598261ea65aa9ee,
    0xbd1547306f80494d, 0x8b284e056253d057, 0xff97a42d7f8e6fd4,
    0x90fee5a0a44647c4, 0x8c5bda0cd6192e76, 0xad30a6f71b19059c,
    0x30935ab7d08ffc64, 0xeb5aa93f2317d635, 0xa9a6e6260d712103,
    0x81a57c16dbcf555f, 0x43b831cd0347c826, 0x01f22f1a11a5569f,
    0x05e5635a21d9ae61, 0x64befef28cc970f2, 0x613670957bc46611,
    0xb87c5a554fd00ecb, 0x8c3ee88a1ccf32c8, 0x940c7922ae3a2614,
    0x1841f924a2c509e4, 0x16f53526e70465c2, 0x75f644e97f30a13b,
    0xeaf1ff7b5ceca249,
};

static const uint64_t keccak_f1600_twice[25] = {
    0x2d5c954df96ecb3c, 0x6a332cd07057b56d, 0x093d8d1270d76b6c,
    0x8a20d9b25569d094, 0x4f9c4f99e5e7f156, 0xf957b9a2da65fb38,
    0x85773dae1275af0d, 0xfaf4f247c3d810f7, 0x1f1b9ee6f79a8759,
    0xe4fecc0fee98b425, 0x68ce61b6b9ce68a1, 0xdeea66c4ba8f974f,
    0x33c43d836eafb1f5, 0xe00654042719dbd9, 0x7cf8a9f009831265,
    0xfd5449a6bf174743, 0x97ddad33d8994b40, 0x48ead5fc5d0be774,
    0xe3b8c8ee55b7b03c, 0x91a0226e649e42e9, 0x900e3129e7badd7b,
    0x202a9ec5faa3cce8, 0x5b3402464e1c3db6, 0x609f4e62a44c1059,
    0x20d06cd26a8fbf5c,
};

// A function applied to the first message_len bytes of the test pattern, in hex.
struct keccak_vector {
    size_t message_len;
    const char *output;
};

static const struct keccak_vector shake128_vectors[] = {
    {0, "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26"},
    {1, "aee29766877e1011714248b82f7c9009c04c3a2234108cc5e95c2dd02d827e40"},
    {167, "aa0741ecb01d78e39f898a934cfb0f77d96070b896b14c802bbe8a11aa02a29d"},
    {168, "e0c5db947b6300bad3f583a89786919a7cb227b4fb260b82d2a0cf5e686b299c"},
    {169, "dfcb6acdb1656033d877297aebb82be282afd1a1eafc6019ffe75c2a0c6107dd"},
    {336, "ef47bbaf54a5ab4eb18ee7ee6e56b18e6a73a33aa9d343974f858ba0229de2e7"},
    {509, "88497ec06d1edf735f00a8fae3d052f49de424c0bc7ac81ff96f9612f0495cb1"},
};

static const struct keccak_vector shake256_vectors[] = {
    {0, "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f"},
    {1, "66f3e3658cd18be3d3d1dd8935d5c7ce18d92cff32063a1d3985f140fa2cfb6f"},
    {135, "8698cb412c3e33f49b02136a0152a5a9c96b87ee36f284cddb664becbd50ad3a"},
    {136, "837fafccc915ebe5ce7d76a5f7f10dd608e50a98aa49d9614e7d7e8e2903bb15"},
    {137, "f600a2f177a8c8e521705c068936b048893156cf9df97406c073f0d22a970c8f"},
    {272, "31e84c57a698c9a2dcc1185599201953fc8992fb9b565766012f9aa447d68699"},
    {413, "375f7e3fc74e1dae23fcb6ba57481fb9587a8600bdf86f60f823bda90a862bc3"},
};

static const struct keccak_vector sha3_256_vectors[] = {
    {0, "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"},
    {1, "cc7fd2d0b9381e25d5f1394227a8a4df0f82d374567632ddae402323ac71427b"},
    {135, "8ffba2f5ead0112bd957428063b8708360d8f170bf3e3356271a6654492ef4b9"},
    {136, "8637968a097008c992af0ee4342d218de523a99eef03a4daf8359cccb473a432"},
    {137, "02d732fe199f4198f8fa57a5990dd8caa812d12b1d2c9fec47b678dc57d1829d"},
    {272, "067c72dbe4cd02e06b73a398232c1865f9b87450f1973dd585e71db549400850"},
    {413, "dd53d03dd734a464f3b9502b9beaef40b75a5af27ca2c7109f5da1f0ff3aae4f"},
};

static const struct keccak_vector sha3_512_vectors[] = {
    {0, "a69f73cca23a9ac5c8b567dc185a756e97c982164fe25859e0d1dcc1475c80a615b2123af1f5f94c"
        "11e3e9402c3ac558f500199d95b6d3e301758586281dcd26"},
    {1, "e3c07e0dcd7b408668e011ad21385f8b74b384162f409cea0639b7672e30acf6d0b98141e35ee631"
        "6c3dce1014cea2acad2844e047a0a95e581a1d13c5329da8"},
    {71, "6f7d12cb8335e56518b14ff8107392c4cb80c69539aa832f6f930dc8d18c560b887867e8797dea02"
         "cf07e92c3b1230f0371d0bb89f77dde55abdf3a808f6ce35"},
    {72, "9276684ee72b6e3e741cdf242f2a4955928959e42af669342456ccdb54a0dfeb2dea9ffa5c8e58d9"
         "ad5ac869f8c20ee91b88a45c0966f99c8f4325636a20f580"},
    {73, "94a15f9265b12d9e46fc2ca6e56df7eaf9b1d4af57bfd485bca09918cd164a5edeefc413d2cfab53"
         "3ca2fbd3d05969eb5d4aaa0a6dd2ccc5a9efbad1209d0c61"},
    {144, "66cfbd2e36be77a67c0916c9f6375f18177a12bdce46271ac7fe76ce2f221bc848b69b0d6f289dac"
          "fc6d945a220018bb436275b0ec26e38e9a7f23e1c377d32c"},
    {221, "e294a8a3b8f8d05c29b8fb4dd58b4f6d0feb45ee9d21282e49fac186b0b9943a6b1917004e7ea8c0"
          "375884fa4be415873edf68b03bee34298fc7c1d833711c29"},
};

// The examples NIST publishes with FIPS 202: the byte a3, 200 times.
static const char shake128_of_a3[] =
    "131ab8d2b594946b9c81333f9bb6e0ce75c3b93104fa3469d3917457385da037cf232ef7164a6d1e"
    "b448c8908186ad852d3f85a5cf28da1ab6fe3438171978467f1c05d58c7ef38c284c41f6c2221a76"
    "f12ab1c04082660250802294fb87180213fdef5b0ecb7df50ca1f8555be14d32e10f6edcde892c09"
    "424b29f597afc270c904556bfcb47a7d40778d390923642b3cbd0579e60908d5a000c1d08b98ef93"
    "3f806445bf87f8b009ba9e94f7266122ed7ac24e5e266c42a82fa1bbefb7b8db0066e16a85e0493f"
    "07df4809aec084a593748ac3dde5a6d7aae1e8b6e5352b2d71efbb47d4caeed5e6d633805d2d323e"
    "6fd81b4684b93a2677d45e7421c2c6aea259b855a698fd7d13477a1fe53e5a4a6197dbec5ce95f50"
    "5b520bcd9570c4a8265a7e01f89c0c002c59bfec6cd4a5c109258953ee5ee70cd577ee217af21fa7"
    "0178f0946c9bf6ca8751793479f6b537737e40b6ed28511d8a2d7e73eb75f8daac912ff906e0ab95"
    "5b083bac45a8e5e9b744c8506f37e9b4e749a184b30f43eb188d855f1b70d71ff3e50c537ac1b0f8"
    "974f0fe1a6ad295ba42f6aec74d123a7abedde6e2c0711cab36be5acb1a5a11a4b1db08ba6982efc"
    "cd716929a7741cfc63aa4435e0b69a9063e880795c3dc5ef3272e11c497a91acf699fefee206227a"
    "44c9fb359fd56ac0a9a75a743cff6862f17d7259ab075216c0699511643b6439";

static const char shake256_of_a3[] =
    "cd8a920ed141aa0407a22d59288652e9d9f1a7ee0c1e7c1ca699424da84a904d2d700caae7396ece"
    "96604440577da4f3aa22aeb8857f961c4cd8e06f0ae6610b1048a7f64e1074cd629e85ad7566048e"
    "fc4fb500b486a3309a8f26724c0ed628001a1099422468de726f1061d99eb9e93604d5aa7467d4b1"
    "bd6484582a384317d7f47d750b8f5499512bb85a226c4243556e696f6bd072c5aa2d9b69730244b5"
    "6853d16970ad817e213e470618178001c9fb56c54fefa5fee67d2da524bb3b0b61ef0e9114a92cdb"
    "b6cccb98615cfe76e3510dd88d1cc28ff99287512f24bfafa1a76877b6f37198e3a641c68a7c42d4"
    "5fa7acc10dae5f3cefb7b735f12d4e589f7a456e78c0f5e4c4471fffa5e4fa0514ae974d8c264851"
    "3b5db494cea847156d277ad0e141c24c7839064cd08851bc2e7ca109fd4e251c35bb0a04fb05b364"
    "ff8c4d8b59bc303e25328c09a882e952518e1a8ae0ff265d61c465896973d7490499dc639fb8502b"
    "39456791b1b6ec5bcc5d9ac36a6df622a070d43fed781f5f149f7b62675e7d1a4d6dec48c1c71645"
    "86eae06a51208c0b791244d307726505c3ad4b26b6822377257aa152037560a739714a3ca79bd605"
    "547c9b78dd1f596f2d4f1791bc689a0e9b799a37339c04275733740143ef5d2b58b96a363d4e0807"
    "6a1a9d7846436e4dca5728b6f760eef0ca92bf0be5615e96959d767197a0beeb";

static const char sha3_256_of_a3[] =
    "79f38adec5c20307a98ef76e8324afbfd46cfd81b22e3973c65fa1bd9de31787";

static const char sha3_512_of_a3[] =
    "e76dfad22084a8b1467fcf2ffa58361bec7628edf5f3fdc0e4805dc48caeeca81b7c13c30adf52a3"
    "659584739a2df46be589c51ca1a4a8416df6545a1ce8ba00";

// SHAKE256 with 64 bytes of output over the outputs of a function for every
// message length from 0 to three blocks and a byte. A SHAKE output for message
// length n is n % (2 * rate + 5) bytes long.
static const char shake128_sweep[] =
    "dd8e76913c9be76e6dc6de74a11ef33a7f155a0ea854715ebf798d409028226e5e0d73476aa09236"
    "9a0a7157164763c68f17ee10eaabb657e6a39e75f69e3135";

static const char shake256_sweep[] =
    "8b1550a4c68ac686d09c9b46e8a0611cbea897203cd01760803e8565313e49f04beedf283f3e4764"
    "8e53703c46fa9e75818e7fb7cca9e67bde547b21548276e2";

static const char sha3_256_sweep[] =
    "491596a9c1495e6eca8ffaf30430265c545cdd4d30f62305e4c8c20d95e416d21700c042a4cbc38e"
    "02577bb04c5de478d315b10f379dfddb1b240dde545ff2a7";

static const char sha3_512_sweep[] =
    "20b85d88620520a5ea8c56fba34ddc5f97b14c22192a8710e782c22c2634bddf1daba6084ca1d004"
    "cd624489ed3713d45c848ca2f2177f3053571ffd0257cdfc";

// The samples of cSHAKE256 that NIST publishes with SP 800-185, in hex.
struct cshake256_vector {
    const char *message;
    const char *custom;
    const char *output;
};

static const struct cshake256_vector cshake256_vectors[] = {
    {"00010203",
     "456d61696c205369676e6174757265",
     "d008828e2b80ac9d2218ffee1d070c48b8e4c87bff32c9699d5b6896eee0edd164020e2be0560858"
     "d9c00c037e34a96937c561a74c412bb4c746469527281c8c"},
    {"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f2021222324252627"
     "28292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f"
     "505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f7071727374757677"
     "78797a7b7c7d7e7f808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f"
     "a0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7",
     "456d61696c205369676e6174757265",
     "07dc27b11e51fbac75bc7b3c1d983e8b4b85fb1defaf218912ac86430273091727f42b17ed1df63e"
     "8ec118f04b23633c1dfb1574c8fb55cb45da8e25afb092bb"},
};

// The sweep of cSHAKE256: SHAKE256 with 64 bytes of output over the outputs
// of CSHAKE256_SWEEP cases. Case n has a customization string of 11n % 277
// bytes, a message of 13n % 280 and an output of 17n % 300: the first bytes
// of the pattern, and its bytes from CSHAKE256_MESSAGE_AT on.
enum : size_t {
    CSHAKE256_SWEEP = 600,
    CSHAKE256_MESSAGE_AT = 300,
};

static const char cshake256_sweep[] =
    "a8b10262de61b742b1c67ef56c5e32c8c0dc9e5d7f56cf6e1cf14d4bdfca92a4ab64db2636b1d5f7"
    "b9f68b98e640ccfbd2d949205450d968bc380bcce90c0a3b";

// cSHAKE256 with a customization string of a length on either side of 2^16
// bits. The string and the message are the first bytes of the pattern, and
// `digest` is SHAKE256 with 64 bytes of output of the output.
struct cshake256_long {
    size_t custom_len;
    size_t message_len;
    size_t out_len;
    const char *digest;
};

static const struct cshake256_long cshake256_long[] = {
    {8191, 3, 64,
     "93c4bf4c57a99deaa6d6c0cc65055a039711dca2122bf601c65c4d278a505f88a856a77b46e35ff6"
     "1f485a4ccd76a7dad48616ba0b8b959950577ea146862281"},
    {8192, 3, 64,
     "1eeed41aa4d510ea03be9d1f14fd4195ed78459b85bdc29ac1e3381268b40d0697da0d68b4fa3524"
     "de5f19dd662016b72aad24531dfd4c47452c2ef6baed4570"},
};

// The samples of KMAC256 that NIST publishes with SP 800-185, in hex.
struct kmac256_vector {
    const char *key;
    const char *message;
    const char *custom;
    const char *output;
};

static const struct kmac256_vector kmac256_vectors[] = {
    {"404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f",
     "00010203",
     "4d7920546167676564204170706c69636174696f6e",
     "20c570c31346f703c9ac36c61c03cb64c3970d0cfc787e9b79599d273a68d2f7f69d4cc3de9d104a"
     "351689f27cf6f5951f0103f33f4f24871024d9c27773a8dd"},
    {"404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f",
     "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f2021222324252627"
     "28292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f"
     "505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f7071727374757677"
     "78797a7b7c7d7e7f808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f"
     "a0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7",
     "",
     "75358cf39e41494e949707927cee0af20a3ff553904c86b08f21cc414bcfd691589d27cf5e15369c"
     "bbff8b9a4c2eb17800855d0235ff635da82533ec6b759b69"},
    {"404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f",
     "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f2021222324252627"
     "28292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f"
     "505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f7071727374757677"
     "78797a7b7c7d7e7f808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f"
     "a0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7",
     "4d7920546167676564204170706c69636174696f6e",
     "b58618f71f92e1d56c1b8c55ddd7cd188b97b4ca4d99831eb2699a837da2e4d970fbacfde50033ae"
     "a585f1a2708510c32d07880801bd182898fe476876fc8965"},
};

// The sweep of KMAC256: SHAKE256 with 64 bytes of output over the outputs of
// KMAC256_SWEEP cases. Case n has a key of 7n % 141 bytes, a customization
// string of 11n % 136, a message of 13n % 280 and an output of 17n % 300: the
// first bytes of the pattern, and its bytes from KMAC256_CUSTOM_AT and from
// KMAC256_MESSAGE_AT on.
enum : size_t {
    KMAC256_SWEEP = 600,
    KMAC256_CUSTOM_AT = 300,
    KMAC256_MESSAGE_AT = 600,
};

static const char kmac256_sweep[] =
    "cdaf864ac70a913dfe7bd84be8d1de0e5c957dc4c0f66e4ffd85b7ca40bdabc65735242cbb15499f"
    "bc63ec8cc51f99f457ac6f959bddd00016ff1d02a9056747";

// KMAC256 with a length on either side of 2^16 bits. The key, the customization
// string and the message are the first bytes of the pattern, and `digest` is
// SHAKE256 with 64 bytes of output of the output.
struct kmac256_long {
    size_t key_len;
    size_t custom_len;
    size_t message_len;
    size_t out_len;
    const char *digest;
};

static const struct kmac256_long kmac256_long[] = {
    {8191, 0, 3, 64,
     "61899214497e75ea0dda470de7c8cbd2c73ff9be3e231fe6e235dc6808b8b2cb9a501c52fd0f26e1"
     "f14c35f3d112e99998caee88c5061b8049386351fe0ba4ee"},
    {8192, 0, 3, 64,
     "65ccd3bac59fb3970040a8fa0d74b52c9be32e69a995196a71bc7dd4df4823b2d452d5c4bb46cb6e"
     "49f0b19d9050482d5d93bb30a8414c560471f041b2d67604"},
    {32, 8191, 3, 64,
     "2c55320552ca0ae1d78f1c1d9f4bc747d2171a40be0ddbcdb15d904d191104da33616868079bff5c"
     "795f97e84c2a45152ddbf3c77efa42a327991b47b90b39ec"},
    {32, 8192, 3, 64,
     "961119ae522499e1c76e9b0073b4981ab72f32796e257577cdec0231c3cf5a602dd3e602f2e138c4"
     "b9ba2587ff720a6fcee85b5d59cc9c3f0948ce6c31b6e085"},
    {32, 20, 3, 8191,
     "d59c036c7c15f5133bd60b4b0437f8f13ee5f388bfef926808733cf0c3a0a1565a95f1bbf9ff0dad"
     "ea3528332dc3c85cc7fc5ac1d93bf2b2de8db0abaf37c197"},
    {32, 20, 3, 8192,
     "2f9fd3d551ca871bd4b0a1965919535cb80804044f471971756a8ac8ca9b7b30749c99297eda8eec"
     "90d9c278f80c95021d07f30e2689b6999fcca0edef135d25"},
};

#endif
