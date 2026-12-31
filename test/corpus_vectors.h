// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Known answers for the tests of the corpus, written by corpus_vectors.py:
// do not edit. The model there joins the digests of the chunks of a string
// level by level, with the models of blocks and of Keccak.

#ifndef TEST_CORPUS_VECTORS_H
#define TEST_CORPUS_VECTORS_H

#include <stddef.h>
#include <stdint.h>

// How many chunks and how many pieces a string of so many bytes has.
struct corpus_counted {
    uint64_t bytes;
    uint64_t chunks;
    uint64_t pieces;
};

static const struct corpus_counted corpus_counted[] = {
    {UINT64_C(0), UINT64_C(0), UINT64_C(0)},
    {UINT64_C(1), UINT64_C(1), UINT64_C(1)},
    {UINT64_C(64), UINT64_C(1), UINT64_C(1)},
    {UINT64_C(960), UINT64_C(1), UINT64_C(1)},
    {UINT64_C(1023), UINT64_C(1), UINT64_C(1)},
    {UINT64_C(1024), UINT64_C(1), UINT64_C(1)},
    {UINT64_C(1025), UINT64_C(2), UINT64_C(1)},
    {UINT64_C(1088), UINT64_C(2), UINT64_C(1)},
    {UINT64_C(16776192), UINT64_C(16383), UINT64_C(1)},
    {UINT64_C(16777215), UINT64_C(16384), UINT64_C(1)},
    {UINT64_C(16777216), UINT64_C(16384), UINT64_C(1)},
    {UINT64_C(16777217), UINT64_C(16385), UINT64_C(2)},
    {UINT64_C(16778240), UINT64_C(16385), UINT64_C(2)},
    {UINT64_C(8000000000000), UINT64_C(7812500000), UINT64_C(476838)},
    {UINT64_C(18446744073709551615), UINT64_C(18014398509481984), UINT64_C(1099511627776)},
};

// A string of the tests is so many bytes of the pattern (check.h), in
// which some chunks carry their number: in their first eight bytes, the
// lowest first, where they have eight. They are the chunks whose number
// is a multiple of `stride`, and the first two and the last two of every
// piece and of the string.
//
// The short strings: the digest of each, how many digests stand beside
// the ways of all its chunks together, and SHAKE256 of those digests in a
// row, from the way of the first chunk on. In hex, as every digest here.
struct corpus_short {
    size_t bytes;
    size_t beside;
    const char *root;
    const char *ways;
};

enum : size_t { CORPUS_SHORT_STRIDE = 1 };

static const struct corpus_short corpus_short[] = {
    {1, 0,
     "fb4eb560332348f29f3f5e0492a2e1c73210740cda5ee88b501df2f265b660ba57cbd4ffde45507251a04c49"
     "94271c1f8600711e6cfba3508fbc9a53447ae558",
     "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d"
     "67b592f6fc821c49479ab48640292eacb3b7c4be"},
    {2, 0,
     "559db2d4b65e35716bca1057d99a5df7da714106dd326087c23bdc3a79a5e1a8508acb00aeb536f001df6ce9"
     "29604c020fc28835f74383283f0cbd7b5c573851",
     "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d"
     "67b592f6fc821c49479ab48640292eacb3b7c4be"},
    {7, 0,
     "043f316bda1652b69012746f9a298e7b2009463a0f63050dc692dcb121bfa457d226f309062da6a65c105c73"
     "06a5754afbfcf730ac535e0e09726770c1e9a7f0",
     "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d"
     "67b592f6fc821c49479ab48640292eacb3b7c4be"},
    {8, 0,
     "f9d846c94f2ee7dd313786e6c82a6fb47c07859b56eb6cc5b98dffdf2f86ad064b169fbc092f2a9a67218e42"
     "50f2e8e0cc02636c5c62d0fe61a7f5ee22735778",
     "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d"
     "67b592f6fc821c49479ab48640292eacb3b7c4be"},
    {9, 0,
     "6a8fcb902a058b399b86666cae0ac2b481d455433b554691b25e52b158bafddf86c8fc6013da66086fb83a27"
     "b4897e182b315dcbee94c3af6afd1181c686325d",
     "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d"
     "67b592f6fc821c49479ab48640292eacb3b7c4be"},
    {1023, 0,
     "a27363bf931c22cd8dbe78c3e66bfacbf213c09629dfdab5e64f1c40a0ec61aa2eb8a8e91a645b0fef867f02"
     "79229788c72a4e52be176559d8842cf008a11f83",
     "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d"
     "67b592f6fc821c49479ab48640292eacb3b7c4be"},
    {1024, 0,
     "98d0fc3c0c4bb56ec542ee54238c1fe31a811dd19159db90c8326e8be429be277d5f0769fd8b609ea137e112"
     "cda1960dfa5e0178c5b67e4708c6eb5ff5b718e9",
     "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762fd75dc4ddd8c0f200cb05019d"
     "67b592f6fc821c49479ab48640292eacb3b7c4be"},
    {1025, 2,
     "7e123e6b72961fa3c1f6f4641b61dec1ae18a2d95187743a4149a735fc80edbe397308bbcdef2389c2167e4c"
     "cde2c696ec332ff3b3a805c92da71c273d4b0792",
     "9f3759290861deb76db82d9168a1c1a8b9499c9739c5bd9ab33c63cccb701812671306de9bc4a038edd6aa6c"
     "3e2d829bc9f38565ca4904db007e7d7d16a7f354"},
    {2047, 2,
     "fe35de30bde44dfae807420b7b61d2d38045f21f19410b65651bc36563889102cc4899669e78059076f58869"
     "17a61bcbed2e003ed825e7a1e6b0cde6ebf6956f",
     "0986b7884757f0bb0cf153940e7328d9d29c9a4164389ea19d92b380c7c9d4cea68456199cbbde5aeb4c5c39"
     "a13150e999f0086ba2ead6adfbe0b5cea172e895"},
    {2048, 2,
     "d8f87db9c5b569fd280a07f94b052930130a62137f19fb4bb275c16770267d3cb7ce4a4b5547835304c72ee4"
     "45be7f6f4a7f027066a40d87ba393a60a3d68101",
     "bc93bcaa3fd900237ae21801b19bd1038202316ed117cfe147924dfb76f6b57f6e9c87a5dcca95db0d0174de"
     "fbb548e0f40876eb3fb2aa5cce85c9b6d494ba14"},
    {2049, 5,
     "40a3ae0c36c00ef41dc0fe46008419f60b704e00314553927e81fd1939468128870be70fd3f7c790c1ef77ac"
     "c16b05f0bccac69dacfcd1b84560c08cd532ed17",
     "d1cc938fd1b330f8c36136fd9f5a7eb7da66f8f06940a69bb5588607e1e2e8c859cb934a418f41f8d87cbfa2"
     "001266cc57a896da4245837dd845566405586b82"},
    {2682, 5,
     "32e6b6a38abf6e30ce4292778c5eac8afb3f050ad2959ea79cb753cddd3b3a64f73490b69a1d53d6d2e741fe"
     "0251c8fb4a7691e1841c49bc3285b11ac8d0978d",
     "5f04d38fcd79e2129f39218605e6cdaa91bcff1b36c1f4b8d46a2032e47e382b2da6e5fba55e30394f1a4c64"
     "ef24d119d82b9c282312d5ab6f807194fcf7651e"},
    {3917, 8,
     "f369b7e66185f74db6e4d42917dbbc5571fccb8792dac56ea760d1c8cecf5f390fa1e057704557aff2b9dc41"
     "213973d5287757a5b33e9f52fa6d53d93ece68fd",
     "077b86cbea867e779a93c89a8b4a2359a29d1ef53c0eb24311986c2ac22fcf16faec45132c3478c8cda59a49"
     "47e36f217b26ba1997101cabb1e3c37a1cd2b7f2"},
    {4128, 13,
     "8492d38dca12f962257baf5f95d5f11a7ae109961771551ac2fe51e5f79cea4b1d38aa5671457ed9d3d508d5"
     "df19bcfd334a1809dc53dc39b17f55c0fe1a2117",
     "2ab2f2d208f47dace44df25841beee091f14d814bed9fd4936af19274325131995a7bf4bb0f2ba3a42c6bfc3"
     "85bc089ed84cd7aa70643b6c96f6ed2698a30427"},
    {5363, 16,
     "17b173579b7a5b8bf9748e457c70c1c8fd42492d007b4acccf75f361e1d3dd9e8d00ff5d945c07fd56408bf4"
     "6b8fa2cab5414efb67df8990cf652ffd693b0460",
     "82ace73ffbd6d95b1f2085542de18e3c25dc84959a18e45a5af04d472320dc092a018e2cad89d8003d45a89b"
     "6bb50cdc16a277373edf97d444d48a6250ebd998"},
    {6598, 20,
     "eaec82d19b8e9980f694d382735c6468309ddcfa7b34f04e3141cf14c95aed3fb6590007932702f7fbe84de9"
     "b266bf8d59885d3022f9db0902ba576bbc233036",
     "ef265ca5d3b016cc4211c89cc3bfb6fcd4b6195652937cf81889bda9dc8fea667a0d7ba8ff66f8bc9424ff86"
     "ef43be6d5f5130cb27cad75de4ccdacdef508982"},
    {7833, 24,
     "41eca341109aab03f953983e0f67016472781e1aa97245d674c199cc60b7839f51774952b3dbce2937cfc991"
     "b705e38c74ff22a83ebde7582eef20c54266c575",
     "8362c03c365cc7c608354b8efdc4add9eea205d5d1992075b0236d7b88a08e8ac5f8c4e63cd5ef455aa599f1"
     "dd332bb6c5d9ea600281d9cd6169fad1b88a297e"},
    {9068, 33,
     "d4938fc358dcedb5cb19693408bb07594de44dc2859d6930b251ea9de9367bc8c73b44c464a49e025f5c355f"
     "21b50c640206e9309b854c5cc822ba4f1a748ec1",
     "6111490ef7ecdd6db154760e86fe8746e103775e02472eeed2ec4ff89cbdbcf3bb0c187f068a2f948f94a3cf"
     "836efc6d228dd9694207c07a94ce6b0d821e4d34"},
    {9279, 36,
     "143856c62e2c382b93caa8437e33ade4aa2e34d6c8a136b99c5ffcb843a25a65be329c29f71232ad853422ee"
     "9d39331c5ffe1874dd9cc4ff8e8bfafd4e8b3c09",
     "54f17691766e0c090224a19a29a073e38267641cdfeae3fab719df9590b1c117b9a7ea9a85d2b231debadfd9"
     "3f29a5de5af7fb8b20d1beea8ade723dfe0a3b1f"},
    {10514, 40,
     "4fb7bb33d2e13a0e07730d114651bf10430fee21ac746ba297f17dd1ae0713a7b275adefdce7c66e4397255a"
     "8fe0e56e364a97a0fb8070360c045a22d6dd6201",
     "478b73afb264f34211348dbc344cb9a26d8205c6ff70f9058215da640d4de1267e76097941422c372d456ceb"
     "723bb98c0f2e075311a6669d95f217065668cd45"},
    {11749, 44,
     "23e54863303ae5fb6219f0511145a9ee91b5c94dad8cd466ecfbd0c11278972e5ac1106228a92b7f8283b91c"
     "603f518a6f43279893480502b30efee8839d520a",
     "a5b12095d9c60cf89c638e45de00725b70ebe8696b29f242b51123b81dd7b4251a7170aae4d0752f687e581e"
     "08d558266280fcbff0cab84de5b68a61054ad53c"},
    {12984, 50,
     "6d6f92442278492744ed122ddd93fbaa533caff09a5504712edd3b4ca56d3b96ab8be54e3f4e8b185db92ed3"
     "400c5e7549eea5b287d30c7d782658b847314e07",
     "01a5987770649ecafc2e62315401180392a4b04df4eb4b27843ef4fb32285f5dade447c0507939102070fba3"
     "cd3690660c7e21d52220ae5447ce173e1aff285a"},
    {14219, 54,
     "1cd1ab99cdbbe437ed8722bd66d9c1bba0be09071c1e60ab96c98c10468fbd384630ff99d4e6b0e04aceade4"
     "c072e90116d5051fd29af002858a90ec5450d0d3",
     "e32e59a3e4a806f9aeb245df4870c718934ed74d3740a5424220b600ddf2d9dcf1acae0706694e842e53b63a"
     "a1aadb474e40b4e7680a87836602b7cd9c6728f1"},
    {14430, 59,
     "413887b8d7f5f6f0ca9f5f68b4ac852d1f6267b9c4c0bc3afc0bdf9c8d5f96c2cf83d54004d9c515e66e447a"
     "f391a219bf0a7ed1db19ecbcc9c6ad52a279434a",
     "ebf655c29618f396510206f055b6a7bdddcdd740792218843ab1493861aca34986bb1c2c164d69abe8704114"
     "032fb837ab6344693975348c0dca2414462bf41e"},
    {15665, 64,
     "633149c2489aaaa2c117ba44c575061ca8188e2a968b2df96c83d9ebf9cf42e1b839fb164257692a6b3ad7f7"
     "0bbe4312910ca5e3c98010ca8d60be6ef6f81d3c",
     "8873142043b841769e0c4205be08031bfe37559014dfc3a6d0063e98719fc402d7042d6ca7cac7b809a0cbbd"
     "bf41e39c92c612a4ad01a5b2a04012328854cab4"},
    {16900, 81,
     "6c9b927444db9a89069c9cd8fdf1ec19118b2dafec16515d84cce53aa0e07def52e670a41fcff1c29bcd9db7"
     "a09420f287023dc406b1c03e866547b27319a1ca",
     "2a8b5032945540683d81df746f8a26274561dadc20a993bb706de1fb37116c4f2fa9a0b095bbcfe234370994"
     "24bf99f5840610aa6e7fce629e443356a77d2b16"},
    {18135, 84,
     "ab7da42356d570e6a3f7257d59a660ca638945e0d4e77d6810ccf043a0534007174fee4203275c9f724bec7f"
     "c118fc84459b81743caae57b6c265c96afd00d2e",
     "83a9d559451d550999a7cdbc73e20931b8f01c2971cd2a0384fbd40746b08c580872700d2b2f28517036bddb"
     "7b15f327ae1b11bddf003de21f70f330c84759af"},
    {19370, 88,
     "1116705e046c6542b6bf278ae053be20ab23bb5011854f6cd16a2f785cc31d1c8295ef83659515598c0698ed"
     "f0c9ec2b216339450e40dbff238bd30abcb3a9fe",
     "f01145724e892b8ae73126f264fab353b67d5ef61e0743d57f882a5838ef85b76a6e9281a1e564d886c2ac24"
     "1690d0c2c195cf1bb0f22424fdd4767f1721024e"},
    {19581, 92,
     "e855aedfc8e4ee5fc1670eb5a282f6406c483b9435fccab07fa8cd5e92e1ca47a45b831550a37bc9a95af1ae"
     "273cfcacf35594f9ece55ae7bedccc1d66326d48",
     "73ac4fd3e5a4bf5d7606fbcb58e3892b0a411e337a2c1c81c1657d6ab039867e7710ec0e87b389318652661d"
     "3fee4e94c73444f2fd321232673ca87458e6eeb0"},
    {20816, 98,
     "768b07f37164e1941eb62247ee8d2464f33098a139006f863bff301b4b7a3243ff3eda56fc184b8962c3d3d7"
     "3df2ee9dbe407181008b0d17e3d17953b8287789",
     "3ff77f07cbbe603db5f9a74b2918c7ae10cdc2a0b43c4665c787b911b9c6dc0d3c471c89d818c517956f9318"
     "61b744e7c45a33ec30046baf535e74ba204cc527"},
    {22051, 102,
     "000b95939a17d92c46406744a5674fa1b28d5a51267ec120b1c1a4acf7991696149232591ca014bfed0c3284"
     "e8899747736927fc32ec5fff691445e7b5266a84",
     "88898a7113e7c83a464d811acf7684a17ecfb2404a98fefc17a8d22f651a2ef4796d4c9bd24c0bb3e1989c33"
     "1a3302090e1e0b4875a0fab7ed06a88e2be516f5"},
    {23286, 107,
     "1dfaf9d588502ba1b8c3836df696bb6e9dcb67f16c0e3a07f7be814781b19362ff5ba8b8ac3c93a21225f5cc"
     "3358403c349fb22516ab70bfd6d7e5b2d181f119",
     "1b206e83895948bc6338e0e807b2b244665735838e9e0f1824837c87ac58bd8b07fc8121dedeac1158fe47d9"
     "d960530ba59b31853fe129056e1462fe67bd7b92"},
    {24521, 112,
     "51055e30fd7bccae40882d11cc414b884e262d959b191fe26026b69462ec79c5ce9dd82781ad48a73eaaf4a3"
     "97410acb92c44c1db9dd851b82ed3039a05e06cd",
     "1bb37bb8b549046512e54b3581ae2722cebfa4fa296fd41b5ebfe8a7325caaa2bcc2dde2ea4479c0065c4914"
     "7905202c68b577576c207034f8c21968c1d5a859"},
    {24732, 122,
     "b609226c0ff845d1eab9e571777d412e9639dd165252bffabdb4210f7d6018eaaf6914fc28a32e9451939d5b"
     "03779d5a922556203ffc9e76547d1a7473b4a28e",
     "016ddbfb4fa709d7e79e6ad4462a24c7d1e079d3b39a782609283d5fc9f9c8ce3eb72bef98e1b9195d4c06c5"
     "c63da45a4d12573bb04b41ad18a0189c8d8d5398"},
    {25967, 126,
     "1de9549b815216e43a65b4360a93e2f0159cfe417447b40a0e0a642d524ab9754d5e2996c3e89a1c06b183b1"
     "5b052ce3a679f8109b411407c1cc0e261a0d96a8",
     "14f35cc441c3afe4bede54d0b11536709400f7adfa2fc173fcd2ed467d4e7176b6379a38dee6ba19dd22b2e4"
     "8ea2ee4ed1d5ce5dd0ed7a1c2b1653910897a15c"},
    {27202, 131,
     "902d0a3f9e805fcb824c10c66a50e9e13f438848d2c6d745eae3de9736464add068a0487246a1c937fcfdce3"
     "bb177981d474af4c3849bcd63099f15e241bc7ab",
     "e1a231114a9fc484ce04f169982bb909f6e42e3324daaa26a3d4d30bc56f7bdcb702f15c363df559429ad7a4"
     "a662f9c0a81332789519e88037ab8c326fc13508"},
    {28437, 136,
     "571c9f8e08a0dd0aa289d661c1e0f44f99a6402473fadd2ce63ae61336f9debf03be23099efe5026f3148b68"
     "8e740c5355a01d57594b7dcd94c842fa0278c5c6",
     "7448c510cc221f1fb7fef8edccdf8c5798c56960fcceec8ffdbfbac9abe47ce909fd63d00a09605e2d76d704"
     "00413a10bab6bfd7bc6cbbf256c43e8feb8d1e39"},
    {29672, 143,
     "e644d503ce4ed2d16baa0b78b3f02e020a43a46a3559833e7aec71d223faa904d15edebfdf283efbe920c557"
     "555595c5754e0d17757b623e499a029261fd7d70",
     "3295cd56af908ba5303223b00c7f4d3fa2d3c3c1b526c3c65a0968cc45b1ca7879aa5cb27adfdb473e334fc4"
     "11f307ddab661a12b961820eaf60bad22fa22782"},
    {29883, 148,
     "e7d9a120d87cc2cac275d41532cc2fb527053ecffa923ba794f76020bddc2fd1387e4a367fe23da8515f8d8f"
     "c6d8b064901790b812875e763a850a4fcd14daa2",
     "ec6867712fa6c2afa3653239ade9601079bdfbfa28389e640212664ce59c7eea1a0ba4f9d992564ef5d523dc"
     "85f2c2f56074f565e451bbb71bcff4fcbc8f611b"},
    {31118, 154,
     "ee95829f0510efd43d2022e70d0976d915656d50cbe03d391965db781dec1fc00f07f5f4c0fe1a6cbc810222"
     "c3029ffd84c1cbb1b49f7baef3ebd20910646edb",
     "c168413b762dfecc909050f561bc819337c41aa9bf48679badc3ecb5b8aa0263531cc4103e614d62cc2567af"
     "35f8b86ba77637f3d6c715bd48171da7fb1119f5"},
    {32353, 160,
     "412d498f2337fa2e12c64af87b0a0c4a0848320de129b5e5e09765dbd212eed8470b03a38d0227c23f226ace"
     "af24d5c81ea7c5faf4494d817530d6274213c63f",
     "6c3ed1748667b586e7a32f1a6cf72312c29e2ea88510675e790d8fd82f04f07a810c7cc1d3297a82e6b99c69"
     "7267e54b9c2980c655b27a6438c904820c35eec7"},
    {33588, 193,
     "43be42883d26a35c27742aa0ff5fc66f9cd07f2beaa69074882f20459943b87ef5d5e78ec6cc9fb4a0f7b880"
     "21a3a83e3bca50519ad43c06ab16af6675127f38",
     "a13229ab30fc4b0ff9fca1802c9d4b5fd7d94a37fb93e1a13147cfd8eeb719030c48200fd938dce8d11fa470"
     "9ac23aca836ee93844ce84b7b4ae1cf24d194714"},
    {3072, 5,
     "7325e6caf463c24564c969be50448f24c8d6bc6d45369547b59ad7972a5011cac5a73d258bb5a390a8df43f6"
     "a3f4afb65d0105e1efd76cbb0cc2025253901040",
     "06775d6b58f8447fb921a922cc6c4079d5cf86572a32530d2df9178ee073867a40a9e81202df74e5427c3a60"
     "496a4ccf8bb752609f485188222a16ef117ccf5a"},
    {5120, 13,
     "5c29b46657a7d68224eb924cf2c16149d8004fc0d4d9fe0b787f251034fbc34a5bb10375c351f435c6efec83"
     "67e1dfdbf76239a271429ff03691e5eb3c68222f",
     "3d4c479ba09e0354982df7783d1edc0ab10648e868a33b85d4319461eedd97c2e663dfb299e74b5c11dcf193"
     "9de46687fd68e0de943c49b5ff9ba67d9b5a0752"},
    {8192, 24,
     "4235c060e0310d164c4360b83b4757d6ec396cffad1e1368d807968d1877f9ccb551df33ebc155f21a6148a9"
     "82f1e7f2b60c0ffbdd1e51ba2bc04e01509a9342",
     "4ad2d1d179082e5f14b4669adecf41e8d5d11a23e540b3e819c5877422d11f43e23c9fa7855da34ffc10ac92"
     "17c71bc35b46b8be690454e9a81cfc68ca82e8b5"},
    {16384, 64,
     "cef786d1eff9b2ec5d141599e341872facdbb2849dd80371f31e5f83bea7bc37c82c444d09fa70cf0527b248"
     "d338ed6a327ac6fc9deb9f81d7705395b0cc5ad5",
     "8730d193687110ddd426f779bced3d93d402036e4e92ba369d28001bce8dbc07bd9ec305bb6d53fef8225501"
     "c71336b8bc2db2fbec13e546ed373a83c6dc359d"},
    {17408, 81,
     "fdd01cc5b48cced7ab2f77cb2430ebbe611c8eea831f5a8ad7fdcd1e0baea2d5541183ecae8b3405c7f76bd8"
     "41ec18a0e65d8773ebffcee661d894b9fde90417",
     "f713354d5230cdb552bcea98f57942f06555f425a0ff614c0aafe5c1eb8f3c1065842bf4774c360b96cc69ba"
     "9c55ec96686ae0a573ce04229288f43fa07d467e"},
};

// The long string: its digest, and the digests of its pieces in a row.
enum : size_t { CORPUS_LONG_BYTES = 33559432, CORPUS_LONG_STRIDE = 1021, CORPUS_LONG_PIECES = 3 };

static const char corpus_long_root[] =
    "43b9cf1f17210d273ffa5805d76a3e0345329b3e10063cb34a8f4b666ee59e02109d45266f8e5f001035959e"
    "08e15d343a9b70021656f5c9b866a8954b9a8551";
static const char corpus_long_pieces[] =
    "cfd03c13d49fe0f105990dee3885b92c79f861c7ae1ae7856caf759098463e91034a6fe74315c28facc3584e"
    "1701be508560cdba747fd2573bf71b978e96e7a1d3f9d68e87cb0c7c8ef3d23d80b63c01cba43ba9a37f7605"
    "f9c6511ad5d1d5ce525a7f9948a0fbe982c3a06b97dd7c51f2ed73a7b8c74975d6a0da2d617e36d5e7c56ed0"
    "ca90472deefc7445097bf40f8029212ebcd65f909c14c86487c1e3d72c02d47ba9e61f968494791b2c638415"
    "0983bc9836e81088bc28168312ecfb0d";

// Chunks of the long string: the number of each, how many digests stand
// beside its way, and SHAKE256 of them in a row.
struct corpus_shown {
    size_t index;
    size_t beside;
    const char *way;
};

static const struct corpus_shown corpus_long_shown[] = {
    {0, 16,
     "177609bb0ef53aa6f4716d12dbbec641dcfad1aff95adc64b7a2c8a51af08ca2d0faac19e46f9bb0024901e0"
     "0dc07dc67558cece9b945b6a4c75b52a7b35c4db"},
    {1, 16,
     "3f642481228b80125ded74a04c60c618cbb2c33c95768e3f3ea77a86387f4d1d3e4546d67e38a74cfa154c7a"
     "5cd16cf8b4f53bd1a2bce8e6250ab2f8a37d291c"},
    {1021, 16,
     "21a801f31f592ac36c6e7d02cf319a4ef7e4bd5d2400ecf32ec59ad182d904ebd927000d9a8e8c7cdbd889de"
     "6f8220c311418c05383408b27961d3034286d834"},
    {16383, 16,
     "5ce813d4ee10d242a402dbe0f8fc4e7bede17d4f284d5a25fd3c4807b15782f11ef686be0574c27deb1729cf"
     "691b75c723f01aeb156fc878e2333d06e9ef41c6"},
    {16384, 16,
     "d236701968f85bdfa683c48462c4bd57c8bda5f0e006edeca30fba459464b845e6902fdba5551214face87f0"
     "442ae0af5432872dd4aeb6e695dfc92cfe3dceb6"},
    {20420, 16,
     "bc9b955de9bd1ced05dee3f4bba6ceef57119ab7c48234e8e1d9844693e5a757d45305b74db309c981085b6b"
     "e99e4abaf8d35705ed14032ee111e66a65ae4024"},
    {32767, 16,
     "f1f95e22017893056dfc5c374a965020f17d3f57272743e9a38f15fa63a0c9642ea83aa116046d73f3b71eb1"
     "9427fd224131bae30bd7009a9026190913b32e80"},
    {32768, 4,
     "fe0b211a75cd3e35abe8434ec07a9839d0cab9327b37774710d269636af397670ae34ac8ee12aaef8d319457"
     "9f4175db1f4217ebc10bff3acc948f4defdcd94a"},
    {32771, 4,
     "725c3ace98255f0e698d3e9fd0a766e7b52624fe6c033585fb3169d6a480f1fb3a7e23be801fb90da06fbb3d"
     "cc1b1afb73a8ce3cdac8b98dd81056e1998cae57"},
    {32772, 2,
     "56398e439804bef4755293ee810f8cf735e6876106b24e8bda9e0258ad81418eec38634f1f9aaa8da81ae09b"
     "b0cfd4477cdcc7679b5329cac065c5eabee565ca"},
};

// The string of the cases, in which every chunk carries its number, and
// its digest. The string is followed by one more byte of the pattern.
enum : size_t { CORPUS_CASED_BYTES = 4396, CORPUS_CASED_STRIDE = 1, CORPUS_CASED_CHUNKS = 5 };

static const char corpus_cased_root[] =
    "455c4fe73ffcc5966591e8ba771647e6d86b3ff4e6da55cca30aef43c124a750b323637343acc72aa970955f"
    "d5a4921fb39d200025c5becd7021c68959cc2726";

// The digests beside the way of each of its chunks, the lowest first.
struct corpus_way {
    size_t count;
    const char *way;
};

static const struct corpus_way corpus_cased_ways[] = {
    {3,
     "be9bbc253a23ac5406a039b1375f81a8bc87052fafc8403d42bdee45fcfc40345d77b25a1af948b830fb82a8"
     "28f4385ca7a2430c27bae91bea27cc7d67f27e9595c1a774c9b2fecac80187ccf4e86558d56c749e360b39de"
     "88551d7fdb481dae03c57b3126671db162639c0d1b24281bf9609df6bcd3322ea16ab8f6517c0e0e77c3e818"
     "9a924e81c85a08c3b36f720515f79a507e90903b22f1c858cf551605f50a8ed16791566c897650e324cdc82c"
     "628260b498235774e567c22b4eac2cab"},
    {3,
     "98d0fc3c0c4bb56ec542ee54238c1fe31a811dd19159db90c8326e8be429be277d5f0769fd8b609ea137e112"
     "cda1960dfa5e0178c5b67e4708c6eb5ff5b718e995c1a774c9b2fecac80187ccf4e86558d56c749e360b39de"
     "88551d7fdb481dae03c57b3126671db162639c0d1b24281bf9609df6bcd3322ea16ab8f6517c0e0e77c3e818"
     "9a924e81c85a08c3b36f720515f79a507e90903b22f1c858cf551605f50a8ed16791566c897650e324cdc82c"
     "628260b498235774e567c22b4eac2cab"},
    {3,
     "9b4b3f11ec62d23b17288050d0b6c11e9b4daafe169ee28c0047f96c68e150ceaa891805b8193bd1fa058390"
     "ebd6699c557f14c76742c016a882dc06cf3130edd8f87db9c5b569fd280a07f94b052930130a62137f19fb4b"
     "b275c16770267d3cb7ce4a4b5547835304c72ee445be7f6f4a7f027066a40d87ba393a60a3d6810177c3e818"
     "9a924e81c85a08c3b36f720515f79a507e90903b22f1c858cf551605f50a8ed16791566c897650e324cdc82c"
     "628260b498235774e567c22b4eac2cab"},
    {3,
     "48f72624041c6d74171f29095a40e975ba1c9a7c696df32b51e86e26f92173f32840e970ba5293d5cf1a0cda"
     "4370ec47b466e7bc3520f10fa361e67e63320181d8f87db9c5b569fd280a07f94b052930130a62137f19fb4b"
     "b275c16770267d3cb7ce4a4b5547835304c72ee445be7f6f4a7f027066a40d87ba393a60a3d6810177c3e818"
     "9a924e81c85a08c3b36f720515f79a507e90903b22f1c858cf551605f50a8ed16791566c897650e324cdc82c"
     "628260b498235774e567c22b4eac2cab"},
    {1,
     "71e01bb44855f8d8689d21f15b1289bc5caadd644fcdeaf1d20493433af75e89a795c82d528ee92a70965bf2"
     "0049f813afc88dce20ec30df126feab6dbf0a63a"},
};

// What is shown of the string, and whether that is a chunk of a part with
// the digest above: the bytes that the part is said to have, the number
// that the chunk is said to have, where the chunk begins in the string
// and how long it is, the bit of it that is changed, counted from the
// lowest bit of its first byte, or -1 where none is, and how the digests
// that are shown differ from those beside the way of the chunk that
// begins there.
enum {
    // Not at all.
    CORPUS_CASE_SAME,
    // The digest `at` is changed in the lowest bit of its first byte.
    CORPUS_CASE_CHANGED,
    // The last is left out, or the first.
    CORPUS_CASE_SHORT_LAST,
    CORPUS_CASE_SHORT_FIRST,
    // The digest of the string follows them, or the last once more.
    CORPUS_CASE_WITH_ROOT,
    CORPUS_CASE_WITH_LAST,
    // The first two stand the other way round.
    CORPUS_CASE_TURNED,
};

struct corpus_case {
    uint64_t bytes;
    uint64_t index;
    size_t from;
    size_t len;
    int flipped;
    int change;
    size_t at;
    bool proved;
};

static const struct corpus_case corpus_cases[] = {
    {UINT64_C(4396), UINT64_C(0), 0, 1024, -1, 0, 0, true},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, 0, 0, 0, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, 8191, 0, 0, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1023, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1025, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, -1, 1, 0, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, -1, 1, 1, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, -1, 1, 2, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, -1, 2, 0, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, -1, 3, 0, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, -1, 4, 0, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, -1, 5, 0, false},
    {UINT64_C(4396), UINT64_C(0), 0, 1024, -1, 6, 0, false},
    {UINT64_C(4396), UINT64_C(1), 0, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(2), 0, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(3), 0, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(4), 0, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(5), 0, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(6), 0, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(9223372036854775808), 0, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(18446744073709551615), 0, 1024, -1, 0, 0, false},
    {UINT64_C(0), UINT64_C(0), 0, 1024, -1, 0, 0, false},
    {UINT64_C(1), UINT64_C(0), 0, 1024, -1, 0, 0, false},
    {UINT64_C(1024), UINT64_C(0), 0, 1024, -1, 0, 0, false},
    {UINT64_C(1023), UINT64_C(0), 0, 1024, -1, 0, 0, false},
    {UINT64_C(1025), UINT64_C(0), 0, 1024, -1, 0, 0, false},
    {UINT64_C(4395), UINT64_C(0), 0, 1024, -1, 0, 0, true},
    {UINT64_C(4397), UINT64_C(0), 0, 1024, -1, 0, 0, true},
    {UINT64_C(5120), UINT64_C(0), 0, 1024, -1, 0, 0, true},
    {UINT64_C(5121), UINT64_C(0), 0, 1024, -1, 0, 0, true},
    {UINT64_C(6144), UINT64_C(0), 0, 1024, -1, 0, 0, true},
    {UINT64_C(8193), UINT64_C(0), 0, 1024, -1, 0, 0, false},
    {UINT64_C(8192), UINT64_C(0), 0, 1024, -1, 0, 0, true},
    {UINT64_C(18446744073709551615), UINT64_C(0), 0, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, -1, 0, 0, true},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, 0, 0, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, 8191, 0, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1023, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1025, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, -1, 1, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, -1, 1, 1, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, -1, 1, 2, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, -1, 2, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, -1, 3, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, -1, 4, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, -1, 5, 0, false},
    {UINT64_C(4396), UINT64_C(1), 1024, 1024, -1, 6, 0, false},
    {UINT64_C(4396), UINT64_C(0), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(2), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(3), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(4), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(5), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(6), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(9223372036854775808), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(18446744073709551615), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(0), UINT64_C(1), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(1), UINT64_C(1), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(1024), UINT64_C(1), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(1025), UINT64_C(1), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(2047), UINT64_C(1), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(2049), UINT64_C(1), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(2048), UINT64_C(1), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(4395), UINT64_C(1), 1024, 1024, -1, 0, 0, true},
    {UINT64_C(4397), UINT64_C(1), 1024, 1024, -1, 0, 0, true},
    {UINT64_C(5120), UINT64_C(1), 1024, 1024, -1, 0, 0, true},
    {UINT64_C(5121), UINT64_C(1), 1024, 1024, -1, 0, 0, true},
    {UINT64_C(6144), UINT64_C(1), 1024, 1024, -1, 0, 0, true},
    {UINT64_C(8193), UINT64_C(1), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(8192), UINT64_C(1), 1024, 1024, -1, 0, 0, true},
    {UINT64_C(18446744073709551615), UINT64_C(1), 1024, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, -1, 0, 0, true},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, 0, 0, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, 8191, 0, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1023, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1025, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, -1, 1, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, -1, 1, 1, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, -1, 1, 2, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, -1, 2, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, -1, 3, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, -1, 4, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, -1, 5, 0, false},
    {UINT64_C(4396), UINT64_C(2), 2048, 1024, -1, 6, 0, false},
    {UINT64_C(4396), UINT64_C(0), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(1), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(3), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(4), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(5), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(6), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(9223372036854775808), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(18446744073709551615), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(0), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(1), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(1024), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(2048), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(2049), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(3071), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(3073), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(3072), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(4395), UINT64_C(2), 2048, 1024, -1, 0, 0, true},
    {UINT64_C(4397), UINT64_C(2), 2048, 1024, -1, 0, 0, true},
    {UINT64_C(5120), UINT64_C(2), 2048, 1024, -1, 0, 0, true},
    {UINT64_C(5121), UINT64_C(2), 2048, 1024, -1, 0, 0, true},
    {UINT64_C(6144), UINT64_C(2), 2048, 1024, -1, 0, 0, true},
    {UINT64_C(8193), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(8192), UINT64_C(2), 2048, 1024, -1, 0, 0, true},
    {UINT64_C(18446744073709551615), UINT64_C(2), 2048, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, -1, 0, 0, true},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, 0, 0, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, 8191, 0, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1023, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1025, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, -1, 1, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, -1, 1, 1, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, -1, 1, 2, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, -1, 2, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, -1, 3, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, -1, 4, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, -1, 5, 0, false},
    {UINT64_C(4396), UINT64_C(3), 3072, 1024, -1, 6, 0, false},
    {UINT64_C(4396), UINT64_C(0), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(1), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(2), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(4), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(5), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(6), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(9223372036854775808), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(18446744073709551615), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(0), UINT64_C(3), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(1), UINT64_C(3), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(1024), UINT64_C(3), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(3072), UINT64_C(3), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(3073), UINT64_C(3), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4095), UINT64_C(3), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4097), UINT64_C(3), 3072, 1024, -1, 0, 0, true},
    {UINT64_C(4096), UINT64_C(3), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4395), UINT64_C(3), 3072, 1024, -1, 0, 0, true},
    {UINT64_C(4397), UINT64_C(3), 3072, 1024, -1, 0, 0, true},
    {UINT64_C(5120), UINT64_C(3), 3072, 1024, -1, 0, 0, true},
    {UINT64_C(5121), UINT64_C(3), 3072, 1024, -1, 0, 0, true},
    {UINT64_C(6144), UINT64_C(3), 3072, 1024, -1, 0, 0, true},
    {UINT64_C(8193), UINT64_C(3), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(8192), UINT64_C(3), 3072, 1024, -1, 0, 0, true},
    {UINT64_C(18446744073709551615), UINT64_C(3), 3072, 1024, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(4), 4096, 300, -1, 0, 0, true},
    {UINT64_C(4396), UINT64_C(4), 4096, 300, 0, 0, 0, false},
    {UINT64_C(4396), UINT64_C(4), 4096, 300, 2399, 0, 0, false},
    {UINT64_C(4396), UINT64_C(4), 4096, 299, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(4), 4096, 301, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(4), 4096, 300, -1, 1, 0, false},
    {UINT64_C(4396), UINT64_C(4), 4096, 300, -1, 2, 0, false},
    {UINT64_C(4396), UINT64_C(4), 4096, 300, -1, 3, 0, false},
    {UINT64_C(4396), UINT64_C(4), 4096, 300, -1, 4, 0, false},
    {UINT64_C(4396), UINT64_C(4), 4096, 300, -1, 5, 0, false},
    {UINT64_C(4396), UINT64_C(0), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(1), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(2), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(3), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(5), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(6), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(9223372036854775808), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4396), UINT64_C(18446744073709551615), 4096, 300, -1, 0, 0, false},
    {UINT64_C(0), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(1), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(1024), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4096), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4097), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4395), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(4397), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(5120), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(5121), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(6144), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(8193), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(8192), UINT64_C(4), 4096, 300, -1, 0, 0, false},
    {UINT64_C(18446744073709551615), UINT64_C(4), 4096, 300, -1, 0, 0, false},
};

// Chunks of parts that nobody has. The chunk is the first `len` bytes of
// the pattern. Beside its way stand `count` digests, and they are drawn:
// digest n is SHAKE256 of "ResonanceNet corpus test way" and the byte n.
// `root` is what the chunk comes to with them. What is shown differs from
// them as `change` says, and `proved` is the answer.
enum {
    // Not at all.
    CORPUS_FAR_AS_DRAWN,
    // The last is left out.
    CORPUS_FAR_FEWER,
    // One more follows them: SHAKE256 of "ResonanceNet corpus test more" and
    // the byte 0.
    CORPUS_FAR_MORE,
    // The digest `at` is another: SHAKE256 of "ResonanceNet corpus test
    // other" and the byte `at`.
    CORPUS_FAR_OTHER,
};

struct corpus_far {
    uint64_t bytes;
    uint64_t index;
    size_t len;
    size_t count;
    int change;
    size_t at;
    const char *root;
    bool proved;
};

static const struct corpus_far corpus_far[] = {
    {UINT64_C(8000000000000), UINT64_C(0), 1024, 33, 0, 0,
     "bd2e934a869682359a37e32a906cb29221f4d3815aa0a44f89d635f41e54bffc52dbf82e3b46c27a623dc92e"
     "e8b2bf1943a181b8230a5284acbb49e49032b1bc", true},
    {UINT64_C(8000000000000), UINT64_C(0), 1024, 33, 1, 0,
     "bd2e934a869682359a37e32a906cb29221f4d3815aa0a44f89d635f41e54bffc52dbf82e3b46c27a623dc92e"
     "e8b2bf1943a181b8230a5284acbb49e49032b1bc", false},
    {UINT64_C(8000000000000), UINT64_C(0), 1024, 33, 2, 0,
     "bd2e934a869682359a37e32a906cb29221f4d3815aa0a44f89d635f41e54bffc52dbf82e3b46c27a623dc92e"
     "e8b2bf1943a181b8230a5284acbb49e49032b1bc", false},
    {UINT64_C(8000000000000), UINT64_C(0), 1024, 33, 3, 0,
     "bd2e934a869682359a37e32a906cb29221f4d3815aa0a44f89d635f41e54bffc52dbf82e3b46c27a623dc92e"
     "e8b2bf1943a181b8230a5284acbb49e49032b1bc", false},
    {UINT64_C(8000000000000), UINT64_C(0), 1024, 33, 3, 16,
     "bd2e934a869682359a37e32a906cb29221f4d3815aa0a44f89d635f41e54bffc52dbf82e3b46c27a623dc92e"
     "e8b2bf1943a181b8230a5284acbb49e49032b1bc", false},
    {UINT64_C(8000000000000), UINT64_C(0), 1024, 33, 3, 32,
     "bd2e934a869682359a37e32a906cb29221f4d3815aa0a44f89d635f41e54bffc52dbf82e3b46c27a623dc92e"
     "e8b2bf1943a181b8230a5284acbb49e49032b1bc", false},
    {UINT64_C(8000000000000), UINT64_C(5000000001), 1024, 33, 0, 0,
     "400f55e7741429dc37595feb8ee9c9b288afb3645badeb43d3bb44fad80607dc1bec7fb9ecaea8f5b8c79232"
     "deef221c87d0b1f1ebd58f6c322303f53cdb5bc6", true},
    {UINT64_C(8000000000000), UINT64_C(5000000001), 1024, 33, 1, 0,
     "400f55e7741429dc37595feb8ee9c9b288afb3645badeb43d3bb44fad80607dc1bec7fb9ecaea8f5b8c79232"
     "deef221c87d0b1f1ebd58f6c322303f53cdb5bc6", false},
    {UINT64_C(8000000000000), UINT64_C(5000000001), 1024, 33, 2, 0,
     "400f55e7741429dc37595feb8ee9c9b288afb3645badeb43d3bb44fad80607dc1bec7fb9ecaea8f5b8c79232"
     "deef221c87d0b1f1ebd58f6c322303f53cdb5bc6", false},
    {UINT64_C(8000000000000), UINT64_C(5000000001), 1024, 33, 3, 0,
     "400f55e7741429dc37595feb8ee9c9b288afb3645badeb43d3bb44fad80607dc1bec7fb9ecaea8f5b8c79232"
     "deef221c87d0b1f1ebd58f6c322303f53cdb5bc6", false},
    {UINT64_C(8000000000000), UINT64_C(5000000001), 1024, 33, 3, 16,
     "400f55e7741429dc37595feb8ee9c9b288afb3645badeb43d3bb44fad80607dc1bec7fb9ecaea8f5b8c79232"
     "deef221c87d0b1f1ebd58f6c322303f53cdb5bc6", false},
    {UINT64_C(8000000000000), UINT64_C(5000000001), 1024, 33, 3, 32,
     "400f55e7741429dc37595feb8ee9c9b288afb3645badeb43d3bb44fad80607dc1bec7fb9ecaea8f5b8c79232"
     "deef221c87d0b1f1ebd58f6c322303f53cdb5bc6", false},
    {UINT64_C(8000000000000), UINT64_C(7812499999), 1024, 17, 0, 0,
     "2d6abe11ced00f602a8845d9063edaa1f55a6de7b10430c6cc6c4ccafe49b9f463381de9e543e41cd67cb3d2"
     "de2a30a4f3d0c7044c4f1510a4b6d2ef3f2591ae", true},
    {UINT64_C(8000000000000), UINT64_C(7812499999), 1024, 17, 1, 0,
     "2d6abe11ced00f602a8845d9063edaa1f55a6de7b10430c6cc6c4ccafe49b9f463381de9e543e41cd67cb3d2"
     "de2a30a4f3d0c7044c4f1510a4b6d2ef3f2591ae", false},
    {UINT64_C(8000000000000), UINT64_C(7812499999), 1024, 17, 2, 0,
     "2d6abe11ced00f602a8845d9063edaa1f55a6de7b10430c6cc6c4ccafe49b9f463381de9e543e41cd67cb3d2"
     "de2a30a4f3d0c7044c4f1510a4b6d2ef3f2591ae", false},
    {UINT64_C(8000000000000), UINT64_C(7812499999), 1024, 17, 3, 0,
     "2d6abe11ced00f602a8845d9063edaa1f55a6de7b10430c6cc6c4ccafe49b9f463381de9e543e41cd67cb3d2"
     "de2a30a4f3d0c7044c4f1510a4b6d2ef3f2591ae", false},
    {UINT64_C(8000000000000), UINT64_C(7812499999), 1024, 17, 3, 8,
     "2d6abe11ced00f602a8845d9063edaa1f55a6de7b10430c6cc6c4ccafe49b9f463381de9e543e41cd67cb3d2"
     "de2a30a4f3d0c7044c4f1510a4b6d2ef3f2591ae", false},
    {UINT64_C(8000000000000), UINT64_C(7812499999), 1024, 17, 3, 16,
     "2d6abe11ced00f602a8845d9063edaa1f55a6de7b10430c6cc6c4ccafe49b9f463381de9e543e41cd67cb3d2"
     "de2a30a4f3d0c7044c4f1510a4b6d2ef3f2591ae", false},
    {UINT64_C(18446744073709551615), UINT64_C(0), 1024, 54, 0, 0,
     "b0b0f649bf1ef2d953812918c1975c0c05563021224aaffddedd8aff1289a24662af949b1608295bbddd0b1a"
     "922825282ec22c9cea8084297a1c190e33d56ec7", true},
    {UINT64_C(18446744073709551615), UINT64_C(0), 1024, 54, 1, 0,
     "b0b0f649bf1ef2d953812918c1975c0c05563021224aaffddedd8aff1289a24662af949b1608295bbddd0b1a"
     "922825282ec22c9cea8084297a1c190e33d56ec7", false},
    {UINT64_C(18446744073709551615), UINT64_C(0), 1024, 54, 2, 0,
     "b0b0f649bf1ef2d953812918c1975c0c05563021224aaffddedd8aff1289a24662af949b1608295bbddd0b1a"
     "922825282ec22c9cea8084297a1c190e33d56ec7", false},
    {UINT64_C(18446744073709551615), UINT64_C(0), 1024, 54, 3, 0,
     "b0b0f649bf1ef2d953812918c1975c0c05563021224aaffddedd8aff1289a24662af949b1608295bbddd0b1a"
     "922825282ec22c9cea8084297a1c190e33d56ec7", false},
    {UINT64_C(18446744073709551615), UINT64_C(0), 1024, 54, 3, 27,
     "b0b0f649bf1ef2d953812918c1975c0c05563021224aaffddedd8aff1289a24662af949b1608295bbddd0b1a"
     "922825282ec22c9cea8084297a1c190e33d56ec7", false},
    {UINT64_C(18446744073709551615), UINT64_C(0), 1024, 54, 3, 53,
     "b0b0f649bf1ef2d953812918c1975c0c05563021224aaffddedd8aff1289a24662af949b1608295bbddd0b1a"
     "922825282ec22c9cea8084297a1c190e33d56ec7", false},
    {UINT64_C(18446744073709551615), UINT64_C(18014398509481983), 1023, 54, 0, 0,
     "b0fbf9b3d2c960d2f97f71a35cfdcb7de5abdda0db79b12b1059566efa0c0a2a3625143314163958a130ea8d"
     "0f15e7c1343023aeb9655123fcefe52b0bf78dc3", true},
    {UINT64_C(18446744073709551615), UINT64_C(18014398509481983), 1023, 54, 1, 0,
     "b0fbf9b3d2c960d2f97f71a35cfdcb7de5abdda0db79b12b1059566efa0c0a2a3625143314163958a130ea8d"
     "0f15e7c1343023aeb9655123fcefe52b0bf78dc3", false},
    {UINT64_C(18446744073709551615), UINT64_C(18014398509481983), 1023, 54, 2, 0,
     "b0fbf9b3d2c960d2f97f71a35cfdcb7de5abdda0db79b12b1059566efa0c0a2a3625143314163958a130ea8d"
     "0f15e7c1343023aeb9655123fcefe52b0bf78dc3", false},
    {UINT64_C(18446744073709551615), UINT64_C(18014398509481983), 1023, 54, 3, 0,
     "b0fbf9b3d2c960d2f97f71a35cfdcb7de5abdda0db79b12b1059566efa0c0a2a3625143314163958a130ea8d"
     "0f15e7c1343023aeb9655123fcefe52b0bf78dc3", false},
    {UINT64_C(18446744073709551615), UINT64_C(18014398509481983), 1023, 54, 3, 27,
     "b0fbf9b3d2c960d2f97f71a35cfdcb7de5abdda0db79b12b1059566efa0c0a2a3625143314163958a130ea8d"
     "0f15e7c1343023aeb9655123fcefe52b0bf78dc3", false},
    {UINT64_C(18446744073709551615), UINT64_C(18014398509481983), 1023, 54, 3, 53,
     "b0fbf9b3d2c960d2f97f71a35cfdcb7de5abdda0db79b12b1059566efa0c0a2a3625143314163958a130ea8d"
     "0f15e7c1343023aeb9655123fcefe52b0bf78dc3", false},
    {UINT64_C(18446744073709551615), UINT64_C(12009599006321322), 1024, 54, 0, 0,
     "4d0d150b037f24b6855d0aea0d7217160f6de35b0413f4893d92bf82ad4687a5f21241b6341abb0c39bf975f"
     "a19916fd4537aad202fd1938a1e7e33809738a5a", true},
    {UINT64_C(18446744073709551615), UINT64_C(12009599006321322), 1024, 54, 1, 0,
     "4d0d150b037f24b6855d0aea0d7217160f6de35b0413f4893d92bf82ad4687a5f21241b6341abb0c39bf975f"
     "a19916fd4537aad202fd1938a1e7e33809738a5a", false},
    {UINT64_C(18446744073709551615), UINT64_C(12009599006321322), 1024, 54, 2, 0,
     "4d0d150b037f24b6855d0aea0d7217160f6de35b0413f4893d92bf82ad4687a5f21241b6341abb0c39bf975f"
     "a19916fd4537aad202fd1938a1e7e33809738a5a", false},
    {UINT64_C(18446744073709551615), UINT64_C(12009599006321322), 1024, 54, 3, 0,
     "4d0d150b037f24b6855d0aea0d7217160f6de35b0413f4893d92bf82ad4687a5f21241b6341abb0c39bf975f"
     "a19916fd4537aad202fd1938a1e7e33809738a5a", false},
    {UINT64_C(18446744073709551615), UINT64_C(12009599006321322), 1024, 54, 3, 27,
     "4d0d150b037f24b6855d0aea0d7217160f6de35b0413f4893d92bf82ad4687a5f21241b6341abb0c39bf975f"
     "a19916fd4537aad202fd1938a1e7e33809738a5a", false},
    {UINT64_C(18446744073709551615), UINT64_C(12009599006321322), 1024, 54, 3, 53,
     "4d0d150b037f24b6855d0aea0d7217160f6de35b0413f4893d92bf82ad4687a5f21241b6341abb0c39bf975f"
     "a19916fd4537aad202fd1938a1e7e33809738a5a", false},
    {UINT64_C(18446744073709551615), UINT64_C(9007199254740992), 1024, 54, 0, 0,
     "7ca5e5eef1c29d85cedeac40efe86a74f15998dd9006278467ed9f227d099f21443acd37233a75eccec18f27"
     "d1f71ccca5a77ac6c21cf0cab7eac1316faae30a", true},
    {UINT64_C(18446744073709551615), UINT64_C(9007199254740992), 1024, 54, 1, 0,
     "7ca5e5eef1c29d85cedeac40efe86a74f15998dd9006278467ed9f227d099f21443acd37233a75eccec18f27"
     "d1f71ccca5a77ac6c21cf0cab7eac1316faae30a", false},
    {UINT64_C(18446744073709551615), UINT64_C(9007199254740992), 1024, 54, 2, 0,
     "7ca5e5eef1c29d85cedeac40efe86a74f15998dd9006278467ed9f227d099f21443acd37233a75eccec18f27"
     "d1f71ccca5a77ac6c21cf0cab7eac1316faae30a", false},
    {UINT64_C(18446744073709551615), UINT64_C(9007199254740992), 1024, 54, 3, 0,
     "7ca5e5eef1c29d85cedeac40efe86a74f15998dd9006278467ed9f227d099f21443acd37233a75eccec18f27"
     "d1f71ccca5a77ac6c21cf0cab7eac1316faae30a", false},
    {UINT64_C(18446744073709551615), UINT64_C(9007199254740992), 1024, 54, 3, 27,
     "7ca5e5eef1c29d85cedeac40efe86a74f15998dd9006278467ed9f227d099f21443acd37233a75eccec18f27"
     "d1f71ccca5a77ac6c21cf0cab7eac1316faae30a", false},
    {UINT64_C(18446744073709551615), UINT64_C(9007199254740992), 1024, 54, 3, 53,
     "7ca5e5eef1c29d85cedeac40efe86a74f15998dd9006278467ed9f227d099f21443acd37233a75eccec18f27"
     "d1f71ccca5a77ac6c21cf0cab7eac1316faae30a", false},
    {UINT64_C(8796093022208), UINT64_C(8589934591), 1024, 33, 0, 0,
     "6b02f37d97fb624c32f72dd9b807d452402c377880d7c25e7fe190aa610594c5e56f265747445abed69b5d12"
     "d2687cb010edb6a3e841e7bbb00879e99ad546e4", true},
    {UINT64_C(8796093022208), UINT64_C(8589934591), 1024, 33, 1, 0,
     "6b02f37d97fb624c32f72dd9b807d452402c377880d7c25e7fe190aa610594c5e56f265747445abed69b5d12"
     "d2687cb010edb6a3e841e7bbb00879e99ad546e4", false},
    {UINT64_C(8796093022208), UINT64_C(8589934591), 1024, 33, 2, 0,
     "6b02f37d97fb624c32f72dd9b807d452402c377880d7c25e7fe190aa610594c5e56f265747445abed69b5d12"
     "d2687cb010edb6a3e841e7bbb00879e99ad546e4", false},
    {UINT64_C(8796093022208), UINT64_C(8589934591), 1024, 33, 3, 0,
     "6b02f37d97fb624c32f72dd9b807d452402c377880d7c25e7fe190aa610594c5e56f265747445abed69b5d12"
     "d2687cb010edb6a3e841e7bbb00879e99ad546e4", false},
    {UINT64_C(8796093022208), UINT64_C(8589934591), 1024, 33, 3, 16,
     "6b02f37d97fb624c32f72dd9b807d452402c377880d7c25e7fe190aa610594c5e56f265747445abed69b5d12"
     "d2687cb010edb6a3e841e7bbb00879e99ad546e4", false},
    {UINT64_C(8796093022208), UINT64_C(8589934591), 1024, 33, 3, 32,
     "6b02f37d97fb624c32f72dd9b807d452402c377880d7c25e7fe190aa610594c5e56f265747445abed69b5d12"
     "d2687cb010edb6a3e841e7bbb00879e99ad546e4", false},
    {UINT64_C(8796093022209), UINT64_C(8589934592), 1, 1, 0, 0,
     "e557d96faa20d53725c0a54039638e639f5863377ff36901c31af37e05c8c20c8c75c02c320a15d29b78a4bf"
     "ff0c927cb035b3e669b1aa60ff608f136f12fe7f", true},
    {UINT64_C(8796093022209), UINT64_C(8589934592), 1, 1, 1, 0,
     "e557d96faa20d53725c0a54039638e639f5863377ff36901c31af37e05c8c20c8c75c02c320a15d29b78a4bf"
     "ff0c927cb035b3e669b1aa60ff608f136f12fe7f", false},
    {UINT64_C(8796093022209), UINT64_C(8589934592), 1, 1, 2, 0,
     "e557d96faa20d53725c0a54039638e639f5863377ff36901c31af37e05c8c20c8c75c02c320a15d29b78a4bf"
     "ff0c927cb035b3e669b1aa60ff608f136f12fe7f", false},
    {UINT64_C(8796093022209), UINT64_C(8589934592), 1, 1, 3, 0,
     "e557d96faa20d53725c0a54039638e639f5863377ff36901c31af37e05c8c20c8c75c02c320a15d29b78a4bf"
     "ff0c927cb035b3e669b1aa60ff608f136f12fe7f", false},
    {UINT64_C(8796093022209), UINT64_C(8589934591), 1024, 34, 0, 0,
     "d0d801da401715af6e5e817c1cdb4a2639fe5492d4c075c768a6168ebaf87c49f6607278b7e1280c8ac62e1f"
     "af89644e3caca75910e38a2b2c9448f02ce4c24d", true},
    {UINT64_C(8796093022209), UINT64_C(8589934591), 1024, 34, 1, 0,
     "d0d801da401715af6e5e817c1cdb4a2639fe5492d4c075c768a6168ebaf87c49f6607278b7e1280c8ac62e1f"
     "af89644e3caca75910e38a2b2c9448f02ce4c24d", false},
    {UINT64_C(8796093022209), UINT64_C(8589934591), 1024, 34, 2, 0,
     "d0d801da401715af6e5e817c1cdb4a2639fe5492d4c075c768a6168ebaf87c49f6607278b7e1280c8ac62e1f"
     "af89644e3caca75910e38a2b2c9448f02ce4c24d", false},
    {UINT64_C(8796093022209), UINT64_C(8589934591), 1024, 34, 3, 0,
     "d0d801da401715af6e5e817c1cdb4a2639fe5492d4c075c768a6168ebaf87c49f6607278b7e1280c8ac62e1f"
     "af89644e3caca75910e38a2b2c9448f02ce4c24d", false},
    {UINT64_C(8796093022209), UINT64_C(8589934591), 1024, 34, 3, 17,
     "d0d801da401715af6e5e817c1cdb4a2639fe5492d4c075c768a6168ebaf87c49f6607278b7e1280c8ac62e1f"
     "af89644e3caca75910e38a2b2c9448f02ce4c24d", false},
    {UINT64_C(8796093022209), UINT64_C(8589934591), 1024, 34, 3, 33,
     "d0d801da401715af6e5e817c1cdb4a2639fe5492d4c075c768a6168ebaf87c49f6607278b7e1280c8ac62e1f"
     "af89644e3caca75910e38a2b2c9448f02ce4c24d", false},
    {UINT64_C(1024), UINT64_C(1), 0, 0, 0, 0,
     "acf02bd7ef7dc46f2478df128581b530261bdb1026f74cbc12008d4ddfa405f1db40cd26e9fa9d481ca1c0cd"
     "d277d8ab3cff5303c268df55f07c47e136345109", false},
    {UINT64_C(2048), UINT64_C(2), 0, 1, 0, 0,
     "b10f86636146bcf64f2d10437ea89b1be5d8ddc5d8512da2624bc8e54d5914e4b8581f713b5a9358c99d040e"
     "2f1147faad01784d146743701f734fd69e6c6082", false},
    {UINT64_C(4096), UINT64_C(4), 0, 2, 0, 0,
     "844c6d664650a7525c3160e1cac36d4d92122c306ff31d9a66d913320453fb69ab2ee9356ea9baa1fba0af02"
     "ef82e21a9131687cba665e2acb8fe5cf1974b423", false},
    {UINT64_C(5120), UINT64_C(5), 0, 2, 0, 0,
     "e3a87980a6d64c89db38d7607491d596a51a1de76f7553e2b46bec95e4d6ed82e7032bf701f428d24e0456e1"
     "fb3af8b778755240709f1d0c4cdabe9618d0d84a", false},
    {UINT64_C(8796093022208), UINT64_C(8589934592), 0, 33, 0, 0,
     "b2ac8360fb91bd5280d9d9ca228db600b9e02649c15b3e1e5c15b2e2938cd548dd6eb173ef9f360a5982a69b"
     "63942272af2408e3d1ed908b85fd6b42ed5cfcf2", false},
};

#endif
