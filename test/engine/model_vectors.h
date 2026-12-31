// Copyright (c) 2026 Kristian Pilatovich
// Distributed under the MIT software license, see the accompanying
// file LICENSE or https://opensource.org/license/mit.

// Known answers for the tests of the model, written by model_vectors.py:
// do not edit. The model there follows the words of model.h with the
// models of nvfp4 and of float32.

#ifndef TEST_MODEL_VECTORS_H
#define TEST_MODEL_VECTORS_H

#include <stddef.h>
#include <stdint.h>

// A model and its tokens are drawn from SHAKE256. The floats of a term of
// a matrix are the stream over "ResonanceNet model test floats" and four
// bytes: the number of the case, the kind of the matrix as model.h counts
// it, the number of the block, which is zero for the two matrices outside
// the blocks, and the term. Two bytes give a float, the lowest first: the
// number that they are less 32768, times 2^(power - 15), where the power
// of a first term is by its kind 0 for the embedding, -3 for the read and
// the second matrix and -2 for the others, and that of a second term is 4
// less. The embedding is quantized by nvfp4_quantize() and every other
// matrix by nvfp4_quantize_transposable(). The tokens are the stream over
// "ResonanceNet model test tokens" and the number of the case, two bytes for
// each, the lowest first, as a number modulo the tokens of the model.
//
// A kind has two terms where its bit of `two` is set. `vectors` and
// `shares` are SHAKE256 of what model_forward() writes, four bytes for
// each float with the lowest first, 32 bytes of it in hexadecimal.
//
// With `gradients` the model is not drawn term by term. Its weights are
// the floats that are drawn for the first term of each matrix, and
// model_set() makes the model of them. The targets are drawn as the
// tokens are, over "ResonanceNet model test targets", and the key is 32 bytes
// of the stream over "ResonanceNet model test key" and the number of the
// case. `gradients` is SHAKE256 of what model_back() writes: the gradient
// of the embedding, of the output matrix, and of the six matrices of each
// block in the order of model.h.
struct model_case {
    uint8_t number;
    size_t tokens;
    size_t width;
    size_t hidden;
    size_t blocks;
    size_t sequences;
    size_t context;
    uint32_t two;
    const char *vectors;
    const char *shares;
    const char *gradients;
};

static const struct model_case model_cases[] = {
    {1, 64, 64, 64, 1, 1, 64, 0x00000,
     "59a2a78522ea6a914619f9ce297762372689c427e84f2af82ffc882aefdc585c",
     "6860e3ea48da8ef053392cfb767da07cd125d498db94b5176913fe2d5745a18f", nullptr},
    {2, 192, 128, 256, 2, 2, 64, 0x00000,
     "5c1f1d7d063b986544fd43d59d4950f9f706c1b60c9d9c10256ed39ca41cd21b",
     "f28c2b647b9227f91b36b9f07f321d33dcdd0a9a489154ff961cd9f5bb5847f5", nullptr},
    {3, 128, 64, 192, 1, 1, 128, 0x00000,
     "7c2922c56c1dc1d9657682a8732c5774c00d3e10d898cf22800470dfc1d38e0e",
     "47a6c322cf3112f2d90cc673d4e60b84a077b3004f50a5c48b28240196e9a80c", nullptr},
    {4, 64, 64, 128, 2, 1, 64, 0x1ffff,
     "d9aec95a74fb00e6cc73a62ebcc4283aaee0ac30537f9b03cd3366f752fabf0e",
     "58ce883c493a069873d45f80c5818f5d453556c875bede7cbb61f76f56ae6cc3", nullptr},
    {5, 128, 128, 64, 1, 2, 64, 0x1ffff,
     "de26742f260a95c00d6e185bd12ddc8a46f7e0367a947b21ad638da06fe75f33",
     "999586a402f551fca62f009ca2b8f60da4b2288afeeb97bb3734511ecea66ac5", nullptr},
    {6, 64, 64, 64, 1, 1, 64, 0x0aaaa,
     "faf380ef4497c4ab5f77a1911f99b254c850f5c8423a097257998f0148d4b1b6",
     "ccfca49cf45524b76d78b785f7db9175d0eadbba423833c14e3fa49806a93e59", nullptr},
    {7, 64, 64, 64, 1, 1, 64, 0x15555,
     "87663adaa0b9296077cfe712449c936c0767655e576e5a8db7106df0c72d3159",
     "a83ca72e400a0615328d981ca7457933e04a599578a9d626ef86cc868cf9e191", nullptr},
    {8, 64, 64, 64, 1, 1, 64, 0x0cccc,
     "39dd33b524ec0fc857651478fa720a2407953e6731e34215410a7b2cc1b70015",
     "666d35af8102705bea91b41c92f4dcdb79717183c0c0734e3ac5b26fcde4280c", nullptr},
    {9, 64, 64, 64, 1, 1, 64, 0x13333,
     "0e8122b3a92d0f02102364c9e3ed26b5241fd74cba8c5512572be9457219a7fc",
     "b2358ac392372d62f10df66b9fdcdd15f109a3d44436b5e3a179fdd39e9be76f", nullptr},
    {10, 64, 64, 64, 1, 1, 64, 0x0f0f0,
     "4c9e8d99665ae3a860a31c1bf587c39dd035bc8468bd58c407e4b52b2ef83af3",
     "fd8ca55673f419bdbea80ed7be185fa808054a7845d07a4b0fd5e842321b6d39", nullptr},
    {11, 64, 64, 64, 1, 1, 64, 0x10f0f,
     "4f7112e1161b696f84642a44275e00769a188b4605764f586ed23592e33e86d5",
     "65213b9c825de1d1afca422bea49ffdef729cedcf41e9d3791eedcf3d1369187", nullptr},
    {12, 64, 64, 64, 1, 1, 64, 0x0ff00,
     "ea40b8d29cf96410ecacaf85aaf38b36d74499d41e48328b6850e68cec173060",
     "2ef24a65f21cdb7b9e83515d31206bd23ec071f5b51cc7b4c5d9fb584ab57d0d", nullptr},
    {13, 64, 64, 64, 1, 1, 64, 0x100ff,
     "edcb652c8f511f11479aa1780858b968f3f606d595191d69bb47241341eb486e",
     "4952a5d18dfb4a3c9512381c2ba0111ee055944582866b7cd106460108d2671b", nullptr},
    {14, 64, 64, 64, 1, 1, 64, 0x10000,
     "1259379796fe238a7b999a85916a2a34f79502a0478efa3a1c09a5113e58aead",
     "a570e7798fd64f33829af18d36aefb927eea5dbeb119db0b6211a33173623b80", nullptr},
    {15, 64, 64, 64, 1, 1, 64, 0x0ffff,
     "710f0de84f175da11afcb325bdb72167cce923b6669e7ea78dde0c0bd75025fb",
     "abc66cbe24183b5e365bed5dd39514387d18247bcdddf2225f9797c47b4b429d", nullptr},
    {16, 64, 192, 64, 1, 1, 192, 0x00000,
     "c01a8126c3fcff98bdfdd27e88ae5716a2325e0dd56b2411fbf52c744247dd7d",
     "05bf89a24950c3dd28ac8ed58121c5352b96e41277e49000a5b9ee83dd349295", nullptr},
    {17, 128, 64, 128, 3, 3, 64, 0x0a5a5,
     "c9c1dbdb2a99c412a3edb6ed387cb6547ae61ae0876d38260875ce79c329f173",
     "40db12cbd8bfe23a642b38c76bdb7fb0e901a18471feeb16fa6e3a9a3c268eee", nullptr},
    {18, 64, 64, 64, 1, 1, 64, 0x00000,
     "b9858909974cc0422abdaff5c498cc6d24fc2e0ee176b4ce07baaf6e0e17c8f8",
     "3b3830fbae5796856e3695c4c520823811691c757ba656a03a4aaf1ebd8d0a15",
     "079fad741a2a8c07d1c0b3a68f06472f9ba447131f9adff32818133a732fd02b"},
    {19, 192, 128, 256, 2, 2, 64, 0x00000,
     "41ce35a08f9d0b4a19f0b91d27bb9ac29edac32bfb0e89a53bd75e6fea542fb5",
     "cf53616ab7e207912a33363db15020f1340965da8ff921a0fbd82823fa786b75",
     "30ffa56364212581c6771d9f425958d9d7dbc4d4ba3f5509e8db02897f8446a4"},
    {20, 64, 64, 128, 2, 1, 64, 0x3ffff,
     "d22b409b2522a4f0a7ae30d59c206b046a3b1d244734d594e15b3665984c0348",
     "eeee1ffd06260ead172ddc03bc2f9cd4bca02f010539a51f74c66e3cbee23658",
     "6b57769530cfce89cf65b0ac985976e02fc2fd71685108bdee65b84fcd4f96a0"},
    {21, 64, 64, 64, 1, 1, 64, 0x2aaaa,
     "552b6dd5adc27885ff2ff929d49eefd7dff18b0588c457c791c2c3dde1be9723",
     "2dcc180d05480928c2bd0e59cb3a7a75a7f8af0f3fdcdc322e0943982cbab31b",
     "a7f7d08002056f73e632bbf353d1e2630185d3b8b13c4e1c514ec2025b2df8ed"},
    {22, 64, 64, 64, 1, 1, 64, 0x15555,
     "d84842af98019d1f6e00ab862fc1ad2438b62826f287b7b2b46bdcf080339cae",
     "ebf6329b1bfd191604b3bf3baa0d4af02040fd60caa09d95ba226c00fc70d676",
     "3c4f6470539667b8c5cf4cdef6e3e70b579edda97c563a0f303fb7341d94cd73"},
    {23, 64, 64, 64, 1, 1, 64, 0x0cccc,
     "0bd5dd8d04f0e03c7d44fd721ff72387d75ff584bba4c8c3a6b6937232efd414",
     "354b37d94c99bd4e21a76c8e9a62a97762467af4368d011fa5784e4ed7a924f6",
     "055bdcce22a9947d68606deaf868f2fb64e1dd652340b180c157038584463ba3"},
    {24, 64, 64, 64, 1, 1, 64, 0x33333,
     "e40f0e7fe75cbf8fd1fa4c215b604cda15ac305743b42b7961eb68b1481b5df3",
     "b248dd030f55c12484864bcde0f643ca302ea7e057de41323481c329959a2823",
     "e8eaf35c2212b27ee49e2105c269b5b945e09ac5fa320e9322602244aab8f36e"},
    {25, 64, 64, 64, 1, 1, 64, 0x0f0f0,
     "029fc29a0bb8eaf86ae67ced78fff14ab8478e847d513373cc3add87f1a16634",
     "c898e1186e9c072ca44f2650153d40c6b53c3cf60abd51a04d10e9fbb4821c03",
     "b3b1cba650abf303efefe77d7d17aa0aeb5234defbd0d98fce57c6104628549e"},
    {26, 64, 64, 64, 1, 1, 64, 0x30f0f,
     "c60c16a9f60f059875620964ff934d0e6ac0bb55ca2efe07c0a284516d443fae",
     "9af6066f74b047536e8107ac6db094a84f186c66fcb0667d95a1e93ee1404f3b",
     "93899244bd364e0afae3f6821a7118ccb52c9987f8677f37b309f8746a0ad2a5"},
    {27, 64, 64, 64, 1, 1, 64, 0x0ff00,
     "86b542bf4c1810ccdd5e819d65644c7d8b1058c1ce357f5a5fa51b5124a9ceff",
     "622a4d72ef22443bf2dbb0840c1d9fae248eae33be965505a4ee50e61979d3d3",
     "312fec955aeb3595c778d95ad98ff409802f9f4823895b8fa823846380819da1"},
    {28, 64, 64, 64, 1, 1, 64, 0x300ff,
     "4c5bf1235b6514057a5295360658b36e49fbae3e3cd4aab3b2678474778d72ad",
     "a1ac520fb9911db3415819462234c293fd31b5ee52a00f99b16b6d91d023efaa",
     "89e3d06257eb4dcae4fd12c3d89acc5ed7ae4257411f06476ee6c6c910d38006"},
    {29, 64, 64, 64, 1, 1, 64, 0x30000,
     "2b0310b7e9fa3f2ba55749f56feead0f60752f649d775b9a3eae49231215e7b0",
     "368ea17914b36b741ededcea5ffc8baaadc8ca8a76aec51d2243294059ff39e8",
     "a483d50e3a808744b5d093c1a9375813b1867b85780105b61354b2485ab82623"},
    {30, 64, 64, 64, 1, 1, 64, 0x0ffff,
     "c5cfea1dfc52a407dc005f3318aa6fc6a7d51c6bb8125de62aef0ae121c49478",
     "b74392873a643903d40152735f83671f811a8563e5e084906ee01c3a7a75bb72",
     "569aac7ffbe067906f5fa6809cf9db761843e5ee61307fd58022c2a642c9ab07"},
    {31, 64, 64, 64, 2, 2, 64, 0x2a5a5,
     "01de6612f644ecd737eed4a3a028f2a12ba576348860911ee86320d680d2a85a",
     "7748e6d3839f37db44785d7c87226c387bf36c3aa35f580e3129b1bd91841d74",
     "1f38f26d22d98c34d5080d61627b949be33c0a31b12dbc60d02831fa0b6f8553"},
    {32, 64, 64, 64, 1, 1, 128, 0x00000,
     "e40fc749257e77a602b0b28b667868b9b25e1490a6eeafceb29765f90532acff",
     "2da62192fc048d2e4dc60a64059d85b780a6644fd621b57c8fd5f336033fd684",
     "89419cf69437fe6506ea9c3c80c9785e57b2f8f3c5d3ee4fc7176b8f36755363"},
    {33, 128, 64, 192, 1, 1, 64, 0x15555,
     "5294733e9c4685e108281d762dd9dc5c700a4ce4aab93176171c307f5095372c",
     "feaf4935091bb926cbd014daf48ec247f753d5af23232f9bf3822a73ea4be5b4",
     "0ba27362283b4aa92fa2d4e8e6ccdacb11a52359675ff1aa1a0cbdfe59c312e8"},
    {34, 128, 64, 192, 1, 1, 64, 0x2aaaa,
     "b20deddcee4ef40f50b2eb1fb1852c34629350a7f0169f077a2b717f32d4bc4b",
     "ac3ba80c7c379e41b0b6af15aa26ceee87fda2248bcee691c4461d409464c26e",
     "d085f635d1ef84fc3041645ebf7eeb8c8d162fc90c7835a04a51a24024bceb01"},
};

#endif
