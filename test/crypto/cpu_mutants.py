# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""The mutants of what lies under every module, for mutate.py: the
processor features and the two wipes in cpu.c and cpu.h, and bytes.h."""

import re

import mutate

# The emulated processors have other registers to clear than this one, and
# other features to detect.
STAGES = [mutate.RELEASE, mutate.SANITIZERS, mutate.NEHALEM, mutate.SKYLAKE_X]
SUITES = "cpu"
C = mutate.Region("src/crypto/cpu.c")
H = mutate.Region("src/crypto/cpu.h")


def add(name, change, stages=STAGES, equivalent=None):
    mutate.add(name, "src/crypto/cpu.c", change, stages, SUITES, equivalent)


# The features in use.
add("cpu limit: can add features", C.sub("cpu_detect() & features", "features"))
add("cpu limit: ignored", C.sub("cpu_detect() & features", "cpu_detect()"))
add("cpu limit: inverted", C.sub("cpu_detect() & features", "cpu_detect() & ~features"))
add("cpu limit: stores nothing",
    C.drop("atomic_store_explicit(&cpu_features_in_use, cpu_detect() & features, "
           "memory_order_relaxed);"))
add("cpu features: first query returns the marker", C.drop("features = detected;"))
add("cpu features: first query stores nothing",
    C.sub("&cpu_features_in_use, &features, detected,", "&cpu_features_in_use, &features, 0u,"))
add("cpu features: detects on every query but the first",
    C.sub("if (features == CPU_UNDETECTED) {", "if (features != CPU_UNDETECTED) {"))
add("cpu features: starts as nothing detected",
    C.sub("static atomic_uint cpu_features_in_use = CPU_UNDETECTED;",
          "static atomic_uint cpu_features_in_use = 0;"))
add("cpu features: always none",
    C.sub("    return features;\n}\n\nvoid cpu_limit", "    return 0;\n}\n\nvoid cpu_limit"))

# Their detection.
AVX2 = ('if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi") &&\n'
        '        __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("popcnt")) {')
AVX512 = ('if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&\n'
          '            __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq")) {')
add("cpu detect: AVX2 not found", C.drop("features |= CPU_AVX2;"))
add("cpu detect: AVX2 reported as AVX-512",
    C.sub("features |= CPU_AVX2;", "features |= CPU_AVX2 | CPU_AVX512;"))
add("cpu detect: AVX-512 not found", C.drop("features |= CPU_AVX512;"))
add("cpu detect: AVX-512 without AVX2", C.sub("features |= CPU_AVX512;", "features = CPU_AVX512;"))
add("cpu detect: AVX2 everywhere", C.sub(AVX2, "if (true) {"))
ADX = 'if (__builtin_cpu_supports("adx") && __builtin_cpu_supports("bmi2")) {'
add("cpu detect: ADX not found", C.drop("features |= CPU_ADX;"))
add("cpu detect: ADX reported as AVX2", C.sub("features |= CPU_ADX;", "features |= CPU_AVX2;"))
add("cpu detect: ADX everywhere", C.sub(ADX, "if (true) {"))
add("cpu detect: ADX without BMI2",
    C.sub(ADX, 'if (__builtin_cpu_supports("adx")) {'),
    equivalent="no processor has ADX and not BMI2, which is two years the older: none of the "
               "stages has one")
add("cpu detect: AVX-512 wherever AVX2 is", C.sub(AVX512, "if (true) {"))

# The two wipes, which are one piece of assembly: each instruction taken
# out. The first line of a block of assembly stays, for what else is on it,
# and the line of the macro that holds the count of the loop is not one
# string.
WIPE = mutate.Region("src/crypto/cpu.c",
                     "#if defined(CPU_X86_64)\n\n// The vector and mask registers.", "#else")
WIPE_STAGES = [mutate.RELEASE, mutate.NEHALEM, mutate.SKYLAKE_X]
INSTRUCTION = r'^ *"([a-z0-9]+ [^"\\]*)(\\n\\t|\\n)?" *\\?\n'
for n, match in enumerate(re.finditer(INSTRUCTION, WIPE.text, re.M)):
    add("cpu_wipe: %s  [removed]" % match.group(1), WIPE.regex(INSTRUCTION, n, lambda m: ""),
        WIPE_STAGES)
add("cpu_wipe: movl $blocks, %ecx  [removed]", WIPE.drop('"movl $" #blocks ", %ecx\\n"'),
    WIPE_STAGES)

# And the ways in which it could clear something else.
add("cpu_wipe_avx512: vzeroall -> vzeroupper",
    WIPE.sub('__asm__ volatile("vzeroall\\n\\t"', '__asm__ volatile("vzeroupper\\n\\t"'),
    WIPE_STAGES)
add("cpu_wipe_avx: vzeroall -> vzeroupper",
    WIPE.sub('__asm__ volatile("vzeroall"\n', '__asm__ volatile("vzeroupper"\n'), WIPE_STAGES)
add("cpu_wipe_vectors: avx512f taken for avx",
    WIPE.sub('if (__builtin_cpu_supports("avx512f")) {', "if (false) {"), WIPE_STAGES)
add("cpu_wipe_vectors: avx taken for sse",
    WIPE.sub('} else if (__builtin_cpu_supports("avx")) {', "} else if (false) {"), WIPE_STAGES)
add("cpu_wipe_sse: xmm0 left",
    WIPE.sub('"pxor %%xmm0, %%xmm0\\n\\t"', '"pxor %%xmm1, %%xmm1\\n\\t"'), WIPE_STAGES)
for function, blocks in (("cpu_wipe", 1024), ("cpu_wipe_shallow", 64)):
    for count in (blocks - 1, blocks + 1, blocks // 2, blocks * 2):
        add("%s: 64 bytes cleared %d times" % (function, count),
            WIPE.sub("CPU_WIPE(%d);" % blocks, "CPU_WIPE(%d);" % count), WIPE_STAGES)
add("cpu_wipe_shallow: as deep as cpu_wipe",
    WIPE.sub("[[gnu::naked]] void cpu_wipe_shallow(void)\n{\n    CPU_WIPE(64);",
             "[[gnu::naked]] void cpu_wipe_shallow(void)\n{\n    CPU_WIPE(1024);"), WIPE_STAGES)
add("cpu_wipe: 56 bytes down for 64 cleared",
    WIPE.sub('"subq $64, %rsp\\n\\t"', '"subq $56, %rsp\\n\\t"'), WIPE_STAGES)
add("cpu_wipe: 72 bytes down for 64 cleared",
    WIPE.sub('"subq $64, %rsp\\n\\t"', '"subq $72, %rsp\\n\\t"'), WIPE_STAGES)
for offset, other in ((48, 40), (32, 48), (16, 8)):
    add("cpu_wipe: the store at %d moved to %d" % (offset, other),
        WIPE.sub('"movups %%xmm0, %d(%%rsp)\\n\\t"' % offset,
                 '"movups %%xmm0, %d(%%rsp)\\n\\t"' % other), WIPE_STAGES)
add("cpu_wipe: the last store 8 bytes up",
    WIPE.sub('"movups %xmm0, (%rsp)\\n\\t"', '"movups %xmm0, 8(%rsp)\\n\\t"'), WIPE_STAGES)
add("cpu_wipe: stores of 8 bytes",
    WIPE.all(lambda text: text.replace('"movups %xmm0, ', '"movlps %xmm0, ')), WIPE_STAGES)
add("cpu_wipe: frame pointer not saved first",
    WIPE.regex(r'    __asm__\("pushq %rbp\\n\\t" *\\\n', 0,
               lambda m: '    __asm__("subq $256, %rsp\\n\\t" \\\n' + m.group(0)[4:].replace(
                   "__asm__(", "        ", 1), 1), WIPE_STAGES)

# The wipes of a generic build.
for function, depth in (("cpu_wipe", "CPU_WIPE_STACK"), ("cpu_wipe_shallow", "CPU_WIPE_SHALLOW")):
    REST = mutate.Region("src/crypto/cpu.c", "[[gnu::noinline]] void %s(void)" % function, "\n}\n")
    add("generic %s: clears nothing" % function,
        REST.sub("    memset_explicit(stack, 0, sizeof stack);\n", "    (void)stack;\n"),
        [mutate.GENERIC])
    add("generic %s: ones" % function,
        REST.sub("memset_explicit(stack, 0, sizeof stack);",
                 "memset_explicit(stack, 1, sizeof stack);"), [mutate.GENERIC])
    add("generic %s: half as deep" % function,
        REST.sub("uint8_t stack[%s];" % depth, "uint8_t stack[%s / 2];" % depth),
        [mutate.GENERIC])
    add("generic %s: twice as deep" % function,
        REST.sub("uint8_t stack[%s];" % depth, "uint8_t stack[%s * 2];" % depth),
        [mutate.GENERIC])

# cpu.h. The depth that a wipe clears is asserted where its loop is
# written, so the compiler rejects another.
ARCHITECTURE = "#if defined(__x86_64__) && !defined(CPU_GENERIC)"
mutate.add("cpu.h: a generic build keeps the x86-64 code", "src/crypto/cpu.h",
           H.sub(ARCHITECTURE, "#if defined(__x86_64__)"), [mutate.GENERIC], SUITES)
mutate.add("cpu.h: x86-64 code never built", "src/crypto/cpu.h",
           H.sub(ARCHITECTURE, "#if defined(__x86_64__) && defined(CPU_GENERIC)"),
           [mutate.RELEASE], SUITES)
for name, value in (("CPU_WIPE_STACK", 65536), ("CPU_WIPE_SHALLOW", 4096)):
    for depth in (value // 2, value * 2):
        mutate.add("cpu.h: %s = %d" % (name, depth), "src/crypto/cpu.h",
                   H.sub("%s = %d" % (name, value), "%s = %d" % (name, depth)),
                   [mutate.RELEASE], SUITES)

# bytes.h, mechanically.
APART = "each byte is shifted to a place of its own, so either operation puts them together"
mutate.mechanical("src/crypto/bytes.h", [mutate.RELEASE], "bytes", {}, [
    ("return (uint32_t)bytes[0] | (uint32_t)bytes[1] << 8 | (uint32_t)bytes[2] << 16 |",
     "| -> ^", APART),
    ("return (uint64_t)bytes[0] | (uint64_t)bytes[1] << 8 | (uint64_t)bytes[2] << 16 |",
     "| -> ^", APART),
    ("(uint64_t)bytes[3] << 24 | (uint64_t)bytes[4] << 32 | (uint64_t)bytes[5] << 40 |",
     "| -> ^", APART),
    ("(uint64_t)bytes[6] << 48 | (uint64_t)bytes[7] << 56;", "| -> ^", APART),
])
