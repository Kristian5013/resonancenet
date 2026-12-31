#!/usr/bin/env python3
# Copyright (c) 2026 Kristian Pilatovich
# Distributed under the MIT software license, see the accompanying
# file LICENSE or https://opensource.org/license/mit.

"""Mutation test: looks for defects that the tests would not notice.

A mutant is the source tree with one small defect in it: a number changed
by one, an operator replaced, a statement removed, a condition forced, one
name put for another. The tests are built and run against every mutant. A
mutant that still passes is a defect the tests cannot see, unless the
change makes no difference to a caller. Those mutants are named where the
mutants are defined, each with the reason, and are expected to pass.

The mutants of a module are defined in MODULE_mutants.py, and those of its
code for graphics cards, where they are run apart, in MODULE_card_mutants.py.
Either lies beside the tests of the module: here, or in a directory of the
part that the module is of.
A mutant goes through the stages that its definition names until one of them
fails: the tests as released, with the sanitizers, in a generic build, and on
processors that Intel SDE emulates.

Usage: mutate.py MODULE [--sde SDE64] [--work DIRECTORY] [--jobs N]
                 [--list] [--all] [PART...]

  MODULE  keccak, cpu, card, chachapoly, float32, float32/card, model,
          model/card, nvfp4, nvfp4/card, tree or corpus
  --sde   the sde64 program of Intel SDE; without it the stages on emulated
          processors are left out, and the mutants that only they catch pass
  --work  where the mutants are built (default: build/mutants/MODULE)
  --jobs  how many mutants are built and run at a time
  --list  prints the mutants and runs nothing
  --all   prints the verdict on every mutant, not only on those that pass
  PART    only the mutants whose name, or the file that they change,
          contains one of these; or as FILE:FIRST-LAST, only the mechanical
          mutants of a file that change one of its lines from the first to
          the last

The exit status is 0 if every mutant that passes was expected to.
"""

import argparse
import concurrent.futures
import importlib.util
import os
import re
import shutil
import signal
import subprocess
import sys
import time

TEST = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TEST)

# What the code and its tests lie in, with the directories in each; and
# src itself, of which the files alone are taken: what names the data of
# a run lies there, beside the directories of the other parts.
TOPS = ["src/crypto", "src/engine", "test"]
FILES = ["src"]

# The builds of the presets (CMakePresets.json), without their warnings: a
# mutant is not asked to be clean. The last is no preset: a build that is
# optimized less, in which a function does not end in a jump to the last
# function that it calls.
FLAGS = {
    "release": ["-O2"],
    "sanitizers": ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                   "-fno-sanitize-recover=all"],
    "generic": ["-O2", "-DCPU_GENERIC"],
    "less": ["-O1"],
}

# What is not built here: objects that the build of a preset has made
# (CMakeLists.txt), which the test program is linked with. There are none.
PRESETS = {"release": "release", "sanitizers": "sanitizers", "generic": "generic",
           "less": "release"}
LIBRARIES = []

# A stage is a build and the processor it runs on: this one, or one that the
# emulator is asked for by its option.
RELEASE = ("release", None)
SANITIZERS = ("sanitizers", None)
GENERIC = ("generic", None)
LESS_OPTIMIZED = ("less", None)
# Neither AVX nor BMI: the code for every x86-64 processor.
NEHALEM = ("release", "-nhm")
# AVX-512.
SKYLAKE_X = ("release", "-skx")
SKYLAKE_X_SANITIZERS = ("sanitizers", "-skx")

# Linked into every test program: a mutant that crashes is a mutant killed,
# not a crash for the system to keep a record of. A process that cannot be
# dumped leaves none. The emulator needs another way: it enters a process
# that the tests fork from outside, which such a process does not let it,
# and then both wait for ever. There the limit of a core file is set to one
# byte, which the kernel takes for a dump that is not to be handed to the
# program that keeps the records. It writes a line to its log instead, so
# this is not the way for the mutants that crash here, which are many.
NO_DUMP = """#include <stdlib.h>
#include <sys/prctl.h>
#include <sys/resource.h>

[[gnu::constructor]] static void no_dump(void)
{
    if (getenv("MUTATE_EMULATED") != nullptr) {
        const struct rlimit one = {1, 1};

        setrlimit(RLIMIT_CORE, &one);
    } else {
        prctl(PR_SET_DUMPABLE, 0);
    }
}
"""

# How long the tests may take without a mutant, in seconds, and the most
# bytes of a file that a run of the tests writes: a mutant may make a test
# go round for ever, and what it prints each time would fill the disk, or
# the memory where the mutants are built in memory.
UNCHANGED_LIMIT = 3600
FILE_LIMIT = 256 * 1024 * 1024

mutants = []
work = None
texts = {}
# The levels of the test program that the tests of the mutants run at: all
# of them, or those that the definitions of a module name here. Code that
# has nothing of its own for a set of processor features is the same code
# at every level, and its mutants run their suites once.
LEVELS = None
# The most bytes of address space that a run of the tests of a mutant may
# take, where the definitions of a module say a number here: a mutant may
# make a size many times what it is, and tests that fill their memory would
# take the machine's. The tests with the sanitizers are left out, which
# take most of the address space for themselves.
MEMORY = None


class Mutant:
    def __init__(self, name, path, change, stages, suites, equivalent):
        self.name = name
        self.path = path
        self.change = change
        self.stages = stages
        self.suites = suites
        self.equivalent = equivalent
        # The line that a mechanical mutant changes, its number, and the
        # head of the function that the line is in.
        self.line = None
        self.number = None
        self.head = None


def base(*parts):
    """A path in the copy of the tree that the mutants are made from."""
    return os.path.join(work, "base", *parts)


def source(path):
    """The text of a file of the tree, as it was when the run began."""
    if path not in texts:
        with open(base(path), encoding="utf-8") as file:
            texts[path] = file.read()
    return texts[path]


def add(name, path, change, stages, suites, equivalent=None):
    """Defines a mutant: `change` makes the text of `path` into the text
    with the defect. The test program is given `suites`, the part of a name
    that chooses its suites. `equivalent` is the reason why the mutant is
    expected to pass, if it is."""
    mutants.append(Mutant(name, path, change, stages, suites, equivalent))


def in_part(mutant, part):
    """Whether a mutant is one of a part that the command line names."""
    lines = re.fullmatch(r"(.+):(\d+)-(\d+)", part)
    if lines is not None:
        return (mutant.path == lines.group(1) and mutant.number is not None and
                int(lines.group(2)) <= mutant.number <= int(lines.group(3)))
    return part in mutant.name or part in mutant.path


def replace_nth(text, old, new, n):
    index = -1
    for _ in range(n + 1):
        index = text.find(old, index + 1)
        if index < 0:
            raise KeyError(old)
    return text[:index] + new + text[index + len(old):]


class Region:
    """A part of a file, from the only `begin` to the next `end` after it,
    or the whole file. Its methods return the change of a mutant."""

    def __init__(self, path, begin=None, end=None):
        text = source(path)
        self.path, self.begin, self.end = path, begin, end
        if begin is None:
            self.text = text
        else:
            assert text.count(begin) == 1, (begin, text.count(begin))
            start = text.index(begin)
            self.text = text[start: text.index(end, start) + len(end)]

    def all(self, function):
        """The change that `function` makes to the text of the region."""
        def change(text):
            if self.begin is None:
                return function(text)
            start = text.index(self.begin)
            stop = text.index(self.end, start) + len(self.end)
            return text[:start] + function(text[start:stop]) + text[stop:]

        return change

    def sub(self, old, new, n=0, of=1):
        """Occurrence `n` of `old`, of which there are `of`, replaced."""
        assert self.text.count(old) == of, (old, self.text.count(old), of)
        return self.all(lambda text: replace_nth(text, old, new, n))

    def count(self, pattern):
        return len(re.findall(pattern, self.text, re.M))

    def regex(self, pattern, n, replacement, of=None):
        """Match `n` of a pattern replaced by what `replacement` makes of
        the match."""
        assert of is None or self.count(pattern) == of, (pattern, self.count(pattern), of)
        assert n < self.count(pattern), (pattern, n)

        def function(text):
            match = list(re.finditer(pattern, text, re.M))[n]
            return text[: match.start()] + replacement(match) + text[match.end():]

        return self.all(function)

    def drop(self, content, n=0, of=1):
        """A whole line removed, given without its indentation and without
        the backslash that may continue it."""
        return self.regex(r"^ *" + re.escape(content) + r" *\\?\n", n, lambda m: "", of)


# The mutants that are made mechanically from the text of a file.

OPERATORS = [
    (" + ", [" - "]),
    (" - ", [" + "]),
    (" * ", [" + "]),
    (" / ", [" * "]),
    (" % ", [" / "]),
    (" << ", [" >> "]),
    (" >> ", [" << "]),
    (" < ", [" <= ", " > "]),
    (" <= ", [" < "]),
    (" > ", [" >= ", " < "]),
    (" >= ", [" > "]),
    (" == ", [" != "]),
    (" != ", [" == "]),
    (" && ", [" || "]),
    (" || ", [" && "]),
    (" & ", [" | "]),
    (" | ", [" & ", " ^ "]),
    (" ^ ", [" | "]),
    (" += ", [" -= "]),
    (" -= ", [" += "]),
    (" |= ", [" &= "]),
    (" &= ", [" |= "]),
    ("++", ["--"]),
    ("--", ["++"]),
    ("~", [""]),
]

DECLARATION = re.compile(
    r"(const|uint8_t|uint16_t|uint32_t|uint64_t|int16_t|int32_t|int64_t|size_t|struct|static|"
    r"bool|unsigned|int|enum|typedef|void|__m128i|__m256i|__m256|__m512i)\b")
CONTROL = re.compile(r"(for|while|if|else|return|do|switch|case|default|break|continue)\b")


def code_mask(text):
    """For each character, whether it is code that a mutant may change: not
    a comment, a string, a line for the preprocessor, a static assertion or
    the length that a parameter is declared with."""
    mask = [True] * len(text)
    position = 0
    for line in text.splitlines(keepends=True):
        comment = 0 if line.lstrip().startswith("#") else line.find("//")
        if comment >= 0:
            mask[position + comment: position + len(line)] = [False] * (len(line) - comment)
        position += len(line)
    for pattern in (r"/\*.*?\*/", r"\bstatic_assert\([^;]*;", r"\[static [^\]]*\]",
                    r'"(\\.|[^"\\])*"'):
        for match in re.finditer(pattern, text, re.S):
            mask[match.start(): match.end()] = [False] * (match.end() - match.start())
    return mask


def splice(start, end, new):
    return lambda text: text[:start] + new + text[end:]


def mechanical(path, stages, suites, names, equivalent, begin=None, end=None):
    """Defines the mechanical mutants of a file, or of the part of it from
    the only `begin` to the only `end`, either of which may be left out.
    `names` gives, for a name, the names of its kind that are put for it.
    `equivalent` lists the mutants that are expected to pass as (line,
    what, reason): a piece of the line that is changed, what is done to it
    as the name of the mutant says it in brackets, and why that makes no
    difference. Where a line has several such mutants, `what` ends with
    the number of one as it follows the brackets, or the reason is for
    them all. Where the file has the line in several functions, a fourth
    member names the one that is meant, by a piece of its head; and where
    that function has the line more than once, a fifth says which of them
    it is, counted from one."""
    text = source(path)
    mask = code_mask(text)
    first = len(mutants)
    for mark in (begin, end):
        assert mark is None or text.count(mark) == 1, (mark, text.count(mark))
    part_start = 0 if begin is None else text.index(begin)
    part_end = len(text) if end is None else text.index(end)
    mask[:part_start] = [False] * part_start
    mask[part_end:] = [False] * (len(text) - part_end)

    # For each line, the head of the function that it is in: the last line
    # at the margin before the brace that opens the body. For a line that
    # is in no function, the last line at the margin.
    heads = []
    margin = body = None
    for line in text.splitlines():
        if line == "{":
            body = margin
        elif line == "}":
            body = None
        elif body is None and (line[:1].isalpha() or line.startswith(("[[", "#define"))):
            margin = line
        heads.append(margin if body is None else body)

    def is_code(start, end):
        return all(mask[start:end])

    def put(index, what, start, end, new):
        line_start = text.rfind("\n", 0, index) + 1
        line = text[line_start: text.find("\n", index)].strip()
        number = text.count("\n", 0, index) + 1
        add("%d: %s  [%s]" % (number, line[:58], what), path, splice(start, end, new), stages,
            suites)
        mutants[-1].line = line
        mutants[-1].number = number
        mutants[-1].head = heads[number - 1]

    # Numbers, one more and one less. One that begins with a zero and has
    # more digits is written in eights.
    for match in re.finditer(r"(?<![\w.])(0x[0-9a-fA-F]+|\d+)(u?)(?![\w.])", text):
        if not is_code(match.start(), match.end()):
            continue
        literal, suffix = match.group(1), match.group(2)
        eights = re.fullmatch(r"0\d+", literal) is not None
        value = int(literal, 8 if eights else 0)
        for other in (value + 1, value - 1):
            if other < 0:
                continue
            new = (hex(other) if literal.startswith("0x") else
                   "0%o" % other if eights else str(other)) + suffix
            put(match.start(), "%s -> %s" % (match.group(0), new), match.start(), match.end(),
                new)

    # Operators.
    for old, replacements in OPERATORS:
        start = 0
        while True:
            index = text.find(old, start)
            if index < 0:
                break
            start = index + len(old)
            if not is_code(index, index + len(old)):
                continue
            for new in replacements:
                put(index, "%s -> %s" % (old.strip(), new.strip() or "nothing"), index,
                    index + len(old), new)

    # Logical negation removed.
    for match in re.finditer(r"!(?=[\w(])", text):
        if is_code(match.start(), match.end()):
            put(match.start(), "! removed", match.start(), match.end(), "")

    # Conditions forced. The loop that a macro is wrapped in, with its
    # `while (0)`, is forced as it is.
    for match in re.finditer(r"\b(if|while) \(", text):
        if not is_code(match.start(), match.end()):
            continue
        depth, end = 1, match.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            end += 1
        if text[match.end(): end - 1] == "0":
            continue
        for value in ["false"] if match.group(1) == "while" else ["true", "false"]:
            put(match.start(), "%s (%s)" % (match.group(1), value), match.end(), end - 1, value)

    # One name put for another. Where that changes a declaration, the
    # compiler rejects the mutant.
    for name, others in names.items():
        for match in re.finditer(r"\b%s\b" % re.escape(name), text):
            if not is_code(match.start(), match.end()):
                continue
            for other in others:
                put(match.start(), "%s -> %s" % (name, other), match.start(), match.end(), other)

    # Statements removed: calls and assignments, whole.
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def code_of(line):
        return line.split("//")[0]

    depth = 0
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if depth >= 1 and stripped and not stripped.startswith(("//", "#", "}", "{")) \
                and not DECLARATION.match(stripped) and not CONTROL.match(stripped) \
                and not stripped.startswith("static_assert"):
            j = i
            while not code_of(lines[j]).rstrip().endswith(";"):
                if code_of(lines[j]).rstrip().endswith(("{", "}")):
                    j = None
                    break
                j += 1
            if j is not None and part_start <= offsets[i] < part_end:
                add("%d: %s  [removed]" % (i + 1, stripped[:58]), path,
                    splice(offsets[i], offsets[j + 1], ""), stages, suites)
                mutants[-1].line = stripped
                mutants[-1].number = i + 1
                mutants[-1].head = heads[i]
                for k in range(i, j + 1):
                    depth += code_of(lines[k]).count("{") - code_of(lines[k]).count("}")
                i = j + 1
                continue
        depth += code_of(lines[i]).count("{") - code_of(lines[i]).count("}")
        i += 1

    # The reasons, each for the mutants that it was written for.
    for line, what, reason, *where in equivalent:
        change, _, number = what.partition(" #")
        found = [mutant for mutant in mutants[first:]
                 if line in mutant.line and mutant.name.endswith("[%s]" % change)
                 and all(piece in (mutant.head or "") for piece in where[:1])]
        if where[1:]:
            # Of the lines that are left, the one that is meant.
            numbers = sorted({mutant.number for mutant in found})
            found = [mutant for mutant in found if mutant.number == numbers[where[1] - 1]]
        if number:
            met = {}
            numbered = []
            for mutant in found:
                met[mutant.name] = met.get(mutant.name, 0) + 1
                if met[mutant.name] == int(number):
                    numbered.append(mutant)
            found = numbered
        assert found, "no mutant for the reason given for: %s [%s]" % (line, what)
        for mutant in found:
            assert mutant.equivalent is None, "two reasons for: " + mutant.name
            mutant.equivalent = reason


# Building and running.

def cmake_list(path, name):
    """The files that a CMakeLists.txt lists as set(name ...)."""
    with open(os.path.join(REPO, path), encoding="utf-8") as file:
        return re.search(r"set\(%s\s+([^)]*)\)" % name, file.read()).group(1).split()


def copy_tree():
    """Copies the sources to where the mutants are made from, so that the
    run sees one state of the tree whatever happens to it meanwhile."""
    shutil.rmtree(base(), ignore_errors=True)
    for top in TOPS + FILES:
        for directory, below, names in os.walk(os.path.join(REPO, top)):
            if top in FILES:
                del below[:]
            copy = base(os.path.relpath(directory, REPO))
            os.makedirs(copy, exist_ok=True)
            for name in names:
                if name.endswith((".c", ".h")):
                    shutil.copy(os.path.join(directory, name), copy)
    with open(base("test", "no_dump.c"), "w", encoding="utf-8") as file:
        file.write(NO_DUMP)


def included(path, found):
    """Adds to `found` the files of the tree that `path` includes, and
    those that they include. A file of the code is included by its path
    from src, and a file of the tests by its path from the root."""
    for name in re.findall(r'^\s*#\s*include "([^"]+)"', source(path), re.M):
        for candidate in (os.path.join(os.path.dirname(path), name),
                          os.path.join("src", name), name):
            if os.path.exists(base(candidate)):
                if candidate not in found:
                    found.add(candidate)
                    included(candidate, found)
                break


def object_name(kind, unit):
    return kind + "_" + unit.replace("/", "_")[:-2] + ".o"


def tested(unit, suites):
    """Whether a unit is built again with a mutant whose tests are the
    suites that `suites` chooses. A unit of the code is, and so is what
    serves all the tests. A file of tests is one suite, which has the name
    of the file, without the word for the tests of what a module offers:
    it is built again where that suite runs, and is taken as it was built
    without the mutant where it does not."""
    name = os.path.basename(unit)[:-2]
    if not unit.startswith("test/") or not name.endswith(("_tests", "_parts")):
        return True
    return suites in (name[:-len("_tests")] if name.endswith("_tests") else name)


# The compiler reports in English whatever the language of the system is,
# so that the line with the error is found in what it prints.
ENGLISH = dict(os.environ, LC_ALL="C")


def compile_unit(directory, kind, unit):
    command = ["gcc", "-std=c23", "-w", "-iquote", "src", "-iquote", "."] + \
        FLAGS[kind] + ["-c", unit, "-o", object_name(kind, unit)]
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, env=ENGLISH)
    if result.returncode == 0:
        return None
    lines = [line for line in result.stderr.splitlines() if "error" in line]
    return "does not compile: " + (lines[0] if lines else result.stderr.strip())[:160]


def link(directory, kind, objects):
    libraries = [os.path.join(REPO, "build", PRESETS[kind], name) for name in LIBRARIES]
    for library in libraries:
        if not os.path.exists(library):
            return "the preset %s is not built: there is no %s" % (PRESETS[kind], library)
    command = ["gcc"] + FLAGS[kind] + objects + libraries + ["-pthread", "-ldl", "-lm", "-o",
                                                             "test_" + kind]
    result = subprocess.run(command, cwd=directory, capture_output=True, text=True, env=ENGLISH)
    return None if result.returncode == 0 else "does not link: " + result.stderr.strip()[:160]


def execute(directory, stage, suites, sde, timeout):
    """Runs the tests of a stage. Returns nothing if they pass, and else
    how they failed."""
    kind, chip = stage
    command = ([sde, chip, "--"] if chip else []) + ["./test_" + kind, suites]
    if shutil.which("prlimit"):
        limits = ["--fsize=%d" % FILE_LIMIT]
        if MEMORY is not None and kind != "sanitizers":
            limits.append("--as=%d" % MEMORY)
        command = ["prlimit"] + limits + ["--"] + command
    log = os.path.join(directory, "run.log")
    # The check for leaks at exit traces the process, which NO_DUMP forbids
    # and the emulator is in the way of. The code under test allocates
    # nothing itself.
    environment = dict(os.environ, ASAN_OPTIONS="detect_leaks=0")
    # What a test keeps in files, it keeps in the directory of its run, which
    # goes when the run is done.
    environment["TMPDIR"] = os.path.abspath(directory)
    if chip:
        environment["MUTATE_EMULATED"] = "1"
    if LEVELS is not None:
        environment["RESONANCENET_TEST_LEVELS"] = LEVELS
    # A run that does not finish is ended with every process that it
    # started: the tests fork, and the emulator does.
    with open(log, "w", encoding="utf-8") as out:
        process = subprocess.Popen(command, cwd=directory, stdout=out, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=True)
        try:
            code = process.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return "does not finish"
    if code == 0:
        return None
    if code < 0:
        return "signal %d" % -code
    with open(log, encoding="utf-8", errors="replace") as file:
        lines = file.read().splitlines()
    summary = lines[-1] if lines else ""
    if "checks," in summary:
        failed = next((line for line in lines if "check failed" in line), "")
        where = re.search(r"([\w/]+\.c:\d+)", failed)
        return "%s (%s)" % (summary, where.group(1) if where else "?")
    reason = next((line for line in lines if "ERROR" in line or "runtime error" in line
                   or "Assertion" in line or "llegal" in line), summary)
    return "exit %d, %s" % (code, reason.strip()[:110])


def label(stage):
    kind, chip = stage
    return kind + (" on " + chip[1:] if chip else "")


def main():
    global work

    parser = argparse.ArgumentParser(usage=__doc__[__doc__.index("Usage: ") + 7:])
    parser.add_argument("module")
    parser.add_argument("--sde")
    parser.add_argument("--work")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("parts", nargs="*")
    arguments = parser.parse_args()

    module, _, part = arguments.module.partition("/")
    work = os.path.abspath(arguments.work or os.path.join(REPO, "build", "mutants",
                                                          arguments.module.replace("/", "_")))
    sde = os.path.abspath(arguments.sde) if arguments.sde else None
    copy_tree()
    # The definitions lie beside the tests of the module, and are loaded by
    # the path of their file.
    name = "%s_%smutants" % (module, part + "_" if part else "")
    files = [os.path.join(place, name + ".py") for place, _, names in os.walk(TEST)
             if name + ".py" in names]
    if len(files) != 1:
        sys.exit("the mutants of %s: %d files named %s.py" % (arguments.module, len(files), name))
    found = importlib.util.spec_from_file_location(name, files[0])
    found.loader.exec_module(importlib.util.module_from_spec(found))

    seen = {}
    for mutant in mutants:
        seen[mutant.name] = seen.get(mutant.name, 0) + 1
    numbered = {}
    for mutant in mutants:
        if seen[mutant.name] > 1:
            numbered[mutant.name] = numbered.get(mutant.name, 0) + 1
            mutant.name += " #%d" % numbered[mutant.name]

    selected = [mutant for mutant in mutants
                if not arguments.parts or any(in_part(mutant, part)
                                              for part in arguments.parts)]
    if arguments.list:
        for mutant in selected:
            print("%-22s %s" % (mutant.path, mutant.name))
        print(len(selected), "mutants")
        return 0

    left_out = sde is None and any(stage[1] for mutant in selected for stage in mutant.stages)
    for mutant in selected:
        if sde is None:
            mutant.stages = [stage for stage in mutant.stages if stage[1] is None]
        assert mutant.stages, mutant.name

    # The translation units of the test program, and for each file of the
    # tree the units that it is part of.
    units = ["src/" + name for name in cmake_list("CMakeLists.txt", "core_sources")] + \
        ["test/" + name for name in cmake_list("test/CMakeLists.txt", "test_sources")] + \
        ["test/no_dump.c"]
    users = {}
    for unit in units:
        parts = {unit}
        included(unit, parts)
        for path in parts:
            users.setdefault(path, []).append(unit)

    # The tree without a mutant: built for every stage in use, and run, which
    # has to pass and tells how long a run may take.
    kinds = sorted({stage[0] for mutant in selected for stage in mutant.stages})
    with concurrent.futures.ThreadPoolExecutor(max_workers=arguments.jobs) as pool:
        jobs = [(kind, unit) for kind in kinds for unit in units]
        for error in pool.map(lambda job: compile_unit(base(), job[0], job[1]), jobs):
            if error:
                sys.exit("without a mutant: " + error)
        for kind in kinds:
            error = link(base(), kind, [object_name(kind, unit) for unit in units])
            if error:
                sys.exit("without a mutant: " + error)

        runs = sorted({(stage, mutant.suites) for mutant in selected for stage in mutant.stages},
                      key=str)

        def unchanged(run):
            directory = base("run_%s_%s_%s" % (run[0][0], run[0][1], run[1]))
            os.makedirs(directory)
            os.symlink(base("test_" + run[0][0]), os.path.join(directory, "test_" + run[0][0]))
            start = time.monotonic()
            failure = execute(directory, run[0], run[1], sde, UNCHANGED_LIMIT)
            return failure, time.monotonic() - start

        limits = {}
        for run, (failure, seconds) in zip(runs, pool.map(unchanged, runs)):
            if failure:
                sys.exit("without a mutant, %s, suites '%s': %s" % (label(run[0]), run[1],
                                                                    failure))
            limits[run] = 4 * seconds + 30

    def run_mutant(index):
        mutant = selected[index]
        directory = os.path.join(work, "m%05d" % index)
        try:
            mutated = mutant.change(source(mutant.path))
        except (KeyError, IndexError) as error:
            return "INVALID: text not found: %r" % (error,)
        if mutated == source(mutant.path):
            return "INVALID: no change"
        # The tree, with the one file that differs.
        shutil.rmtree(directory, ignore_errors=True)
        for path in users:
            os.makedirs(os.path.join(directory, os.path.dirname(path)), exist_ok=True)
            if path != mutant.path:
                os.symlink(base(path), os.path.join(directory, path))
        with open(os.path.join(directory, mutant.path), "w", encoding="utf-8") as file:
            file.write(mutated)

        verdict = "PASSES"
        built = set()
        for stage in mutant.stages:
            kind = stage[0]
            if kind not in built:
                objects = []
                error = None
                for unit in units:
                    if unit in users[mutant.path] and tested(unit, mutant.suites):
                        error = error or compile_unit(directory, kind, unit)
                        objects.append(object_name(kind, unit))
                    else:
                        objects.append(base(object_name(kind, unit)))
                error = error or link(directory, kind, objects)
                if error:
                    verdict = "REJECTED: " + error
                    break
                built.add(kind)
            failure = execute(directory, stage, mutant.suites, sde, limits[stage, mutant.suites])
            if failure:
                verdict = "KILLED [%s]: %s" % (label(stage), failure)
                break
        shutil.rmtree(directory, ignore_errors=True)
        return verdict

    with concurrent.futures.ThreadPoolExecutor(max_workers=arguments.jobs) as pool:
        verdicts = list(pool.map(run_mutant, range(len(selected))))

    counts = {"killed": 0, "rejected": 0, "equivalent": 0, "wrong": 0}
    stages = {}
    for mutant, verdict in zip(selected, verdicts):
        shown = arguments.all
        if verdict.startswith("KILLED"):
            counts["killed"] += 1
            stage = verdict[verdict.index("[") + 1: verdict.index("]")]
            stages[stage] = stages.get(stage, 0) + 1
            if mutant.equivalent:
                counts["wrong"] += 1
                verdict += "  <-- was expected to pass: " + mutant.equivalent
                shown = True
        elif verdict.startswith("REJECTED"):
            counts["rejected"] += 1
        elif verdict == "PASSES" and mutant.equivalent:
            counts["equivalent"] += 1
            verdict = "passes, as expected: " + mutant.equivalent
            shown = True
        else:
            counts["wrong"] += 1
            shown = True
        if shown:
            print("%-22s %-92s %s" % (mutant.path, mutant.name, verdict))
    print("%d mutants: %d killed by the tests, %d rejected by the compiler, "
          "%d pass as expected, %d not as expected"
          % (len(selected), counts["killed"], counts["rejected"], counts["equivalent"],
             counts["wrong"]))
    print("killed by stage: " + ", ".join("%s %d" % item for item in sorted(stages.items())))
    if left_out:
        print("no emulator was given: the stages on other processors were left out")
    return 0 if counts["wrong"] == 0 else 1


if __name__ == "__main__":
    # The definitions of the mutants import this file by its name, and have
    # to find the same module there that runs. Nothing is left in the tree.
    sys.dont_write_bytecode = True
    sys.path.insert(0, TEST)
    import mutate

    sys.exit(mutate.main())
