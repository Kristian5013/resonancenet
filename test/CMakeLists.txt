# Everything that is not the product: tests, their known answers and
# benchmarks. They lie as the code lies in src: those of the files of src
# itself here, beside what serves all modules, and those of every other
# part in a directory of its name. A file is named by its module and by
# what it holds, with the same names for the same things in each module:
#
#   MODULE_tests.c     what the module offers
#   MODULE_parts.c     what lies inside it, which its callers do not see
#   MODULE_vectors.h   known answers, written by MODULE_vectors.py
#   MODULE_secrets.c   a program for Valgrind: no secret decides a jump
#   MODULE_faults.c    a program run by hand: what a card makes of a bad
#                      address
#   MODULE_bench.c     how fast the module is
#   MODULE_mutants.py  the defects that mutate.py puts into it for the
#                      tests to find

# A file of the tests is included by its path from the root of the
# repository, and a file of the code by its path from src.
add_compile_options("-iquote${PROJECT_SOURCE_DIR}")

set(test_sources
  main.c
  check.c
  crypto/bytes_tests.c
  crypto/chachapoly_parts.c
  crypto/chachapoly_tests.c
  crypto/cpu_tests.c
  crypto/keccak_tests.c
  engine/card_parts.c
  engine/card_tests.c
  engine/float32_parts.c
  engine/float32_tests.c
  engine/model_parts.c
  engine/model_tests.c
  engine/nvfp4_parts.c
  engine/nvfp4_tests.c
  corpus_tests.c
  tree_tests.c
)

# The tests look at what a function leaves on its stack by running it on a
# thread, whose stack they provide. And they take a logarithm and a root
# from the library of the system, for the loss of a model.
find_package(Threads REQUIRED)

# The tests run against the core as it is built for use, and against the
# core built as a single translation unit.
add_executable(test_resonancenet ${test_sources})
target_link_libraries(test_resonancenet PRIVATE resonancenet_core Threads::Threads m)
add_test(NAME resonancenet COMMAND test_resonancenet)

add_executable(test_resonancenet_onefile ${test_sources})
target_link_libraries(test_resonancenet_onefile PRIVATE
  resonancenet_core_onefile Threads::Threads m)
add_test(NAME resonancenet_onefile COMMAND test_resonancenet_onefile)

# The suites that work with graphics cards once more, with every card taken
# for one that runs programs in SPIR-V, and what computes such programs on
# the processor taken for a card. So these programs run on the cards that
# have programs of another kind as well, and on a machine without a card.
add_test(NAME resonancenet_spirv COMMAND test_resonancenet card nvfp4)
set_tests_properties(resonancenet_spirv PROPERTIES ENVIRONMENT "RESONANCENET_CARD_KINDS=6")

# Whether the code keeps its secrets out of jumps and addresses is a
# question for Valgrind, where it is installed with its header. Code that
# is built with the sanitizers does not run under it.
include(CheckIncludeFile)
find_program(VALGRIND valgrind)
check_include_file(valgrind/memcheck.h HAVE_VALGRIND_MEMCHECK)
if(VALGRIND AND HAVE_VALGRIND_MEMCHECK AND NOT CMAKE_C_FLAGS MATCHES "-fsanitize")
  add_executable(chachapoly_secrets crypto/chachapoly_secrets.c)
  target_link_libraries(chachapoly_secrets PRIVATE resonancenet_core)
  add_test(NAME chachapoly_secrets
    COMMAND ${VALGRIND} --quiet --error-exitcode=1 $<TARGET_FILE:chachapoly_secrets>)
endif()

# What becomes of the cards of a process whose program reads where a card
# has no memory, and whether a product on a card reads only its matrices.
# Every such fault goes into the log of the system, so no test asks: the
# programs are built, and run by hand.
foreach(module card nvfp4)
  add_executable(${module}_faults engine/${module}_faults.c)
  target_link_libraries(${module}_faults PRIVATE resonancenet_core)
endforeach()

add_executable(bench_resonancenet
  bench.c
  crypto/chachapoly_bench.c
  crypto/keccak_bench.c
  engine/float32_bench.c
  engine/model_bench.c
  engine/nvfp4_bench.c
  corpus_bench.c
  tree_bench.c
)
target_link_libraries(bench_resonancenet PRIVATE resonancenet_core)
