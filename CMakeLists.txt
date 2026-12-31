cmake_minimum_required(VERSION 3.25)

project(ResonanceNet
  VERSION 0.1.0
  DESCRIPTION "Training of a neural network by many machines, every contribution checked"
  HOMEPAGE_URL "https://resonancenet.org"
  LANGUAGES C
)

option(RESONANCENET_WERROR "Treat compiler warnings as errors" OFF)
option(RESONANCENET_GENERIC "Build only the code that every processor runs" OFF)

# ISO C23, without the compiler's dialect.
set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Assertions guard invariants that must hold in production as well, so no
# build type removes them.
foreach(config RELEASE RELWITHDEBINFO MINSIZEREL)
  string(REPLACE "-DNDEBUG" "" CMAKE_C_FLAGS_${config} "${CMAKE_C_FLAGS_${config}}")
endforeach()
string(REPLACE "-O3" "-O2" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")

add_compile_options(
  -Wall
  -Wextra
  -Wpedantic
  -Wcast-qual
  -Wconversion
  -Wdouble-promotion
  -Wformat=2
  -Wmissing-prototypes
  -Wnull-dereference
  -Wshadow
  -Wstrict-prototypes
  -Wundef
  -Wvla
)
if(RESONANCENET_WERROR)
  add_compile_options(-Werror)
endif()

# A generic build leaves out the code written for one architecture. What
# remains is what every other architecture runs, so this is how that code
# is built and tested on a machine of an architecture that has its own.
if(RESONANCENET_GENERIC)
  add_compile_definitions(CPU_GENERIC)
endif()

# The code lies in src. What names the data of a run is the files of that
# directory itself: the tree of digests and the corpus. Beside them is a
# directory for each other part: crypto, and engine, which trains the
# model and runs it. The engine has a back end for each kind of processor,
# and each of these a directory of its own there: cpu, cuda and vulkan.
# Sources are listed one by one, by their paths in src, so a file is never
# built by accident or left out without notice.
#
# No file is compiled for an instruction set beyond the baseline of the
# target. Code that needs more says so function by function, in the source,
# and runs only after cpu_features() allows it.

# The core: everything that computes. It reaches outside the process for
# one thing, a graphics card, through the library of the card's driver,
# which is opened while the program runs where there is one.
set(core_sources
  crypto/chachapoly.c
  crypto/cpu.c
  crypto/keccak.c
  engine/card.c
  engine/card_code.c
  engine/float32.c
  engine/float32_card.c
  engine/model.c
  engine/model_card.c
  engine/nvfp4.c
  engine/nvfp4_card.c
  engine/cpu/nvfp4_avx2.c
  engine/cuda/driver.c
  engine/cuda/nvfp4.c
  engine/cuda/ptx.c
  engine/vulkan/driver.c
  engine/vulkan/nvfp4.c
  engine/vulkan/spirv.c
  corpus.c
  tree.c
)
list(TRANSFORM core_sources PREPEND src/ OUTPUT_VARIABLE core_files)

# A file is included by its path from src, wherever the file that includes
# it lies. The paths are followed through -iquote, which serves
# #include "..." only, so a header here never stands in for a system header
# of the same name.
set(core_headers "-iquote${PROJECT_SOURCE_DIR}/src")

# What opens a library while the program runs is a library itself on some
# systems.
add_library(resonancenet_core STATIC ${core_files})
target_compile_options(resonancenet_core PUBLIC ${core_headers})
target_link_libraries(resonancenet_core PUBLIC ${CMAKE_DL_LIBS})

# The core again, as a single translation unit. It may later be released
# in that form, as SQLite is, which needs every name at file scope to be
# unique across all of it; building it this way keeps that true.
# The files of the core that call the system say at their top which of
# its interfaces they use, those of POSIX.1-2008, and the headers of the
# system want to be told before the first of them is read: here that is
# the top of the unit.
set(onefile "#define _POSIX_C_SOURCE 200809L\n")
foreach(source IN LISTS core_sources)
  string(APPEND onefile "#include \"${source}\"\n")
endforeach()
file(CONFIGURE OUTPUT core_onefile.c CONTENT "${onefile}" @ONLY)

add_library(resonancenet_core_onefile STATIC ${CMAKE_CURRENT_BINARY_DIR}/core_onefile.c)
target_compile_options(resonancenet_core_onefile PUBLIC ${core_headers})
target_link_libraries(resonancenet_core_onefile PUBLIC ${CMAKE_DL_LIBS})

enable_testing()

add_subdirectory(test)
