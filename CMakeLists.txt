cmake_minimum_required(VERSION 3.20)
project(upsampler VERSION 2.1.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(UPSAMPLER_ARCH_FLAGS "-march=native" CACHE STRING "Target CPU architecture flags")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${UPSAMPLER_ARCH_FLAGS}")
set(CMAKE_C_FLAGS_RELEASE "-O3 ${UPSAMPLER_ARCH_FLAGS}")

find_package(PkgConfig REQUIRED)
pkg_check_modules(SNDFILE REQUIRED IMPORTED_TARGET sndfile)
# libFLAC >= 1.4.0 is required for RFC 9639 20-bit STREAMINFO sample rates up to 1,048,575 Hz (16x) and 32-bit int PCM.
pkg_check_modules(FLAC REQUIRED IMPORTED_TARGET flac>=1.4.0)
pkg_check_modules(TAGLIB REQUIRED IMPORTED_TARGET taglib)
find_package(Threads REQUIRED)

include(FetchContent)
set(CLI11_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CLI11_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CLI11_PRECOMPILED OFF CACHE BOOL "" FORCE)
FetchContent_Declare(CLI11
  GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
  GIT_TAG v2.4.2)
FetchContent_Declare(tomlplusplus
  GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
  GIT_TAG v3.4.0)
set(WAVPACK_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(WAVPACK_BUILD_COOLEDIT_PLUGIN OFF CACHE BOOL "" FORCE)
set(WAVPACK_BUILD_WINAMP_PLUGIN OFF CACHE BOOL "" FORCE)
set(WAVPACK_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(WAVPACK_ENABLE_LIBCRYPTO OFF CACHE BOOL "" FORCE)
set(WAVPACK_ENABLE_ASM OFF CACHE BOOL "" FORCE)
set(WAVPACK_INSTALL_CMAKE_MODULE OFF CACHE BOOL "" FORCE)
set(WAVPACK_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
set(WAVPACK_INSTALL_PKGCONFIG_MODULE OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(wavpack
  GIT_REPOSITORY https://github.com/dbry/WavPack.git
  GIT_TAG 5.7.0)
FetchContent_MakeAvailable(CLI11 tomlplusplus wavpack)

add_library(upsampler_core STATIC
  src/util.cpp
  src/config.cpp
  src/dd_fft.cpp
  src/kernel.cpp
  src/adaptive_detector.cpp
  src/adaptive_filter.cpp
  src/profile_analyzer.cpp
  src/fir_engine.cpp
  src/upols_backend.cpp
  src/upsample.cpp
  src/dsd.cpp
  src/audio_io.cpp
  src/tags.cpp
  src/flac_writer.cpp
  src/album.cpp)
target_include_directories(upsampler_core PUBLIC src)
target_link_libraries(upsampler_core PUBLIC
  PkgConfig::SNDFILE PkgConfig::FLAC PkgConfig::TAGLIB
  WavPack::WavPack
  tomlplusplus::tomlplusplus Threads::Threads)
target_compile_options(upsampler_core PRIVATE -Wall -Wextra -ffp-contract=off)

if(WIN32)
  set(UPSAMPLER_WIN_RC packaging/upsampler.rc)
endif()

add_executable(upsampler src/main.cpp ${UPSAMPLER_WIN_RC})
target_link_libraries(upsampler PRIVATE upsampler_core CLI11::CLI11)

enable_testing()
add_executable(upsampler_tests tests/test_main.cpp ${UPSAMPLER_WIN_RC})
target_link_libraries(upsampler_tests PRIVATE upsampler_core)
target_compile_options(upsampler_tests PRIVATE -ffp-contract=off)
add_test(NAME upsampler_tests COMMAND upsampler_tests)
