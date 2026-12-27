cmake_minimum_required(VERSION 3.24)
project(pauli_metal VERSION 0.2.0 LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

option(PAULI_METAL_BUILD_TESTS "Build C++20 unit tests" ON)
option(PAULI_METAL_BUILD_PYTHON "Build nanobind Python module" OFF)

add_library(pauli_ir INTERFACE)
target_include_directories(pauli_ir INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
)
target_compile_features(pauli_ir INTERFACE cxx_std_20)

add_library(pauli_cpu STATIC cpp/src/cpu/cpu_engine.cpp)
target_link_libraries(pauli_cpu PUBLIC pauli_ir)
set_target_properties(pauli_cpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(pauli_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror)

# Native Apple Metal shader compilation (.metallib) + embedded MSL source fallback.
set(METAL_SRC_FILE "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/metal/shaders/pauli_kernels.metal")
set(METAL_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(METAL_GEN_HDR "${METAL_GEN_DIR}/pauli_kernels_source.hpp")
set(METAL_AIR_FILE "${CMAKE_CURRENT_BINARY_DIR}/pauli_kernels.air")
set(METAL_LIB_FILE "${CMAKE_CURRENT_BINARY_DIR}/pauli_kernels.metallib")

file(MAKE_DIRECTORY "${METAL_GEN_DIR}")

add_custom_command(
  OUTPUT "${METAL_GEN_HDR}"
  COMMAND ${CMAKE_COMMAND}
    -DINPUT_FILE=${METAL_SRC_FILE}
    -DOUTPUT_FILE=${METAL_GEN_HDR}
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake"
  DEPENDS "${METAL_SRC_FILE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake"
  COMMENT "Embedding Metal shader source fallback"
)

add_custom_command(
  OUTPUT "${METAL_AIR_FILE}"
  COMMAND xcrun -sdk macosx metal -std=metal3.1 -O2 -Wall -Wextra -Werror -c "${METAL_SRC_FILE}" -o "${METAL_AIR_FILE}"
  DEPENDS "${METAL_SRC_FILE}"
  COMMENT "Compiling pauli_kernels.metal -> pauli_kernels.air"
)

add_custom_command(
  OUTPUT "${METAL_LIB_FILE}"
  COMMAND xcrun -sdk macosx metallib "${METAL_AIR_FILE}" -o "${METAL_LIB_FILE}"
  DEPENDS "${METAL_AIR_FILE}"
  COMMENT "Linking pauli_kernels.metallib"
)

add_custom_target(pauli_metallib ALL DEPENDS "${METAL_LIB_FILE}" "${METAL_GEN_HDR}")

add_library(pauli_metal_gpu STATIC cpp/src/metal/metal_engine.mm "${METAL_GEN_HDR}")
add_dependencies(pauli_metal_gpu pauli_metallib)
target_include_directories(pauli_metal_gpu PRIVATE "${METAL_GEN_DIR}")
target_link_libraries(pauli_metal_gpu PUBLIC pauli_cpu "-framework Metal" "-framework Foundation")
set_target_properties(pauli_metal_gpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(pauli_metal_gpu PRIVATE -fobjc-arc -Wall -Wextra -Werror)

if(PAULI_METAL_BUILD_TESTS)
  enable_testing()

  add_executable(test_ir tests/test_ir.cpp)
  target_link_libraries(test_ir PRIVATE pauli_ir)
  target_compile_options(test_ir PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME test_ir COMMAND test_ir)

  add_executable(test_cpu tests/test_cpu.cpp)
  target_link_libraries(test_cpu PRIVATE pauli_cpu)
  target_compile_options(test_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME test_cpu COMMAND test_cpu)

  add_executable(test_metal tests/test_metal.cpp)
  target_link_libraries(test_metal PRIVATE pauli_metal_gpu)
  target_compile_options(test_metal PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME test_metal COMMAND test_metal)
endif()

if(PAULI_METAL_BUILD_PYTHON)
  find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR
  )
  list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(_core NB_STATIC python/_bindings.cpp)
  target_link_libraries(_core PRIVATE pauli_metal_gpu)
  target_compile_options(_core PRIVATE -Wall -Wextra -Wpedantic -Werror)
  install(TARGETS _core LIBRARY DESTINATION pauli_metal)
  install(FILES "${METAL_LIB_FILE}" DESTINATION pauli_metal)
endif()
