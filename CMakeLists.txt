cmake_minimum_required(VERSION 3.20)
project(smol_metal LANGUAGES C CXX OBJCXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# llama.cpp checkout + build (provides libggml-base, libllama, libllama-common, and ggml Metal kernels)
set(LLAMA_DIR $ENV{HOME}/inference-hillclimb/src/llama.cpp CACHE PATH "llama.cpp checkout")
if(EXISTS "${LLAMA_DIR}/build/bin")
  set(LLAMA_LIB ${LLAMA_DIR}/build/bin)
elseif(EXISTS "/opt/homebrew/lib")
  set(LLAMA_LIB /opt/homebrew/lib)
else()
  set(LLAMA_LIB ${LLAMA_DIR}/build/bin)
endif()
set(LLAMA_INC ${LLAMA_DIR}/include ${LLAMA_DIR}/common ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/vendor)
set(CMAKE_BUILD_RPATH ${LLAMA_LIB})

set(SMOL_SHADER_DIR ${CMAKE_BINARY_DIR}/shaders)
add_custom_command(
  OUTPUT
    ${SMOL_SHADER_DIR}/ggml_mv.metal
    ${SMOL_SHADER_DIR}/smol_common.metal
    ${SMOL_SHADER_DIR}/qwen4exp.metal
    ${SMOL_SHADER_DIR}/inkling2.metal
  COMMAND ${CMAKE_COMMAND} -E make_directory ${SMOL_SHADER_DIR}
  COMMAND bash ${CMAKE_SOURCE_DIR}/tools/flatten_ggml_metal.sh ${LLAMA_DIR} ${SMOL_SHADER_DIR}/ggml_mv.metal
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/kernels/smol_common.metal ${SMOL_SHADER_DIR}/smol_common.metal
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/kernels/qwen4exp.metal    ${SMOL_SHADER_DIR}/qwen4exp.metal
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/kernels/inkling2.metal    ${SMOL_SHADER_DIR}/inkling2.metal
  DEPENDS
    ${CMAKE_SOURCE_DIR}/kernels/smol_common.metal
    ${CMAKE_SOURCE_DIR}/kernels/qwen4exp.metal
    ${CMAKE_SOURCE_DIR}/kernels/inkling2.metal
    ${CMAKE_SOURCE_DIR}/tools/flatten_ggml_metal.sh
  COMMENT "smol-metal shaders")
add_custom_target(smol_shaders ALL DEPENDS
  ${SMOL_SHADER_DIR}/ggml_mv.metal
  ${SMOL_SHADER_DIR}/smol_common.metal
  ${SMOL_SHADER_DIR}/qwen4exp.metal
  ${SMOL_SHADER_DIR}/inkling2.metal)

add_library(smol_metal STATIC
  src/core/engine.mm
  src/archs/qwen4exp/qwen4exp_backend.mm
  src/archs/inkling2/ink_engine.mm
  src/archs/inkling2/inkling2_backend.mm
)
target_include_directories(smol_metal
  PUBLIC  include
  PRIVATE src src/archs/inkling2 ${LLAMA_INC})
target_link_directories(smol_metal PUBLIC ${LLAMA_LIB})
target_link_libraries(smol_metal PUBLIC ggml-base "-framework Metal" "-framework Foundation" "-framework Accelerate")
target_compile_options(smol_metal PRIVATE -fobjc-arc -Wall -Wno-unused-function)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  target_compile_options(smol_metal PRIVATE -mcpu=apple-m1)
endif()
add_dependencies(smol_metal smol_shaders)

add_executable(smol-inspect tools/smol_inspect.cpp)
target_include_directories(smol-inspect PRIVATE include src ${LLAMA_INC})
target_link_libraries(smol-inspect PRIVATE smol_metal)

add_executable(smol-check tools/smol_check.mm)
target_include_directories(smol-check PRIVATE include ${LLAMA_INC})
target_link_libraries(smol-check PRIVATE smol_metal)
target_compile_definitions(smol-check PRIVATE SMOL_SHADER_DIR="${SMOL_SHADER_DIR}")
target_compile_options(smol-check PRIVATE -fobjc-arc -Wall -Wno-unused-function)

add_executable(smol-server tools/smol_server.mm)
target_include_directories(smol-server PRIVATE include ${LLAMA_INC})
target_link_libraries(smol-server PRIVATE smol_metal llama llama-common ggml ggml-base)
target_compile_definitions(smol-server PRIVATE SMOL_SHADER_DIR="${SMOL_SHADER_DIR}")
target_compile_options(smol-server PRIVATE -fobjc-arc -Wall -Wno-unused-function)

add_executable(smol-scan tools/smol_scan.mm)
target_include_directories(smol-scan PRIVATE include src ${LLAMA_INC})
target_link_libraries(smol-scan PRIVATE smol_metal)
target_compile_options(smol-scan PRIVATE -fobjc-arc -Wall -Wno-unused-function)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  target_compile_options(smol-scan PRIVATE -mcpu=apple-m1)
endif()

add_executable(smol-bench tools/smol_bench.mm)
target_include_directories(smol-bench PRIVATE include ${LLAMA_INC})
target_link_libraries(smol-bench PRIVATE smol_metal llama llama-common ggml ggml-base)
target_compile_definitions(smol-bench PRIVATE SMOL_SHADER_DIR="${SMOL_SHADER_DIR}")
target_compile_options(smol-bench PRIVATE -fobjc-arc -Wall -Wno-unused-function)

add_executable(smol-repack tools/smol_repack.mm)
target_include_directories(smol-repack PRIVATE include src ${LLAMA_INC})
target_link_libraries(smol-repack PRIVATE smol_metal)
target_compile_options(smol-repack PRIVATE -fobjc-arc -Wall -Wno-unused-function)
