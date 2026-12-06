cmake_minimum_required(VERSION 3.20)
project(inkling_metal LANGUAGES C CXX OBJCXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# llama.cpp checkout + build: tokenizer, chat template, sampler, gguf reader, and the golden oracle
set(LLAMA_DIR $ENV{HOME}/inference-hillclimb/src/llama.cpp CACHE PATH "llama.cpp checkout")
set(LLAMA_LIB ${LLAMA_DIR}/build/bin)
set(LLAMA_INC ${LLAMA_DIR}/include ${LLAMA_DIR}/common ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/vendor)
set(CMAKE_BUILD_RPATH ${LLAMA_LIB})

function(link_llama tgt)
  target_include_directories(${tgt} PRIVATE ${LLAMA_INC})
  target_link_directories(${tgt} PRIVATE ${LLAMA_LIB})
  target_link_libraries(${tgt} PRIVATE llama llama-common ggml ggml-base)
endfunction()

add_executable(golden tools/golden.cpp)
link_llama(golden)

# shaders: ggml mat-vec kernels flattened (MIT, llama.cpp) + inkling kernels, compiled at runtime
set(INK_SHADER_DIR ${CMAKE_BINARY_DIR}/shaders)
add_custom_command(
  OUTPUT ${INK_SHADER_DIR}/ggml_mv.metal ${INK_SHADER_DIR}/inkling.metal
  COMMAND ${CMAKE_COMMAND} -E make_directory ${INK_SHADER_DIR}
  COMMAND bash ${CMAKE_SOURCE_DIR}/tools/flatten_ggml_metal.sh ${LLAMA_DIR} ${INK_SHADER_DIR}/ggml_mv.metal
  COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/kernels/inkling.metal ${INK_SHADER_DIR}/inkling.metal
  DEPENDS ${CMAKE_SOURCE_DIR}/kernels/inkling.metal ${CMAKE_SOURCE_DIR}/tools/flatten_ggml_metal.sh
  COMMENT "inkling shaders")
add_custom_target(ink_shaders ALL DEPENDS ${INK_SHADER_DIR}/ggml_mv.metal ${INK_SHADER_DIR}/inkling.metal)

add_library(inkling STATIC src/engine.mm)
target_include_directories(inkling PUBLIC src PRIVATE ${LLAMA_INC})
target_link_directories(inkling PUBLIC ${LLAMA_LIB})
target_link_libraries(inkling PUBLIC ggml-base "-framework Metal" "-framework Foundation" "-framework Accelerate")
target_compile_options(inkling PRIVATE -fobjc-arc -Wall -Wno-unused-function)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  target_compile_options(inkling PRIVATE -mcpu=apple-m1)
endif()
add_dependencies(inkling ink_shaders)

add_executable(ink-check tools/ink_check.mm)
target_link_libraries(ink-check PRIVATE inkling)
target_compile_definitions(ink-check PRIVATE INK_SHADER_DIR="${INK_SHADER_DIR}")

add_executable(ink-repack tools/ink_repack.mm)
target_link_libraries(ink-repack PRIVATE inkling)
link_llama(ink-repack)
target_compile_definitions(ink-repack PRIVATE INK_SHADER_DIR="${INK_SHADER_DIR}")
target_compile_options(ink-repack PRIVATE -fobjc-arc -Wall -Wno-unused-function)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  target_compile_options(ink-repack PRIVATE -mcpu=apple-m1)
endif()

add_executable(ioprobe tools/ioprobe.cpp)

add_executable(ink-spec-fit tools/ink_spec_fit.cpp)
target_include_directories(ink-spec-fit PRIVATE src ${LLAMA_INC})
target_link_directories(ink-spec-fit PRIVATE ${LLAMA_LIB})
target_link_libraries(ink-spec-fit PRIVATE ggml-base "-framework Accelerate")

add_executable(ink-tok tools/ink_tok.cpp)
link_llama(ink-tok)

add_executable(ink-vcfg-gen tools/ink_vcfg_gen.cpp)
target_include_directories(ink-vcfg-gen PRIVATE src)

add_executable(ink-server tools/ink_server.mm)
target_link_libraries(ink-server PRIVATE inkling)
link_llama(ink-server)
target_compile_definitions(ink-server PRIVATE INK_SHADER_DIR="${INK_SHADER_DIR}")
target_compile_options(ink-server PRIVATE -fobjc-arc -Wall -Wno-unused-function)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  target_compile_options(ink-server PRIVATE -mcpu=apple-m1)
endif()
