cmake_minimum_required(VERSION 3.24)
project(HeavyMetal LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT APPLE)
    message(FATAL_ERROR "HeavyMetal targets Apple Silicon (Metal 4.1).")
endif()

option(HM_ENABLE_TESTS "Build HeavyMetal unit & Metal verification tests" ON)

# Compiler flags tuned for Apple Silicon (M5 Max / arm64)
add_compile_options(
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter
    -fno-math-errno
)

# Locate Metal 4.1 compiler tools
find_program(XCRUN_EXECUTABLE xcrun REQUIRED)

# Compile all .metal shaders with -std=metal4.1 into a single heavymetal.metallib
set(HM_METAL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/dequant_verify.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine1_moe.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine2_dense.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine3_micro_gdn.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine4_qsa_ple.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/trellis_kv.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine5_vision.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mtp_batch.metal
)
set(HM_METAL_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common.metal
)

set(HM_AIR_FILES "")
foreach(METAL_SRC ${HM_METAL_SOURCES})
    get_filename_component(METAL_NAME ${METAL_SRC} NAME_WE)
    set(AIR_OUT "${CMAKE_CURRENT_BINARY_DIR}/metal/${METAL_NAME}.air")
    add_custom_command(
        OUTPUT ${AIR_OUT}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/metal"
        COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metal -std=metal4.1 -O2
                -I "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels"
                -c "${METAL_SRC}" -o "${AIR_OUT}"
        DEPENDS "${METAL_SRC}" ${HM_METAL_HEADERS}
        COMMENT "Compiling Metal 4.1 shader: ${METAL_NAME}.metal"
        VERBATIM
    )
    list(APPEND HM_AIR_FILES ${AIR_OUT})
endforeach()

set(HM_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/heavymetal.metallib")
add_custom_command(
    OUTPUT ${HM_METALLIB}
    COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metallib ${HM_AIR_FILES} -o "${HM_METALLIB}"
    DEPENDS ${HM_AIR_FILES}
    COMMENT "Linking Metal 4.1 library: heavymetal.metallib"
    VERBATIM
)
add_custom_target(hm_metallib ALL DEPENDS ${HM_METALLIB})

# Core C++20 library (format, JSON, quantizer, safetensors, tokenizer, BLAKE3, 2-tier PrefixCache, Scheduler, OpenAI HTTP/SSE)
add_library(hm_core STATIC
    src/core/json.cpp
    src/core/hmq_format.cpp
    src/core/model_spec.cpp
    src/core/safetensors.cpp
    src/core/blake3.cpp
    src/core/prefix_cache.cpp
    src/convert/converter.cpp
    src/tokenizer/tokenizer.cpp
    src/runtime/scheduler.cpp
    src/server/chat_template.cpp
    src/server/http_server.cpp
)
target_include_directories(hm_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
find_package(Threads REQUIRED)
target_link_libraries(hm_core PUBLIC Threads::Threads)

# Metal 4.1 Objective-C++ runtime, all 5 engines, MTP3, Qwen4Engine & Server Backend
add_library(hm_metal STATIC
    src/metal/metal_context.mm
    src/metal/loader.mm
    src/metal/kernels.mm
    src/metal/qsa_ple.mm
    src/metal/trellis_kv.mm
    src/metal/vision.mm
    src/runtime/mtp3.mm
    src/runtime/engine.mm
    src/runtime/server_backend.mm
)
target_include_directories(hm_metal PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(hm_metal PRIVATE -fobjc-arc)
target_compile_definitions(hm_metal PUBLIC
    HM_DEFAULT_METALLIB_PATH="${HM_METALLIB}"
)
target_link_libraries(hm_metal PUBLIC
    hm_core
    "-framework Foundation"
    "-framework Metal"
    "-framework ImageIO"
    "-framework CoreGraphics"
)
add_dependencies(hm_metal hm_metallib)

# CLI tools
add_executable(hm-convert tools/hm_convert.cpp)
target_link_libraries(hm-convert PRIVATE hm_core)

add_executable(hm-inspect tools/hm_inspect.cpp)
target_link_libraries(hm-inspect PRIVATE hm_metal)

add_executable(hm-generate tools/hm_generate.cpp)
target_link_libraries(hm-generate PRIVATE hm_metal)

add_executable(hm-serve tools/hm_serve.cpp)
target_link_libraries(hm-serve PRIVATE hm_metal)

add_executable(bench_e2e_heavymetal tests/bench_e2e_heavymetal.cpp)
target_link_libraries(bench_e2e_heavymetal PRIVATE hm_metal)

# Tests
if(HM_ENABLE_TESTS)
    enable_testing()

    add_executable(test_quant tests/test_quant.cpp)
    target_link_libraries(test_quant PRIVATE hm_core)
    add_test(NAME test_quant COMMAND test_quant)

    add_executable(test_tokenizer tests/test_tokenizer.cpp)
    target_link_libraries(test_tokenizer PRIVATE hm_core)
    add_test(NAME test_tokenizer COMMAND test_tokenizer)

    add_executable(test_prefix_cache tests/test_prefix_cache.cpp)
    target_link_libraries(test_prefix_cache PRIVATE hm_core)
    add_test(NAME test_prefix_cache COMMAND test_prefix_cache)

    add_executable(test_metal_dequant tests/test_metal_dequant.mm)
    target_compile_options(test_metal_dequant PRIVATE -fobjc-arc)
    target_link_libraries(test_metal_dequant PRIVATE hm_metal)
    add_test(NAME test_metal_dequant COMMAND test_metal_dequant)

    add_executable(test_m1_kernels tests/test_m1_kernels.mm)
    target_compile_options(test_m1_kernels PRIVATE -fobjc-arc)
    target_link_libraries(test_m1_kernels PRIVATE hm_metal)
    add_test(NAME test_m1_kernels COMMAND test_m1_kernels)

    add_executable(test_qsa_ple tests/test_qsa_ple.mm)
    target_compile_options(test_qsa_ple PRIVATE -fobjc-arc)
    target_link_libraries(test_qsa_ple PRIVATE hm_metal)
    add_test(NAME test_qsa_ple COMMAND test_qsa_ple)

    add_executable(test_trellis_kv tests/test_trellis_kv.mm)
    target_compile_options(test_trellis_kv PRIVATE -fobjc-arc)
    target_link_libraries(test_trellis_kv PRIVATE hm_metal)
    add_test(NAME test_trellis_kv COMMAND test_trellis_kv)

    add_executable(test_vision tests/test_vision.mm)
    target_compile_options(test_vision PRIVATE -fobjc-arc)
    target_link_libraries(test_vision PRIVATE hm_metal)
    add_test(NAME test_vision COMMAND test_vision)

    add_executable(test_server_protocol tests/test_server_protocol.cpp)
    target_link_libraries(test_server_protocol PRIVATE hm_core)
    add_test(NAME test_server_protocol COMMAND test_server_protocol)

    add_executable(test_mtp3_scheduler tests/test_mtp3_scheduler.mm)
    target_compile_options(test_mtp3_scheduler PRIVATE -fobjc-arc)
    target_link_libraries(test_mtp3_scheduler PRIVATE hm_metal)
    add_test(NAME test_mtp3_scheduler COMMAND test_mtp3_scheduler)
endif()
