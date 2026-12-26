cmake_minimum_required(VERSION 3.24)
project(HeavyMetal VERSION 0.4.0 LANGUAGES CXX OBJCXX ASM)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)

if(NOT APPLE)
    message(FATAL_ERROR "HeavyMetal targets Apple Silicon (Metal 4.1).")
endif()

option(HM_ENABLE_TESTS "Build HeavyMetal unit & Metal verification tests" ON)
option(HM_BUILD_MENUBAR "Build native macOS HeavyMetalBar.app menu bar app" OFF)

# Compiler flags tuned for Apple Silicon (M5 Max / arm64)
add_compile_options(
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter
    -fno-math-errno
)

# Locate Metal 4.1 compiler tools and verify SDK support upfront
find_program(XCRUN_EXECUTABLE xcrun REQUIRED)
set(_HM_METAL_PROBE_SRC "${CMAKE_CURRENT_BINARY_DIR}/_metal41_probe.metal")
set(_HM_METAL_PROBE_AIR "${CMAKE_CURRENT_BINARY_DIR}/_metal41_probe.air")
file(WRITE "${_HM_METAL_PROBE_SRC}" "#include <metal_stdlib>\nkernel void _hm_probe() {}\n")
execute_process(
    COMMAND ${XCRUN_EXECUTABLE} -sdk macosx metal -std=metal4.1 -c "${_HM_METAL_PROBE_SRC}" -o "${_HM_METAL_PROBE_AIR}"
    RESULT_VARIABLE _HM_METAL41_RC
    OUTPUT_QUIET
    ERROR_VARIABLE _HM_METAL41_ERR
)
file(REMOVE "${_HM_METAL_PROBE_SRC}" "${_HM_METAL_PROBE_AIR}")
if(NOT _HM_METAL41_RC EQUAL 0)
    message(FATAL_ERROR
        "HeavyMetal requires Apple Silicon with Metal 4.1 toolchain support (macOS 26+ / Xcode 26+ SDK).\n"
        "Probe command `xcrun -sdk macosx metal -std=metal4.1` failed:\n${_HM_METAL41_ERR}"
    )
endif()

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
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine6_bailing.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine6_bailing_flashmla.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine6_bailing_mla_w4.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine6_bailing_mla_w5.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine6_bailing_prefill_w3.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine6_bailing_decode_w3.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine6_bailing_decode_w5.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine7_dory.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/engine8_nemochonk.metal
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

# Embed heavymetal.metallib directly into Mach-O __TEXT,__const so installed binaries are standalone
set(HM_EMBEDDED_METALLIB_ASM "${CMAKE_CURRENT_BINARY_DIR}/embedded_metallib.S")
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/embedded_metallib.S.in
    ${HM_EMBEDDED_METALLIB_ASM}
    @ONLY
)
set_source_files_properties(
    ${HM_EMBEDDED_METALLIB_ASM}
    PROPERTIES OBJECT_DEPENDS "${HM_METALLIB}"
)

# Core C++20 library (format, JSON, logging, config, service, quantizer, safetensors, tokenizer, BLAKE3, 2-tier PrefixCache, Scheduler, OpenAI HTTP/SSE)
add_library(hm_core STATIC
    src/core/json.cpp
    src/core/logging.cpp
    src/core/config.cpp
    src/core/service.cpp
    src/core/cache_admin.cpp
    src/core/auto_router.cpp
    src/core/model_pull.cpp
    src/core/structured_output.cpp
    src/core/jev_engine.cpp
    src/core/hmq_format.cpp
    src/core/model_spec.cpp
    src/core/safetensors.cpp
    src/core/blake3.cpp
    src/core/prefix_cache.cpp
    src/convert/converter.cpp
    src/convert/bailing_converter.cpp
    src/convert/dory_converter.cpp
    src/convert/nemochonk_converter.cpp
    src/tokenizer/tokenizer.cpp
    src/tokenizer/bailing_tokenizer.cpp
    src/tokenizer/tekken_tokenizer.cpp
    src/vision/pixtral_preprocess.cpp
    src/runtime/scheduler.cpp
    src/server/chat_template.cpp
    src/server/anthropic_api.cpp
    src/server/http_server.cpp
)
target_include_directories(hm_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(hm_core PUBLIC
    HM_VERSION_STRING="${PROJECT_VERSION}"
)
find_package(Threads REQUIRED)
target_link_libraries(hm_core PUBLIC
    Threads::Threads
    "-framework CoreFoundation"
    "-framework ImageIO"
    "-framework CoreGraphics"
)

# Metal 4.1 Objective-C++ runtime, all 6 engines, MTP3, Multi-Model Manager & Server Backends
add_library(hm_metal STATIC
    ${HM_EMBEDDED_METALLIB_ASM}
    src/metal/metal_context.mm
    src/metal/power_monitor.mm
    src/metal/loader.mm
    src/metal/kernels.mm
    src/metal/bailing_kernels.mm
    src/metal/dory_kernels.mm
    src/metal/nemochonk_kernels.mm
    src/metal/qsa_ple.mm
    src/metal/trellis_kv.mm
    src/metal/vision.mm
    src/runtime/mtp3.mm
    src/runtime/engine.mm
    src/runtime/bailing_engine.mm
    src/runtime/dory_engine.mm
    src/runtime/nemochonk_engine.mm
    src/runtime/server_backend.mm
    src/runtime/bailing_server_backend.mm
    src/runtime/dory_server_backend.mm
    src/runtime/nemochonk_server_backend.mm
    src/runtime/model_manager.mm
    src/runtime/serve_runner.cpp
    src/runtime/generate_runner.cpp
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
    "-framework IOKit"
)
add_dependencies(hm_metal hm_metallib)

# Unified CLI + standalone CLI tools
add_executable(hm tools/hm_cli.cpp)
target_link_libraries(hm PRIVATE hm_metal)

add_executable(hm-convert tools/hm_convert.cpp)
target_link_libraries(hm-convert PRIVATE hm_core)

add_executable(hm-inspect tools/hm_inspect.cpp)
target_link_libraries(hm-inspect PRIVATE hm_metal)

add_executable(hm-generate tools/hm_generate.cpp)
target_link_libraries(hm-generate PRIVATE hm_metal)

add_executable(hm-serve tools/hm_serve.cpp)
target_link_libraries(hm-serve PRIVATE hm_metal)

# Optional native macOS Menu Bar app (HeavyMetalBar.app)
if(HM_BUILD_MENUBAR)
    set(HM_MENUBAR_APP "${CMAKE_CURRENT_BINARY_DIR}/HeavyMetalBar.app")
    add_custom_command(
        OUTPUT "${HM_MENUBAR_APP}/Contents/MacOS/HeavyMetalBar"
        COMMAND /usr/bin/env bash "${CMAKE_CURRENT_SOURCE_DIR}/macos/HeavyMetalBar/build_app.sh" "${HM_MENUBAR_APP}"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/macos/HeavyMetalBar/HeavyMetalBar.swift"
            "${CMAKE_CURRENT_SOURCE_DIR}/macos/HeavyMetalBar/Info.plist"
            "${CMAKE_CURRENT_SOURCE_DIR}/macos/HeavyMetalBar/build_app.sh"
        COMMENT "Building native macOS Menu Bar app: HeavyMetalBar.app"
        VERBATIM
    )
    add_custom_target(hm_menubar ALL DEPENDS "${HM_MENUBAR_APP}/Contents/MacOS/HeavyMetalBar")
endif()

# Standard install targets (works with ~/.local, /usr/local, or Homebrew prefix)
install(TARGETS hm hm-serve hm-convert hm-generate hm-inspect
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(FILES ${HM_METALLIB}
    DESTINATION ${CMAKE_INSTALL_DATADIR}/heavymetal
)

add_executable(bench_e2e_heavymetal tests/bench_e2e_heavymetal.cpp)
target_link_libraries(bench_e2e_heavymetal PRIVATE hm_metal)

add_executable(bench_edge0_bailing tests/bench_edge0_bailing.mm)
target_compile_options(bench_edge0_bailing PRIVATE -fobjc-arc)
target_link_libraries(bench_edge0_bailing PRIVATE hm_metal)

add_executable(bench_dory tests/bench_dory.mm)
target_compile_options(bench_dory PRIVATE -fobjc-arc)
target_link_libraries(bench_dory PRIVATE hm_metal)

add_executable(bench_nemochonk tests/bench_nemochonk.mm)
target_compile_options(bench_nemochonk PRIVATE -fobjc-arc)
target_link_libraries(bench_nemochonk PRIVATE hm_metal)

# Tests
if(HM_ENABLE_TESTS)
    enable_testing()

    add_executable(test_quant tests/test_quant.cpp)
    target_link_libraries(test_quant PRIVATE hm_core)
    add_test(NAME test_quant COMMAND test_quant)

    add_executable(test_tokenizer tests/test_tokenizer.cpp)
    target_link_libraries(test_tokenizer PRIVATE hm_core)
    add_test(NAME test_tokenizer COMMAND test_tokenizer)

    add_executable(test_bailing_tokenizer tests/test_bailing_tokenizer.cpp)
    target_link_libraries(test_bailing_tokenizer PRIVATE hm_core)
    add_test(NAME test_bailing_tokenizer COMMAND test_bailing_tokenizer)

    add_executable(test_dory_tokenizer tests/test_dory_tokenizer.cpp)
    target_link_libraries(test_dory_tokenizer PRIVATE hm_core)
    add_test(NAME test_dory_tokenizer COMMAND test_dory_tokenizer)

    add_executable(test_nemochonk_tokenizer tests/test_nemochonk_tokenizer.cpp)
    target_link_libraries(test_nemochonk_tokenizer PRIVATE hm_core)
    add_test(NAME test_nemochonk_tokenizer COMMAND test_nemochonk_tokenizer)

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

    add_executable(test_bailing_kernels tests/test_bailing_kernels.mm)
    target_compile_options(test_bailing_kernels PRIVATE -fobjc-arc)
    target_link_libraries(test_bailing_kernels PRIVATE hm_metal)
    add_test(NAME test_bailing_kernels COMMAND test_bailing_kernels)

    add_executable(test_dory_kernels tests/test_dory_kernels.mm)
    target_compile_options(test_dory_kernels PRIVATE -fobjc-arc)
    target_link_libraries(test_dory_kernels PRIVATE hm_metal)
    add_test(NAME test_dory_kernels COMMAND test_dory_kernels)

    add_executable(test_nemochonk_kernels tests/test_nemochonk_kernels.mm)
    target_compile_options(test_nemochonk_kernels PRIVATE -fobjc-arc)
    target_link_libraries(test_nemochonk_kernels PRIVATE hm_metal)
    add_test(NAME test_nemochonk_kernels COMMAND test_nemochonk_kernels)

    add_executable(test_dory_integration tests/test_dory_integration.cpp)
    target_link_libraries(test_dory_integration PRIVATE hm_core)
    add_test(NAME test_dory_integration COMMAND test_dory_integration)

    add_executable(test_dory_server_live tests/test_dory_server_live.mm)
    target_compile_options(test_dory_server_live PRIVATE -fobjc-arc)
    target_link_libraries(test_dory_server_live PRIVATE hm_metal)
    add_test(NAME test_dory_server_live COMMAND test_dory_server_live)

    add_executable(test_nemochonk_integration tests/test_nemochonk_integration.cpp)
    target_link_libraries(test_nemochonk_integration PRIVATE hm_core)
    add_test(NAME test_nemochonk_integration COMMAND test_nemochonk_integration)

    add_executable(test_nemochonk_server_live tests/test_nemochonk_server_live.mm)
    target_compile_options(test_nemochonk_server_live PRIVATE -fobjc-arc)
    target_link_libraries(test_nemochonk_server_live PRIVATE hm_metal)
    add_test(NAME test_nemochonk_server_live COMMAND test_nemochonk_server_live)

    add_executable(test_production_readiness tests/test_production_readiness.cpp)
    target_link_libraries(test_production_readiness PRIVATE hm_metal)
    add_test(NAME test_production_readiness COMMAND test_production_readiness)

    add_executable(test_anthropic_structured tests/test_anthropic_structured.cpp)
    target_link_libraries(test_anthropic_structured PRIVATE hm_core)
    add_test(NAME test_anthropic_structured COMMAND test_anthropic_structured)

    add_executable(test_power_monitor tests/test_power_monitor.mm)
    target_compile_options(test_power_monitor PRIVATE -fobjc-arc)
    target_link_libraries(test_power_monitor PRIVATE hm_metal)
    add_test(NAME test_power_monitor COMMAND test_power_monitor)

    add_executable(test_cache_admin tests/test_cache_admin.cpp)
    target_link_libraries(test_cache_admin PRIVATE hm_core)
    add_test(NAME test_cache_admin COMMAND test_cache_admin)

    add_executable(test_router_pull tests/test_router_pull.cpp)
    target_link_libraries(test_router_pull PRIVATE hm_core)
    add_test(NAME test_router_pull COMMAND test_router_pull)

    add_executable(test_jev_engine tests/test_jev_engine.cpp)
    target_link_libraries(test_jev_engine PRIVATE hm_core)
    add_test(NAME test_jev_engine COMMAND test_jev_engine)
endif()
