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

# Core C++20 library (platform-independent format, JSON, quantizer, safetensors reader)
add_library(hm_core STATIC
    src/core/json.cpp
    src/core/hmq_format.cpp
    src/core/model_spec.cpp
    src/core/safetensors.cpp
    src/convert/converter.cpp
    src/tokenizer/tokenizer.cpp
)
target_include_directories(hm_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
find_package(Threads REQUIRED)
target_link_libraries(hm_core PUBLIC Threads::Threads)

# Metal 4.1 Objective-C++ runtime & zero-copy mmap weight loader
add_library(hm_metal STATIC
    src/metal/metal_context.mm
    src/metal/loader.mm
    src/metal/kernels.mm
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
)
add_dependencies(hm_metal hm_metallib)

# CLI tools
add_executable(hm-convert tools/hm_convert.cpp)
target_link_libraries(hm-convert PRIVATE hm_core)

add_executable(hm-inspect tools/hm_inspect.cpp)
target_link_libraries(hm-inspect PRIVATE hm_metal)

# Tests
if(HM_ENABLE_TESTS)
    enable_testing()

    add_executable(test_quant tests/test_quant.cpp)
    target_link_libraries(test_quant PRIVATE hm_core)
    add_test(NAME test_quant COMMAND test_quant)

    add_executable(test_tokenizer tests/test_tokenizer.cpp)
    target_link_libraries(test_tokenizer PRIVATE hm_core)
    add_test(NAME test_tokenizer COMMAND test_tokenizer)

    add_executable(test_metal_dequant tests/test_metal_dequant.mm)
    target_compile_options(test_metal_dequant PRIVATE -fobjc-arc)
    target_link_libraries(test_metal_dequant PRIVATE hm_metal)
    add_test(NAME test_metal_dequant COMMAND test_metal_dequant)

    add_executable(test_m1_kernels tests/test_m1_kernels.mm)
    target_compile_options(test_m1_kernels PRIVATE -fobjc-arc)
    target_link_libraries(test_m1_kernels PRIVATE hm_metal)
    add_test(NAME test_m1_kernels COMMAND test_m1_kernels)
endif()
