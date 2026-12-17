# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(FastPII LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(PII_BUILD_ENGINE "Build the x86 BF16 inference engine" ON)
option(PII_BUILD_SERVER "Build standalone/worker/scheduler HTTP service" ${PII_BUILD_ENGINE})
option(PII_BUILD_TESTS "Build correctness probes and register portable CTest checks" ON)
option(PII_BUILD_MICROBENCHMARKS "Build low-level oneDNN diagnostic tools" OFF)
option(PII_NATIVE_ARCH "Compile inference code for the build host ISA" ON)
if(PII_BUILD_SERVER AND NOT PII_BUILD_ENGINE)
    message(FATAL_ERROR "PII_BUILD_SERVER requires PII_BUILD_ENGINE")
endif()
if(PII_BUILD_ENGINE)
    if(PII_NATIVE_ARCH)
        add_compile_options(-march=native)
    else()
        add_compile_options(-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512bf16)
    endif()
endif()

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" PII_VERSION LIMIT_COUNT 1)
add_compile_definitions(PII_VERSION="${PII_VERSION}")

add_library(pii_headers INTERFACE)
target_include_directories(pii_headers INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/pii")

include(cmake/Dependencies.cmake)

if(UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Standard compiler and linker hardening for production binaries.
    # Placed after Dependencies.cmake so fetched subprojects keep their own flags.
    add_compile_options(
        -fPIE
        -fstack-protector-strong
        -fstack-clash-protection
        -fcf-protection=full
        $<$<NOT:$<CONFIG:Debug>>:-U_FORTIFY_SOURCE>
        $<$<NOT:$<CONFIG:Debug>>:-D_FORTIFY_SOURCE=2>
    )
    add_link_options(
        -pie
        -Wl,-z,relro,-z,now
        -Wl,-z,noexecstack
    )
endif()

add_library(pii_checkpoint STATIC src/checkpoint/safetensors.cpp)
target_link_libraries(pii_checkpoint PUBLIC pii_headers)
add_library(pii_decode_math STATIC src/decode/viterbi.cpp)
target_link_libraries(pii_decode_math PUBLIC pii_headers)
add_library(pii_decode STATIC src/decode/decode_l1.cpp src/decode/decode_post.cpp)
target_link_libraries(pii_decode PUBLIC pii_headers)
# Worker wire contract and the span/range post-processing chain are built as
# self-contained units without depending on the inference engine.
add_library(pii_protocol STATIC src/server/protocol.cpp)
target_link_libraries(pii_protocol PUBLIC pii_headers)
target_include_directories(pii_protocol PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/server")
add_library(pii_postproc STATIC src/server/postprocess.cpp)
target_link_libraries(pii_postproc PUBLIC pii_headers)
target_include_directories(pii_postproc PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/server")
add_executable(decode_guard_probe tools/decode_guard_probe.cpp)
target_link_libraries(decode_guard_probe PRIVATE pii_decode)

if(PII_BUILD_ENGINE)
    add_library(pii_engine STATIC
        src/engine/runtime.cpp src/engine/weights.cpp src/engine/attention.cpp
        src/engine/moe.cpp src/engine/model.cpp)
    add_library(pii::engine ALIAS pii_engine)
    target_link_libraries(pii_engine PUBLIC pii_headers pii_checkpoint pii_decode_math
        DNNL::dnnl TBB::tbb OpenMP::OpenMP_CXX)
    add_executable(pii_bench tools/pii_bench.cpp)
    target_link_libraries(pii_bench PRIVATE pii_engine)
endif()

if(PII_BUILD_SERVER)
    add_library(pii_service STATIC
        src/server/runtime.cpp src/server/queue.cpp src/server/compute.cpp
        src/server/ipc.cpp src/server/worker.cpp src/server/distributed.cpp
        src/server/configuration.cpp src/server/text_offsets.cpp
        src/server/http_api.cpp src/server/app.cpp)
    target_link_libraries(pii_service PUBLIC pii_engine pii_decode pii_protocol
        pii_postproc tokenizers_cpp
        PRIVATE httplib::httplib)
    target_include_directories(pii_service PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_executable(pii_server src/server/main.cpp)
    target_link_libraries(pii_server PRIVATE pii_service)
endif()

if(PII_BUILD_TESTS)
    enable_testing()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_executable(safetensors_probe tests/safetensors_probe.cpp)
    target_link_libraries(safetensors_probe PRIVATE pii_checkpoint)
    add_executable(decode_math_probe tests/decode_math_probe.cpp)
    target_link_libraries(decode_math_probe PRIVATE pii_decode_math)
    add_test(NAME decode_math COMMAND decode_math_probe --verify-only)
    add_test(NAME safetensors_reader COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration/verify_safetensors_reader.py"
        --probe $<TARGET_FILE:safetensors_probe>)
    set_tests_properties(decode_math safetensors_reader PROPERTIES LABELS portable TIMEOUT 120)
    if(PII_BUILD_ENGINE)
        add_executable(engine_compare_probe tests/engine_compare_probe.cpp)
        target_link_libraries(engine_compare_probe PRIVATE pii_engine)
    endif()
    if(PII_BUILD_SERVER)
        add_executable(server_admission_probe tests/server_admission_probe.cpp)
        target_link_libraries(server_admission_probe PRIVATE pii_service)
        foreach(mode reject rollback rollback-existing)
            add_test(NAME admission_${mode} COMMAND server_admission_probe ${mode})
            set_tests_properties(admission_${mode} PROPERTIES LABELS admission TIMEOUT 120)
        endforeach()
    endif()
endif()

if(PII_BUILD_ENGINE AND PII_BUILD_MICROBENCHMARKS)
    foreach(tool moe_microbench brgemm_probe brgemm_moe_probe)
        add_executable(${tool} tools/${tool}.cpp)
        target_link_libraries(${tool} PRIVATE DNNL::dnnl TBB::tbb OpenMP::OpenMP_CXX)
    endforeach()
endif()

if(PII_BUILD_ENGINE)
    install(TARGETS pii_bench RUNTIME DESTINATION bin)
endif()
if(PII_BUILD_SERVER)
    install(TARGETS pii_server RUNTIME DESTINATION bin)
endif()
