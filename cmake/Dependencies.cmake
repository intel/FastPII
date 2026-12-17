# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
include(FetchContent)

# Fetch selected third-party dependencies at pinned revisions; other
# dependencies are supplied by system packages (OpenMP, oneTBB) or Cargo.
# No third-party source code is copied into this repository.
FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3)
FetchContent_MakeAvailable(nlohmann_json)
target_link_libraries(pii_headers INTERFACE nlohmann_json::nlohmann_json)

if(PII_BUILD_SERVER)
    FetchContent_Declare(httplib
        GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
        GIT_TAG v0.46.1)
    FetchContent_MakeAvailable(httplib)
    target_link_libraries(pii_headers INTERFACE httplib::httplib)
endif()

if(PII_BUILD_ENGINE)
    find_package(OpenMP REQUIRED)
    find_package(TBB REQUIRED)

    # Explicit, version-checked prebuilt packages are useful for offline builds.
    # Otherwise use the exact source revision validated by this edition.
    if(dnnl_DIR)
        find_package(dnnl 3.13.1 EXACT CONFIG REQUIRED)
    else()
        set(DNNL_LIBRARY_TYPE STATIC CACHE STRING "" FORCE)
        set(DNNL_CPU_RUNTIME OMP CACHE STRING "" FORCE)
        set(DNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(DNNL_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(DNNL_EXPERIMENTAL_UKERNEL ON CACHE BOOL "" FORCE)
        FetchContent_Declare(onednn
            GIT_REPOSITORY https://github.com/oneapi-src/oneDNN.git
            GIT_TAG 5f93c2194d41d36dc55eb736ce00899b8946e7a3)
        FetchContent_MakeAvailable(onednn)
    endif()
    if(TARGET dnnl AND NOT TARGET DNNL::dnnl)
        add_library(DNNL::dnnl ALIAS dnnl)
    endif()
endif()

if(PII_BUILD_SERVER)
    find_program(CARGO_EXECUTABLE cargo REQUIRED)
    set(MLC_ENABLE_SENTENCEPIECE_TOKENIZER OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(tokenizers_cpp
        GIT_REPOSITORY https://github.com/mlc-ai/tokenizers-cpp.git
        GIT_TAG c586c52f93f7b060753bd2388eb96a105cb7374d
        GIT_SUBMODULES_RECURSE TRUE)
    FetchContent_MakeAvailable(tokenizers_cpp)
    set_property(DIRECTORY "${tokenizers_cpp_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)
    configure_file("${CMAKE_CURRENT_LIST_DIR}/tokenizers.Cargo.lock"
        "${tokenizers_cpp_SOURCE_DIR}/rust/Cargo.lock" COPYONLY)
endif()
