// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>

// Minimal safetensors reader: mmap the file, parse JSON header, return raw pointers.
// No copies — weights stay in mmap'd memory.

namespace pii {

// BF16 type (storage only)
struct bf16_t {
    uint16_t bits;
    float to_float() const {
        uint32_t f = static_cast<uint32_t>(bits) << 16;
        float result;
        std::memcpy(&result, &f, 4);
        return result;
    }
};

enum class DType { BF16, F32, I32, I64, UNKNOWN };

struct TensorInfo {
    std::string name;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    size_t data_offset = 0;  // offset from start of data region
    size_t byte_size = 0;
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    void open(const std::string& path);

    // Get raw pointer to tensor data (bf16 or f32 in mmap'd memory)
    const void* tensor_data(const std::string& name) const;
    const TensorInfo& tensor_info(const std::string& name) const;

    template<typename T>
    const T* tensor_ptr(const std::string& name) const {
        return reinterpret_cast<const T*>(tensor_data(name));
    }

    bool has_tensor(const std::string& name) const {
        return tensors_.count(name) > 0;
    }

    const std::unordered_map<std::string, TensorInfo>& all_tensors() const { return tensors_; }

    // Drop the resident pages of [p, p + bytes) (inward to page boundaries).
    // The mapping stays valid: a later read faults the pages back in from
    // the file. Used once tensors have been repacked and the raw copy is no
    // longer read, so it stops counting toward the process RSS.
    void release(const void* p, size_t bytes) const;

private:
    void* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    const uint8_t* data_start_ = nullptr;  // pointer to start of binary data region
    std::unordered_map<std::string, TensorInfo> tensors_;

    void parse_header(const char* json, size_t json_len);
};

} // namespace pii
