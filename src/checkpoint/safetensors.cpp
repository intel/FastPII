// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "pii/safetensors.h"
#include <nlohmann/json.hpp>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace pii {

// Strict JSON parser for safetensors header
// Format: {"tensor_name": {"dtype": "BF16", "shape": [d1,d2,...], "data_offsets": [start, end]}, ...}

static DType parse_dtype(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F32")  return DType::F32;
    if (s == "I32")  return DType::I32;
    if (s == "I64")  return DType::I64;
    return DType::UNKNOWN;
}

static size_t dtype_size(DType d) {
    switch (d) {
        case DType::BF16: return 2;
        case DType::F32:  return 4;
        case DType::I32:  return 4;
        case DType::I64:  return 8;
        default: return 0;
    }
}

void SafetensorsFile::parse_header(const char* text, size_t len) {
    using json = nlohmann::json;
    // Reject duplicate keys instead of silently overwriting a tensor/field.
    std::vector<std::unordered_set<std::string>> keys;
    auto cb = [&](int, json::parse_event_t event, json& value) {
        if (event == json::parse_event_t::object_start) keys.emplace_back();
        else if (event == json::parse_event_t::object_end) keys.pop_back();
        else if (event == json::parse_event_t::key
                 && !keys.back().insert(value.get<std::string>()).second)
            throw std::runtime_error("Invalid safetensors: duplicate key");
        return true;
    };
    const json header = json::parse(text, text + len, cb);
    if (!header.is_object()) throw std::runtime_error("Invalid safetensors: header is not an object");
    auto nonnegative = [](const json& v) -> int64_t {
        if (!v.is_number_integer()
            || (v.is_number_unsigned() && v.get<uint64_t>() > uint64_t(INT64_MAX))
            || (!v.is_number_unsigned() && v.get<int64_t>() < 0))
            throw std::runtime_error("Invalid safetensors: expected nonnegative int64");
        return v.get<int64_t>();
    };
    for (const auto& [name, entry] : header.items()) {
        if (name == "__metadata__") {
            if (!entry.is_object()) throw std::runtime_error("Invalid safetensors: metadata is not an object");
            for (const auto& v : entry)
                if (!v.is_string()) throw std::runtime_error("Invalid safetensors: metadata value is not a string");
            continue;
        }
        if (!entry.is_object() || !entry.contains("dtype") || !entry["dtype"].is_string()
            || !entry.contains("shape") || !entry["shape"].is_array()
            || !entry.contains("data_offsets") || !entry["data_offsets"].is_array()
            || entry["data_offsets"].size() != 2)
            throw std::runtime_error("Invalid safetensors: missing or malformed fields for " + name);
        TensorInfo info;
        info.name = name;
        info.dtype = parse_dtype(entry["dtype"].get<std::string>());
        for (const auto& d : entry["shape"]) info.shape.push_back(nonnegative(d));
        const size_t begin = static_cast<size_t>(nonnegative(entry["data_offsets"][0]));
        const size_t end = static_cast<size_t>(nonnegative(entry["data_offsets"][1]));
        if (end < begin) throw std::runtime_error("Invalid safetensors: data_offsets end < start for " + name);
        info.data_offset = begin;
        info.byte_size = end - begin;
        tensors_.emplace(name, std::move(info));
    }
}

void SafetensorsFile::open(const std::string& path) {
    // Build transactionally: failures unmap the candidate; reopening releases
    // the previous mapping only after the new file has been fully validated.
    SafetensorsFile candidate;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open: " + path);

    struct stat st;
    if (fstat(fd, &st) < 0) { ::close(fd); throw std::runtime_error("fstat failed"); }
    candidate.mmap_size_ = static_cast<size_t>(st.st_size);
    if (candidate.mmap_size_ < 8) {
        ::close(fd);
        throw std::runtime_error("Invalid safetensors (shorter than 8 bytes): " + path);
    }

    candidate.mmap_ptr_ = mmap(nullptr, candidate.mmap_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (candidate.mmap_ptr_ == MAP_FAILED) throw std::runtime_error("mmap failed");

    // Advise sequential access
    madvise(candidate.mmap_ptr_, candidate.mmap_size_, MADV_SEQUENTIAL);

    // First 8 bytes: little-endian u64 = header JSON length
    const uint8_t* base = reinterpret_cast<const uint8_t*>(candidate.mmap_ptr_);
    uint64_t header_len = 0;
    std::memcpy(&header_len, base, 8);

    // Compare without forming 8 + header_len, which wraps for huge values.
    if (header_len > candidate.mmap_size_ - 8)
        throw std::runtime_error("Invalid safetensors: header too large");

    const char* json = reinterpret_cast<const char*>(base + 8);
    candidate.parse_header(json, static_cast<size_t>(header_len));

    candidate.data_start_ = base + 8 + header_len;

    // Every tensor must lie inside the file and match its declared shape;
    // otherwise a corrupt or truncated checkpoint is read out of bounds.
    const size_t data_size = candidate.mmap_size_ - 8 - static_cast<size_t>(header_len);
    for (const auto& [name, info] : candidate.tensors_) {
        if (info.data_offset > data_size || info.byte_size > data_size - info.data_offset)
            throw std::runtime_error("Invalid safetensors: tensor " + name
                                     + " lies outside the file");
        if (dtype_size(info.dtype) == 0) continue;   // unknown dtype: unused by the engine
        size_t numel = 1;
        for (int64_t d : info.shape) {
            if (d != 0 && numel > std::numeric_limits<size_t>::max() / static_cast<size_t>(d))
                throw std::runtime_error("Invalid safetensors: shape overflow in " + name);
            numel *= static_cast<size_t>(d);
        }
        if (numel > std::numeric_limits<size_t>::max() / dtype_size(info.dtype)
            || numel * dtype_size(info.dtype) != info.byte_size)
            throw std::runtime_error("Invalid safetensors: tensor " + name
                                     + " byte size does not match its shape");
    }
    std::swap(mmap_ptr_, candidate.mmap_ptr_);
    std::swap(mmap_size_, candidate.mmap_size_);
    std::swap(data_start_, candidate.data_start_);
    tensors_.swap(candidate.tensors_);
}

SafetensorsFile::~SafetensorsFile() {
    if (mmap_ptr_ && mmap_ptr_ != MAP_FAILED) {
        munmap(mmap_ptr_, mmap_size_);
    }
}

const void* SafetensorsFile::tensor_data(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end())
        throw std::runtime_error("Tensor not found: " + name);
    return data_start_ + it->second.data_offset;
}

const TensorInfo& SafetensorsFile::tensor_info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end())
        throw std::runtime_error("Tensor not found: " + name);
    return it->second;
}

void SafetensorsFile::release(const void* p, size_t bytes) const {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(mmap_ptr_);
    const uintptr_t hi = lo + mmap_size_;
    uintptr_t b = reinterpret_cast<uintptr_t>(p);
    uintptr_t e = b + bytes;
    if (b < lo || e > hi || b >= e) return;
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) return;
    const uintptr_t page = static_cast<uintptr_t>(page_size);
    if (b > UINTPTR_MAX - (page - 1)) return;
    b = (b + page - 1) & ~(page - 1);
    e &= ~(page - 1);
    if (b < e) madvise(reinterpret_cast<void*>(b), e - b, MADV_DONTNEED);
}

} // namespace pii
