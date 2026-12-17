// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "protocol.h"

#include <cstring>

namespace pii::server {

// Validate the entire frame BEFORE indexing token/position buffers. JSON's
WorkerRequest parse_worker_request(const json& req, int64_t max_seq_tokens,
                                   int64_t max_input_bytes) {
    if (!req.is_object()) throw std::runtime_error("request must be an object");
    WorkerRequest out;
    if (req.contains("id")) {
        const auto& id = req["id"];
        if (!id.is_number_integer()
            || (!id.is_number_unsigned() && id.get<int64_t>() < 0))
            throw std::runtime_error("id must be a nonnegative integer");
        out.id = id.get<uint64_t>();
    }
    auto ints = [&](const char* key, std::vector<int32_t>& dst, bool required) {
        if (!req.contains(key)) {
            if (required) throw std::runtime_error(std::string("missing ") + key);
            return;
        }
        const auto& a = req[key];
        if (!a.is_array()) throw std::runtime_error(std::string(key) + " must be an array");
        dst.reserve(a.size());
        for (const auto& v : a) {
            if (!v.is_number_integer()
                || (v.is_number_unsigned() && v.get<uint64_t>() > uint64_t(INT32_MAX))
                || (!v.is_number_unsigned()
                    && (v.get<int64_t>() < INT32_MIN || v.get<int64_t>() > INT32_MAX)))
                throw std::runtime_error(std::string(key) + " must contain int32 values");
            dst.push_back(v.get<int32_t>());
        }
    };
    ints("token_ids", out.packed, true);
    ints("seq_offsets", out.offsets, true);
    ints("pos_bases", out.pos_bases, false);
    if (out.packed.empty() || out.packed.size() > size_t(INT32_MAX)
        || out.offsets.size() < 2 || out.offsets.size() > out.packed.size() + 1
        || out.offsets.front() != 0
        || out.offsets.back() != static_cast<int32_t>(out.packed.size()))
        throw std::runtime_error("seq_offsets must cover the token buffer exactly");
    const size_t n = out.offsets.size() - 1;
    if (!out.pos_bases.empty() && out.pos_bases.size() != n)
        throw std::runtime_error("pos_bases size must equal the number of sequences");
    for (size_t i = 0; i < n; ++i) {
        const int64_t begin = out.offsets[i], end = out.offsets[i + 1];
        if (begin < 0 || end <= begin || end > static_cast<int64_t>(out.packed.size())
            || end - begin > max_seq_tokens)
            throw std::runtime_error("invalid sequence bounds");
        const int64_t base = out.pos_bases.empty() ? 0 : out.pos_bases[i];
        // One byte is the minimum token width. No scheduler-generated
        // document can need a position beyond the HTTP payload cap.
        if (base < 0 || base + end - begin > max_input_bytes)
            throw std::runtime_error("position outside the supported document range");
    }
    auto read_flags = [&](const char* key, std::vector<uint8_t>& dst) {
        std::vector<int32_t> flags;
        ints(key, flags, false);
        if (!flags.empty() && flags.size() != n)
            throw std::runtime_error(std::string(key) + " size must equal the number of sequences");
        dst.resize(n, 0);
        for (size_t i = 0; i < flags.size(); ++i) {
            if (flags[i] != 0 && flags[i] != 1)
                throw std::runtime_error(std::string(key) + " values must be 0 or 1");
            dst[i] = static_cast<uint8_t>(flags[i]);
        }
    };
    read_flags("want_logits", out.want_logits);
    read_flags("defer_decode", out.defer_decode);
    for (size_t i = 0; i < n; ++i) {
        if (out.defer_decode[i] && !out.want_logits[i])
            throw std::runtime_error("defer_decode requires want_logits");
    }
    return out;
}

bool parse_response_head(const json& resp, uint64_t& id, std::string& err) try {
    if (!resp.is_object()) {
        err = "worker response must be an object";
        return false;
    }
    id = 0;
    if (resp.contains("id")) {
        const auto& v = resp["id"];
        if (!v.is_number_integer()
            || (!v.is_number_unsigned() && v.get<int64_t>() < 0)) {
            err = "worker response id must be a nonnegative integer";
            return false;
        }
        id = v.get<uint64_t>();
    }
    if (resp.contains("ms") && !resp["ms"].is_number()) {
        err = "worker response ms must be a number";
        return false;
    }
    return true;
} catch (const std::exception& e) {
    err = std::string("worker response head: ") + e.what();
    return false;
}

void parse_worker_results(const json& resp, size_t n_jobs, WorkerResults& out) try {
    out = WorkerResults{};
    out.labels.resize(n_jobs);
    out.boost.resize(n_jobs);
    out.logits.resize(n_jobs);
    out.errors.resize(n_jobs);   // empty = this job's result is trusted
    if (!resp.is_object()) return;
    if (resp.contains("results") && resp["results"].is_array()) {
        const auto& arr = resp["results"];
        for (size_t i = 0; i < n_jobs && i < arr.size(); ++i) {
            if (!arr[i].is_object()) continue;
            if (arr[i].contains("labels")) {
                const auto& lab = arr[i]["labels"];
                bool ok = lab.is_array();
                if (ok)
                    for (const auto& v : lab) {
                        if (!v.is_number_integer()
                            || (v.is_number_unsigned()
                                && v.get<uint64_t>() > uint64_t(INT32_MAX))
                            || (!v.is_number_unsigned()
                                && (v.get<int64_t>() < INT32_MIN
                                    || v.get<int64_t>() > INT32_MAX))) {
                            ok = false;
                            break;
                        }
                    }
                if (!ok) {
                    out.errors[i] = "worker sent non-integer labels";
                    continue;
                }
                out.labels[i].reserve(lab.size());
                for (const auto& v : lab)
                    out.labels[i].push_back(v.get<int32_t>());
                // Boost-class probabilities for the guard stack. The
                // scheduler front owns the text, so the dictionary boost and
                // guards run here, not in the worker.
                if (arr[i].contains("boost")) {
                    const auto& b = arr[i]["boost"];
                    bool bok = b.is_array();
                    if (bok)
                        for (const auto& v : b)
                            if (!v.is_number()) { bok = false; break; }
                    if (bok) {
                        out.boost[i].reserve(b.size());
                        for (const auto& v : b)
                            out.boost[i].push_back(v.get<float>());
                    } else {
                        out.errors[i] = "worker sent malformed boost";
                        continue;
                    }
                }
                if (arr[i].contains("logits_b64")) {
                    if (!arr[i]["logits_b64"].is_string()
                        || !b64_to_floats(arr[i]["logits_b64"].get<std::string>(),
                                          out.logits[i]))
                        out.errors[i] = "worker sent malformed logits";
                }
            } else {
                out.errors[i] = arr[i].contains("error") && arr[i]["error"].is_string()
                    ? arr[i]["error"].get<std::string>()
                    : "unknown worker error";
            }
        }
    } else {
        const std::string e = resp.contains("error") && resp["error"].is_string()
            ? resp["error"].get<std::string>() : "malformed worker response";
        out.errors.assign(n_jobs, e);
    }
} catch (...) {
    // Belt over the manual type checks: a broken response fills per-job
    // errors, it never takes the scheduler down.
    out = WorkerResults{};
    out.labels.resize(n_jobs);
    out.boost.resize(n_jobs);
    out.logits.resize(n_jobs);
    out.errors.assign(n_jobs, "worker sent an unparseable response");
}

std::string floats_to_b64(const std::vector<float>& v) {
    static const char* T =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto* p = reinterpret_cast<const unsigned char*>(v.data());
    const size_t n = v.size() * sizeof(float);
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < n; i += 3) {
        const uint32_t x = (p[i] << 16) | (p[i + 1] << 8) | p[i + 2];
        out += T[x >> 18]; out += T[(x >> 12) & 63];
        out += T[(x >> 6) & 63]; out += T[x & 63];
    }
    if (i < n) {
        uint32_t x = p[i] << 16;
        if (i + 1 < n) x |= p[i + 1] << 8;
        out += T[x >> 18]; out += T[(x >> 12) & 63];
        out += (i + 1 < n) ? T[(x >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

bool b64_to_floats(const std::string& s, std::vector<float>& out) {
    static int8_t D[256];
    static bool init = [] {
        std::fill(std::begin(D), std::end(D), int8_t(-1));
        const char* T =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int k = 0; k < 64; ++k) D[static_cast<unsigned char>(T[k])] = int8_t(k);
        return true;
    }();
    (void)init;
    if (s.size() % 4) return false;
    std::vector<unsigned char> bytes;
    bytes.reserve(s.size() / 4 * 3);
    for (size_t i = 0; i < s.size(); i += 4) {
        int v[4];
        int pad = 0;
        for (int k = 0; k < 4; ++k) {
            const unsigned char c = static_cast<unsigned char>(s[i + k]);
            if (c == '=' && i + 4 == s.size() && k >= 2) { v[k] = 0; ++pad; continue; }
            if (D[c] < 0) return false;
            v[k] = D[c];
        }
        const uint32_t x = (v[0] << 18) | (v[1] << 12) | (v[2] << 6) | v[3];
        bytes.push_back(static_cast<unsigned char>(x >> 16));
        if (pad < 2) bytes.push_back(static_cast<unsigned char>((x >> 8) & 255));
        if (pad < 1) bytes.push_back(static_cast<unsigned char>(x & 255));
    }
    if (bytes.size() % sizeof(float)) return false;
    out.resize(bytes.size() / sizeof(float));
    // memcpy with a null destination is UB even for length 0 (the empty
    // input reaches here with a null data()).
    if (!bytes.empty())
        std::memcpy(out.data(), bytes.data(), bytes.size());
    return true;
}

}  // namespace pii::server
