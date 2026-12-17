// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Worker IPC protocol: request validation and the binary-logit codec.
//
// Self-contained on purpose (no runtime/engine state) so the wire contract
// can be tested and validated without loading a model.

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace pii::server {

using json = nlohmann::json;

struct WorkerRequest {
    uint64_t id = 0;
    std::vector<int32_t> packed, offsets, pos_bases;
    std::vector<uint8_t> want_logits, defer_decode;
};

// Validate an entire worker request BEFORE any token/position buffer is
// indexed. `max_seq_tokens` is the engine's per-sequence ceiling,
// `max_input_bytes` the document byte ceiling the scheduler enforces.
// Throws std::runtime_error on the first contract violation.
WorkerRequest parse_worker_request(const json& req, int64_t max_seq_tokens,
                                   int64_t max_input_bytes);

// A validated worker response, one entry per dispatched job.
struct WorkerResults {
    std::vector<std::vector<int32_t>> labels;
    std::vector<std::vector<float>> boost, logits;
    std::vector<std::string> errors;
};

// Response-side contract, split the way the reaper consumes it. Phase 1
// (identity fields, before the pending batch is located): a wrong-typed
// id/ms is a broken peer -- false + err, never an exception into the reaper
// thread. Phase 2 (per-job results, after the batch is dequeued): soft
// contract -- any malformed job degrades to that job's error string; the
// function never throws.
bool parse_response_head(const json& resp, uint64_t& id, std::string& err);
void parse_worker_results(const json& resp, size_t n_jobs, WorkerResults& out);

std::string floats_to_b64(const std::vector<float>& v);
bool b64_to_floats(const std::string& s, std::vector<float>& out);

}  // namespace pii::server
