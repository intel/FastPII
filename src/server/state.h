// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pii/model.h"
#include "pii/decode_l1.h"
#include "pii/bounded_regex.h"
#include "postprocess.h"
#include <nlohmann/json.hpp>

#include <tokenizers_cpp.h>
#include <omp.h>

#ifndef PII_VERSION
#define PII_VERSION "dev"
#endif

#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#include <cstdlib>
#include <malloc.h>
#include <fstream>
#include <set>
#include <map>
#include <regex>
#include <algorithm>
#include <chrono>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <thread>
#include <atomic>
#include <optional>
#include <csignal>
#include <unordered_map>


namespace httplib { class Server; }

namespace pii::server {
using json = nlohmann::json;
inline constexpr int kMaxInputBytes = 8 * 1024 * 1024;
struct BatchConfig {
    // Counts waiting plain requests plus constructing/running documents,
    // independent of their chunk count. HTTP pool defaults to depth + 16.
    size_t max_queue_depth = 512;   // reject with 503 beyond this
    int max_batch_tokens = 2048;    // token budget for packing additional jobs (engine ceiling bounds single jobs)
    int max_batch_size = 32;        // hard cap on requests per batch
    double max_wait_ms = 2.0;       // linger to accumulate a batch
    bool enabled = true;
    // Every queued request blocks its HTTP worker thread, so the HTTP thread
    // pool must exceed max_queue_depth for backpressure (503) to be reachable
    // while staying bounded below the process thread limit.
    int http_threads = 0;           // 0 => derive from max_queue_depth
    // Chunked prefill: requests longer than this many tokens are split into
    // independent chunks (emitted range + sliding-window halo each) so short
    // requests do not wait behind a long forward. With 0, requests over the
    // engine ceiling are rejected by the HTTP validation path.
    int chunk_tokens = 1024;
    // Halo size policy. The sliding window is 128 left + 128 right per layer
    // across 8 layers (1024 tokens theoretical receptive field per side);
    // 0 = derive from --chunk-policy (balanced -> 128, exact -> 512).
    int chunk_halo = 0;
    // "balanced" -> 128; "exact" -> 512.
    std::string chunk_policy = "balanced";
    // Largest document accepted, in tokens. 0 disables this token-count cap.
    // Payload/admission limits still apply. Chunking bounds forward workspace,
    // not the full document's labels, logits and boost buffers.
    int64_t max_doc_tokens = 0;
};

struct Job;

// Chunked prefill: one long document is split into independent chunk jobs so
// short requests stop queueing behind a single multi-hundred-millisecond
// forward. Each chunk computes its emitted range plus a sliding-window halo on
// both sides, which makes chunks order-independent (no cross-chunk state) and
// lets them pack freely with other work. The bidirectional window means halo
// tokens at the outer edge see a truncated context, so labels within ~128
// tokens of a cut can differ slightly from an unchunked run;
// verify_server_chunking.py measures exactly that.
struct DocState {
    std::mutex m;
    int pending = 0;                 // unfinished chunks
    bool failed = false;
    // enqueue failed midway, or the client went away -> drop leftovers.
    // Read by the scheduler without doc->m.
    std::atomic<bool> cancelled{false};
    std::string error;
    std::vector<int32_t> labels;     // assembled over the full document
    // Boost probabilities per token; stride = 2 * configured category count;
    // empty unless the guard stack is configured.
    std::vector<float> boost;
    // Raw logits [total_tokens × L] when the document is decoded by ONE
    // Viterbi over the stitched chunks (decode stack with viterbi on).
    std::vector<float> logits;
    // The job the HTTP thread waits on. The request does NOT point back at
    // its DocState: that cycle leaked every chunked document.
    std::shared_ptr<Job> request;
    int64_t total_tokens = 0;        // full document length (chunks cover it)
};

struct Job {
    std::vector<int32_t> token_ids;
    // filled by the scheduler
    std::vector<int32_t> labels;
    // Per-token boost probabilities (two per configured category). Empty unless the
    // guard stack is configured; travels with labels through the IPC layer.
    std::vector<float> boost;
    // Raw logits, only for jobs with want_logits (chunks of a document that
    // is decoded by one global Viterbi).
    bool want_logits = false;
    std::vector<float> logits;
    double compute_ms = 0.0;
    double queue_wait_ms = 0.0;
    int batch_size = 0;
    int batch_tokens = 0;
    std::string error;
    bool done = false;
    // The HTTP client disconnected; a queued plain job is dropped.
    std::atomic<bool> abandoned{false};
    std::mutex m;
    std::condition_variable cv;
    std::chrono::steady_clock::time_point enqueued_at;

    // Distributed mode: a batch that a worker lost (crash / disconnect) is
    // re-queued at the head; a job is failed outright only after this many
    // dispatch attempts, so a poison request cannot loop forever.
    int retries = 0;

    // Chunk bookkeeping (null for plain requests). emit_begin/emit_end are
    // the emitted range in DOCUMENT coordinates; documents can exceed 2^31
    // tokens in principle, so keep them 64-bit.
    std::shared_ptr<DocState> doc;
    int64_t emit_begin = 0;             // emitted range, absolute in the document
    int64_t emit_end = 0;
    int64_t pos_base = 0;               // absolute position of token_ids[0]
    // RoPE position of token_ids[0]. Equals pos_base normally; per-window
    // chunking (models trained on independent windows) restarts at 0.
    int32_t rope_base = 0;
};

struct WorkerConn {
    int fd = -1;
    std::string path;
    std::atomic<bool> busy{false};
    std::atomic<bool> alive{false};
    std::atomic<uint64_t> current_id{0};
};

struct PendingBatch {
    std::vector<std::shared_ptr<Job>> jobs;
    size_t packed_tokens = 0;
    std::chrono::steady_clock::time_point enq_base;
};

struct PostConfig {
    bool rules_enabled = true;
    bool merge_enabled = true;
    // id -> original label name for every label the model can emit.
    std::map<int32_t, std::string> label_names;
    // Whitelist of category names (uppercase, no B-/I-/E-/S-). Empty = all.
    std::set<std::string> label_whitelist;
};

// Rule table (see postprocess.h) built once at startup from the checkpoint's
// category set.

// One process-owned runtime; forward is serialized. No constructor starts threads.
struct Runtime {
    pii::PiiEngine engine;
    pii::Config config;
    std::string static_dir;
    int num_labels = 33;
    std::unique_ptr<tokenizers::Tokenizer> tokenizer;
    std::mutex tokenizer_mutex;
    std::string worker_listen;
    std::vector<std::string> worker_paths;
    std::atomic<int> exec_vocab{0};
    std::atomic<int> exec_max{0};
    bool chunk_tokens_set = false;
    bool chunk_halo_set = false;
    bool decode_stack_disabled = false;
    int min_emit = 256;
    BatchConfig batch_cfg;
    pii::DecodeStack decode;
    std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<std::shared_ptr<Job>> queue;
    std::atomic<bool> shutdown{false};
    size_t queued_plain = 0;
    std::atomic<int64_t> docs_inflight{0};
    pii::BioesViterbi viterbi;
    std::atomic<uint64_t> stat_requests{0};
    std::atomic<uint64_t> stat_rejected{0};
    std::atomic<uint64_t> stat_batches{0};
    std::atomic<uint64_t> stat_batched_tokens{0};
    std::atomic<uint64_t> stat_batched_requests{0};
    std::atomic<uint64_t> stat_batch_fallbacks{0};
    std::atomic<uint64_t> stat_bad_input{0};
    std::atomic<uint64_t> stat_abandoned{0};
    std::atomic<uint64_t> stat_dropped_jobs{0};
    httplib::Server* server_for_signal = nullptr;
    std::vector<std::unique_ptr<WorkerConn>> pool;
    std::mutex pool_mu;
    std::condition_variable pool_cv;
    std::unordered_map<uint64_t, PendingBatch> pending;
    std::atomic<uint64_t> next_req_id{1};
    PostConfig post;
    std::vector<Rule> rule_table;
    std::string labels_file;
    std::vector<int32_t> tok_cp_len;
};
extern Runtime runtime;

} // namespace pii::server
