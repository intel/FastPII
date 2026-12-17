// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include "http_api.h"
#include "postprocess.h"
#include "queue.h"
#include "runtime.h"
#include "text_offsets.h"
#include <httplib.h>

namespace pii::server {
static std::string host_cpu_model() {
    static const std::string model = [] {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        static const std::string key = "model name";
        while (std::getline(f, line)) {
            if (line.compare(0, key.size(), key) == 0) {
                auto colon = line.find(':');
                if (colon != std::string::npos)
                    return line.substr(colon + 2);
            }
        }
        return std::string("unknown");
    }();
    return model;
}

void install_http(httplib::Server& svr, const HttpContext& context, int http_threads) {
    svr.new_task_queue = [http_threads] {
        return new httplib::ThreadPool(http_threads, http_threads);
    };
    // A request body is at most a few hundred KB of text; anything larger is
    // either a mistake or an attempt to exhaust memory.
    svr.set_payload_max_length(kMaxInputBytes);
    svr.set_read_timeout(30, 0);
    svr.set_write_timeout(30, 0);
    svr.set_keep_alive_max_count(100);
    svr.set_exception_handler([](const httplib::Request&, httplib::Response& res,
                                 std::exception_ptr ep) {
        std::string msg = "internal error";
        try { std::rethrow_exception(ep); }
        catch (const std::exception& e) { msg = e.what(); }
        catch (...) {}
        res.status = 500;
        res.set_content(json({{"error", msg}}).dump(), "application/json");
    });

    // ── GET /api/info ──────────────────────────────────────
    svr.Get("/api/info", [&](const httplib::Request&, httplib::Response& res) {
        json info = {
            {"version", PII_VERSION},
            {"cpu_model", host_cpu_model()},
            {"threads", context.threads},
            {"mode", context.distributed ? "scheduler" : "standalone"},
            {"active_model", "cpp"},
            {"models", {
                {"cpp", {
                    {"display_name", context.display_name},
                    {"num_labels", runtime.num_labels},
                    {"categories", context.categories},
                    {"checkpoint", context.checkpoint},
                    {"backends", {
                        {"cpp", {
                            {"type", "C++ oneDNN"},
                            {"desc", context.distributed
                                ? "C++ inference engine (scheduler + "
                                  + std::to_string(runtime.pool.size()) + " workers)"
                                : "C++ inference engine (" + std::to_string(context.threads) + "t)"},
                            {"color", "#2ECC71"}
                        }}
                    }}
                }}
            }}
        };
        if (context.distributed) {
            json workers = json::array();
            for (auto& w : runtime.pool) {
                workers.push_back({{"path", w->path},
                                   {"alive", w->alive.load()},
                                   {"busy", w->busy.load()}});
            }
            info["workers"] = workers;
            info["threads"] = 0;  // compute lives in the workers
        }
        res.set_content(info.dump(2), "application/json");
    });

    // ── POST /api/filter ───────────────────────────────────
    svr.Post("/api/filter", [&](const httplib::Request& req, httplib::Response& res) {
        try {
            // A missing or malformed body is a client error, not a server error.
            json body;
            try {
                body = req.body.empty() ? json::object() : json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", std::string("invalid JSON body: ") + e.what()}}).dump(),
                                "application/json");
                return;
            }

            auto bad_request = [&](const std::string& msg) {
                runtime.stat_bad_input.fetch_add(1, std::memory_order_relaxed);
                res.status = 400;
                res.set_content(json({{"error", msg}}).dump(), "application/json");
            };

            // Text is the only accepted input. Pre-tokenized input was
            // removed: it hands raw indices to the embedding table, has no
            // production use case, and the checkpoints sit within 46 ids of
            // the vocab ceiling, so a stray id is one bug away from a fault.
            if (body.contains("token_ids")) {
                bad_request("token_ids input was removed; send {\"text\":\"...\"}");
                return;
            }
            std::vector<int32_t> token_ids;
            if (body.contains("text") && body["text"].is_string() && runtime.tokenizer) {
                std::string text = body["text"].get<std::string>();
                std::lock_guard<std::mutex> tk(runtime.tokenizer_mutex);
                token_ids = runtime.tokenizer->Encode(text);
            }

            int seq_len = static_cast<int>(token_ids.size());
            if (seq_len == 0) {
                bad_request("No input provided. Send {\"text\":\"...\"}");
                return;
            }

            // Validate before enqueuing: an out-of-range id would fault the
            // engine, and with batching that takes the whole batch with it.
            const int vocab = exec_vocab();
            for (int i = 0; i < seq_len; ++i) {
                if (token_ids[i] < 0 || token_ids[i] >= vocab) {
                    bad_request("token id " + std::to_string(token_ids[i])
                        + " at position " + std::to_string(i)
                        + " is outside the vocabulary [0, "
                        + std::to_string(vocab) + ")");
                    return;
                }
            }

            // No document-length rejection here any more. Chunked prefill
            // splits arbitrarily long documents into per-chunk segments that
            // each fit the engine ceiling, so length is a scheduling concern,
            // not a correctness one. The only hard bounds left: a single
            // chunk bigger than the ceiling when splitting cannot shrink it
            // (chunk_tokens=0 AND S > max_tokens), and the operator's
            // --max-doc-tokens if set.
            if (runtime.batch_cfg.max_doc_tokens > 0
                && seq_len > runtime.batch_cfg.max_doc_tokens) {
                runtime.stat_bad_input.fetch_add(1, std::memory_order_relaxed);
                res.status = 413;
                res.set_content(json({{"error", "input of " + std::to_string(seq_len)
                    + " tokens exceeds the configured document limit of "
                    + std::to_string(runtime.batch_cfg.max_doc_tokens)}}).dump(),
                    "application/json");
                return;
            }
            if (runtime.batch_cfg.chunk_tokens <= 0
                && seq_len > exec_max_tokens()) {
                runtime.stat_bad_input.fetch_add(1, std::memory_order_relaxed);
                res.status = 413;
                res.set_content(json({{"error", "input of " + std::to_string(seq_len)
                    + " tokens exceeds the engine limit of "
                    + std::to_string(exec_max_tokens())
                    + " and chunking is disabled (chunk-tokens 0)"}}).dump(),
                    "application/json");
                return;
            }

            // `runs` repeats the inference for benchmarking. It is clamped
            // because each repeat occupies the single engine, and an unbounded
            // value lets one client stall every other request.
            constexpr int kMaxRuns = 100;
            int runs = std::clamp(body.value("runs", 1), 1, kMaxRuns);

            runtime.stat_requests.fetch_add(1, std::memory_order_relaxed);

            std::vector<int32_t> labels;
            std::vector<float> boost;   // per-token boost probs (stride > 1)
            double min_ms = 1e9;
            double total_ms = 0;
            double queue_wait_ms = 0;
            int batch_size = 1, batch_tokens = seq_len;

            auto t_submit = std::chrono::high_resolution_clock::now();
            std::vector<float> doc_logits;   // stitched chunk logits (global Viterbi)
            for (int r = 0; r < runs; ++r) {
                auto job = std::make_shared<Job>();
                job->token_ids = token_ids;
                std::shared_ptr<DocState> doc;
                if (!enqueue_document(job, doc)) {
                    res.status = 503;
                    res.set_header("Retry-After", "1");
                    res.set_content(json({
                        {"error", "server busy: request queue is full"},
                        {"queue_depth", runtime.batch_cfg.max_queue_depth}
                    }).dump(), "application/json");
                    return;
                }
                // Wait for completion while polling for client disconnection so
                // abandoned chunked documents cancel remaining work promptly.
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(job->m);
                        if (job->cv.wait_for(lk, std::chrono::milliseconds(50),
                                             [&] { return job->done; }))
                            break;
                    }
                    // Socket polling does not belong in the job's critical
                    // section; completion and cancellation use separate state.
                    if (req.is_connection_closed()) {
                        abandon_request(job, doc);
                        return;
                    }
                }
                if (!job->error.empty()) {
                    res.status = 500;
                    res.set_content(json({{"error", job->error}}).dump(),
                                    "application/json");
                    return;
                }
                total_ms += job->compute_ms;
                if (job->compute_ms < min_ms) min_ms = job->compute_ms;
                queue_wait_ms = job->queue_wait_ms;
                batch_size = job->batch_size;
                batch_tokens = job->batch_tokens;
                labels = std::move(job->labels);
                boost = std::move(job->boost);
                doc_logits = std::move(job->logits);
            }
            auto t_done = std::chrono::high_resolution_clock::now();
            double e2e_ms = std::chrono::duration<double, std::milli>(
                t_done - t_submit).count();

            // Chunked document under a Viterbi decode stack: run one globally
            // constrained Viterbi pass over the stitched document logits.
            if (!doc_logits.empty() && runtime.viterbi.enabled()
                    && doc_logits.size()
                           == token_ids.size() * static_cast<size_t>(runtime.viterbi.num_labels()))
                labels = runtime.viterbi.decode(doc_logits.data(),
                                          static_cast<int>(token_ids.size()));

            // Decode to label names. Post-processing order matters:
            //   whitelist (label level) -> spans -> merge fragments ->
            //   char_ranges -> rule layer -> final mask
            apply_label_whitelist(runtime.post.label_names,
                                  runtime.post.label_whitelist, labels);
            json spans = decode_spans(labels, context.id2label);
            // Fragment merging exists for argmax flapping. Under the decode
            // stack the label path is a legal BIOES sequence, and the
            // reference decoder keeps two adjacent same-type spans separate
            // (E then B); merging them here would diverge from it.
            if (runtime.post.merge_enabled && !runtime.viterbi.enabled())
                spans = merge_spans(spans);

            // Compute char-level ranges and masked text when original text is available
            json char_ranges = json::array();
            std::string masked_text;
            if (body.contains("text") && body["text"].is_string() && runtime.tokenizer) {
                std::string orig = body["text"].get<std::string>();
                // Everything below is O(text) and runs without the tokenizer
                // lock (token lengths come from a table built at startup).
                const std::vector<int32_t> char_of_byte = utf8_char_of_byte(orig);
                const std::vector<int> tok_off =
                    token_byte_offsets_exact(token_ids, runtime.tokenizer.get());
                {
                    auto [cr, mt] = compute_char_ranges_and_mask(spans, tok_off, orig,
                                                                 char_of_byte);
                    char_ranges = std::move(cr);
                    masked_text = std::move(mt);
                }
                // Per-checkpoint decode policy (decode_l1): gazetteer
                // boost -> fragment suppression -> service-number -> title.
                if (runtime.decode.enabled) {
                    const std::vector<size_t> tok_byte(tok_off.begin(), tok_off.end());
                    if (pii::apply_guards(orig, char_ranges, tok_byte, boost,
                                          runtime.decode)) {
                        masked_text = mask_from_ranges(orig, char_ranges);
                    }
                }
                // Rule layer: deterministic patterns the model misses, added
                // only where the model found nothing. Rebuild the mask with
                // the extended ranges.
                if (runtime.post.rules_enabled) {
                    json extended;
                    int added = apply_rule_layer(orig, char_ranges, extended,
                                                 runtime.rule_table, char_of_byte);
                    if (added > 0) {
                        char_ranges = std::move(extended);
                        masked_text = mask_from_ranges(orig, char_ranges);
                    }
                }
                // Guards and rules can leave overlapping ranges (an address
                // extended over the next span, a boost merged into one span
                // but overlapping another). Overlaps garbled masked_text
                // ("[private_address]ddress]"); resolve them, never
                // uncovering a character.
                if (normalize_ranges(char_ranges))
                    masked_text = mask_from_ranges(orig, char_ranges);
            }

            json result = {
                {"labels", labels},
                {"spans", spans},
                {"char_ranges", char_ranges},
                {"masked_text", masked_text},
                {"num_tokens", seq_len},
                {"latency_ms", std::round(min_ms * 100) / 100},
                {"avg_ms", std::round((total_ms / runs) * 100) / 100},
                {"min_ms", std::round(min_ms * 100) / 100},
                {"max_ms", std::round(total_ms * 100) / 100},
                {"e2e_ms", std::round(e2e_ms * 100) / 100},
                {"queue_wait_ms", std::round(queue_wait_ms * 100) / 100},
                {"batch_size", batch_size},
                {"batch_tokens", batch_tokens},
                {"tokens_per_sec", std::round(seq_len * 1000.0 / min_ms * 10) / 10},
                {"backend", "cpp"},
                {"model", "cpp"},
                {"runs", runs},
                {"cpu_peak", 0.0},
                {"cpu_avg", 0.0}
            };
            res.set_content(result.dump(), "application/json");

        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        }
    });

    // ── POST /api/tokenize ────────────────────────────────
    svr.Post("/api/tokenize", [&](const httplib::Request& req, httplib::Response& res) {
        try {
            json body;
            try {
                body = req.body.empty() ? json::object() : json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", std::string("invalid JSON body: ") + e.what()}}).dump(),
                                "application/json");
                return;
            }
            if (!body.contains("text") || !body["text"].is_string() || !runtime.tokenizer) {
                res.status = 400;
                res.set_content(json({{"error", "Send {\"text\":\"...\"} with a loaded tokenizer"}}).dump(), "application/json");
                return;
            }
            std::string text = body["text"].get<std::string>();
            std::vector<int32_t> token_ids;
            {
                std::lock_guard<std::mutex> tk(runtime.tokenizer_mutex);
                token_ids = runtime.tokenizer->Encode(text);
            }
            json result = {
                {"token_ids", token_ids},
                {"num_tokens", (int)token_ids.size()}
            };
            res.set_content(result.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        }
    });

    // ── GET /api/stats ─────────────────────────────────────
    svr.Get("/api/stats", [&](const httplib::Request&, httplib::Response& res) {
        size_t depth;
        {
            std::lock_guard<std::mutex> lk(runtime.queue_mutex);
            depth = runtime.queue.size();
        }
        uint64_t batches = runtime.stat_batches.load();
        uint64_t breq = runtime.stat_batched_requests.load();
        uint64_t btok = runtime.stat_batched_tokens.load();
        json stats = {
            {"load_avg", {0.0, 0.0, 0.0}},
            {"memory", {{"percent", 0}}},
            {"threads", context.threads},
            {"requests", runtime.stat_requests.load()},
            {"rejected_queue_full", runtime.stat_rejected.load()},
            {"queue_depth", depth},
            {"max_queue_depth", runtime.batch_cfg.max_queue_depth},
            {"batches", batches},
            {"avg_batch_size", batches ? std::round((double)breq / batches * 100) / 100 : 0.0},
            {"avg_batch_tokens", batches ? std::round((double)btok / batches * 100) / 100 : 0.0},
            {"batching_enabled", runtime.batch_cfg.enabled},
            {"http_threads", runtime.batch_cfg.http_threads},
            {"bad_input", runtime.stat_bad_input.load()},
            {"batch_fallbacks", runtime.stat_batch_fallbacks.load()},
            {"vocab_size", exec_vocab()},
            {"max_tokens", exec_max_tokens()},
            {"max_batch_tokens", runtime.batch_cfg.max_batch_tokens},
            {"max_batch_size", runtime.batch_cfg.max_batch_size},
            {"max_wait_ms", runtime.batch_cfg.max_wait_ms},
            {"chunk_tokens", runtime.batch_cfg.chunk_tokens},
            {"chunk_policy", runtime.batch_cfg.chunk_policy},
            {"chunk_halo", runtime.batch_cfg.chunk_halo},
            {"max_doc_tokens", runtime.batch_cfg.max_doc_tokens},
            {"rules_enabled", runtime.post.rules_enabled},
            {"span_merge_enabled", runtime.post.merge_enabled},
            {"labels_whitelisted", runtime.post.label_whitelist.empty()
                ? -1 : static_cast<int>(runtime.post.label_whitelist.size())}
        };
        res.set_content(stats.dump(2), "application/json");
    });

}

} // namespace pii::server
