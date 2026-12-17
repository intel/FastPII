// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include "queue.h"
#include "runtime.h"
#include <stdexcept>

namespace pii::server {
static size_t admitted_requests_locked() {
    return runtime.queued_plain + static_cast<size_t>(std::max<int64_t>(0, runtime.docs_inflight.load()));
}

static bool enqueue_job(const std::shared_ptr<Job>& job,
                        bool bypass_depth = false) {
    {
        std::lock_guard<std::mutex> lk(runtime.queue_mutex);
        if (!bypass_depth && admitted_requests_locked() >= runtime.batch_cfg.max_queue_depth) {
            runtime.stat_rejected.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        job->enqueued_at = std::chrono::steady_clock::now();
        runtime.queue.push_back(job);
        if (!job->doc) ++runtime.queued_plain;
    }
    runtime.queue_cv.notify_one();
    return true;
}

void finish(const std::shared_ptr<Job>& job) {
    {
        std::lock_guard<std::mutex> lk(job->m);
        job->done = true;
    }
    job->cv.notify_one();
}

void retire_chunk(const std::shared_ptr<Job>& j, bool ran) {
    if (!j->doc) throw std::logic_error("retire_chunk requires a chunk job");
    DocState& doc = *j->doc;
    bool last = false, complete = false, failed = false;
    std::string error;
    {
        std::lock_guard<std::mutex> lk(doc.m);
        if (ran && !doc.cancelled && !doc.failed) {
            // Validate that the chunk result covers the full computed span
            // (including halo) before copying into the document buffers.
            const size_t len = j->token_ids.size();
            const int st = decode_boost_stride();
            const size_t L = static_cast<size_t>(runtime.viterbi.num_labels());
            std::string bad = j->error;
            if (bad.empty() && j->labels.size() != len)
                bad = "chunk result has " + std::to_string(j->labels.size())
                    + " labels for " + std::to_string(len) + " tokens";
            if (bad.empty() && !doc.logits.empty() && j->logits.size() != len * L)
                bad = "chunk result is missing its logits";
            if (bad.empty()) {
                const int64_t n = j->emit_end - j->emit_begin;
                const int64_t off = j->emit_begin - j->pos_base;
                std::copy(j->labels.begin() + off, j->labels.begin() + off + n,
                          doc.labels.begin() + j->emit_begin);
                if (!doc.boost.empty() && st > 0
                        && j->boost.size() == len * static_cast<size_t>(st)) {
                    std::copy(j->boost.begin() + off * st,
                              j->boost.begin() + (off + n) * st,
                              doc.boost.begin() + j->emit_begin * st);
                }
                if (!doc.logits.empty()) {
                    std::copy(j->logits.begin() + off * L,
                              j->logits.begin() + (off + n) * L,
                              doc.logits.begin() + j->emit_begin * L);
                }
            } else {
                doc.failed = true;
                doc.error = bad;
            }
        }
        last = --doc.pending == 0;
        complete = last && !doc.cancelled;
        if (complete) {
            failed = doc.failed;
            error = doc.error;
        }
    }
    if (last) runtime.docs_inflight.fetch_sub(1);
    if (complete) {
        auto req = doc.request;
        if (failed) {
            req->error = error.empty() ? "chunked inference failed" : error;
        } else {
            req->labels = std::move(doc.labels);
            if (!doc.boost.empty()) req->boost = std::move(doc.boost);
            if (!doc.logits.empty()) req->logits = std::move(doc.logits);
        }
        finish(req);
    }
}

bool enqueue_document(const std::shared_ptr<Job>& req,
                             std::shared_ptr<DocState>& doc_out) {
    const int64_t S64 = static_cast<int64_t>(req->token_ids.size());

    // Halo policy: explicit --chunk-halo wins; otherwise derive from
    // --chunk-policy. Each layer uses a 128-token bidirectional window across
    // 8 layers (1024-token full receptive field): "balanced" uses one window
    // (128), and "exact" uses half the receptive field (512).
    const int window = std::max(runtime.config.left_context, runtime.config.right_context);
    const int receptive_field = runtime.config.num_layers * window;
    int halo = runtime.batch_cfg.chunk_halo;
    if (halo <= 0) {
        halo = (runtime.batch_cfg.chunk_policy == "exact")
            ? std::max(window, receptive_field / 2)   // 512 at 8x128
            : window;
    }
    halo = std::min(halo, receptive_field);   // beyond the field adds nothing

    // Emitted tokens per chunk: the user's --chunk-tokens, clamped so that
    // one chunk (emit + both halos) fits the engine ceiling. A halo that
    // leaves no sensible emit room is shrunk instead of starving the
    // document into thousands of 2-token chunks: we never let emit fall
    // below 256 tokens (below that, chunking overhead dominates), so the
    // effective halo is capped at (ceiling-256)/2.
    const int ceiling = exec_max_tokens();
    const int max_halo = std::max(0, (ceiling - runtime.min_emit) / 2);
    if (halo > max_halo) halo = max_halo;
    int emit = runtime.batch_cfg.chunk_tokens;
    if (emit > 0) emit = std::min(std::max(emit, runtime.min_emit),
                                  ceiling - 2 * halo);
    if (emit <= 0 || S64 <= emit) return enqueue_job(req);

    // Reserve BEFORE allocating O(document * labels) buffers. A rejected
    // document must not allocate its logits or construct hundreds of chunks.
    // The reservation counts during construction, which happens off-lock.
    {
        std::lock_guard<std::mutex> lk(runtime.queue_mutex);
        if (admitted_requests_locked() >= runtime.batch_cfg.max_queue_depth) {
            runtime.stat_rejected.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        runtime.docs_inflight.fetch_add(1);
    }
    try {
        auto doc = std::make_shared<DocState>();
        const int64_t total = (S64 + emit - 1) / emit;
        doc->labels.resize(S64);
        if (decode_boost_active())
            doc->boost.resize(S64 * decode_boost_stride());
        if (runtime.viterbi.enabled())
            doc->logits.resize(static_cast<size_t>(S64) * runtime.viterbi.num_labels());
        doc->request = req;
        doc->total_tokens = S64;
        doc->pending = static_cast<int>(total);

        std::vector<std::shared_ptr<Job>> chunks;
        chunks.reserve(total);
        for (int64_t eb = 0; eb < S64; eb += emit) {
            const int64_t ee = std::min<int64_t>(S64, eb + emit);
            const int64_t b = std::max<int64_t>(0, eb - halo);
            const int64_t e = std::min<int64_t>(S64, ee + halo);
            auto c = std::make_shared<Job>();
            c->token_ids.assign(req->token_ids.begin() + b,
                                req->token_ids.begin() + e);
            c->doc = doc;
            c->want_logits = runtime.viterbi.enabled();
            c->emit_begin = eb;
            c->emit_end = ee;
            c->pos_base = b;
            c->rope_base = runtime.decode.chunk_positions == "per_window"
                               ? 0 : static_cast<int32_t>(b);
            chunks.push_back(std::move(c));
        }
        {
            std::lock_guard<std::mutex> lk(runtime.queue_mutex);
            const size_t old_size = runtime.queue.size();
            const auto now = std::chrono::steady_clock::now();
            try {
                for (auto& c : chunks) {
                    c->enqueued_at = now;
                    runtime.queue.push_back(std::move(c));
                }
            } catch (...) {
                // deque growth can throw after publishing only some chunks.
                // Roll back under the same lock, before any chunk can run.
                while (runtime.queue.size() > old_size) runtime.queue.pop_back();
                throw;
            }
        }
        doc_out = std::move(doc);
    } catch (...) {
        runtime.docs_inflight.fetch_sub(1);
        throw;
    }
    runtime.queue_cv.notify_all();
    return true;
}

void abandon_request(const std::shared_ptr<Job>& req,
                            const std::shared_ptr<DocState>& doc) {
    req->abandoned = true;
    if (doc) doc->cancelled = true;
    runtime.stat_abandoned.fetch_add(1, std::memory_order_relaxed);
    runtime.queue_cv.notify_one();
}

std::vector<std::shared_ptr<Job>> collect_batch() {
    using clock = std::chrono::steady_clock;
    std::unique_lock<std::mutex> lk(runtime.queue_mutex);
    while (runtime.queue.empty() && !runtime.shutdown) runtime.queue_cv.wait(lk);
    if (runtime.queue.empty()) return {};   // shutdown with nothing left to drain

    // Drop work whose client is gone (or whose document was cancelled).
    std::vector<std::shared_ptr<Job>> dropped_chunks;
    for (auto it = runtime.queue.begin(); it != runtime.queue.end();) {
        const auto& j = *it;
        if (j->doc ? j->doc->cancelled.load() : j->abandoned.load()) {
            if (j->doc) dropped_chunks.push_back(j);
            else --runtime.queued_plain;
            runtime.stat_dropped_jobs.fetch_add(1, std::memory_order_relaxed);
            it = runtime.queue.erase(it);
        } else {
            ++it;
        }
    }
    if (!dropped_chunks.empty()) {
        lk.unlock();
        for (auto& c : dropped_chunks) retire_chunk(c, /*ran=*/false);
        dropped_chunks.clear();
        lk.lock();
    }
    if (runtime.queue.empty()) return {};

    // Linger briefly so bursts coalesce instead of trickling through one by one.
    if (runtime.batch_cfg.enabled && runtime.batch_cfg.max_wait_ms > 0.0
        && runtime.queue.size() < static_cast<size_t>(runtime.batch_cfg.max_batch_size)) {
        auto deadline = clock::now()
            + std::chrono::microseconds(
                static_cast<long long>(runtime.batch_cfg.max_wait_ms * 1000.0));
        runtime.queue_cv.wait_until(lk, deadline, [] {
            return runtime.queue.size() >= static_cast<size_t>(runtime.batch_cfg.max_batch_size)
                   || runtime.shutdown;
        });
    }
    if (runtime.queue.empty()) return {};

    const auto now = clock::now();
    auto waited_ms = [&](const std::shared_ptr<Job>& j) {
        return std::chrono::duration<double, std::milli>(now - j->enqueued_at).count();
    };
    auto effective_size = [&](const std::shared_ptr<Job>& j) {
        const int shifts = static_cast<int>(std::min(waited_ms(j) / 100.0, 16.0));
        return static_cast<int64_t>(j->token_ids.size()) >> shifts;
    };

    std::vector<std::shared_ptr<Job>> batch;
    int tokens = 0;
    auto full = [&] {
        return !batch.empty()
            && (!runtime.batch_cfg.enabled
                || static_cast<int>(batch.size()) >= runtime.batch_cfg.max_batch_size);
    };
    auto fits = [&](const std::shared_ptr<Job>& j) {
        return batch.empty()
            || tokens + static_cast<int>(j->token_ids.size()) <= runtime.batch_cfg.max_batch_tokens;
    };
    auto take = [&](std::deque<std::shared_ptr<Job>>::iterator it) {
        tokens += static_cast<int>((*it)->token_ids.size());
        if (!(*it)->doc) --runtime.queued_plain;
        batch.push_back(std::move(*it));
        runtime.queue.erase(it);
    };

    // 1. starvation guard for documents. Without batching a batch is one
    //    job, so alternate with waiting plain requests instead.
    static bool last_batch_led_by_chunk = false;
    const bool may_lead = runtime.batch_cfg.enabled || runtime.queued_plain == 0
                          || !last_batch_led_by_chunk;
    for (auto it = runtime.queue.begin(); may_lead && it != runtime.queue.end(); ++it) {
        if ((*it)->doc) {
            if (waited_ms(*it) >= 500.0 || runtime.queued_plain == 0) take(it);
            break;   // FIFO: only the oldest chunk can qualify
        }
    }
    // 2. plain requests, SJF with aging
    while (!full()) {
        auto best = runtime.queue.end();
        int64_t best_size = 0;
        for (auto it = runtime.queue.begin(); it != runtime.queue.end(); ++it) {
            if ((*it)->doc || !fits(*it)) continue;
            const int64_t sz = effective_size(*it);
            if (best == runtime.queue.end() || sz < best_size) {
                best = it;
                best_size = sz;
            }
        }
        if (best == runtime.queue.end()) break;
        take(best);
    }
    // 3. chunks, document order
    for (size_t i = 0; i < runtime.queue.size() && !full();) {
        auto it = runtime.queue.begin() + static_cast<std::ptrdiff_t>(i);
        if ((*it)->doc && fits(*it)) take(it);
        else ++i;
    }
    last_batch_led_by_chunk = !batch.empty() && batch.front()->doc != nullptr;
    return batch;
}


} // namespace pii::server
