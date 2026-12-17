// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include <poll.h>
#include <unistd.h>
#include "distributed.h"
#include "ipc.h"
#include "queue.h"

namespace pii::server {
static void repush_front(const std::vector<std::shared_ptr<Job>>& batch) {
    {
        std::lock_guard<std::mutex> lk(runtime.queue_mutex);
        runtime.queue.insert(runtime.queue.begin(), batch.begin(), batch.end());
        for (const auto& j : batch)
            if (!j->doc) ++runtime.queued_plain;
    }
    runtime.queue_cv.notify_one();
}

static void fail_job(const std::shared_ptr<Job>& j, const std::string& err) {
    j->error = err;
    if (j->doc) retire_chunk(j, /*ran=*/true);
    else finish(j);
}

static void fail_jobs(const std::vector<std::shared_ptr<Job>>& batch,
                      const std::string& err) {
    for (auto& j : batch) fail_job(j, err);
}

static void deliver_batch(const std::vector<std::shared_ptr<Job>>& batch,
                          std::vector<std::vector<int32_t>>&& results,
                          std::vector<std::vector<float>>&& boosts,
                          std::vector<std::vector<float>>&& logits,
                          std::vector<std::string>&& errors,
                          double ms, size_t packed_tokens,
                          std::chrono::steady_clock::time_point now) {
    for (size_t i = 0; i < batch.size(); ++i) {
        auto& j = batch[i];
        j->compute_ms = ms;
        j->batch_size = static_cast<int>(batch.size());
        j->batch_tokens = static_cast<int>(packed_tokens);
        j->queue_wait_ms = std::chrono::duration<double, std::milli>(
            now - j->enqueued_at).count();
        if (i < errors.size() && errors[i].empty()) j->labels = std::move(results[i]);
        else if (i < errors.size()) j->error = errors[i];
        else j->error = "worker returned no result";
        if (i < boosts.size()) j->boost = std::move(boosts[i]);
        if (i < logits.size()) j->logits = std::move(logits[i]);
        if (j->error.empty() && j->labels.size() != j->token_ids.size())
            j->error = "worker returned " + std::to_string(j->labels.size())
                + " labels for " + std::to_string(j->token_ids.size()) + " tokens";

        if (j->doc) retire_chunk(j, /*ran=*/true);
        else finish(j);
    }
}

static void handle_worker_death(size_t idx) {
    std::vector<std::shared_ptr<Job>> orphan;
    {
        std::lock_guard<std::mutex> lk(runtime.pool_mu);
        WorkerConn& w = *runtime.pool[idx];
        if (w.fd >= 0) { ::close(w.fd); w.fd = -1; }
        w.alive = false;
        w.busy = false;
        const uint64_t id = w.current_id.exchange(0);
        auto it = runtime.pending.find(id);
        if (it != runtime.pending.end()) {
            orphan = std::move(it->second.jobs);
            runtime.pending.erase(it);
        }
    }
    std::cerr << "[scheduler] worker " << runtime.pool[idx]->path
              << " died; re-queueing " << orphan.size() << " job(s)\n";
    for (auto& j : orphan) {
        if (++j->retries > 3) fail_job(j, "worker failed repeatedly");
    }
    if (!orphan.empty()) {
        std::vector<std::shared_ptr<Job>> alive_jobs;
        for (auto& j : orphan) if (j->retries <= 3) alive_jobs.push_back(j);
        repush_front(alive_jobs);
    }
    runtime.pool_cv.notify_all();
}

static void reap_one(size_t idx) {
    std::string body;
    if (!read_frame_fd(runtime.pool[idx]->fd, body)) {
        handle_worker_death(idx);
        return;
    }
    json resp = json::parse(body, nullptr, false);
    if (resp.is_discarded()) {
        handle_worker_death(idx);
        return;
    }
    // Phase 1: validate identity fields before routing. Treat a wrong-typed
    // id/ms frame as an invalid worker response (disconnect, re-queue, 3 strikes).
    uint64_t id = 0;
    std::string head_err;
    if (!parse_response_head(resp, id, head_err)) {
        std::cerr << "[scheduler] malformed worker response: " << head_err << "\n";
        handle_worker_death(idx);
        return;
    }
    PendingBatch pb;
    {
        std::lock_guard<std::mutex> lk(runtime.pool_mu);
        auto it = runtime.pending.find(id);
        if (it == runtime.pending.end()) return;  // stale frame; ignore
        pb = std::move(it->second);
        runtime.pending.erase(it);
        runtime.pool[idx]->busy = false;
        runtime.pool[idx]->current_id = 0;
    }
    runtime.stat_batches.fetch_add(1, std::memory_order_relaxed);
    runtime.stat_batched_tokens.fetch_add(pb.packed_tokens, std::memory_order_relaxed);
    runtime.stat_batched_requests.fetch_add(pb.jobs.size(), std::memory_order_relaxed);

    // Phase 2: per-job results, already dequeued -- a malformed job is that
    // job's error, never a process-wide crash.
    WorkerResults wr;
    parse_worker_results(resp, pb.jobs.size(), wr);
    auto now = std::chrono::steady_clock::now();
    deliver_batch(pb.jobs, std::move(wr.labels), std::move(wr.boost),
                  std::move(wr.logits), std::move(wr.errors),
                  resp.value("ms", 0.0), pb.packed_tokens, now);
    runtime.pool_cv.notify_all();
}

void reaper_loop() {
    while (true) {
        std::vector<pollfd> pfds;
        std::vector<size_t> idxs;
        {
            std::lock_guard<std::mutex> lk(runtime.pool_mu);
            for (size_t i = 0; i < runtime.pool.size(); ++i) {
                if (runtime.pool[i]->alive) {
                    pfds.push_back({runtime.pool[i]->fd, POLLIN, 0});
                    idxs.push_back(i);
                }
            }
        }
        if (pfds.empty()) {
            usleep(200'000);
            continue;
        }
        int r = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 500);
        if (r <= 0) continue;
        for (size_t k = 0; k < pfds.size(); ++k) {
            if (pfds[k].revents & (POLLIN | POLLHUP | POLLERR)) {
                reap_one(idxs[k]);
            }
        }
    }
}

void scheduler_loop_distributed() {
    // Wait for at least one worker before serving traffic.
    {
        std::unique_lock<std::mutex> lk(runtime.pool_mu);
        runtime.pool_cv.wait(lk, [] {
            if (runtime.shutdown) return true;
            for (auto& w : runtime.pool) if (w->alive) return true;
            return false;
        });
    }
    uint64_t rr = 0;
    for (;;) {
        int idx = -1;
        {
            std::unique_lock<std::mutex> lk(runtime.pool_mu);
            runtime.pool_cv.wait(lk, [] {
                if (runtime.shutdown) return true;
                for (auto& w : runtime.pool) if (w->alive && !w->busy) return true;
                return false;
            });
            if (runtime.shutdown) {
                bool inflight = false;
                for (auto& w : runtime.pool) if (w->busy) inflight = true;
                bool queue_empty;
                {
                    // Every nested pool/queue acquisition uses this order.
                    std::lock_guard<std::mutex> qlk(runtime.queue_mutex);
                    queue_empty = runtime.queue.empty();
                }
                if (!inflight && queue_empty && runtime.pending.empty()) return;
                continue;  // keep draining via collect_batch below
            }
            for (size_t k = 0; k < runtime.pool.size(); ++k) {
                size_t cand = (rr + k) % runtime.pool.size();
                if (runtime.pool[cand]->alive && !runtime.pool[cand]->busy) {
                    idx = static_cast<int>(cand);
                    break;
                }
            }
        }
        if (idx < 0) continue;

        auto batch = collect_batch();
        if (batch.empty()) {
            std::lock_guard<std::mutex> lk(runtime.pool_mu);
            bool inflight = false;
            for (auto& w : runtime.pool) if (w->busy) inflight = true;
            std::lock_guard<std::mutex> qlk(runtime.queue_mutex);
            if (runtime.shutdown && runtime.queue.empty() && !inflight && runtime.pending.empty())
                return;
            continue;
        }
        ++rr;

        std::vector<int32_t> packed;
        std::vector<int32_t> offsets;
        std::vector<int32_t> pos_bases;
        offsets.reserve(batch.size() + 1);
        pos_bases.reserve(batch.size());
        offsets.push_back(0);
        for (auto& j : batch) {
            packed.insert(packed.end(), j->token_ids.begin(), j->token_ids.end());
            offsets.push_back(static_cast<int32_t>(packed.size()));
            pos_bases.push_back(j->rope_base);
        }
        const uint64_t id = runtime.next_req_id.fetch_add(1);
        std::vector<uint8_t> want_logits;
        want_logits.reserve(batch.size());
        for (auto& j : batch) want_logits.push_back(j->want_logits ? 1 : 0);
        json req = {{"id", id}, {"token_ids", packed},
                    {"seq_offsets", offsets}, {"pos_bases", pos_bases},
                    {"want_logits", want_logits}, {"defer_decode", want_logits}};
        bool sent = false;
        {
            std::lock_guard<std::mutex> lk(runtime.pool_mu);
            WorkerConn& w = *runtime.pool[idx];
            if (w.alive && !w.busy && write_frame_fd(w.fd, req.dump())) {
                w.busy = true;
                w.current_id = id;
                runtime.pending[id] = {std::move(batch), packed.size(),
                                 std::chrono::steady_clock::now()};
                sent = true;
            }
        }
        if (!sent) {
            // Worker died between pick and send (or write failed). The reaper
            // (or this branch) has marked it dead; put the work back.
            handle_worker_death(static_cast<size_t>(idx));
            repush_front(batch);
        }
    }
}


} // namespace pii::server
