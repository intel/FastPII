// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "state.h"
#include "compute.h"
#include "queue.h"
#include "runtime.h"

namespace pii::server {
void scheduler_loop() {
    for (;;) {
        auto batch = collect_batch();
        if (batch.empty()) {
            std::lock_guard<std::mutex> lk(runtime.queue_mutex);
            if (runtime.shutdown && runtime.queue.empty()) return;
            continue;
        }

        std::vector<int32_t> packed;
        std::vector<int32_t> offsets;
        // Absolute RoPE origins; zero for plain requests, span start for
        // chunks of a chunked-prefill document. int32 is plenty: positions
        // are bounded by the HTTP payload cap (~8 MB => <2M tokens).
        std::vector<int32_t> pos_bases;
        offsets.reserve(batch.size() + 1);
        pos_bases.reserve(batch.size());
        offsets.push_back(0);
        for (auto& j : batch) {
            packed.insert(packed.end(), j->token_ids.begin(), j->token_ids.end());
            offsets.push_back(static_cast<int32_t>(packed.size()));
            pos_bases.push_back(j->rope_base);
        }

        std::vector<uint8_t> want_logits(batch.size(), 0);
        bool any_logits = false;
        for (size_t i = 0; i < batch.size(); ++i)
            if (batch[i]->want_logits) want_logits[i] = 1, any_logits = true;

        auto now = std::chrono::steady_clock::now();
        auto t0 = std::chrono::high_resolution_clock::now();
        bool ok = true;
        std::string err;
        std::vector<std::vector<int32_t>> results;
        std::vector<std::vector<float>> boost_results;
        std::vector<std::vector<float>> logits_results;
        try {
            results = runtime.engine.predict_packed(packed.data(), offsets.data(),
                                              static_cast<int>(batch.size()),
                                              pos_bases.data(),
                                              decode_boost_active()
                                                  ? &boost_results : nullptr,
                                              any_logits ? &logits_results : nullptr,
                                              want_logits.data(), want_logits.data());
        } catch (const std::exception& e) {
            ok = false;
            err = e.what();
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        runtime.stat_batches.fetch_add(1, std::memory_order_relaxed);
        runtime.stat_batched_tokens.fetch_add(packed.size(), std::memory_order_relaxed);
        runtime.stat_batched_requests.fetch_add(batch.size(), std::memory_order_relaxed);

        // A batch is shared fate by construction, so one bad request would fail
        // up to max_batch_size innocent ones. Fall back to running the batch one
        // request at a time to isolate the offender.
        std::vector<bool> individual_ok;
        std::vector<std::string> individual_err;
        if (!ok && batch.size() > 1) {
            runtime.stat_batch_fallbacks.fetch_add(1, std::memory_order_relaxed);
            individual_ok.assign(batch.size(), false);
            individual_err.assign(batch.size(), std::string());
            results.assign(batch.size(), {});
            for (size_t i = 0; i < batch.size(); ++i) {
                const int32_t solo_off[2] = {
                    0, static_cast<int32_t>(batch[i]->token_ids.size())};
                const int32_t solo_base = batch[i]->rope_base;
                try {
                    std::vector<std::vector<float>> solo_boost, solo_logits;
                    auto r = runtime.engine.predict_packed(
                        batch[i]->token_ids.data(), solo_off, 1,
                        &solo_base,
                        decode_boost_active() ? &solo_boost : nullptr,
                        &solo_logits, &want_logits[i], &want_logits[i]);
                    results[i] = std::move(r[0]);
                    if (!solo_boost.empty())
                        batch[i]->boost = std::move(solo_boost[0]);
                    batch[i]->logits = std::move(solo_logits[0]);
                    individual_ok[i] = true;
                } catch (const std::exception& e) {
                    individual_err[i] = e.what();
                }
            }
        }

        for (size_t i = 0; i < batch.size(); ++i) {
            auto& j = batch[i];
            j->compute_ms = ms;
            j->batch_size = static_cast<int>(batch.size());
            j->batch_tokens = static_cast<int>(packed.size());
            j->queue_wait_ms = std::chrono::duration<double, std::milli>(
                now - j->enqueued_at).count();
            if (ok) {
                j->labels = std::move(results[i]);
                if (i < boost_results.size())
                    j->boost = std::move(boost_results[i]);
                if (i < logits_results.size())
                    j->logits = std::move(logits_results[i]);
            } else if (!individual_ok.empty()) {
                if (individual_ok[i]) j->labels = std::move(results[i]);
                else j->error = individual_err[i];
            } else {
                j->error = err;
            }

            if (j->doc) retire_chunk(j, /*ran=*/true);
            else finish(j);
        }
    }
}


} // namespace pii::server
