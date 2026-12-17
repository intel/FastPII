// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Exercise the actual queue implementation without loading weights or running
// forwards. Allocation failure injection covers construction AND publication.
#include <cstdlib>
#include <new>
#include <cstdio>

static thread_local bool measuring = false;
static thread_local size_t allocated = 0;
static thread_local long fail_after = -1;
void* operator new(size_t n) {
    if (measuring) {
        if (fail_after == 0) { fail_after = -1; throw std::bad_alloc(); }
        if (fail_after > 0) --fail_after;
        allocated += n;
    }
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

#include "server/state.h"
#include "server/queue.h"
using namespace pii::server;

int main(int argc, char** argv) {
    runtime.exec_max = 2048;
    runtime.batch_cfg.max_queue_depth = 1;
    runtime.batch_cfg.chunk_tokens = 256;
    std::vector<std::string> names{"O"};
    for (int c = 0; c < 12; ++c)
        for (char tag : {'B', 'I', 'E', 'S'})
            names.push_back(std::string(1, tag) + "-cat" + std::to_string(c));
    runtime.viterbi.build(names, nullptr);
    auto req = std::make_shared<Job>();
    req->token_ids.resize(200000, 1);
    if (argc > 1 && std::string(argv[1]) == "reject") {
        runtime.queued_plain = 1;
        std::shared_ptr<DocState> doc;
        allocated = 0;
        measuring = true;
        auto start = std::chrono::steady_clock::now();
        bool accepted = enqueue_document(req, doc);
        measuring = false;
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::printf("accepted=%d allocation_bytes=%zu elapsed_ms=%.3f\n",
                    accepted, allocated, ms);
        return accepted || allocated > 4096 || !runtime.queue.empty();
    }
    req->token_ids.resize(16384);
    const bool seeded = argc > 1 && std::string(argv[1]) == "rollback-existing";
    auto plain = std::make_shared<Job>();
    plain->token_ids = {1};
    runtime.batch_cfg.max_queue_depth = seeded ? 2 : 1;
    int failures = 0;
    for (long nth = 0; nth < 1000; ++nth) {
        std::deque<std::shared_ptr<Job>> fresh;
        runtime.queue.swap(fresh);
        runtime.queued_plain = 0;
        runtime.docs_inflight = 0;
        if (seeded) {
            runtime.queue.push_back(plain);
            runtime.queued_plain = 1;
        }
        std::shared_ptr<DocState> doc;
        bool threw = false, accepted = false;
        fail_after = nth;
        measuring = true;
        try { accepted = enqueue_document(req, doc); }
        catch (const std::bad_alloc&) { threw = true; }
        measuring = false;
        fail_after = -1;
        if (threw) {
            ++failures;
            if (runtime.queue.size() != size_t(seeded) || runtime.docs_inflight != 0
                || runtime.queued_plain != size_t(seeded) || (seeded && runtime.queue.front() != plain)) {
                std::printf("FAIL allocation=%ld leaves queue=%zu docs=%ld plain=%zu\n",
                            nth, runtime.queue.size(), long(runtime.docs_inflight.load()), runtime.queued_plain);
                return 1;
            }
        } else {
            if (!accepted || runtime.queue.size() != 64 + size_t(seeded) || runtime.docs_inflight != 1) return 1;
            // Cancelling every chunk must release exactly one admission slot.
            doc->cancelled = true;
            auto batch = collect_batch();
            if (batch.size() != size_t(seeded) || !runtime.queue.empty() || runtime.docs_inflight != 0
                || runtime.queued_plain != 0 || (seeded && batch.front() != plain)) return 1;
            std::printf("PASS %d allocation failure points; cancellation releases slot; existing=%d\n", failures, seeded);
            return 0;
        }
    }
    return 1;
}
