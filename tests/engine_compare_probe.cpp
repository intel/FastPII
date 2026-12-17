// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Forward-pass comparison probe: executes JSON cases ({"id", "tokens",
// optional "chunk_tokens" with required "halo" when non-zero, and optional
// "iters"}), writes binary FP32 logits to OUTPUT_DIR, and records per-case
// timing and RSS to RESULTS.jsonl.
// Times only the production forward call; no HTTP, tokenizer or decoding.
#include "pii/model.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sys/resource.h>
#include <unistd.h>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
static long rss_kib() {
    std::ifstream in("/proc/self/statm");
    long total = 0, resident = 0;
    in >> total >> resident;
    return resident * sysconf(_SC_PAGESIZE) / 1024;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: engine_compare_probe CHECKPOINT THREADS CASES.json OUTPUT_DIR RESULTS.jsonl\n";
        return 2;
    }
    try {
        std::ifstream cases_file(argv[3]);
        json cases;
        cases_file >> cases;
        std::ofstream results(argv[5]);
        results.exceptions(std::ios::badbit | std::ios::failbit);
        pii::PiiEngine engine;
        auto t = Clock::now();
        engine.load(argv[1], std::stoi(argv[2]));
        results << json({{"kind", "load"}, {"load_ms", ms(t)}, {"rss_kib", rss_kib()},
                         {"threads", std::stoi(argv[2])}}).dump() << std::endl;
        // perf stat --delay=-1 --control=fifo:CTL,ACK: exclude loading and
        // warmup from hardware counters. The driver owns both FIFOs.
        std::ofstream perf_ctl;
        std::ifstream perf_ack;
        if (const char* ctl = std::getenv("PII_COMPARE_PERF_CTL")) {
            perf_ctl.open(ctl);
            perf_ack.open(std::getenv("PII_COMPARE_PERF_ACK"));
        }
        const auto perf_command = [&](const char* command) {
            if (!perf_ctl.is_open()) return;
            perf_ctl << command << std::endl;
            std::string ack;
            if (!std::getline(perf_ack, ack)) throw std::runtime_error("perf control acknowledgement missing");
        };
        for (const auto& c : cases) {
            const std::string id = c.at("id");
            const auto sequences = c.at("tokens").get<std::vector<std::vector<int32_t>>>();
            std::vector<int32_t> tokens, offsets{0};
            for (const auto& seq : sequences) {
                tokens.insert(tokens.end(), seq.begin(), seq.end());
                offsets.push_back(static_cast<int32_t>(tokens.size()));
            }
            std::vector<float> logits;
            const auto forward = [&] {
                const int chunk = c.value("chunk_tokens", 0);
                if (!chunk) {
                    logits = engine.forward_packed(tokens.data(), offsets.data(), sequences.size());
                    return;
                }
                // Common-window comparison: same reset positions and halo in
                // all backends. This is not the production server scheduler.
                if (sequences.size() != 1) throw std::runtime_error("chunked case must contain one document");
                const int halo = c.at("halo");
                logits.clear();
                for (int begin = 0; begin < static_cast<int>(tokens.size()); begin += chunk) {
                    const int end = std::min<int>(tokens.size(), begin + chunk);
                    const int lo = std::max(0, begin - halo);
                    const int hi = std::min<int>(tokens.size(), end + halo);
                    auto part = engine.forward(tokens.data() + lo, hi - lo);
                    const size_t labels = part.size() / (hi - lo);
                    logits.insert(logits.end(), part.begin() + (begin - lo) * labels,
                                  part.begin() + (end - lo) * labels);
                }
            };
            t = Clock::now();
            forward();
            const double first_ms = ms(t);
            // Write the first output before timing: comparison must not pick a
            // convenient repetition if an implementation is non-deterministic.
            std::ofstream raw(std::string(argv[4]) + "/" + id + ".f32", std::ios::binary);
            raw.exceptions(std::ios::badbit | std::ios::failbit);
            raw.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
            const int count = c.value("iters", 7);
            if (count > 0) forward();
            std::vector<double> times;
            if (count > 0) perf_command("enable");
            for (int i = 0; i < count; ++i) {
                t = Clock::now();
                forward();
                times.push_back(ms(t));
            }
            if (count > 0) perf_command("disable");
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            results << json({{"kind", "case"}, {"id", id}, {"first_ms", first_ms},
                             {"samples_ms", times}, {"tokens", tokens.size()}, {"batch", sequences.size()},
                             {"rss_kib", rss_kib()}, {"peak_rss_kib", usage.ru_maxrss},
                             {"logits_count", logits.size()}}).dump() << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "comparison probe: " << e.what() << '\n';
        return 1;
    }
}
