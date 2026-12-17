// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "pii/model.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <numeric>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <exception>
#include <random>
#include <algorithm>
#include <string>
#include <tbb/global_control.h>
#include <omp.h>

static void write_floats(const std::string& path, const float* data, size_t count) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), count * sizeof(float));
}

static std::vector<float> read_npy_f32(const std::string& path) {
    // Minimal .npy reader for f32 arrays (handles numpy 1.0 format)
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) { std::cerr << "Cannot open: " << path << std::endl; return {}; }

    // Read magic + version
    char magic[6]; f.read(magic, 6);
    char ver[2]; f.read(ver, 2);

    // Header length
    uint16_t hdr_len;
    if (ver[0] == 1) {
        f.read(reinterpret_cast<char*>(&hdr_len), 2);
    } else {
        uint32_t hdr_len32;
        f.read(reinterpret_cast<char*>(&hdr_len32), 4);
        hdr_len = static_cast<uint16_t>(hdr_len32);
    }

    // Skip header
    std::vector<char> hdr(hdr_len);
    f.read(hdr.data(), hdr_len);

    // Read remaining data as float32
    auto pos = f.tellg();
    f.seekg(0, std::ios::end);
    auto end = f.tellg();
    size_t data_bytes = end - pos;
    f.seekg(pos);

    std::vector<float> result(data_bytes / sizeof(float));
    f.read(reinterpret_cast<char*>(result.data()), data_bytes);
    return result;
}

static std::vector<int32_t> read_npy_i32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) { std::cerr << "Cannot open: " << path << std::endl; return {}; }

    char magic[6]; f.read(magic, 6);
    char ver[2]; f.read(ver, 2);
    uint16_t hdr_len;
    if (ver[0] == 1) { f.read(reinterpret_cast<char*>(&hdr_len), 2); }
    else { uint32_t h; f.read(reinterpret_cast<char*>(&h), 4); hdr_len = h; }
    std::vector<char> hdr(hdr_len);
    f.read(hdr.data(), hdr_len);

    auto pos = f.tellg();
    f.seekg(0, std::ios::end);
    size_t data_bytes = f.tellg() - pos;
    f.seekg(pos);

    std::vector<int32_t> result(data_bytes / sizeof(int32_t));
    f.read(reinterpret_cast<char*>(result.data()), data_bytes);
    return result;
}

struct VerifyStats {
    double max_abs_diff = 0;
    double mean_abs_diff = 0;
    double cosine_sim = 0;
    int label_mismatches = 0;
    int total_tokens = 0;

    void compute(const float* cpp, const float* ref, int n_tokens, int n_labels) {
        total_tokens = n_tokens;
        double sum_abs = 0;
        double dot = 0, norm_a = 0, norm_b = 0;

        for (int i = 0; i < n_tokens * n_labels; ++i) {
            double diff = std::abs(static_cast<double>(cpp[i]) - static_cast<double>(ref[i]));
            max_abs_diff = std::max(max_abs_diff, diff);
            sum_abs += diff;
            dot += cpp[i] * ref[i];
            norm_a += cpp[i] * cpp[i];
            norm_b += ref[i] * ref[i];
        }
        mean_abs_diff = sum_abs / (n_tokens * n_labels);
        cosine_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b) + 1e-12);

        // Check argmax label agreement
        label_mismatches = 0;
        for (int s = 0; s < n_tokens; ++s) {
            const float* c_row = cpp + s * n_labels;
            const float* r_row = ref + s * n_labels;
            int c_label = static_cast<int>(std::max_element(c_row, c_row + n_labels) - c_row);
            int r_label = static_cast<int>(std::max_element(r_row, r_row + n_labels) - r_row);
            if (c_label != r_label) label_mismatches++;
        }
    }

    void print(const std::string& name) const {
        const char* status = (label_mismatches == 0) ? "PASS" : "FAIL";
        std::cout << "  [" << status << "] " << name
                  << ": tokens=" << total_tokens
                  << " labels_mismatch=" << label_mismatches << "/" << total_tokens
                  << " max_abs=" << max_abs_diff
                  << " mean_abs=" << mean_abs_diff
                  << " cosine=" << cosine_sim
                  << std::endl;
    }
};

static int run(int argc, char* argv[]) {
    std::string checkpoint = "checkpoints/origin";
    int num_threads = 1;
    bool verify_mode = false;
    bool bench_mode = false;
    bool timing_mode = false;
    bool full_verify = false;
    bool serve_mode = false;
    bool verify_packed = false;
    int bench_iters = 10;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--verify") == 0) {
            verify_mode = true;
        } else if (std::strcmp(argv[i], "--full-verify") == 0) {
            full_verify = true;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            bench_mode = true;
        } else if (std::strcmp(argv[i], "--timing") == 0) {
            timing_mode = true;
        } else if (std::strcmp(argv[i], "--verify-packed") == 0) {
            verify_packed = true;
        } else if (std::strcmp(argv[i], "--serve") == 0) {
            serve_mode = true;
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            bench_iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            num_threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--checkpoint") == 0 && i + 1 < argc) {
            checkpoint = argv[++i];
        } else if (argv[i][0] != '-') {
            checkpoint = argv[i];
        }
    }

    if (bench_mode && bench_iters <= 0) {
        std::cerr << "Error: --iters must be positive\n";
        return 1;
    }

    // NOTE: Do NOT use tbb::global_control here -- it conflicts with oneDNN's
    // OpenMP backend and can severely degrade matmul scheduling.
    // TBB parallelism for MoE is controlled via tbb::task_arena in the engine.
    omp_set_num_threads(num_threads);

    pii::PiiEngine engine;
    auto t0 = std::chrono::high_resolution_clock::now();
    engine.load(checkpoint, num_threads);
    auto t1 = std::chrono::high_resolution_clock::now();
    std::cerr << "Model loaded in "
              << std::chrono::duration<double, std::milli>(t1 - t0).count() << "ms"
              << " (threads=" << num_threads << ")" << std::endl;

    if (verify_mode) {
        std::vector<int32_t> token_ids = {5444, 1308, 382, 44045, 16627, 13};
        int seq_len = static_cast<int>(token_ids.size());

        std::cout << "Verification mode: " << seq_len << " tokens" << std::endl;
        auto logits = engine.forward(token_ids.data(), seq_len);

        std::cout << "\nLogits [" << seq_len << " x " << engine.config().num_labels << "]:" << std::endl;
        for (int s = 0; s < seq_len; ++s) {
            const float* row = logits.data() + s * engine.config().num_labels;
            int pred = static_cast<int>(std::max_element(row, row + engine.config().num_labels) - row);
            std::cout << "  token " << s << " (id=" << token_ids[s] << "): [";
            for (int c = 0; c < std::min(5, engine.config().num_labels); ++c) {
                if (c > 0) std::cout << ", ";
                std::cout << row[c];
            }
            std::cout << " ...] -> label " << pred << std::endl;
        }
        write_floats("/tmp/cpp_logits.bin", logits.data(), logits.size());
    }

    if (verify_packed) {
        // Packed batching must keep every sequence fully isolated. Two failure
        // modes are silent (no crash, only degraded accuracy):
        //   1. attention leaking across a segment join
        //   2. RoPE positions not restarting per segment
        //
        // Note bitwise equality against a solo run is NOT achievable: packing
        // changes each expert's token count M, which changes the oneDNN kernel
        // blocking and hence the bf16 accumulation order. So logit deltas are
        // not by themselves evidence of leakage.
        //
        // Test A (discriminating, shape-invariant): pack N identical copies of
        // one sequence. All copies share the exact same expert shapes, so any
        // divergence between copies can only come from cross-segment context.
        // The middle copy has neighbours on both sides and is the one that
        // breaks first if clamping is wrong.
        //
        // Test B (practical): mixed-length packs must yield the same argmax
        // labels as running each sequence alone.
        std::cout << "\n=== Packed batching isolation ===" << std::endl;
        const int n_labels = engine.config().num_labels;
        std::mt19937 rng(20240607);
        std::uniform_int_distribution<int32_t> tok(100, 190000);

        int pass = 0, fail = 0;

        std::cout << "\n-- Test A: identical-copy symmetry --" << std::endl;
        for (int len : {1, 5, 64, 119, 127, 128, 129, 260}) {
            std::vector<int32_t> seq(len);
            for (auto& t : seq) t = tok(rng);

            const int copies = 3;
            std::vector<int32_t> packed;
            std::vector<int32_t> offsets = {0};
            for (int c = 0; c < copies; ++c) {
                packed.insert(packed.end(), seq.begin(), seq.end());
                offsets.push_back(static_cast<int32_t>(packed.size()));
            }
            auto lg = engine.forward_packed(packed.data(), offsets.data(), copies);

            // Control: the MoE expert scatter accumulates each token row from
            // several experts in parallel, so float addition order varies run to
            // run even for identical input. Measure that floor first.
            auto lg2 = engine.forward_packed(packed.data(), offsets.data(), copies);
            double noise = 0.0;
            for (size_t j = 0; j < lg.size(); ++j)
                noise = std::max(noise, static_cast<double>(std::fabs(lg[j] - lg2[j])));

            double max_abs = 0.0;
            int label_mismatch = 0;
            const size_t stride = static_cast<size_t>(len) * n_labels;
            for (int c = 1; c < copies; ++c) {
                for (size_t j = 0; j < stride; ++j) {
                    max_abs = std::max(max_abs,
                        static_cast<double>(std::fabs(lg[j] - lg[c * stride + j])));
                }
                for (int t = 0; t < len; ++t) {
                    const float* a = lg.data() + static_cast<size_t>(t) * n_labels;
                    const float* b = lg.data() + c * stride
                                   + static_cast<size_t>(t) * n_labels;
                    if ((std::max_element(a, a + n_labels) - a)
                        != (std::max_element(b, b + n_labels) - b))
                        ++label_mismatch;
                }
            }
            // Floor of 0.1: logits are O(10) in bf16, and the sequential-MT MoE
            // path (seq_len <= PII_SEQ_THRESHOLD) splits GEMV rows across OMP
            // threads, so a row's result depends slightly on which partition it
            // lands in. That is pre-existing row-position numerics, unrelated to
            // segmentation -- forcing PII_SEQ_THRESHOLD=0 drives it to exactly 0.
            // label_mismatch below is the hard criterion.
            double tol = std::max(0.1, noise * 4.0);
            bool ok = (label_mismatch == 0) && (max_abs <= tol);
            std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << copies
                      << "x len=" << len
                      << "  copy_divergence=" << max_abs
                      << "  scatter_noise=" << noise
                      << "  label_mismatch=" << label_mismatch << std::endl;
            ok ? ++pass : ++fail;
        }

        std::cout << "\n-- Test B: mixed-length labels vs solo --" << std::endl;
        std::vector<std::vector<int>> groups = {
            {1, 1, 1},
            {5, 7, 3},
            {119, 119},
            {119, 5, 260, 64},
            {300, 129, 128, 127, 1},
        };
        for (auto& lens : groups) {
            std::vector<int32_t> packed;
            std::vector<int32_t> offsets = {0};
            std::vector<std::vector<int32_t>> seqs;
            for (int len : lens) {
                std::vector<int32_t> seq(len);
                for (auto& t : seq) t = tok(rng);
                packed.insert(packed.end(), seq.begin(), seq.end());
                offsets.push_back(static_cast<int32_t>(packed.size()));
                seqs.push_back(std::move(seq));
            }
            auto batched = engine.predict_packed(packed.data(), offsets.data(),
                                                 static_cast<int>(lens.size()));
            int label_mismatch = 0;
            for (size_t i = 0; i < seqs.size(); ++i) {
                auto solo = engine.predict(seqs[i].data(),
                                           static_cast<int>(seqs[i].size()));
                for (size_t t = 0; t < solo.size(); ++t)
                    if (solo[t] != batched[i][t]) ++label_mismatch;
            }
            std::string desc;
            for (size_t i = 0; i < lens.size(); ++i)
                desc += (i ? "+" : "") + std::to_string(lens[i]);
            bool ok = (label_mismatch == 0);
            std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << desc
                      << "  label_mismatch=" << label_mismatch << std::endl;
            ok ? ++pass : ++fail;
        }

        // Test C: many random batch compositions, monitoring the argmax flip
        // rate. Rare flips are expected: packing changes each expert's token
        // count M, which changes oneDNN kernel blocking and therefore bf16
        // accumulation. The engine's own logit noise is several units (see the
        // scatter_noise column in Test A), so a flip only needs a near-tie.
        //
        // The margin is reported but is NOT the pass criterion -- it has no
        // principled threshold. Isolation is established by Test A (identical
        // copies must agree exactly, including at the 127/128/129 window
        // boundaries) together with the PII_UNSAFE_NO_SEGMENT_CLAMP control,
        // which must make Test B fail. What Test C guards is that the flip rate
        // stays negligible instead of creeping up.
        std::cout << "\n-- Test C: random compositions, flip margins --" << std::endl;
        {
            std::mt19937 crng(4242);
            std::uniform_int_distribution<int> nseq(2, 8);
            std::uniform_int_distribution<int> slen(1, 400);
            long long total_tokens = 0;
            int flips = 0;
            double worst_margin = 0.0;
            const double kMaxFlipRate = 0.05;   // percent of tokens

            for (int trial = 0; trial < 60; ++trial) {
                int want = nseq(crng);
                std::vector<std::vector<int32_t>> seqs;
                std::vector<int32_t> packed, offsets = {0};
                const int budget = engine.max_tokens();
                for (int i = 0; i < want; ++i) {
                    int len = slen(crng);
                    if (static_cast<int>(packed.size()) + len > budget) break;
                    std::vector<int32_t> q(len);
                    for (auto& t : q) t = tok(crng);
                    packed.insert(packed.end(), q.begin(), q.end());
                    offsets.push_back(static_cast<int32_t>(packed.size()));
                    seqs.push_back(std::move(q));
                }
                const int n = static_cast<int>(seqs.size());
                if (n < 2) continue;
                auto plog = engine.forward_packed(packed.data(), offsets.data(), n);

                size_t base = 0;
                for (int i = 0; i < n; ++i) {
                    auto solo = engine.forward(seqs[i].data(),
                                               static_cast<int>(seqs[i].size()));
                    for (size_t t = 0; t < seqs[i].size(); ++t) {
                        const float* a = solo.data() + t * n_labels;
                        const float* b = plog.data() + base + t * n_labels;
                        int la = static_cast<int>(std::max_element(a, a + n_labels) - a);
                        int lb = static_cast<int>(std::max_element(b, b + n_labels) - b);
                        ++total_tokens;
                        if (la == lb) continue;
                        ++flips;
                        // Margin between the two competing labels, measured on
                        // the unpacked (deterministic) run.
                        double margin = std::fabs(a[la] - a[lb]);
                        worst_margin = std::max(worst_margin, margin);
                        std::cout << "      flip: trial=" << trial << " seq=" << i
                                  << " tok=" << t << " " << la << "->" << lb
                                  << " margin=" << margin << std::endl;
                    }
                    base += solo.size();
                }
            }
            double rate = total_tokens ? (100.0 * flips / total_tokens) : 0.0;
            bool ok = (rate <= kMaxFlipRate);
            std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] "
                      << flips << " flip(s) in " << total_tokens << " tokens ("
                      << rate << "%, limit " << kMaxFlipRate
                      << "%), worst top-2 margin=" << worst_margin << std::endl;
            ok ? ++pass : ++fail;
        }

        std::cout << "\n=== Packed isolation: " << pass << " PASS, "
                  << fail << " FAIL ===" << std::endl;
        if (fail) return 1;
    }

    if (full_verify) {
        std::cout << "\n=== Full Verification against ONNX reference ===" << std::endl;
        std::string ref_dir = "/tmp/opf_verify";
        int n_labels = engine.config().num_labels;  // 33

        std::vector<std::string> test_names = {
            "short_6", "seq_697", "single_1", "seq_128",
            "pii_real", "uniform_100", "high_ids"
        };

        int total_pass = 0, total_fail = 0;

        for (const auto& name : test_names) {
            // Load reference
            auto ref_ids = read_npy_i32(ref_dir + "/" + name + "_token_ids.npy");
            auto ref_logits = read_npy_f32(ref_dir + "/" + name + "_logits.npy");

            if (ref_ids.empty() || ref_logits.empty()) {
                std::cout << "  [SKIP] " << name << ": reference not found" << std::endl;
                continue;
            }

            int seq_len = static_cast<int>(ref_ids.size());

            // Run C++ forward
            auto cpp_logits = engine.forward(ref_ids.data(), seq_len);

            // Compare
            VerifyStats stats;
            stats.compute(cpp_logits.data(), ref_logits.data(), seq_len, n_labels);
            stats.print(name);

            if (stats.label_mismatches == 0)
                total_pass++;
            else
                total_fail++;

            // Save C++ logits for detailed offline comparison
            write_floats(("/tmp/opf_verify/cpp_" + name + "_logits.bin").c_str(),
                         cpp_logits.data(), cpp_logits.size());
        }

        // Also test determinism: run same input twice, check identical output
        std::cout << "\n--- Determinism check ---" << std::endl;
        {
            std::vector<int32_t> ids(200);
            std::iota(ids.begin(), ids.end(), 5000);
            auto out1 = engine.forward(ids.data(), 200);
            auto out2 = engine.forward(ids.data(), 200);
            double max_diff = 0;
            for (size_t i = 0; i < out1.size(); ++i)
                max_diff = std::max(max_diff, std::abs(static_cast<double>(out1[i] - out2[i])));
            std::cout << "  Determinism (200 tokens, 2 runs): max_diff=" << max_diff
                      << (max_diff == 0.0 ? " PASS" : " WARN") << std::endl;
        }

        std::cout << "\n=== Summary: " << total_pass << " PASS, " << total_fail << " FAIL ===" << std::endl;
    }

    if (bench_mode) {
        int seq_len = 697;
        // Allow overriding seq_len via env
        if (const char* sl = std::getenv("PII_SEQ_LEN"))
            seq_len = std::atoi(sl);
        std::vector<int32_t> token_ids(seq_len);
        std::iota(token_ids.begin(), token_ids.end(), 1000);

        std::cout << "\nBenchmark: " << seq_len << " tokens, " << num_threads << " threads" << std::endl;

        for (int i = 0; i < 3; ++i)
            engine.forward(token_ids.data(), seq_len);

        int iters = bench_iters;
        std::vector<double> latencies;
        if (timing_mode) {
            pii::PiiEngine::enable_timing(true);
            pii::PiiEngine::reset_timing();
        }
        for (int i = 0; i < iters; ++i) {
            auto start = std::chrono::high_resolution_clock::now();
            engine.forward(token_ids.data(), seq_len);
            auto end = std::chrono::high_resolution_clock::now();
            latencies.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }

        double avg = std::accumulate(latencies.begin(), latencies.end(), 0.0) / iters;
        double mn = *std::min_element(latencies.begin(), latencies.end());
        double mx = *std::max_element(latencies.begin(), latencies.end());

        std::cout << "Avg: " << avg << "ms  Min: " << mn << "ms  Max: " << mx << "ms" << std::endl;
        if (!(avg > 0.0)) {
            std::cerr << "Error: benchmark measured a zero average latency\n";
            return 1;
        }
        std::cout << "Throughput: " << (seq_len * 1000.0 / avg) << " tokens/sec" << std::endl;

        if (timing_mode) pii::PiiEngine::print_timing();
    }

    if (serve_mode) {
        // JSON-line protocol: read {"token_ids":[...],"runs":N} from stdin
        // Write {"labels":[...],"latency_ms":...,"avg_ms":...,"min_ms":...,"max_ms":...,"tokens_per_sec":...} to stdout
        // Warmup
        std::vector<int32_t> warmup_ids = {5444, 1308, 382, 44045, 16627, 13};
        for (int i = 0; i < 3; ++i)
            engine.forward(warmup_ids.data(), static_cast<int>(warmup_ids.size()));

        std::cerr << "READY" << std::endl;  // signal to parent

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;

            // Minimal JSON parse: extract token_ids array and runs
            std::vector<int32_t> token_ids;
            int runs = 1;

            // Find "token_ids":[...]
            auto tpos = line.find("\"token_ids\"");
            if (tpos != std::string::npos) {
                auto bstart = line.find('[', tpos);
                auto bend = line.find(']', bstart);
                if (bstart != std::string::npos && bend != std::string::npos) {
                    std::string arr = line.substr(bstart + 1, bend - bstart - 1);
                    std::istringstream iss(arr);
                    std::string tok;
                    while (std::getline(iss, tok, ',')) {
                        try { token_ids.push_back(std::stoi(tok)); }
                        catch (...) {}
                    }
                }
            }

            // Find "runs":N
            auto rpos = line.find("\"runs\"");
            if (rpos != std::string::npos) {
                auto cpos = line.find(':', rpos);
                if (cpos != std::string::npos) {
                    try { runs = std::stoi(line.substr(cpos + 1)); }
                    catch (...) { runs = 1; }
                }
            }

            if (token_ids.empty()) {
                std::cout << "{\"error\":\"no token_ids\"}" << std::endl;
                continue;
            }

            int seq_len = static_cast<int>(token_ids.size());
            int n_labels = engine.config().num_labels;

            // Warmup run
            engine.forward(token_ids.data(), seq_len);

            // Timed runs
            std::vector<double> latencies;
            std::vector<float> logits;
            for (int r = 0; r < runs; ++r) {
                auto start = std::chrono::high_resolution_clock::now();
                logits = engine.forward(token_ids.data(), seq_len);
                auto end = std::chrono::high_resolution_clock::now();
                latencies.push_back(std::chrono::duration<double, std::milli>(end - start).count());
            }

            double avg = std::accumulate(latencies.begin(), latencies.end(), 0.0) / runs;
            double mn = *std::min_element(latencies.begin(), latencies.end());
            double mx = *std::max_element(latencies.begin(), latencies.end());

            // Build labels array
            std::vector<int> labels(seq_len);
            for (int s = 0; s < seq_len; ++s) {
                const float* row = logits.data() + s * n_labels;
                labels[s] = static_cast<int>(std::max_element(row, row + n_labels) - row);
            }

            // Output JSON
            std::cout << "{\"labels\":[";
            for (int s = 0; s < seq_len; ++s) {
                if (s > 0) std::cout << ',';
                std::cout << labels[s];
            }
            std::cout << "],\"latency_ms\":" << mn
                      << ",\"avg_ms\":" << avg
                      << ",\"min_ms\":" << mn
                      << ",\"max_ms\":" << mx
                      << ",\"runs\":" << runs
                      << ",\"num_tokens\":" << seq_len
                      << ",\"tokens_per_sec\":" << (seq_len * 1000.0 / mn)
                      << "}" << std::endl;
        }
        return 0;
    }

    if (!verify_mode && !bench_mode && !full_verify && !verify_packed) {
        std::cout << "Usage: pii_bench [--checkpoint PATH] [--threads N] [--verify] [--full-verify] [--verify-packed] [--bench] [--timing] [--serve]" << std::endl;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "pii_bench: " << e.what() << '\n';
    } catch (...) {
        std::cerr << "pii_bench: unknown fatal error\n";
    }
    return 1;
}
