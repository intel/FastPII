// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include <oneapi/dnnl/dnnl.h>
#include <oneapi/dnnl/dnnl_ukernel.h>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <tbb/task_arena.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

static uint16_t f32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    uint32_t rounding = (bits & 0x00010000) ? 0x00007FFF : 0x00008000;
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

static double now_ms() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void check(dnnl_status_t st, const char* what) {
    if (st != dnnl_success) {
        std::cerr << what << " failed: " << st << "\n";
        std::exit(1);
    }
}

struct Brg {
    dnnl_brgemm_t h = nullptr;
    dnnl_transform_t transform = nullptr;
    int M = 0, N = 0, K = 0;
    size_t scratch_size = 0;
    bool need_pack = false;

    void create(int m, int n, int k) {
        M = m; N = n; K = k;
        check(dnnl_brgemm_create(&h, M, N, K, 1, K, N, N, dnnl_bf16, dnnl_bf16, dnnl_f32), "create");
        check(dnnl_brgemm_set_add_C(h, 0), "set_add_C");
        check(dnnl_brgemm_finalize(h), "finalize");
        dnnl_pack_type_t pack_type = dnnl_pack_type_undef;
        check(dnnl_brgemm_get_B_pack_type(&pack_type, dnnl_bf16, dnnl_bf16), "get_B_pack_type");
        need_pack = pack_type == dnnl_pack_type_pack32;
        if (need_pack) {
            auto st = dnnl_transform_create(&transform, K, N, dnnl_pack_type_no_trans,
                    N, N, dnnl_bf16, dnnl_bf16);
            if (st == dnnl_success) {
                check(dnnl_transform_generate(transform), "transform_generate");
            } else {
                // AVX512 BF16 currently reports pack32 but transform may be
                // unimplemented. The ukernel still executes with raw B; verify
                // correctness separately before using this in the engine.
                need_pack = false;
                transform = nullptr;
            }
        }
        check(dnnl_brgemm_generate(h), "generate");
        check(dnnl_brgemm_get_scratchpad_size(h, &scratch_size), "scratch_size");
    }

    size_t packed_B_size() const { return static_cast<size_t>(K) * N * sizeof(uint16_t); }

    void pack_B(const void* src, void* dst) const {
        if (need_pack) check(dnnl_transform_execute(transform, src, dst), "transform_execute");
        else std::memcpy(dst, src, packed_B_size());
    }

    void execute(const void* A, const void* B, void* C, void* scratch) const {
        dnnl_dim_t offsets[2] = {0, 0};
        check(dnnl_brgemm_execute(h, A, B, offsets, C, scratch), "execute");
    }

    ~Brg() {
        if (transform) dnnl_transform_destroy(transform);
        if (h) dnnl_brgemm_destroy(h);
    }
};

static std::vector<int> make_counts(int seq_len, int active) {
    int total = seq_len * 4;
    std::vector<int> counts(active, total / active);
    for (int i = 0; i < total % active; ++i) counts[i]++;
    std::sort(counts.begin(), counts.end(), std::greater<int>());
    return counts;
}

int main(int argc, char** argv) {
    int seq_len = argc > 1 ? std::atoi(argv[1]) : 96;
    int active = argc > 2 ? std::atoi(argv[2]) : 93;
    int layers = argc > 3 ? std::atoi(argv[3]) : 8;
    int arena_threads = argc > 4 ? std::atoi(argv[4]) : 40;
    int iters = argc > 5 ? std::atoi(argv[5]) : 20;
    constexpr int E = 128, H = 640, I = 640;
    auto counts = make_counts(seq_len, active);
    int max_n = *std::max_element(counts.begin(), counts.end());

    constexpr int NT = 64;
    std::vector<Brg> mlp1(max_n + 1), mlp2(max_n + 1);
    for (int m = 1; m <= max_n; ++m) {
        mlp1[m].create(m, NT, H);
        mlp2[m].create(m, NT, I);
    }

    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    auto fill = [&](std::vector<uint16_t>& v) { for (auto& x : v) x = f32_to_bf16(dist(rng)); };

    std::vector<uint16_t> input(static_cast<size_t>(max_n) * H);
    std::vector<uint16_t> swiglu(static_cast<size_t>(max_n) * I);
    std::vector<float> out1(static_cast<size_t>(max_n) * NT);
    std::vector<float> out2(static_cast<size_t>(max_n) * NT);
    std::vector<uint16_t> w1(static_cast<size_t>(layers) * E * H * 2 * I);
    std::vector<uint16_t> w2(static_cast<size_t>(layers) * E * I * H);
    std::vector<uint16_t> w1p(static_cast<size_t>(layers) * E * H * 2 * I);
    std::vector<uint16_t> w2p(static_cast<size_t>(layers) * E * I * H);
    fill(input); fill(swiglu); fill(w1); fill(w2);
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < E; ++e) {
            for (int n0 = 0; n0 < 2 * I; n0 += NT) {
                std::vector<uint16_t> tile(static_cast<size_t>(H) * NT);
                const uint16_t* src = w1.data() + (static_cast<size_t>(l) * E + e) * H * 2 * I;
                for (int k = 0; k < H; ++k)
                    std::memcpy(tile.data() + static_cast<size_t>(k) * NT, src + static_cast<size_t>(k) * 2 * I + n0, NT * sizeof(uint16_t));
                mlp1[1].pack_B(tile.data(), w1p.data() + ((static_cast<size_t>(l) * E + e) * (2 * I / NT) + n0 / NT) * H * NT);
            }
            for (int n0 = 0; n0 < H; n0 += NT) {
                std::vector<uint16_t> tile(static_cast<size_t>(I) * NT);
                const uint16_t* src = w2.data() + (static_cast<size_t>(l) * E + e) * I * H;
                for (int k = 0; k < I; ++k)
                    std::memcpy(tile.data() + static_cast<size_t>(k) * NT, src + static_cast<size_t>(k) * H + n0, NT * sizeof(uint16_t));
                mlp2[1].pack_B(tile.data(), w2p.data() + ((static_cast<size_t>(l) * E + e) * (H / NT) + n0 / NT) * I * NT);
            }
        }
    }
    size_t max_scratch = 0;
    for (int m = 1; m <= max_n; ++m) max_scratch = std::max({max_scratch, mlp1[m].scratch_size, mlp2[m].scratch_size});

    check(dnnl_brgemm_set_hw_context(mlp1[1].h), "set_hw_context");
    for (int warm = 0; warm < 3; ++warm) {
        for (int l = 0; l < layers; ++l) {
            for (size_t e = 0; e < counts.size(); ++e) {
                int n = counts[e];
                std::vector<uint8_t> scratch(max_scratch);
                for (int tile = 0; tile < 2 * I / NT; ++tile)
                    mlp1[n].execute(input.data(), w1p.data() + ((static_cast<size_t>(l) * E + e) * (2 * I / NT) + tile) * H * NT, out1.data(), scratch.data());
                for (int tile = 0; tile < H / NT; ++tile)
                    mlp2[n].execute(swiglu.data(), w2p.data() + ((static_cast<size_t>(l) * E + e) * (H / NT) + tile) * I * NT, out2.data(), scratch.data());
            }
        }
    }

    auto bench = [&](const char* name, auto&& fn) {
        std::vector<double> times;
        for (int i = 0; i < iters; ++i) {
            double t0 = now_ms();
            fn();
            double t1 = now_ms();
            times.push_back(t1 - t0);
        }
        double avg = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        double mn = *std::min_element(times.begin(), times.end());
        double mx = *std::max_element(times.begin(), times.end());
        std::cout << name << " avg=" << avg << " min=" << mn << " max=" << mx << "\n";
    };

    std::cout << "seq=" << seq_len << " active=" << active << " max_n=" << max_n
              << " layers=" << layers << " arena=" << arena_threads << "\n";

    bench("brgemm_serial", [&] {
        std::vector<uint8_t> scratch(max_scratch);
        for (int l = 0; l < layers; ++l) {
            for (size_t e = 0; e < counts.size(); ++e) {
                int n = counts[e];
                for (int tile = 0; tile < 2 * I / NT; ++tile)
                    mlp1[n].execute(input.data(), w1p.data() + ((static_cast<size_t>(l) * E + e) * (2 * I / NT) + tile) * H * NT, out1.data(), scratch.data());
                for (int tile = 0; tile < H / NT; ++tile)
                    mlp2[n].execute(swiglu.data(), w2p.data() + ((static_cast<size_t>(l) * E + e) * (H / NT) + tile) * I * NT, out2.data(), scratch.data());
            }
        }
    });

    tbb::task_arena arena(arena_threads);
    bench("brgemm_tbb", [&] {
        arena.execute([&] {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, static_cast<size_t>(layers) * counts.size()),
                [&](const tbb::blocked_range<size_t>& r) {
                    thread_local std::vector<float> local_out1;
                    thread_local std::vector<float> local_out2;
                    thread_local std::vector<uint8_t> local_scratch;
                    local_out1.resize(static_cast<size_t>(max_n) * NT);
                    local_out2.resize(static_cast<size_t>(max_n) * NT);
                    local_scratch.resize(max_scratch);
                    for (size_t x = r.begin(); x != r.end(); ++x) {
                        int l = x / counts.size();
                        int e = x % counts.size();
                        int n = counts[e];
                        for (int tile = 0; tile < 2 * I / NT; ++tile)
                            mlp1[n].execute(input.data(), w1p.data() + ((static_cast<size_t>(l) * E + e) * (2 * I / NT) + tile) * H * NT, local_out1.data(), local_scratch.data());
                        for (int tile = 0; tile < H / NT; ++tile)
                            mlp2[n].execute(swiglu.data(), w2p.data() + ((static_cast<size_t>(l) * E + e) * (H / NT) + tile) * I * NT, local_out2.data(), local_scratch.data());
                    }
                });
        });
    });
    check(dnnl_brgemm_release_hw_context(), "release_hw_context");
}
