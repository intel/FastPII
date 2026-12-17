// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include <dnnl.hpp>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include <omp.h>

using namespace dnnl;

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

struct Matmul2D {
    matmul prim;
    memory::desc a_md_any;
    memory::desc b_md_any;
    memory::desc c_md_any;
    memory::desc bias_md_any;
    memory::desc b_md_exec;
    bool with_bias = true;
    bool f32_out = false;
    int K = 0;
    int N = 0;

    void create(engine& eng, int k, int n, bool out_f32, bool any_weights) {
        K = k;
        N = n;
        f32_out = out_f32;
        auto dst_dt = out_f32 ? memory::data_type::f32 : memory::data_type::bf16;
        a_md_any = memory::desc({DNNL_RUNTIME_DIM_VAL, K}, memory::data_type::bf16, memory::format_tag::ab);
        auto b_tag = any_weights ? memory::format_tag::any : memory::format_tag::ab;
        b_md_any = memory::desc({K, N}, memory::data_type::bf16, b_tag);
        c_md_any = memory::desc({DNNL_RUNTIME_DIM_VAL, N}, dst_dt, memory::format_tag::ab);
        bias_md_any = memory::desc({1, N}, memory::data_type::bf16, memory::format_tag::ab);
        auto pd = matmul::primitive_desc(eng, a_md_any, b_md_any, bias_md_any, c_md_any);
        prim = matmul(pd);
        b_md_exec = pd.weights_desc();
    }

    size_t packed_weight_size() const { return b_md_exec.get_size(); }

    void reorder_weight(engine& eng, stream& strm, const void* src, void* dst) const {
        auto src_md = memory::desc({K, N}, memory::data_type::bf16, memory::format_tag::ab);
        auto src_mem = memory(src_md, eng, const_cast<void*>(src));
        auto dst_mem = memory(b_md_exec, eng, dst);
        if (src_md == b_md_exec) {
            std::memcpy(dst, src, src_md.get_size());
            return;
        }
        reorder(src_mem, dst_mem).execute(strm, src_mem, dst_mem);
        strm.wait();
    }

    void execute(engine& eng, stream& strm, const void* A, const void* B, const void* bias, void* C, int M) {
        auto a_md = memory::desc({M, K}, memory::data_type::bf16, memory::format_tag::ab);
        auto dst_dt = f32_out ? memory::data_type::f32 : memory::data_type::bf16;
        auto c_md = memory::desc({M, N}, dst_dt, memory::format_tag::ab);
        auto bias_md = memory::desc({1, N}, memory::data_type::bf16, memory::format_tag::ab);
        auto a_mem = memory(a_md, eng, const_cast<void*>(A));
        auto b_mem = memory(b_md_exec, eng, const_cast<void*>(B));
        auto bias_mem = memory(bias_md, eng, const_cast<void*>(bias));
        auto c_mem = memory(c_md, eng, C);
        prim.execute(strm, {{DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem}, {DNNL_ARG_BIAS, bias_mem}, {DNNL_ARG_DST, c_mem}});
        strm.wait();
    }
};

struct FixedMatmul2D {
    matmul prim;
    int M = 0;
    int K = 0;
    int N = 0;
    bool f32_out = false;

    void create(engine& eng, int m, int k, int n, bool out_f32) {
        M = m;
        K = k;
        N = n;
        f32_out = out_f32;
        auto dst_dt = out_f32 ? memory::data_type::f32 : memory::data_type::bf16;
        auto a_md = memory::desc({M, K}, memory::data_type::bf16, memory::format_tag::ab);
        auto b_md = memory::desc({K, N}, memory::data_type::bf16, memory::format_tag::ab);
        auto bias_md = memory::desc({1, N}, memory::data_type::bf16, memory::format_tag::ab);
        auto c_md = memory::desc({M, N}, dst_dt, memory::format_tag::ab);
        prim = matmul(matmul::primitive_desc(eng, a_md, b_md, bias_md, c_md));
    }

    void execute(engine& eng, stream& strm, const void* A, const void* B, const void* bias, void* C) {
        auto dst_dt = f32_out ? memory::data_type::f32 : memory::data_type::bf16;
        auto a_md = memory::desc({M, K}, memory::data_type::bf16, memory::format_tag::ab);
        auto b_md = memory::desc({K, N}, memory::data_type::bf16, memory::format_tag::ab);
        auto bias_md = memory::desc({1, N}, memory::data_type::bf16, memory::format_tag::ab);
        auto c_md = memory::desc({M, N}, dst_dt, memory::format_tag::ab);
        auto a_mem = memory(a_md, eng, const_cast<void*>(A));
        auto b_mem = memory(b_md, eng, const_cast<void*>(B));
        auto bias_mem = memory(bias_md, eng, const_cast<void*>(bias));
        auto c_mem = memory(c_md, eng, C);
        prim.execute(strm, {{DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem}, {DNNL_ARG_BIAS, bias_mem}, {DNNL_ARG_DST, c_mem}});
        strm.wait();
    }
};

struct Matmul2DF32 {
    matmul prim;
    int K = 0;
    int N = 0;

    void create(engine& eng, int k, int n) {
        K = k;
        N = n;
        auto a_md = memory::desc({DNNL_RUNTIME_DIM_VAL, K}, memory::data_type::f32, memory::format_tag::ab);
        auto b_md = memory::desc({K, N}, memory::data_type::f32, memory::format_tag::ab);
        auto bias_md = memory::desc({1, N}, memory::data_type::f32, memory::format_tag::ab);
        auto c_md = memory::desc({DNNL_RUNTIME_DIM_VAL, N}, memory::data_type::f32, memory::format_tag::ab);
        prim = matmul(matmul::primitive_desc(eng, a_md, b_md, bias_md, c_md));
    }

    void execute(engine& eng, stream& strm, const void* A, const void* B, const void* bias, void* C, int M) {
        auto a_md = memory::desc({M, K}, memory::data_type::f32, memory::format_tag::ab);
        auto b_md = memory::desc({K, N}, memory::data_type::f32, memory::format_tag::ab);
        auto bias_md = memory::desc({1, N}, memory::data_type::f32, memory::format_tag::ab);
        auto c_md = memory::desc({M, N}, memory::data_type::f32, memory::format_tag::ab);
        auto a_mem = memory(a_md, eng, const_cast<void*>(A));
        auto b_mem = memory(b_md, eng, const_cast<void*>(B));
        auto bias_mem = memory(bias_md, eng, const_cast<void*>(bias));
        auto c_mem = memory(c_md, eng, C);
        prim.execute(strm, {{DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem}, {DNNL_ARG_BIAS, bias_mem}, {DNNL_ARG_DST, c_mem}});
        strm.wait();
    }
};

struct BatchedMatmul {
    matmul prim;
    int B = 0;
    int K = 0;
    int N = 0;
    bool f32_out = false;

    void create(engine& eng, int b, int k, int n, bool out_f32) {
        B = b;
        K = k;
        N = n;
        f32_out = out_f32;
        auto dst_dt = out_f32 ? memory::data_type::f32 : memory::data_type::bf16;
        auto a_md = memory::desc({B, DNNL_RUNTIME_DIM_VAL, K}, memory::data_type::bf16, memory::format_tag::abc);
        auto b_md = memory::desc({B, K, N}, memory::data_type::bf16, memory::format_tag::abc);
        auto bias_md = memory::desc({B, 1, N}, memory::data_type::bf16, memory::format_tag::abc);
        auto c_md = memory::desc({B, DNNL_RUNTIME_DIM_VAL, N}, dst_dt, memory::format_tag::abc);
        prim = matmul(matmul::primitive_desc(eng, a_md, b_md, bias_md, c_md));
    }

    void execute(engine& eng, stream& strm, void* A, const void* W, const void* bias, void* C, int M) {
        auto dst_dt = f32_out ? memory::data_type::f32 : memory::data_type::bf16;
        auto a_md = memory::desc({B, M, K}, memory::data_type::bf16, memory::format_tag::abc);
        auto b_md = memory::desc({B, K, N}, memory::data_type::bf16, memory::format_tag::abc);
        auto bias_md = memory::desc({B, 1, N}, memory::data_type::bf16, memory::format_tag::abc);
        auto c_md = memory::desc({B, M, N}, dst_dt, memory::format_tag::abc);
        auto a_mem = memory(a_md, eng, A);
        auto b_mem = memory(b_md, eng, const_cast<void*>(W));
        auto bias_mem = memory(bias_md, eng, const_cast<void*>(bias));
        auto c_mem = memory(c_md, eng, C);
        prim.execute(strm, {{DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem}, {DNNL_ARG_BIAS, bias_mem}, {DNNL_ARG_DST, c_mem}});
        strm.wait();
    }
};

static std::vector<int> make_counts(int seq_len, int active) {
    int total = seq_len * 4;
    std::vector<int> counts(active, total / active);
    for (int i = 0; i < total % active; ++i) counts[i]++;
    counts.erase(std::remove(counts.begin(), counts.end(), 0), counts.end());
    std::sort(counts.begin(), counts.end(), std::greater<int>());
    return counts;
}

int main(int argc, char** argv) {
    int seq_len = argc > 1 ? std::atoi(argv[1]) : 6;
    int active = argc > 2 ? std::atoi(argv[2]) : (seq_len <= 6 ? 21 : seq_len <= 32 ? 50 : 96);
    int create_threads = argc > 3 ? std::atoi(argv[3]) : 48;
    int exec_threads = argc > 4 ? std::atoi(argv[4]) : create_threads;
    omp_set_num_threads(create_threads);

    constexpr int E = 128;
    constexpr int H = 640;
    constexpr int I = 640;
    auto counts = make_counts(seq_len, active);
    int max_n = *std::max_element(counts.begin(), counts.end());

    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    Matmul2D mlp1_raw, mlp2_raw, mlp2_f32;
    Matmul2DF32 mlp1_fp32, mlp2_fp32;
    std::vector<FixedMatmul2D> fixed_mlp1(max_n + 1), fixed_mlp2(max_n + 1);
    Matmul2D mlp1_packed, mlp2_packed;
    mlp1_raw.create(eng, H, 2 * I, true, false);
    mlp2_raw.create(eng, I, H, false, false);
    mlp2_f32.create(eng, I, H, true, false);
    mlp1_fp32.create(eng, H, 2 * I);
    mlp2_fp32.create(eng, I, H);
    for (int m = 1; m <= max_n; ++m) {
        fixed_mlp1[m].create(eng, m, H, 2 * I, true);
        fixed_mlp2[m].create(eng, m, I, H, false);
    }
    mlp1_packed.create(eng, H, 2 * I, true, true);
    mlp2_packed.create(eng, I, H, false, true);
    BatchedMatmul b_mlp1, b_mlp2;
    b_mlp1.create(eng, E, H, 2 * I, true);
    b_mlp2.create(eng, E, I, H, false);
    BatchedMatmul active_b_mlp1, active_b_mlp2;
    active_b_mlp1.create(eng, static_cast<int>(counts.size()), H, 2 * I, true);
    active_b_mlp2.create(eng, static_cast<int>(counts.size()), I, H, false);
    int batch_tokens = argc > 6 ? std::atoi(argv[6]) : 32;
    int token_batches = (seq_len + batch_tokens - 1) / batch_tokens;

    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    auto fill = [&](std::vector<uint16_t>& v) {
        for (auto& x : v) x = f32_to_bf16(dist(rng));
    };

    std::vector<uint16_t> input(static_cast<size_t>(seq_len * 4) * H);
    int layers = argc > 5 ? std::atoi(argv[5]) : 8;
    std::vector<uint16_t> w1(static_cast<size_t>(layers) * E * H * 2 * I);
    std::vector<uint16_t> b1(static_cast<size_t>(E) * 2 * I);
    std::vector<uint16_t> w2(static_cast<size_t>(layers) * E * I * H);
    std::vector<uint16_t> b2(static_cast<size_t>(E) * H);
    std::vector<uint8_t> w1_packed(static_cast<size_t>(layers) * E * mlp1_packed.packed_weight_size());
    std::vector<uint8_t> w2_packed(static_cast<size_t>(layers) * E * mlp2_packed.packed_weight_size());
    std::vector<float> mlp1_out(static_cast<size_t>(max_n) * 2 * I);
    std::vector<uint16_t> swiglu(static_cast<size_t>(max_n) * I);
    std::vector<uint16_t> mlp2_out(static_cast<size_t>(max_n) * H);
    std::vector<float> mlp2_f32_out(static_cast<size_t>(max_n) * H);
    std::vector<uint16_t> batch_in(static_cast<size_t>(E) * max_n * H);
    std::vector<float> batch_mlp1(static_cast<size_t>(E) * max_n * 2 * I);
    std::vector<uint16_t> batch_sw(static_cast<size_t>(E) * max_n * I);
    std::vector<uint16_t> batch_mlp2(static_cast<size_t>(E) * max_n * H);
    std::vector<uint16_t> active_w1(static_cast<size_t>(counts.size()) * H * 2 * I);
    std::vector<uint16_t> active_b1(static_cast<size_t>(counts.size()) * 2 * I);
    std::vector<uint16_t> active_w2(static_cast<size_t>(counts.size()) * I * H);
    std::vector<uint16_t> active_b2(static_cast<size_t>(counts.size()) * H);
    std::vector<uint16_t> active_in(static_cast<size_t>(counts.size()) * max_n * H);
    std::vector<float> active_mlp1(static_cast<size_t>(counts.size()) * max_n * 2 * I);
    std::vector<uint16_t> active_sw(static_cast<size_t>(counts.size()) * max_n * I);
    std::vector<uint16_t> active_mlp2(static_cast<size_t>(counts.size()) * max_n * H);
    std::vector<uint16_t> token_in(static_cast<size_t>(batch_tokens) * 4 * H);
    std::vector<uint16_t> token_w1(static_cast<size_t>(batch_tokens) * 4 * H * 2 * I);
    std::vector<uint16_t> token_b1(static_cast<size_t>(batch_tokens) * 4 * 2 * I);
    std::vector<float> token_mlp1(static_cast<size_t>(batch_tokens) * 4 * 2 * I);
    std::vector<uint16_t> token_sw(static_cast<size_t>(batch_tokens) * 4 * I);
    std::vector<uint16_t> token_w2(static_cast<size_t>(batch_tokens) * 4 * I * H);
    std::vector<uint16_t> token_b2(static_cast<size_t>(batch_tokens) * 4 * H);
    std::vector<uint16_t> token_mlp2(static_cast<size_t>(batch_tokens) * 4 * H);
    std::vector<float> input_f32(static_cast<size_t>(max_n) * H);
    std::vector<float> w1_f32(static_cast<size_t>(layers) * E * H * 2 * I);
    std::vector<float> b1_f32(static_cast<size_t>(E) * 2 * I);
    std::vector<float> w2_f32(static_cast<size_t>(layers) * E * I * H);
    std::vector<float> b2_f32(static_cast<size_t>(E) * H);
    std::vector<float> swiglu_f32(static_cast<size_t>(max_n) * I);
    std::vector<float> mlp1_f32_out(static_cast<size_t>(max_n) * 2 * I);
    std::vector<float> mlp2_f32_out2(static_cast<size_t>(max_n) * H);
    BatchedMatmul token_mlp1_bmm, token_mlp2_bmm;
    token_mlp1_bmm.create(eng, batch_tokens * 4, H, 2 * I, true);
    token_mlp2_bmm.create(eng, batch_tokens * 4, I, H, false);
    fill(input); fill(w1); fill(b1); fill(w2); fill(b2); fill(batch_in); fill(batch_sw); fill(swiglu);
    for (auto& x : input_f32) x = dist(rng);
    for (auto& x : w1_f32) x = dist(rng);
    for (auto& x : b1_f32) x = dist(rng);
    for (auto& x : w2_f32) x = dist(rng);
    for (auto& x : b2_f32) x = dist(rng);
    for (auto& x : swiglu_f32) x = dist(rng);

    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < E; ++e) {
            const void* src1 = w1.data() + (static_cast<size_t>(l) * E + e) * H * 2 * I;
            void* dst1 = w1_packed.data() + (static_cast<size_t>(l) * E + e) * mlp1_packed.packed_weight_size();
            mlp1_packed.reorder_weight(eng, strm, src1, dst1);
            const void* src2 = w2.data() + (static_cast<size_t>(l) * E + e) * I * H;
            void* dst2 = w2_packed.data() + (static_cast<size_t>(l) * E + e) * mlp2_packed.packed_weight_size();
            mlp2_packed.reorder_weight(eng, strm, src2, dst2);
        }
    }

    for (int i = 0; i < 5; ++i) {
        for (size_t e = 0; e < counts.size(); ++e) {
            int n = counts[e];
            mlp1_raw.execute(eng, strm, input.data(), w1.data() + e * H * 2 * I, b1.data() + e * 2 * I, mlp1_out.data(), n);
            mlp2_raw.execute(eng, strm, swiglu.data(), w2.data() + e * I * H, b2.data() + e * H, mlp2_out.data(), n);
        }
        b_mlp1.execute(eng, strm, batch_in.data(), w1.data(), b1.data(), batch_mlp1.data(), max_n);
        b_mlp2.execute(eng, strm, batch_sw.data(), w2.data(), b2.data(), batch_mlp2.data(), max_n);
    }

    auto bench = [&](const char* name, auto&& fn) {
        std::vector<double> times;
        for (int i = 0; i < 20; ++i) {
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

    omp_set_num_threads(exec_threads);

    std::cout << "seq=" << seq_len << " active=" << counts.size() << " max_n=" << max_n
              << " create_threads=" << create_threads << " exec_threads=" << exec_threads
              << " layers=" << layers << "\n";
    bench("per_expert_2d", [&] {
        for (int l = 0; l < layers; ++l) {
            for (size_t e = 0; e < counts.size(); ++e) {
                int n = counts[e];
                mlp1_raw.execute(eng, strm, input.data(), w1.data() + (static_cast<size_t>(l) * E + e) * H * 2 * I, b1.data() + e * 2 * I, mlp1_out.data(), n);
                mlp2_raw.execute(eng, strm, swiglu.data(), w2.data() + (static_cast<size_t>(l) * E + e) * I * H, b2.data() + e * H, mlp2_out.data(), n);
            }
        }
    });
    bench("per_expert_2d_packed", [&] {
        for (int l = 0; l < layers; ++l) {
            for (size_t e = 0; e < counts.size(); ++e) {
                int n = counts[e];
                const void* pw1 = w1_packed.data() + (static_cast<size_t>(l) * E + e) * mlp1_packed.packed_weight_size();
                const void* pw2 = w2_packed.data() + (static_cast<size_t>(l) * E + e) * mlp2_packed.packed_weight_size();
                mlp1_packed.execute(eng, strm, input.data(), pw1, b1.data() + e * 2 * I, mlp1_out.data(), n);
                mlp2_packed.execute(eng, strm, swiglu.data(), pw2, b2.data() + e * H, mlp2_out.data(), n);
            }
        }
    });
    bench("per_expert_mlp2_f32", [&] {
        for (int l = 0; l < layers; ++l) {
            for (size_t e = 0; e < counts.size(); ++e) {
                int n = counts[e];
                mlp1_raw.execute(eng, strm, input.data(), w1.data() + (static_cast<size_t>(l) * E + e) * H * 2 * I, b1.data() + e * 2 * I, mlp1_out.data(), n);
                mlp2_f32.execute(eng, strm, swiglu.data(), w2.data() + (static_cast<size_t>(l) * E + e) * I * H, b2.data() + e * H, mlp2_f32_out.data(), n);
            }
        }
    });
    bench("active_batched_copy", [&] {
        for (int l = 0; l < layers; ++l) {
            for (size_t e = 0; e < counts.size(); ++e) {
                std::memcpy(active_w1.data() + e * H * 2 * I,
                            w1.data() + (static_cast<size_t>(l) * E + e) * H * 2 * I,
                            static_cast<size_t>(H) * 2 * I * sizeof(uint16_t));
                std::memcpy(active_b1.data() + e * 2 * I,
                            b1.data() + e * 2 * I,
                            static_cast<size_t>(2) * I * sizeof(uint16_t));
                std::memcpy(active_w2.data() + e * I * H,
                            w2.data() + (static_cast<size_t>(l) * E + e) * I * H,
                            static_cast<size_t>(I) * H * sizeof(uint16_t));
                std::memcpy(active_b2.data() + e * H,
                            b2.data() + e * H,
                            static_cast<size_t>(H) * sizeof(uint16_t));
            }
            active_b_mlp1.execute(eng, strm, active_in.data(), active_w1.data(), active_b1.data(), active_mlp1.data(), max_n);
            active_b_mlp2.execute(eng, strm, active_sw.data(), active_w2.data(), active_b2.data(), active_mlp2.data(), max_n);
        }
    });
    bench("token_major_bmm_copy", [&] {
        for (int l = 0; l < layers; ++l) {
            for (int tb = 0; tb < token_batches; ++tb) {
                int cur_tokens = std::min(batch_tokens, seq_len - tb * batch_tokens);
                int B = cur_tokens * 4;
                for (int a = 0; a < B; ++a) {
                    int e = a % static_cast<int>(counts.size());
                    std::memcpy(token_w1.data() + static_cast<size_t>(a) * H * 2 * I,
                                w1.data() + (static_cast<size_t>(l) * E + e) * H * 2 * I,
                                static_cast<size_t>(H) * 2 * I * sizeof(uint16_t));
                    std::memcpy(token_b1.data() + static_cast<size_t>(a) * 2 * I,
                                b1.data() + static_cast<size_t>(e) * 2 * I,
                                static_cast<size_t>(2) * I * sizeof(uint16_t));
                    std::memcpy(token_w2.data() + static_cast<size_t>(a) * I * H,
                                w2.data() + (static_cast<size_t>(l) * E + e) * I * H,
                                static_cast<size_t>(I) * H * sizeof(uint16_t));
                    std::memcpy(token_b2.data() + static_cast<size_t>(a) * H,
                                b2.data() + static_cast<size_t>(e) * H,
                                static_cast<size_t>(H) * sizeof(uint16_t));
                }
                BatchedMatmul mlp1_tmp, mlp2_tmp;
                // Recreate only for tail batch; full batches use cached B=128 primitive.
                if (B == batch_tokens * 4) {
                    token_mlp1_bmm.execute(eng, strm, token_in.data(), token_w1.data(), token_b1.data(), token_mlp1.data(), 1);
                    token_mlp2_bmm.execute(eng, strm, token_sw.data(), token_w2.data(), token_b2.data(), token_mlp2.data(), 1);
                } else {
                    mlp1_tmp.create(eng, B, H, 2 * I, true);
                    mlp2_tmp.create(eng, B, I, H, false);
                    mlp1_tmp.execute(eng, strm, token_in.data(), token_w1.data(), token_b1.data(), token_mlp1.data(), 1);
                    mlp2_tmp.execute(eng, strm, token_sw.data(), token_w2.data(), token_b2.data(), token_mlp2.data(), 1);
                }
            }
        }
    });
    bench("per_expert_fp32", [&] {
        for (int l = 0; l < layers; ++l) {
            for (size_t e = 0; e < counts.size(); ++e) {
                int n = counts[e];
                mlp1_fp32.execute(eng, strm, input_f32.data(),
                    w1_f32.data() + (static_cast<size_t>(l) * E + e) * H * 2 * I,
                    b1_f32.data() + e * 2 * I,
                    mlp1_f32_out.data(), n);
                mlp2_fp32.execute(eng, strm, swiglu_f32.data(),
                    w2_f32.data() + (static_cast<size_t>(l) * E + e) * I * H,
                    b2_f32.data() + e * H,
                    mlp2_f32_out2.data(), n);
            }
        }
    });
    bench("per_expert_fixedM", [&] {
        for (int l = 0; l < layers; ++l) {
            for (size_t e = 0; e < counts.size(); ++e) {
                int n = counts[e];
                fixed_mlp1[n].execute(eng, strm, input.data(),
                    w1.data() + (static_cast<size_t>(l) * E + e) * H * 2 * I,
                    b1.data() + e * 2 * I,
                    mlp1_out.data());
                fixed_mlp2[n].execute(eng, strm, swiglu.data(),
                    w2.data() + (static_cast<size_t>(l) * E + e) * I * H,
                    b2.data() + e * H,
                    mlp2_out.data());
            }
        }
    });
    bench("batched_128", [&] {
        b_mlp1.execute(eng, strm, batch_in.data(), w1.data(), b1.data(), batch_mlp1.data(), max_n);
        b_mlp2.execute(eng, strm, batch_sw.data(), w2.data(), b2.data(), batch_mlp2.data(), max_n);
    });
}
