// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pii/model.h"
#include "numeric_ops.h"
#include "primitives.h"
#include <atomic>
#include <chrono>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <tbb/blocked_range.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

namespace pii::detail {
extern bool g_high_precision_moe;
// PII_EXACT_SOFTMAX=1 enables exact-rounding attention softmax (SIMD
// exp_ps_exact with std::exp fallback on ambiguous lanes, plus key-ordered
// summation) for parity checks against scalar std::exp.
extern bool g_exact_softmax;
// Reuse a single lazily created TBB task_arena per thread count; only one
// forward executes at a time in this process.
inline tbb::task_arena& shared_arena(int nthreads) {
    static std::unique_ptr<tbb::task_arena> arena;
    static int arena_nthreads = -1;
    if (!arena || arena_nthreads != nthreads) {
        arena = std::make_unique<tbb::task_arena>(nthreads);
        arena_nthreads = nthreads;
    }
    return *arena;
}

extern dnnl::engine g_eng;
extern dnnl::stream g_strm;
extern CachedMatmul g_qkv_matmul;    // [S,640] × [640,1152] + bias
extern CachedMatmul g_out_matmul;    // [S,896] × [896,640] + bias
extern CachedMatmul g_gate_matmul;   // [S,640] × [640,128] + bias, f32 output
extern CachedMatmul g_mlp1_matmul;   // [N,640] × [640,1280] + bias
extern CachedMatmul g_mlp2_matmul;   // [N,640] × [640,640] + bias
extern CachedMatmul g_mlp2_f32_matmul; // same but f32 output (high-precision mode)
extern CachedMatmul g_mlp1_packed_matmul;
extern CachedMatmul g_mlp2_packed_matmul;
extern CachedMatmul g_unembed_matmul;
extern std::vector<uint8_t> g_unembed_packed;
extern int g_unembed_labels;
extern bool g_unembed_has_bias;
extern BrgemmMoeCache g_brgemm_moe;
// Own AMX tile kernel in use (set at weight packing; see primitives.h).
extern bool g_amx_kernel;
// Dense projection kernels keyed by (rows, K); created from serial code only.
const BrgemmTile& dense_kernel(int m, int k);
extern size_t g_dense_max_scratch;
extern bool g_primitives_initialized;
void init_primitives();
struct TimingStats {
    double attn_rmsnorm = 0;
    double attn_qkv_matmul = 0;
    double attn_qkv_split_rope_scale = 0;
    double attn_bf16_to_f32 = 0;
    double attn_dot_softmax_wsum = 0;
    double attn_f32_to_bf16 = 0;
    double attn_out_matmul = 0;
    double attn_residual = 0;
    double moe_rmsnorm = 0;
    double moe_gate_matmul = 0;
    double moe_topk = 0;
    double moe_build_lists = 0;
    double moe_expert_parallel = 0;
    double moe_residual = 0;
    // Sub-timing for expert_parallel (accumulated across threads via atomics)
    std::atomic<int64_t> expert_gather{0};
    std::atomic<int64_t> expert_mlp1{0};
    std::atomic<int64_t> expert_swiglu{0};
    std::atomic<int64_t> expert_mlp2{0};
    std::atomic<int64_t> expert_scatter{0};
    int count = 0;

    void print() const {
        if (count == 0) return;
        double s = 1.0 / count;
        auto p = [&](const char* name, double v) {
            std::cout << "  " << name << ": " << (v * s) << " ms" << std::endl;
        };
        std::cout << "=== Per-forward timing (avg over " << count << " calls) ===" << std::endl;
        p("attn_rmsnorm", attn_rmsnorm);
        p("attn_qkv_matmul", attn_qkv_matmul);
        p("attn_split+rope+scale", attn_qkv_split_rope_scale);
        p("attn_bf16_to_f32", attn_bf16_to_f32);
        p("attn_dot+softmax+wsum", attn_dot_softmax_wsum);
        p("attn_f32_to_bf16", attn_f32_to_bf16);
        p("attn_out_matmul", attn_out_matmul);
        p("attn_residual", attn_residual);
        double attn_total = attn_rmsnorm + attn_qkv_matmul + attn_qkv_split_rope_scale +
                            attn_bf16_to_f32 + attn_dot_softmax_wsum + attn_f32_to_bf16 +
                            attn_out_matmul + attn_residual;
        p("ATTN TOTAL", attn_total);
        p("moe_rmsnorm", moe_rmsnorm);
        p("moe_gate_matmul", moe_gate_matmul);
        p("moe_topk", moe_topk);
        p("moe_build_lists", moe_build_lists);
        p("moe_expert_parallel", moe_expert_parallel);
        // Sub-timing for expert parallel (nanosecond atomics -> ms)
        auto pa = [&](const char* name, std::atomic<int64_t>& v) {
            std::cout << "    " << name << ": " << (v.load() * 1e-6 * s) << " ms" << std::endl;
        };
        pa("  gather", const_cast<std::atomic<int64_t>&>(expert_gather));
        pa("  mlp1", const_cast<std::atomic<int64_t>&>(expert_mlp1));
        pa("  swiglu", const_cast<std::atomic<int64_t>&>(expert_swiglu));
        pa("  mlp2", const_cast<std::atomic<int64_t>&>(expert_mlp2));
        pa("  scatter", const_cast<std::atomic<int64_t>&>(expert_scatter));
        p("moe_residual", moe_residual);
        double moe_total = moe_rmsnorm + moe_gate_matmul + moe_topk + moe_build_lists +
                           moe_expert_parallel + moe_residual;
        p("MOE TOTAL", moe_total);
        p("GRAND TOTAL", attn_total + moe_total);
    }

    void reset() {
        attn_rmsnorm = attn_qkv_matmul = attn_qkv_split_rope_scale = 0;
        attn_bf16_to_f32 = attn_dot_softmax_wsum = attn_f32_to_bf16 = 0;
        attn_out_matmul = attn_residual = 0;
        moe_rmsnorm = moe_gate_matmul = moe_topk = moe_build_lists = 0;
        moe_expert_parallel = moe_residual = 0;
        expert_gather = expert_mlp1 = expert_swiglu = expert_mlp2 = expert_scatter = 0;
        count = 0;
    }
};

extern TimingStats g_timing;
extern bool g_timing_enabled;
static inline int64_t now_ns() {
    return std::chrono::high_resolution_clock::now().time_since_epoch().count();
}

static inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

} // namespace pii::detail

namespace pii {
template <typename F>
void PiiEngine::parallel_rows(int n, int grain, F&& fn) {
    using namespace detail;
    if (n <= grain) {
        fn(0, n);
        return;
    }
    shared_arena(arena_threads_).execute([&] {
        tbb::parallel_for(tbb::blocked_range<int>(0, n, grain),
                          [&](const tbb::blocked_range<int>& r) {
                              fn(r.begin(), r.end());
                          });
    });
}

inline void PiiEngine::rmsnorm(const bf16_t* input, const bf16_t* scale, bf16_t* output,
                         int seq_len, int hidden_size) {
    using namespace detail;
    const float eps = cfg_.rms_norm_eps;
    // Rows are independent and each row preserves serial summation order, so
    // parallel execution matches serial RMSNorm bit-for-bit.
    parallel_rows(seq_len, 16, [&](int s0, int s1) {
        // The sum of squares is a serial dependency chain per row; run 8 rows'
        // chains side by side so they overlap. Each row's order is unchanged.
        constexpr int R = 8;
        float sums[R] = {};
        for (int s = s0; s < s1; ++s) {
            const int g = (s - s0) % R;
            if (g == 0) {
                const int nr = std::min(R, s1 - s);
                const bf16_t* rows[R];
                for (int r = 0; r < R; ++r) {
                    rows[r] = input + static_cast<size_t>(s + std::min(r, nr - 1)) * hidden_size;
                    sums[r] = 0.0f;
                }
                for (int d = 0; d < hidden_size; ++d)
#pragma GCC unroll 8
                    for (int r = 0; r < R; ++r) {
                        float v = bf16_to_f32(rows[r][d]);
                        sums[r] += v * v;
                    }
            }
            const bf16_t* row = input + static_cast<size_t>(s) * hidden_size;
            bf16_t* out_row = output + static_cast<size_t>(s) * hidden_size;
            const float sum_sq = sums[g];
            float rms_inv = 1.0f / std::sqrt(sum_sq / hidden_size + eps);
            for (int d = 0; d < hidden_size; ++d) {
                float v = bf16_to_f32(row[d]) * rms_inv * bf16_to_f32(scale[d]);
                out_row[d] = f32_to_bf16(v);
            }
        }
    });
}

} // namespace pii
