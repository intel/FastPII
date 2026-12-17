// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "runtime.h"

namespace pii::detail {
bool g_high_precision_moe = env_enabled("PII_HIGH_PRECISION_MOE");
// Optional exact-rounding softmax mode (SIMD exp_ps_exact + scalar fallback
// and key-ordered summation) for parity checks against scalar std::exp.
bool g_exact_softmax = env_enabled("PII_EXACT_SOFTMAX");
dnnl::engine g_eng;
dnnl::stream g_strm;
CachedMatmul g_qkv_matmul;    // [S,640] × [640,1152] + bias
CachedMatmul g_out_matmul;    // [S,896] × [896,640] + bias
CachedMatmul g_gate_matmul;   // [S,640] × [640,128] + bias, f32 output
CachedMatmul g_mlp1_matmul;   // [N,640] × [640,1280] + bias
CachedMatmul g_mlp2_matmul;   // [N,640] × [640,640] + bias
CachedMatmul g_mlp2_f32_matmul; // same but f32 output (high-precision mode)
CachedMatmul g_mlp1_packed_matmul;
CachedMatmul g_mlp2_packed_matmul;
// Unembedding: [S,640] × [640,num_labels], f32 output. Shape depends on the
// checkpoint (33 labels OPF vs 217 multilingual), so unlike the matmuls above
// it is created in load() rather than once per process.
CachedMatmul g_unembed_matmul;
std::vector<uint8_t> g_unembed_packed;
int g_unembed_labels = -1;
bool g_unembed_has_bias = false;
BrgemmMoeCache g_brgemm_moe;
bool g_amx_kernel = false;
static std::unordered_map<int64_t, std::unique_ptr<BrgemmTile>> g_dense_kernels;
size_t g_dense_max_scratch = 0;
const BrgemmTile& dense_kernel(int m, int k) {
    const int64_t key = (static_cast<int64_t>(m) << 32) | static_cast<uint32_t>(k);
    auto it = g_dense_kernels.find(key);
    if (it != g_dense_kernels.end()) return *it->second;
    auto t = std::make_unique<BrgemmTile>();
    t->create(m, DENSE_NT, k, DENSE_NT);
    g_dense_max_scratch = std::max(g_dense_max_scratch, t->scratch_size);
    return *g_dense_kernels.emplace(key, std::move(t)).first->second;
}
bool g_primitives_initialized = false;
void init_primitives() {
    if (g_primitives_initialized) return;
    g_eng = dnnl::engine(dnnl::engine::kind::cpu, 0);
    g_strm = dnnl::stream(g_eng);

    g_qkv_matmul.create(g_eng, 640, 1152, true, false, true);   // B=[1152,640] transposed
    g_out_matmul.create(g_eng, 896, 640, true, false, true);    // B=[640,896] transposed
    g_gate_matmul.create(g_eng, 640, 128, true, true, true);    // B=[128,640] transposed, f32 out
    g_mlp1_matmul.create(g_eng, 640, 1280, true, true, false);  // B=[640,1280] NOT transposed, f32 out
    g_mlp2_matmul.create(g_eng, 640, 640, true, false, false);  // B=[640,640] NOT transposed
    g_mlp2_f32_matmul.create(g_eng, 640, 640, true, true, false); // f32 output variant
    g_mlp1_packed_matmul.create(g_eng, 640, 1280, true, true, false, true);
    g_mlp2_packed_matmul.create(g_eng, 640, 640, true, false, false, true);

    g_primitives_initialized = true;
}
TimingStats g_timing;
bool g_timing_enabled = false;

} // namespace pii::detail

namespace pii {
using namespace detail;

void PiiEngine::dense_forward(const bf16_t* x, const bf16_t* w, const bf16_t* bias, void* y,
                              int M, int K, int N, bool f32_out) {
    const int mb = (M + DENSE_MB - 1) / DENSE_MB, nt = N / DENSE_NT;
    const BrgemmTile& full = dense_kernel(std::min(M, DENSE_MB), K);
    const BrgemmTile& tail = dense_kernel(M % DENSE_MB ? M % DENSE_MB : std::min(M, DENSE_MB), K);
    shared_arena(arena_threads_).execute([&] {
        tbb::parallel_for(0, mb * nt, [&](int task) {
            const int i = task / nt, j = task % nt;
            const int r0 = i * DENSE_MB, rows = std::min(DENSE_MB, M - r0);
            const BrgemmTile& kern = rows == DENSE_MB || M <= DENSE_MB ? full : tail;
            thread_local std::vector<float> acc(DENSE_MB * DENSE_NT);
            thread_local std::vector<uint8_t> scratch;
            if (scratch.size() < g_dense_max_scratch) scratch.resize(g_dense_max_scratch);
#ifdef __AMX_BF16__
            if (g_amx_kernel) {
                amx_configure();
                for (int b = 0; b < rows; b += 32)
                    amx_gemm_32x32(x + static_cast<size_t>(r0 + b) * K, K, w + static_cast<size_t>(j) * DENSE_NT * K,
                                   K, acc.data() + b * DENSE_NT, DENSE_NT);
            } else
#endif
            {
                kern.set_hw_context();
                kern.execute(x + static_cast<size_t>(r0) * K, w + static_cast<size_t>(j) * DENSE_NT * K,
                             acc.data(), scratch.data());
            }
            const int c0 = j * DENSE_NT;
            for (int r = 0; r < rows; ++r) {
                const float* a = acc.data() + r * DENSE_NT;
                if (f32_out) {
                    float* o = static_cast<float*>(y) + static_cast<size_t>(r0 + r) * N + c0;
                    for (int c = 0; c < DENSE_NT; ++c) o[c] = a[c] + bf16_to_f32(bias[c0 + c]);
                } else {
                    bf16_t* o = static_cast<bf16_t*>(y) + static_cast<size_t>(r0 + r) * N + c0;
                    for (int c = 0; c < DENSE_NT; ++c) o[c] = f32_to_bf16(a[c] + bf16_to_f32(bias[c0 + c]));
                }
            }
        });
    });
    dnnl_status_t st = dnnl_brgemm_release_hw_context();
    if (st != dnnl_success)
        throw std::runtime_error("brgemm release_hw_context failed: " + std::to_string(st));
}

} // namespace pii
