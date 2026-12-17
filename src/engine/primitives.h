// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "environment.h"
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <oneapi/dnnl/dnnl_ukernel.h>

namespace pii::detail {
// ─── Cached oneDNN Matmul ────────────────────────────────────────
// The KEY optimization: primitive is created once, executed many times.
// We use DNNL_RUNTIME_DIM_VAL for the M dimension so the same primitive
// handles different sequence lengths and expert token counts.

struct CachedMatmul {
    dnnl::matmul prim;
    dnnl::matmul::primitive_desc pd;
    bool has_bias = false;
    bool f32_output = false;
    bool transposed_b = false;
    int K_, N_;
    dnnl::memory::desc weights_md;

    // Cached memory objects (persistent, just update data handle)
    dnnl::memory a_mem, b_mem, c_mem, bias_mem;
    int cached_M_ = -1;  // M used to create a_mem/c_mem

    void create(dnnl::engine& eng, int K, int N, bool with_bias,
                bool f32_out = false, bool trans_b = false,
                bool any_weights = false) {
        using namespace dnnl;
        has_bias = with_bias;
        f32_output = f32_out;
        transposed_b = trans_b;
        K_ = K; N_ = N;

        auto dt_out = f32_out ? memory::data_type::f32 : memory::data_type::bf16;
        auto b_tag = trans_b ? memory::format_tag::ba : memory::format_tag::ab;

        auto a_md = memory::desc({DNNL_RUNTIME_DIM_VAL, K}, memory::data_type::bf16, memory::format_tag::ab);
        auto b_md = any_weights
            ? memory::desc({K, N}, memory::data_type::bf16, memory::format_tag::any)
            : memory::desc({K, N}, memory::data_type::bf16, b_tag);
        auto c_md = memory::desc({DNNL_RUNTIME_DIM_VAL, N}, dt_out, memory::format_tag::ab);

        if (with_bias) {
            auto bias_md_desc = memory::desc({1, N}, memory::data_type::bf16, memory::format_tag::ab);
            pd = matmul::primitive_desc(eng, a_md, b_md, bias_md_desc, c_md);
            bias_mem = memory(bias_md_desc, eng);
        } else {
            pd = matmul::primitive_desc(eng, a_md, b_md, c_md);
        }
        prim = matmul(pd);
        weights_md = pd.weights_desc();

        // Pre-create b_mem with fixed shape
        b_mem = memory(weights_md, eng);
    }

    size_t packed_weights_size() const { return weights_md.get_size(); }

    void reorder_weights(dnnl::engine& eng, dnnl::stream& strm,
                         const void* src, void* dst) const {
        using namespace dnnl;
        auto b_tag = transposed_b ? memory::format_tag::ba : memory::format_tag::ab;
        auto user_md = memory::desc({K_, N_}, memory::data_type::bf16, b_tag);
        auto src_mem = memory(user_md, eng, const_cast<void*>(src));
        auto dst_mem = memory(weights_md, eng, dst);
        if (user_md == weights_md) {
            std::memcpy(dst, src, user_md.get_size());
            return;
        }
        reorder(src_mem, dst_mem).execute(strm, src_mem, dst_mem);
        strm.wait();
    }

    void execute(dnnl::engine& eng, dnnl::stream& strm,
                 const void* A, const void* B, const void* bias, void* C,
                 int M, int K, int N) {
        using namespace dnnl;
        auto dt_out = f32_output ? memory::data_type::f32 : memory::data_type::bf16;

        // Recreate a_mem/c_mem only when M changes
        if (M != cached_M_) {
            auto a_md = memory::desc({M, K}, memory::data_type::bf16, memory::format_tag::ab);
            auto c_md = memory::desc({M, N}, dt_out, memory::format_tag::ab);
            a_mem = memory(a_md, eng);
            c_mem = memory(c_md, eng);
            cached_M_ = M;
        }

        a_mem.set_data_handle(const_cast<void*>(A));
        b_mem.set_data_handle(const_cast<void*>(B));
        c_mem.set_data_handle(C);

        if (has_bias) {
            bias_mem.set_data_handle(const_cast<void*>(bias));
            prim.execute(strm, {
                {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem},
                {DNNL_ARG_BIAS, bias_mem}, {DNNL_ARG_DST, c_mem}
            });
        } else {
            prim.execute(strm, {
                {DNNL_ARG_SRC, a_mem}, {DNNL_ARG_WEIGHTS, b_mem},
                {DNNL_ARG_DST, c_mem}
            });
        }
        strm.wait();
    }
};

// Experimental oneDNN ukernel BRGeMM path for AVX512 BF16 MoE tiles.
// It intentionally excludes bias/activation/scatter so those semantics stay
// identical to the established expert path.
struct BrgemmTile {
    dnnl_brgemm_t handle = nullptr;
    dnnl_transform_t transform = nullptr;
    int M = 0;
    int N = 0;
    int K = 0;
    size_t scratch_size = 0;
    bool need_pack = false;

    // ldc: row stride of C. The MoE writes each 64-column tile straight
    // into its place in the full-width output (ldc = 1280 / 640) instead of
    // a 64-wide temporary that was then memcpy'd row by row.
    void create(int m, int n, int k, int ldc) {
        M = m;
        N = n;
        K = k;
        auto check = [](dnnl_status_t st, const char* what) {
            if (st != dnnl_success) {
                throw std::runtime_error(std::string("brgemm ") + what + " failed: " + std::to_string(st));
            }
        };
        check(dnnl_brgemm_create(&handle, M, N, K, 1, K, N, ldc,
                  dnnl_bf16, dnnl_bf16, dnnl_f32), "create");
        check(dnnl_brgemm_set_add_C(handle, 0), "set_add_C");
        check(dnnl_brgemm_finalize(handle), "finalize");

        dnnl_pack_type_t pack_type = dnnl_pack_type_undef;
        check(dnnl_brgemm_get_B_pack_type(&pack_type, dnnl_bf16, dnnl_bf16), "get_B_pack_type");
        need_pack = pack_type == dnnl_pack_type_pack32;
        if (need_pack) {
            auto st = dnnl_transform_create(&transform, K, N, dnnl_pack_type_no_trans,
                                            N, N, dnnl_bf16, dnnl_bf16);
            if (st == dnnl_success) {
                check(dnnl_transform_generate(transform), "transform_generate");
            } else {
                need_pack = false;
                transform = nullptr;
            }
        }

        check(dnnl_brgemm_generate(handle), "generate");
        check(dnnl_brgemm_get_scratchpad_size(handle, &scratch_size), "scratch_size");
    }

    size_t packed_B_elems() const { return static_cast<size_t>(K) * N; }

    void pack_B(const void* src, void* dst) const {
        if (need_pack) {
            dnnl_status_t st = dnnl_transform_execute(transform, src, dst);
            if (st != dnnl_success) {
                throw std::runtime_error("brgemm transform_execute failed: " + std::to_string(st));
            }
        } else {
            std::memcpy(dst, src, packed_B_elems() * sizeof(bf16_t));
        }
    }

    void execute(const void* A, const void* B, void* C, void* scratch) const {
        dnnl_dim_t offsets[2] = {0, 0};
        dnnl_status_t st = dnnl_brgemm_execute(handle, A, B, offsets, C, scratch);
        if (st != dnnl_success) {
            throw std::runtime_error("brgemm execute failed: " + std::to_string(st));
        }
    }

    void set_hw_context() const {
        // Under an ISA cap that removes AMX, the tile context is irrelevant
        // to the generated (AVX512) kernels and the per-call setup is pure
        // overhead multiplied by (layers x expert assignments).
        if (amx_disabled_by_env()) return;
        dnnl_status_t st = dnnl_brgemm_set_hw_context(handle);
        if (st != dnnl_success) {
            throw std::runtime_error("brgemm set_hw_context failed: " + std::to_string(st));
        }
    }

    ~BrgemmTile() {
        if (transform) dnnl_transform_destroy(transform);
        if (handle) dnnl_brgemm_destroy(handle);
    }
};

// Tiles are keyed by the exact expert token count M. With packed batching the
// set of observed M values is sparse and unbounded, so a map is used instead of
// a dense array sized to the maximum sequence length.
//
// Thread-safety: ensure_shape() must only be called from the serial section
// before the expert parallel_for; mlp1_at()/mlp2_at() are read-only lookups and
// are safe to call concurrently.
struct BrgemmMoeCache {
    // 32-column tiles provide finer (expert, tile) parallelism while
    // preserving identical per-element K-reduction order.
    static constexpr int TILE_N = 32;
    static constexpr int MAX_M = 65536;
    std::unordered_map<int, std::unique_ptr<BrgemmTile>> mlp1;
    std::unordered_map<int, std::unique_ptr<BrgemmTile>> mlp2;
    size_t max_scratch = 0;

    void ensure_shape(int H, int I, int m) {
        if (m <= 0 || m > MAX_M || mlp1.count(m)) return;
        // AMX ukernel generation is expensive; create only shapes that are
        // actually used by the current routing distribution.
        auto t1 = std::make_unique<BrgemmTile>();
        auto t2 = std::make_unique<BrgemmTile>();
        // The kernels write into per-task buffers (see brgemm_short_forward):
        // mlp1 a gate tile and its up tile side by side, mlp2 one tile.
        t1->create(m, TILE_N, H, 2 * TILE_N);
        t2->create(m, TILE_N, I, TILE_N);
        max_scratch = std::max({max_scratch, t1->scratch_size, t2->scratch_size});
        mlp1.emplace(m, std::move(t1));
        mlp2.emplace(m, std::move(t2));
    }

    const BrgemmTile& mlp1_at(int m) const { return *mlp1.at(m); }
    const BrgemmTile& mlp2_at(int m) const { return *mlp2.at(m); }
};

// ─── AMX tile kernel for the BRGeMM-packed paths ────────────────
// C[32 x 32] (f32) = A[32 x K] (bf16, row stride lda) x B (K x 32, packed by
// amx_pack_tile). The oneDNN ukernel API (v3.13) enables C prefetching only,
// so every A/B tile load that misses L2 stalls -- the normal case inside the
// forward (32 cores, M=64 N=32 K=640: 767 GFLOP/s/core hot, 305 with A and B
// out of L2). This kernel prefetches the next two K-steps while the current
// TDPBF16PS run (862 / 489 in the same test). Each output element is
// accumulated over K in ascending 32-wide steps, like the oneDNN kernel.
// Always 32 rows: callers pad A and C by up to 31 rows, extra rows are junk.
// Used only when g_amx_kernel is set (AMX usable, weights packed for it).
#ifdef __AMX_BF16__
struct alignas(64) AmxTileConfig {
    uint8_t palette_id, start_row, reserved[14];
    uint16_t colsb[16];
    uint8_t rows[16];
};
inline void amx_configure() {
    static const AmxTileConfig cfg = [] {
        AmxTileConfig c{};
        c.palette_id = 1;
        for (int i = 0; i < 8; ++i) { c.colsb[i] = 64; c.rows[i] = 16; }
        return c;
    }();
    _tile_loadconfig(&cfg);
}
inline void amx_gemm_32x32(const bf16_t* A, int lda, const bf16_t* B, int K,
                           float* C, int ldc) {
    const int steps = K / 32;
    _tile_zero(4);
    _tile_zero(5);
    _tile_zero(6);
    _tile_zero(7);
    for (int kk = 0; kk < steps; ++kk) {
        if (kk + 2 < steps) {
            const char* na = reinterpret_cast<const char*>(A + (kk + 2) * 32);
            for (int r = 0; r < 32; ++r) _mm_prefetch(na + static_cast<size_t>(r) * lda * 2, _MM_HINT_T0);
            const char* nb = reinterpret_cast<const char*>(B + static_cast<size_t>(kk + 2) * 1024);
            for (int o = 0; o < 2048; o += 64) _mm_prefetch(nb + o, _MM_HINT_T0);
        }
        const bf16_t* a = A + kk * 32;
        const bf16_t* b = B + static_cast<size_t>(kk) * 1024;
        _tile_loadd(0, a, lda * 2);
        _tile_loadd(1, a + static_cast<size_t>(16) * lda, lda * 2);
        _tile_loadd(2, b, 64);
        _tile_loadd(3, b + 512, 64);
        _tile_dpbf16ps(4, 0, 2);
        _tile_dpbf16ps(5, 0, 3);
        _tile_dpbf16ps(6, 1, 2);
        _tile_dpbf16ps(7, 1, 3);
    }
    _tile_stored(4, C, ldc * 4);
    _tile_stored(5, C + 16, ldc * 4);
    _tile_stored(6, C + static_cast<size_t>(16) * ldc, ldc * 4);
    _tile_stored(7, C + static_cast<size_t>(16) * ldc + 16, ldc * 4);
}
#endif
// tile: [K][32] row-major -> per 32-wide K-step, two 16-column halves, each
// 16 rows of (column, k-pair) as the B operand of TDPBF16PS expects.
inline void amx_pack_tile(const bf16_t* tile, bf16_t* dst, int K) {
    for (int kk = 0; kk < K / 32; ++kk)
        for (int h = 0; h < 2; ++h)
            for (int p = 0; p < 16; ++p)
                for (int c = 0; c < 16; ++c)
                    for (int e = 0; e < 2; ++e)
                        dst[((static_cast<size_t>(kk) * 2 + h) * 16 + p) * 32 + c * 2 + e] =
                            tile[static_cast<size_t>(kk * 32 + 2 * p + e) * 32 + h * 16 + c];
}

// Dense projections (QKV, output, router) run as (64-row block x 32-column
// tile) tasks on the TBB arena; see PiiEngine::dense_forward.
constexpr int DENSE_NT = 32;
constexpr int DENSE_MB = 64;

} // namespace pii::detail
