// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "runtime.h"

namespace pii {
using namespace detail;

// Expert rows are fed to the kernels in blocks of at most 32 rows (the AMX
// kernel's height). oneDNN ukernels with M >= 128 ran at half the FLOP/s of
// M <= 96 ones (single core, hot cache, N=32, K=640: 383 vs 760), so the
// fallback path uses the same blocks. Each output row keeps the same K order.
static constexpr int MOE_MB = 32;

void PiiEngine::gate_and_route(int layer, int seq_len) {
    const auto& lw = weights_.layers[layer];
    int H = cfg_.hidden_size;
    int E = cfg_.num_experts;
    int K = cfg_.experts_per_token;
    int K_eff = effective_experts_per_token(cfg_);
    double t0, t1;

    t0 = now_ms();
    rmsnorm(scratch_.hidden.data(), lw.mlp_norm_scale, scratch_.norm_out.data(), seq_len, H);
    t1 = now_ms();
    if (g_timing_enabled) g_timing.moe_rmsnorm += t1 - t0;

    // Gate: f32 output for numerical stability
    t0 = now_ms();
    if (brgemm_moe_ready_)
        dense_forward(scratch_.norm_out.data(), brgemm_gate_weight_[layer].data(), lw.gate_bias,
                      scratch_.gate_out.data(), seq_len, H, E, true);
    else
        g_gate_matmul.execute(g_eng, g_strm,
            scratch_.norm_out.data(), lw.gate_weight, lw.gate_bias,
            scratch_.gate_out.data(), seq_len, H, E);
    t1 = now_ms();
    if (g_timing_enabled) g_timing.moe_gate_matmul += t1 - t0;

    // Top-K + softmax, per token (independent rows).
    t0 = now_ms();
    parallel_rows(seq_len, 64, [&](int s0, int s1) {
    for (int s = s0; s < s1; ++s) {
        float* g = scratch_.gate_out.data() + s * E;
        int* idx = scratch_.expert_indices.data() + s * K;
        float* wt = scratch_.expert_weights.data() + s * K;

        // Find top-4 with simple selection (avoids vector allocation)
        int top_idx[4] = {0, 0, 0, 0};
        float top_val[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        for (int e = 0; e < E; ++e) {
            // Find min in top_val
            int min_pos = 0;
            for (int j = 1; j < K; ++j)
                if (top_val[j] < top_val[min_pos]) min_pos = j;
            if (g[e] > top_val[min_pos]) {
                top_val[min_pos] = g[e];
                top_idx[min_pos] = e;
            }
        }

        // Sort top-4 by value descending
        for (int a = 0; a < K - 1; ++a)
            for (int b = a + 1; b < K; ++b)
                if (top_val[b] > top_val[a]) {
                    std::swap(top_val[a], top_val[b]);
                    std::swap(top_idx[a], top_idx[b]);
                }

        float max_val = top_val[0];
        float sum_exp = 0.0f;
        for (int k = 0; k < K_eff; ++k) {
            wt[k] = std::exp(top_val[k] - max_val);
            sum_exp += wt[k];
        }
        for (int k = 0; k < K_eff; ++k) {
            idx[k] = top_idx[k];
            wt[k] = wt[k] / sum_exp / K_eff;
        }
        for (int k = K_eff; k < K; ++k) {
            idx[k] = top_idx[0];
            wt[k] = 0.0f;
        }
    }
    });
    t1 = now_ms();
    if (g_timing_enabled) g_timing.moe_topk += t1 - t0;

    // Per-expert row lists by counting sort (no per-layer heap allocation):
    // rows of expert e are [expert_offset[e], expert_offset[e+1]), tokens in
    // ascending order; row r carries slot = token*K + k and its weight.
    t0 = now_ms();
    auto& off = scratch_.expert_offset;
    std::fill(off.begin(), off.end(), 0);
    // Counting sort in token blocks: block b counts its rows per expert, the
    // prefix over (expert, block) gives every block its write position, and
    // each block writes in ascending token order (identical to a serial pass).
    const int total = seq_len * K;
    const int nblk = total >= 32768 ? std::min(64, total / 4096) : 1;
    thread_local std::vector<int> cnt;
    cnt.assign(static_cast<size_t>(nblk) * E, 0);
    auto blk_range = [&](int b, int& a0, int& a1) {
        a0 = static_cast<int>(static_cast<int64_t>(total) * b / nblk);
        a1 = static_cast<int>(static_cast<int64_t>(total) * (b + 1) / nblk);
    };
    int* const cnt_p = cnt.data();
    parallel_rows(nblk, 1, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            int a0, a1;
            blk_range(b, a0, a1);
            int* c = cnt_p + static_cast<size_t>(b) * E;
            for (int a = a0; a < a1; ++a)
                if (scratch_.expert_weights[a] != 0.0f) ++c[scratch_.expert_indices[a]];
        }
    });
    {
        int pos = 0;
        for (int e = 0; e < E; ++e) {
            off[e] = pos;
            for (int b = 0; b < nblk; ++b) {
                const int c = cnt_p[static_cast<size_t>(b) * E + e];
                cnt_p[static_cast<size_t>(b) * E + e] = pos;   // block's first row
                pos += c;
            }
        }
        off[E] = pos;
    }
    parallel_rows(nblk, 1, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            int a0, a1;
            blk_range(b, a0, a1);
            int* fill = cnt_p + static_cast<size_t>(b) * E;
            for (int a = a0; a < a1; ++a) {
                const float w = scratch_.expert_weights[a];
                if (w == 0.0f) continue;
                const int r = fill[scratch_.expert_indices[a]]++;
                scratch_.assign_slot[r] = a;
                scratch_.assign_weight[r] = w;
            }
        }
    });
    int na = 0;
    for (int e = 0; e < E; ++e)
        if (off[e + 1] > off[e]) scratch_.active_experts[na++] = e;
    // Busiest experts first for better load balancing.
    std::stable_sort(scratch_.active_experts.begin(), scratch_.active_experts.begin() + na,
                     [&](int a, int b) {
                         return off[a + 1] - off[a] > off[b + 1] - off[b];
                     });
    scratch_.num_active = na;
    t1 = now_ms();
    if (g_timing_enabled) g_timing.moe_build_lists += t1 - t0;
}

// One expert row's output into its slot: out (f32, without bias) + bias,
// rounded to bf16 as the bf16 reference model does (high-precision mode
// keeps f32), times the routing weight.
static inline void write_slot(float* slot, const float* out, const bf16_t* bias,
                              float w, int H) {
    if (g_high_precision_moe) {
        for (int d = 0; d < H; ++d) slot[d] = (out[d] + bf16_to_f32(bias[d])) * w;
    } else {
        for (int d = 0; d < H; ++d)
            slot[d] = bf16_to_f32(f32_to_bf16(out[d] + bf16_to_f32(bias[d]))) * w;
    }
}

// Per-thread BRGeMM scratchpad, grown to the largest kernel's need.
static uint8_t* brgemm_thread_scratch() {
    thread_local std::vector<uint8_t> buf;
    if (buf.size() < g_brgemm_moe.max_scratch) buf.resize(g_brgemm_moe.max_scratch);
    return buf.data();
}

// BRGeMM MoE for every length. Parallelism over experts alone leaves threads
// idle on short inputs and serializes hot experts on long ones, so the work
// items are (expert, 32-column tile) pairs. Only the BRGeMM packed weights
// exist, no second packed copy of the experts (the oneDNN copy cost 2.5 GB).
void PiiEngine::brgemm_short_forward(int layer, int seq_len) {
    (void)seq_len;
    const auto& lw = weights_.layers[layer];
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    constexpr int NT = BrgemmMoeCache::TILE_N;
    const int T1 = 2 * I / NT, T2 = H / NT;
    const auto& off = scratch_.expert_offset;
    const int na = scratch_.num_active;
    const int* act = scratch_.active_experts.data();
    const int rows = off[cfg_.num_experts];

    auto& sc = scratch_;
    if (sc.short_gather.size() < static_cast<size_t>(rows + MOE_MB) * H) {
        sc.short_gather.resize(static_cast<size_t>(rows + MOE_MB) * H);
        sc.short_swiglu.resize(static_cast<size_t>(rows + MOE_MB) * I);
    }
    const int K = cfg_.experts_per_token;
    int64_t ns_mark = now_ns();
    auto lap = [&](std::atomic<int64_t>& slot) {
        if (!g_timing_enabled) return;
        const int64_t ns = now_ns();
        slot += ns - ns_mark;
        ns_mark = ns;
    };
    auto gather = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r)
            std::memcpy(sc.short_gather.data() + static_cast<size_t>(r) * H,
                        sc.norm_out.data() + static_cast<size_t>(sc.assign_slot[r] / K) * H,
                        H * sizeof(bf16_t));
    };
    constexpr int CHUNK = 256;
    const bool by_rows = g_amx_kernel && rows >= 48 * na;
    // The row-chunk path gathers each chunk's rows itself, right before use.
    if (!by_rows) parallel_rows(rows, 64, gather);
    lap(g_timing.expert_gather);

    // mlp1 for one gate/up column-tile pair over rows [r0, r0+n) of expert
    // eid: gate tile j and up tile j + I/NT go into a task-local buffer, then
    // bias + SwiGLU; the bf16 result lands at dst (row stride ld).
    const int TI = I / NT;
    auto mlp1_tile = [&](int eid, int tile, int r0, int n, bf16_t* dst, int ld) {
        thread_local std::vector<float> m1, act_f32;
        thread_local std::vector<bf16_t> act_bf16;
        if (m1.size() < static_cast<size_t>(n + MOE_MB) * 2 * NT) {
            m1.resize(static_cast<size_t>(n + MOE_MB) * 2 * NT);
            act_f32.resize(static_cast<size_t>(n) * NT);
            act_bf16.resize(static_cast<size_t>(n) * NT);
        }
        const bf16_t* x = sc.short_gather.data() + static_cast<size_t>(r0) * H;
        const bf16_t* w = brgemm_mlp1_weight_[layer].data() + static_cast<size_t>(eid) * T1 * H * NT;
        const bf16_t* wg = w + static_cast<size_t>(tile) * H * NT;
        const bf16_t* wu = w + static_cast<size_t>(tile + TI) * H * NT;
        for (int b0 = 0; b0 < n; b0 += MOE_MB) {
            float* c = m1.data() + static_cast<size_t>(b0) * 2 * NT;
            const bf16_t* xa = x + static_cast<size_t>(b0) * H;
#ifdef __AMX_BF16__
            if (g_amx_kernel) {
                amx_gemm_32x32(xa, H, wg, H, c, 2 * NT);
                amx_gemm_32x32(xa, H, wu, H, c + NT, 2 * NT);
                continue;
            }
#endif
            const auto& k1 = g_brgemm_moe.mlp1_at(std::min(MOE_MB, n - b0));
            k1.set_hw_context();
            k1.execute(xa, wg, c, brgemm_thread_scratch());
            k1.execute(xa, wu, c + NT, brgemm_thread_scratch());
        }
        const bf16_t* b1 = lw.mlp1_bias + static_cast<size_t>(eid) * 2 * I + tile * NT;
        for (int r = 0; r < n; ++r) {
            float* row = m1.data() + static_cast<size_t>(r) * 2 * NT;
            for (int c = 0; c < NT; ++c) {
                row[c] += bf16_to_f32(b1[c]);
                row[NT + c] += bf16_to_f32(b1[I + c]);
            }
        }
        if (g_high_precision_moe) {
            avx512_swiglu_f32_to_f32(m1.data(), act_f32.data(), n, NT, cfg_.swiglu_alpha,
                                     cfg_.swiglu_limit);
            for (int j = 0; j < n * NT; ++j) act_bf16[j] = f32_to_bf16(act_f32[j]);
        } else {
            avx512_swiglu_f32_to_bf16(m1.data(), act_bf16.data(), n, NT, cfg_.swiglu_alpha,
                                      cfg_.swiglu_limit);
        }
        for (int r = 0; r < n; ++r)
            std::memcpy(dst + static_cast<size_t>(r) * ld + tile * NT,
                        act_bf16.data() + static_cast<size_t>(r) * NT, NT * sizeof(bf16_t));
    };
    // mlp2 for output tile `tile` over rows [r0, r0+n) of expert eid, input
    // rows at a (row stride I, padded to whole 32-row blocks); bias, rounding
    // and the routing weight go straight into the slots.
    auto mlp2_tile = [&](int eid, int tile, int r0, int n, const bf16_t* a) {
        thread_local std::vector<float> m2;
        if (m2.size() < static_cast<size_t>(n + MOE_MB) * NT) m2.resize(static_cast<size_t>(n + MOE_MB) * NT);
        const bf16_t* w = brgemm_mlp2_weight_[layer].data()
            + (static_cast<size_t>(eid) * T2 + tile) * I * NT;
        for (int b0 = 0; b0 < n; b0 += MOE_MB) {
#ifdef __AMX_BF16__
            if (g_amx_kernel) {
                amx_gemm_32x32(a + static_cast<size_t>(b0) * I, I, w, I,
                               m2.data() + static_cast<size_t>(b0) * NT, NT);
                continue;
            }
#endif
            const auto& k2 = g_brgemm_moe.mlp2_at(std::min(MOE_MB, n - b0));
            k2.set_hw_context();
            k2.execute(a + static_cast<size_t>(b0) * I, w,
                       m2.data() + static_cast<size_t>(b0) * NT, brgemm_thread_scratch());
        }
        const bf16_t* b2 = lw.mlp2_bias + static_cast<size_t>(eid) * H + tile * NT;
        for (int r = 0; r < n; ++r)
            write_slot(sc.moe_slots.data() + static_cast<size_t>(sc.assign_slot[r0 + r]) * H + tile * NT,
                       m2.data() + static_cast<size_t>(r) * NT, b2, sc.assign_weight[r0 + r], NT);
    };

    // Long inputs (>= 48 rows per expert on average, ~1.5k tokens): a work item is a chunk
    // of <= 256 rows of one expert, run through every mlp1 tile and then
    // every mlp2 tile. Its inputs and SwiGLU rows stay in this core's L2
    // instead of being re-read from L3/DRAM by 20 tile tasks on other cores;
    // each weight tile is still read once per chunk. Shorter inputs keep the
    // (expert, column tile) items, which have enough parallelism. Both orders
    // compute every element with the same kernels and arithmetic.
    tbb::task_arena& arena = shared_arena(arena_threads_);
    if (by_rows) {
        struct Chunk { int eid, r0, n; };
        // Not thread_local: the workers below must see this thread's list.
        std::vector<Chunk> chunks;
        chunks.reserve(static_cast<size_t>(na) * 4);
        for (int ai = 0; ai < na; ++ai) {
            const int eid = act[ai], r0 = off[eid], n = off[eid + 1] - r0;
            const int parts = (n + CHUNK - 1) / CHUNK;
            // Equal parts, rounded up to whole 32-row kernel blocks.
            const int step = ((n + parts - 1) / parts + MOE_MB - 1) / MOE_MB * MOE_MB;
            for (int a0 = 0; a0 < n; a0 += step)
                chunks.push_back({eid, r0 + a0, std::min(step, n - a0)});
        }
        std::sort(chunks.begin(), chunks.end(), [](const Chunk& x, const Chunk& y) { return x.n > y.n; });
        arena.execute([&] {
            tbb::parallel_for(0, static_cast<int>(chunks.size()), [&](int ci) {
                const Chunk ch = chunks[ci];
                thread_local std::vector<bf16_t> act;
                if (act.size() < static_cast<size_t>(CHUNK + MOE_MB) * I)
                    act.resize(static_cast<size_t>(CHUNK + MOE_MB) * I);
                gather(ch.r0, ch.r0 + ch.n);
#ifdef __AMX_BF16__
                amx_configure();
#endif
                for (int tile = 0; tile < TI; ++tile) mlp1_tile(ch.eid, tile, ch.r0, ch.n, act.data(), I);
                for (int tile = 0; tile < T2; ++tile) mlp2_tile(ch.eid, tile, ch.r0, ch.n, act.data());
            }, tbb::simple_partitioner());
        });
        lap(g_timing.expert_mlp1);
    } else {
        arena.execute([&] {
            tbb::parallel_for(0, na * TI, [&](int task) {
                const int eid = act[task / TI], tile = task % TI;
                const int r0 = off[eid], n = off[eid + 1] - r0;
#ifdef __AMX_BF16__
                if (g_amx_kernel) amx_configure();
#endif
                mlp1_tile(eid, tile, r0, n, sc.short_swiglu.data() + static_cast<size_t>(r0) * I, I);
            });
            lap(g_timing.expert_mlp1);
            tbb::parallel_for(0, na * T2, [&](int task) {
                const int eid = act[task / T2], tile = task % T2;
                const int r0 = off[eid], n = off[eid + 1] - r0;
#ifdef __AMX_BF16__
                if (g_amx_kernel) amx_configure();
#endif
                mlp2_tile(eid, tile, r0, n, sc.short_swiglu.data() + static_cast<size_t>(r0) * I);
            });
            lap(g_timing.expert_mlp2);
        });
    }
    dnnl_status_t release_status = dnnl_brgemm_release_hw_context();
    if (release_status != dnnl_success)
        throw std::runtime_error("brgemm release_hw_context failed: " + std::to_string(release_status));
}

void PiiEngine::expert_parallel_forward(int layer, int seq_len) {
    const auto& lw = weights_.layers[layer];
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int K = cfg_.experts_per_token;
    const auto& off = scratch_.expert_offset;
    const int na = scratch_.num_active;
    const int* act = scratch_.active_experts.data();
    double t0, t1;

    static int seq_threshold = []() {
        const char* env = std::getenv("PII_SEQ_THRESHOLD");
        return env ? std::atoi(env) : 32;  // default: seq_len <= 32 → short path
    }();
    const bool use_brgemm = brgemm_moe_ready_ && seq_len <= BrgemmMoeCache::MAX_M;
    const int max_rows = na > 0 ? off[act[0] + 1] - off[act[0]] : 0;
    if (use_brgemm) {
        // JIT kernels for new row counts are generated here, serially.
        for (int ai = 0; ai < na; ++ai) {
            const int n = off[act[ai] + 1] - off[act[ai]];
            g_brgemm_moe.ensure_shape(H, I, std::min(n, MOE_MB));
            if (n > MOE_MB && n % MOE_MB) g_brgemm_moe.ensure_shape(H, I, n % MOE_MB);
        }
    }
    if (!use_brgemm) scratch_.ensure_thread_capacity(max_rows, cfg_);

    // Gather an expert's input rows into a contiguous buffer.
    auto gather = [&](int eid, bf16_t* dst) {
        for (int r = off[eid]; r < off[eid + 1]; ++r)
            std::memcpy(dst + static_cast<size_t>(r - off[eid]) * H,
                        scratch_.norm_out.data() + static_cast<size_t>(scratch_.assign_slot[r] / K) * H,
                        H * sizeof(bf16_t));
    };
    // Scatter bf16 (or f32) expert output rows into their slots.
    auto scatter = [&](int eid, const bf16_t* out_bf16, const float* out_f32) {
        for (int r = off[eid]; r < off[eid + 1]; ++r) {
            float* slot = scratch_.moe_slots.data() + static_cast<size_t>(scratch_.assign_slot[r]) * H;
            const float w = scratch_.assign_weight[r];
            const size_t i = static_cast<size_t>(r - off[eid]) * H;
            if (out_f32) for (int dd = 0; dd < H; ++dd) slot[dd] = out_f32[i + dd] * w;
            else for (int dd = 0; dd < H; ++dd) slot[dd] = bf16_to_f32(out_bf16[i + dd]) * w;
        }
    };

    t0 = now_ms();
    if (use_brgemm) {
        // Every length runs the (expert x tile) path: its kernels write into
        // task-local buffers, which the per-expert path below cannot use.
        brgemm_short_forward(layer, seq_len);
    } else if (seq_len <= seq_threshold) {
        // Sequential multi-thread oneDNN: experts one after another, each
        // matmul using all OMP threads (short sequences, no BRGeMM).
        if (layer == 0 && g_timing_enabled && g_timing.count == 0)
            std::cerr << "  [SEQ-MT] seq_len=" << seq_len << " active=" << na
                      << " omp=" << omp_get_max_threads() << std::endl;
        auto& ts = scratch_.thread_scratch[0];
        const bool use_packed_mlp = !amx_disabled_by_env() && seq_len <= 16
                                    && !packed_mlp1_weight_[layer].empty();
        for (int ai = 0; ai < na; ++ai) {
            const int eid = act[ai];
            const int N_tok = off[eid + 1] - off[eid];
            gather(eid, ts.gather_buf.data());
            const void* w1 = use_packed_mlp
                ? static_cast<const void*>(packed_mlp1_weight_[layer].data() + static_cast<size_t>(eid) * packed_mlp1_stride_)
                : static_cast<const void*>(lw.mlp1_weight + static_cast<size_t>(eid) * H * (2 * I));
            const bf16_t* b1 = lw.mlp1_bias + static_cast<size_t>(eid) * (2 * I);
            const void* w2 = use_packed_mlp
                ? static_cast<const void*>(packed_mlp2_weight_[layer].data() + static_cast<size_t>(eid) * packed_mlp2_stride_)
                : static_cast<const void*>(lw.mlp2_weight + static_cast<size_t>(eid) * I * H);
            const bf16_t* b2 = lw.mlp2_bias + static_cast<size_t>(eid) * H;
            (use_packed_mlp ? g_mlp1_packed_matmul : g_mlp1_matmul).execute(g_eng, g_strm,
                ts.gather_buf.data(), w1, b1, ts.mlp1_out.data(), N_tok, H, 2 * I);
            if (g_high_precision_moe) {
                avx512_swiglu_f32_to_f32(ts.mlp1_out.data(), ts.swiglu_out_f32.data(),
                                         N_tok, I, cfg_.swiglu_alpha, cfg_.swiglu_limit);
                for (int j = 0; j < N_tok * I; ++j)
                    ts.swiglu_out[j] = f32_to_bf16(ts.swiglu_out_f32[j]);
                g_mlp2_f32_matmul.execute(g_eng, g_strm,
                    ts.swiglu_out.data(), w2, b2, ts.mlp2_out_f32.data(), N_tok, I, H);
                scatter(eid, nullptr, ts.mlp2_out_f32.data());
            } else {
                avx512_swiglu_f32_to_bf16(ts.mlp1_out.data(), ts.swiglu_out.data(),
                                          N_tok, I, cfg_.swiglu_alpha, cfg_.swiglu_limit);
                (use_packed_mlp ? g_mlp2_packed_matmul : g_mlp2_matmul).execute(g_eng, g_strm,
                    ts.swiglu_out.data(), w2, b2, ts.mlp2_out.data(), N_tok, I, H);
                scatter(eid, ts.mlp2_out.data(), nullptr);
            }
        }
    } else {
        // TBB parallel mode: each expert uses 1 OMP thread
        int saved_omp_threads = omp_get_max_threads();
        int tbb_omp_threads = env_int_or("PII_TBB_OMP_THREADS", 1);
        omp_set_num_threads(tbb_omp_threads);
        if (g_timing_enabled && layer == 0 && g_timing.count == 0)
            std::cout << "  [TBB-1T] saved=" << saved_omp_threads
                      << " set=" << tbb_omp_threads << " verify=" << omp_get_max_threads() << std::endl;
        shared_arena(arena_threads_).execute([&] {
        tbb::parallel_for(
            tbb::blocked_range<int>(0, na),
            [&](const tbb::blocked_range<int>& range) {
                // omp_set_num_threads() sets a thread-local ICV, so bound
                // each TBB worker explicitly here to avoid nested OpenMP team
                // oversubscription when calling oneDNN matmul.
                //
                // The BRGeMM path deliberately does NOT touch the ICV inside
                // TBB workers: it issues no OpenMP work from them, and calling
                // omp_set_num_threads() there forces unnecessary OpenMP team
                // rebuilds.
                if (omp_get_max_threads() != tbb_omp_threads)
                    omp_set_num_threads(tbb_omp_threads);

                thread_local dnnl::engine local_eng(dnnl::engine::kind::cpu, 0);
                thread_local dnnl::stream local_strm(local_eng);
                thread_local CachedMatmul local_mlp1;
                thread_local CachedMatmul local_mlp2;
                thread_local CachedMatmul local_mlp2_f32;
                thread_local bool local_init = false;
                if (!local_init) {
                    local_mlp1.create(local_eng, 640, 1280, true, true, false);
                    local_mlp2.create(local_eng, 640, 640, true, false, false);
                    local_mlp2_f32.create(local_eng, 640, 640, true, true, false);
                    local_init = true;
                }

                int tid = tbb::this_task_arena::current_thread_index();
                if (tid < 0) tid = 0;
                tid = tid % static_cast<int>(scratch_.thread_scratch.size());
                auto& ts = scratch_.thread_scratch[tid];

                for (int ai = range.begin(); ai < range.end(); ++ai) {
                    const int eid = act[ai];
                    const int N = off[eid + 1] - off[eid];
                    gather(eid, ts.gather_buf.data());
                    const bf16_t* w1 = lw.mlp1_weight + static_cast<size_t>(eid) * H * (2 * I);
                    const bf16_t* b1 = lw.mlp1_bias + static_cast<size_t>(eid) * (2 * I);
                    const bf16_t* w2 = lw.mlp2_weight + static_cast<size_t>(eid) * I * H;
                    const bf16_t* b2 = lw.mlp2_bias + static_cast<size_t>(eid) * H;
                    local_mlp1.execute(local_eng, local_strm,
                        ts.gather_buf.data(), w1, b1, ts.mlp1_out.data(), N, H, 2 * I);
                    if (g_high_precision_moe) {
                        avx512_swiglu_f32_to_f32(ts.mlp1_out.data(), ts.swiglu_out_f32.data(),
                                                 N, I, cfg_.swiglu_alpha, cfg_.swiglu_limit);
                        for (int j = 0; j < N * I; ++j)
                            ts.swiglu_out[j] = f32_to_bf16(ts.swiglu_out_f32[j]);
                        local_mlp2_f32.execute(local_eng, local_strm,
                            ts.swiglu_out.data(), w2, b2, ts.mlp2_out_f32.data(), N, I, H);
                        scatter(eid, nullptr, ts.mlp2_out_f32.data());
                    } else {
                        avx512_swiglu_f32_to_bf16(ts.mlp1_out.data(), ts.swiglu_out.data(),
                                                  N, I, cfg_.swiglu_alpha, cfg_.swiglu_limit);
                        local_mlp2.execute(local_eng, local_strm,
                            ts.swiglu_out.data(), w2, b2, ts.mlp2_out.data(), N, I, H);
                        scatter(eid, ts.mlp2_out.data(), nullptr);
                    }
                }
            },
            tbb::auto_partitioner());
        });
        omp_set_num_threads(saved_omp_threads);
    }
    t1 = now_ms();
    if (g_timing_enabled) g_timing.moe_expert_parallel += t1 - t0;
}

// hidden += experts_per_token * sum_k slot[token, k], k in fixed order.
void PiiEngine::moe_residual(int seq_len) {
    const int H = cfg_.hidden_size;
    const int K = cfg_.experts_per_token;
    const float scale = static_cast<float>(cfg_.experts_per_token);
    const double t0 = now_ms();
    parallel_rows(seq_len, 32, [&](int s0, int s1) {
        float acc[1024];
        for (int s = s0; s < s1; ++s) {
            std::fill(acc, acc + H, 0.0f);
            for (int k = 0; k < K; ++k) {
                if (scratch_.expert_weights[s * K + k] == 0.0f) continue;
                const float* slot = scratch_.moe_slots.data() + (static_cast<size_t>(s) * K + k) * H;
                for (int d = 0; d < H; ++d) acc[d] += slot[d];
            }
            bf16_t* h = scratch_.hidden.data() + static_cast<size_t>(s) * H;
            for (int d = 0; d < H; ++d)
                h[d] = f32_to_bf16(bf16_to_f32(h[d]) + acc[d] * scale);
        }
    });
    if (g_timing_enabled) g_timing.moe_residual += now_ms() - t0;
}

void PiiEngine::moe_forward(int layer, int seq_len) {
    gate_and_route(layer, seq_len);
    expert_parallel_forward(layer, seq_len);
    moe_residual(seq_len);
}


} // namespace pii
