// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "runtime.h"
#include <type_traits>

namespace pii {
using namespace detail;
void RoPECache::build(int max_seq, const Config& cfg) {
    int half = cfg.head_dim / 2;
    cos_cache.resize(max_seq * half);
    sin_cache.resize(max_seq * half);

    float concentration = 0.1f * std::log(cfg.rope_scaling_factor) + 1.0f;
    float log_theta = std::log(cfg.rope_theta);
    float d_half = static_cast<float>(half);
    float low = d_half * std::log(cfg.initial_context_length / (cfg.rope_ntk_beta * 2.0f * static_cast<float>(M_PI))) / log_theta;
    float high = d_half * std::log(cfg.initial_context_length / (cfg.rope_ntk_alpha * 2.0f * static_cast<float>(M_PI))) / log_theta;

    std::vector<float> inv_freq(half);
    for (int i = 0; i < half; ++i) {
        float freq = std::pow(cfg.rope_theta, 2.0f * i / cfg.head_dim);
        float interp = 1.0f / (cfg.rope_scaling_factor * freq);
        float extrap = 1.0f / freq;
        float ramp = std::clamp((static_cast<float>(i) - low) / (high - low), 0.0f, 1.0f);
        float mask = 1.0f - ramp;
        inv_freq[i] = interp * (1.0f - mask) + extrap * mask;
    }

    for (int pos = 0; pos < max_seq; ++pos) {
        for (int i = 0; i < half; ++i) {
            float angle = pos * inv_freq[i];
            cos_cache[pos * half + i] = std::cos(angle) * concentration;
            sin_cache[pos * half + i] = std::sin(angle) * concentration;
        }
    }
    built_seq = max_seq;
}

void RoPECache::extend_to(int pos_needed, const Config& cfg) {
    if (pos_needed < built_seq) return;
    // The inv_freq ramp only depends on the config, not on the position, so
    // extending is pure table filling: positions [built_seq, pos_needed).
    // Geometric growth keeps a ramping document from reallocating per chunk.
    int new_len = std::max(pos_needed + 1, built_seq * 2);
    const int half = cfg.head_dim / 2;

    float concentration = 0.1f * std::log(cfg.rope_scaling_factor) + 1.0f;
    float log_theta = std::log(cfg.rope_theta);
    float d_half = static_cast<float>(half);
    float low = d_half * std::log(cfg.initial_context_length / (cfg.rope_ntk_beta * 2.0f * static_cast<float>(M_PI))) / log_theta;
    float high = d_half * std::log(cfg.initial_context_length / (cfg.rope_ntk_alpha * 2.0f * static_cast<float>(M_PI))) / log_theta;

    std::vector<float> inv_freq(half);
    for (int i = 0; i < half; ++i) {
        float freq = std::pow(cfg.rope_theta, 2.0f * i / cfg.head_dim);
        float interp = 1.0f / (cfg.rope_scaling_factor * freq);
        float extrap = 1.0f / freq;
        float ramp = std::clamp((static_cast<float>(i) - low) / (high - low), 0.0f, 1.0f);
        float mask = 1.0f - ramp;
        inv_freq[i] = interp * (1.0f - mask) + extrap * mask;
    }

    cos_cache.resize(static_cast<size_t>(new_len) * half);
    sin_cache.resize(static_cast<size_t>(new_len) * half);
    for (int pos = built_seq; pos < new_len; ++pos) {
        float* cp = cos_cache.data() + static_cast<size_t>(pos) * half;
        float* sp = sin_cache.data() + static_cast<size_t>(pos) * half;
        for (int i = 0; i < half; ++i) {
            float angle = pos * inv_freq[i];
            cp[i] = std::cos(angle) * concentration;
            sp[i] = std::sin(angle) * concentration;
        }
    }
    built_seq = new_len;
}
void PiiEngine::attention_forward(int layer, int seq_len) {
    if (layer == 0 && g_timing_enabled)
        std::cerr << "  [ATTN] omp=" << omp_get_max_threads() << " arena=" << arena_threads_ << std::endl;
    const auto& lw = weights_.layers[layer];
    const int H = cfg_.hidden_size;
    const int d = cfg_.head_dim;                         // 64
    const int num_q_heads = cfg_.num_attention_heads;    // 14
    const int num_kv_heads = cfg_.num_kv_heads;          // 2
    const int q_per_kv = num_q_heads / num_kv_heads;     // 7
    const int q_size = num_q_heads * d;                  // 896
    const int k_size = num_kv_heads * d;                 // 128
    const int qkv_size = q_size + 2 * k_size;            // 1152
    double t0, t1;

    // 1) RMSNorm
    t0 = now_ms();
    rmsnorm(scratch_.hidden.data(), lw.attn_norm_scale, scratch_.norm_out.data(), seq_len, H);
    t1 = now_ms();
    if (g_timing_enabled) g_timing.attn_rmsnorm += t1 - t0;

    // 2) QKV: [S,640] × [640,1152] + bias → [S,1152]
    t0 = now_ms();
    if (brgemm_moe_ready_)
        dense_forward(scratch_.norm_out.data(), brgemm_qkv_weight_[layer].data(), lw.attn_qkv_bias,
                      scratch_.qkv_out.data(), seq_len, H, qkv_size, false);
    else
        g_qkv_matmul.execute(g_eng, g_strm,
            scratch_.norm_out.data(), lw.attn_qkv_weight, lw.attn_qkv_bias,
            scratch_.qkv_out.data(), seq_len, H, qkv_size);
    t1 = now_ms();
    if (g_timing_enabled) g_timing.attn_qkv_matmul += t1 - t0;

    // 3) Split Q/K/V, RoPE, QK scaling -- one parallel pass per token. The
    //    per-element arithmetic and both bf16 roundings (after RoPE, after
    //    scaling) are unchanged, so results are bit-identical to the old
    //    three serial passes.
    t0 = now_ms();
    bf16_t* Q = scratch_.attn_q.data();
    bf16_t* K = scratch_.attn_k.data();
    float* V = scratch_.attn_v.data();
    const float qk_scale = 1.0f / std::sqrt(std::sqrt(static_cast<float>(d)));
    const int half = d / 2;
    const int32_t* pos_of = tok_pos_.data();
    parallel_rows(seq_len, 16, [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            const bf16_t* row = scratch_.qkv_out.data() + static_cast<size_t>(s) * qkv_size;
            // V is only ever widened (exactly) to f32 for the weighted sum, so
            // widen it once here instead of once per (query token, key).
            for (int i = 0; i < k_size; ++i)
                V[static_cast<size_t>(s) * k_size + i] = bf16_to_f32(row[q_size + k_size + i]);
            const float* cos_ptr = rope_.cos_cache.data() + static_cast<size_t>(pos_of[s]) * half;
            const float* sin_ptr = rope_.sin_cache.data() + static_cast<size_t>(pos_of[s]) * half;
            auto rotate = [&](const bf16_t* src, bf16_t* dst, int heads) {
                for (int h = 0; h < heads; ++h) {
                    const bf16_t* in = src + h * d;
                    bf16_t* out = dst + h * d;
                    for (int i = 0; i < half; ++i) {
                        const float x1 = bf16_to_f32(in[2 * i]);
                        const float x2 = bf16_to_f32(in[2 * i + 1]);
                        const bf16_t r1 = f32_to_bf16(x1 * cos_ptr[i] - x2 * sin_ptr[i]);
                        const bf16_t r2 = f32_to_bf16(x2 * cos_ptr[i] + x1 * sin_ptr[i]);
                        out[2 * i] = f32_to_bf16(bf16_to_f32(r1) * qk_scale);
                        out[2 * i + 1] = f32_to_bf16(bf16_to_f32(r2) * qk_scale);
                    }
                }
            };
            rotate(row, Q + static_cast<size_t>(s) * q_size, num_q_heads);
            rotate(row + q_size, K + static_cast<size_t>(s) * k_size, num_kv_heads);
        }
    });
    t1 = now_ms();
    if (g_timing_enabled) g_timing.attn_qkv_split_rope_scale += t1 - t0;

    // 4) Sliding-window attention with sinks, BF16 dot products.
    // Test hook: PII_UNSAFE_NO_SEGMENT_CLAMP=1 reverts to whole-buffer bounds,
    // reintroducing cross-sequence leakage. Used only by --verify-packed to
    // prove the isolation test actually detects a broken clamp. Never set it
    // in production.
    static const bool unsafe_no_clamp = env_enabled("PII_UNSAFE_NO_SEGMENT_CLAMP");
    const int left = cfg_.left_context, right = cfg_.right_context;
    // Softmax over [lo, hi) plus the sink, then the weighted sum of V, for
    // token s and one KV group. sc[qi] points at the score of key lo for
    // query head kv*7+qi and must have one writable slot after key hi-1.
    auto softmax_pv = [&](int s, int kv, int lo, int hi, float* const* sc_rows) {
        const int n = hi - lo;
        float sums[8];
        for (int qi = 0; qi < q_per_kv; ++qi) {
            const int qh = kv * q_per_kv + qi;
            float* sc = sc_rows[qi];
            sc[n] = lw.attn_sinks[qh];   // sink
            // Max is order-independent, so a vector scan changes nothing.
            float max_score = -std::numeric_limits<float>::infinity();
            int mi = 0;
            __m512 vmax = _mm512_set1_ps(max_score);
            for (; mi + 16 <= n + 1; mi += 16)
                vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(sc + mi));
            max_score = _mm512_reduce_max_ps(vmax);
            for (; mi <= n; ++mi) max_score = std::max(max_score, sc[mi]);
            const __m512 vm = _mm512_set1_ps(max_score);
            int i0 = 0;
            if (g_exact_softmax) {
                // std::exp values and each head's sum in order i = 0..n (the
                // seven chains are interleaved below): bit-identical to the
                // scalar softmax of earlier releases.
                for (; i0 + 16 <= n + 1; i0 += 16)
                    _mm512_storeu_ps(sc + i0, exp_ps_exact(_mm512_sub_ps(_mm512_loadu_ps(sc + i0), vm)));
                for (int i = i0; i <= n; ++i) sc[i] = std::exp(sc[i] - max_score);
                sums[qi] = 0.0f;
                continue;
            }
            // Default: vector exp (the Cephes-style polynomial the SwiGLU uses)
            // and a vector sum. Set PII_EXACT_SOFTMAX=1 for scalar std::exp.
            __m512 vs = _mm512_setzero_ps();
            for (; i0 + 16 <= n + 1; i0 += 16) {
                const __m512 e = avx512_exp_ps(_mm512_sub_ps(_mm512_loadu_ps(sc + i0), vm));
                _mm512_storeu_ps(sc + i0, e);
                vs = _mm512_add_ps(vs, e);
            }
            sums[qi] = _mm512_reduce_add_ps(vs);
            for (int i = i0; i <= n; ++i) {
                sc[i] = std::exp(sc[i] - max_score);
                sums[qi] += sc[i];
            }
        }
        if (g_exact_softmax)
            for (int i = 0; i <= n; ++i)
#pragma GCC unroll 8
                for (int qi = 0; qi < 7; ++qi) sums[qi] += sc_rows[qi][i];
        for (int qi = 0; qi < q_per_kv; ++qi) {
            float* sc = sc_rows[qi];
            const float inv_sum = 1.0f / sums[qi];
            for (int i = 0; i <= n; ++i) sc[i] *= inv_sum;
        }

        // Weighted sum of V (f32 accumulation), heads as 4+3 so the
        // accumulators, the V row and the weight all stay in registers
        // (a 7x4 accumulator array spilled to the stack on every key). V is
        // already f32. The per-head w/FMA order is unchanged.
        auto pv_group = [&](auto heads, int qb) {
            constexpr int QN = decltype(heads)::value;
            __m512 acc[QN][4];
#pragma GCC unroll 4
            for (int j = 0; j < QN; ++j)
#pragma GCC unroll 4
                for (int c = 0; c < 4; ++c) acc[j][c] = _mm512_setzero_ps();
            for (int w = lo; w < hi; ++w) {
                const float* v_ptr = V + static_cast<size_t>(w) * k_size + kv * d;
                const __m512 v0 = _mm512_loadu_ps(v_ptr);
                const __m512 v1 = _mm512_loadu_ps(v_ptr + 16);
                const __m512 v2 = _mm512_loadu_ps(v_ptr + 32);
                const __m512 v3 = _mm512_loadu_ps(v_ptr + 48);
#pragma GCC unroll 4
                for (int j = 0; j < QN; ++j) {
                    const __m512 wt = _mm512_set1_ps(sc_rows[qb + j][w - lo]);
                    acc[j][0] = _mm512_fmadd_ps(wt, v0, acc[j][0]);
                    acc[j][1] = _mm512_fmadd_ps(wt, v1, acc[j][1]);
                    acc[j][2] = _mm512_fmadd_ps(wt, v2, acc[j][2]);
                    acc[j][3] = _mm512_fmadd_ps(wt, v3, acc[j][3]);
                }
            }
#pragma GCC unroll 4
            for (int j = 0; j < QN; ++j) {
                bf16_t* dst = scratch_.attn_out.data()
                    + static_cast<size_t>(s) * q_size + (kv * q_per_kv + qb + j) * d;
#pragma GCC unroll 4
                for (int c = 0; c < 4; ++c) {
                    auto b = _mm512_cvtneps_pbh(acc[j][c]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16 * c),
                                        reinterpret_cast<__m256i&>(b));
                }
            }
        };
        pv_group(std::integral_constant<int, 4>{}, 0);
        pv_group(std::integral_constant<int, 3>{}, 4);
    };
    auto window = [&](int s, int& lo, int& hi) {
        // Clamp the window to this token's own sequence (the window is
        // bidirectional: without the clamp a packed neighbour leaks in).
        // Keys outside it are skipped entirely: exp(-1e9 - max) is exactly
        // 0 in float, so they never contributed.
        const int seg_begin = unsafe_no_clamp ? 0 : tok_seg_begin_[s];
        const int seg_end = unsafe_no_clamp ? seq_len : tok_seg_end_[s];
        lo = std::max(s - left, seg_begin);
        hi = std::min(s + right + 1, seg_end);
    };
    t0 = now_ms();
    {
        // QK with keys across the vector lanes. K is transposed once per layer
        // into KT[kv][pair][key] (32-bit bf16 pairs), so one dpbf16 yields one
        // lane of the old per-key accumulator for 16 keys at once. Lanes are
        // then combined in exactly the order of _mm512_reduce_add_ps
        // (i+8, then j+4, then j+2, then j+1), so every score is bit-identical
        // to the per-key dot product -- without its horizontal reduction.
        const int ld = seq_len + 16;   // 16 zero keys: tail lanes stay finite
        uint32_t* KT = reinterpret_cast<uint32_t*>(scratch_.attn_kp.data());
        const uint32_t* K32 = reinterpret_cast<const uint32_t*>(K);
        constexpr int PAIRS = 32;      // d / 2
        parallel_rows(num_kv_heads * PAIRS, seq_len < 256 ? num_kv_heads * PAIRS : 1, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const int kv = r / PAIRS, l = r % PAIRS;
                uint32_t* dst = KT + static_cast<size_t>(r) * ld;
                for (int s = 0; s < seq_len; ++s) dst[s] = K32[static_cast<size_t>(s) * (k_size / 2) + kv * PAIRS + l];
                std::fill(dst + seq_len, dst + ld, 0u);
            }
        });
        parallel_rows(seq_len, 4, [&](int s0, int s1) {
            float scores[8][260 + 16];
            float* sc_rows[8];
            for (int qi = 0; qi < 8; ++qi) sc_rows[qi] = scores[qi];
            for (int s = s0; s < s1; ++s) {
                int lo, hi;
                window(s, lo, hi);
                for (int kv = 0; kv < num_kv_heads; ++kv) {
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(
                        Q + static_cast<size_t>(s) * q_size + kv * q_per_kv * d);
                    const uint32_t* kt = KT + static_cast<size_t>(kv) * PAIRS * ld;
                    // Heads in groups of 4+3 keep every partial sum in a
                    // register (7-wide arrays spilled to the stack).
                    auto qk_group = [&](auto heads, int qb) {
                        constexpr int QN = decltype(heads)::value;
                        for (int w = lo; w < hi; w += 16) {
                            auto lane = [&](int qi, int l, const __m512bh& k0, const __m512bh& k1) {
                                const uint32_t* q = q32 + (qb + qi) * PAIRS;
                                __m512 v = _mm512_dpbf16_ps(_mm512_setzero_ps(),
                                    (__m512bh)_mm512_set1_epi32(q[l]), k0);
                                return _mm512_dpbf16_ps(v, (__m512bh)_mm512_set1_epi32(q[l + 16]), k1);
                            };
                            // b_i = P_i + P_{i+8}
                            auto pair_sum = [&](int i, __m512* out) {
                                const __m512bh a0 = (__m512bh)_mm512_loadu_si512(kt + static_cast<size_t>(i) * ld + w);
                                const __m512bh a1 = (__m512bh)_mm512_loadu_si512(kt + static_cast<size_t>(i + 16) * ld + w);
                                const __m512bh b0 = (__m512bh)_mm512_loadu_si512(kt + static_cast<size_t>(i + 8) * ld + w);
                                const __m512bh b1 = (__m512bh)_mm512_loadu_si512(kt + static_cast<size_t>(i + 24) * ld + w);
#pragma GCC unroll 4
                                for (int qi = 0; qi < QN; ++qi)
                                    out[qi] = _mm512_add_ps(lane(qi, i + 8, b0, b1), lane(qi, i, a0, a1));
                            };
                            // c_j = b_j + b_{j+4}
                            auto quad_sum = [&](int j, __m512* out) {
                                __m512 bj[QN], bk[QN];
                                pair_sum(j, bj);
                                pair_sum(j + 4, bk);
#pragma GCC unroll 4
                                for (int qi = 0; qi < QN; ++qi) out[qi] = _mm512_add_ps(bk[qi], bj[qi]);
                            };
                            __m512 d0[QN], c1[QN], tmp[QN];
                            quad_sum(0, d0);
                            quad_sum(2, tmp);
#pragma GCC unroll 4
                            for (int qi = 0; qi < QN; ++qi) d0[qi] = _mm512_add_ps(d0[qi], tmp[qi]);
                            quad_sum(1, c1);
                            quad_sum(3, tmp);
#pragma GCC unroll 4
                            for (int qi = 0; qi < QN; ++qi) {
                                const __m512 d1 = _mm512_add_ps(c1[qi], tmp[qi]);
                                _mm512_storeu_ps(scores[qb + qi] + (w - lo), _mm512_add_ps(d0[qi], d1));
                            }
                        }
                    };
                    qk_group(std::integral_constant<int, 4>{}, 0);
                    qk_group(std::integral_constant<int, 3>{}, 4);
                    softmax_pv(s, kv, lo, hi, sc_rows);
                }
            }
        });
    }
    t1 = now_ms();
    if (g_timing_enabled) g_timing.attn_dot_softmax_wsum += t1 - t0;

    // 6) Output projection: [S,896] × [896,640] + bias
    t0 = now_ms();
    if (brgemm_moe_ready_)
        dense_forward(scratch_.attn_out.data(), brgemm_out_weight_[layer].data(), lw.attn_out_bias,
                      scratch_.proj_out.data(), seq_len, q_size, H, false);
    else
        g_out_matmul.execute(g_eng, g_strm,
            scratch_.attn_out.data(), lw.attn_out_weight, lw.attn_out_bias,
            scratch_.proj_out.data(), seq_len, q_size, H);
    t1 = now_ms();
    if (g_timing_enabled) g_timing.attn_out_matmul += t1 - t0;

    // 7) Residual
    t0 = now_ms();
    parallel_rows(seq_len, 32, [&](int s0, int s1) {
        bf16_t* h = scratch_.hidden.data() + static_cast<size_t>(s0) * H;
        const bf16_t* p = scratch_.proj_out.data() + static_cast<size_t>(s0) * H;
        const size_t n = static_cast<size_t>(s1 - s0) * H;
        for (size_t i = 0; i < n; ++i)
            h[i] = f32_to_bf16(bf16_to_f32(h[i]) + bf16_to_f32(p[i]));
    });
    t1 = now_ms();
    if (g_timing_enabled) g_timing.attn_residual += t1 - t0;
}

} // namespace pii
