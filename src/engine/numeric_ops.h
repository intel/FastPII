// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pii/safetensors.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace pii::detail {
// ─── BF16 ↔ F32 helpers ─────────────────────────────────────────

static inline float bf16_to_f32(bf16_t v) { return v.to_float(); }

// Round-to-nearest-even BF16 conversion matching _mm512_cvtneps_pbh for
// normal finite float inputs.
static inline bf16_t f32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    // Keep branch-free for vectorization in RoPE/residual loops; callers
    // assume finite inputs.
    bf16_t r;
    r.bits = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    return r;
}

// ─── AVX-512 fast exp approximation (Cephes-style, 6th order) ───
static inline __m512 avx512_exp_ps(__m512 x) {
    const __m512 log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2    = _mm512_set1_ps(0.6931471805599453f);
    const __m512 c1     = _mm512_set1_ps(0.5f);
    const __m512 c2     = _mm512_set1_ps(0.16666666f);
    const __m512 c3     = _mm512_set1_ps(0.04166666f);
    const __m512 c4     = _mm512_set1_ps(0.00833333f);
    const __m512 c5     = _mm512_set1_ps(0.00138889f);
    const __m512 one    = _mm512_set1_ps(1.0f);
    const __m512 hi     = _mm512_set1_ps(88.0f);
    const __m512 lo     = _mm512_set1_ps(-88.0f);

    x = _mm512_max_ps(x, lo);
    x = _mm512_min_ps(x, hi);

    __m512 fx = _mm512_mul_ps(x, log2e);
    __m512 fxr = _mm512_roundscale_ps(fx, _MM_FROUND_TO_NEAREST_INT);
    __m512i n = _mm512_cvtps_epi32(fxr);

    // r = x - n * ln2
    __m512 r = _mm512_fnmadd_ps(fxr, ln2, x);

    // Polynomial: 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120
    __m512 p = _mm512_fmadd_ps(c5, r, c4);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, c1);
    p = _mm512_fmadd_ps(p, r, one);
    p = _mm512_fmadd_ps(p, r, one);

    // 2^n via integer add to exponent
    __m512i pow2n = _mm512_slli_epi32(_mm512_add_epi32(n, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2n));
}

// e^x for 8 doubles: k = round(x*log2e), r = x - k*ln2 (two-constant split,
// exact for |k| < 2^20), e^r by a degree-9 Taylor polynomial (|r| <= 0.347,
// relative error < 2^-37).
static inline __m512d exp_pd8(__m512d x) {
    const __m512d k = _mm512_roundscale_pd(_mm512_mul_pd(x, _mm512_set1_pd(1.4426950408889634)),
                                           _MM_FROUND_TO_NEAREST_INT);
    __m512d r = _mm512_fnmadd_pd(k, _mm512_set1_pd(0.6931471803691238164901733398437500), x);
    r = _mm512_fnmadd_pd(k, _mm512_set1_pd(1.9082149292705877000e-10), r);
    __m512d p = _mm512_set1_pd(1.0 / 362880.0);
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 40320.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 5040.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 720.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
    return _mm512_scalef_pd(p, k);
}

// Lanes the double result cannot decide: within 1/256 float ULP of a rounding
// midpoint (libm's expf is itself only ~0.502 ULP before its final rounding),
// or below the normal float range.
static inline __mmask8 exp_undecided(__m512d y) {
    const __m512i bits = _mm512_castpd_si512(y);
    const __m512i low = _mm512_and_si512(bits, _mm512_set1_epi64(0x1FFFFFFF));   // below float precision
    const __m512i dist = _mm512_abs_epi64(_mm512_sub_epi64(low, _mm512_set1_epi64(0x10000000)));
    return _mm512_cmplt_epi64_mask(dist, _mm512_set1_epi64(1 << 21))
         | _mm512_cmplt_pd_mask(y, _mm512_set1_pd(1.1754943508222875e-38));
}

// 16 x std::exp(float) exact-rounding helper: evaluates in double precision
// and falls back to std::exp on midpoint-ambiguous or subnormal lanes.
static inline __m512 exp_ps_exact(__m512 x) {
    const __m512d lo = exp_pd8(_mm512_cvtps_pd(_mm512_castps512_ps256(x)));
    const __m512d hi = exp_pd8(_mm512_cvtps_pd(
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1))));
    __m512 y = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(lo)), _mm512_cvtpd_ps(hi), 1);
    const unsigned bad = exp_undecided(lo) | (static_cast<unsigned>(exp_undecided(hi)) << 8);
    if (__builtin_expect(bad != 0, 0)) {
        alignas(64) float xs[16], ys[16];
        _mm512_store_ps(xs, x);
        _mm512_store_ps(ys, y);
        for (unsigned m = bad; m; m &= m - 1) {
            const int i = __builtin_ctz(m);
            ys[i] = std::exp(xs[i]);
        }
        y = _mm512_load_ps(ys);
    }
    return y;
}


// ─── AVX-512 BF16 SwiGLU: processes f32 mlp1 output, writes bf16 ───
// swiglu(gv, uv) = silu(clamp(gv)) * (clamp_sym(uv) + 1)
// silu(x) = x / (1 + exp(-alpha * x))
inline void avx512_swiglu_f32_to_bf16(
    const float* __restrict__ mlp1_out, // [N, 2*I] in f32
    bf16_t* __restrict__ out,           // [N, I] in bf16
    int N, int I, float alpha, float limit)
{
    const __m512 valpha  = _mm512_set1_ps(-alpha);
    const __m512 vlimit  = _mm512_set1_ps(limit);
    const __m512 vnlimit = _mm512_set1_ps(-limit);
    const __m512 vone    = _mm512_set1_ps(1.0f);

    for (int i = 0; i < N; ++i) {
        const float* row = mlp1_out + i * 2 * I;
        bf16_t* orow = out + i * I;
        int j = 0;
        for (; j + 15 < I; j += 16) {
            __m512 gv = _mm512_loadu_ps(row + j);
            __m512 uv = _mm512_loadu_ps(row + I + j);

            // clamp gv to [-inf, limit], uv to [-limit, limit]
            gv = _mm512_min_ps(gv, vlimit);
            uv = _mm512_max_ps(_mm512_min_ps(uv, vlimit), vnlimit);

            // silu(gv) = gv / (1 + exp(-alpha * gv))
            __m512 neg_alpha_gv = _mm512_mul_ps(valpha, gv);
            __m512 exp_val = avx512_exp_ps(neg_alpha_gv);
            __m512 denom = _mm512_add_ps(vone, exp_val);
            __m512 silu = _mm512_div_ps(gv, denom);

            // result = silu * (uv + 1)
            __m512 result = _mm512_mul_ps(silu, _mm512_add_ps(uv, vone));

            // Convert f32 -> bf16
            auto bf16_vals = _mm512_cvtneps_pbh(result);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(orow + j),
                                reinterpret_cast<__m256i&>(bf16_vals));
        }
        // Scalar tail
        for (; j < I; ++j) {
            float gv = row[j];
            float uv = row[I + j];
            gv = std::min(gv, limit);
            uv = std::clamp(uv, -limit, limit);
            float silu = gv / (1.0f + std::exp(-alpha * gv));
            orow[j] = f32_to_bf16(silu * (uv + 1.0f));
        }
    }
}

inline void avx512_swiglu_f32_to_f32(
    const float* __restrict__ mlp1_out,
    float* __restrict__ out,
    int N, int I, float alpha, float limit)
{
    const __m512 valpha  = _mm512_set1_ps(-alpha);
    const __m512 vlimit  = _mm512_set1_ps(limit);
    const __m512 vnlimit = _mm512_set1_ps(-limit);
    const __m512 vone    = _mm512_set1_ps(1.0f);

    for (int i = 0; i < N; ++i) {
        const float* row = mlp1_out + i * 2 * I;
        float* orow = out + i * I;
        int j = 0;
        for (; j + 15 < I; j += 16) {
            __m512 gv = _mm512_loadu_ps(row + j);
            __m512 uv = _mm512_loadu_ps(row + I + j);
            gv = _mm512_min_ps(gv, vlimit);
            uv = _mm512_max_ps(_mm512_min_ps(uv, vlimit), vnlimit);
            __m512 neg_alpha_gv = _mm512_mul_ps(valpha, gv);
            __m512 exp_val = avx512_exp_ps(neg_alpha_gv);
            __m512 denom = _mm512_add_ps(vone, exp_val);
            __m512 silu = _mm512_div_ps(gv, denom);
            __m512 result = _mm512_mul_ps(silu, _mm512_add_ps(uv, vone));
            _mm512_storeu_ps(orow + j, result);
        }
        for (; j < I; ++j) {
            float gv = row[j];
            float uv = row[I + j];
            gv = std::min(gv, limit);
            uv = std::clamp(uv, -limit, limit);
            float silu = gv / (1.0f + std::exp(-alpha * gv));
            orow[j] = silu * (uv + 1.0f);
        }
    }
}

// ─── Small-M AVX-512 BF16 VNNI Matmul ────────────────────────────
// For M<=16, avoid oneDNN primitive overhead by using hand-written kernel.
// C[M,N] = A[M,K] × B[K,N] + bias[N]
// A is bf16 row-major [M,K], B is bf16 row-major [K,N], bias is bf16 [N]
// Output can be f32 or bf16.
// Uses _mm512_dpbf16_ps for BF16 VNNI dot product (2 bf16 pairs per cycle).
// K must be even (640 is fine).
static constexpr int SMALL_M_THRESHOLD = 16;

// bf16x16 -> f32x16 without _mm512_cvtpbh_ps: GCC 11.5 on CentOS 9 lacks
// that intrinsic even with -mavx512bf16. A bf16 is exactly the top half of
// an IEEE-754 f32, so zero-extend to u32 and shift into the exponent field.
static inline __m512 bf16x16_to_f32(__m256i b) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16));
}

// Process one M value; handles any N with 16-wide blocks + tail
static inline void small_matmul_row(
    const bf16_t* __restrict__ a_row,   // [K]
    const bf16_t* __restrict__ B,       // [K, N] row-major
    const bf16_t* __restrict__ bias,    // [N] or nullptr
    void* __restrict__ c_row,           // [N] output
    int K, int N, bool f32_output)
{
    // Process in 16-wide column blocks
    for (int n = 0; n < N; n += 16) {
        int block = std::min(16, N - n);
        __m512 acc = _mm512_setzero_ps();

        // Initialize with bias
        if (bias) {
            if (block == 16) {
                auto b16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + n));
                acc = bf16x16_to_f32(b16);
            } else {
                __mmask16 mask = (1u << block) - 1;
                auto b16 = _mm256_maskz_loadu_epi16(mask, bias + n);
                acc = bf16x16_to_f32(b16);
            }
        }

        // Accumulate: for each pair of K values, do dpbf16_ps
        // a_pair = [a[k], a[k+1]] broadcast to all 16 lanes
        // b_pair = [B[k,n..n+15], B[k+1,n..n+15]] interleaved
        for (int k = 0; k < K; k += 2) {
            // Broadcast a[k] and a[k+1] as a bf16 pair
            uint32_t a_pair;
            std::memcpy(&a_pair, a_row + k, 4);  // 2 consecutive bf16 values
            __m512i a_bcast = _mm512_set1_epi32(a_pair);

            // Load B[k, n..n+15] and B[k+1, n..n+15], interleave
            const bf16_t* b0 = B + k * N + n;
            const bf16_t* b1 = B + (k + 1) * N + n;

            __m256i b0_16, b1_16;
            if (block == 16) {
                b0_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0));
                b1_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1));
            } else {
                __mmask16 mask = (1u << block) - 1;
                b0_16 = _mm256_maskz_loadu_epi16(mask, b0);
                b1_16 = _mm256_maskz_loadu_epi16(mask, b1);
            }

            // Interleave: [b0[0],b1[0], b0[1],b1[1], ...]
            __m512i b_lo = _mm512_cvtepu16_epi32(b0_16);
            __m512i b_hi = _mm512_cvtepu16_epi32(b1_16);
            __m512i b_interleaved = _mm512_or_si512(b_lo, _mm512_slli_epi32(b_hi, 16));

            acc = _mm512_dpbf16_ps(acc, reinterpret_cast<__m512bh&>(a_bcast),
                                   reinterpret_cast<__m512bh&>(b_interleaved));
        }

        // Store result
        if (f32_output) {
            float* out = reinterpret_cast<float*>(c_row) + n;
            if (block == 16) {
                _mm512_storeu_ps(out, acc);
            } else {
                __mmask16 mask = (1u << block) - 1;
                _mm512_mask_storeu_ps(out, mask, acc);
            }
        } else {
            bf16_t* out = reinterpret_cast<bf16_t*>(c_row) + n;
            auto bf16_vals = _mm512_cvtneps_pbh(acc);
            if (block == 16) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),
                                   reinterpret_cast<__m256i&>(bf16_vals));
            } else {
                __mmask16 mask = (1u << block) - 1;
                _mm256_mask_storeu_epi16(out, mask,
                                        reinterpret_cast<__m256i&>(bf16_vals));
            }
        }
    }
}

inline void small_m_matmul(
    const bf16_t* __restrict__ A,       // [M, K]
    const bf16_t* __restrict__ B,       // [K, N]
    const bf16_t* __restrict__ bias,    // [N] or nullptr
    void* __restrict__ C,               // [M, N]
    int M, int K, int N, bool f32_output)
{
    int out_stride = f32_output ? N * sizeof(float) : N * sizeof(bf16_t);
    for (int m = 0; m < M; ++m) {
        small_matmul_row(
            A + m * K, B, bias,
            reinterpret_cast<char*>(C) + m * out_stride,
            K, N, f32_output);
    }
}

// ─── Fast BF16 Matmul with AVX-512 VNNI ─────────────────────────
// Core GEMV kernel: A[M,K] (bf16) × B[K,N] (bf16) + bias[N] (bf16)
// B is stored in [K,N] layout (NOT transposed).
// Template: f32_out=true → C is float*, f32_out=false → C is bf16_t*

template<bool f32_out>
inline void bf16_gemv_avx512(
    const bf16_t* A, const bf16_t* B, const bf16_t* bias,
    void* C, int M, int K, int N) {
    for (int m = 0; m < M; ++m) {
        const bf16_t* a_row = A + m * K;

        for (int n = 0; n + 16 <= N; n += 16) {
            __m512 acc = _mm512_setzero_ps();

            if (bias) {
                __m256i b16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    reinterpret_cast<const uint16_t*>(bias) + n));
                acc = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(b16), 16));
            }

            for (int k = 0; k < K; k += 2) {
                uint32_t a_pair;
                std::memcpy(&a_pair, reinterpret_cast<const uint16_t*>(a_row) + k, 4);
                __m512i a_bc = _mm512_set1_epi32(a_pair);

                __m256i b0_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    reinterpret_cast<const uint16_t*>(B) + k * N + n));
                __m256i b1_16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    reinterpret_cast<const uint16_t*>(B) + (k + 1) * N + n));

                __m512i b0_32 = _mm512_cvtepu16_epi32(b0_16);
                __m512i b1_32 = _mm512_cvtepu16_epi32(b1_16);
                __m512i b_packed = _mm512_or_si512(b0_32, _mm512_slli_epi32(b1_32, 16));

                acc = _mm512_dpbf16_ps(acc, (__m512bh)a_bc, (__m512bh)b_packed);
            }

            if constexpr (f32_out) {
                _mm512_storeu_ps(reinterpret_cast<float*>(C) + m * N + n, acc);
            } else {
                bf16_t* c_row = reinterpret_cast<bf16_t*>(C) + m * N;
                for (int j = 0; j < 16; ++j) {
                    float v = reinterpret_cast<float*>(&acc)[j];
                    reinterpret_cast<uint16_t*>(c_row)[n + j] = f32_to_bf16(v).bits;
                }
            }
        }

        // Remaining columns
        int n_rem = N - (N % 16);
        for (int n = n_rem; n < N; ++n) {
            float val = bias ? bf16_to_f32(bias[n]) : 0.0f;
            for (int k = 0; k < K; ++k)
                val += bf16_to_f32(a_row[k]) * bf16_to_f32(B[k * N + n]);
            if constexpr (f32_out) {
                reinterpret_cast<float*>(C)[m * N + n] = val;
            } else {
                reinterpret_cast<bf16_t*>(C)[m * N + n] = f32_to_bf16(val);
            }
        }
    }
}

// Legacy wrapper
inline void bf16_matmul_bias(
    const bf16_t* A, const bf16_t* B, const bf16_t* bias, bf16_t* C,
    int M, int K, int N) {
    bf16_gemv_avx512<false>(A, B, bias, C, M, K, N);
}

inline void add_bias_f32(float* out, const bf16_t* bias, int M, int N) {
    for (int m = 0; m < M; ++m) {
        float* row = out + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) row[n] += bf16_to_f32(bias[n]);
    }
}

} // namespace pii::detail
