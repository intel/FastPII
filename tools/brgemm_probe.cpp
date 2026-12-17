// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include <oneapi/dnnl/dnnl.h>
#include <oneapi/dnnl/dnnl_ukernel.h>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

static uint16_t f32_to_bf16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    uint32_t rounding = (bits & 0x00010000) ? 0x00007FFF : 0x00008000;
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

static float bf16_to_f32(uint16_t v) {
    uint32_t bits = static_cast<uint32_t>(v) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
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

int main(int argc, char** argv) {
    int M = argc > 1 ? std::atoi(argv[1]) : 4;
    int N = argc > 2 ? std::atoi(argv[2]) : 1280;
    int K = argc > 3 ? std::atoi(argv[3]) : 640;
    int iters = argc > 4 ? std::atoi(argv[4]) : 1000;

    dnnl_brgemm_t brg = nullptr;
    check(dnnl_brgemm_create(&brg, M, N, K, 1, K, N, N,
              dnnl_bf16, dnnl_bf16, dnnl_f32), "create");
    check(dnnl_brgemm_set_add_C(brg, 0), "set_add_C");
    check(dnnl_brgemm_finalize(brg), "finalize");

    dnnl_pack_type_t pack_type = dnnl_pack_type_undef;
    check(dnnl_brgemm_get_B_pack_type(&pack_type, dnnl_bf16, dnnl_bf16), "get_B_pack_type");
    std::cout << "pack_type=" << static_cast<int>(pack_type) << " (0 undef, 1 no_trans, 2 trans, 3 pack32)\n";

    dnnl_transform_t transform = nullptr;
    bool use_pack = pack_type == dnnl_pack_type_pack32;
    int in_pack_arg = argc > 5 ? std::atoi(argv[5]) : 1;
    int out_ld_arg = argc > 6 ? std::atoi(argv[6]) : 32;
    dnnl_pack_type_t in_pack = in_pack_arg == 2 ? dnnl_pack_type_trans : dnnl_pack_type_no_trans;
    if (use_pack) {
        auto st = dnnl_transform_create(&transform, K, N, in_pack,
                in_pack == dnnl_pack_type_trans ? K : N, out_ld_arg, dnnl_bf16, dnnl_bf16);
        if (st != dnnl_success) {
            std::cout << "transform_create(pack=" << in_pack_arg << ", out_ld=" << out_ld_arg << ") failed: " << st << "\n";
            use_pack = false;
        } else {
            check(dnnl_transform_generate(transform), "transform_generate");
        }
    }

    check(dnnl_brgemm_generate(brg), "generate");
    size_t scratch_size = 0;
    check(dnnl_brgemm_get_scratchpad_size(brg, &scratch_size), "scratch_size");
    std::cout << "scratch_size=" << scratch_size << "\n";

    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<uint16_t> A(static_cast<size_t>(M) * K);
    std::vector<uint16_t> B(static_cast<size_t>(K) * N);
    std::vector<uint16_t> Bpack(static_cast<size_t>(K) * ((N + 31) / 32) * 32 * 2);
    std::vector<float> C(static_cast<size_t>(M) * N);
    std::vector<uint8_t> scratch(scratch_size);
    for (auto& x : A) x = f32_to_bf16(dist(rng));
    for (auto& x : B) x = f32_to_bf16(dist(rng));
    if (use_pack) check(dnnl_transform_execute(transform, B.data(), Bpack.data()), "transform_execute");

    std::vector<float> Ref(static_cast<size_t>(M) * N);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k)
                acc += bf16_to_f32(A[m * K + k]) * bf16_to_f32(B[k * N + n]);
            Ref[m * N + n] = acc;
        }
    }

    std::vector<dnnl_dim_t> offsets = {0, 0};
    check(dnnl_brgemm_set_hw_context(brg), "set_hw_context");
    for (int i = 0; i < 10; ++i)
        check(dnnl_brgemm_execute(brg, A.data(), use_pack ? static_cast<void*>(Bpack.data()) : static_cast<void*>(B.data()), offsets.data(), C.data(), scratch.data()), "warmup_execute");
    double max_abs = 0.0;
    for (size_t i = 0; i < C.size(); ++i) max_abs = std::max(max_abs, static_cast<double>(std::abs(C[i] - Ref[i])));
    std::cout << "max_abs=" << max_abs << "\n";
    double t0 = now_ms();
    for (int i = 0; i < iters; ++i)
        check(dnnl_brgemm_execute(brg, A.data(), use_pack ? static_cast<void*>(Bpack.data()) : static_cast<void*>(B.data()), offsets.data(), C.data(), scratch.data()), "execute");
    double t1 = now_ms();
    check(dnnl_brgemm_release_hw_context(), "release_hw_context");
    std::cout << "M=" << M << " N=" << N << " K=" << K << " avg_ms=" << (t1 - t0) / iters << "\n";
    if (transform) dnnl_transform_destroy(transform);
    dnnl_brgemm_destroy(brg);
}
