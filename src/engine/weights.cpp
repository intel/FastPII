// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include <sys/syscall.h>
#include <unistd.h>
#include "runtime.h"
#include <fstream>
#include <thread>
#include <nlohmann/json.hpp>

namespace pii {
using namespace detail;
void ScratchBuffers::allocate(int max_seq, int num_threads, const Config& cfg) {
    const int H = cfg.hidden_size;
    const int K = cfg.experts_per_token;
    const int q_size = cfg.num_attention_heads * cfg.head_dim;
    const int kv_size = cfg.num_kv_heads * cfg.head_dim;
    // +64 rows: the AMX kernel reads whole 32-row blocks past seq_len.
    norm_out.resize(static_cast<size_t>(max_seq + 64) * H);
    qkv_out.resize(static_cast<size_t>(max_seq) * (q_size + 2 * kv_size));
    attn_q.resize(static_cast<size_t>(max_seq) * q_size);
    attn_kp.resize(static_cast<size_t>(max_seq + 16) * kv_size);
    attn_k.resize(static_cast<size_t>(max_seq) * kv_size);
    attn_v.resize(static_cast<size_t>(max_seq) * kv_size);
    attn_out.resize(static_cast<size_t>(max_seq + 64) * q_size);
    proj_out.resize(static_cast<size_t>(max_seq) * H);
    gate_out.resize(static_cast<size_t>(max_seq) * cfg.num_experts);
    expert_indices.resize(static_cast<size_t>(max_seq) * K);
    expert_weights.resize(static_cast<size_t>(max_seq) * K);
    expert_offset.resize(cfg.num_experts + 1);
    assign_slot.resize(static_cast<size_t>(max_seq) * K);
    assign_weight.resize(static_cast<size_t>(max_seq) * K);
    active_experts.resize(cfg.num_experts);

    // Per-thread expert buffers serve only the non-BRGeMM expert paths and
    // are grown on first use (ensure_thread_capacity) to the actual routing
    // demand, so the BRGeMM path never pays ~14 KB per row per thread.
    thread_scratch.resize(num_threads);
    thread_scratch_capacity = 0;

    moe_slots.resize(static_cast<size_t>(max_seq) * K * H);

    hidden.resize(static_cast<size_t>(max_seq) * H);
}

void ScratchBuffers::ensure_thread_capacity(int tokens, const Config& cfg) {
    if (tokens <= thread_scratch_capacity) return;
    // Grow geometrically so a ramping workload does not reallocate every pass.
    int n = std::max(tokens, thread_scratch_capacity * 2);
    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    for (auto& ts : thread_scratch) {
        ts.mlp1_out.resize(static_cast<size_t>(n) * 2 * I);
        ts.swiglu_out.resize(static_cast<size_t>(n) * I);
        ts.mlp2_out.resize(static_cast<size_t>(n) * H);
        ts.gather_buf.resize(static_cast<size_t>(n) * H);
        ts.swiglu_out_f32.resize(static_cast<size_t>(n) * I);
        ts.mlp2_out_f32.resize(static_cast<size_t>(n) * H);
    }
    thread_scratch_capacity = n;
}

// ─── Model Loading ───────────────────────────────────────────────
void PiiEngine::load_opf_weights() {
    constexpr float LN2 = 0.6931471805599453f;
    sinks_f32_buf_.resize(static_cast<size_t>(cfg_.num_layers) * cfg_.num_attention_heads);

    weights_.embedding = weights_file_.tensor_ptr<bf16_t>("embedding.weight");
    weights_.final_norm_scale = weights_file_.tensor_ptr<bf16_t>("norm.scale");
    weights_.unembedding_weight = weights_file_.tensor_ptr<bf16_t>("unembedding.weight");
    weights_.unembedding_bias = nullptr;

    for (int i = 0; i < cfg_.num_layers; ++i) {
        auto p = "block." + std::to_string(i) + ".";
        auto& lw = weights_.layers[i];
        lw.attn_norm_scale = weights_file_.tensor_ptr<bf16_t>(p + "attn.norm.scale");
        lw.attn_qkv_weight = weights_file_.tensor_ptr<bf16_t>(p + "attn.qkv.weight");
        lw.attn_qkv_bias   = weights_file_.tensor_ptr<bf16_t>(p + "attn.qkv.bias");
        lw.attn_out_weight  = weights_file_.tensor_ptr<bf16_t>(p + "attn.out.weight");
        lw.attn_out_bias    = weights_file_.tensor_ptr<bf16_t>(p + "attn.out.bias");
        {
            const float* raw = weights_file_.tensor_ptr<float>(p + "attn.sinks");
            float* buf = sinks_f32_buf_.data() + static_cast<size_t>(i) * cfg_.num_attention_heads;
            for (int h = 0; h < cfg_.num_attention_heads; ++h)
                buf[h] = raw[h] * LN2;
            lw.attn_sinks = buf;
        }
        lw.mlp_norm_scale = weights_file_.tensor_ptr<bf16_t>(p + "mlp.norm.scale");
        lw.gate_weight    = weights_file_.tensor_ptr<bf16_t>(p + "mlp.gate.weight");
        lw.gate_bias      = weights_file_.tensor_ptr<bf16_t>(p + "mlp.gate.bias");
        lw.mlp1_weight    = weights_file_.tensor_ptr<bf16_t>(p + "mlp.swiglu.weight");
        lw.mlp1_bias      = weights_file_.tensor_ptr<bf16_t>(p + "mlp.swiglu.bias");
        lw.mlp2_weight    = weights_file_.tensor_ptr<bf16_t>(p + "mlp.out.weight");
        lw.mlp2_bias      = weights_file_.tensor_ptr<bf16_t>(p + "mlp.out.bias");
    }
}

void PiiEngine::load_hf_weights() {
    const int H = cfg_.hidden_size;
    const int q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    const int qkv_dim = q_dim + 2 * kv_dim;

    fused_qkv_weight_buf_.resize(static_cast<size_t>(cfg_.num_layers) * qkv_dim * H);
    fused_qkv_bias_buf_.resize(static_cast<size_t>(cfg_.num_layers) * qkv_dim);
    sinks_f32_buf_.resize(static_cast<size_t>(cfg_.num_layers) * cfg_.num_attention_heads);

    weights_.embedding = weights_file_.tensor_ptr<bf16_t>("model.embed_tokens.weight");
    weights_.final_norm_scale = weights_file_.tensor_ptr<bf16_t>("model.norm.weight");
    weights_.unembedding_weight = weights_file_.tensor_ptr<bf16_t>("score.weight");
    weights_.unembedding_bias = weights_file_.has_tensor("score.bias")
        ? weights_file_.tensor_ptr<bf16_t>("score.bias") : nullptr;

    for (int i = 0; i < cfg_.num_layers; ++i) {
        auto lp = "model.layers." + std::to_string(i) + ".";
        auto& lw = weights_.layers[i];

        lw.attn_norm_scale = weights_file_.tensor_ptr<bf16_t>(lp + "input_layernorm.weight");
        lw.mlp_norm_scale = weights_file_.tensor_ptr<bf16_t>(lp + "post_attention_layernorm.weight");

        const bf16_t* qw = weights_file_.tensor_ptr<bf16_t>(lp + "self_attn.q_proj.weight");
        const bf16_t* kw = weights_file_.tensor_ptr<bf16_t>(lp + "self_attn.k_proj.weight");
        const bf16_t* vw = weights_file_.tensor_ptr<bf16_t>(lp + "self_attn.v_proj.weight");
        bf16_t* fw = fused_qkv_weight_buf_.data() + static_cast<size_t>(i) * qkv_dim * H;
        std::memcpy(fw, qw, static_cast<size_t>(q_dim) * H * sizeof(bf16_t));
        std::memcpy(fw + static_cast<size_t>(q_dim) * H, kw, static_cast<size_t>(kv_dim) * H * sizeof(bf16_t));
        std::memcpy(fw + static_cast<size_t>(q_dim + kv_dim) * H, vw, static_cast<size_t>(kv_dim) * H * sizeof(bf16_t));
        lw.attn_qkv_weight = fw;

        const bf16_t* qb = weights_file_.tensor_ptr<bf16_t>(lp + "self_attn.q_proj.bias");
        const bf16_t* kb = weights_file_.tensor_ptr<bf16_t>(lp + "self_attn.k_proj.bias");
        const bf16_t* vb = weights_file_.tensor_ptr<bf16_t>(lp + "self_attn.v_proj.bias");
        bf16_t* fb = fused_qkv_bias_buf_.data() + static_cast<size_t>(i) * qkv_dim;
        std::memcpy(fb, qb, static_cast<size_t>(q_dim) * sizeof(bf16_t));
        std::memcpy(fb + q_dim, kb, static_cast<size_t>(kv_dim) * sizeof(bf16_t));
        std::memcpy(fb + q_dim + kv_dim, vb, static_cast<size_t>(kv_dim) * sizeof(bf16_t));
        lw.attn_qkv_bias = fb;

        lw.attn_out_weight = weights_file_.tensor_ptr<bf16_t>(lp + "self_attn.o_proj.weight");
        lw.attn_out_bias = weights_file_.tensor_ptr<bf16_t>(lp + "self_attn.o_proj.bias");
        {
            float* sinks_f32 = sinks_f32_buf_.data() + static_cast<size_t>(i) * cfg_.num_attention_heads;
            const auto& sink_info = weights_file_.tensor_info(lp + "self_attn.sinks");
            if (sink_info.dtype == DType::F32) {
                const float* sinks_raw = weights_file_.tensor_ptr<float>(lp + "self_attn.sinks");
                // Some HF exports keep the native OPF sinks, which live in
                // log2 space; others export natural-space floats. Diagnostic
                // switch only: PII_SINK_LOG2=1 rescales by ln(2).
                static const bool sink_log2 = env_enabled("PII_SINK_LOG2");
                const float scale = sink_log2 ? 0.6931471805599453f : 1.0f;
                for (int h = 0; h < cfg_.num_attention_heads; ++h)
                    sinks_f32[h] = sinks_raw[h] * scale;
            } else {
                const bf16_t* sinks_bf16 = weights_file_.tensor_ptr<bf16_t>(lp + "self_attn.sinks");
                for (int h = 0; h < cfg_.num_attention_heads; ++h)
                    sinks_f32[h] = bf16_to_f32(sinks_bf16[h]);
            }
            lw.attn_sinks = sinks_f32;
        }

        lw.gate_weight = weights_file_.tensor_ptr<bf16_t>(lp + "mlp.router.weight");
        lw.gate_bias = weights_file_.tensor_ptr<bf16_t>(lp + "mlp.router.bias");
        lw.mlp1_weight = weights_file_.tensor_ptr<bf16_t>(lp + "mlp.experts.gate_up_proj");
        lw.mlp1_bias = weights_file_.tensor_ptr<bf16_t>(lp + "mlp.experts.gate_up_proj_bias");
        lw.mlp2_weight = weights_file_.tensor_ptr<bf16_t>(lp + "mlp.experts.down_proj");
        lw.mlp2_bias = weights_file_.tensor_ptr<bf16_t>(lp + "mlp.experts.down_proj_bias");
    }
}

// Every tensor the forward reads must exist with the dtype and element count
// the kernels assume, and there must be no extra layers. Element counts (not
// exact shapes) are compared so the check is layout-agnostic across the HF and
// OPF exports.
void PiiEngine::validate_tensors(bool is_hf) const {
    const size_t H = cfg_.hidden_size, I = cfg_.intermediate_size;
    const size_t E = cfg_.num_experts, V = cfg_.vocab_size;
    const size_t NQ = static_cast<size_t>(cfg_.num_attention_heads) * cfg_.head_dim;
    const size_t NKV = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t NH = cfg_.num_attention_heads;
    const size_t L = cfg_.num_labels;

    auto expect = [&](const std::string& name, size_t numel, bool f32_ok = false,
                      bool bf16_ok = true) {
        if (!weights_file_.has_tensor(name))
            throw std::runtime_error("checkpoint is missing tensor " + name);
        const auto& info = weights_file_.tensor_info(name);
        const bool dtype_ok = (bf16_ok && info.dtype == DType::BF16)
                           || (f32_ok && info.dtype == DType::F32);
        if (!dtype_ok)
            throw std::runtime_error("tensor " + name + " has an unsupported dtype");
        size_t n = 1;
        for (int64_t d : info.shape) n *= static_cast<size_t>(d);
        if (n != numel)
            throw std::runtime_error("tensor " + name + " has " + std::to_string(n)
                                     + " elements, expected " + std::to_string(numel)
                                     + " (unsupported architecture)");
    };

    if (is_hf) {
        expect("model.embed_tokens.weight", V * H);
        expect("model.norm.weight", H);
        expect("score.weight", L * H);
        if (weights_file_.has_tensor("score.bias")) expect("score.bias", L);
        for (int i = 0; i < cfg_.num_layers; ++i) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            expect(p + "input_layernorm.weight", H);
            expect(p + "post_attention_layernorm.weight", H);
            expect(p + "self_attn.q_proj.weight", NQ * H);
            expect(p + "self_attn.k_proj.weight", NKV * H);
            expect(p + "self_attn.v_proj.weight", NKV * H);
            expect(p + "self_attn.q_proj.bias", NQ);
            expect(p + "self_attn.k_proj.bias", NKV);
            expect(p + "self_attn.v_proj.bias", NKV);
            expect(p + "self_attn.o_proj.weight", H * NQ);
            expect(p + "self_attn.o_proj.bias", H);
            expect(p + "self_attn.sinks", NH, /*f32_ok=*/true);
            expect(p + "mlp.router.weight", E * H);
            expect(p + "mlp.router.bias", E);
            expect(p + "mlp.experts.gate_up_proj", E * H * 2 * I);
            expect(p + "mlp.experts.gate_up_proj_bias", E * 2 * I);
            expect(p + "mlp.experts.down_proj", E * I * H);
            expect(p + "mlp.experts.down_proj_bias", E * H);
        }
        if (weights_file_.has_tensor("model.layers." + std::to_string(cfg_.num_layers)
                                     + ".input_layernorm.weight"))
            throw std::runtime_error("checkpoint has more than "
                                     + std::to_string(cfg_.num_layers)
                                     + " layers (unsupported architecture)");
    } else {
        expect("embedding.weight", V * H);
        expect("norm.scale", H);
        expect("unembedding.weight", L * H);
        for (int i = 0; i < cfg_.num_layers; ++i) {
            const std::string p = "block." + std::to_string(i) + ".";
            expect(p + "attn.norm.scale", H);
            expect(p + "attn.qkv.weight", (NQ + 2 * NKV) * H);
            expect(p + "attn.qkv.bias", NQ + 2 * NKV);
            expect(p + "attn.out.weight", H * NQ);
            expect(p + "attn.out.bias", H);
            expect(p + "attn.sinks", NH, /*f32_ok=*/true, /*bf16_ok=*/false);
            expect(p + "mlp.norm.scale", H);
            expect(p + "mlp.gate.weight", E * H);
            expect(p + "mlp.gate.bias", E);
            expect(p + "mlp.swiglu.weight", E * H * 2 * I);
            expect(p + "mlp.swiglu.bias", E * 2 * I);
            expect(p + "mlp.out.weight", E * I * H);
            expect(p + "mlp.out.bias", E * H);
        }
        if (weights_file_.has_tensor("block." + std::to_string(cfg_.num_layers)
                                     + ".attn.norm.scale"))
            throw std::runtime_error("checkpoint has more than "
                                     + std::to_string(cfg_.num_layers)
                                     + " layers (unsupported architecture)");
    }
}

void PiiEngine::load(const std::string& checkpoint_path, int num_threads) {
    num_threads_ = num_threads;
    // Packed batching can push the token count well past a single sequence, so
    // the scratch ceiling is configurable. Every buffer below scales with it.
    max_seq_ = std::clamp(env_int_or("PII_MAX_SEQ", max_seq_), 512,
                          BrgemmMoeCache::MAX_M);
    init_primitives();

    std::string cfg_path = checkpoint_path;
    if (!cfg_path.empty() && cfg_path.back() != '/') cfg_path += '/';
    // The kernels below are specialized for one fixed architecture (stack
    // arrays sized for a 257-wide window and top-4 routing, oneDNN primitives
    // created for 640/896/1152/1280). Reject incompatible config.json
    // geometry and tensor metadata before loading.
    int cfg_num_labels = -1;
    {
        std::ifstream cf(cfg_path + "config.json");
        if (cf.is_open()) {
            nlohmann::json cj;
            try {
                cj = nlohmann::json::parse(cf);
            } catch (const std::exception& e) {
                throw std::runtime_error("config.json is not valid JSON: "
                                         + std::string(e.what()));
            }
            if (cj.contains("num_labels") && cj["num_labels"].is_number_integer())
                cfg_num_labels = cj["num_labels"].get<int>();
            const std::pair<const char*, int> supported[] = {
                {"num_hidden_layers", cfg_.num_layers},
                {"hidden_size", cfg_.hidden_size},
                {"intermediate_size", cfg_.intermediate_size},
                {"num_attention_heads", cfg_.num_attention_heads},
                {"num_key_value_heads", cfg_.num_kv_heads},
                {"head_dim", cfg_.head_dim},
                {"num_local_experts", cfg_.num_experts},
                {"num_experts_per_tok", cfg_.experts_per_token},
                {"sliding_window", cfg_.left_context},
                {"vocab_size", cfg_.vocab_size},
            };
            for (const auto& [key, want] : supported) {
                if (!cj.contains(key) || !cj[key].is_number_integer()) continue;
                const int got = cj[key].get<int>();
                if (got != want)
                    throw std::runtime_error(
                        std::string("unsupported architecture: config.json ") + key
                        + "=" + std::to_string(got) + ", this engine is built for "
                        + std::to_string(want));
            }
        }
    }

    std::string model_path = cfg_path + "model.safetensors";
    weights_file_.open(model_path);

    bool is_hf = weights_file_.has_tensor("model.embed_tokens.weight");
    // The classification head is authoritative for the label space. Some HF
    // exports (fine-tunes wider than the 33-label base, e.g. a task-specific
    // model) ship an id2label / score head with more classes but omit
    // `num_labels` from config.json; without this the unembedding GEMM would
    // be built for 33 while score.weight has more rows.
    {
        const std::string head = is_hf ? "score.weight" : "unembedding.weight";
        if (weights_file_.has_tensor(head)) {
            const auto& info = weights_file_.tensor_info(head);
            if (info.shape.size() != 2 || info.shape[0] <= 0
                || info.shape[1] != cfg_.hidden_size)
                throw std::runtime_error(std::string("classification head ") + head
                                         + " must be [num_labels, "
                                         + std::to_string(cfg_.hidden_size) + "]");
            cfg_.num_labels = static_cast<int>(info.shape[0]);
        }
        if (cfg_num_labels > 0 && cfg_num_labels != cfg_.num_labels)
            throw std::runtime_error("config.json num_labels="
                                     + std::to_string(cfg_num_labels)
                                     + " but the classification head has "
                                     + std::to_string(cfg_.num_labels) + " rows");
    }
    validate_tensors(is_hf);
    std::cerr << "Loading " << (is_hf ? "HuggingFace" : "OPF native") << " format, "
              << cfg_.num_labels << " labels" << std::endl;

    if (is_hf) load_hf_weights();
    else load_opf_weights();

    // Build the unembedding GEMM for this checkpoint. W is stored [C,H]
    // row-major, which is exactly a transposed B for oneDNN (tag ba), the same
    // layout the QKV projection uses.
    const bool unembed_bias = weights_.unembedding_bias != nullptr;
    if (g_unembed_labels != cfg_.num_labels || g_unembed_has_bias != unembed_bias) {
        g_unembed_matmul.create(g_eng, cfg_.hidden_size, cfg_.num_labels,
                                unembed_bias, /*f32_out=*/true,
                                /*trans_b=*/true);
        g_unembed_packed.resize(g_unembed_matmul.packed_weights_size());
        g_unembed_matmul.reorder_weights(g_eng, g_strm,
                                         weights_.unembedding_weight,
                                         g_unembed_packed.data());
        g_unembed_labels = cfg_.num_labels;
        g_unembed_has_bias = unembed_bias;
    }

    const int hw_threads = static_cast<int>(std::thread::hardware_concurrency());
    const int max_arena_threads = std::max({1, num_threads_, hw_threads});
    arena_threads_ = std::clamp(env_int_or("PII_TBB_ARENA_THREADS", num_threads_),
                                1, max_arena_threads);
    if (env_enabled("PII_MOE_BRGEMM")) {
        pack_brgemm_moe_weights();
        // Every MoE path now runs on the BRGeMM copy (short sequences via
        // brgemm_short_forward), so neither the oneDNN-packed copy (2.5 GB)
        // nor the raw mmapped expert pages (another 2.5 GB of RSS once
        // touched by packing) are needed any more.
        for (int layer = 0; layer < cfg_.num_layers; ++layer) {
            const auto& lw = weights_.layers[layer];
            const size_t E = cfg_.num_experts, H = cfg_.hidden_size,
                         I = cfg_.intermediate_size;
            weights_file_.release(lw.mlp1_weight, E * H * 2 * I * sizeof(bf16_t));
            weights_file_.release(lw.mlp2_weight, E * I * H * sizeof(bf16_t));
        }
        // Warm up BRGeMM kernels for common per-expert row counts at load time
        // so initial requests avoid JIT latency; larger counts compile lazily.
        const int warm = std::clamp(env_int_or("PII_BRGEMM_WARMUP", 256), 1, max_seq_);
        for (int m = 1; m <= warm; ++m)
            g_brgemm_moe.ensure_shape(cfg_.hidden_size, cfg_.intermediate_size, m);
    } else {
        pack_moe_weights();
    }

    rope_.build(max_seq_, cfg_);
    // Thread scratch must cover every TBB worker that can run an expert.
    // PII_TBB_ARENA_THREADS may exceed num_threads_, and the expert loops index
    // scratch by the arena thread index -- undersizing here aliases two workers
    // onto one scratch slot and silently corrupts results.
    const int scratch_threads = std::max(num_threads_, arena_threads_);
    scratch_.allocate(max_seq_, scratch_threads, cfg_);
}

void PiiEngine::pack_moe_weights() {
    const int E = cfg_.num_experts;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    packed_mlp1_stride_ = g_mlp1_packed_matmul.packed_weights_size();
    packed_mlp2_stride_ = g_mlp2_packed_matmul.packed_weights_size();

    for (int layer = 0; layer < cfg_.num_layers; ++layer) {
        packed_mlp1_weight_[layer].resize(static_cast<size_t>(E) * packed_mlp1_stride_);
        packed_mlp2_weight_[layer].resize(static_cast<size_t>(E) * packed_mlp2_stride_);
        const auto& lw = weights_.layers[layer];
        for (int e = 0; e < E; ++e) {
            const bf16_t* w1 = lw.mlp1_weight + static_cast<size_t>(e) * H * (2 * I);
            const bf16_t* w2 = lw.mlp2_weight + static_cast<size_t>(e) * I * H;
            void* dst1 = packed_mlp1_weight_[layer].data() + static_cast<size_t>(e) * packed_mlp1_stride_;
            void* dst2 = packed_mlp2_weight_[layer].data() + static_cast<size_t>(e) * packed_mlp2_stride_;
            g_mlp1_packed_matmul.reorder_weights(g_eng, g_strm, w1, dst1);
            g_mlp2_packed_matmul.reorder_weights(g_eng, g_strm, w2, dst2);
        }
    }
}

void PiiEngine::pack_brgemm_moe_weights() {
    const int E = cfg_.num_experts;
    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int NT = BrgemmMoeCache::TILE_N;

    g_brgemm_moe.ensure_shape(H, I, 1);
#ifdef __AMX_BF16__
    // The own AMX kernel needs the shapes it is written for and the tile
    // permission (normally already granted to oneDNN; requested again here).
    g_amx_kernel = !amx_disabled_by_env() && NT == 32 && H % 32 == 0 && I % 32 == 0
        && cfg_.num_attention_heads * cfg_.head_dim % 32 == 0
        && syscall(SYS_arch_prctl, 0x1023 /* ARCH_REQ_XCOMP_PERM */, 18 /* XTILEDATA */) == 0;
#endif
    auto pack = [&](const BrgemmTile& kern, const bf16_t* tile, bf16_t* dst, int K) {
        if (g_amx_kernel) amx_pack_tile(tile, dst, K);
        else kern.pack_B(tile, dst);
    };

    for (int layer = 0; layer < cfg_.num_layers; ++layer) {
        brgemm_mlp1_weight_[layer].resize(static_cast<size_t>(E) * (2 * I / NT) * H * NT);
        brgemm_mlp2_weight_[layer].resize(static_cast<size_t>(E) * (H / NT) * I * NT);
        const auto& lw = weights_.layers[layer];

        for (int e = 0; e < E; ++e) {
            const bf16_t* w1 = lw.mlp1_weight + static_cast<size_t>(e) * H * (2 * I);
            for (int n0 = 0; n0 < 2 * I; n0 += NT) {
                std::vector<bf16_t> tile(static_cast<size_t>(H) * NT);
                for (int k = 0; k < H; ++k) {
                    std::memcpy(tile.data() + static_cast<size_t>(k) * NT,
                                w1 + static_cast<size_t>(k) * (2 * I) + n0,
                                NT * sizeof(bf16_t));
                }
                bf16_t* dst = brgemm_mlp1_weight_[layer].data()
                    + ((static_cast<size_t>(e) * (2 * I / NT) + n0 / NT) * H * NT);
                pack(g_brgemm_moe.mlp1_at(1), tile.data(), dst, H);
            }

            const bf16_t* w2 = lw.mlp2_weight + static_cast<size_t>(e) * I * H;
            for (int n0 = 0; n0 < H; n0 += NT) {
                std::vector<bf16_t> tile(static_cast<size_t>(I) * NT);
                for (int k = 0; k < I; ++k) {
                    std::memcpy(tile.data() + static_cast<size_t>(k) * NT,
                                w2 + static_cast<size_t>(k) * H + n0,
                                NT * sizeof(bf16_t));
                }
                bf16_t* dst = brgemm_mlp2_weight_[layer].data()
                    + ((static_cast<size_t>(e) * (H / NT) + n0 / NT) * I * NT);
                pack(g_brgemm_moe.mlp2_at(1), tile.data(), dst, I);
            }
        }
    }

    // Dense projections: W is stored [N, K]; each DENSE_NT-column tile is
    // laid out [K, DENSE_NT] and packed for the kernel.
    auto pack_dense = [&](const bf16_t* w, int K, int N, std::vector<bf16_t>& dst) {
        const auto& kern = dense_kernel(1, K);
        dst.resize(static_cast<size_t>(N) * K);
        std::vector<bf16_t> tile(static_cast<size_t>(K) * DENSE_NT);
        for (int n0 = 0; n0 < N; n0 += DENSE_NT) {
            for (int k = 0; k < K; ++k)
                for (int n = 0; n < DENSE_NT; ++n)
                    tile[static_cast<size_t>(k) * DENSE_NT + n] = w[static_cast<size_t>(n0 + n) * K + k];
            pack(kern, tile.data(), dst.data() + static_cast<size_t>(n0) * K, K);
        }
    };
    const int q_size = cfg_.num_attention_heads * cfg_.head_dim;
    const int qkv_size = q_size + 2 * cfg_.num_kv_heads * cfg_.head_dim;
    for (int layer = 0; layer < cfg_.num_layers; ++layer) {
        const auto& lw = weights_.layers[layer];
        pack_dense(lw.attn_qkv_weight, H, qkv_size, brgemm_qkv_weight_[layer]);
        pack_dense(lw.attn_out_weight, q_size, H, brgemm_out_weight_[layer]);
        pack_dense(lw.gate_weight, H, E, brgemm_gate_weight_[layer]);
    }

    brgemm_moe_ready_ = true;
}

// ─── Timing instrumentation ─────────────────────────────────────

} // namespace pii
