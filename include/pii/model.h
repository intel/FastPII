// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <array>
#include <memory>
#include <dnnl.hpp>
#include "pii/safetensors.h"
#include "pii/viterbi.h"

namespace pii {

// ─── Model Config ────────────────────────────────────────────────
struct Config {
    int num_layers = 8;
    int hidden_size = 640;
    int intermediate_size = 640;  // == hidden_size for this model
    int vocab_size = 200064;
    int num_labels = 33;
    int num_attention_heads = 14;
    int num_kv_heads = 2;
    int head_dim = 64;
    int num_experts = 128;
    int experts_per_token = 4;
    int sliding_window = 257;  // 128 left + 1 self + 128 right
    int left_context = 128;
    int right_context = 128;
    float rope_theta = 150000.0f;
    float rope_scaling_factor = 32.0f;
    float rope_ntk_alpha = 1.0f;
    float rope_ntk_beta = 32.0f;
    int initial_context_length = 4096;
    float swiglu_limit = 7.0f;
    float swiglu_alpha = 1.702f;
    float rms_norm_eps = 1e-5f;
};

// ─── Weight Pointers (zero-copy from mmap) ───────────────────────
struct LayerWeights {
    // Attention
    const bf16_t* attn_norm_scale = nullptr;       // [640]
    const bf16_t* attn_qkv_weight = nullptr;       // [1152, 640]
    const bf16_t* attn_qkv_bias = nullptr;         // [1152]
    const bf16_t* attn_out_weight = nullptr;        // [640, 896]
    const bf16_t* attn_out_bias = nullptr;          // [640]
    const float*  attn_sinks = nullptr;            // [14] f32

    // MoE
    const bf16_t* mlp_norm_scale = nullptr;        // [640]
    const bf16_t* gate_weight = nullptr;            // [128, 640]
    const bf16_t* gate_bias = nullptr;              // [128]
    const bf16_t* mlp1_weight = nullptr;            // [128, 640, 1280]
    const bf16_t* mlp1_bias = nullptr;              // [128, 1280]
    const bf16_t* mlp2_weight = nullptr;            // [128, 640, 640]
    const bf16_t* mlp2_bias = nullptr;              // [128, 640]
};

struct ModelWeights {
    const bf16_t* embedding = nullptr;              // [200064, 640]
    const bf16_t* final_norm_scale = nullptr;       // [640]
    const bf16_t* unembedding_weight = nullptr;     // [num_labels, 640]
    const bf16_t* unembedding_bias = nullptr;       // [num_labels] or nullptr
    std::array<LayerWeights, 8> layers{};
};

// ─── oneDNN Primitive Cache ──────────────────────────────────────
// Pre-created primitives for each matmul shape. Created once, reused every inference.
struct DnnlPrimitives {
    dnnl::engine engine;
    dnnl::stream stream;

    // Per-layer attention primitives (same shape every layer)
    dnnl::matmul qkv_matmul;       // [S,640] × [640,1152] → [S,1152]
    dnnl::matmul attn_out_matmul;  // [S,896] × [896,640] → [S,640]
    dnnl::matmul gate_matmul;      // [S,640] × [640,128] → [S,128]

    // Expert MLP primitives (dynamic N, but oneDNN handles via memory desc)
    // We'll create these with max N and use sub-memory views
    dnnl::matmul expert_mlp1;      // [N,640] × [640,1280] → [N,1280]
    dnnl::matmul expert_mlp2;      // [N,640] × [640,640] → [N,640]
};

// ─── Scratch Buffers (reused and grown for new shapes) ─────
struct ScratchBuffers {
    // Per-layer intermediates. Everything the forward touches lives here and
    // is sized once at load: larger shapes can grow them before parallel work.
    std::vector<bf16_t> norm_out;         // [max_seq, 640]
    std::vector<bf16_t> qkv_out;          // [max_seq, 1152]
    std::vector<bf16_t> attn_q;           // [max_seq, 896]  RoPE'd + scaled
    std::vector<bf16_t> attn_k;           // [max_seq, 128]
    std::vector<float>  attn_v;           // [max_seq, 128] bf16 values widened to f32
    std::vector<bf16_t> attn_out;         // [max_seq, 896]
    std::vector<bf16_t> attn_kp;          // K transposed: [kv][32 pairs][max_seq+16] bf16 pairs
    std::vector<bf16_t> proj_out;         // [max_seq, 640]

    // MoE intermediates
    std::vector<float>  gate_out;         // [max_seq, 128] f32
    std::vector<int32_t> expert_indices;  // [max_seq, 4]
    std::vector<float>  expert_weights;   // [max_seq, 4]

    // Routing as flat per-expert lists (counting sort over the (token, k)
    // assignments): rows of expert e are [expert_offset[e], expert_offset[e+1]).
    std::vector<int32_t> expert_offset;   // [E+1]
    std::vector<int32_t> assign_slot;     // [max_seq*4]  slot = token*K + k
    std::vector<float>   assign_weight;   // [max_seq*4]
    std::vector<int32_t> active_experts;  // experts with >= 1 row, busiest first
    int num_active = 0;

    // Per-thread expert scratch (one per thread)
    struct ThreadScratch {
        std::vector<float> mlp1_out;       // [max_tokens_per_expert, 1280] f32 for fused swiglu
        std::vector<bf16_t> swiglu_out;   // [max_tokens_per_expert, 640]
        std::vector<bf16_t> mlp2_out;     // [max_tokens_per_expert, 640]
        std::vector<bf16_t> gather_buf;   // [max_tokens_per_expert, 640]
        std::vector<float> swiglu_out_f32; // [max_tokens_per_expert, 640] high-precision mode
        std::vector<float> mlp2_out_f32;   // [max_tokens_per_expert, 640]
    };
    std::vector<ThreadScratch> thread_scratch;
    int thread_scratch_capacity = 0;   // tokens-per-expert each slot can hold

    // Grow every thread slot to hold at least `tokens` rows. Must be called
    // from a serial section -- never from inside the expert parallel_for.
    void ensure_thread_capacity(int tokens, const Config& cfg);

    // Short-sequence BRGeMM path: one row per assignment, grouped by expert.
    std::vector<bf16_t> short_gather;     // [rows, 640]
    std::vector<bf16_t> short_swiglu;     // [rows, 640]

    // Expert outputs, one f32 row per (token, k) slot, already weighted.
    // Every slot has a single writer (no atomics), and the residual sums each
    // token's K slots in fixed order so the forward pass is deterministic.
    std::vector<float> moe_slots;         // [max_seq, 4, 640]

    // Hidden state
    std::vector<bf16_t> hidden;           // [max_seq, 640]

    void allocate(int max_seq, int num_threads, const Config& cfg);
};

// ─── RoPE Cache ──────────────────────────────────────────────────
// Built to max_seq at load time, but chunked prefill can bring document
// positions far beyond it (a 150k-token doc emits absolute positions up to
// 150k). extend_to() grows the cache in place, keeping everything already
// computed so repeated extension amortizes; it must be called from the serial
// section before the forward, never from inside a worker.
struct RoPECache {
    std::vector<float> cos_cache;  // [built_seq, head_dim/2]
    std::vector<float> sin_cache;  // [built_seq, head_dim/2]
    int built_seq = 0;

    void build(int max_seq, const Config& cfg);

    // Grow the tables so position `pos` is addressable. Idempotent; cheap
    // when nothing new is needed.
    void extend_to(int pos_needed, const Config& cfg);
};


class PiiEngine {
public:
    PiiEngine() = default;

    // Load model from safetensors checkpoint
    void load(const std::string& checkpoint_path, int num_threads = 16);

    // Run inference: input token_ids → output per-token label logits
    // token_ids: [seq_len], returns logits [seq_len × num_labels]
    std::vector<float> forward(const int32_t* token_ids, int seq_len);

    // Convenience: returns argmax label per token
    std::vector<int32_t> predict(const int32_t* token_ids, int seq_len);

    // ─── Packed batching ─────────────────────────────────────────
    // Run several independent sequences in ONE forward pass. Tokens are laid
    // out contiguously; seq_offsets has num_seqs+1 entries, so sequence i
    // occupies token_ids[seq_offsets[i] .. seq_offsets[i+1]).
    //
    // Each sequence is fully isolated: the sliding-window attention is clamped
    // to its own segment and RoPE positions restart at 0 per segment, but numerical
    // outputs can differ between packed batch compositions.
    //
    // Returns logits [total_tokens × num_labels].
    std::vector<float> forward_packed(const int32_t* token_ids,
                                      const int32_t* seq_offsets, int num_seqs,
                                      const int32_t* pos_bases = nullptr);

    // Packed labels (argmax or configured Viterbi); result[i] is sequence i.
    // When boost label classes are configured (set_boost_labels), boost_out
    // (if given) receives per sequence a flat vector of per-token softmax
    // probabilities, stride = 2 * number of boost classes. For token t and
    // boost class c: index 2c is max(P_B, P_S) — "an entity of this class
    // starts here", used by the dictionary / morphological-form boost; index
    // 2c+1 is max(P_I, P_E) — "an entity of this class is running through
    // here", used by the address right-extension.
    std::vector<std::vector<int32_t>> predict_packed(const int32_t* token_ids,
                                                     const int32_t* seq_offsets,
                                                     int num_seqs,
                                                     const int32_t* pos_bases = nullptr,
                                                     std::vector<std::vector<float>>* boost_out = nullptr,
                                                     std::vector<std::vector<float>>* logits_out = nullptr,
                                                     const uint8_t* want_logits = nullptr,
                                                     const uint8_t* defer_decode = nullptr);
    // logits_out/want_logits: for every sequence i with want_logits[i] != 0,
    // logits_out[i] receives its raw logits [len × num_labels]. Chunked
    // documents use them to run ONE Viterbi over the stitched document
    // instead of one per chunk (per-chunk paths disagree at the seams).
    // defer_decode[i] additionally skips local label decoding ONLY when that
    // sequence returns raw logits. Its labels are length-preserving zeros;
    // the caller must replace them with the stitched document's global path.
    // Merely requesting logits retains the usual decoded labels.

    // ─── BIOES-constrained Viterbi decoding (optional) ───────────
    // Replaces per-token argmax with a globally optimal path whose BIOES
    // legality is hard-guaranteed by the transition matrix (illegal
    // transitions are -inf, mirroring the reference ViterbiCRFDecoder).
    // Off unless configured; biases correspond to the six operating-point
    // calibration knobs and default to zero.
    void enable_viterbi(const std::vector<std::string>& label_names,
                        const float biases[6] = nullptr);
    bool viterbi_enabled() const { return viterbi_.enabled(); }

    // Boost classes: for class c, up to four label ids {B, S, I, E} whose
    // softmax probabilities are reported (see predict_packed). Empty disables.
    void set_boost_labels(const std::vector<std::array<int32_t, 4>>& classes);

    // Constrained Viterbi over one sequence's logits (requires enable_viterbi).
    std::vector<int32_t> viterbi_decode(const float* logits, int seq_len) const;

    // Largest packed token count this engine can accept. This bounds ONE
    // chunk (or one packed batch), NOT the document: chunked prefill splits
    // arbitrarily long documents into per-chunk segments under this limit.
    int max_tokens() const { return max_seq_; }

    // The highest document position a segment may carry. Chunked prefill
    // passes absolute positions via pos_bases, so the RoPE cache must cover
    // pos_base + seq_len; the engine grows it lazily. The practical bound is
    // the payload cap, not the cache: each position costs head_dim floats.
    int max_position() const { return rope_.built_seq; }

    // Valid token ids are [0, vocab_size).
    int vocab_size() const { return cfg_.vocab_size; }

    const Config& config() const { return cfg_; }

    // Timing control
    static void enable_timing(bool enable);
    static void print_timing();
    static void reset_timing();

private:
    Config cfg_;
    SafetensorsFile weights_file_;
    ModelWeights weights_;
    RoPECache rope_;
    ScratchBuffers scratch_;
    int num_threads_ = 16;
    int max_seq_ = 2048;

    // Per-token segment metadata, rebuilt at the start of every forward pass.
    // For an unpacked call these degenerate to begin=0, end=seq_len, pos=s,
    // which reproduces the original single-sequence behaviour exactly.
    std::vector<int32_t> tok_seg_begin_;  // [max_seq] inclusive segment start
    std::vector<int32_t> tok_seg_end_;    // [max_seq] exclusive segment end
    std::vector<int32_t> tok_pos_;        // [max_seq] position within segment

    std::array<std::vector<uint8_t>, 8> packed_mlp1_weight_;
    std::array<std::vector<uint8_t>, 8> packed_mlp2_weight_;
    size_t packed_mlp1_stride_ = 0;
    size_t packed_mlp2_stride_ = 0;

    std::array<std::vector<bf16_t>, 8> brgemm_mlp1_weight_;
    std::array<std::vector<bf16_t>, 8> brgemm_mlp2_weight_;
    bool brgemm_moe_ready_ = false;
    // QKV / output / router projections packed into BRGeMM column tiles and
    // dispatched on the shared TBB arena.
    std::array<std::vector<bf16_t>, 8> brgemm_qkv_weight_;
    std::array<std::vector<bf16_t>, 8> brgemm_out_weight_;
    std::array<std::vector<bf16_t>, 8> brgemm_gate_weight_;

    std::vector<bf16_t> fused_qkv_weight_buf_;
    std::vector<bf16_t> fused_qkv_bias_buf_;
    std::vector<float> sinks_f32_buf_;

    // BIOES Viterbi decode tables (disabled unless configured).
    BioesViterbi viterbi_;

    // Boost classes: {B,S} label id pairs per class.
    std::vector<std::array<int32_t, 4>> boost_label_ids_;

    // Layer forward functions
    void set_segments(const int32_t* seq_offsets, int num_seqs,
                      const int32_t* pos_bases = nullptr);
    void attention_forward(int layer, int seq_len);
    void moe_forward(int layer, int seq_len);
    void rmsnorm(const bf16_t* input, const bf16_t* scale, bf16_t* output,
                 int seq_len, int hidden_size);
    // Runs fn(begin, end) over [0, n) on the engine's TBB arena (serially
    // for small n). Every parallel section of the forward goes through the
    // same arena so --threads / PII_TBB_ARENA_THREADS bound all of it.
    template <typename F>
    void parallel_rows(int n, int grain, F&& fn);
    int arena_threads_ = 16;

    // MoE subfunctions
    void gate_and_route(int layer, int seq_len);
    void expert_parallel_forward(int layer, int seq_len);
    void brgemm_short_forward(int layer, int seq_len);
    void moe_residual(int seq_len);
    void pack_moe_weights();
    void pack_brgemm_moe_weights();
    void dense_forward(const bf16_t* x, const bf16_t* w, const bf16_t* bias, void* y,
                       int M, int K, int N, bool f32_out);
    void load_opf_weights();
    void load_hf_weights();
    void validate_tensors(bool is_hf) const;
};

} // namespace pii
