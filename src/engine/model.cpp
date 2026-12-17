// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "runtime.h"
#include "pii/decode_probs.h"

namespace pii {
using namespace detail;
void PiiEngine::set_segments(const int32_t* seq_offsets, int num_seqs,
                             const int32_t* pos_bases) {
    const int total = seq_offsets[num_seqs];
    if (static_cast<int>(tok_seg_begin_.size()) < total) {
        tok_seg_begin_.resize(total);
        tok_seg_end_.resize(total);
        tok_pos_.resize(total);
    }
    for (int i = 0; i < num_seqs; ++i) {
        const int b = seq_offsets[i];
        const int e = seq_offsets[i + 1];
        // pos_bases[i] shifts the RoPE origin: chunked prefill computes a
        // slice of one long document as an independent segment, and its
        // tokens must keep their absolute document positions. nullptr (the
        // default) keeps the packed-batching behaviour of restarting at 0.
        const int base = pos_bases ? pos_bases[i] : 0;
        for (int s = b; s < e; ++s) {
            tok_seg_begin_[s] = b;
            tok_seg_end_[s] = e;
            tok_pos_[s] = s - b + base;
        }
    }
}

std::vector<float> PiiEngine::forward_packed(const int32_t* token_ids,
                                             const int32_t* seq_offsets,
                                             int num_seqs,
                                             const int32_t* pos_bases) {
    int H = cfg_.hidden_size;
    const int seq_len = seq_offsets[num_seqs];
    if (seq_len <= 0) return {};
    if (seq_len > max_seq_) {
        throw std::runtime_error("packed token count " + std::to_string(seq_len)
            + " exceeds max_seq " + std::to_string(max_seq_));
    }

    // Chunked prefill passes absolute document positions via pos_bases, so a
    // chunk near the end of a 150k-token document asks for positions far
    // beyond max_seq_. The RoPE tables grow lazily to cover the highest
    // addressable position; plain requests (pos_base 0) never trigger this.
    if (pos_bases) {
        for (int i = 0; i < num_seqs; ++i) {
            const int end_pos = pos_bases[i]
                + (seq_offsets[i + 1] - seq_offsets[i]);
            if (end_pos > rope_.built_seq) rope_.extend_to(end_pos, cfg_);
        }
    }

    set_segments(seq_offsets, num_seqs, pos_bases);

    // Keep oneDNN's OpenMP thread count fixed after primitives are created;
    // changing omp_set_num_threads() inside forward() degrades primitive
    // scheduling. Use separate engine processes for different thread counts.

    // 1) Embedding
    // The index is validated here rather than trusted: an out-of-range id reads
    // arbitrary memory and takes the whole process down. Callers should reject
    // bad input earlier, this is the last line of defence.
    for (int s = 0; s < seq_len; ++s) {
        const int32_t id = token_ids[s];
        if (id < 0 || id >= cfg_.vocab_size) {
            throw std::out_of_range("token id " + std::to_string(id)
                + " at position " + std::to_string(s)
                + " is outside the vocabulary [0, "
                + std::to_string(cfg_.vocab_size) + ")");
        }
        const bf16_t* emb = weights_.embedding + static_cast<size_t>(id) * H;
        std::memcpy(scratch_.hidden.data() + s * H, emb, H * sizeof(bf16_t));
    }

    // 2) Layers
    for (int layer = 0; layer < cfg_.num_layers; ++layer) {
        attention_forward(layer, seq_len);
        moe_forward(layer, seq_len);
    }
    if (g_timing_enabled) g_timing.count++;

    // 3) Final norm
    rmsnorm(scratch_.hidden.data(), weights_.final_norm_scale,
            scratch_.norm_out.data(), seq_len, H);

    // 4) Unembedding: [S,640] × [num_labels,640]^T → [S,num_labels]
    // oneDNN GEMM with f32 output; weights were reordered at load time.
    std::vector<float> logits(static_cast<size_t>(seq_len) * cfg_.num_labels);
    g_unembed_matmul.execute(g_eng, g_strm, scratch_.norm_out.data(),
                             g_unembed_packed.data(), weights_.unembedding_bias,
                             logits.data(), seq_len, cfg_.hidden_size,
                             cfg_.num_labels);
    return logits;
}

std::vector<float> PiiEngine::forward(const int32_t* token_ids, int seq_len) {
    const int32_t offsets[2] = {0, seq_len};
    return forward_packed(token_ids, offsets, 1);
}

std::vector<std::vector<int32_t>> PiiEngine::predict_packed(
        const int32_t* token_ids, const int32_t* seq_offsets, int num_seqs,
        const int32_t* pos_bases, std::vector<std::vector<float>>* boost_out,
        std::vector<std::vector<float>>* logits_out, const uint8_t* want_logits,
        const uint8_t* defer_decode) {
    auto logits = forward_packed(token_ids, seq_offsets, num_seqs, pos_bases);
    const int L = cfg_.num_labels;
    std::vector<std::vector<int32_t>> out(num_seqs);
    if (boost_out) boost_out->assign(num_seqs, {});
    if (logits_out) logits_out->assign(num_seqs, {});
    for (int i = 0; i < num_seqs; ++i) {
        const int b = seq_offsets[i];
        const int e = seq_offsets[i + 1];
        const bool send_logits = logits_out && want_logits && want_logits[i];
        const bool deferred = send_logits && defer_decode && defer_decode[i];
        if (send_logits) {
            (*logits_out)[i].assign(logits.begin() + static_cast<size_t>(b) * L,
                                    logits.begin() + static_cast<size_t>(e) * L);
        }
        if (boost_out && !boost_label_ids_.empty()) {
            // Two probabilities per class: 2c = max(P_B, P_S), 2c+1 = max(P_I, P_E).
            const int ncat = static_cast<int>(boost_label_ids_.size());
            const int stride = 2 * ncat;
            auto& probs = (*boost_out)[i];
            probs.resize(static_cast<size_t>(e - b) * stride);
            boost_probabilities(logits.data() + static_cast<size_t>(b) * L,
                                e - b, L, boost_label_ids_, probs.data());
        }
        // Constrained Viterbi replaces the argmax path wholesale when
        // enabled: BIOES legality comes from the transition matrix, and the
        // per-token logZ the reference implementation loses to log(softmax)
        // is constant across paths, so raw logits give the same optimum.
        if (!deferred && viterbi_.enabled() && e > b) {
            out[i] = viterbi_.decode(logits.data() + static_cast<size_t>(b) * L,
                                      e - b);
        } else {
            out[i].resize(e - b);
            if (!deferred) {
                for (int s = b; s < e; ++s) {
                    const float* row = logits.data() + static_cast<size_t>(s) * L;
                    out[i][s - b] = static_cast<int32_t>(std::max_element(row, row + L) - row);
                }
            }
        }
    }
    return out;
}
void PiiEngine::enable_viterbi(const std::vector<std::string>& label_names,
                               const float biases[6]) {
    if (static_cast<int>(label_names.size()) != cfg_.num_labels) return;
    viterbi_.build(label_names, biases);
}

void PiiEngine::set_boost_labels(
        const std::vector<std::array<int32_t, 4>>& classes) {
    boost_label_ids_ = classes;
}

std::vector<int32_t> PiiEngine::viterbi_decode(const float* logits,
                                               int seq_len) const {
    return viterbi_.decode(logits, seq_len);
}

std::vector<int32_t> PiiEngine::predict(const int32_t* token_ids, int seq_len) {
    auto logits = forward(token_ids, seq_len);
    std::vector<int32_t> labels(seq_len);
    for (int s = 0; s < seq_len; ++s) {
        const float* row = logits.data() + s * cfg_.num_labels;
        labels[s] = static_cast<int32_t>(std::max_element(row, row + cfg_.num_labels) - row);
    }
    return labels;
}

void PiiEngine::enable_timing(bool enable) { g_timing_enabled = enable; }
void PiiEngine::print_timing() { g_timing.print(); }
void PiiEngine::reset_timing() { g_timing.reset(); }

} // namespace pii
