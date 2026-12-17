// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace pii {
// BIOES-constrained Viterbi over raw logits (the per-token logZ is constant
// across paths, so raw logits give the same optimum as log-softmax). Usable
// without an engine: the weightless scheduler front decodes stitched chunked
// documents with it.
class BioesViterbi {
public:
    // False (and stays disabled) when the label space has no "O".
    bool build(const std::vector<std::string>& label_names, const float biases[6]);
    bool enabled() const { return L_ > 0; }
    int num_labels() const { return L_; }
    std::vector<int32_t> decode(const float* logits, int seq_len) const;

private:
    int L_ = 0;
    std::vector<float> start_, end_;
    // Legal predecessors of every label j, ascending i (CSR): the full L×L
    // matrix is >90% -inf, and ascending order keeps argmax tie-breaking
    // identical to the dense loop.
    std::vector<int> pred_off_, pred_idx_;
    std::vector<float> pred_tr_;
    // Labels with byte-identical predecessor lists share one maximization.
    // BIOES B/S columns all share a list; preserve predecessor order and each
    // score+bias operation so floating-point ties stay exactly as before.
    std::vector<int> pred_group_, group_label_;
    template <typename Back>
    std::vector<int32_t> decode_impl(const float* logits, int seq_len) const;
};

} // namespace pii
