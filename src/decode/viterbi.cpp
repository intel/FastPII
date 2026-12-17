// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// BIOES-constrained Viterbi decoder.
//
// Independent C++ implementation using compressed (CSR) predecessor tables and
// per-label bias grouping, compatible with the BIOES label space and
// six-transition bias parameters of Open Privacy Filter checkpoints.
#include "pii/viterbi.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace pii {
bool BioesViterbi::build(const std::vector<std::string>& label_names,
                         const float biases[6]) {
    static constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
    const int L = static_cast<int>(label_names.size());
    const float* b = biases;
    static const float kZero[6] = {0, 0, 0, 0, 0, 0};
    if (!b) b = kZero;

    int background = -1;
    std::vector<char> tag(L, 0);        // 0=O, B, I, E, S
    std::vector<int> span_of(L, 0);     // 0 = background
    std::unordered_map<std::string, int> span_ids;
    for (int i = 0; i < L; ++i) {
        const std::string& name = label_names[i];
        if (name == "O" || name.size() < 3) { background = i; continue; }
        tag[i] = name[0];
        span_of[i] = span_ids.emplace(name.substr(2),
                                      static_cast<int>(span_ids.size()) + 1)
                          .first->second;
    }
    if (background < 0) return false;  // not a BIOES label space; keep argmax

    auto valid = [&](char pt, int ps, char nt, int ns, int ni) {
        bool next_bg = ns == 0 || ni == background;
        bool prev_none = ps == 0 || pt == 0;
        if (prev_none) return next_bg || nt == 'B' || nt == 'S';
        if (pt == 'E' || pt == 'S') return next_bg || nt == 'B' || nt == 'S';
        if (pt == 'B' || pt == 'I') return ps == ns && (nt == 'I' || nt == 'E');
        return false;
    };
    auto bias = [&](char pt, int ps, char nt, int ns, int pi, int ni) {
        bool prev_bg = ps == 0 || pi == background;
        bool next_bg = ns == 0 || ni == background;
        if (prev_bg) {
            if (next_bg) return b[0];                          // background_stay
            if (nt == 'B' || nt == 'S') return b[1];           // background_to_start
            return 0.f;
        }
        if (pt == 'B' || pt == 'I') {
            if (nt == 'I' && ps == ns) return b[2];            // inside_to_continue
            if (nt == 'E' && ps == ns) return b[3];            // inside_to_end
            return 0.f;
        }
        if (pt == 'E' || pt == 'S') {
            if (next_bg) return b[4];                          // end_to_background
            if (nt == 'B' || nt == 'S') return b[5];           // end_to_start
            return 0.f;
        }
        return 0.f;
    };

    start_.assign(L, NEG_INF);
    end_.assign(L, NEG_INF);
    pred_off_.assign(1, 0);
    pred_idx_.clear();
    pred_tr_.clear();
    for (int i = 0; i < L; ++i) {
        if (tag[i] == 'B' || tag[i] == 'S' || i == background) start_[i] = 0.f;
        if (tag[i] == 'E' || tag[i] == 'S' || i == background) end_[i] = 0.f;
    }
    for (int j = 0; j < L; ++j) {
        for (int i = 0; i < L; ++i) {
            if (valid(tag[i], span_of[i], tag[j], span_of[j], j)) {
                pred_idx_.push_back(i);
                pred_tr_.push_back(bias(tag[i], span_of[i], tag[j], span_of[j], i, j));
            }
        }
        pred_off_.push_back(static_cast<int>(pred_idx_.size()));
    }
    pred_group_.resize(L);
    group_label_.clear();
    for (int j = 0; j < L; ++j) {
        const int n = pred_off_[j + 1] - pred_off_[j];
        int g = 0;
        for (; g < static_cast<int>(group_label_.size()); ++g) {
            const int other = group_label_[g];
            if (n != pred_off_[other + 1] - pred_off_[other]) continue;
            if (n == 0 || (std::equal(pred_idx_.begin() + pred_off_[j],
                                     pred_idx_.begin() + pred_off_[j + 1],
                                     pred_idx_.begin() + pred_off_[other])
                          && std::memcmp(pred_tr_.data() + pred_off_[j],
                                         pred_tr_.data() + pred_off_[other],
                                         static_cast<size_t>(n) * sizeof(float)) == 0))
                break;
        }
        if (g == static_cast<int>(group_label_.size())) group_label_.push_back(j);
        pred_group_[j] = g;
    }
    L_ = L;
    return true;
}

std::vector<int32_t> BioesViterbi::decode(const float* logits, int seq_len) const {
    // Store label IDs, not scores: all current checkpoints fit in one byte.
    if (L_ <= 256) return decode_impl<uint8_t>(logits, seq_len);
    if (L_ <= 65536) return decode_impl<uint16_t>(logits, seq_len);
    return decode_impl<int32_t>(logits, seq_len);
}

template <typename Back>
std::vector<int32_t> BioesViterbi::decode_impl(const float* logits, int seq_len) const {
    const int L = L_;
    constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
    if (seq_len <= 0) return {};
    std::vector<float> scores(L), next(L);
    for (int j = 0; j < L; ++j) scores[j] = logits[j] + start_[j];
    std::vector<Back> back(static_cast<size_t>(seq_len - 1) * L);
    std::vector<float> best_scores(group_label_.size());
    std::vector<int32_t> best_prevs(group_label_.size());
    for (int t = 1; t < seq_len; ++t) {
        const float* row = logits + static_cast<size_t>(t) * L;
        Back* bp = back.data() + static_cast<size_t>(t - 1) * L;
        for (size_t g = 0; g < group_label_.size(); ++g) {
            const int j = group_label_[g];
            float best = NEG_INF;
            int best_i = 0;
            for (int p = pred_off_[j]; p < pred_off_[j + 1]; ++p) {
                const float v = scores[pred_idx_[p]] + pred_tr_[p];
                if (v > best) { best = v; best_i = pred_idx_[p]; }
            }
            best_scores[g] = best;
            best_prevs[g] = best_i;
        }
        for (int j = 0; j < L; ++j) {
            const int g = pred_group_[j];
            const float best = best_scores[g];
            next[j] = best == NEG_INF ? best : best + row[j];
            bp[j] = static_cast<Back>(best_prevs[g]);
        }
        scores.swap(next);
    }
    bool any_finite = false;
    for (int j = 0; j < L && !any_finite; ++j)
        any_finite = std::isfinite(scores[j]);
    if (!any_finite) {
        // Degenerate: same fallback the reference implementation uses.
        std::vector<int32_t> labels(seq_len);
        for (int t = 0; t < seq_len; ++t) {
            const float* row = logits + static_cast<size_t>(t) * L;
            labels[t] = static_cast<int32_t>(std::max_element(row, row + L) - row);
        }
        return labels;
    }
    int last = 0;
    float best = NEG_INF;
    for (int j = 0; j < L; ++j) {
        float v = scores[j] + end_[j];
        if (v > best) { best = v; last = j; }
    }
    std::vector<int32_t> path(seq_len);
    path[seq_len - 1] = last;
    for (int t = seq_len - 2; t >= 0; --t) {
        last = back[static_cast<size_t>(t) * L + last];
        path[t] = last;
    }
    return path;
}

} // namespace pii
