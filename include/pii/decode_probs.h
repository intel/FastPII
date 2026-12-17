// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace pii {

// Same scalar softmax reduction and divisions as the original decoder. Keep
// the exponentials used for Z: boost classes reuse them instead of calling
// exp() four more times per class/token. Scratch is per call, never shared.
inline void boost_probabilities(const float* logits, int tokens, int labels,
                                const std::vector<std::array<int32_t, 4>>& classes,
                                float* out) {
    std::vector<float> exps(labels);
    const size_t stride = 2 * classes.size();
    for (int s = 0; s < tokens; ++s) {
        const float* row = logits + static_cast<size_t>(s) * labels;
        float m = row[0];
        for (int k = 1; k < labels; ++k) m = std::max(m, row[k]);
        float z = 0.f;
        for (int k = 0; k < labels; ++k) {
            exps[k] = std::exp(row[k] - m);
            z += exps[k];
        }
        auto at = [&](int id) {
            return id < 0 || id >= labels ? 0.f : exps[id] / z;
        };
        for (size_t c = 0; c < classes.size(); ++c) {
            const auto& ids = classes[c];
            out[static_cast<size_t>(s) * stride + 2 * c] = std::max(at(ids[0]), at(ids[1]));
            out[static_cast<size_t>(s) * stride + 2 * c + 1] = std::max(at(ids[2]), at(ids[3]));
        }
    }
}

}  // namespace pii
