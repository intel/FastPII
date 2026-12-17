// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Numerical oracle = the pre-optimization CSR decoder and boost calculation.
// Compare paths / float bits, including ties, permuted labels and non-finites;
// benchmark both implementations on identical logits without model forwards.
#include "pii/viterbi.h"
#include "pii/decode_probs.h"
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

constexpr float neginf = -std::numeric_limits<float>::infinity();
struct OldViterbi {
    int L;
    std::vector<float> start, end, tr;
    std::vector<int> off{0}, idx;
    OldViterbi(const std::vector<std::string>& names, const float* biases) : L(names.size()) {
        start.assign(L, neginf);
        end.assign(L, neginf);
        for (int j = 0; j < L; ++j) {
            const char nt = names[j] == "O" ? 'O' : names[j][0];
            if (nt == 'O' || nt == 'B' || nt == 'S') start[j] = 0;
            if (nt == 'O' || nt == 'E' || nt == 'S') end[j] = 0;
            for (int i = 0; i < L; ++i) {
                const char pt = names[i] == "O" ? 'O' : names[i][0];
                int bias = -1;
                if (pt == 'O') {
                    if (nt == 'O') bias = 0;
                    else if (nt == 'B' || nt == 'S') bias = 1;
                } else if (pt == 'B' || pt == 'I') {
                    if ((nt == 'I' || nt == 'E') && names[i].substr(2) == names[j].substr(2)) {
                        if (nt == 'I') bias = 2;
                        else if (nt == 'E') bias = 3;
                    }
                } else if (pt == 'E' || pt == 'S') {
                    if (nt == 'O') bias = 4;
                    else if (nt == 'B' || nt == 'S') bias = 5;
                }
                if (bias >= 0) { idx.push_back(i); tr.push_back(biases[bias]); }
            }
            off.push_back(idx.size());
        }
    }
    __attribute__((noinline)) std::vector<int32_t> decode(const float* logits, int S) const {
        if (S <= 0) return {};
        std::vector<float> scores(L), next(L);
        for (int j = 0; j < L; ++j) scores[j] = logits[j] + start[j];
        std::vector<int32_t> back(static_cast<size_t>(S - 1) * L);
        for (int t = 1; t < S; ++t) {
            for (int j = 0; j < L; ++j) {
                float best = neginf;
                int best_i = 0;
                for (int p = off[j]; p < off[j + 1]; ++p) {
                    float v = scores[idx[p]] + tr[p];
                    if (v > best) { best = v; best_i = idx[p]; }
                }
                next[j] = best == neginf ? best : best + logits[static_cast<size_t>(t) * L + j];
                back[static_cast<size_t>(t - 1) * L + j] = best_i;
            }
            scores.swap(next);
        }
        bool finite = false;
        for (float v : scores) finite = finite || std::isfinite(v);
        std::vector<int32_t> path(S);
        if (!finite) {
            for (int t = 0; t < S; ++t) {
                const float* row = logits + static_cast<size_t>(t) * L;
                path[t] = std::max_element(row, row + L) - row;
            }
            return path;
        }
        int last = 0;
        float best = neginf;
        for (int j = 0; j < L; ++j) {
            float v = scores[j] + end[j];
            if (v > best) { best = v; last = j; }
        }
        path[S - 1] = last;
        for (int t = S - 2; t >= 0; --t) {
            last = back[static_cast<size_t>(t) * L + last];
            path[t] = last;
        }
        return path;
    }
};

__attribute__((noinline)) void old_boost(const float* logits, int S, int L,
        const std::vector<std::array<int32_t, 4>>& classes, float* out) {
    for (int s = 0; s < S; ++s) {
        const float* row = logits + static_cast<size_t>(s) * L;
        float m = row[0];
        for (int k = 1; k < L; ++k) m = std::max(m, row[k]);
        float z = 0;
        for (int k = 0; k < L; ++k) z += std::exp(row[k] - m);
        auto at = [&](int id) { return id < 0 || id >= L ? 0.f : std::exp(row[id] - m) / z; };
        for (size_t c = 0; c < classes.size(); ++c) {
            float pb = at(classes[c][0]), ps = at(classes[c][1]);
            float pi = at(classes[c][2]), pe = at(classes[c][3]);
            out[static_cast<size_t>(s) * 2 * classes.size() + 2 * c] = std::max(pb, ps);
            out[static_cast<size_t>(s) * 2 * classes.size() + 2 * c + 1] = std::max(pi, pe);
        }
    }
}
__attribute__((noinline)) void new_boost(const float* p, int S, int L,
        const std::vector<std::array<int32_t, 4>>& c, float* out) {
    pii::boost_probabilities(p, S, L, c, out);
}

std::vector<std::string> label_names(int L) {
    std::vector<std::string> names{"O"};
    for (int i = 0; int(names.size()) < L; ++i)
        for (char t : {'B', 'I', 'E', 'S'}) names.push_back(std::string(1, t) + "-cat" + std::to_string(i));
    names.resize(L);
    return names;
}
std::vector<std::array<int32_t, 4>> classes(int L, bool missing) {
    std::vector<std::array<int32_t, 4>> out;
    for (int c = 0; c < std::min(8, (L - 1) / 4); ++c)
        out.push_back({1 + 4*c, 4 + 4*c, 2 + 4*c, 3 + 4*c});
    if (missing) out.push_back({-1, L + 1, 0, -1});
    return out;
}
volatile double sink = 0;
template <typename F> double elapsed(F&& f, int repeat) {
    auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i) sink = f();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / repeat;
}
template <typename A, typename B> std::pair<double, double> paired(A&& a, B&& b, int repeat) {
    std::vector<double> x, y;
    a(); b();
    for (int i = 0; i < 8; ++i) {
        if (i % 2) { y.push_back(elapsed(b, repeat)); x.push_back(elapsed(a, repeat)); }
        else { x.push_back(elapsed(a, repeat)); y.push_back(elapsed(b, repeat)); }
    }
    std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
    return {(x[3] + x[4]) / 2, (y[3] + y[4]) / 2};
}

int main(int argc, char** argv) {
    try {
        std::mt19937 rng(20261028);
        int checked = 0;
        for (int L : {5, 33, 49, 229, 253, 257}) {
            auto names = label_names(L);
            for (int trial = 0; trial < 32; ++trial) {
                std::shuffle(names.begin(), names.end(), rng);
                float biases[6];
                for (float& b : biases) b = trial % 4 == 0 ? 0.f : (int(rng() % 9) - 4) * 0.03125f;
                OldViterbi old(names, biases);
                pii::BioesViterbi now;
                if (!now.build(names, biases)) throw std::runtime_error("build failed");
                const int S = trial < 2 ? trial : 2 + rng() % 255;
                std::vector<float> logits(static_cast<size_t>(S) * L);
                for (float& v : logits) {
                    v = (int(rng() % 4096) - 2048) / 256.f;
                    if (trial % 8 == 0) v = 0;                 // exact ties
                    if (trial % 8 == 1) v *= 1e-7f;            // near ties
                    if (trial % 8 == 2) v += 1e8f;             // rounding-induced ties
                    if (trial % 8 == 3) v = neginf;             // fallback
                    if (trial % 8 == 4 && rng() % 17 == 0) v = std::numeric_limits<float>::quiet_NaN();
                    if (trial % 8 == 5 && rng() % 17 == 0) v = -neginf;
                }
                if (old.decode(logits.data(), S) != now.decode(logits.data(), S))
                    throw std::runtime_error("Viterbi mismatch L=" + std::to_string(L) + " trial=" + std::to_string(trial));
                auto cats = classes(L, true);
                std::vector<float> a(S * 2 * cats.size()), b(a.size());
                old_boost(logits.data(), S, L, cats, a.data());
                new_boost(logits.data(), S, L, cats, b.data());
                for (size_t i = 0; i < a.size(); ++i)
                    if (std::memcmp(&a[i], &b[i], sizeof(float)) && !(std::isnan(a[i]) && std::isnan(b[i])))
                        throw std::runtime_error("boost float bits differ");
                ++checked;
            }
        }
        for (int L : {256, 257}) {
            const float zero[6] = {};
            auto names = label_names(L);
            pii::BioesViterbi now;
            now.build(names, zero);
            std::vector<float> logits(2 * L, -1000.f);
            const int first = L == 256 ? 253 : 256;
            logits[first] = logits[L + L - 1] = 1000.f;
            if (now.decode(logits.data(), 2) != std::vector<int32_t>{first, L - 1})
                throw std::runtime_error("backpointer truncated label 255/256");
        }
        std::cout << "PASS " << checked << " Viterbi paths + bit-exact finite boost arrays (ties, shuffled IDs, NaN/Inf); label 255/256 boundaries PASS\n";
        if (argc > 1 && std::strcmp(argv[1], "--verify-only") == 0) return 0;
        const float biases[6] = {-0.1f, 0.2f, -0.3f, 0.4f, -0.5f, 0.6f};
        for (int L : {49, 229}) {
            auto names = label_names(L);
            OldViterbi old(names, biases);
            pii::BioesViterbi now;
            now.build(names, biases);
            auto cats = classes(L, false);
            for (int S : {119, 512, 20000}) {
                std::vector<float> logits(static_cast<size_t>(S) * L);
                for (float& v : logits) v = (int(rng() % 4096) - 2048) / 256.f;
                std::vector<float> out(S * 2 * cats.size());
                auto v = paired([&] { return old.decode(logits.data(), S).back(); },
                                [&] { return now.decode(logits.data(), S).back(); }, S < 1000 ? 30 : 1);
                auto b = paired([&] { old_boost(logits.data(), S, L, cats, out.data()); return out.back(); },
                                [&] { new_boost(logits.data(), S, L, cats, out.data()); return out.back(); }, S < 1000 ? 30 : 1);
                std::cout << "L=" << L << " S=" << S << " viterbi_us=" << v.first << "->" << v.second
                          << " boost_us=" << b.first << "->" << b.second << '\n';
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
