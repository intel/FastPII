// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Per-checkpoint deterministic decode stack.
//
// The ENGINE implements the mechanisms (gazetteer automaton, fragment
// suppression, service-number / public-title guards). The POLICY ships with
// the checkpoint as data, never compiled in:
//
//   <checkpoint>/decode_config.json   switches, tau, guard word lists,
//                                     optional chunk defaults
//   <checkpoint>/gazetteer.tsv        "word<TAB>category" per line
//
// No config file => the whole stack stays off and plain checkpoints keep their
// default argmax decoding behavior. Replacing dictionaries or re-tuning tau is
// a data change, not an engine rebuild.
//
// Policy schemas and stage contracts are documented in docs/DECODE_POLICY.md.

#include <array>
#include <cstdint>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "pii/decode_post.h"
#include <nlohmann/json.hpp>

namespace pii {

using nlohmann::json;

// CSR-trie multi-pattern matcher over UTF-8 bytes. Built once at load; a
// full gazetteer (10^5+ entries) costs a few MB and scans a document in
// O(bytes x match depth), so dictionary size is a data question, not an
// engine one.
struct Gazetteer {
    std::vector<int32_t> first_edge;  // node -> [first_edge[n], first_edge[n+1])
    std::vector<uint8_t> edge_ch;     // per node, sorted ascending
    std::vector<int32_t> edge_next;
    std::vector<int32_t> out_first;   // node -> [out_first[n], out_first[n+1])
    std::vector<int32_t> out_class;   // boost-class index for a completed word
    int32_t nodes = 1;

    bool empty() const { return nodes <= 1; }

    // cb(start_byte, end_byte, boost_class)
    template <typename F>
    void scan(const char* s, size_t n, F&& cb) const {
        for (size_t i = 0; i < n; ++i) {
            int32_t node = 0;
            for (size_t p = i; p < n; ++p) {
                const uint8_t ch = static_cast<uint8_t>(s[p]);
                int32_t lo = first_edge[node], hi = first_edge[node + 1];
                int32_t nxt = -1;
                while (lo < hi) {
                    const int32_t mid = lo + (hi - lo) / 2;
                    if (edge_ch[mid] < ch) lo = mid + 1;
                    else if (edge_ch[mid] > ch) hi = mid;
                    else { nxt = edge_next[mid]; break; }
                }
                if (nxt < 0) break;
                node = nxt;
                for (int32_t k = out_first[node]; k < out_first[node + 1]; ++k)
                    cb(i, p + 1, out_class[k]);
            }
        }
    }
};

struct DecodeStack {
    bool enabled = false;
    // BIOES-constrained Viterbi (mechanism table is built by the engine from
    // the label names; these six knobs are per-checkpoint calibration).
    bool viterbi = false;
    float viterbi_biases[6] = {0, 0, 0, 0, 0, 0};

    // Dictionary boost: dict hits whose B/S probability reaches tau are
    // promoted to entities even when argmax says O.
    float boost_tau = 0.14f;
    std::vector<std::string> boost_cats;              // stride order
    std::unordered_map<std::string, int> cat_index;   // category -> stride
    // Per category {B-id, S-id, I-id, E-id}. The engine emits two
    // probabilities per category: index 2c = max(P_B, P_S) ("an entity
    // starts here"), 2c+1 = max(P_I, P_E) ("an entity is running through
    // here"). The dictionary/word boost gates on the first, the address
    // right-extension on the second, mirroring the reference decoder.
    std::vector<std::array<int32_t, 4>> boost_label_ids;
    Gazetteer trie;

    // Morphological form boosts: EMAIL/URL/system-name shapes the model
    // under-segments. A match is promoted only when some overlapping token's
    // B/S probability for the category reaches tau. Patterns are policy data
    // (UTF-8, ECMAScript, matched in codepoint space).
    struct FormBoost {
        int cls;
        float tau = 0.14f;
        std::wregex re;
        // Optional "exact" mode: strip leading action/role words and require
        // a real name (>= min_own_chars) before the suffix; the match's right
        // edge is kept.
        bool exact = false;
        int min_own_chars = 2;
        std::wregex lead, suffix;
        // Lookbehind split out of the pattern (libstdc++ has none).
        WRegex not_pre;
    };
    std::vector<FormBoost> form_boosts;

    // Address right-extension: extend an existing address span over a trailing
    // unit/complex token run when the region still carries weak I/E-address signal.
    bool addr_ext_on = false;
    int addr_ext_cls = -1;
    int addr_ext_max = 20;
    float addr_ext_tau = 0.14f;
    std::wregex addr_ext_re;

    // Boundary trim: after Viterbi, strip leading/trailing punctuation or
    // whitespace characters configured in decode_config.json. Opt-in so
    // checkpoints without trim sets keep their raw span boundaries. Closing
    // brackets are intentionally configurable because entity names can legally
    // end with a matched closing bracket.
    bool trim_enabled = false;
    std::set<uint32_t> trim_left, trim_right;

    // Fragment suppression: category -> minimum codepoints.
    std::map<std::string, int> min_span_chars;

    // Public-title suppression.
    std::set<std::string> title_guard_cats;
    std::vector<std::string> titles_pre, titles_post;
    int title_pre_chars = 4;
    int title_post_chars = 2;

    // Public service numbers (110/119/123xx/955xx/100xx ...).
    std::set<std::string> service_numbers;

    // Post-decode policy: rescue + context guards. Policy is
    // data; an empty section means the checkpoint has no such layer and the
    // engine behaves exactly as before.
    PostConfig post;
    CatTable cats;                    // dense category ids (label space + rules)
    std::vector<int> stride_of_cat;   // cat id -> boost stride (-1 = no probs)

    // Optional chunking defaults carried by the checkpoint (the training
    // checkpoint's window/stride). CLI flags win; -1 = not specified.
    int chunk_tokens = -1;
    int chunk_halo = -1;
    // "absolute" (engine default: RoPE positions continue across chunks, so a
    // token's position is stable across overlapping windows) or "per_window"
    // (every chunk starts at position 0, matching models trained on
    // independent fixed-length windows).
    std::string chunk_positions = "absolute";
};

// Reads <checkpoint>/decode_config.json + dictionary. Missing config leaves
// `out` disabled and returns true. Returns false on a malformed config.
bool load_decode_stack(const std::string& checkpoint_dir, const json& id2label,
                       DecodeStack& out, std::string& err);

// Applies the guard stack to codepoint-space char_ranges
// ([{"range":[s,e],"mask":"[category]"}]): dictionary boost merge, fragment
// suppression, service-number guard, public-title guard. `tok_byte` holds the
// UTF-8 byte offset of every token start (size = num_tokens + 1) and is only
// needed when boost_probs is present. Returns true when ranges changed.
bool apply_guards(const std::string& text, json& char_ranges,
                  const std::vector<size_t>& tok_byte,
                  const std::vector<float>& boost_probs,
                  const DecodeStack& cfg);

}  // namespace pii
