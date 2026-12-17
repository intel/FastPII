// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Span/range post-processing: label whitelisting, span repair, the legacy
// rule layer, char ranges/masking and final range normalization. Pure
// functions on explicit inputs (no runtime state), decoupled from the engine.

#include <cstdint>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace pii::server {

using json = nlohmann::json;

// First-claim-wins rule over model spans. `codepoints` is a codepoint set
// for rules std::regex cannot express: byte-level brackets match UTF-8 lead
// bytes, so a currency rule matches exact codepoints instead.
struct Rule {
    std::string label;
    std::regex re;
    bool override_model = true;   // deterministic pattern beats a wrong label
    std::vector<uint32_t> codepoints;
};

json decode_spans(const std::vector<int32_t>& labels,
                         const json& id2label);
std::string label_category(const std::string& name);
int apply_label_whitelist(const std::map<int32_t, std::string>& label_names,
                          const std::set<std::string>& whitelist,
                          std::vector<int32_t>& labels);
json merge_spans(const json& spans);
std::vector<int32_t> utf8_char_of_byte(const std::string& text);
std::vector<Rule> build_rules(const std::set<std::string, std::less<>>& known_cats);
int apply_rule_layer(const std::string& text,
                            const json& model_char_ranges,
                            json& ranges_out,
                            const std::vector<Rule>& rules,
                            const std::vector<int32_t>& char_of_byte);
std::string mask_from_ranges(const std::string& text,
                                    const json& char_ranges);
bool normalize_ranges(json& char_ranges);
std::pair<json, std::string> compute_char_ranges_and_mask(
    const json& spans, const std::vector<int>& tok_off,
    const std::string& text, const std::vector<int32_t>& char_of_byte);

} // namespace pii::server
