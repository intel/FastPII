// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Post-decode policy: structural rescue and context guards.
//
// Checkpoint-supplied patterns, thresholds, word lists, and per-rule switches
// are read from decode_config.json["post"]; this module implements the
// execution stages only.
//
// Two ordered stages:
//   rescue()   adds / relabels / extends spans from deterministic structure
//              (address chain, multi-unit run, amount shape, quoted system
//              name, trademark declaration, court venue, brand, device model,
//              explicit alias map, trade sentence).
//   context()  drops or relabels spans based on surrounding context (court
//              names, social handles, bank field boundaries, model numbers,
//              ordinary words, inverted date ranges, ...).
//
// All offsets are codepoint offsets into the document, identical to
// char_ranges. Regexes are ECMAScript, matched in codepoint space.

#include <map>
#include <regex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace pii {

using nlohmann::json;

// Upper bound for one checkpoint policy regex, in bytes. The regex compiler
// recurses per pattern branch, so the bound also bounds its stack use; a
// longer pattern is malformed policy data and is rejected at load.
constexpr size_t kMaxPolicyPatternChars = 1024;

// Category ids are a dense per-document table: every category that appears in
// the label space or in a span gets one id, so rules compare ints instead of
// strings.
struct CatTable {
    std::vector<std::string> names;
    std::unordered_map<std::string, int> index;

    int intern(const std::string& n) {
        auto it = index.find(n);
        if (it != index.end()) return it->second;
        const int id = static_cast<int>(names.size());
        names.push_back(n);
        index.emplace(n, id);
        return id;
    }
    int find(const std::string& n) const {
        auto it = index.find(n);
        return it == index.end() ? -1 : it->second;
    }
    const std::string& name(int id) const {
        static const std::string kEmpty;
        return id >= 0 && id < static_cast<int>(names.size()) ? names[id] : kEmpty;
    }
    int size() const { return static_cast<int>(names.size()); }
};

struct GuardSpan {
    int s = 0;
    int e = 0;
    int cat = -1;
    bool drop = false;   // reference "_drop_": inert until the stage ends
};

// Per-token, per-category boost probabilities as emitted by the engine:
// stride 2c = max(P_B, P_S) (an entity starts here), 2c+1 = max(P_I, P_E)
// (an entity is running through here). Codepoint ranges in, max over the
// overlapping tokens out -- exactly what the reference does with probs[off].
class ProbView {
public:
    const std::vector<size_t>* tok_byte = nullptr;      // token start byte, +sentinel
    const std::vector<float>* probs = nullptr;          // tokens x (2*ncat)
    const std::vector<int32_t>* byte_of_char = nullptr; // codepoint -> byte
    const std::vector<int>* stride_of_cat = nullptr;    // cat id -> boost stride
    int ncat = 0;

    bool valid() const {
        return tok_byte && probs && byte_of_char && stride_of_cat && ncat > 0
               && tok_byte->size() >= 2 && !probs->empty();
    }
    // which: 0 = max(B,S), 1 = max(I,E). Returns 0 for a non-boost category.
    float max(int cs, int ce, int cat, int which) const;
};

// A compiled regex the checkpoint may or may not define.
struct WRegex {
    std::wregex v;
    bool ok = false;
};

// ---- structural rescue rules -------------------------------------------
struct AddressFullRule {
    int cat = -1;
    std::vector<int> drop_cats;
    WRegex re, not_pre, strong, stop;
    bool require_digit = false;
    double tau = 0.03;
};

struct MultiUnitRule {
    int cat = -1;
    std::vector<int> drop_cats;
    WRegex re, not_pre;
};

struct AmountRule {
    int cat = -1;
    WRegex re, not_pre, net_price;
    double tau = 0.03, net_tau = 0.02;
};

struct QuotedSysRule {
    int cat = -1;
    WRegex re;
    std::vector<std::wstring> skip_pre;
};

struct TrademarkRule {
    int prod_cat = -1, org_cat = -1;
    std::vector<int> drop_cats, drop_between;
    WRegex re;
    double tau = 0.03;
};

struct CourtGeoRule {
    int cat = -1;
    std::vector<int> drop_cats;
    WRegex re;
    double tau = 0.003;
};

struct BrandRule {
    int cat = -1;
    std::vector<int> drop_cats, use_cats;
    std::vector<std::wstring> values;          // longest first
    WRegex generic;
    std::vector<std::wstring> trademark_keys;
    std::wstring post_key;
    std::vector<std::wstring> post_prefixes;
    double tau_trademark = 0.005, tau_generic = 0.03;
};

struct ModelFormRule {
    int cat = -1;
    std::vector<int> drop_cats;
    WRegex re, not_pre;
    std::vector<std::wstring> context_keys, exclude_keys;
    double tau = 0.001;
    bool enabled = true;
};

struct AliasRule {
    int cat = -1;
    std::vector<int> drop_cats, use_cats;
    std::vector<WRegex> patterns;
    WRegex lead, bad_re, city_re, skip_full;
    std::set<std::wstring> bad;
    int min_full = 5;
    bool enabled = false;
};

struct PartyFrameRule {
    int cat = -1;
    std::vector<int> drop_cats, use_cats;
    std::vector<WRegex> patterns;
    WRegex bad_re, city_re;
    std::set<std::wstring> bad;
    bool enabled = false;
};

// ---- context guards ------------------------------------------------------
struct ShortAddrRule {
    int max_chars = 10, min_len = 6;
    bool require_digit = true;
    bool on = false;
    WRegex chain, stop;
};

struct CourtRule {
    bool on = false;
    WRegex tail, self, geo_only, geo_extract, partial_tail, partial_raw;
    std::vector<std::wstring> anchors;
};

struct WechatRule {
    bool on = false;
    std::vector<std::wstring> pre_keys;
    WRegex id;
    std::vector<int> cats;
    int account_cat = -1;
};

struct BankRule {
    bool on = false;
    std::vector<std::wstring> keys;
    WRegex prefix, suffix, geo_bad;
    std::wstring exclude;
    std::vector<WRegex> pre;
    int geo_max = 4;
};

struct ContextRules {
    // Canonical roles (post.categories): the context guards compare a span's
    // category against these instead of hardcoding names.
    int cat_person = -1, cat_address = -1, cat_date = -1, cat_phone = -1;
    int cat_org = -1, cat_product = -1, cat_project = -1, cat_amount = -1;

    bool tool_suffix = false;
    WRegex tool_raw, tool_ext;

    std::vector<std::wstring> person_drop_substrings;
    std::set<std::wstring> person_drop_words;
    std::vector<std::pair<std::wstring, std::wstring>> person_special;
    WRegex jp_kana, numeral;
    std::vector<std::wstring> jp_anchors, numeral_keys;

    std::wstring legal_word;
    std::vector<std::wstring> legal_keys;
    std::set<std::wstring> region_only;
    WRegex code_letter, code_digit, code_addr;

    WRegex version;
    std::vector<std::wstring> version_keys;

    std::vector<std::wstring> org_prefixes;
    std::vector<std::pair<wchar_t, wchar_t>> bracket_pairs;
    std::wstring trailing_name_follow;
    std::wstring left_trim_pre1, left_trim_pre2;
    wchar_t left_trim_ch1 = 0, left_trim_ch2 = 0;

    WRegex addr_field_pre, addr_field_raw, addr_field_excl;
    WRegex acct_pre;
    int acct_min = 6;
    int acct_cat = -1;

    WRegex project_chapter;

    std::wstring eng_keyword;
    WRegex eng_excl, eng_suffix;
    int eng_cat = -1;

    WRegex date_range, amount_unit;

    ShortAddrRule short_addr;
    CourtRule court;
    WechatRule wechat;
    BankRule bank;
};

struct PostConfig {
    bool enabled = false;
    bool phone_plus = false;
    WRegex hotline;

    bool title_guard = false;
    std::wregex title_suffix;              // ^(name)(title)$  -> group 1 = name
    std::set<std::wstring> compound_surnames;
    WRegex small_old;
    std::wstring field_role_chars;

    AddressFullRule addr_full;
    MultiUnitRule multi_unit;
    AmountRule amount;
    QuotedSysRule quoted_sys;
    TrademarkRule trademark;
    CourtGeoRule court_geo;
    BrandRule brand;
    ModelFormRule model_form;
    AliasRule alias;
    PartyFrameRule party;

    ContextRules ctx;
};

std::wstring utf8_to_wstring(const std::string& s);

// Parse decode_config.json["post"]. Category names are interned into `cats`;
// `stride` maps a category name to its boost-stride index (absent = no
// probabilities, the rule then cannot fire). A rule whose category is not in
// the label space is switched off rather than failing the stack.
bool load_post_config(const json& post, CatTable& cats, PostConfig& out,
                      std::string& err);

// Reference _regex_rescue_spans + _context_guards, in that order.
void apply_post_guards(const std::wstring& text, const ProbView& pv,
                       std::vector<GuardSpan>& spans, const PostConfig& cfg,
                       const CatTable& cats);

}  // namespace pii
