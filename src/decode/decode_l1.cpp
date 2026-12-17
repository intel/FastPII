// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// decode_l1: per-checkpoint guard stack. See decode_l1.h.
//
// Pipeline (stage order is part of the policy contract):
//   boundary trim
//   -> dictionary boost -> form boosts -> address right-extension
//   -> fragment suppression -> whitespace/phone trim -> service numbers
//   -> public titles + person titles
//   -> post rescue + context (decode_post.cpp)
#include "pii/decode_l1.h"
#include "pii/bounded_regex.h"

#include <algorithm>
#include <cctype>
#include <cwctype>
#include <fstream>
#include <sstream>
#include <tuple>

namespace pii {

namespace {

void build_trie(const std::vector<std::pair<std::string, int32_t>>& entries,
                Gazetteer& g) {
    std::vector<std::map<uint8_t, int32_t>> ch(1);
    std::vector<std::vector<int32_t>> outs(1);
    for (const auto& [word, cls] : entries) {
        if (word.empty()) continue;
        int32_t node = 0;
        for (unsigned char c : word) {
            auto it = ch[node].find(c);
            if (it == ch[node].end()) {
                const int32_t nid = static_cast<int32_t>(ch.size());
                ch[node][c] = nid;
                ch.emplace_back();
                outs.emplace_back();
                node = nid;
            } else {
                node = it->second;
            }
        }
        outs[node].push_back(cls);
    }
    g.first_edge.assign(ch.size() + 1, 0);
    g.out_first.assign(ch.size() + 1, 0);
    for (size_t i = 0; i < ch.size(); ++i) {
        g.first_edge[i + 1] = g.first_edge[i] + static_cast<int32_t>(ch[i].size());
        g.out_first[i + 1] = g.out_first[i] + static_cast<int32_t>(outs[i].size());
    }
    g.edge_ch.resize(g.first_edge.back());
    g.edge_next.resize(g.first_edge.back());
    g.out_class.resize(g.out_first.back());
    for (size_t i = 0; i < ch.size(); ++i) {
        int32_t k = g.first_edge[i];
        for (const auto& [c, nx] : ch[i]) {  // std::map -> ascending bytes
            g.edge_ch[k] = c;
            g.edge_next[k] = nx;
            ++k;
        }
        int32_t o = g.out_first[i];
        for (int32_t c : outs[i]) g.out_class[o++] = c;
    }
    g.nodes = static_cast<int32_t>(ch.size());
}

// Codepoint <-> byte tables for a UTF-8 string.
void build_tables(const std::string& text, std::vector<int32_t>& char_of_byte,
                  std::vector<int32_t>& byte_of_char, int& ncp) {
    char_of_byte.assign(text.size() + 1, 0);
    byte_of_char.clear();
    byte_of_char.reserve(text.size() + 1);
    ncp = 0;
    for (size_t i = 0; i < text.size();) {
        char_of_byte[i] = ncp;
        byte_of_char.push_back(static_cast<int32_t>(i));
        const unsigned char c = static_cast<unsigned char>(text[i]);
        size_t w = 1;
        if ((c & 0x80) == 0) w = 1;
        else if ((c & 0xE0) == 0xC0) w = 2;
        else if ((c & 0xF0) == 0xE0) w = 3;
        else if ((c & 0xF8) == 0xF0) w = 4;
        for (size_t k = 1; k < w && i + k < text.size(); ++k)
            char_of_byte[i + k] = ncp;
        i += w;
        ++ncp;
    }
    char_of_byte[text.size()] = ncp;
    byte_of_char.push_back(static_cast<int32_t>(text.size()));
}

std::string strip_brackets(const std::string& mask) {
    if (mask.size() >= 2 && mask.front() == '[' && mask.back() == ']')
        return mask.substr(1, mask.size() - 2);
    return mask;
}

bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }

// Codepoint starting at byte `i` of a UTF-8 string.
uint32_t cp_at_byte(const std::string& s, size_t i) {
    if (i >= s.size()) return 0;
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) return c;
    size_t w = 1;
    uint32_t cp = c;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; w = 2; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; w = 3; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; w = 4; }
    for (size_t k = 1; k < w && i + k < s.size(); ++k)
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    return cp;
}

std::wstring sub(const std::wstring& t, int a, int b) {
    if (a < 0) a = 0;
    if (b > static_cast<int>(t.size())) b = static_cast<int>(t.size());
    if (b <= a) return std::wstring();
    return t.substr(static_cast<size_t>(a), static_cast<size_t>(b - a));
}

bool wspace(wchar_t c) { return std::iswspace(static_cast<wint_t>(c)) != 0; }

bool wdigit(wchar_t c) { return std::iswdigit(static_cast<wint_t>(c)) != 0; }

}  // namespace

// Function-try-block: a malformed decode_config.json (a value of the wrong
// JSON type reaching .value(), a non-numeric id2label key reaching stoi)
// must degrade to "disabled with a warning", never terminate the process
// that is loading the checkpoint. Contract: false + err, no exception out.
bool load_decode_stack(const std::string& checkpoint_dir, const json& id2label,
                       DecodeStack& out, std::string& err) try {
    std::string base = checkpoint_dir;
    if (!base.empty() && base.back() != '/') base += '/';
    std::ifstream f(base + "decode_config.json");
    if (!f.is_open()) {
        out = DecodeStack{};
        return true;  // opt-in: no config, no change
    }
    json cfg;
    try {
        cfg = json::parse(f);
    } catch (const std::exception& e) {
        err = std::string("decode_config.json: ") + e.what();
        return false;
    }

    DecodeStack d;
    d.viterbi = cfg.value("viterbi", false);
    if (cfg.contains("viterbi_biases") && cfg["viterbi_biases"].is_object()) {
        static const char* kNames[6] = {
            "transition_bias_background_stay",
            "transition_bias_background_to_start",
            "transition_bias_inside_to_continue",
            "transition_bias_inside_to_end",
            "transition_bias_end_to_background",
            "transition_bias_end_to_start"};
        for (int i = 0; i < 6; ++i)
            d.viterbi_biases[i] =
                cfg["viterbi_biases"].value(kNames[i], 0.0f);
    }

    // Every category the label space can emit gets a dense id first, so the
    // post rules can intern names without shifting existing ids.
    for (const auto& [key, val] : id2label.items()) {
        (void)key;
        if (!val.is_string()) continue;
        const std::string name = val.get<std::string>();
        if (name.size() < 3 || name[1] != '-') continue;
        d.cats.intern(name.substr(2));
    }

    if (cfg.contains("boost") && cfg["boost"].is_object()) {
        const json& b = cfg["boost"];
        d.boost_tau = b.value("tau", 0.14f);
        if (b.contains("categories") && b["categories"].is_array()) {
            for (const auto& c : b["categories"]) {
                if (!c.is_string()) continue;
                const std::string cat = c.get<std::string>();
                if (d.cat_index.count(cat)) continue;
                d.cat_index[cat] = static_cast<int>(d.boost_cats.size());
                d.boost_cats.push_back(cat);
            }
        }
        // Resolve B/S/I/E label ids per boost category from the label space.
        d.boost_label_ids.assign(d.boost_cats.size(), {-1, -1, -1, -1});
        for (const auto& [key, val] : id2label.items()) {
            if (!val.is_string()) continue;
            const std::string name = val.get<std::string>();
            if (name.size() < 3 || name[1] != '-') continue;
            auto it = d.cat_index.find(name.substr(2));
            if (it == d.cat_index.end()) continue;
            const int lid = std::stoi(key);
            int slot = -1;
            if (name[0] == 'B') slot = 0;
            else if (name[0] == 'S') slot = 1;
            else if (name[0] == 'I') slot = 2;
            else if (name[0] == 'E') slot = 3;
            if (slot >= 0) d.boost_label_ids[it->second][slot] = lid;
        }

        const std::string dict_file = b.value("dict_file", "gazetteer.tsv");
        std::ifstream df(base + dict_file);
        if (df.is_open()) {
            std::vector<std::pair<std::string, int32_t>> entries;
            std::string line;
            while (std::getline(df, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const auto tab = line.find('\t');
                if (tab == std::string::npos || tab == 0) continue;
                auto it = d.cat_index.find(line.substr(tab + 1));
                if (it == d.cat_index.end()) continue;  // not boostable
                entries.emplace_back(line.substr(0, tab), it->second);
            }
            build_trie(entries, d.trie);
        } else if (!d.boost_cats.empty()) {
            err = "decode_config.json references missing dictionary " + dict_file;
            return false;
        }
    }

    // ---- morphological form boosts (per-pattern tau + optional exact mode) --
    if (cfg.contains("form_boosts") && cfg["form_boosts"].is_array()) {
        for (const auto& e : cfg["form_boosts"]) {
            if (!e.is_object()) continue;
            const std::string cat = e.value("category", std::string());
            const std::string pat = e.value("pattern", std::string());
            auto it = d.cat_index.find(cat);
            if (cat.empty() || pat.empty()) continue;
            if (it == d.cat_index.end()) {
                err = "form_boosts category '" + cat + "' is not in boost.categories";
                return false;
            }
            // Same bound as the post layer's compile(): the regex compiler
            // recurses per branch, so a crafted huge pattern would blow the
            // loader stack during wregex construction.
            if (pat.size() > pii::kMaxPolicyPatternChars) {
                err = "form_boosts: pattern too long for " + cat;
                return false;
            }
            DecodeStack::FormBoost fb;
            fb.cls = it->second;
            fb.tau = e.value("tau", d.boost_tau);
            try {
                fb.re = std::wregex(utf8_to_wstring(pat),
                                    std::regex::ECMAScript | std::regex::optimize);
                if (e.contains("exact") && e["exact"].is_object()) {
                    const json& x = e["exact"];
                    const std::string lead = x.value("lead", std::string());
                    const std::string suffix = x.value("suffix", std::string());
                    if (!lead.empty() && !suffix.empty()) {
                        if (lead.size() > pii::kMaxPolicyPatternChars
                            || suffix.size() > pii::kMaxPolicyPatternChars)
                            throw std::runtime_error("exact lead/suffix too long");
                        fb.lead = std::wregex(utf8_to_wstring(lead),
                                              std::regex::ECMAScript |
                                              std::regex::optimize);
                        fb.suffix = std::wregex(utf8_to_wstring(suffix),
                                                std::regex::ECMAScript |
                                                std::regex::optimize);
                        fb.min_own_chars = x.value("min_own_chars", 2);
                        fb.exact = true;
                    }
                }
                if (e.contains("not_pre") && e["not_pre"].is_string()) {
                    const std::string not_pre = e["not_pre"].get<std::string>();
                    if (not_pre.size() > pii::kMaxPolicyPatternChars)
                        throw std::runtime_error("not_pre pattern too long");
                    fb.not_pre.v = std::wregex(utf8_to_wstring(not_pre),
                                               std::regex::ECMAScript |
                                               std::regex::optimize);
                    fb.not_pre.ok = true;
                }
            } catch (const std::exception& ex) {
                err = "form_boosts: bad pattern for " + cat + ": " + ex.what();
                return false;
            }
            d.form_boosts.push_back(std::move(fb));
        }
    }
    if (cfg.contains("address_extend") && cfg["address_extend"].is_object()) {
        const json& a = cfg["address_extend"];
        const std::string cat = a.value("category", std::string("private_address"));
        const std::string pat = a.value("pattern", std::string());
        auto it = d.cat_index.find(cat);
        if (!pat.empty() && it != d.cat_index.end()) {
            if (pat.size() > pii::kMaxPolicyPatternChars) {
                err = "address_extend: pattern too long";
                return false;
            }
            try {
                d.addr_ext_re = std::wregex(utf8_to_wstring(pat),
                                            std::regex::ECMAScript |
                                            std::regex::optimize);
                d.addr_ext_cls = it->second;
                d.addr_ext_max = a.value("max_chars", 20);
                d.addr_ext_tau = a.value("tau", d.boost_tau);
                d.addr_ext_on = true;
            } catch (const std::exception& ex) {
                err = std::string("address_extend: bad pattern: ") + ex.what();
                return false;
            }
        }
    }

    // Optional boundary trim sets.
    {
        auto load_set = [](const json& v, std::set<uint32_t>& out) {
            if (!v.is_string()) return;
            for (wchar_t c : utf8_to_wstring(v.get<std::string>()))
                out.insert(static_cast<uint32_t>(c));
        };
        if (cfg.contains("trim_left")) load_set(cfg["trim_left"], d.trim_left);
        if (cfg.contains("trim_right")) load_set(cfg["trim_right"], d.trim_right);
        d.trim_enabled = !d.trim_left.empty() || !d.trim_right.empty();
    }

    if (cfg.contains("min_span_chars") && cfg["min_span_chars"].is_object())
        for (const auto& [k, v] : cfg["min_span_chars"].items())
            if (v.is_number_integer()) d.min_span_chars[k] = v.get<int>();

    if (cfg.contains("titles_pre") && cfg["titles_pre"].is_array())
        for (const auto& t : cfg["titles_pre"])
            if (t.is_string()) d.titles_pre.push_back(t.get<std::string>());
    if (cfg.contains("titles_post") && cfg["titles_post"].is_array())
        for (const auto& t : cfg["titles_post"])
            if (t.is_string()) d.titles_post.push_back(t.get<std::string>());
    d.title_pre_chars = cfg.value("title_pre_chars", 4);
    d.title_post_chars = cfg.value("title_post_chars", 2);
    if (cfg.contains("title_guard_cats") && cfg["title_guard_cats"].is_array())
        for (const auto& c : cfg["title_guard_cats"])
            if (c.is_string()) d.title_guard_cats.insert(c.get<std::string>());
    if (d.title_guard_cats.empty()) d.title_guard_cats.insert("private_person");

    if (cfg.contains("service_numbers") && cfg["service_numbers"].is_array())
        for (const auto& n : cfg["service_numbers"])
            if (n.is_string()) d.service_numbers.insert(n.get<std::string>());

    // ---- post-decode policy layer ---------------------------------------
    if (cfg.contains("post") && cfg["post"].is_object()) {
        if (!load_post_config(cfg["post"], d.cats, d.post, err))
            return false;
    }

    // cat id -> boost stride (rules on non-boost categories simply see 0).
    d.stride_of_cat.assign(d.cats.size(), -1);
    for (int i = 0; i < d.cats.size(); ++i) {
        auto it = d.cat_index.find(d.cats.name(i));
        if (it != d.cat_index.end()) d.stride_of_cat[static_cast<size_t>(i)] = it->second;
    }

    d.chunk_tokens = cfg.value("chunk_tokens", -1);
    d.chunk_halo = cfg.value("chunk_halo", -1);
    d.chunk_positions = cfg.value("chunk_positions", std::string("absolute"));

    d.enabled = d.viterbi || !d.boost_cats.empty() || !d.min_span_chars.empty()
             || !d.titles_pre.empty() || !d.titles_post.empty()
             || !d.service_numbers.empty()
             || !d.form_boosts.empty() || d.addr_ext_on || d.trim_enabled
             || d.post.enabled;
    out = std::move(d);
    return true;
} catch (const std::exception& e) {
    // Same shape as the parse-failure path above: out stays untouched,
    // the caller disables the stack on the false return.
    err = std::string("decode_config.json: ") + e.what();
    return false;
}

bool apply_guards(const std::string& text, json& char_ranges,
                  const std::vector<size_t>& tok_byte,
                  const std::vector<float>& boost_probs,
                  const DecodeStack& cfg) {
    if (!cfg.enabled) return false;

    std::vector<int32_t> char_of_byte, byte_of_char;
    int ncp = 0;
    build_tables(text, char_of_byte, byte_of_char, ncp);
    const std::wstring wtext = utf8_to_wstring(text);

    std::vector<GuardSpan> spans;
    spans.reserve(char_ranges.size());
    for (const auto& r : char_ranges) {
        const int id = cfg.cats.find(strip_brackets(r["mask"].get<std::string>()));
        spans.push_back({r["range"][0].get<int>(), r["range"][1].get<int>(), id, false});
    }

    // Signature of the input, so "changed" stays exact.
    std::vector<std::tuple<int, int, int>> before;
    before.reserve(spans.size());
    for (const auto& s : spans) before.emplace_back(s.s, s.e, s.cat);
    std::sort(before.begin(), before.end());

    // ---- 0. boundary trim -----------------------------------------------
    if (cfg.trim_enabled) {
        for (auto& s : spans) {
            int a = s.s;
            int b = std::min(s.e, ncp);
            while (a < b - 1
                   && cfg.trim_left.count(cp_at_byte(text, byte_of_char[a])))
                ++a;
            while (b > a + 1
                   && cfg.trim_right.count(cp_at_byte(text, byte_of_char[b - 1])))
                --b;
            s.s = a;
            s.e = b;
        }
    }

    // Boost probabilities are laid out as [token][category][2]: 0 = max(B,S),
    // 1 = max(I,E).
    ProbView pv;
    pv.tok_byte = &tok_byte;
    pv.probs = &boost_probs;
    pv.byte_of_char = &byte_of_char;
    pv.stride_of_cat = &cfg.stride_of_cat;
    pv.ncat = static_cast<int>(cfg.boost_cats.size());
    const bool have_probs = pv.valid();

    // Merge a promoted range: the reference promotes only when the first
    // overlapping span has a different category (the boost is then swallowed).
    auto promote = [&](int cs, int ce, int catid, bool exact_preferred) {
        for (auto& s : spans) {
            if (!(ce <= s.s || cs >= s.e)) {
                if (s.cat == catid) {
                    if (exact_preferred && cs > s.s && ce <= s.e) {
                        s.s = cs;
                    } else {
                        s.s = std::min(s.s, cs);
                        s.e = std::max(s.e, ce);
                    }
                }
                return;
            }
        }
        spans.push_back({cs, ce, catid, false});
    };

    // ---- 1. dictionary boost merge -------------------------------------
    if (!cfg.trie.empty() && have_probs) {
        cfg.trie.scan(text.data(), text.size(),
                      [&](size_t b, size_t e, int32_t cls) {
            const int cs = char_of_byte[b], ce = char_of_byte[e];
            const int catid = cfg.cats.find(cfg.boost_cats[cls]);
            if (pv.max(cs, ce, catid, 0) < cfg.boost_tau) return;
            promote(cs, ce, catid, false);
        });
    }

    // ---- 1b. morphological form boosts (EMAIL / URL / system names) -----
    for (const auto& fb : cfg.form_boosts) {
        const int catid = cfg.cats.find(cfg.boost_cats[fb.cls]);
        // Windowed scan (bounded_regex.h) keeps regex stack depth bounded
        // and total scan time linear on long repetitive runs.
        for_each_match_bounded(wtext.begin(), wtext.end(), fb.re,
                               [&](size_t mb, size_t me) {
            int cs = static_cast<int>(mb);
            int ce = static_cast<int>(me);
            if (fb.not_pre.ok && cs > 0
                && std::regex_match(wtext.substr(static_cast<size_t>(cs - 1), 1),
                                    fb.not_pre.v))
                return;
            if (fb.exact) {
                int bs = cs;
                std::wsmatch lm;
                if (std::regex_search(wtext.begin() + cs, wtext.begin() + ce, lm,
                                      fb.lead, std::regex_constants::match_continuous))
                    bs = cs + static_cast<int>(lm.length());
                std::wsmatch sm;
                if (!std::regex_search(wtext.begin() + bs, wtext.begin() + ce, sm,
                                       fb.suffix))
                    return;
                if (static_cast<int>(sm.position()) < fb.min_own_chars) return;
                cs = bs;
            }
            if (pv.max(cs, ce, catid, 0) < fb.tau) return;
            promote(cs, ce, catid, /*exact_preferred=*/true);
        });
    }

    // ---- 1c. address right-extension ------------------------------------
    if (cfg.addr_ext_on) {
        const int acat = cfg.cats.find(cfg.boost_cats[cfg.addr_ext_cls]);
        for (auto& s : spans) {
            if (s.cat != acat || s.e >= static_cast<int>(wtext.size())) continue;
            // Anchored at the span end and capped: an extension longer than
            // max_chars is rejected anyway, and the cap bounds the regex
            // recursion. Iterators instead of substr() avoid copying the
            // whole document tail for every address span.
            const auto tail_begin = wtext.begin() + s.e;
            const auto tail_end = wtext.begin()
                + std::min(wtext.size(), static_cast<size_t>(s.e) + kRegexWindow);
            std::wsmatch m;
            if (!std::regex_search(tail_begin, tail_end, m, cfg.addr_ext_re,
                                   std::regex_constants::match_continuous))
                continue;
            const int ne = s.e + static_cast<int>(m.length());
            if (ne <= s.e || ne - s.e > cfg.addr_ext_max) continue;
            if (pv.max(s.e, ne, acat, 1) < cfg.addr_ext_tau) continue;
            s.e = ne;
        }
    }

    // Boosts/extensions move span edges around; restore order once.
    std::sort(spans.begin(), spans.end(), [](const GuardSpan& a, const GuardSpan& b) {
        if (a.s != b.s) return a.s < b.s;
        if (a.e != b.e) return a.e < b.e;
        return a.cat < b.cat;
    });

    // ---- 2. fragment suppression ---------------------------------------
    {
        std::vector<GuardSpan> kept;
        kept.reserve(spans.size());
        for (const auto& s : spans) {
            auto m = cfg.min_span_chars.find(cfg.cats.name(s.cat));
            if (m != cfg.min_span_chars.end() && (s.e - s.s) < m->second) continue;
            kept.push_back(s);
        }
        spans.swap(kept);
    }

    // ---- 3. span boundary cleanup: whitespace + phone country code ------
    {
        const int phone_cat = cfg.cats.find("private_phone");
        for (auto& s : spans) {
            while (s.s < s.e && wspace(wtext[static_cast<size_t>(s.s)])) ++s.s;
            while (s.e > s.s && wspace(wtext[static_cast<size_t>(s.e - 1)])) --s.e;
            if (s.cat == phone_cat && s.s > 0
                && wtext[static_cast<size_t>(s.s - 1)] == L'+')
                --s.s;
        }
    }

    // ---- 4. public service numbers + corporate hotlines ------------------
    if (!cfg.service_numbers.empty() || cfg.post.hotline.ok) {
        std::vector<GuardSpan> kept;
        kept.reserve(spans.size());
        for (const auto& s : spans) {
            bool numeric = false;
            for (int i = s.s; i < s.e && !numeric; ++i)
                if (wdigit(wtext[static_cast<size_t>(i)])) numeric = true;
            if (numeric) {
                int a = s.s, b = s.e;
                while (a > 0 && (wdigit(wtext[static_cast<size_t>(a - 1)])
                                 || wtext[static_cast<size_t>(a - 1)] == L'-'))
                    --a;
                while (b < ncp && (wdigit(wtext[static_cast<size_t>(b)])
                                   || wtext[static_cast<size_t>(b)] == L'-'))
                    ++b;
                // The reference compares the WHOLE expanded run with '-' removed
                // (`text[a:b].replace('-','')`), not just its ASCII part: an
                // address like "…迎宾支路119号" contains the digits 119 but is
                // not the 119 hotline. Filtering to ASCII here dropped every
                // span whose Chinese text happened to contain a service number.
                std::wstring fullw;
                bool ascii = true;
                for (int i = a; i < b; ++i) {
                    const wchar_t c = wtext[static_cast<size_t>(i)];
                    if (c == L'-') continue;
                    if (c >= 128) ascii = false;
                    fullw += c;
                }
                std::string full;
                full.reserve(fullw.size());
                for (wchar_t c : fullw)
                    full += static_cast<char>(c);
                std::wstring grouped;
                for (int i = s.s; i < s.e; ++i) {
                    const wchar_t c = wtext[static_cast<size_t>(i)];
                    if (c != L' ') grouped += c;
                }
                if (ascii && cfg.service_numbers.count(full)) continue;
                if (cfg.post.hotline.ok
                    && std::regex_match(grouped, cfg.post.hotline.v))
                    continue;
            }
            kept.push_back(s);
        }
        spans.swap(kept);
    }

    // ---- 5. public titles + person title guard ---------------------------
    {
        std::vector<GuardSpan> kept;
        kept.reserve(spans.size());
        for (auto s : spans) {
            if (cfg.title_guard_cats.count(cfg.cats.name(s.cat))) {
                const std::wstring pre = sub(wtext, s.s - cfg.title_pre_chars, s.s);
                bool suppress = false;
                const bool field_role =
                    s.s > 0
                    && cfg.post.field_role_chars.find(wtext[static_cast<size_t>(s.s - 1)])
                           != std::wstring::npos;
                if (!field_role) {
                    for (const auto& t : cfg.titles_pre)
                        if (pre.find(utf8_to_wstring(t)) != std::wstring::npos) {
                            suppress = true;
                            break;
                        }
                }
                if (!suppress) {
                    const std::wstring post = sub(wtext, s.e, s.e + cfg.title_post_chars);
                    for (const auto& t : cfg.titles_post) {
                        const std::wstring tw = utf8_to_wstring(t);
                        if (!tw.empty() && post.size() >= tw.size()
                            && post.compare(0, tw.size(), tw) == 0) {
                            suppress = true;
                            break;
                        }
                    }
                }
                if (!suppress && cfg.post.title_guard) {
                    const std::wstring raw = sub(wtext, s.s, s.e);
                    if (cfg.post.small_old.ok
                        && std::regex_match(raw, cfg.post.small_old.v)) {
                        suppress = true;
                    } else {
                        std::wsmatch m;
                        if (std::regex_match(raw, m, cfg.post.title_suffix)) {
                            const std::wstring name = m.size() > 1 ? m[1].str()
                                                                   : std::wstring();
                            if (name.size() <= 1
                                || cfg.post.compound_surnames.count(name)) {
                                suppress = true;
                            } else {
                                s.e = s.s + static_cast<int>(name.size());
                            }
                        }
                    }
                }
                if (suppress) continue;
            }
            kept.push_back(s);
        }
        spans.swap(kept);
    }

    // ---- 6. post rescue + context (policy data in decode_config.json) ----
    if (cfg.post.enabled)
        apply_post_guards(wtext, pv, spans, cfg.post, cfg.cats);

    std::vector<std::tuple<int, int, int>> after;
    after.reserve(spans.size());
    for (const auto& s : spans)
        if (s.e > s.s) after.emplace_back(s.s, s.e, s.cat);
    if (after == before) return false;

    char_ranges = json::array();
    for (const auto& s : spans) {
        if (s.e <= s.s) continue;
        char_ranges.push_back(
            {{"range", {s.s, s.e}}, {"mask", "[" + cfg.cats.name(s.cat) + "]"}});
    }
    return true;
}

}  // namespace pii
