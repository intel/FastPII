// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// decode_post: the post-decode policy layer (see decode_post.h).
//
// Ordered execution stages. Patterns, thresholds, word lists, and category
// mappings are supplied by decode_config.json["post"]:
//
//   rescue()   structural span rescue rules
//   context()  per-span contextual drop/relabel/extend guards
//
// Every document-wide scan goes through for_each_match_bounded() so libstdc++
// regex recursion depth remains bounded on long runs (see bounded_regex.h).
#include "pii/decode_post.h"
#include "pii/bounded_regex.h"

#include <algorithm>
#include <cwctype>
#include <string>

namespace pii {

std::wstring utf8_to_wstring(const std::string& s) {
    std::wstring out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t w = 1;
        if (c < 0x80) { cp = c; w = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; w = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; w = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; w = 4; }
        else { cp = c; w = 1; }
        for (size_t k = 1; k < w && i + k < s.size(); ++k)
            cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        out.push_back(static_cast<wchar_t>(cp));
        i += w;
    }
    return out;
}

namespace {

// ---- small helpers -------------------------------------------------------

inline bool overlaps(int a, int b, int s, int e) { return a < e && s < b; }

inline bool in_cats(const std::vector<int>& cats, int cat) {
    return std::find(cats.begin(), cats.end(), cat) != cats.end();
}

bool has_digit(const std::wstring& s) {
    for (wchar_t c : s)
        if (std::iswdigit(static_cast<wint_t>(c))) return true;
    return false;
}

bool all_digits(const std::wstring& s) {
    if (s.empty()) return false;
    for (wchar_t c : s)
        if (!std::iswdigit(static_cast<wint_t>(c))) return false;
    return true;
}

bool contains_any(const std::wstring& hay, const std::vector<std::wstring>& keys) {
    for (const auto& k : keys)
        if (!k.empty() && hay.find(k) != std::wstring::npos) return true;
    return false;
}

bool starts_with(const std::wstring& s, const std::wstring& p) {
    return !p.empty() && s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

std::wstring sub(const std::wstring& t, int a, int b) {
    if (a < 0) a = 0;
    if (b > static_cast<int>(t.size())) b = static_cast<int>(t.size());
    if (b <= a) return std::wstring();
    return t.substr(static_cast<size_t>(a), static_cast<size_t>(b - a));
}

int wtoi(const std::wstring& s) {
    int v = 0;
    for (wchar_t c : s) {
        if (c < L'0' || c > L'9') break;
        v = v * 10 + static_cast<int>(c - L'0');
    }
    return v;
}

// Anchored match at `pos` (reference re.match(text, pos)).
bool match_at(const std::wstring& t, int pos, const WRegex& re, int max_len,
              size_t* len_out = nullptr, std::wsmatch* out = nullptr) {
    if (!re.ok || pos < 0 || pos >= static_cast<int>(t.size())) return false;
    const auto begin = t.begin() + pos;
    const auto end = t.begin() + std::min<int>(static_cast<int>(t.size()),
                                               pos + std::max(1, max_len));
    std::wsmatch m;
    if (!std::regex_search(begin, end, m, re.v,
                           std::regex_constants::match_continuous))
        return false;
    if (len_out) *len_out = static_cast<size_t>(m.length());
    if (out) *out = m;
    return true;
}

bool search(const std::wstring& t, const WRegex& re) {
    return re.ok && std::regex_search(t, re.v);
}

bool fullmatch(const std::wstring& t, const WRegex& re) {
    return re.ok && std::regex_match(t, re.v);
}

// Leading (?<![...]) split out of the Python pattern by the exporter.
bool excluded_pre(const std::wstring& t, int pos, const WRegex& np) {
    if (!np.ok || pos <= 0) return false;
    return std::regex_match(t.substr(static_cast<size_t>(pos - 1), 1), np.v);
}

bool compile(const std::string& pat, std::wregex& out) {
    // Policy patterns are checkpoint data that gets executed, not just parsed.
    // libstdc++'s regex compiler recurses per branch/atom, so an oversized
    // pattern can exhaust the loading thread's stack during std::wregex
    // construction. Reject patterns longer than kMaxPolicyPatternChars cleanly.
    if (pat.size() > pii::kMaxPolicyPatternChars) return false;
    try {
        out = std::wregex(utf8_to_wstring(pat),
                          std::regex::ECMAScript | std::regex::optimize);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

template <typename F>
void scan(const std::wstring& t, const WRegex& re, F&& cb) {
    if (!re.ok) return;
    for_each_match_bounded_ex(
        t.begin(), t.end(), re.v,
        [&](size_t b, size_t e, const std::wsmatch& m, size_t base) {
            cb(static_cast<int>(b), static_cast<int>(e), m, static_cast<int>(base));
        });
}

// ---- config loading helpers ---------------------------------------------

bool load_rx(const json& j, const char* key, WRegex& out, std::string& err,
             const std::string& where) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_string()) return true;
    const std::string pat = it->get<std::string>();
    if (pat.empty()) return true;
    if (!compile(pat, out.v)) {
        err = where + "." + key + ": bad regex";
        return false;
    }
    out.ok = true;
    return true;
}

std::vector<std::wstring> ws_array(const json& j, const char* key) {
    std::vector<std::wstring> v;
    const auto it = j.find(key);
    if (it == j.end() || !it->is_array()) return v;
    for (const auto& e : *it)
        if (e.is_string()) v.push_back(utf8_to_wstring(e.get<std::string>()));
    return v;
}

std::vector<int> cat_array(const json& j, const char* key, CatTable& cats) {
    std::vector<int> v;
    const auto it = j.find(key);
    if (it == j.end() || !it->is_array()) return v;
    for (const auto& e : *it) {
        if (!e.is_string()) continue;
        const int id = cats.intern(e.get<std::string>());
        if (!in_cats(v, id)) v.push_back(id);
    }
    return v;
}

int cat_of(const json& j, const char* key, CatTable& cats) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_string()) return -1;
    return cats.intern(it->get<std::string>());
}

std::wstring wstr(const json& j, const char* key, const wchar_t* dflt = L"") {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_string()) return dflt;
    return utf8_to_wstring(it->get<std::string>());
}

double num(const json& j, const char* key, double dflt) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number()) return dflt;
    return it->get<double>();
}

bool flag(const json& j, const char* key, bool dflt) {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_boolean()) return dflt;
    return it->get<bool>();
}

// Extend every overlapping span of the target category; mark spans of
// `drop_cats` dropped. Mirrors the reference loops exactly (no break: one
// match may extend a span AND drop another).
bool extend_or_add(std::vector<GuardSpan>& spans, int b, int e, int cat,
                   const std::vector<int>& drop_cats) {
    bool hit = false;
    for (auto& s : spans) {
        if (s.drop || !overlaps(b, e, s.s, s.e)) continue;
        if (s.cat == cat) {
            s.s = std::min(s.s, b);
            s.e = std::max(s.e, e);
            hit = true;
        } else if (in_cats(drop_cats, s.cat)) {
            s.drop = true;
        }
    }
    if (!hit) spans.push_back({b, e, cat, false});
    return hit;
}

// Reference "any(product|project span strictly contains [b,e)) continue".
bool covered_strictly(const std::vector<GuardSpan>& spans, int b, int e,
                      const std::vector<int>& cats) {
    for (const auto& s : spans) {
        if (s.drop || !in_cats(cats, s.cat)) continue;
        if (s.s <= b && s.e >= e && (s.s < b || s.e > e)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// rescue rules (reference _regex_rescue_spans)
// ---------------------------------------------------------------------------

// ① 完整地址链：市+区+…+号/大厦/单元，强词 + 数字 + 弱信号≥tau。
void rescue_address_full(const std::wstring& t, const ProbView& pv,
                         const AddressFullRule& r, std::vector<GuardSpan>& spans) {
    if (r.cat < 0 || !r.re.ok) return;
    scan(t, r.re, [&](int b, int e, const std::wsmatch&, int) {
        if (excluded_pre(t, b, r.not_pre)) return;
        const std::wstring seg = sub(t, b, e);
        if (r.strong.ok && !search(seg, r.strong)) return;
        if (r.require_digit && !has_digit(seg)) return;
        if (match_at(t, e, r.stop, 3)) return;
        if (pv.max(b, e, r.cat, 0) < r.tau) return;
        extend_or_add(spans, b, e, r.cat, r.drop_cats);
    });
}

// ② 多单元枚举（确定性）："北京中海广场M1106;M1108;…单元" 整体一个 address。
void rescue_multi_unit(const std::wstring& t, const MultiUnitRule& r,
                       std::vector<GuardSpan>& spans) {
    if (r.cat < 0 || !r.re.ok) return;
    scan(t, r.re, [&](int b, int e, const std::wsmatch&, int) {
        if (excluded_pre(t, b, r.not_pre)) return;
        extend_or_add(spans, b, e, r.cat, r.drop_cats);
    });
}

// ④ 金额形态：净价/含税允许更低弱信号；百分比/时长/单元号不命中正则。
void rescue_amount(const std::wstring& t, const ProbView& pv, const AmountRule& r,
                   std::vector<GuardSpan>& spans) {
    if (r.cat < 0 || !r.re.ok) return;
    scan(t, r.re, [&](int b, int e, const std::wsmatch&, int) {
        if (excluded_pre(t, b, r.not_pre)) return;
        const std::wstring seg = sub(t, b, e);
        const double tau = fullmatch(seg, r.net_price) ? r.net_tau : r.tau;
        if (pv.max(b, e, r.cat, 0) < tau) return;
        bool hit = false;
        for (auto& s : spans) {
            if (s.drop || !overlaps(b, e, s.s, s.e)) continue;
            if (s.cat == r.cat) {
                s.s = std::min(s.s, b);
                s.e = std::max(s.e, e);
                hit = true;
            }
        }
        if (!hit) spans.push_back({b, e, r.cat, false});
    });
}

// ③ 引号系统/App 名（确定性；微信/公众号语境除外）。
void rescue_quoted_sys(const std::wstring& t, const QuotedSysRule& r,
                       std::vector<GuardSpan>& spans) {
    if (r.cat < 0 || !r.re.ok) return;
    scan(t, r.re, [&](int, int, const std::wsmatch& m, int base) {
        if (m.size() < 2 || !m[1].matched) return;
        const int gs = base + static_cast<int>(m.position(1));
        const int ge = gs + static_cast<int>(m.length(1));
        if (contains_any(sub(t, gs - 18, gs), r.skip_pre)) return;
        for (const auto& s : spans)
            if (!s.drop && overlaps(gs, ge, s.s, s.e)) return;
        spans.push_back({gs, ge, r.cat, false});
    });
}

// ⑤ 英文商标声明：X 是 Y 的注册商标 → X product、Y org，纠正错类。
void rescue_trademark(const std::wstring& t, const ProbView& pv,
                      const TrademarkRule& r, std::vector<GuardSpan>& spans) {
    if (r.prod_cat < 0 || r.org_cat < 0 || !r.re.ok) return;
    scan(t, r.re, [&](int, int, const std::wsmatch& m, int base) {
        if (m.size() < 3 || !m[1].matched || !m[2].matched) return;
        const int ps = base + static_cast<int>(m.position(1));
        const int pe = ps + static_cast<int>(m.length(1));
        const int cs = base + static_cast<int>(m.position(2));
        const int ce = cs + static_cast<int>(m.length(2));
        if (pv.max(ps, pe, r.prod_cat, 0) < r.tau) return;
        for (auto& s : spans) {
            if (s.drop) continue;
            if (overlaps(ps, pe, s.s, s.e)) {
                if (in_cats(r.drop_cats, s.cat)) s.drop = true;
            } else if (ps <= s.s && s.e <= cs && in_cats(r.drop_between, s.cat)) {
                s.drop = true;   // “是”一类碎片
            }
            if (!s.drop && overlaps(cs, ce, s.s, s.e) && in_cats(r.drop_cats, s.cat))
                s.drop = true;
        }
        spans.push_back({ps, pe, r.prod_cat, false});
        spans.push_back({cs, ce, r.org_cat, false});
    });
}

// ⑥ 签订地（上海浦东）人民法院：显式字段 + 地址弱信号≥tau。
void rescue_court_geo(const std::wstring& t, const ProbView& pv,
                      const CourtGeoRule& r, std::vector<GuardSpan>& spans) {
    if (r.cat < 0 || !r.re.ok) return;
    scan(t, r.re, [&](int, int, const std::wsmatch& m, int base) {
        if (m.size() < 2 || !m[1].matched) return;
        const int gs = base + static_cast<int>(m.position(1));
        const int ge = gs + static_cast<int>(m.length(1));
        if (pv.max(gs, ge, r.cat, 0) < r.tau) return;
        for (auto& s : spans)
            if (!s.drop && overlaps(gs, ge, s.s, s.e) && in_cats(r.drop_cats, s.cat))
                s.drop = true;
        spans.push_back({gs, ge, r.cat, false});
    });
}

// ⑦ 知名品牌：商标/品牌/原厂语境按 tau_trademark、品牌+泛产品线按 tau_generic 判别，只标品牌 org。
void rescue_brand(const std::wstring& t, const ProbView& pv, const BrandRule& r,
                  std::vector<GuardSpan>& spans) {
    if (r.cat < 0 || r.values.empty()) return;
    for (const auto& brand : r.values) {
        if (brand.empty()) continue;
        size_t pos = 0;
        while (pos <= t.size()) {
            const size_t at = t.find(brand, pos);
            if (at == std::wstring::npos) break;
            pos = at + brand.size();
            const int bs = static_cast<int>(at);
            const int be = bs + static_cast<int>(brand.size());
            const std::wstring post = sub(t, be, be + 28);
            size_t gen_len = 0;
            if (r.generic.ok) {
                std::wsmatch gm;
                if (std::regex_search(post, gm, r.generic.v,
                                      std::regex_constants::match_continuous))
                    gen_len = static_cast<size_t>(gm.length());
            }
            const bool generic = gen_len > 0;
            // 具体 product/project 边界优先；泛产品线需要重判。
            if (!generic && covered_strictly(spans, bs, be, r.use_cats)) continue;
            const std::wstring ctx = sub(t, bs - 18, bs) + post;
            bool trademark = contains_any(ctx, r.trademark_keys);
            if (!trademark && !r.post_key.empty()
                && post.find(r.post_key) != std::wstring::npos)
                trademark = true;
            for (const auto& p : r.post_prefixes)
                if (starts_with(post, p)) trademark = true;
            if (!generic && !trademark) continue;
            const double tau = trademark ? r.tau_trademark : r.tau_generic;
            if (pv.max(bs, be, r.cat, 0) < tau) continue;
            const int drop_end = be + static_cast<int>(gen_len);
            for (auto& s : spans)
                if (!s.drop && overlaps(bs, drop_end, s.s, s.e)
                    && in_cats(r.drop_cats, s.cat))
                    s.drop = true;
            spans.push_back({bs, be, r.cat, false});
        }
    }
}

// ⑧ 明确型号族：设备/型号语境 + 非银行语境 + product 弱信号≥tau。
void rescue_model_form(const std::wstring& t, const ProbView& pv,
                       const ModelFormRule& r, std::vector<GuardSpan>& spans) {
    if (!r.enabled || r.cat < 0 || !r.re.ok) return;
    bool ctx_ok = false;
    for (const auto& k : r.context_keys)
        if (!k.empty() && t.find(k) != std::wstring::npos) { ctx_ok = true; break; }
    if (!ctx_ok) return;
    for (const auto& k : r.exclude_keys)
        if (!k.empty() && t.find(k) != std::wstring::npos) return;
    scan(t, r.re, [&](int b, int e, const std::wsmatch&, int) {
        if (excluded_pre(t, b, r.not_pre)) return;
        if (pv.max(b, e, r.cat, 0) < r.tau) return;
        for (const auto& s : spans)
            if (!s.drop && s.cat == r.cat && s.s <= b && s.e >= e) return;
        for (auto& s : spans)
            if (!s.drop && overlaps(b, e, s.s, s.e) && in_cats(r.drop_cats, s.cat))
                s.drop = true;
        spans.push_back({b, e, r.cat, false});
    });
}

// ⑨ 文档级“以下简称”映射：解析显式定义，不猜裸简称。
void rescue_alias(const std::wstring& t, const AliasRule& r,
                  std::vector<GuardSpan>& spans) {
    if (!r.enabled) return;
    struct Hit { int fs, fe, as, ae; };
    std::vector<Hit> hits;
    for (const auto& re : r.patterns) {
        scan(t, re, [&](int, int, const std::wsmatch& m, int base) {
            if (m.size() < 3 || !m[1].matched || !m[2].matched) return;
            const int fs0 = base + static_cast<int>(m.position(1));
            const int fe = fs0 + static_cast<int>(m.length(1));
            const int as = base + static_cast<int>(m.position(2));
            const int ae = as + static_cast<int>(m.length(2));
            const std::wstring full = sub(t, fs0, fe);
            const std::wstring alias = sub(t, as, ae);
            if (alias.empty() || r.bad.count(alias) || r.bad.count(full)) return;
            if (search(alias, r.bad_re) || fullmatch(alias, r.city_re)) return;
            if (static_cast<int>(full.size()) < r.min_full) return;
            if (search(full, r.skip_full)) return;
            int lead = 0;
            if (r.lead.ok) {
                std::wsmatch lm;
                if (std::regex_search(full, lm, r.lead.v,
                                      std::regex_constants::match_continuous))
                    lead = static_cast<int>(lm.length());
            }
            hits.push_back({fs0 + lead, fe, as, ae});
        });
    }
    if (hits.empty()) return;

    std::vector<std::pair<int, int>> full_ranges;
    full_ranges.reserve(hits.size());
    for (const auto& h : hits) full_ranges.emplace_back(h.fs, h.fe);

    for (const auto& h : hits) {
        // 全称内的错类碎片清除（保留账号等其他类型）。
        for (auto& s : spans)
            if (!s.drop && overlaps(h.fs, h.fe, s.s, s.e) && in_cats(r.drop_cats, s.cat))
                s.drop = true;
        spans.push_back({h.fs, h.fe, r.cat, false});

        const std::wstring alias = sub(t, h.as, h.ae);
        size_t start = 0;
        while (start <= t.size()) {
            const size_t at = t.find(alias, start);
            if (at == std::wstring::npos) break;
            const int i = static_cast<int>(at);
            const int ie = i + static_cast<int>(alias.size());
            start = at + alias.size();
            // 全称内部的字号不另切。
            bool inside_full = false;
            for (const auto& [f0, f1] : full_ranges)
                if (f0 <= i && ie <= f1) { inside_full = true; break; }
            if (inside_full) continue;
            // 明确 product/project 用途不因定义而强拆。
            if (covered_strictly(spans, i, ie, r.use_cats)) continue;
            for (auto& s : spans)
                if (!s.drop && overlaps(i, ie, s.s, s.e) && in_cats(r.drop_cats, s.cat))
                    s.drop = true;
            spans.push_back({i, ie, r.cat, false});
        }
    }
}

// ⑨b 高置信交易句式：从X采购 / 协助X梳理 / 请与X确认 → X org。
void rescue_party_frame(const std::wstring& t, const PartyFrameRule& r,
                        std::vector<GuardSpan>& spans) {
    if (!r.enabled) return;
    for (const auto& re : r.patterns) {
        scan(t, re, [&](int, int, const std::wsmatch& m, int base) {
            if (m.size() < 2 || !m[1].matched) return;
            const int bs = base + static_cast<int>(m.position(1));
            const int be = bs + static_cast<int>(m.length(1));
            const std::wstring alias = sub(t, bs, be);
            if (r.bad.count(alias) || search(alias, r.bad_re)
                || fullmatch(alias, r.city_re))
                return;
            if (covered_strictly(spans, bs, be, r.use_cats)) return;
            for (auto& s : spans)
                if (!s.drop && overlaps(bs, be, s.s, s.e) && in_cats(r.drop_cats, s.cat))
                    s.drop = true;
            spans.push_back({bs, be, r.cat, false});
        });
    }
}

// ---------------------------------------------------------------------------
// context guards (reference _context_guards)
// ---------------------------------------------------------------------------
void context_guards(const std::wstring& t, const ContextRules& k,
                    const std::vector<GuardSpan>& in, std::vector<GuardSpan>& out) {
    out.clear();
    out.reserve(in.size());
    const int n = static_cast<int>(t.size());

    for (const auto& sp : in) {
        int s = sp.s, e = sp.e;
        const int L = sp.cat;
        std::wstring raw = sub(t, s, e);

        // G-1 工具包右延：SDK/软件/工具/开发 + 工具包/开发包/包
        if (L == k.cat_product && k.tool_suffix) {
            if (search(raw, k.tool_raw)) {
                size_t mlen = 0;
                if (match_at(t, e, k.tool_ext, 3, &mlen) && mlen > 0) {
                    e += static_cast<int>(mlen);
                    raw = sub(t, s, e);
                }
            }
        }

        // G-2 普通词/日文碎片不得作人名
        if (L == k.cat_person) {
            const std::wstring ctx = sub(t, s - 24, e + 24);
            bool drop = false;
            for (const auto& phrase : k.person_drop_substrings)
                if (!raw.empty() && phrase.find(raw) != std::wstring::npos) { drop = true; break; }
            if (!drop) {
                for (const auto& [w, need] : k.person_special)
                    if (raw == w && ctx.find(need) != std::wstring::npos) { drop = true; break; }
            }
            if (!drop && k.person_drop_words.count(raw)) drop = true;
            if (!drop && fullmatch(raw, k.numeral)
                && contains_any(ctx, k.numeral_keys)) drop = true;
            if (!drop) {
                for (wchar_t c : raw)
                    if (c >= 0xE000 && c <= 0xF8FF) { drop = true; break; }
            }
            if (!drop && search(ctx, k.jp_kana)
                && !contains_any(ctx, k.jp_anchors)) drop = true;
            if (drop) continue;
        }

        // G-3 法律语境的国家名不是地址；独立的“示范区/开发区/保税区”不是地址
        if (L == k.cat_address && raw == k.legal_word) {
            const std::wstring ctx = sub(t, s - 24, e + 24);
            if (contains_any(ctx, k.legal_keys)) continue;
        }
        if (L == k.cat_address && k.region_only.count(raw)) continue;
        // 字母数字型号/代号不是地址；含明确楼栋/单元等地址尾件时保留。
        if (L == k.cat_address && search(raw, k.code_letter) && search(raw, k.code_digit)
            && !search(raw, k.code_addr))
            continue;

        // 软件裸版本号
        if (L == k.cat_product && fullmatch(raw, k.version)) {
            if (contains_any(sub(t, s - 10, s), k.version_keys)) continue;
        }

        // G-4 org：字段标签、介词、不平衡括号；地址字段按语义改回 address
        if (L == k.cat_org) {
            for (const auto& prefix : k.org_prefixes) {
                if (starts_with(raw, prefix)
                    && static_cast<int>(raw.size()) > static_cast<int>(prefix.size()) + 1) {
                    s += static_cast<int>(prefix.size());
                    raw = sub(t, s, e);
                    break;
                }
            }
            if (k.left_trim_ch1 && !raw.empty() && raw[0] == k.left_trim_ch1
                && sub(t, s - 2, s) == k.left_trim_pre1) {
                s += 1;
            } else if (k.left_trim_ch2 && !raw.empty() && raw[0] == k.left_trim_ch2
                       && sub(t, s - 2, s) == k.left_trim_pre2) {
                s += 1;
            }
            raw = sub(t, s, e);
            while (e > s + 2) {
                raw = sub(t, s, e);
                bool cut = false;
                for (const auto& [open, close] : k.bracket_pairs) {
                    if (raw.back() != close) continue;
                    const auto opens = std::count(raw.begin(), raw.end(), open);
                    const auto closes = std::count(raw.begin(), raw.end(), close);
                    if (closes > opens) { cut = true; break; }
                }
                if (!cut && !k.trailing_name_follow.empty()
                    && raw.size() >= k.trailing_name_follow.size()
                    && raw.compare(raw.size() - k.trailing_name_follow.size(),
                                   k.trailing_name_follow.size(),
                                   k.trailing_name_follow) == 0
                    && e < n && t[static_cast<size_t>(e)] == L'下')
                    cut = true;
                if (!cut) break;
                --e;
            }
            raw = sub(t, s, e);
            const std::wstring pre = sub(t, s - 16, s);
            if (search(pre, k.addr_field_pre) && search(raw, k.addr_field_raw)
                && !search(raw, k.addr_field_excl)) {
                out.push_back({s, e, k.cat_address, false});
                continue;
            }
        }

        // G-5 银行账号字段中的纯数字不得因长度像电话而错分
        if (L == k.cat_phone && all_digits(raw)
            && static_cast<int>(raw.size()) >= k.acct_min && k.acct_cat >= 0) {
            if (search(sub(t, s - 24, s), k.acct_pre)) {
                out.push_back({s, e, k.acct_cat, false});
                continue;
            }
        }

        // G-6 章节引用不是项目；工程任务不是产品；倒序日期区间无效
        if (L == k.cat_project && search(raw, k.project_chapter)) continue;
        if (L == k.cat_product && !k.eng_keyword.empty()
            && raw.find(k.eng_keyword) != std::wstring::npos
            && !search(raw, k.eng_excl) && !search(raw, k.eng_suffix)
            && k.eng_cat >= 0) {
            out.push_back({s, e, k.eng_cat, false});
            continue;
        }
        if (L == k.cat_date && k.date_range.ok) {
            std::wsmatch dm;
            if (std::regex_search(raw, dm, k.date_range.v) && dm.size() >= 7) {
                const int y1 = wtoi(dm[1].str()), m1 = wtoi(dm[2].str()), d1 = wtoi(dm[3].str());
                const int y2 = wtoi(dm[4].str()), m2 = wtoi(dm[5].str()), d2 = wtoi(dm[6].str());
                if (std::make_tuple(y2, m2, d2) < std::make_tuple(y1, m1, d1)) continue;
            }
        }

        // G0 单元号不是金额（"1106单元"中的"元"是房屋单元）
        if (L == k.cat_amount && search(raw, k.amount_unit)) continue;

        // G2 短地址续写：短 address span 后跟含数字的地址链 → 延伸
        if (L == k.cat_address && k.short_addr.on
            && e - s <= k.short_addr.max_chars) {
            const auto begin = t.begin() + e;
            const auto end = t.begin() + std::min(n, e + 256);
            std::wsmatch m;
            if (std::regex_search(begin, end, m, k.short_addr.chain.v,
                                  std::regex_constants::match_continuous)
                && static_cast<int>(m.length()) >= k.short_addr.min_len
                && (!k.short_addr.require_digit || has_digit(m.str()))) {
                const int me = e + static_cast<int>(m.length());
                if (!match_at(t, me, k.short_addr.stop, 3)) {
                    e = me;
                    raw = sub(t, s, e);
                }
            }
        }

        // G1 法院/仲裁委语境：机构名不标；有签订地锚点时截出地名照标
        if (L == k.cat_org || L == k.cat_address) {
            bool court_tail = k.court.on && match_at(t, e, k.court.tail, 10);
            const bool court_self = k.court.on && L == k.cat_org
                                    && search(raw, k.court.self);
            if (!court_tail && k.court.on && L == k.cat_org
                && search(raw, k.court.partial_raw))
                court_tail = match_at(t, e, k.court.partial_tail, 6);
            if (court_tail || court_self) {
                const bool anchor = contains_any(sub(t, s - 25, s), k.court.anchors);
                if (anchor) {
                    std::wsmatch gm;
                    if (std::regex_search(raw, gm, k.court.geo_extract.v)
                        && fullmatch(gm.str(0), k.court.geo_only)) {
                        out.push_back({s + static_cast<int>(gm.position(0)),
                                       s + static_cast<int>(gm.position(0) + gm.length(0)),
                                       k.cat_address, false});
                    }
                    continue;
                }
                if (L == k.cat_org) continue;          // 法院/仲裁委机构名不标
                if (fullmatch(raw, k.court.geo_only)) continue;  // 法院语境裸城市不标
            }
        }

        // G3 微信公众号：英文 ID → account；中文名称不标
        if (k.wechat.on && in_cats(k.wechat.cats, L)) {
            if (contains_any(sub(t, s - 18, s), k.wechat.pre_keys)) {
                if (fullmatch(raw, k.wechat.id))
                    out.push_back({s, e, k.wechat.account_cat, false});
                continue;
            }
        }

        // G4 银行名左延（人民银行公权引用除外）
        if (L == k.cat_org && k.bank.on
            && contains_any(sub(t, s - 8, e + 8), k.bank.keys)) {
            // 行名头：中国XX银行…
            {
                const std::wstring pre = sub(t, s - 16, s);
                std::wsmatch m;
                if (std::regex_search(pre, m, k.bank.prefix.v))
                    s -= static_cast<int>(pre.size() - static_cast<size_t>(m.position()));
            }
            raw = sub(t, s, e);
            const std::wstring near = sub(t, s - 4, e + 4);
            if ((k.bank.exclude.empty()
                 || near.find(k.bank.exclude) == std::wstring::npos)
                && search(raw, k.bank.suffix)) {
                const std::wstring pre2 = sub(t, s - 14, s);
                std::wsmatch m2;
                bool found = false;
                for (const auto& rx : k.bank.pre) {
                    if (std::regex_search(pre2, m2, rx.v)) { found = true; break; }
                }
                if (found && m2.size() >= 2) {
                    const std::wstring geo = m2.str(1);
                    if (static_cast<int>(geo.size()) <= k.bank.geo_max
                        && !search(geo, k.bank.geo_bad))
                        s -= static_cast<int>(geo.size());
                }
            }
        }

        out.push_back({s, e, L, false});
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// probabilities
// ---------------------------------------------------------------------------

float ProbView::max(int cs, int ce, int cat, int which) const {
    if (!valid() || cat < 0 || cat >= static_cast<int>(stride_of_cat->size())) return 0.f;
    const int stride_cat = (*stride_of_cat)[static_cast<size_t>(cat)];
    if (stride_cat < 0 || cs >= ce) return 0.f;
    const auto& bc = *byte_of_char;
    if (cs < 0 || ce >= static_cast<int>(bc.size())) return 0.f;
    const size_t bs = static_cast<size_t>(bc[cs]);
    const size_t be = static_cast<size_t>(bc[ce]);
    const auto& tb = *tok_byte;
    size_t k = std::upper_bound(tb.begin(), tb.end(), bs) - tb.begin();
    k = k > 0 ? k - 1 : 0;
    const int stride = 2 * ncat;
    float p = 0.f;
    for (; k + 1 < tb.size(); ++k) {
        const size_t a = tb[k], z = tb[k + 1];
        if (be <= a) break;
        if (z <= a) continue;
        if (z > bs)
            p = std::max(p, (*probs)[k * static_cast<size_t>(stride)
                                     + static_cast<size_t>(2 * stride_cat + which)]);
    }
    return p;
}

// ---------------------------------------------------------------------------
// config
// ---------------------------------------------------------------------------

bool load_post_config(const json& post, CatTable& cats, PostConfig& out,
                      std::string& err) {
    if (!post.is_object()) return true;
    PostConfig c;

    // Canonical roles the context guards compare against.
    if (post.contains("categories") && post["categories"].is_object()) {
        const json& j = post["categories"];
        auto get = [&](const char* k) {
            const auto it = j.find(k);
            if (it == j.end() || !it->is_string()) return -1;
            return cats.find(it->get<std::string>());
        };
        c.ctx.cat_person = get("person");
        c.ctx.cat_address = get("address");
        c.ctx.cat_date = get("date");
        c.ctx.cat_phone = get("phone");
        c.ctx.cat_org = get("org");
        c.ctx.cat_product = get("product");
        c.ctx.cat_project = get("project");
        c.ctx.cat_amount = get("amount");
    }

    c.phone_plus = flag(post, "phone_plus", false);
    if (!load_rx(post, "hotline_pattern", c.hotline, err, "post")) return false;

    // ---- person titles ---------------------------------------------------
    if (post.contains("person_title") && post["person_title"].is_object()) {
        const json& pt = post["person_title"];
        if (pt.contains("suffix") && pt["suffix"].is_string()
            && compile(pt["suffix"].get<std::string>(), c.title_suffix))
            c.title_guard = true;
        else if (pt.contains("suffix") && pt["suffix"].is_string()) {
            err = "post.person_title.suffix: bad regex";
            return false;
        }
        for (const auto& s : pt.value("compound_surnames", json::array()))
            if (s.is_string()) c.compound_surnames.insert(utf8_to_wstring(s));
        if (!load_rx(pt, "small_old", c.small_old, err, "post.person_title"))
            return false;
        c.field_role_chars = wstr(pt, "field_role_chars");
    }

    // ---- rescue ----------------------------------------------------------
    if (post.contains("rescue") && post["rescue"].is_object()) {
        const json& r = post["rescue"];

        if (r.contains("address_full") && r["address_full"].is_object()) {
            const json& e = r["address_full"];
            c.addr_full.cat = cat_of(e, "category", cats);
            c.addr_full.drop_cats = cat_array(e, "drop_categories", cats);
            if (!load_rx(e, "pattern", c.addr_full.re, err, "post.rescue.address_full") ||
                !load_rx(e, "not_pre", c.addr_full.not_pre, err, "post.rescue.address_full") ||
                !load_rx(e, "strong", c.addr_full.strong, err, "post.rescue.address_full") ||
                !load_rx(e, "stop", c.addr_full.stop, err, "post.rescue.address_full"))
                return false;
            c.addr_full.require_digit = flag(e, "require_digit", false);
            c.addr_full.tau = num(e, "tau", 0.03);
        }

        if (r.contains("multi_unit") && r["multi_unit"].is_object()) {
            const json& e = r["multi_unit"];
            c.multi_unit.cat = cat_of(e, "category", cats);
            c.multi_unit.drop_cats = cat_array(e, "drop_categories", cats);
            if (!load_rx(e, "pattern", c.multi_unit.re, err, "post.rescue.multi_unit") ||
                !load_rx(e, "not_pre", c.multi_unit.not_pre, err, "post.rescue.multi_unit"))
                return false;
        }

        if (r.contains("amount") && r["amount"].is_object()) {
            const json& e = r["amount"];
            c.amount.cat = cat_of(e, "category", cats);
            if (!load_rx(e, "pattern", c.amount.re, err, "post.rescue.amount") ||
                !load_rx(e, "not_pre", c.amount.not_pre, err, "post.rescue.amount") ||
                !load_rx(e, "net_price", c.amount.net_price, err, "post.rescue.amount"))
                return false;
            c.amount.tau = num(e, "tau", 0.03);
            c.amount.net_tau = num(e, "net_price_tau", 0.02);
        }

        if (r.contains("quoted_sys") && r["quoted_sys"].is_object()) {
            const json& e = r["quoted_sys"];
            c.quoted_sys.cat = cat_of(e, "category", cats);
            if (!load_rx(e, "pattern", c.quoted_sys.re, err, "post.rescue.quoted_sys"))
                return false;
            c.quoted_sys.skip_pre = ws_array(e, "skip_pre_keys");
        }

        if (r.contains("trademark") && r["trademark"].is_object()) {
            const json& e = r["trademark"];
            c.trademark.prod_cat = cat_of(e, "category", cats);
            c.trademark.org_cat = cat_of(e, "org_category", cats);
            c.trademark.drop_cats = cat_array(e, "drop_categories", cats);
            c.trademark.drop_between = cat_array(e, "drop_between_categories", cats);
            if (!load_rx(e, "pattern", c.trademark.re, err, "post.rescue.trademark"))
                return false;
            c.trademark.tau = num(e, "tau", 0.03);
        }

        if (r.contains("court_geo") && r["court_geo"].is_object()) {
            const json& e = r["court_geo"];
            c.court_geo.cat = cat_of(e, "category", cats);
            c.court_geo.drop_cats = cat_array(e, "drop_categories", cats);
            if (!load_rx(e, "pattern", c.court_geo.re, err, "post.rescue.court_geo"))
                return false;
            c.court_geo.tau = num(e, "tau", 0.003);
        }

        if (r.contains("brand") && r["brand"].is_object()) {
            const json& e = r["brand"];
            c.brand.cat = cat_of(e, "category", cats);
            c.brand.drop_cats = cat_array(e, "drop_categories", cats);
            c.brand.use_cats = cat_array(e, "use_categories", cats);
            c.brand.values = ws_array(e, "values");
            std::sort(c.brand.values.begin(), c.brand.values.end(),
                      [](const std::wstring& a, const std::wstring& b) {
                          return a.size() > b.size();
                      });
            if (!load_rx(e, "generic", c.brand.generic, err, "post.rescue.brand"))
                return false;
            c.brand.trademark_keys = ws_array(e, "trademark_keys");
            c.brand.post_key = wstr(e, "post_key");
            c.brand.post_prefixes = ws_array(e, "post_prefixes");
            c.brand.tau_trademark = num(e, "tau_trademark", 0.005);
            c.brand.tau_generic = num(e, "tau_generic", 0.03);
        }

        if (r.contains("model_form") && r["model_form"].is_object()) {
            const json& e = r["model_form"];
            c.model_form.cat = cat_of(e, "category", cats);
            c.model_form.drop_cats = cat_array(e, "drop_categories", cats);
            if (!load_rx(e, "pattern", c.model_form.re, err, "post.rescue.model_form") ||
                !load_rx(e, "not_pre", c.model_form.not_pre, err, "post.rescue.model_form"))
                return false;
            c.model_form.context_keys = ws_array(e, "context_keys");
            c.model_form.exclude_keys = ws_array(e, "exclude_keys");
            c.model_form.tau = num(e, "tau", 0.001);
            c.model_form.enabled = flag(e, "enabled", true);
        }

        if (r.contains("alias") && r["alias"].is_object()) {
            const json& e = r["alias"];
            c.alias.cat = cat_of(e, "category", cats);
            c.alias.drop_cats = cat_array(e, "drop_categories", cats);
            c.alias.use_cats = cat_array(e, "use_categories", cats);
            if (e.contains("patterns") && e["patterns"].is_array()) {
                for (const auto& p : e["patterns"]) {
                    if (!p.is_string()) continue;
                    WRegex re;
                    if (!compile(p.get<std::string>(), re.v)) {
                        err = "post.rescue.alias.patterns: bad regex";
                        return false;
                    }
                    re.ok = true;
                    c.alias.patterns.push_back(re);
                }
            }
            if (!load_rx(e, "lead", c.alias.lead, err, "post.rescue.alias") ||
                !load_rx(e, "bad_pattern", c.alias.bad_re, err, "post.rescue.alias") ||
                !load_rx(e, "city_pattern", c.alias.city_re, err, "post.rescue.alias") ||
                !load_rx(e, "skip_full_pattern", c.alias.skip_full, err,
                         "post.rescue.alias"))
                return false;
            for (const auto& b : ws_array(e, "bad")) c.alias.bad.insert(b);
            if (e.contains("min_full_chars") && e["min_full_chars"].is_number_integer())
                c.alias.min_full = e["min_full_chars"].get<int>();
            c.alias.enabled = c.alias.cat >= 0 && !c.alias.patterns.empty()
                              && flag(e, "enabled", true);
        }

        if (r.contains("party_frame") && r["party_frame"].is_object()) {
            const json& e = r["party_frame"];
            c.party.cat = cat_of(e, "category", cats);
            c.party.drop_cats = cat_array(e, "drop_categories", cats);
            c.party.use_cats = cat_array(e, "use_categories", cats);
            if (e.contains("patterns") && e["patterns"].is_array()) {
                for (const auto& p : e["patterns"]) {
                    if (!p.is_string()) continue;
                    WRegex re;
                    if (!compile(p.get<std::string>(), re.v)) {
                        err = "post.rescue.party_frame.patterns: bad regex";
                        return false;
                    }
                    re.ok = true;
                    c.party.patterns.push_back(re);
                }
            }
            if (!load_rx(e, "bad_pattern", c.party.bad_re, err, "post.rescue.party_frame") ||
                !load_rx(e, "city_pattern", c.party.city_re, err, "post.rescue.party_frame"))
                return false;
            for (const auto& b : ws_array(e, "bad")) c.party.bad.insert(b);
            c.party.enabled = c.party.cat >= 0 && !c.party.patterns.empty()
                              && flag(e, "enabled", true);
        }
    }

    // ---- context ---------------------------------------------------------
    if (post.contains("context") && post["context"].is_object()) {
        const json& x = post["context"];
        ContextRules& k = c.ctx;

        if (x.contains("tool_suffix") && x["tool_suffix"].is_object()) {
            const json& e = x["tool_suffix"];
            if (!load_rx(e, "raw_suffix", k.tool_raw, err, "post.context.tool_suffix") ||
                !load_rx(e, "extend", k.tool_ext, err, "post.context.tool_suffix"))
                return false;
            k.tool_suffix = true;
        }

        k.person_drop_substrings = ws_array(x, "person_drop_substrings");
        for (const auto& w : ws_array(x, "person_drop_words")) k.person_drop_words.insert(w);
        if (x.contains("person_special") && x["person_special"].is_array()) {
            for (const auto& p : x["person_special"]) {
                if (p.is_array() && p.size() == 2 && p[0].is_string() && p[1].is_string())
                    k.person_special.emplace_back(utf8_to_wstring(p[0].get<std::string>()),
                                                  utf8_to_wstring(p[1].get<std::string>()));
            }
        }
        if (!load_rx(x, "person_jp_kana", k.jp_kana, err, "post.context") ||
            !load_rx(x, "person_numeral", k.numeral, err, "post.context"))
            return false;
        k.jp_anchors = ws_array(x, "person_jp_anchors");
        k.numeral_keys = ws_array(x, "person_numeral_keys");

        if (x.contains("address_legal") && x["address_legal"].is_object()) {
            k.legal_word = wstr(x["address_legal"], "word");
            k.legal_keys = ws_array(x["address_legal"], "keys");
        }
        for (const auto& w : ws_array(x, "address_region_only")) k.region_only.insert(w);
        if (x.contains("address_code") && x["address_code"].is_object()) {
            const json& e = x["address_code"];
            if (!load_rx(e, "letter", k.code_letter, err, "post.context.address_code") ||
                !load_rx(e, "digit", k.code_digit, err, "post.context.address_code") ||
                !load_rx(e, "addr", k.code_addr, err, "post.context.address_code"))
                return false;
        }
        if (x.contains("product_version") && x["product_version"].is_object()) {
            const json& e = x["product_version"];
            if (!load_rx(e, "pattern", k.version, err, "post.context.product_version"))
                return false;
            k.version_keys = ws_array(e, "pre_keys");
        }

        k.org_prefixes = ws_array(x, "org_field_prefixes");
        if (x.contains("org_bracket_pairs") && x["org_bracket_pairs"].is_array()) {
            for (const auto& p : x["org_bracket_pairs"]) {
                if (p.is_array() && p.size() == 2 && p[0].is_string() && p[1].is_string()) {
                    const std::wstring a = utf8_to_wstring(p[0].get<std::string>());
                    const std::wstring b = utf8_to_wstring(p[1].get<std::string>());
                    if (a.size() == 1 && b.size() == 1)
                        k.bracket_pairs.emplace_back(a[0], b[0]);
                }
            }
        }
        k.trailing_name_follow = wstr(x, "org_trailing_name_follow");
        if (x.contains("org_left_trim") && x["org_left_trim"].is_object()) {
            k.left_trim_pre1 = wstr(x["org_left_trim"], "pre_char");
            const std::wstring ch = wstr(x["org_left_trim"], "char");
            k.left_trim_ch1 = ch.empty() ? 0 : ch[0];
        }
        if (x.contains("org_left_trim_2") && x["org_left_trim_2"].is_object()) {
            k.left_trim_pre2 = wstr(x["org_left_trim_2"], "pre_char");
            const std::wstring ch = wstr(x["org_left_trim_2"], "char");
            k.left_trim_ch2 = ch.empty() ? 0 : ch[0];
        }
        if (x.contains("address_field") && x["address_field"].is_object()) {
            const json& e = x["address_field"];
            if (!load_rx(e, "pre", k.addr_field_pre, err, "post.context.address_field") ||
                !load_rx(e, "raw", k.addr_field_raw, err, "post.context.address_field") ||
                !load_rx(e, "exclude_suffix", k.addr_field_excl, err,
                         "post.context.address_field"))
                return false;
        }
        if (x.contains("account_field") && x["account_field"].is_object()) {
            const json& e = x["account_field"];
            if (!load_rx(e, "pre", k.acct_pre, err, "post.context.account_field"))
                return false;
            if (e.contains("min_digits") && e["min_digits"].is_number_integer())
                k.acct_min = e["min_digits"].get<int>();
            k.acct_cat = cat_of(e, "category", cats);
        }
        if (!load_rx(x, "project_chapter", k.project_chapter, err, "post.context"))
            return false;
        if (x.contains("product_engineering") && x["product_engineering"].is_object()) {
            const json& e = x["product_engineering"];
            k.eng_keyword = wstr(e, "keyword");
            if (!load_rx(e, "exclude_suffix", k.eng_excl, err,
                         "post.context.product_engineering") ||
                !load_rx(e, "product_suffix", k.eng_suffix, err,
                         "post.context.product_engineering"))
                return false;
            k.eng_cat = cat_of(e, "category", cats);
        }
        if (x.contains("date_range") && x["date_range"].is_object()) {
            if (!load_rx(x["date_range"], "pattern", k.date_range, err,
                         "post.context.date_range"))
                return false;
        }
        if (!load_rx(x, "amount_unit_suffix", k.amount_unit, err, "post.context"))
            return false;

        if (x.contains("short_address") && x["short_address"].is_object()) {
            const json& e = x["short_address"];
            ShortAddrRule& s = k.short_addr;
            s.max_chars = static_cast<int>(num(e, "max_chars", 10));
            s.min_len = static_cast<int>(num(e, "min_len", 6));
            s.require_digit = flag(e, "require_digit", true);
            if (!load_rx(e, "chain", s.chain, err, "post.context.short_address") ||
                !load_rx(e, "stop", s.stop, err, "post.context.short_address"))
                return false;
            s.on = true;
        }
        if (x.contains("court") && x["court"].is_object()) {
            const json& e = x["court"];
            CourtRule& s = k.court;
            if (!load_rx(e, "tail", s.tail, err, "post.context.court") ||
                !load_rx(e, "self", s.self, err, "post.context.court") ||
                !load_rx(e, "geo_only", s.geo_only, err, "post.context.court") ||
                !load_rx(e, "geo_extract", s.geo_extract, err, "post.context.court") ||
                !load_rx(e, "partial_tail", s.partial_tail, err, "post.context.court") ||
                !load_rx(e, "partial_raw", s.partial_raw, err, "post.context.court"))
                return false;
            s.anchors = ws_array(e, "anchors");
            s.on = true;
        }
        if (x.contains("wechat") && x["wechat"].is_object()) {
            const json& e = x["wechat"];
            WechatRule& s = k.wechat;
            s.pre_keys = ws_array(e, "pre_keys");
            if (!load_rx(e, "id", s.id, err, "post.context.wechat")) return false;
            s.cats = cat_array(e, "cats", cats);
            s.account_cat = cat_of(e, "account_category", cats);
            s.on = s.account_cat >= 0 && !s.cats.empty();
        }
        if (x.contains("bank") && x["bank"].is_object()) {
            const json& e = x["bank"];
            BankRule& s = k.bank;
            s.keys = ws_array(e, "keys");
            if (!load_rx(e, "prefix", s.prefix, err, "post.context.bank") ||
                !load_rx(e, "suffix", s.suffix, err, "post.context.bank") ||
                !load_rx(e, "geo_bad", s.geo_bad, err, "post.context.bank"))
                return false;
            s.exclude = wstr(e, "exclude");
            s.geo_max = static_cast<int>(num(e, "geo_max", 4));
            if (e.contains("pre_patterns") && e["pre_patterns"].is_array()) {
                for (const auto& p : e["pre_patterns"]) {
                    if (!p.is_string()) continue;
                    WRegex re;
                    if (!compile(p.get<std::string>(), re.v)) {
                        err = "post.context.bank.pre_patterns: bad regex";
                        return false;
                    }
                    re.ok = true;
                    s.pre.push_back(re);
                }
            }
            s.on = !s.keys.empty() && !s.pre.empty() && s.prefix.ok;
        }
    }

    c.enabled = c.phone_plus || c.hotline.ok || c.title_guard
             || c.addr_full.cat >= 0 || c.multi_unit.cat >= 0 || c.amount.cat >= 0
             || c.quoted_sys.cat >= 0 || c.trademark.prod_cat >= 0
             || c.court_geo.cat >= 0 || c.brand.cat >= 0 || c.model_form.cat >= 0
             || c.alias.enabled || c.party.enabled
             || c.ctx.tool_suffix || c.ctx.short_addr.on || c.ctx.court.on
             || c.ctx.wechat.on || c.ctx.bank.on || c.ctx.date_range.ok
             || c.ctx.amount_unit.ok || !c.ctx.person_drop_words.empty()
             || !c.ctx.org_prefixes.empty();
    out = std::move(c);
    return true;
}

// ---------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------

void apply_post_guards(const std::wstring& text, const ProbView& pv,
                       std::vector<GuardSpan>& spans, const PostConfig& cfg,
                       const CatTable& cats) {
    (void)cats;
    if (!cfg.enabled) return;
    rescue_address_full(text, pv, cfg.addr_full, spans);   // ①
    rescue_multi_unit(text, cfg.multi_unit, spans);        // ②
    rescue_amount(text, pv, cfg.amount, spans);            // ④
    rescue_quoted_sys(text, cfg.quoted_sys, spans);        // ③
    rescue_trademark(text, pv, cfg.trademark, spans);      // ⑤
    rescue_court_geo(text, pv, cfg.court_geo, spans);      // ⑥
    rescue_brand(text, pv, cfg.brand, spans);              // ⑦
    rescue_model_form(text, pv, cfg.model_form, spans);    // ⑧
    rescue_alias(text, cfg.alias, spans);                  // ⑨
    rescue_party_frame(text, cfg.party, spans);            // ⑨b

    std::vector<GuardSpan> kept;
    kept.reserve(spans.size());
    for (const auto& s : spans)
        if (!s.drop) kept.push_back(s);

    std::vector<GuardSpan> guarded;
    context_guards(text, cfg.ctx, kept, guarded);
    spans.swap(guarded);
}

}  // namespace pii
