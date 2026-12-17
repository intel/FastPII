// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "postprocess.h"

#include "pii/bounded_regex.h"

#include <algorithm>
#include <tuple>

namespace pii::server {
json decode_spans(const std::vector<int32_t>& labels,
                         const json& id2label) {
    json spans = json::array();
    std::string cur;          // open span type ("" = none)
    int start = -1;

    auto close = [&](int end) {
        if (!cur.empty())
            spans.push_back({{"label", cur}, {"start", start}, {"end", end}, {"text", ""}});
        cur.clear();
        start = -1;
    };

    for (size_t i = 0; i < labels.size(); ++i) {
        const int pos = static_cast<int>(i);
        auto it = id2label.find(std::to_string(labels[i]));
        const std::string name = it != id2label.end() && it->is_string()
            ? it->get<std::string>() : std::string("O");
        const char tag = name.size() > 2 && name[1] == '-' ? name[0] : 'O';
        const std::string type = tag == 'O' ? std::string() : name.substr(2);

        if (tag == 'B' || tag == 'S') {
            close(pos);
            cur = type;
            start = pos;
            if (tag == 'S') close(pos + 1);
        } else if (tag == 'I' || tag == 'E') {
            if (cur != type) {
                close(pos);
                cur = type;
                start = pos;
            }
            if (tag == 'E') close(pos + 1);
        } else {
            close(pos);
        }
    }
    close(static_cast<int>(labels.size()));
    return spans;
}

std::string label_category(const std::string& name) {
    auto pos = name.find('-');
    return pos != std::string::npos ? name.substr(pos + 1) : (name == "O" ? "" : name);
}

int apply_label_whitelist(const std::map<int32_t, std::string>& label_names,
                          const std::set<std::string>& whitelist,
                          std::vector<int32_t>& labels) {
    if (whitelist.empty()) return 0;
    int n = 0;
    for (auto& l : labels) {
        if (l == 0) continue;
        auto it = label_names.find(l);
        if (it == label_names.end()) continue;
        std::string cat = label_category(it->second);
        if (cat.empty()) continue;
        if (!whitelist.count(cat)) {
            l = 0;
            ++n;
        }
    }
    return n;
}

json merge_spans(const json& spans) {
    static const std::set<std::string> crypto = {
        "BITCOINADDRESS", "ETHEREUMADDRESS", "LITECOINADDRESS"};
    auto in_family = [&](const std::string& cat) {
        return crypto.count(cat) > 0;
    };
    json out = json::array();
    for (const auto& s : spans) {
        std::string cat = s["label"].get<std::string>();
        if (!out.empty()) {
            json& last = out[out.size() - 1];
            int gap = s["start"].get<int>() - last["end"].get<int>();
            std::string last_cat = last["label"].get<std::string>();
            bool same = (cat == last_cat);
            bool fam = same || (in_family(cat) && in_family(last_cat));
            if (fam && gap <= 1) {
                last["end"] = s["end"];
                continue;
            }
        }
        out.push_back(s);
    }
    return out;
}

std::vector<int32_t> utf8_char_of_byte(const std::string& text) {
    std::vector<int32_t> t(text.size() + 1);
    int32_t n = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        t[i] = n;
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) ++n;
    }
    t[text.size()] = n;
    // A continuation byte maps to the codepoint it belongs to; boundaries
    // (lead bytes and the end) map to the count before them, as before.
    return t;
}

std::vector<Rule> build_rules(const std::set<std::string, std::less<>>& known_cats) {
    std::vector<Rule> rules;
    auto add = [&](const char* cat, const char* pat, bool override_model) {
        if (known_cats.count(cat))
            rules.push_back({cat, std::regex(pat), override_model, {}});
    };
    // Order = specificity, strongest first. libstdc++ std::regex has no
    // lookbehind, so boundary guards are applied post-match by
    // guarded_ok() and rule_matches() below.
    // CVV: keyword adjacent to a 3-4 digit group
    add("CVV", "(?:CVV|cvv|安全码|cvc)[^0-9]{0,8}[0-9]{3,4}", true);
    // PIN: keyword adjacent to a 4-6 digit group
    add("PIN", "(?:PIN|pin)[^0-9]{0,8}[0-9]{4,6}", true);
    // IMEI: exactly 15 digits
    add("IMEI", "[0-9]{15}", true);
    // IBAN: 2 country letters + 2 check digits + >=10 alnum, optionally in
    // 4-char groups separated by single spaces (GB29 NWBK 6016 ...), with a
    // possible short tail group (GB... 19). The guard 'w' check still holds
    // because spaces break the run. Tail must total >=12 alnum so short
    // letter+digit runs like a passport (EJ1234567) cannot satisfy it.
    add("IBAN", "[A-Z]{2}[0-9]{2}(?:[ ]?[A-Z0-9]{4}){3,}(?:[ ]?[A-Z0-9]{1,4})?",
        true);
    // UNIFIEDSOCIALCREDIT: CN 18-char USCC
    add("UNIFIEDSOCIALCREDIT",
        "[0-9A-HJ-NPQRTUWXY]{2}[0-9]{6}[0-9A-HJ-NPQRTUWXY]{10}", true);
    // BIC/SWIFT: 4 bank letters + 2 country + 2 loc (+3 optional)
    add("BIC", "[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?", true);
    // PASSPORT: 1-2 uppercase letters + 7-8 digits
    add("PASSPORT", "[A-Z]{1,2}[0-9]{7,8}", true);
    // USERAGENT: tool/version shape
    add("USERAGENT",
        "(?:Mozilla|Chrome|Safari|Firefox|curl|wget)[/ ][0-9][0-9A-Za-z. ()\\-]{2,40}",
        true);
    // MASKEDNUMBER: digit run containing at least one *, or stars+digits
    add("MASKEDNUMBER",
        "[0-9]{0,6}\\*[0-9*\\-]{2,}[0-9*]{0,10}|\\*{2,}[0-9]{2,}", true);
    // CURRENCYSYMBOL: bare currency marks (€ ¥ £ $ ￥), never override.
    // Matched by codepoint, see Rule::codepoints.
    if (known_cats.count("CURRENCYSYMBOL"))
        rules.push_back({"CURRENCYSYMBOL", std::regex(), false,
                         {0x20AC, 0x00A5, 0x00A3, 0x0024, 0xFFE5}});
    return rules;
}

static bool guarded_ok(const std::string& text, int b, int e, char guard) {
    auto is_guard = [&](char c) {
        if (guard == 'd') return c >= '0' && c <= '9';
        return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    if (b > 0 && is_guard(text[b - 1])) return false;
    if (e < (int)text.size() && is_guard(text[e])) return false;
    return true;
}

static bool is_ascii_alpha(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static bool keyword_before(const std::string& text, int b, int span,
                           std::initializer_list<const char*> kws) {
    const int from = b > span ? b - span : 0;
    const std::string window = text.substr(from, b - from + 2);
    for (const char* k : kws)
        if (window.find(k) != std::string::npos) return true;
    return false;
}

static bool luhn_valid(const std::string& digits) {
    int sum = 0;
    bool dbl = false;
    for (auto it = digits.rbegin(); it != digits.rend(); ++it) {
        int d = *it - '0';
        if (d < 0 || d > 9) return false;
        if (dbl) { d *= 2; if (d > 9) d -= 9; }
        sum += d;
        dbl = !dbl;
    }
    return sum % 10 == 0;
}

static bool uscc_valid(const std::string& s) {
    static const std::string alphabet = "0123456789ABCDEFGHJKLMNPQRTUWXY";
    auto value = [&](char c) -> int {
        auto p = alphabet.find(c);
        return p == std::string::npos ? -1 : static_cast<int>(p);
    };
    if (s.size() != 18) return false;
    int sum = 0;
    for (int i = 0; i < 17; ++i) {
        int v = value(s[i]);
        if (v < 0) return false;
        int w = 1;
        for (int k = 0; k < 17 - i; ++k) w = (w * 2) % 31;
        sum += v * w;
    }
    int check = (31 - sum % 31) % 31;
    return value(s[17]) == check;
}

static std::vector<std::pair<int, int>> rule_matches(const std::string& text,
                                                     const Rule& r) {
    std::vector<std::pair<int, int>> hits;
    if (!r.codepoints.empty()) {
        for (size_t i = 0; i < text.size();) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            size_t w = 1;
            uint32_t cp = c;
            if ((c & 0xE0) == 0xC0) { w = 2; cp = c & 0x1F; }
            else if ((c & 0xF0) == 0xE0) { w = 3; cp = c & 0x0F; }
            else if ((c & 0xF8) == 0xF0) { w = 4; cp = c & 0x07; }
            for (size_t k = 1; k < w && i + k < text.size(); ++k)
                cp = (cp << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3F);
            if (std::find(r.codepoints.begin(), r.codepoints.end(), cp)
                    != r.codepoints.end())
                hits.push_back({static_cast<int>(i),
                                static_cast<int>(std::min(i + w, text.size()))});
            i += w;
        }
        return hits;
    }
    // Windowed scan bounds recursion depth and keeps total cost linear;
    // see bounded_regex.h.
    pii::for_each_match_bounded(text.begin(), text.end(), r.re,
                                [&](size_t mb, size_t me) {
        int b = static_cast<int>(mb);
        int e = static_cast<int>(me);
        // A group-separated match can swallow a trailing space; trim it.
        while (e > b && text[e - 1] == ' ') --e;
        if (e <= b) return;
        // USCC extra validation: the raw pattern also matches CN resident
        // ID numbers. Accept either (a) a valid GB 32100 check digit, or
        // (b) an explicit USCC keyword nearby -- synthetic test corpora use
        // made-up numbers that fail the check, but real 身份证 never sits
        // under a "信用代码/社会信用/USCC" keyword.
        if (r.label == "UNIFIEDSOCIALCREDIT") {
            bool keyword = keyword_before(text, b, 24, {"信用代码", "社会信用", "USCC"});
            if (!keyword && !uscc_valid(text.substr(b, e - b))) return;
        }
        // IMEI: any 15-digit run (e.g. a first-generation 15-digit resident
        // ID or an order number) used to become IMEI and override the model.
        // Same policy as USCC: the Luhn check digit, or an IMEI keyword.
        if (r.label == "IMEI") {
            bool keyword = keyword_before(text, b, 24, {"IMEI", "imei", "串号"});
            if (!keyword && !luhn_valid(text.substr(b, e - b))) return;
        }
        // BIC: any 8/11-letter uppercase word (CONTRACT, PASSWORD,
        // INFORMATION ...) used to become BIC and override the model. Real
        // codes either carry a digit in the location/branch part or sit
        // next to a SWIFT/BIC/bank keyword.
        if (r.label == "BIC") {
            bool digit = false;
            for (int i = b + 6; i < e; ++i)
                if (text[i] >= '0' && text[i] <= '9') digit = true;
            bool keyword = keyword_before(text, b, 32,
                {"SWIFT", "Swift", "swift", "BIC", "bic", "银行", "Bank", "bank", "BANK"});
            if (!digit && !keyword) return;
        }
        // CVV/PIN keywords are 3 ASCII letters; they must be a whole word
        // ("shopping 12345" is not a PIN).
        if ((r.label == "PIN" || r.label == "CVV") && is_ascii_alpha(text[b])) {
            if (b > 0 && is_ascii_alpha(text[b - 1])) return;
            if (b + 3 < static_cast<int>(text.size()) && is_ascii_alpha(text[b + 3]))
                return;
        }
        char guard = 0;
        if (r.label == "IMEI" || r.label == "MASKEDNUMBER") guard = 'd';
        else if (r.label == "IBAN" || r.label == "BIC"
                 || r.label == "PASSPORT" || r.label == "UNIFIEDSOCIALCREDIT")
            guard = 'w';
        if (guard && !guarded_ok(text, b, e, guard)) return;
        hits.push_back({b, e});
    });
    return hits;
}

int apply_rule_layer(const std::string& text,
                            const json& model_char_ranges,
                            json& ranges_out,
                            const std::vector<Rule>& rules,
                            const std::vector<int32_t>& char_of_byte) {
    // Working set in codepoint space: (start, end, mask, from_rule).
    struct Span { int s, e; std::string mask; bool from_rule; };
    std::vector<Span> spans;
    for (const auto& r : model_char_ranges)
        spans.push_back({r["range"][0].get<int>(), r["range"][1].get<int>(),
                         r["mask"].get<std::string>(), false});

    int rules_applied = 0;
    for (const auto& rule : rules) {
        for (auto [b, e] : rule_matches(text, rule)) {
            int cs = char_of_byte[b];
            int ce = char_of_byte[e];
            if (cs >= ce) continue;
            // Conflict set: rule spans always block weaker rules; model
            // spans are replaced only when the rule overrides.
            bool blocked = false;
            bool must_override = false;
            for (const auto& s : spans) {
                if (cs < s.e && s.s < ce) {
                    if (s.from_rule) { blocked = true; break; }
                    if (!rule.override_model) { blocked = true; break; }
                    must_override = true;
                }
            }
            if (blocked) continue;
            if (must_override) {
                // Remove every model span covered by this override rule by
                // rebuilding the span list without mutating indices in place.
                std::vector<Span> kept;
                kept.reserve(spans.size());
                for (const auto& s : spans)
                    if (!(cs < s.e && s.s < ce)) kept.push_back(s);
                spans = std::move(kept);
            }
            spans.push_back({cs, ce, "[" + rule.label + "]", true});
            ++rules_applied;
        }
    }

    ranges_out = json::array();
    for (const auto& s : spans)
        ranges_out.push_back({{"range", {s.s, s.e}}, {"mask", s.mask}});
    std::sort(ranges_out.begin(), ranges_out.end(),
              [](const json& a, const json& b) {
                  return a["range"][0].get<int>() < b["range"][0].get<int>();
              });
    return rules_applied;
}

std::string mask_from_ranges(const std::string& text,
                                    const json& char_ranges) {
    // codepoint -> byte offset table
    std::vector<int> cp_to_byte;
    cp_to_byte.reserve(text.size() + 1);
    for (int i = 0; i < (int)text.size();) {
        cp_to_byte.push_back(i);
        unsigned char c = (unsigned char)text[i];
        if ((c & 0x80) == 0) i += 1;
        else if ((c & 0xE0) == 0xC0) i += 2;
        else if ((c & 0xF0) == 0xE0) i += 3;
        else if ((c & 0xF8) == 0xF0) i += 4;
        else i += 1;
    }
    cp_to_byte.push_back((int)text.size());

    std::vector<std::tuple<int, int, std::string>> byte_spans;
    for (const auto& r : char_ranges) {
        int cs = r["range"][0].get<int>();
        int ce = r["range"][1].get<int>();
        if (cs < 0 || ce > (int)cp_to_byte.size() - 1 || cs >= ce) continue;
        byte_spans.push_back({cp_to_byte[cs], cp_to_byte[ce],
                              r["mask"].get<std::string>()});
    }
    std::string masked = text;
    std::sort(byte_spans.begin(), byte_spans.end(),
              [](auto& a, auto& b) { return std::get<0>(a) > std::get<0>(b); });
    for (auto& [bs, be, m] : byte_spans)
        masked.replace(bs, be - bs, m);
    return masked;
}

bool normalize_ranges(json& char_ranges) {
    struct R { int s, e; std::string m; };
    std::vector<R> in;
    in.reserve(char_ranges.size());
    for (const auto& r : char_ranges)
        in.push_back({r["range"][0].get<int>(), r["range"][1].get<int>(),
                      r["mask"].get<std::string>()});
    bool overlap = false;
    for (size_t i = 1; i < in.size() && !overlap; ++i)
        overlap = in[i].s < in[i - 1].e || in[i].s < in[i - 1].s;
    if (!overlap) return false;
    std::stable_sort(in.begin(), in.end(), [](const R& a, const R& b) {
        return a.s != b.s ? a.s < b.s : a.e > b.e;
    });
    std::vector<R> out;
    for (auto& r : in) {
        if (r.e <= r.s) continue;
        if (out.empty() || r.s >= out.back().e) { out.push_back(r); continue; }
        R& last = out.back();
        if (r.m == last.m) {
            last.e = std::max(last.e, r.e);
        } else if (r.e > last.e) {
            out.push_back({last.e, r.e, r.m});
        }
    }
    char_ranges = json::array();
    for (const auto& r : out)
        char_ranges.push_back({{"range", {r.s, r.e}}, {"mask", r.m}});
    return true;
}

std::pair<json, std::string> compute_char_ranges_and_mask(
    const json& spans, const std::vector<int>& tok_off,
    const std::string& text, const std::vector<int32_t>& char_of_byte) {

    json char_ranges = json::array();
    std::string masked = text;

    struct ByteSpan { int byte_start, byte_end; std::string mask; };
    std::vector<ByteSpan> byte_spans;

    // Token boundaries are exact byte offsets (see token_byte_offsets_exact),
    // so no decode-and-search: that is what mis-handled byte-fragment tokens.
    const int ntok = static_cast<int>(tok_off.size()) - 1;
    const int nbytes = static_cast<int>(text.size());
    for (const auto& span : spans) {
        const int start_tok = span["start"].get<int>();
        const int end_tok = span["end"].get<int>();
        const std::string label = span["label"].get<std::string>();
        if (start_tok < 0 || start_tok >= end_tok || end_tok > ntok) continue;

        int byte_start = tok_off[start_tok];
        int byte_end = tok_off[end_tok];
        if (byte_end > nbytes) continue;
        // A span can begin or end inside a multi-byte character when the
        // tokenizer split that character across tokens; snap outward so the
        // mask always covers whole characters.
        while (byte_start > 0 && byte_start < nbytes &&
               ((unsigned char)text[byte_start] & 0xC0) == 0x80) {
            --byte_start;
        }
        while (byte_end < nbytes &&
               ((unsigned char)text[byte_end] & 0xC0) == 0x80) {
            ++byte_end;
        }
        if (byte_start >= byte_end) continue;

        const std::string mask = "[" + label + "]";
        char_ranges.push_back({
            {"range", {char_of_byte[byte_start], char_of_byte[byte_end]}},
            {"mask", mask}
        });
        byte_spans.push_back({byte_start, byte_end, mask});
    }

    // Build masked_text by replacing byte spans in reverse order
    std::sort(byte_spans.begin(), byte_spans.end(),
              [](const ByteSpan& a, const ByteSpan& b) {
                  return a.byte_start < b.byte_start;
              });
    for (auto it = byte_spans.rbegin(); it != byte_spans.rend(); ++it) {
        masked.replace(it->byte_start, it->byte_end - it->byte_start, it->mask);
    }

    // Sort by range start
    std::sort(char_ranges.begin(), char_ranges.end(),
              [](const json& a, const json& b) {
                  return a["range"][0].get<int>() < b["range"][0].get<int>();
              });

    return {char_ranges, masked};
}


} // namespace pii::server
