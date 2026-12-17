// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Bounded regex scanning.
//
// libstdc++'s std::regex / std::wregex is a recursive backtracking matcher:
// stack depth grows with the length of the text a match explores, so a single
// long repetitive run may exhaust the thread stack. Patterns with an unbounded
// prefix (such as email local parts) can also exhibit quadratic scan time.
//
// for_each_match_bounded() runs the regex over overlapping windows of at most
// `window` units, so both the recursion depth and the per-window work are
// bounded and the total cost is linear in the text length. Matches must START
// in the first (window - overlap) units of a window; the next window starts
// at the end of the last accepted match (or at the start of the overlap), so
// every match shorter than `overlap` is found exactly as in an unbounded scan.
// Longer matches are capped at the window end (still masked, never dropped).

#include <algorithm>
#include <cstddef>
#include <regex>

namespace pii {

constexpr size_t kRegexWindow = 2048;
constexpr size_t kRegexOverlap = 512;

// cb(begin_index, end_index) for every non-overlapping, non-empty match, in
// ascending order. Indices are in units of the iterator's value type (bytes
// for std::string, codepoints for std::wstring).
template <typename RandomIt, typename Regex, typename F>
void for_each_match_bounded(RandomIt first, RandomIt last, const Regex& re, F&& cb,
                            size_t window = kRegexWindow,
                            size_t overlap = kRegexOverlap) {
    const size_t n = static_cast<size_t>(last - first);
    if (overlap >= window) overlap = window / 2;
    size_t pos = 0, last_end = 0;
    while (pos < n) {
        const size_t end = std::min(n, pos + window);
        const bool final_window = end == n;
        const size_t accept_limit = final_window ? n : end - overlap;
        auto flags = std::regex_constants::match_default;
        if (pos > 0) flags |= std::regex_constants::match_prev_avail;
        if (!final_window)
            flags |= std::regex_constants::match_not_eol
                   | std::regex_constants::match_not_eow;
        using It = std::regex_iterator<RandomIt>;
        for (It it(first + pos, first + end, re, flags), stop; it != stop; ++it) {
            const size_t s = pos + static_cast<size_t>(it->position());
            const size_t len = static_cast<size_t>(it->length());
            if (s >= accept_limit) break;
            if (len == 0 || s < last_end) continue;
            cb(s, s + len);
            last_end = s + len;
        }
        if (final_window) break;
        pos = std::max(accept_limit, last_end);
    }
}

// Variant that also hands the match_results to the callback (capture groups).
// `base` is the window start, so an absolute submatch position is
// base + m.position(i) -- exactly the semantics of an unbounded scan.
template <typename RandomIt, typename Regex, typename F>
void for_each_match_bounded_ex(RandomIt first, RandomIt last, const Regex& re, F&& cb,
                               size_t window = kRegexWindow,
                               size_t overlap = kRegexOverlap) {
    const size_t n = static_cast<size_t>(last - first);
    if (overlap >= window) overlap = window / 2;
    size_t pos = 0, last_end = 0;
    while (pos < n) {
        const size_t end = std::min(n, pos + window);
        const bool final_window = end == n;
        const size_t accept_limit = final_window ? n : end - overlap;
        auto flags = std::regex_constants::match_default;
        if (pos > 0) flags |= std::regex_constants::match_prev_avail;
        if (!final_window)
            flags |= std::regex_constants::match_not_eol
                   | std::regex_constants::match_not_eow;
        using It = std::regex_iterator<RandomIt>;
        for (It it(first + pos, first + end, re, flags), stop; it != stop; ++it) {
            const size_t s = pos + static_cast<size_t>(it->position());
            const size_t len = static_cast<size_t>(it->length());
            if (s >= accept_limit) break;
            if (len == 0 || s < last_end) continue;
            cb(s, s + len, *it, pos);
            last_end = s + len;
        }
        if (final_window) break;
        pos = std::max(accept_limit, last_end);
    }
}

}  // namespace pii
