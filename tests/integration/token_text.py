#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Build plain-text inputs whose token count is exact.

The HTTP API accepts text only (pre-tokenized input was removed), but the
regression suite still needs sequences of precise length to exercise the
sliding-window boundaries (127/128/129) and batching behaviour. This helper
constructs such texts by growing a base string one filler character at a time,
re-encoding after every step so tokenizer merging can never push the count
past the target.

Requires the `tokenizers` package and the checkpoint's tokenizer.json.
"""

import os

from tokenizers import Tokenizer


class TokenTextBuilder:
    def __init__(self, checkpoint_dir):
        path = os.path.join(checkpoint_dir, "tokenizer.json")
        self.tok = Tokenizer.from_file(path)
        # A checkpoint tokenizer may ship truncation (max_length=1024 in some
        # calibration exports). The engine strips it at load; this helper must too,
        # otherwise encode_len() saturates at the truncation length and any
        # target above it looks unreachable.
        self.tok.no_truncation()

    def encode_len(self, text):
        return len(self.tok.encode(text).ids)

    def text_with_tokens(self, target, prefix=None):
        """Return text encoding to exactly `target` tokens."""
        if prefix is None:
            prefix = "用户张三的手机号是13800138000，邮箱zhangsan@example.com。"
        text = prefix
        cur = self.encode_len(text)
        # Shrink the prefix if it already overshoots.
        while cur > target and text:
            text = text[:-1]
            cur = self.encode_len(text)
        fillers = ["今", "天", "气", "很", "好", "，", "数", "据", "需",
                   "要", "加", "密", "。", "审", "计", "报", "表", "a",
                   "b", "c", " ", "1", "2", "3", "-", "_"]
        i = 0
        guard = 0
        stuck = 0
        while cur < target:
            guard += 1
            if guard > 20000:
                raise RuntimeError(f"cannot reach {target} tokens")
            # Try every filler from the current offset: a filler that merges
            # into the tail token (c == cur, e.g. a letter into an ASCII run)
            # makes no progress and must not be accepted -- that used to grow
            # the text forever until the guard fired.
            progressed = False
            for k in range(len(fillers)):
                cand = text + fillers[(i + k) % len(fillers)]
                c = self.encode_len(cand)
                if cur < c <= target:
                    text, cur = cand, c
                    progressed = True
                    break
            i += 1
            if progressed:
                stuck = 0
                continue
            # Every filler merges or overshoots: move the merge boundary by
            # dropping the last character and try again.
            stuck += 1
            if stuck >= len(fillers):
                if not text:
                    raise RuntimeError(f"cannot reach {target} tokens")
                text = text[:-1]
                cur = self.encode_len(text)
                stuck = 0
        return text
