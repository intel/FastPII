#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Entity-level coverage at chunk cuts across a halo matrix.

Drives `char_ranges` on synthetic documents whose PII entities straddle chunk
cuts across a position sweep and a 15-type entity matrix, classifying each
probe as fully covered, partially covered, or missed against an unchunked
reference run (`PII_MAX_SEQ` raised so each document fits in one forward).

Judgement (vs. the unchunked reference run):
  1. no entity regression: nothing the reference fully covers may degrade
  2. state-vector agreement rate reported per halo (gate: >= 99% and 0 regressions)
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from token_text import TokenTextBuilder
from verify_cross_chunk import get, post, start_server, stop, wait_ready

# Synthetic test fixtures (Chinese + English, short and long, varied BIOES
# shapes); no real person or account is represented.
ENTITIES = [
    "手机号13800138000",
    "邮箱zhangsan@example.com",
    "身份证110101199001011234",
    "车牌京A12345",
    "银行卡6222020200112233445",
    "电话+86-139-0013-9000",
    "王建国",
    "李明华1985年10月1日",
    "北京市海淀区中关村大街1号",
    "IP地址192.0.2.100",
    "user_zhang1990",
    "password:SampleTestValue1",
    "SSN 537-12-3456",
    "call John Smith at 202-555-0199",
    "passport E12345678",
]

passed = 0
failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")


def cover_state(entity_span, ranges):
    """full | partial | miss for a (start,end) codepoint span."""
    e_s, e_e = entity_span
    s_full = p_any = False
    for r in ranges:
        s, e = r["range"]
        if s <= e_s and e >= e_e:
            s_full = True
        elif not (e <= e_s or s >= e_e):
            p_any = True
    if s_full:
        return "full"
    if p_any:
        return "partial"
    return "miss"


def build_corpus(builder, emit, n_cuts, quick):
    """Docs whose entities straddle cuts across an offset sweep.

    Returns docs: [str], probes: [(doc_idx, entity, (cs, ce), cut_tok)].
    Entity token-centre offsets from the cut sweep a -16..+16 window.
    """
    offsets = [-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16]
    if quick:
        offsets = [-2, 0, 2]

    # Slot layout per doc: n_cuts cuts, 3 entities per cut, entity centres
    # spread over the offsets list.
    slot_type = []           # entity per slot
    slot_off = []            # token offset of entity centre vs the cut
    ti = 0
    for cut in range(n_cuts):
        for per_cut in range(3):
            slot_type.append(ENTITIES[ti % len(ENTITIES)])
            slot_off.append(offsets[(cut * 3 + per_cut) % len(offsets)])
            ti += 1

    n_slots = n_cuts * 3
    per_doc_slots = n_cuts * 3
    # Full mode: cover every (type x offset) combo at least once ->
    # len(ENTITIES) * len(offsets) probes, batched docs of per_doc_slots.
    target_probes = (len(ENTITIES) * len(offsets)) if not quick else 12
    n_docs = max(1, math.ceil(target_probes / per_doc_slots))

    docs = []
    probes = []
    combo_i = 0
    for doc_idx in range(n_docs):
        pieces = []
        spans = []
        cursor_tok = 0
        for cut_i in range(n_cuts):
            cut = (cut_i + 1) * emit
            for per_cut in range(3):
                if combo_i >= target_probes and not quick:
                    break
                ent = slot_type[combo_i % len(slot_type)]
                off = slot_off[combo_i % len(slot_off)]
                combo_i += 1
                ent_tok = builder.encode_len(ent)
                centre = cut + off
                start_tok = centre - ent_tok // 2
                if start_tok < cursor_tok:
                    continue     # cannot place before the previous entity
                if start_tok > cursor_tok:
                    pieces.append(builder.text_with_tokens(
                        start_tok - cursor_tok))
                    cursor_tok = start_tok
                char_start = len("".join(pieces))
                pieces.append(ent)
                char_end = char_start + len(ent)
                cursor_tok += ent_tok
                spans.append((ent, (char_start, char_end), cut))
        tail_target = n_cuts * emit + emit // 2
        if tail_target > cursor_tok:
            pieces.append(builder.text_with_tokens(tail_target - cursor_tok))
        docs.append("".join(pieces))
        for ent, span, cut in spans:
            probes.append((len(docs) - 1, ent, span, cut))
    return docs, probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./build/pii_server")
    ap.add_argument("--checkpoint", default="checkpoints/origin")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--emit", type=int, default=1024)
    ap.add_argument("--halos", default="128,512")
    ap.add_argument("--quick", action="store_true",
                    help="small corpus (~60 probes) for the daily gate")
    args = ap.parse_args()

    halos = [int(x) for x in args.halos.split(",") if x.strip()]
    builder = TokenTextBuilder(args.checkpoint)

    n_cuts = 4 if not args.quick else 2
    print("building entities-straddle-cut corpus ...")
    docs, probes = build_corpus(builder, args.emit, n_cuts, args.quick)
    print(f"  {len(docs)} docs, {len(probes)} entity probes at cuts")

    def run_all(extra, env_extra=None):
        env = dict(os.environ)
        if env_extra:
            env.update(env_extra)
        proc, url = start_server(args.binary, args.checkpoint, args.port,
                                 args.threads, extra, env=env)
        try:
            out = []
            for d in docs:
                r = post(url + "/api/filter", {"text": d}, timeout=600.0)
                out.append(r["char_ranges"])
            return out
        finally:
            stop(proc)

    print("\n=== unchunked reference (PII_MAX_SEQ=16384, chunking off) ===")
    ref = run_all(["--chunk-tokens", "0", "--no-batching"],
                  {"PII_MAX_SEQ": "16384"})
    ref_states = [cover_state(span, ref[di]) for di, _, span, _ in probes]
    ref_counts = {s: ref_states.count(s) for s in ("full", "partial", "miss")}
    print(f"  reference states: {ref_counts}")

    for halo in halos:
        print(f"\n=== chunked halo={halo} (emit {args.emit}) ===")
        got = run_all(["--chunk-tokens", str(args.emit),
                       "--chunk-halo", str(halo)])
        states = [cover_state(span, got[di]) for di, _, span, _ in probes]
        counts = {s: states.count(s) for s in ("full", "partial", "miss")}
        print(f"  halo {halo} states: {counts}")

        regressions = []
        for i, (rs, cs) in enumerate(zip(ref_states, states)):
            if rs == "full" and cs != "full":
                regressions.append((i, probes[i][1]))
        agree = sum(1 for rs, cs in zip(ref_states, states) if rs == cs)
        agree_rate = 100.0 * agree / len(probes)
        print(f"  agreement with unchunked: {agree}/{len(probes)} "
              f"({agree_rate:.2f}%)")

        check(f"halo {halo}: zero entity regressions vs unchunked",
              not regressions, f"{regressions[:5]}")
        check(f"halo {halo}: state agreement >= 99%",
              agree_rate >= 99.0, f"{agree_rate:.2f}%")

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
