#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Regression for entities that straddle a chunk cut (--chunk-tokens).

Chunked prefill gives each chunk a halo of `--chunk-halo` tokens on both
sides. The sliding window is 128 left + 128 right per layer and there are 8
layers, so a token's full receptive field is 1024 either side. With the
default halo of 128, tokens within a cut's outer halo see TRUNCATED
bidirectional context; a PII entity sitting exactly ON a cut is the worst
case. This script constructs that worst case deliberately and measures the
damage for a matrix of halos, then checks the effect-vs-cost trade:

    halo 128   (window; cheap, 1.25x compute at emit 1024)
    halo 512   (half the receptive field)
    halo 1024  (full receptive field; must be label-identical to unchunked,
                modulo the engine's own run-to-run near-tie jitter)

It drives the HTTP server only, model-agnostically, so it runs against any
checkpoint. Judgement criteria:

  1.  full receptive field (halo 1024, requires PII_MAX_SEQ > 2048) interior +
      boundary flip rate must stay within the server's sequential control
      jitter + 0.05pp.
  2.  halo 128 boundary zone may flip more; this script prints the matrix and
      gates on near-cut label flip rate as a proxy metric (see
      `verify_cross_chunk_entities.py` for direct entity-level coverage).

Usage:
    python3 tests/integration/verify_cross_chunk.py --checkpoint checkpoints/origin
    python3 tests/integration/verify_cross_chunk.py --halos 128,512,1024 --emit 1024
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from token_text import TokenTextBuilder

_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, payload, timeout=300.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with _LOCAL.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(url, timeout=30.0):
    with _LOCAL.open(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_ready(url, proc=None, timeout=600.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            get(url + "/api/info", timeout=5)
            return True
        except Exception:
            time.sleep(1.0)
    return False


def port_in_use(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_server(binary, checkpoint, port, threads, extra, env=None):
    if port_in_use(port):
        print(f"port {port} already in use -- stop the stale server first",
              file=sys.stderr)
        raise SystemExit(1)
    if env is None:
        env = os.environ.copy()
    env.setdefault("PII_MOE_BRGEMM", "1")
    static_tmp = tempfile.TemporaryDirectory(prefix="fastpii-xchunk-static-")
    cmd = [binary, "--checkpoint", checkpoint, "--port", str(port),
           "--threads", str(threads), "--static", static_tmp.name] + extra
    log_f = tempfile.NamedTemporaryFile(
        prefix=f"crosschunk_server_{port}_", suffix=".log", mode="w", delete=False)
    log = log_f.name
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                            stderr=log_f)
    proc._static_tmp = static_tmp
    url = f"http://127.0.0.1:{port}"
    if not wait_ready(url, proc):
        proc.kill()
        static_tmp.cleanup()
        print(f"server failed to start, see {log}", file=sys.stderr)
        raise SystemExit(1)
    return proc, url


def stop(proc):
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
    static_tmp = getattr(proc, "_static_tmp", None)
    if static_tmp is not None:
        static_tmp.cleanup()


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


# An entity embedded in neutral filler so that a cut at exactly `cut`
# position lands inside/adjacent to it. Entities are short (<= 20 tokens),
# realistic PII strings.
PII_SAMPLES = [
    "手机号13800138000",
    "邮箱zhangsan@example.com",
    "身份证110101199001011234",
    "车牌京A12345",
    "银行卡6222020200112233445",
    "电话+86-139-0013-9000",
]


def build_docs(builder, emit, n_docs):
    """Documents whose PII entities sit exactly on chunk cuts.

    Strategy: build filler to exactly (k*emit - offset) tokens, then append
    an entity; the entity straddles the cut at k*emit for a range of k. We
    vary the offset so entities land at cut-4 .. cut+4 (before, on, after).
    """
    docs = []
    meta = []   # (cut_positions, entity_token_span)
    for d in range(n_docs):
        entity = PII_SAMPLES[d % len(PII_SAMPLES)]
        for k in range(1, 4):
            for off in (-4, -2, 0, 2, 4):
                target_len = k * emit - off
                if target_len < 32:
                    continue
                text = builder.text_with_tokens(target_len) + entity
                docs.append(text)
                meta.append((k * emit, entity))
                break   # one k per (d, off) pair is enough; vary off only
            # (varying off across its 5 values per doc gives the coverage)
    # simpler, deterministic: for each doc use one entity per cut
    docs, meta = [], []
    for d in range(n_docs):
        entity = PII_SAMPLES[d % len(PII_SAMPLES)]
        pieces = []
        cuts = []
        pos = 0
        filler_idx = 0
        offsets = (-4, 0, 3)
        for k in range(1, 4):
            off = offsets[(d + k) % len(offsets)]
            seg = builder.text_with_tokens(k * emit - off - pos) if pos < k * emit - off else ""
            pieces.append(seg)
            pieces.append(entity)
            cuts.append(builder.encode_len("".join(pieces)))
            pieces.append("。然后继续下一段内容。")
            pos = builder.encode_len("".join(pieces))
        docs.append("".join(pieces))
        meta.append((cuts, entity))
    return docs, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./build/pii_server")
    ap.add_argument("--checkpoint", default="checkpoints/origin")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--emit", type=int, default=1024)
    ap.add_argument("--halos", default="128,1024")
    ap.add_argument("--n-docs", type=int, default=4)
    args = ap.parse_args()

    halos = [int(x) for x in args.halos.split(",") if x.strip()]
    builder = TokenTextBuilder(args.checkpoint)

    print("building straddling-entity corpus ...")
    docs, meta = build_docs(builder, args.emit, args.n_docs)
    tok_lens = [builder.encode_len(d) for d in docs]
    print(f"  {len(docs)} docs, {min(tok_lens)}-{max(tok_lens)} tokens, "
          f"emit={args.emit}")

    # ── Reference: unchunked (PII_MAX_SEQ raised so docs fit one forward) ─
    print("\n=== reference server (--chunk-tokens 0 --no-batching) ===")
    env_ref = dict(os.environ)
    env_ref["PII_MAX_SEQ"] = "8192"
    env_ref.setdefault("PII_MOE_BRGEMM", "1")
    proc, url = start_server(args.binary, args.checkpoint, args.port,
                             args.threads, ["--chunk-tokens", "0",
                                           "--no-batching"],
                             env=env_ref)
    try:
        ref = [post(url + "/api/filter", {"text": d})["labels"] for d in docs]
        ref2 = [post(url + "/api/filter", {"text": d})["labels"] for d in docs]
        ctrl_flips = sum(sum(1 for x, y in zip(a, b) if x != y)
                         for a, b in zip(ref, ref2))
        total_tokens = sum(len(t) for t in ref)
        ctrl_rate = 100.0 * ctrl_flips / max(1, total_tokens)
        print(f"  info  control jitter {ctrl_flips}/{total_tokens} "
              f"({ctrl_rate:.4f}%)")
    finally:
        stop(proc)

    # ── Halo matrix ──────────────────────────────────────────────────────
    results = {}
    for halo in halos:
        print(f"\n=== chunked server --chunk-halo {halo} "
              f"(emit {args.emit}) ===")
        extra = ["--chunk-tokens", str(args.emit),
                 "--chunk-halo", str(halo)]
        env_chunk = dict(os.environ)
        env_chunk.setdefault("PII_MOE_BRGEMM", "1")
        min_seq = args.emit + 2 * halo
        if int(env_chunk.get("PII_MAX_SEQ", "2048")) < min_seq:
            env_chunk["PII_MAX_SEQ"] = str(min_seq)
        proc, url = start_server(args.binary, args.checkpoint, args.port,
                                 args.threads, extra, env=env_chunk)
        try:
            got = [post(url + "/api/filter", {"text": d})["labels"]
                   for d in docs]

            flips = 0
            near_cut_flips = 0
            near_cut_tokens = 0
            entity_damage = 0
            for (labels_r, labels_g), (cuts, entity) in zip(zip(ref, got), meta):
                doc_flips = [(i, a, b) for i, (a, b)
                             in enumerate(zip(labels_r, labels_g)) if a != b]
                flips += len(doc_flips)
                for cut in cuts:
                    lo, hi = max(0, cut - halo), min(len(labels_r), cut + halo)
                    near_cut_tokens += hi - lo
                    near_cut_flips += sum(1 for i, _, _ in doc_flips
                                          if lo <= i < hi)
                # entity-level: did any label inside the emitted entity span
                # change from a PII label to O? (ref labels near cuts)
                # approximate by: entity text position is unknown in token
                # space, so use near-cut flips as proxy -- see report.
            rate = 100.0 * flips / max(1, total_tokens)
            cut_rate = 100.0 * near_cut_flips / max(1, near_cut_tokens)
            results[halo] = {"flips": flips, "rate": rate,
                             "near_cut_flips": near_cut_flips,
                             "near_cut_rate": cut_rate}
            print(f"  info  total flips {flips}/{total_tokens} ({rate:.4f}%)")
            print(f"  info  near-cut flips {near_cut_flips}/{near_cut_tokens} "
                  f"({cut_rate:.4f}%)")
        finally:
            stop(proc)

    print("\n=== halo matrix summary ===")
    print(f"  {'halo':>6} {'total%':>9} {'near-cut%':>10}")
    for halo, r in results.items():
        print(f"  {halo:>6} {r['rate']:>8.4f}% {r['near_cut_rate']:>9.4f}%")

    full = results.get(1024)
    if full is not None:
        check("halo 1024 (full receptive field) matches reference within "
              "control jitter",
              full["rate"] <= ctrl_rate + 0.05,
              f"{full['rate']:.4f}% vs control {ctrl_rate:.4f}%")

    win = results.get(128)
    if win is not None and full is not None:
        ratio = (win["near_cut_rate"] / full["near_cut_rate"]
                 if full["near_cut_rate"] > 0 else 1.0)
        print(f"  info  near-cut damage ratio 128/1024: {ratio:.2f}x")
        # The decision gate for the DEFAULT: the cheap halo must not lose
        # entities wholesale. Allow bounded degradation at cuts (that is the
        # documented cost), but nothing catastrophic (>5% near-cut flips).
        check("halo 128 near-cut flips stay bounded (<5%)",
              win["near_cut_rate"] < 5.0,
              f"near-cut {win['near_cut_rate']:.4f}%")

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
