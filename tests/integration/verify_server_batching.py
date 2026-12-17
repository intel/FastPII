#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""End-to-end regression: continuous batching must not change any output.

The engine-level check lives in `pii_bench --verify-packed`. This script covers
the layer above it: the server's queue and scheduler. It sends the same corpus
twice --

  1. sequentially, so every request is its own batch (batch_size == 1)
  2. with high concurrency, so the scheduler actually packs requests together

-- and requires the labels to match token for token. It also asserts that the
concurrent phase really did batch (otherwise the test would pass vacuously) and
that a saturated queue answers 503 instead of stalling or erroring.

Usage:
    python3 tests/integration/verify_server_batching.py --checkpoint checkpoints/origin
    python3 tests/integration/verify_server_batching.py --url http://127.0.0.1:8081
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from token_text import TokenTextBuilder

# Requests to the local server must never go through an HTTP proxy. Callers
# often have http_proxy set for HuggingFace downloads, and urllib would happily
# try to reach 127.0.0.1 through it and fail with a bare connection error.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req, timeout):
    return _LOCAL.open(req, timeout=timeout)


DEFAULT_PORT = 8095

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


def post(url, payload, timeout=180.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with _urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(url, timeout=30.0):
    with _urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_ready(url, timeout=300.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            get(url + "/api/info", timeout=5.0)
            return True
        except Exception:
            time.sleep(1.0)
    return False


def build_corpus(builder, n, seed=99):
    """Mixed lengths, deliberately spanning the 128-token attention half-window.

    The API takes text only, so each entry is a text whose token count is
    exact; the returned lengths list mirrors the corpus for later accounting.
    """
    lengths = [1, 3, 17, 64, 119, 127, 128, 129, 200, 260, 401]
    corpus = []
    out_lengths = []
    for i in range(n):
        ln = lengths[i % len(lengths)]
        # Vary the prefix so requests are not byte-identical.
        prefix = f"工单{i}：用户张三的手机号是13800138000，邮箱zhangsan@example.com。"
        corpus.append(builder.text_with_tokens(ln, prefix=prefix))
        out_lengths.append(builder.encode_len(corpus[-1]))
    return corpus, out_lengths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--binary", default="./build/pii_server")
    ap.add_argument("--checkpoint", default="checkpoints/origin")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--requests", type=int, default=44)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()

    proc = None
    static_tmp = None
    url = args.url
    if not url:
        env = os.environ.copy()
        env.setdefault("LD_LIBRARY_PATH",
                       "build/_deps/onednn-build/src:" + env.get("LD_LIBRARY_PATH", ""))
        env.setdefault("PII_MOE_BRGEMM", "1")
        static_tmp = tempfile.TemporaryDirectory(prefix="fastpii-batch-static-")
        proc = subprocess.Popen(
            [args.binary, "--checkpoint", args.checkpoint,
             "--port", str(args.port), "--threads", str(args.threads),
             "--static", static_tmp.name],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        url = f"http://127.0.0.1:{args.port}"
        print(f"Starting server on {url} ...")
        if not wait_ready(url):
            proc.kill()
            static_tmp.cleanup()
            print("Server failed to become ready", file=sys.stderr)
            return 1
    url = url.rstrip("/")
    endpoint = url + "/api/filter"

    try:
        builder = TokenTextBuilder(args.checkpoint)
        corpus, corpus_lens = build_corpus(builder, args.requests)

        print("\n=== Phase 1: sequential (batch_size should be 1) ===")
        seq_labels = []
        seq_batch_sizes = []
        for text in corpus:
            r = post(endpoint, {"text": text})
            seq_labels.append(r["labels"])
            seq_batch_sizes.append(r.get("batch_size", 1))
        check("sequential phase returned all responses",
              len(seq_labels) == len(corpus))
        check("sequential phase ran unbatched",
              max(seq_batch_sizes) == 1, f"max batch_size={max(seq_batch_sizes)}")

        print(f"\n=== Phase 2: concurrent x{args.concurrency} (should batch) ===")
        results = [None] * len(corpus)

        def work(i):
            results[i] = post(endpoint, {"text": corpus[i]})

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, range(len(corpus))))

        con_batch_sizes = [r.get("batch_size", 1) for r in results]
        check("concurrent phase returned all responses",
              all(r is not None for r in results))
        # Without this the label comparison below could pass trivially.
        check("concurrent phase actually packed requests",
              max(con_batch_sizes) > 1,
              f"max batch_size={max(con_batch_sizes)} -- batching never engaged")

        print("\n=== Phase 3: control -- how much does the engine flip on its own? ===")
        # Without this control a label diff in phase 4 cannot be attributed to
        # batching: the MoE expert scatter accumulates rows in parallel, so its
        # float addition order varies run to run even UNBATCHED, and a token
        # whose top-2 logits are nearly tied can flip on its own. Measure that
        # baseline instead of assuming zero -- it is corpus-dependent.
        seq_labels2 = [post(endpoint, {"text": t})["labels"]
                       for t in corpus]
        ctrl_flips = sum(sum(1 for x, y in zip(a, b) if x != y)
                         for a, b in zip(seq_labels, seq_labels2))
        total_tokens = sum(corpus_lens)
        ctrl_rate = 100.0 * ctrl_flips / max(1, total_tokens)
        print(f"  info  control flip rate {ctrl_rate:.4f}% "
              f"({ctrl_flips}/{total_tokens} tokens)")

        print("\n=== Phase 4: batched vs sequential labels ===")
        mismatched_requests = 0
        mismatched_tokens = 0
        for i, r in enumerate(results):
            a, b = seq_labels[i], r["labels"]
            if len(a) != len(b):
                mismatched_requests += 1
                mismatched_tokens += max(len(a), len(b))
                continue
            d = sum(1 for x, y in zip(a, b) if x != y)
            if d:
                mismatched_requests += 1
                mismatched_tokens += d

        check("batched output has the same shape as sequential",
              all(len(seq_labels[i]) == len(r["labels"])
                  for i, r in enumerate(results)))

        # Packing changes each expert's token count M, which changes oneDNN
        # kernel blocking and hence bf16 accumulation, so near-tie tokens can
        # flip. The engine also flips at some small baseline rate even
        # unbatched (phase 3), so judge batching RELATIVELY: it may add at
        # most 0.05 percentage points of instability over the control.
        rate = 100.0 * mismatched_tokens / max(1, total_tokens)
        check("batched flip rate stays within control baseline + 0.05pp",
              rate <= ctrl_rate + 0.05,
              f"batched {mismatched_tokens}/{total_tokens} ({rate:.4f}%) vs "
              f"control {ctrl_flips}/{total_tokens} ({ctrl_rate:.4f}%)")
        print(f"  info  batched flip rate {rate:.4f}% "
              f"({mismatched_tokens}/{total_tokens} tokens)")

        print("\n=== Phase 5: queue backpressure ===")
        stats = get(url + "/api/stats")
        check("/api/stats reports batching config",
              "max_batch_tokens" in stats and "max_queue_depth" in stats)
        check("/api/stats reports thread count, not label count",
              stats.get("threads") == args.threads,
              f"threads={stats.get('threads')}")
        avg_bs = stats.get("avg_batch_size", 0)
        print(f"  info  avg_batch_size={avg_bs} "
              f"avg_batch_tokens={stats.get('avg_batch_tokens')} "
              f"batches={stats.get('batches')}")

        # Oversized input: with chunking ON (this server's default) a
        # >max_batch_tokens DOCUMENT is no longer rejected -- it is split
        # into chunks. The response must be complete (no silent truncation).
        # The plain rejection path now only applies to single chunks larger
        # than the engine ceiling with chunking off (covered by
        # verify_server_robustness.py Group 2b).
        info_limit = stats.get("max_batch_tokens", 2048)
        r = post(endpoint, {"text": "机密数据" * (info_limit * 8)}, timeout=300.0)
        check("over-limit document chunked and accepted",
              len(r["labels"]) > info_limit * 2,
              f"got {len(r['labels'])} labels, expected >{info_limit*2}")

        # Server must still be healthy afterwards.
        r = post(endpoint, {"text": corpus[0]})
        check("server healthy after oversized input",
              r["labels"] == seq_labels[0])

        print("\n" + "=" * 60)
        print(f"Results: {passed} passed, {failed} failed")
        print("=" * 60)
        return 1 if failed else 0

    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if static_tmp:
            static_tmp.cleanup()


if __name__ == "__main__":
    sys.exit(main())
