#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Regression for chunked prefill (--chunk-tokens).

Chunked prefill splits one long document into independent chunks, each
computing its emitted range plus a sliding-window halo on both sides. Chunks
carry no cross-chunk state, so the ONLY expected difference vs an unchunked
run is at chunk cuts: halo tokens at the outer edge of a chunk see a truncated
bidirectional context, which can perturb labels within ~window tokens of a
cut. This script measures exactly that, separating interior from boundary
tokens, and judges the interior against the engine's own run-to-run jitter
(the sequential control flips a few near-tie tokens even unchunked).

It also demonstrates the point of the feature: under mixed traffic, short
requests should no longer wait behind a full long forward.

Usage:
    python3 tests/integration/verify_server_chunking.py --checkpoint checkpoints/origin
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from token_text import TokenTextBuilder

# Local requests must bypass any http_proxy set for HuggingFace downloads.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req, timeout):
    return _LOCAL.open(req, timeout=timeout)


DEFAULT_PORT = 8094
HALO = 128          # sliding window is 128 left + 128 right
EMIT = 1024         # must match the server's default --chunk-tokens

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


def post(url, payload, timeout=300.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with _urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(url, timeout=30.0):
    with _urlopen(url, timeout=timeout) as r:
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


def start_server(binary, checkpoint, port, threads, extra):
    # A leftover server from an interrupted run would take the port, the new
    # one would die on bind, and readiness probes would silently hit the
    # stale process -- possibly with a DIFFERENT model whose tokenizer
    # produces different token counts. Fail loudly instead.
    if port_in_use(port):
        print(f"port {port} already in use -- stop the stale server first",
              file=sys.stderr)
        raise SystemExit(1)
    env = os.environ.copy()
    env.setdefault("LD_LIBRARY_PATH",
                   "build/_deps/onednn-build/src:" + env.get("LD_LIBRARY_PATH", ""))
    env.setdefault("PII_MOE_BRGEMM", "1")
    static_tmp = tempfile.TemporaryDirectory(prefix="fastpii-chunk-static-")
    cmd = [binary, "--checkpoint", checkpoint, "--port", str(port),
           "--threads", str(threads), "--static", static_tmp.name] + extra
    log = os.path.join(tempfile.gettempdir(), f"chunking_server_{port}.log")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                            stderr=open(log, "w"))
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


def boundary_mask(length, emit=EMIT, halo=HALO):
    """True where a token sits within `halo` of a chunk cut."""
    mask = [False] * length
    for cut in range(emit, length, emit):
        for p in range(max(0, cut - halo), min(length, cut + halo)):
            mask[p] = True
    return mask


def diff_stats(a, b, mask):
    """Return (flips_in_zone, tokens_in_zone, flips_outside, tokens_outside)."""
    in_f = in_t = out_f = out_t = 0
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            if mask[i]:
                in_f += 1
            else:
                out_f += 1
        if mask[i]:
            in_t += 1
        else:
            out_t += 1
    return in_f, in_t, out_f, out_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./build/pii_server")
    ap.add_argument("--checkpoint", default="checkpoints/origin")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--lengths", default="600,1200,2048")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    builder = TokenTextBuilder(args.checkpoint)
    corpus = []
    for ln in lengths:
        prefix = ("事故报告：用户张三的手机号是13800138000，"
                  "邮箱zhangsan@example.com，身份证110101199001011234。")
        corpus.append(builder.text_with_tokens(ln, prefix=prefix))

    # ── Reference: chunking disabled, unbatched ────────────────────────────
    print("=== reference server (--chunk-tokens 0 --no-batching) ===")
    proc_a, url_a = start_server(args.binary, args.checkpoint,
                                 args.port, args.threads,
                                 ["--chunk-tokens", "0", "--no-batching"])
    try:
        ref1 = [post(url_a + "/api/filter", {"text": t})["labels"] for t in corpus]
        ref2 = [post(url_a + "/api/filter", {"text": t})["labels"] for t in corpus]

        # Control: the engine's own run-to-run jitter, per document.
        ctrl_flips = sum(sum(1 for x, y in zip(a, b) if x != y)
                         for a, b in zip(ref1, ref2))
        ctrl_tokens = sum(len(t) for t in ref1)
        ctrl_rate = 100.0 * ctrl_flips / max(1, ctrl_tokens)
        print(f"  info  control jitter {ctrl_flips}/{ctrl_tokens} "
              f"({ctrl_rate:.4f}%)")

        # Mixed-traffic latency demo, chunking OFF.
        def timed_short(base):
            short = corpus[0][:400]  # ~119-token prefix is not exact; fine
            t0 = time.time()
            post(base + "/api/filter", {"text": short})
            return (time.time() - t0) * 1000

        stop(proc_a)

        # ── Chunked server, sequential sends (isolation from batching) ─────
        print("\n=== chunked server (default --chunk-tokens), sequential ===")
        proc_b, url_b = start_server(args.binary, args.checkpoint,
                                     args.port, args.threads, [])
        try:
            chunked = [post(url_b + "/api/filter", {"text": t})["labels"]
                       for t in corpus]

            all_in_f = all_in_t = all_out_f = all_out_t = 0
            for i, t in enumerate(corpus):
                mask = boundary_mask(len(ref1[i]))
                in_f, in_t, out_f, out_t = diff_stats(ref1[i], chunked[i], mask)
                all_in_f += in_f
                all_in_t += in_t
                all_out_f += out_f
                all_out_t += out_t
                n_tok = len(ref1[i])   # labels are per token
                n_cuts = max(0, (n_tok - 1) // EMIT)
                print(f"  doc {n_tok:>5} tok, {n_cuts} cut(s): "
                      f"interior {out_f}/{out_t}, boundary {in_f}/{in_t}")

            in_rate = 100.0 * all_in_f / max(1, all_in_t)
            out_rate = 100.0 * all_out_f / max(1, all_out_t)
            print(f"  info  interior flip rate {out_rate:.4f}% "
                  f"({all_out_f}/{all_out_t})")
            print(f"  info  boundary flip rate {in_rate:.4f}% "
                  f"({all_in_f}/{all_in_t})")

            check("chunked output has identical shape",
                  all(len(c) == len(r) for c, r in zip(chunked, ref1)))
            check("interior matches reference within control jitter",
                  out_rate <= ctrl_rate + 0.05,
                  f"interior {out_rate:.4f}% vs control {ctrl_rate:.4f}%")
            # Boundary zones carry the known truncation effect; allow up to
            # 1% there but surface the number loudly.
            check("boundary flips stay bounded (<1%)",
                  in_rate < 1.0, f"boundary {in_rate:.4f}%")

            # ── Mixed traffic: does a short request still get through? ────
            print("\n=== mixed traffic: shorts vs a stream of long docs ===")
            short_text = builder.text_with_tokens(119,
                prefix="工单77：用户李四的手机号是13900139000。")
            long_text = corpus[-1]  # longest doc of the corpus

            def mixed_latency(base, n_short=12, n_long=4):
                def fire(i):
                    if i < n_long:
                        post(base + "/api/filter", {"text": long_text})
                        return None
                    t0 = time.time()
                    post(base + "/api/filter", {"text": short_text})
                    return (time.time() - t0) * 1000
                with ThreadPoolExecutor(max_workers=n_short + n_long) as pool:
                    res = list(pool.map(fire, range(n_short + n_long)))
                lats = [r for r in res if r is not None]
                return statistics.median(lats), max(lats)

            med_off, pmax_off = mixed_latency(url_b)   # chunking ON here
            print(f"  info  chunking ON : short median {med_off:.0f} ms, "
                  f"max {pmax_off:.0f} ms")
        finally:
            stop(proc_b)

        # Same mixed test with chunking OFF for comparison.
        print("\n=== mixed traffic with chunking OFF (comparison) ===")
        proc_c, url_c = start_server(args.binary, args.checkpoint,
                                     args.port, args.threads,
                                     ["--chunk-tokens", "0"])
        try:
            med_on, pmax_on = mixed_latency(url_c)
            print(f"  info  chunking OFF: short median {med_on:.0f} ms, "
                  f"max {pmax_on:.0f} ms")
            check("chunking improves or keeps short-request median",
                  med_off <= med_on * 1.10,
                  f"ON {med_off:.0f} ms vs OFF {med_on:.0f} ms")
        finally:
            stop(proc_c)

        print("\n" + "=" * 60)
        print(f"Results: {passed} passed, {failed} failed")
        print("=" * 60)
        return 1 if failed else 0
    finally:
        try:
            stop(proc_a)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
