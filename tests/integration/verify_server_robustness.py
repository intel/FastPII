#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Robustness regression for pii_server.

Verifies service stability and backpressure invariants:

  * invalid / malformed requests return 400 and never disrupt the process
  * in packed batching, an invalid job is isolated from concurrent valid jobs
  * HTTP worker thread pool size exceeds max_queue_depth so 503 backpressure
    is reachable without exhausting process thread limits
  * pre-tokenized input (`token_ids`) is rejected with 400

Each check asserts the server remains healthy afterwards.

Usage:
    python3 tests/integration/verify_server_robustness.py --checkpoint checkpoints/origin
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Requests to the local server must never go through an HTTP proxy. Callers
# often have http_proxy set for HuggingFace downloads, and urllib would happily
# try to reach 127.0.0.1 through it and fail with a bare connection error.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req, timeout):
    return _LOCAL.open(req, timeout=timeout)


DEFAULT_PORT = 8093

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


def post_raw(url, payload, timeout=60.0):
    """Returns (status, body). Does not raise on HTTP error codes."""
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with _urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            body = json.loads(body)
        except Exception:
            pass
        return e.code, body
    except Exception as e:
        # Connection reset / closed without response. Reported as a synthetic
        # code so overload shows up as a failure rather than a test crash.
        return 0, repr(e)


def get_json(url, timeout=30.0):
    with _urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def alive(base, timeout=10.0):
    try:
        get_json(base + "/api/info", timeout=timeout)
        return True
    except Exception:
        return False


def wait_ready(base, proc, timeout=300.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc and proc.poll() is not None:
            return False
        if alive(base, timeout=5.0):
            return True
        time.sleep(1.0)
    return False


def start_server(binary, checkpoint, port, threads, extra):
    env = os.environ.copy()
    env.setdefault("LD_LIBRARY_PATH",
                   "build/_deps/onednn-build/src:" + env.get("LD_LIBRARY_PATH", ""))
    env.setdefault("PII_MOE_BRGEMM", "1")
    static_tmp = tempfile.TemporaryDirectory(prefix="fastpii-robust-static-")
    cmd = [binary, "--checkpoint", checkpoint, "--port", str(port),
           "--threads", str(threads), "--static", static_tmp.name] + extra
    proc = subprocess.Popen(cmd, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc._static_tmp = static_tmp
    return proc


def stop_server(proc):
    if not proc:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    static_tmp = getattr(proc, "_static_tmp", None)
    if static_tmp is not None:
        static_tmp.cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./build/pii_server")
    ap.add_argument("--checkpoint", default="checkpoints/origin")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    filt = base + "/api/filter"
    proc = None

    try:
        # ── Group 1: input validation on the text-only API ─────────────────
        print("\n=== Input validation (text only) ===")
        proc = start_server(args.binary, args.checkpoint, args.port,
                            args.threads,
                            # Deep enough that the 24 concurrent requests below
                            # all fit; otherwise legitimate 503 backpressure
                            # would be mistaken for batch contamination.
                            ["--max-queue-depth", "64"])
        if not wait_ready(base, proc):
            print("server failed to start", file=sys.stderr)
            return 1

        st, r = post_raw(filt, {"text": "My phone number is 202-555-0199."})
        check("valid text accepted", st == 200, f"status={st}")
        check("text input produces labels",
              st == 200 and isinstance(r.get("labels"), list))

        st, body = post_raw(filt, {"token_ids": [5444, 1308, 382]})
        check("pre-tokenized input removed (400)", st == 400, f"status={st}")
        check("rejection explains removal",
              isinstance(body, dict) and "removed" in str(body.get("error", "")),
              f"body={body}")
        check("server survived token_ids attempt", alive(base))

        st, _ = post_raw(filt, {"text": 12345})
        check("non-string text rejected with 400", st == 400, f"status={st}")

        st, _ = post_raw(filt, {})
        check("missing input rejected with 400", st == 400, f"status={st}")

        st, _ = post_raw(filt, {"text": ""})
        check("empty text rejected with 400", st == 400, f"status={st}")

        stats0 = get_json(base + "/api/stats")
        max_tok = stats0.get("max_tokens", 2048)
        # Long documents are no longer rejected: chunked prefill splits any
        # length into engine-sized chunks. What must still be refused is a
        # single chunk too big to shrink, which needs chunking OFF (covered
        # in Group 2). Here chunking is ON: "word "*4x max_tok is accepted
        # and fully labeled.
        over_text = "word " * (max_tok * 4)
        st, r = post_raw(filt, {"text": over_text}, timeout=300.0)
        check("over-long text accepted via chunking (200)",
              st == 200, f"status={st}")
        if st == 200:
            check("over-long text fully labeled (not truncated)",
                  isinstance(r.get("labels"), list)
                  and len(r["labels"]) > max_tok * 2,
                  f"got {len(r.get('labels', []))} labels")
        check("server survived over-long text", alive(base, timeout=60))

        # A tokenizer.json exported with a `truncation` section would make the
        # service silently scan only the first N tokens and return a shortened
        # document -- a PII leak that looks like success. The loader strips
        # that setting; this proves it, model-agnostically.
        long_ok = "用户张三的手机号是13800138000，需要脱敏。" * 60
        st, r = post_raw(filt, {"text": long_ok})
        if st == 200:
            n_lab = len(r.get("labels", []))
            check("long input is not silently truncated",
                  n_lab > 300,
                  f"only {n_lab} labels for a ~{len(long_ok)}-char input")
        else:
            check("long input accepted", False, f"status={st}")

        st, _ = post_raw(filt, {"text": "emoji 😀 and control\x01\x02 chars 中文"})
        check("unicode/control-char text handled cleanly",
              st in (200, 400), f"status={st}")
        check("server survived unicode fuzz", alive(base))

        # The whole point of batch isolation: a bad request must not take its
        # neighbours down. With text-only input nothing can produce an
        # out-of-range id any more, so the poison is a structurally invalid
        # payload fired alongside many good ones.
        print("\n--- batch isolation under a poisoned request ---")
        good_text = "用户张三的手机号是13800138000，请登记。" * 3
        payloads = [{"text": good_text} for _ in range(24)]
        payloads[7] = {"token_ids": [900000000] * 40}
        with ThreadPoolExecutor(max_workers=24) as pool:
            outcomes = list(pool.map(lambda p: post_raw(filt, p), payloads))
        good_codes = [st for i, (st, _) in enumerate(outcomes) if i != 7]
        good_ok = sum(1 for st in good_codes if st == 200)
        check("poisoned request rejected", outcomes[7][0] == 400,
              f"status={outcomes[7][0]}")
        check("all 23 concurrent good requests still succeeded",
              good_ok == 23,
              f"{good_ok}/23 succeeded, codes={sorted(set(good_codes))}")
        check("server survived poisoned batch", alive(base))

        stop_server(proc)
        proc = None

        # ── Group 2: same rejections on a default-flag server ──────────────
        print("\n=== Rejections do not depend on flags ===")
        proc = start_server(args.binary, args.checkpoint, args.port,
                            args.threads, ["--max-queue-depth", "16"])
        if not wait_ready(base, proc):
            print("server failed to start", file=sys.stderr)
            return 1

        st, body = post_raw(filt, {"token_ids": [5444, 1308, 382]})
        check("token_ids rejected with 400 by default", st == 400,
              f"status={st}")

        # ── Group 2b: with chunking disabled, engine-overlong is 413 again ─
        stop_server(proc)
        proc = start_server(args.binary, args.checkpoint, args.port,
                            args.threads, ["--chunk-tokens", "0"])
        if not wait_ready(base, proc):
            print("server failed to start", file=sys.stderr)
            return 1
        st, body = post_raw(filt, {"text": "word " * 10000}, timeout=120.0)
        check("chunking off: over-engine text rejected with 413", st == 413,
              f"status={st}")
        st, _ = post_raw(filt, {"text": "short text is fine"})
        check("chunking off: short text still accepted", st == 200,
              f"status={st}")

        # ── Group 3: overload must degrade, not die ────────────────────────
        print("\n=== Overload behaviour ===")
        stats_before = get_json(base + "/api/stats")
        check("http_threads exceeds max_queue_depth so 503 is reachable",
              stats_before.get("http_threads", 0) > stats_before["max_queue_depth"],
              f"http_threads={stats_before.get('http_threads')} "
              f"max_queue_depth={stats_before['max_queue_depth']}")

        long_text = "Contact Alice at alice@example.com or 202-555-0199. " * 40
        n = 400

        def hammer(_):
            return post_raw(filt, {"text": long_text}, timeout=120.0)[0]

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=64) as pool:
            codes = list(pool.map(hammer, range(n)))
        elapsed = time.time() - t0

        ok = sum(1 for c in codes if c == 200)
        busy = sum(1 for c in codes if c == 503)
        other = [c for c in codes if c not in (200, 503)]  # 0 == connection dropped
        print(f"  info  {n} requests in {elapsed:.1f}s -> "
              f"{ok} ok, {busy} busy(503), {len(other)} other")

        check("server survived the overload", alive(base, timeout=20))
        check("overload answered with 200/503 only, no hard errors",
              not other, f"unexpected codes: {sorted(set(other))}")
        check("some requests were served during overload", ok > 0)

        stats = get_json(base + "/api/stats")
        check("/api/stats counts rejections",
              stats["rejected_queue_full"] >= busy,
              f"rejected={stats['rejected_queue_full']} observed 503={busy}")

        st, _ = post_raw(filt, {"text": "still healthy?"})
        check("server serves normally after overload", st == 200, f"status={st}")

        # ── Group 4: oversized payload ─────────────────────────────────────
        print("\n=== Oversized input ===")
        st, _ = post_raw(filt, {"text": "word " * 2_000_000}, timeout=180.0)
        check("oversized text rejected with 4xx", 400 <= st < 500, f"status={st}")
        check("server survived oversized text", alive(base, timeout=20))

        # ── Group 5: graceful shutdown ─────────────────────────────────────
        print("\n=== Graceful shutdown ===")
        proc.send_signal(signal.SIGTERM)
        try:
            rc = proc.wait(timeout=30)
            check("SIGTERM shuts the server down cleanly", rc == 0, f"exit={rc}")
        except subprocess.TimeoutExpired:
            check("SIGTERM shuts the server down cleanly", False, "timed out")
        proc = None

        print("\n" + "=" * 60)
        print(f"Results: {passed} passed, {failed} failed")
        print("=" * 60)
        return 1 if failed else 0

    finally:
        stop_server(proc)


if __name__ == "__main__":
    sys.exit(main())
