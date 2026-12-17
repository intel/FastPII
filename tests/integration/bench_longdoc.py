#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Long-document chunked-prefill throughput and latency matrix.

Long documents within the server's payload and memory limits are split into
halo-carrying chunks and packed by the scheduler. This script measures, on one
server at a time:

  1. end-to-end latency for 5k / 20k / 100k token documents (single stream)
  2. tokens/sec while one large document streams through
  3. halo policy cost: emit 1024 x halo {128, 512} on the same doc

Usage:
    python3 tests/integration/bench_longdoc.py --checkpoint checkpoints/multi \
        --doc-tokens 5000,20000,100000
"""

import argparse
import json
import os
import statistics
import tempfile
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from token_text import TokenTextBuilder

_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, payload, timeout=1800.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with _LOCAL.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(url, timeout=30.0):
    with _LOCAL.open(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_ready(url, proc=None, timeout=1200.0):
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
    if port_in_use(port):
        print(f"port {port} in use -- stop stale server first", file=sys.stderr)
        raise SystemExit(1)
    env = os.environ.copy()
    env.setdefault("PII_MOE_BRGEMM", "1")
    static_tmp = tempfile.TemporaryDirectory(prefix="fastpii-longdoc-static-")
    cmd = [binary, "--checkpoint", checkpoint, "--port", str(port),
           "--threads", str(threads), "--static", static_tmp.name] + extra
    log_f = tempfile.NamedTemporaryFile(
        prefix=f"longdoc_server_{port}_", suffix=".log", mode="w", delete=False)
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
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    static_tmp = getattr(proc, "_static_tmp", None)
    if static_tmp is not None:
        static_tmp.cleanup()


def build_doc(builder, target_tokens, seed_text):
    """Tile a ~512-token block, then pad to the exact target."""
    block = builder.text_with_tokens(512, prefix=seed_text)
    n_blocks = target_tokens // 512
    doc = block * n_blocks
    # pad one char at a time up to the target (BPE can only approach it)
    cur = builder.encode_len(doc)
    guard = 0
    while cur < target_tokens and guard < 20000:
        doc += "，"
        cur = builder.encode_len(doc)
        guard += 1
    while cur > target_tokens and doc:
        doc = doc[:-1]
        cur = builder.encode_len(doc)
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="./build/pii_server")
    ap.add_argument("--checkpoint", default="checkpoints/multi")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--doc-tokens", default="5120,20480,102400")
    ap.add_argument("--halos", default="128,512")
    ap.add_argument("--emit", type=int, default=1024)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--queue-depth", type=int, default=512,
                    help="docs above ~90k tokens yield >128 chunks; the "
                         "default server queue is 128")
    args = ap.parse_args()

    doc_tokens = [int(x) for x in args.doc_tokens.split(",") if x.strip()]
    halos = [int(x) for x in args.halos.split(",") if x.strip()]
    builder = TokenTextBuilder(args.checkpoint)

    print("building long documents ...")
    seed = ("事故报告：用户张三的手机号是13800138000，邮箱zhangsan@example.com，"
            "身份证110101199001011234。请尽快脱敏处理。")
    docs = {}
    for n in doc_tokens:
        docs[n] = build_doc(builder, n, seed)
        got = builder.encode_len(docs[n])
        assert abs(got - n) <= 16, f"built {got}, want {n}"
        print(f"  {got} tokens -> {len(docs[n])} chars")

    results = {}

    # ── A. single-stream latency per halo ────────────────────────────────
    for halo in halos:
        print(f"\n=== server emit={args.emit} halo={halo} ===")
        proc, url = start_server(args.binary, args.checkpoint, args.port,
                                 args.threads,
                                 ["--chunk-tokens", str(args.emit),
                                  "--chunk-halo", str(halo),
                                  "--max-queue-depth", str(args.queue_depth)])
        try:
            # warmup
            post(url + "/api/filter", {"text": docs[doc_tokens[0]][:8000]})
            for n in doc_tokens:
                lats = []
                toks = None
                for rep in range(args.repeat):
                    t0 = time.time()
                    r = post(url + "/api/filter", {"text": docs[n]})
                    dt = time.time() - t0
                    toks = r["num_tokens"]
                    assert len(r["labels"]) == toks, \
                        f"labels {len(r['labels'])} != tokens {toks} -- truncated?"
                    lats.append(dt)
                med = statistics.median(lats) * 1000
                tps = toks / statistics.median(lats)
                results.setdefault(halo, {})[n] = {
                    "latency_ms": med, "tok_per_s": tps, "tokens": toks}
                print(f"  doc {toks:>7} tok  median {med:>9.1f} ms  "
                      f"{tps:>8.0f} tok/s")
        finally:
            stop(proc)

    print("\n=== summary: tok/s by halo and doc length ===")
    hdr = "  halo " + "".join(f"{n:>12}" for n in doc_tokens)
    print(hdr)
    for halo, per in results.items():
        row = f"  {halo:>5} "
        for n in doc_tokens:
            row += f"{per[n]['tok_per_s']:>11.0f} "
        print(row)

    out_path = "scripts/bench_longdoc_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
