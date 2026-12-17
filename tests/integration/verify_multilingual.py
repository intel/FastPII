#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""End-to-end character-level evaluation against a labelled dataset.

Drives `pii_server` over HTTP with plain text and compares the returned
`char_ranges` against the dataset's character offsets, exercising tokenization,
inference, span decoding and masking together.

Metrics (character-level, subject to dataset annotation and checkpoint scope):
  recall     -- fraction of annotated PII characters covered by `char_ranges`.
  precision  -- fraction of redacted characters overlapping annotated PII.
  exact span -- entities whose boundaries match exactly.

Usage:
    python3 tests/integration/verify_multilingual.py --checkpoint checkpoints/multi
    python3 tests/integration/verify_multilingual.py --checkpoint checkpoints/origin \
        --min-recall 0.50
"""

import argparse
import json
import os
import socket
import tempfile
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict

# Requests to the local server must never go through an HTTP proxy. Callers
# often have http_proxy set for HuggingFace downloads, and urllib would happily
# try to reach 127.0.0.1 through it and fail with a bare connection error.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req, timeout):
    return _LOCAL.open(req, timeout=timeout)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DEFAULT_PORT = 8078
SERVER_LOG = os.path.join(tempfile.gettempdir(), "verify_multilingual_server.log")


def post(url, payload, timeout=180.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with _urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_ready(base, proc, timeout=600.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc and proc.poll() is not None:
            return False
        try:
            _urlopen(base + "/api/info", 5)
            return True
        except Exception:
            time.sleep(1.0)
    return False


def char_set(ranges):
    """Flatten [{'range':[s,e]}, ...] into a set of character indices."""
    out = set()
    for r in ranges:
        s, e = r["range"]
        out.update(range(s, e))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--checkpoint",
                    default=os.path.join(REPO_ROOT, "checkpoints", "multi"))
    ap.add_argument("--binary",
                    default=os.path.join(REPO_ROOT, "build", "pii_server"))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--dataset", default="wan9yu/pii-bench-zh")
    ap.add_argument("--revision", default="main",
                    help="HuggingFace dataset git revision/commit")
    ap.add_argument("--url", default=None, help="use a running server instead")
    ap.add_argument("--min-recall", type=float, default=0.0,
                    help="fail below this character recall")
    ap.add_argument("--baseline", default=None,
                    help="JSON file to compare against and/or write")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--show-missed", action="store_true",
                    help="Print missed entity text snippets (WARNING: prints raw dataset text; do not enable in public CI)")
    args = ap.parse_args()

    from datasets import load_dataset

    proc = None
    static_tmp = None
    base = args.url
    if not base:
        # A leftover server from an interrupted run would take the port, the new
        # one would exit on bind, and the only symptom would be a bare
        # "server failed to start".
        if port_in_use(args.port):
            print(f"port {args.port} is already in use -- another server is "
                  f"still running. Stop it or pass --port/--url.",
                  file=sys.stderr)
            return 1
        env = os.environ.copy()
        env.setdefault("PII_MOE_BRGEMM", "1")
        env.setdefault("LD_LIBRARY_PATH",
                       os.path.join(REPO_ROOT, "build", "_deps",
                                    "onednn-build", "src")
                       + ":" + env.get("LD_LIBRARY_PATH", ""))
        static_tmp = tempfile.TemporaryDirectory(prefix="fastpii-multi-static-")
        proc = subprocess.Popen(
            [args.binary, "--checkpoint", args.checkpoint,
             "--port", str(args.port), "--threads", str(args.threads),
             "--static", static_tmp.name],
            env=env, stdout=subprocess.DEVNULL, stderr=open(SERVER_LOG, "w"))
        base = f"http://127.0.0.1:{args.port}"
        print(f"Starting server on {base} ...", flush=True)
        if not wait_ready(base, proc):
            print(f"server failed to start (exit={proc.poll()}); "
                  f"see {SERVER_LOG}", file=sys.stderr)
            proc.kill()
            return 1
    base = base.rstrip("/")
    endpoint = base + "/api/filter"

    gt_chars = 0
    hit_chars = 0
    pred_chars = 0
    pred_hit_chars = 0
    n_ent = 0
    n_exact = 0
    per_type = defaultdict(lambda: {"gt": 0, "hit": 0, "n": 0, "exact": 0})
    missed_examples = []

    print(f"Streaming {args.dataset} ({args.samples} samples) ...", flush=True)
    try:
        ds = load_dataset(args.dataset, split="train", streaming=True,
                          revision=args.revision)
    except Exception:
        if proc:
            proc.kill()
        raise

    attempted = 0
    succeeded = 0
    req_errors = 0
    for item in ds:
        if attempted >= args.samples:
            break
        attempted += 1
        text = item["text"]
        ents = item["entities"]

        try:
            r = post(endpoint, {"text": text})
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as e:
            req_errors += 1
            print(f"  request failed ({e}) on sample {attempted}", file=sys.stderr)
            continue
        succeeded += 1

        pred = char_set(r.get("char_ranges", []))
        pred_spans = {(x["range"][0], x["range"][1])
                      for x in r.get("char_ranges", [])}

        gt = set()
        for e in ents:
            s, t, typ = e["start"], e["end"], e["type"]
            span = set(range(s, t))
            gt |= span
            covered = len(span & pred)
            per_type[typ]["gt"] += len(span)
            per_type[typ]["hit"] += covered
            per_type[typ]["n"] += 1
            n_ent += 1
            if (s, t) in pred_spans:
                per_type[typ]["exact"] += 1
                n_exact += 1
            if covered == 0 and len(missed_examples) < 10:
                missed_examples.append((attempted, typ, s, t, e["text"], text[:60]))

        gt_chars += len(gt)
        hit_chars += len(gt & pred)
        pred_chars += len(pred)
        pred_hit_chars += len(pred & gt)

        if attempted % 50 == 0:
            rec = hit_chars / gt_chars if gt_chars else 0
            print(f"  {attempted}/{args.samples}  recall={rec:.3f}", flush=True)

    if proc:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    if static_tmp:
        static_tmp.cleanup()

    recall = hit_chars / gt_chars if gt_chars else 0.0
    precision = pred_hit_chars / pred_chars if pred_chars else 0.0
    exact = n_exact / n_ent if n_ent else 0.0

    print("\n" + "=" * 64)
    print(f"RESULTS over {succeeded}/{attempted} samples ({n_ent} entities, {req_errors} errors)")
    print("=" * 64)
    print(f"Character recall    : {recall:.4f}   ({hit_chars}/{gt_chars})")
    print(f"Character precision : {precision:.4f}   ({pred_hit_chars}/{pred_chars})")
    print(f"Exact span match    : {exact:.4f}   ({n_exact}/{n_ent})")
    print("\nPer entity type:")
    print(f"  {'type':<16}{'n':>6}{'recall':>10}{'exact':>10}")
    for typ in sorted(per_type, key=lambda t: -per_type[t]["n"]):
        d = per_type[typ]
        r = d["hit"] / d["gt"] if d["gt"] else 0.0
        e = d["exact"] / d["n"] if d["n"] else 0.0
        print(f"  {typ:<16}{d['n']:>6}{r:>10.3f}{e:>10.3f}")

    if missed_examples:
        print("\nFully missed entities (first 10):")
        for sample_idx, typ, s, t, etext, ctx in missed_examples:
            if args.show_missed:
                print(f"  sample={sample_idx} [{typ}] ({s},{t}) {etext!r}  in  {ctx!r}")
            else:
                print(f"  sample={sample_idx} [{typ}] range=({s},{t})")

    summary = {
        "checkpoint": os.path.basename(os.path.normpath(args.checkpoint)),
        "samples": succeeded,
        "samples_attempted": attempted,
        "samples_succeeded": succeeded,
        "request_errors": req_errors,
        "entities": n_ent,
        "recall": round(recall, 4), "precision": round(precision, 4),
        "exact_span": round(exact, 4),
        "per_type": {t: {"n": d["n"],
                         "recall": round(d["hit"] / d["gt"], 4) if d["gt"] else 0.0}
                     for t, d in per_type.items()},
    }

    failed = False
    if req_errors > 0 or succeeded == 0:
        print(f"FAIL: {req_errors} request error(s), {succeeded}/{attempted} succeeded")
        failed = True
    if args.baseline and args.update_baseline:
        if failed:
            print("Refusing to write baseline because of request errors", file=sys.stderr)
        else:
            with open(args.baseline, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"\nBaseline written to {args.baseline}")
    elif args.baseline and os.path.exists(args.baseline):
        with open(args.baseline) as f:
            old = json.load(f)
        drop = old["recall"] - recall
        print(f"\nBaseline recall {old['recall']:.4f} -> {recall:.4f} "
              f"({-drop:+.4f})")
        # Only a drop is a failure; an improvement should not block a commit.
        if drop > 0.01:
            print("FAIL: recall regressed by more than 1 point")
            failed = True

    if args.min_recall and recall < args.min_recall:
        print(f"FAIL: recall {recall:.4f} below --min-recall {args.min_recall}")
        failed = True

    print("\n" + ("FAIL" if failed else "PASS"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
