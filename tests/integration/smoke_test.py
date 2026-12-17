#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Smoke test for pii_server against the published checkpoints.

Starts the server once per checkpoint, checks the response shape of each
endpoint and that a few clearly PII-bearing synthetic sentences produce at least
one non-zero label. This is a wiring check, not an accuracy measurement: the
sentences are short and the expected result is only "something was detected".

    python3 tests/integration/smoke_test.py [--binary build/pii_server]

Exits with code 0 if all checks pass, 1 otherwise.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error

# Requests to the local server must never go through an HTTP proxy. Callers
# often have http_proxy set for HuggingFace downloads, and urllib would happily
# try to reach 127.0.0.1 through it and fail with a bare connection error.
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req, timeout):
    return _LOCAL.open(req, timeout=timeout)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
CPP_BIN = os.path.join(REPO_ROOT, "build", "pii_server")
DNNL_LIB = os.path.join(REPO_ROOT, "build", "_deps", "onednn-build", "src")
MULTI_CHECKPOINT = os.path.join(REPO_ROOT, "checkpoints", "multi")
ORIGIN_CHECKPOINT = os.path.join(REPO_ROOT, "checkpoints", "origin")
PORT = 8099
BASE_URL = f"http://127.0.0.1:{PORT}"

passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")

def request(method, path, body=None):
    url = BASE_URL + path
    # NB: `if body` would treat {} as "no body" and send nothing at all,
    # which tests the empty-body path rather than the empty-JSON path.
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method=method)
    resp = _urlopen(req, timeout=30)
    return json.loads(resp.read())


def smoke_test(checkpoint, label, texts, binary, threads, port):
    print(f"\n{'='*60}")
    print(f"Testing: {label}")
    print(f"Checkpoint: {checkpoint}")
    print(f"{'='*60}")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{DNNL_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    static_tmp = tempfile.TemporaryDirectory(prefix="fastpii-smoke-static-")

    proc = subprocess.Popen(
        [binary, "--checkpoint", checkpoint, "--port", str(port),
         "--threads", str(threads), "--static", static_tmp.name],
        stderr=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True
    )

    # Wait for server
    server_ready = False
    for _ in range(60):
        line = proc.stderr.readline()
        if "listening" in line:
            server_ready = True
            break
        if proc.poll() is not None:
            print(f"  Server died: {proc.stderr.read()}")
            check(f"{label} server started", False, "process exited early")
            static_tmp.cleanup()
            return False

    if not server_ready:
        print("  Server did not start in time")
        proc.terminate()
        check(f"{label} server started", False, "timed out waiting for listening")
        static_tmp.cleanup()
        return False

    failed_before = failed
    try:
        # 1. GET /api/info
        info = request("GET", "/api/info")
        check("GET /api/info returns num_labels",
              isinstance(info.get("models", {}).get("cpp", {}).get("num_labels"), int))

        # 2. POST /api/filter with text
        for text in texts:
            result = request("POST", "/api/filter", {"text": text, "runs": 1})
            check(f"Filter text: '{text[:30]}...' returns labels",
                  isinstance(result.get("labels"), list) and len(result["labels"]) > 0,
                  f"got {result.get('labels', 'none')}")
            check(f"  non-zero labels detected",
                  any(l != 0 for l in result["labels"]),
                  f"all zeros: {result['labels']}")
            check(f"  latency_ms > 0",
                  result.get("latency_ms", 0) > 0,
                  f"latency={result.get('latency_ms')}")

        # 3. Pre-tokenized input is rejected
        try:
            tok_result = request("POST", "/api/filter",
                                 {"token_ids": [5444, 1308, 382], "runs": 1})
            check("token_ids input is rejected", False,
                  f"unexpected success: {tok_result}")
        except urllib.error.HTTPError as e:
            check("token_ids input is rejected with 400", e.code == 400,
                  f"got {e.code}")

        # 4. Error handling: empty input
        try:
            result = request("POST", "/api/filter", {})
            check("Empty input returns error", False, f"unexpected success: {result}")
        except urllib.error.HTTPError as e:
            check("Empty input returns 400", e.code == 400, f"got {e.code}")
        except Exception as e:
            check("Empty input returns 400", False, f"unexpected exception: {e}")

        # 5. GET /api/stats
        stats = request("GET", "/api/stats")
        check("GET /api/stats returns JSON", isinstance(stats, dict))

        if failed == failed_before:
            print(f"\n  All checks passed for {label}")
            return True
        return False

    except Exception as e:
        check(f"{label} smoke run completed", False, f"exception: {e}")
        return False
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        static_tmp.cleanup()


def port_in_use(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=CPP_BIN)
    ap.add_argument("--checkpoint", default=None,
                    help="Test a single checkpoint instead of default origin/multi")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    binary = os.path.abspath(args.binary)
    if not os.path.exists(binary):
        print(f"missing binary: {binary}", file=sys.stderr)
        return 2
    if port_in_use(args.port):
        print(f"port {args.port} is already in use", file=sys.stderr)
        return 2
    global BASE_URL
    BASE_URL = f"http://127.0.0.1:{args.port}"

    # All probe sentences below are synthetic: invented placeholder names,
    # deliberately invalid ID/card check digits, and RFC 2606 example domains.
    en_texts = [
        "My phone number is 202-555-0192",
        "my email is alex.sample@example.com",
    ]
    zh_texts = [
        "张伟的手机号是13800000001",
        "联系人王明，身份证号110101199001011234",
        "转账至李芳账户，卡号6222000000000000001",
    ]
    if args.checkpoint:
        ckpt = os.path.abspath(args.checkpoint)
        # English probes work on both English-only (origin) and multilingual checkpoints.
        targets = [(ckpt, os.path.basename(ckpt), en_texts)]
    else:
        targets = [
            (MULTI_CHECKPOINT, "Multilingual (217 labels, Chinese)", zh_texts),
            (ORIGIN_CHECKPOINT, "OPF Origin (33 labels, English)", en_texts),
        ]

    print("PII Server Smoke Test")
    print("=" * 60)
    ran = 0
    for checkpoint, label, texts in targets:
        if not os.path.isdir(checkpoint):
            print(f"  SKIP  {checkpoint} not present")
            continue
        ran += 1
        smoke_test(checkpoint, label, texts, binary, args.threads, args.port)
    if ran == 0:
        print("no checkpoint found; download one with scripts/download_model.py", file=sys.stderr)
        return 2

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed")
    print(f"{'='*60}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
