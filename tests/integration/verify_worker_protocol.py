#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Own one worker and check malformed IPC frames cannot crash/poison it.

Run on the build host, with TMPDIR under your workspace. Creates its own stale
socket and includes a valid packed inference after every invalid request.
"""
import argparse
import json
import os
import resource
import socket
import stat
import struct
import subprocess
import tempfile
import time
from pathlib import Path


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def recv_exact(s, n):
    out = bytearray()
    while len(out) < n:
        b = s.recv(n - len(out))
        if not b:
            raise RuntimeError("worker closed connection")
        out.extend(b)
    return out


def receive(s):
    n, = struct.unpack("<I", recv_exact(s, 4))
    return json.loads(recv_exact(s, n))


def send(s, body):
    b = json.dumps(body).encode()
    s.sendall(struct.pack("<I", len(b)) + b)
    return receive(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    good = {"id": 7, "token_ids": [82843], "seq_offsets": [0, 1], "pos_bases": [0]}
    invalid = [
        ("offset_starts_outside_buffer", {**good, "seq_offsets": [1000000000, 1000000001]}),
        ("offset_out_of_bounds", {**good, "seq_offsets": [0, 1000000000]}),
        ("negative_offset", {**good, "seq_offsets": [-1, 1]}),
        ("nonzero_start", {**good, "seq_offsets": [1, 1]}),
        ("empty_segment", {**good, "seq_offsets": [0, 0, 1]}),
        ("uncovered_tokens", {**good, "token_ids": [1, 2]}),
        ("short_positions", {**good, "token_ids": [1, 2], "seq_offsets": [0, 1, 2]}),
        ("position_overflow", {**good, "pos_bases": [2147483647]}),
        ("negative_position", {**good, "pos_bases": [-1]}),
        ("wrong_field_type", {**good, "seq_offsets": "bad"}),
        ("narrowing_integer", {**good, "token_ids": [4294967297]}),
        ("wrong_id_type", {**good, "id": "bad"}),
        ("short_logits_flags", {**good, "token_ids": [1, 2], "seq_offsets": [0, 1, 2], "pos_bases": [0, 0], "want_logits": [1]}),
        ("not_object", []),
        ("defer_without_logits", {**good, "defer_decode": [1]}),
        ("defer_invalid_flag", {**good, "want_logits": [1], "defer_decode": [2]}),
        ("defer_short_flags", {**good, "token_ids": [1, 2], "seq_offsets": [0, 1, 2],
                                "pos_bases": [0, 0], "want_logits": [1, 1], "defer_decode": [1]}),
    ]
    with tempfile.TemporaryDirectory(prefix="worker-review-") as tmp:
        sock = str(Path(tmp) / "w.sock")
        long_path = Path(tmp) / ("x" * 108)
        long_path.write_text("keep this file", encoding="utf-8")
        proc = subprocess.run([args.binary, "--worker", str(long_path), "--checkpoint",
                               args.checkpoint, "--threads", str(args.threads)],
                              capture_output=True, text=True, timeout=30, preexec_fn=no_core)
        assert proc.returncode != 0 and "invalid socket path length" in proc.stderr, proc.stderr
        assert long_path.read_text(encoding="utf-8") == "keep this file"
        print("PASS overlong path rejected", flush=True)
        sentinel = Path(tmp) / "sentinel"
        sentinel.write_text("keep this file", encoding="utf-8")
        for kind in ("file", "symlink"):
            target = Path(tmp) / kind
            if kind == "file":
                target.write_text("keep this file", encoding="utf-8")
            else:
                target.symlink_to(sentinel)
            with open(Path(tmp) / f"{kind}.log", "w+") as log:
                proc = subprocess.Popen([args.binary, "--worker", str(target), "--checkpoint",
                                         args.checkpoint, "--threads", str(args.threads)],
                                        stdout=log, stderr=log, preexec_fn=no_core)
                try:
                    deadline = time.monotonic() + 120
                    while proc.poll() is None and time.monotonic() < deadline:
                        intact = target.is_file() and not target.is_symlink() if kind == "file" else target.is_symlink()
                        if not intact:
                            raise AssertionError(f"existing {kind} was replaced")
                        time.sleep(0.1)
                    if proc.poll() is None:
                        raise RuntimeError(f"worker did not reject existing {kind}")
                    log.flush()
                    log.seek(0)
                    assert proc.returncode != 0 and "refusing to replace non-socket path" in log.read()
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=10)
            assert sentinel.read_text(encoding="utf-8") == "keep this file"
            if kind == "file":
                assert target.read_text(encoding="utf-8") == "keep this file"
            else:
                assert target.is_symlink() and target.resolve() == sentinel.resolve()
            print(f"PASS existing {kind} preserved", flush=True)
        with socket.socket(socket.AF_UNIX) as stale, open(Path(tmp) / "worker.log", "w+") as log:
            stale.bind(sock)
            proc = subprocess.Popen([args.binary, "--worker", sock, "--checkpoint", args.checkpoint,
                                     "--threads", str(args.threads)], stdout=log, stderr=log,
                                    preexec_fn=no_core)
            try:
                deadline = time.monotonic() + 120
                with socket.socket(socket.AF_UNIX) as s:
                    s.settimeout(20)
                    while True:
                        try:
                            s.connect(sock)
                            break
                        except (ConnectionRefusedError, FileNotFoundError):
                            if proc.poll() is not None or time.monotonic() > deadline:
                                raise RuntimeError("worker did not replace stale socket")
                            time.sleep(0.1)
                    print("PASS stale socket replaced", flush=True)
                    sock_mode = stat.S_IMODE(os.stat(sock).st_mode)
                    assert sock_mode == 0o600, f"expected worker socket mode 0600, got {oct(sock_mode)}"
                    print(f"socket_mode {oct(sock_mode)} OK", flush=True)
                    print("hello", receive(s), flush=True)
                    for name, body in invalid:
                        r = send(s, body)
                        if not isinstance(r.get("error"), str):
                            raise AssertionError(f"{name}: expected frame error, got {r}")
                        health = send(s, good)
                        assert len(health["results"][0]["labels"]) == 1, health
                        print("PASS", name, flush=True)
                    # A bad token must fail only its own job, even in fallback.
                    mixed = {"id": 8, "token_ids": [1, -1], "seq_offsets": [0, 1, 2]}
                    r = send(s, mixed)
                    assert len(r["results"][0]["labels"]) == 1, r
                    assert "error" in r["results"][1], r
                    print("PASS mixed valid/invalid token isolation", flush=True)
                    # Asking for logits alone retains decoded labels. Deferral
                    # is explicit, preserves exact logits/boost, and also works
                    # when a poisoned packed forward falls back to solo jobs.
                    normal = send(s, good)["results"][0]
                    raw = send(s, {**good, "want_logits": [1]})["results"][0]
                    assert raw["labels"] == normal["labels"]
                    deferred = send(s, {**good, "want_logits": [1], "defer_decode": [1]})["results"][0]
                    assert deferred["labels"] == [0]
                    assert deferred["logits_b64"] == raw["logits_b64"]
                    assert deferred.get("boost") == raw.get("boost")
                    poisoned = {"id": 9, "token_ids": [good["token_ids"][0], -1],
                                "seq_offsets": [0, 1, 2], "want_logits": [1, 1], "defer_decode": [1, 1]}
                    solo = send(s, poisoned)["results"]
                    assert solo[0] == deferred and "error" in solo[1], solo
                    print("PASS explicit deferred decode + exact logits/boost + solo fallback", flush=True)
                return 0
            except Exception as e:
                print("FAIL", type(e).__name__, str(e), flush=True)
                print("worker_returncode", proc.poll(), flush=True)
                log.flush()
                log.seek(0)
                print(log.read()[-2000:])
                return 1
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
