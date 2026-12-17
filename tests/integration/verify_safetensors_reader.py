#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Bounded corrupt-checkpoint probes; no weights/engine needed."""
import argparse
import json
import resource
import struct
import subprocess
import tempfile
from pathlib import Path


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    args = ap.parse_args()
    tensor = {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
    cases = [
        ("valid", json.dumps({"x": tensor}), b"\0\0", True),
        ("metadata", json.dumps({"__metadata__": {"note": 'brace } and "'}, "x": tensor}), b"\0\0", True),
        ("invalid_shape_token", '{"x":{"dtype":"BF16","shape":[x],"data_offsets":[0,0]}}', b"", False),
        ("integer_overflow", '{"x":{"dtype":"BF16","shape":[18446744073709551617],"data_offsets":[0,2]}}', b"\0\0", False),
        ("shape_product_overflow", json.dumps({"x": {**tensor, "shape": [1 << 32, 1 << 32], "data_offsets": [0, 0]}}), b"", False),
        ("byte_product_overflow", json.dumps({"x": {**tensor, "shape": [1 << 62, 2], "data_offsets": [0, 0]}}), b"", False),
        ("truncated_object", '{"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}', b"\0\0", False),
        ("negative_dim", json.dumps({"x": {**tensor, "shape": [-1]}}), b"\0\0", False),
        ("outside_file", json.dumps({"x": tensor}), b"", False),
        ("missing_offsets", '{"x":{"dtype":"BF16","shape":[0]}}', b"", False),
        ("missing_shape", '{"x":{"dtype":"BF16","data_offsets":[0,2]}}', b"\0\0", False),
        ("duplicate_tensor", '{"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}', b"\0\0", False),
        ("scalar", '{"x":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}', bytes(4), True),
        ("empty_tensor", '{"x":{"dtype":"BF16","shape":[0,3],"data_offsets":[0,0]}}', b"", True),
    ]
    failures = 0
    with tempfile.TemporaryDirectory(prefix="safetensors-review-") as tmp:
        for name, header, data, valid in cases:
            raw = header.encode()
            path = Path(tmp) / (name + ".safetensors")
            path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)
            try:
                r = subprocess.run([args.probe, str(path)], capture_output=True,
                                   text=True, timeout=2, preexec_fn=limits)
                ok = r.returncode == (0 if valid else 1)
                detail = (r.stdout + r.stderr).strip()[:160]
                if "bad_alloc" in detail or "length_error" in detail:
                    ok = False  # exhausting the cap is not graceful rejection
            except subprocess.TimeoutExpired:
                ok, detail = False, "TIMEOUT"
            print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
            failures += not ok
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
