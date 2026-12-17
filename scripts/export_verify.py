#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export FP32 ONNX Runtime reference logits for `pii_bench --full-verify`.

Uses the ONNX model shipped with the origin checkpoint
(`checkpoints/origin/onnx/model.onnx`, fp32) so `pii_bench --full-verify` can
compare the BF16 C++ engine against an independent FP32 graph execution.

Note: `pii_bench --full-verify` reads from `/tmp/opf_verify` and prints a
diagnostic comparison summary (always exiting 0); inspect its PASS/FAIL lines
rather than treating its exit code as an automated gate.

Usage:
    python3 scripts/export_verify.py [--checkpoint PATH] [--out DIR]
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))


def build_cases(tokenizer_json):
    cases = {
        "short_6": [5444, 1308, 382, 44045, 16627, 13],
        "seq_697": list(range(1000, 1697)),
        "single_1": [42],
        # 128 == the sliding-window half-width, so this one straddles the
        # boundary the packed-batching clamp also has to get right.
        "seq_128": list(range(2000, 2128)),
        "uniform_100": [1000] * 100,          # stresses MoE routing
        "high_ids": [199000 + i for i in range(50)],
    }

    # Synthetic PII probe sentence (invented values, RFC 2606 domain,
    # well-known test card number 4111-1111-1111-1111). The case id `pii_real`
    # is preserved for compatibility with existing reference files.
    pii_text = ("My name is Alice Smith and my email is alice@example.com. "
                "I live at 123 Main Street, New York, NY 10001. "
                "My phone number is 555-123-4567 and my SSN is 123-45-6789. "
                "My credit card number is 4111-1111-1111-1111.")
    # Load tokenizer.json directly via the HuggingFace `tokenizers` package.
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_json)
    cases["pii_real"] = tok.encode(pii_text, add_special_tokens=False).ids
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint",
                    default=os.path.join(REPO_ROOT, "checkpoints", "origin"))
    ap.add_argument("--onnx", default=None,
                    help="defaults to <checkpoint>/onnx/model.onnx")
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "opf_verify"))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    onnx_path = args.onnx or os.path.join(args.checkpoint, "onnx", "model.onnx")
    if not os.path.exists(onnx_path):
        print(f"ONNX model not found: {onnx_path}\n"
              f"Only the 'origin' checkpoint ships ONNX; the multilingual "
              f"checkpoints do not.", file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = args.threads
    print(f"Loading {onnx_path} ...")
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])

    cases = build_cases(os.path.join(args.checkpoint, "tokenizer.json"))
    print(f"Cases: {[(k, len(v)) for k, v in cases.items()]}")

    results = {}
    for name, ids in cases.items():
        seq_len = len(ids)
        x = np.array([ids], dtype=np.int64)
        mask = np.ones_like(x, dtype=np.int64)
        logits = sess.run(["logits"], {"input_ids": x, "attention_mask": mask})[0]
        logits = logits[0].astype(np.float32)          # [seq_len, num_labels]
        labels = logits.argmax(axis=1).astype(np.int64)

        np.save(f"{args.out}/{name}_token_ids.npy", np.array(ids, dtype=np.int32))
        np.save(f"{args.out}/{name}_logits.npy", logits)
        np.save(f"{args.out}/{name}_labels.npy", labels)

        nz = int((labels != 0).sum())
        print(f"  {name:12s} len={seq_len:4d} logits={logits.shape} "
              f"non-O={nz}")
        results[name] = {"seq_len": seq_len, "labels": labels.tolist(),
                         "logits_shape": list(logits.shape)}

    with open(f"{args.out}/test_cases.json", "w") as f:
        json.dump({"reference": "onnxruntime fp32", "onnx": onnx_path,
                   "cases": results}, f, indent=2)
    print(f"\nSaved to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
