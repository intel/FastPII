#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Download privacy-filter model checkpoints from HuggingFace."""
import argparse, os, sys
from huggingface_hub import snapshot_download

MODELS = {
    "origin": "openai/privacy-filter",
    "multi": "OpenMed/privacy-filter-multilingual",
}

def main():
    parser = argparse.ArgumentParser(description="Download privacy-filter model checkpoints")
    parser.add_argument("--model", choices=list(MODELS) + ["all"], default="all",
                        help="Which model to download")
    parser.add_argument("--output", "-o", default="./checkpoints",
                        help="Output directory (default: ./checkpoints)")
    parser.add_argument("--revision", default="main",
                        help="HuggingFace Hub git revision/commit to pin (default: main)")
    args = parser.parse_args()

    models = list(MODELS) if args.model == "all" else [args.model]
    for name in models:
        repo = MODELS[name]
        dst = os.path.join(args.output, name)
        print(f"Downloading {repo} → {dst}")
        os.makedirs(dst, exist_ok=True)
        snapshot_download(repo, local_dir=dst, revision=args.revision)
        print(f"  Done: {dst}")

if __name__ == "__main__":
    main()
