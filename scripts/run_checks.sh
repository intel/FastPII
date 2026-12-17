#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Single entrypoint for portable, model and benchmark checks.
#
#   ./scripts/run_checks.sh portable        # parser + decoder (no weights)
#   ./scripts/run_checks.sh model <ckpt>    # packed isolation and service gates
#   ./scripts/run_checks.sh bench <ckpt>    # in-process inference benchmark
#
# The model tier needs an AVX-512 BF16 CPU, a checkpoint and enough RAM for the
# weights. It starts its own servers; do not run it next to another benchmark.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
jobs=${JOBS:-$(nproc)}

die() { echo "error: $*" >&2; exit 1; }

configure() {
    local dir=$1; shift
    cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release "$@"
}

case ${1:-} in
portable)
    configure build-portable -DPII_BUILD_ENGINE=OFF -DPII_BUILD_SERVER=OFF
    cmake --build build-portable -j "$jobs"
    ctest --test-dir build-portable --output-on-failure
    ;;
model)
    ckpt=${2:-checkpoints/origin}
    [ -d "$ckpt" ] || die "checkpoint not found: $ckpt (see scripts/download_model.py)"
    configure build
    cmake --build build -j "$jobs"
    ctest --test-dir build --output-on-failure

    # Packed batching must not change labels, and the isolation control must fail.
    PII_MOE_BRGEMM=1 ./build/pii_bench --checkpoint "$ckpt" --threads "${THREADS:-32}" --verify-packed
    if PII_MOE_BRGEMM=1 PII_UNSAFE_NO_SEGMENT_CLAMP=1 \
        ./build/pii_bench --checkpoint "$ckpt" --threads "${THREADS:-32}" --verify-packed >/dev/null 2>&1; then
        die "isolation negative control passed; the test itself is not effective"
    fi
    echo "isolation negative control: PASS (failed as required)"

    python3 tests/integration/verify_server_robustness.py --binary build/pii_server \
        --checkpoint "$ckpt" --threads "${THREADS:-32}" --port 18091
    python3 tests/integration/verify_server_batching.py --binary build/pii_server \
        --checkpoint "$ckpt" --threads "${THREADS:-32}" --port 18092
    python3 tests/integration/verify_server_chunking.py --binary build/pii_server \
        --checkpoint "$ckpt" --threads "${THREADS:-32}" --port 18093
    python3 tests/integration/verify_worker_protocol.py --binary build/pii_server \
        --checkpoint "$ckpt" --threads "${THREADS:-32}"
    python3 tests/integration/smoke_test.py --binary build/pii_server \
        --checkpoint "$ckpt" --threads 8 --port 18094
    ;;
bench)
    ckpt=${2:-checkpoints/origin}
    [ -x build/pii_bench ] || die "build pii_bench first (scripts/run_checks.sh model)"
    for len in 119 512 2048; do
        for _ in 1 2 3; do
            PII_MOE_BRGEMM=1 PII_SEQ_LEN=$len ./build/pii_bench \
                --checkpoint "$ckpt" --threads "${THREADS:-32}" --bench --iters 30 |
                awk -v n="$len" '/^Avg:/ {print n, $0}'
        done
    done
    echo "Compare medians of interleaved runs; the server's latency_ms is not a timer."
    ;;
*)
    sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
