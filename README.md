# FastPII

A C++ CPU inference engine **designed and optimized for Intel® Xeon® processors
with [Intel® Advanced Matrix Extensions (Intel® AMX)](https://www.intel.com/content/www/us/en/products/details/processors/xeon/features/advanced-matrix-extensions.html)**,
targeting [OpenAI Privacy Filter](https://github.com/openai/privacy-filter) and
compatible fine-tunes, including the public
[multilingual checkpoint](https://huggingface.co/OpenMed/privacy-filter-multilingual).

FastPII is built to run PII detection directly on **Intel® Xeon® CPUs** using
dedicated **Intel® AMX tile kernels** for the sparse Mixture-of-Experts (MoE)
and projection matrix products (falling back to AVX-512 via oneDNN BRGeMM when
AMX is unavailable). It supports packed batching, long-document chunking,
optional checkpoint-supplied decoding, and a standalone or multi-process HTTP
service.

The repository contains the engine and its service, not any particular model,
deployment or domain corpus. See [architecture](docs/ARCHITECTURE.md),
[API](docs/API.md), [decode policy](docs/DECODE_POLICY.md), and
[secure deployment guidance](docs/API.md#secure-deployment).

## Target hardware and build requirements

- **Primary target platform**: Linux (x86-64) on **Intel® Xeon® processors with
  [Intel® AMX](https://www.intel.com/content/www/us/en/products/details/processors/xeon/features/advanced-matrix-extensions.html)**
  — recommended on **Intel® Xeon® 6 processors with P-cores**, and also
  supported on 5th and 4th Gen Intel® Xeon® Scalable processors.
- **Minimum CPU requirement for inference**: x86-64 CPU with **AVX-512 BF16**
  support (non-AMX CPUs use the oneDNN BRGeMM path). CPUs without AVX-512 BF16
  and non-x86 architectures cannot run the inference engine (only the portable
  parser/decoder tests can be built with `PII_BUILD_ENGINE=OFF`).
- **Build toolchain**: CMake 3.20+, a C++20 compiler with Intel® AMX / AVX-512
  support, oneTBB, OpenMP, and Rust/Cargo for the tokenizer. Build on the target
  Intel® Xeon® CPU family when using the default `-march=native`
  (`PII_NATIVE_ARCH=ON`) flags so Intel® AMX instructions are enabled at compile
  time.

## Build

oneDNN 3.13.1, tokenizers-cpp, cpp-httplib and JSON for Modern C++ are fetched at
pinned revisions by `cmake/Dependencies.cmake` (with Rust crates locked in
`cmake/tokenizers.Cargo.lock`), while OpenMP and oneTBB come from system
packages; none of them is copied into this repository. For offline builds, supply
`FETCHCONTENT_SOURCE_DIR_*` overrides (such as `FETCHCONTENT_SOURCE_DIR_ONEDNN`
and `FETCHCONTENT_SOURCE_DIR_TOKENIZERS_CPP`, plus the JSON and httplib trees)
or `dnnl_DIR` for a prebuilt oneDNN 3.13.1 with ukernel support, together with a
pre-populated Cargo cache.

For Ubuntu, install `build-essential cmake git python3 libtbb-dev libomp-dev`
and a Rust toolchain (Python 3 is required when `PII_BUILD_TESTS=ON`, the
default; service integration scripts also use the Python `tokenizers` package).
Then:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

## Get a public model and run

```sh
python3 -m pip install huggingface_hub
python3 scripts/download_model.py --model origin --output checkpoints
mkdir -p static
PII_MOE_BRGEMM=1 ./build/pii_server \
  --checkpoint checkpoints/origin --port 8081 --threads 32 --static static
```

```sh
curl -s http://127.0.0.1:8081/api/filter \
  -H 'Content-Type: application/json' \
  -d '{"text":"Contact Alice Smith at alice@example.com."}'
```

Set `PII_MOE_BRGEMM=1` to enable the Intel® AMX tile kernel / oneDNN BRGeMM
MoE path (enabled by default in the container image; without it, the engine uses
the baseline oneDNN matmul path). `pii_server` listens on `0.0.0.0` with no
built-in TLS or authentication — keep it behind host firewall rules or an
authenticated TLS reverse proxy, and always pass `--static` pointing to a
dedicated empty/public directory (see [secure deployment](docs/API.md#secure-deployment)).

Choose thread count by measurement; the logical CPU count is not a tuning rule.
Run `./build/pii_server --help` to list CLI options, and see [API](docs/API.md)
for the HTTP and worker contracts.

## Container image

```sh
mkdir -p fastpii-static  # keep this directory empty unless serving public files
docker build -t fastpii .
docker run --rm -p 127.0.0.1:8081:8081 \
  -v "$PWD/checkpoints:/models:ro" -v "$PWD/fastpii-static:/static:ro" fastpii \
  --checkpoint /models/origin --threads 32 --static /static
```

The image contains `pii_server` (entrypoint, listening on port 8081) and
`pii_bench` under `/opt/fastpii`, runs as an unprivileged user and expects the
model to be mounted. The inference code is compiled for the build host's
instruction set (`-march=native`), so build on the target CPU family (or a CPU
whose enabled ISA features are a subset of the deployment host).
Behind a proxy, pass `--build-arg http_proxy=... --build-arg https_proxy=...`;
these build arguments are not kept in the image.

## Long documents

Each layer attends to 128 tokens on each side, so a token's receptive field spans
at most 1,024 tokens on each side across the 8 layers. Documents longer than
`--chunk-tokens` (default 1024) are split into chunks with `--chunk-halo`
tokens of context on each side (default 128; capped by
`(PII_MAX_SEQ - min_emit) / 2`, where `min_emit` defaults to 256, so the default
2,048 ceiling caps halo at 896 and a halo of 1,024 with emit 1,024 requires
`PII_MAX_SEQ >= 3072`). With absolute positions and a halo of 1,024, chunking
covers the full theoretical receptive field (within normal floating-point
tolerances). To process documents up to 16k tokens in one forward, raise the
per-forward budget as well:

```sh
mkdir -p static
PII_MAX_SEQ=20480 PII_MOE_BRGEMM=1 ./build/pii_server --checkpoint checkpoints/origin \
  --port 8081 --threads 32 --max-batch-tokens 20480 --chunk-tokens 16384 --chunk-halo 1024 \
  --static static
```

A larger forward budget also lets short requests wait behind one long forward;
size it for the expected mix. A checkpoint's `decode_config.json` may prescribe
its own chunking (for example a fine-tune evaluated on short windows); it
applies unless the CLI flags are given. See [decode policy](docs/DECODE_POLICY.md).

## Multi-process execution

```sh
mkdir -p static
PII_MOE_BRGEMM=1 ./build/pii_server --checkpoint checkpoints/origin \
  --worker "$PWD/build/worker.sock" --threads 32
./build/pii_server --checkpoint checkpoints/origin \
  --scheduler "$PWD/build/worker.sock" --port 8081 --static static
```

Each worker owns one model and serialized forward. The front owns HTTP,
tokenization, admission, chunking and final response processing. On multi-NUMA
systems, place workers deliberately and benchmark one workload at a time.

## Verify and benchmark

```sh
./scripts/run_checks.sh portable          # parser and decoder; no weights
./scripts/run_checks.sh model checkpoints/origin
```

Or run the individual gates:

```sh
PII_MOE_BRGEMM=1 ./build/pii_bench --checkpoint checkpoints/origin --threads 32 --verify-packed
PII_SEQ_LEN=119 PII_MOE_BRGEMM=1 ./build/pii_bench \
  --checkpoint checkpoints/origin --threads 32 --bench --iters 30
```

For portable checks without compiling the inference engine, follow
`CONTRIBUTING.md`. Service-level checks live under `tests/integration/`. Server
latency fields are not benchmark timers.

The supported architecture is fixed: hidden 640, eight layers, 128 experts/top-4,
14Q/2KV, head size 64. Models with other architectures are rejected. Label count
and optional decode policy vary with the checkpoint.

## Layout

```
include/pii/     public engine, checkpoint and decode interfaces
src/engine/      weights, attention, MoE, forward orchestration
src/decode/      optional BIOES Viterbi and checkpoint decode policy
src/server/      queue, IPC, worker, scheduler, postprocessing, HTTP
tests/           C++ probes plus service-level Python checks
tools/           benchmark and diagnostic binaries
```

## License

Apache-2.0 for first-party code. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
Model weights are obtained and licensed separately by their publishers.

This project is not affiliated with or endorsed by OpenAI. "Open Privacy Filter"
identifies the model family this engine implements.
