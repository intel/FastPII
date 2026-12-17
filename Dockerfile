# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# FastPII service image.
#
#   mkdir -p fastpii-static
#   docker build -t fastpii .
#   docker run --rm -p 127.0.0.1:8081:8081 \
#     -v "$PWD/checkpoints:/models:ro" -v "$PWD/fastpii-static:/static:ro" fastpii \
#     --checkpoint /models/origin --threads 32 --static /static
#
# Build on the target CPU family (or a CPU whose enabled ISA features are a
# subset of the deployment host): the inference code is compiled for the build
# host's ISA (PII_NATIVE_ARCH=ON). A build proxy can be passed with the standard
# http_proxy/https_proxy build arguments; they are not kept in the image. Set
# BASE_IMAGE to select a compatible Ubuntu image for both build and runtime
# stages. Models are mounted at run time, never copied in.

ARG BASE_IMAGE=ubuntu:26.04
FROM ${BASE_IMAGE} AS builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl libtbb-dev libomp-dev \
    && rm -rf /var/lib/apt/lists/*
# Rust for tokenizers-cpp.
ENV RUSTUP_HOME=/opt/rust CARGO_HOME=/opt/rust PATH=/opt/rust/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
WORKDIR /src
COPY . .
# The container image ships only the runtime binaries; tests are run outside the image.
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPII_BUILD_TESTS=OFF \
    && cmake --build build --target pii_server pii_bench -j"$(nproc)"

FROM ${BASE_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
        libgomp1 libtbb12 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --no-create-home --shell /usr/sbin/nologin fastpii
COPY --from=builder /src/build/pii_server /src/build/pii_bench /opt/fastpii/
COPY --from=builder /src/VERSION /opt/fastpii/VERSION
# AMX tile kernels + oneDNN expert path; see README for thread tuning.
ENV PII_MOE_BRGEMM=1 PII_TBB_OMP_THREADS=1
USER fastpii
WORKDIR /opt/fastpii
EXPOSE 8081
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
    CMD curl -sf http://127.0.0.1:8081/api/info >/dev/null || exit 1
ENTRYPOINT ["/opt/fastpii/pii_server", "--port", "8081"]
CMD ["--checkpoint", "/models/origin", "--threads", "32"]
