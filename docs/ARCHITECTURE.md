# Architecture and ownership

## Scope

One fixed sparse token-classification architecture, compatible label spaces and
checkpoint-supplied decoder policies. The executable supports standalone HTTP,
an AF_UNIX compute worker, and a weightless scheduler front. The mathematical
engine has no dependency on the service.

## Module map

| Module | Responsibility | Dependencies |
|---|---|---|
| `include/pii` | Public engine, checkpoint and decode interfaces | Standard library; engine header also exposes oneDNN types |
| `src/checkpoint/safetensors.cpp` | Checked JSON/tensor metadata and mmap lifetime | JSON, standard library/POSIX |
| `src/engine/environment.h` | Existing diagnostic/runtime environment semantics | Model configuration |
| `src/engine/numeric_ops.h` | Inline BF16 conversion and SIMD arithmetic | BF16 type, x86 intrinsics |
| `src/engine/primitives.h` | Cached matmul/BRGeMM handles, the AMX tile kernel and packing operations | oneDNN, x86 intrinsics |
| `src/engine/runtime.{h,cpp}` | Process-wide primitive caches, TBB arena, timing, inline row dispatch and the dense projection dispatch (`dense_forward`) | oneDNN, TBB, OpenMP |
| `src/engine/weights.cpp` | Weight validation/loading/packing and scratch capacity | Checkpoint reader, runtime |
| `src/engine/attention.cpp` | RoPE tables and the attention forward | Runtime and numeric helpers |
| `src/engine/moe.cpp` | Routing, expert row aggregation, expert computation and deterministic residual | Runtime and numeric helpers |
| `src/engine/model.cpp` | Segment metadata and complete forward/prediction orchestration | Attention/MoE, decoder math |
| `src/decode/viterbi.cpp` | BIOES path construction, shared predecessor maximization and backtracking | Standard library only |
| `src/decode/decode_l1.cpp` | Checkpoint decode configuration, boost/trie/form/boundary stages | JSON, bounded regex, post stages |
| `src/decode/decode_post.cpp` | Ordered structural rescue/context policy execution | Checkpoint policy data, bounded regex |
| `src/server/state.h` | Job/document/config types and the one process-owned `Runtime` | Engine, decode, tokenizer |
| `src/server/runtime.cpp` | The single server runtime instance and negotiated execution limits | Runtime state |
| `src/server/queue.cpp` | Admission, chunk construction, cancellation, retirement, SJF/aging collection | Runtime state; no HTTP calls |
| `src/server/compute.cpp` | Standalone packed forward and per-job retry | Queue, engine |
| `src/server/ipc.cpp` | Framing, AF_UNIX connection | POSIX; no model policy |
| `src/server/protocol.{h,cpp}` | Worker frame validation and the binary-logit codec; self-contained (no runtime state) so the wire contract can be checked without a loaded model | JSON; no model policy |
| `src/server/worker.cpp` | Compute protocol over validated frames | IPC, protocol, engine, configuration |
| `src/server/distributed.cpp` | Worker pool dispatch, response delivery, retry and reaping | IPC, protocol, queue |
| `src/server/configuration.cpp` | Bootstrap wiring of checkpoint labels/policy and chunk defaults | Runtime state, decode/engine |
| `src/server/postprocess.cpp` | Span repair/merge, label whitelist, legacy rules, char ranges and masking, final range normalization; pure functions on explicit inputs | Bounded regex, JSON; no runtime state |
| `src/server/text_offsets.cpp` | Tokenizer-derived exact byte offsets | Tokenizer, runtime state |
| `src/server/http_api.cpp` | HTTP validation, routes and response serialization | Queue, offsets, postprocessing |
| `src/server/app.cpp` | CLI, startup ordering, mode selection, signals and shutdown | Service modules |
| `src/server/main.cpp` | Executable entry | `app` |

`tools/` contains the production benchmark entrypoint and optional low-level
diagnostics. `tests/` contains probes linked against the real modules; integration
scripts exercise owned service processes. Third-party dependencies are obtained
at configure/build time or linked from system packages rather than stored in
this repository (see `cmake/Dependencies.cmake` and `NOTICE`).

## Dependency and lifecycle rules

Engine/checkpoint/decode modules never include a server header. Bootstrap may
configure several runtime fields before threads start; request processing must
respect their ownership and locking contracts.

`server::Runtime` is defined once in `src/server/runtime.cpp`. Its constructor only
default-constructs state; startup work occurs explicitly in `app`. The engine's
primitive cache also has one process-wide owner. This preserves the engine's
single-model, serialized-forward contract; an additional `PiiEngine` object does
not create an independent backend.

The queue mutex guards queued jobs, shutdown, and queued-plain accounting.
Document cancellation/counts and job completion retain their separate atomic or
mutex protection. One document owns its request; the request does not own the
document. `retire_chunk` is the only completion path for chunk results.

HTTP callbacks reference an immutable `HttpContext` created before the HTTP
server. It outlives the server and its callbacks. All tokenizer operations share
the tokenizer mutex. A scheduler sets its own OpenMP thread-local configuration
before it executes any dense forward work.

## Numeric placement

Numeric helpers, row dispatch and RMSNorm remain inline in private headers to
avoid making a structural cleanup an implicit kernel/code-generation change.
Attention, routing, reduction and decode expressions retain their ordering.
Before moving one of these helpers out of line, measure it and run numerical
parity checks. There is no implicit fast-math or LTO switch.

## Where a change belongs

- HTTP fields/status codes: `http_api`; queue policy: `queue`; framing: `ipc`;
  worker frame validation: `protocol`.
- Model math and buffers: `engine`; checkpoint format validation: `checkpoint`.
- A new checkpoint-specific phrase/pattern/threshold: checkpoint policy data.
- A decoder mechanism: its named decode stage, with a matching reference case.
- CLI/bootstrap wiring: `app`/`configuration`, not a numerical helper.
