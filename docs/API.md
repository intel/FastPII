# HTTP and worker contracts

| Endpoint | Contract |
|---|---|
| `GET /api/info` | Version, model/labels, execution mode and thread information |
| `POST /api/filter` | JSON `text` (string); optional `runs` (integer, default 1, clamped to 1–100) |
| `POST /api/tokenize` | Tokenization helper |
| `GET /api/stats` | Queue, batching, chunk, rule and rejection counters |

`/api/filter` accepts text, not externally supplied token IDs. Missing or empty
`text`, non-string `text`, malformed JSON, or `token_ids` returns 400 (note:
non-integer `runs` currently triggers an internal JSON type error / 500);
payloads over 8 MiB or configured document limits return 413; admission
exhaustion returns 503 with `Retry-After: 1`. An individual bad job does not
invalidate other jobs in a packed batch.

- Use `char_ranges[].range` to extract entities from the original text: offsets
  are Unicode codepoints, not UTF-8 bytes.
- `spans[].start/end` are token offsets; `spans[].text` is empty.
- `masked_text` uses disjoint normalized character ranges.
- Timing fields (`latency_ms`, `min_ms`, `avg_ms`, `max_ms`, `e2e_ms`) are
  diagnostic API fields, not benchmark timers (`max_ms` currently reports total
  compute time across `runs`; chunked requests report `latency_ms=0` and
  `tokens_per_sec=null`). Measure full request latency with a client clock.
- Queue admission counts a document as one request regardless of chunk count;
  `/api/stats.queue_depth` reports queued jobs and is a different quantity.
- CLI notes: `--checkpoint PATH` is required; `--no-decode-stack` disables
  checkpoint `decode_config.json` policy; `--chunk-policy exact` selects a
  512-token halo.

The private AF_UNIX protocol uses a four-byte length prefix and JSON payloads.
Workers validate sizes, offsets, positions and flags before computation. Raw
logits use base64 FP32 payloads; boost probabilities travel with each result.
`defer_decode` is explicit and requires `want_logits`. Requesting logits alone
retains decoded labels, including compatibility with older front/worker pairs.

## Secure deployment

The HTTP server listens on `0.0.0.0` and currently has no bind-host option,
built-in client authentication or TLS. It is not safe to expose directly to an
untrusted network. Both requests and responses may contain sensitive text.
Restrict access to the backend with network isolation and host firewall rules;
place an authenticated TLS-terminating reverse proxy in front of it for remote
access, and ensure clients cannot bypass the proxy. Protect the proxy-to-backend
connection too: use an isolated local network, or encrypt and authenticate that
hop when it crosses a trust boundary. Configure proxy logs and retention so they
do not capture sensitive request or response bodies.

For a local Docker deployment, the README example publishes the container port
on host loopback only. Confirm that the Docker version, network/firewall rules,
and IPv4/IPv6 configuration enforce the intended reachability; do not use host
networking or a public port mapping unless an equivalent access control is in
place. On a direct host deployment, `--port` changes only the port, not the bind
address; use firewall rules or a network namespace to restrict backend access.

The default static-file root is the current working directory. Always pass
`--static` with a dedicated directory containing only files intended to be
publicly served; an empty directory is suitable when no static files are needed.
Keep checkpoints, credentials, logs, and other private files outside it. Run the
service as an unprivileged user, mount checkpoints read-only, and put worker
sockets in a private directory accessible only to the worker and scheduler.
The worker socket is created with mode `0600`; processes using it must run as
the owning user. A worker rejects overlong socket paths and, in a private
directory, replaces an existing socket but refuses any other existing object.
Keep the socket directory and its path private from untrusted writers to prevent
replacement races. Limit request sizes
and rates at the trusted proxy and set appropriate service queue/document limits
for the deployment.

The command-line, environment defaults and emitted field names are part of the
compatibility contract. Tests verify the actual service; this document does not
redefine its error wording or startup logging.
