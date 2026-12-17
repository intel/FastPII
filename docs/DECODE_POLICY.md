# Optional decode policy

The engine's plain path runs argmax over the per-token logits, applies the
optional label whitelist, decodes spans, merges adjacent same-category argmax
fragments (when `--no-merge` is not set), computes character ranges, applies
the generic rule layer, and normalizes overlapping ranges.

A checkpoint may ship a `decode_config.json` (plus a gazetteer file when
`boost.categories` is non-empty) to enable BIOES-constrained Viterbi decoding
and structured post-decode policy rules. **No config file means no policy**:
the mechanism stays inert and plain checkpoints keep their default behavior.
When Viterbi is enabled, argmax fragment merging is skipped because a legal
BIOES path can intentionally contain adjacent same-category spans (`E` followed
by `B`).

## Where files live

```
<checkpoint>/
  config.json          # id2label, architecture
  tokenizer.json
  model.safetensors
  decode_config.json   # optional
  gazetteer.tsv        # required when boost.categories is non-empty (named by boost.dict_file)
```

`--no-decode-stack` disables the whole layer regardless of the file. If
`decode_config.json` fails to parse or fails validation (for example,
`boost.categories` is non-empty while the configured dictionary file —
`gazetteer.tsv` by default — cannot be opened, or a `form_boosts` entry
references a category not listed in `boost.categories`), the server logs a
warning and disables the entire decode stack rather than partially loading it.
Confirm active policy at startup via the
`Decode stack: viterbi=… boost_cats=… post=… post_rules=N chunk_…` log line
(`post_rules` counts the primary named rescue/context rule blocks; `post=on`
with `post_rules=0` can still have simpler post guards active).

## Top-level keys

| Key | Meaning |
|---|---|
| `viterbi` | Decode with a BIOES-constrained path over raw logits instead of argmax |
| `viterbi_biases` | Object of six optional float transition biases (default `0.0`): `transition_bias_background_stay`, `transition_bias_background_to_start`, `transition_bias_inside_to_continue`, `transition_bias_inside_to_end`, `transition_bias_end_to_background`, `transition_bias_end_to_start` |
| `boost` | Gazetteer probability boost: `tau`, `categories` (exact BIOES label suffixes from `id2label`, e.g. `private_person`), `dict_file` (default `gazetteer.tsv`) |
| `form_boosts` | Per-category regex form boost with `category` (must appear in `boost.categories`), `pattern`, `tau`, optional `not_pre`, and optional `exact` block |
| `address_extend` | Right-extension of an address span: `category`, `pattern`, `max_chars`, `tau` |
| `trim_left` / `trim_right` | Characters removed at span boundaries (UTF-8 strings converted to codepoint sets) |
| `min_span_chars` | Per-category minimum codepoint length |
| `titles_pre` / `titles_post` | Title words checked before/after person spans (`title_pre_chars`, `title_post_chars`, `title_guard_cats`) |
| `service_numbers` | Numbers excluded from contact-detail spans |
| `chunk_tokens` / `chunk_halo` / `chunk_positions` | Chunking defaults; explicit `--chunk-tokens` and `--chunk-halo` CLI flags override `chunk_tokens` and `chunk_halo` (`chunk_positions` is config-only: `absolute` or `per_window`) |
| `post` | Table of named structural rules (`rescue`, `context`, `categories`, `person_title`) |

Minimal `viterbi_biases` example:

```json
{
  "viterbi": true,
  "viterbi_biases": {
    "transition_bias_background_stay": 0.0,
    "transition_bias_background_to_start": 0.0,
    "transition_bias_inside_to_continue": 0.0,
    "transition_bias_inside_to_end": 0.0,
    "transition_bias_end_to_background": 0.0,
    "transition_bias_end_to_start": 0.0
  }
}
```

`boost.categories` matches the exact category suffix after `B-`/`I-`/`E-`/`S-`
in the checkpoint's `id2label` (for example `private_person`, `private_address`).
A category listed in `boost.categories` that is absent from `id2label` receives
zero boost probability. The boost array carries two probabilities per configured
category: start (`max(B, S)`) and continuation (`max(I, E)`).

In contrast, `post.categories` maps canonical role names (`person`, `address`,
`date`, `phone`, `org`, `product`, `project`, `amount`) to the checkpoint's
actual label category names via lookup in `id2label` (missing roles disable
context guards that compare against them; account relabeling targets are
configured inside their respective context rules). Rescue rules that specify an
explicit target category intern that category name and can emit spans for it
when enabled. Policy patterns, thresholds, word lists, and category mappings are
supplied by `decode_config.json`. The exact key set and stage order live in
`src/decode/decode_post.cpp` and `src/decode/decode_l1.cpp`; the stage order is
part of the policy contract.

## Regexes

All patterns are UTF-8 ECMAScript and are matched in codepoint space (`std::wregex`),
so literal Unicode characters and explicit codepoint ranges behave consistently
and match offsets are codepoint offsets. Document-wide scans use
`for_each_match_bounded()` (`include/pii/bounded_regex.h`) to bound libstdc++
regex recursion depth and worst-case scan time, and policy patterns are capped
at `kMaxPolicyPatternChars` (1,024 bytes).

## Producing a config

There is no bundled generator. Author the file from your own calibration
process, keep it under version control next to the checkpoint, and validate it
with `PII_BUILD_ENGINE=ON` plus the decode-level checks under
`tests/integration/`. Regenerate and re-measure after changing any stage; the
biases and thresholds are part of the operating point, not free parameters.
