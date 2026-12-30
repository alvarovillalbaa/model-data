# model-tokenizers

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Tokenization
<!-- project-family:end -->

Last updated: 2026-12-30

Train, inspect, and compare tokenizer artifacts independently of dataset
preparation and model training.

**Status:** A bounded byte-pair reference tokenizer runs locally on Python
3.11+ using the standard library. It trains, inspects, exports and compares
its own v1 artifacts. The [fixed UTF-16 reference](docs/specs/utf16-escaped-v1.md)
also supplies a pinned 65,536-entry vocabulary without a fitted corpus.
The [byte-BPE release card](docs/specs/artifacts.md#reproduce-a-byte-bpe-card)
replays training before attaching the supplied rights and code references.

## Independent use

Run this example from the checkout in a disposable scratch directory:

```sh
tokenizer_tmp=$(mktemp -d)
trap 'rm -f "$tokenizer_tmp/tokenizer.json"; rmdir "$tokenizer_tmp"' EXIT
PYTHONPATH=src python3 -B -m model_tokenizers train examples/corpus.json \
  --max-merges 2 > "$tokenizer_tmp/tokenizer.json"
tokenizer_digest=$(shasum -a 256 "$tokenizer_tmp/tokenizer.json" | cut -d ' ' -f 1)
PYTHONPATH=src python3 -B -m model_tokenizers inspect "$tokenizer_tmp/tokenizer.json" \
  --sha256 "$tokenizer_digest"
```

Inspection reports two merges and 265 vocabulary entries. The [theory note](docs/references/theory.md)
derives the merge order and explains why the metadata projection has its own
digest. The [v1 contract](docs/specs/byte-bpe-v1.md) lists the CLI and Python API.
Use the [test guide](tests/README.md) to replay the artifact and handoff checks.
The [incremental decoding example](docs/references/theory.md#incremental-utf-8)
shows how a serving runtime can interpret generated tokens as they arrive.

## Local wheel

Use `model-tokenizers train` and `model-tokenizers inspect` with the same
arguments as the example above. The installed package is `model_tokenizers`.
The checkout also has a `src/__main__.py` shim for a standalone Python archive.
Build and verify a local wheel (local Lab record `docs/references/local-wheel-verification.md`)

## Ownership

Tokenizer fitting/training, vocabulary and special-token policy, normalization
compatibility, artifact inspection, compression evaluation, domain/language
comparisons, tokenizer cards, and hash-pinned tokenizer artifact requirements.

[model-data](https://github.com/alvarovillalbaa/model-data) owns dataset ingestion, curation, deduplication,
splits, encoding/packing pipelines, dataset/shard manifests, and data cards.
Model-data may consume one of this component's pinned tokenizer artifacts;
it must not train or silently change the selected tokenizer.

## Compose

Consume a dataset/corpus manifest from model-data or another producer. Export
an explicit tokenizer artifact reference for any compatible data pipeline,
trainer, inference adapter, or tokenizer comparison consumer. The artifact
boundary carries revision, content hash, format/backend compatibility,
normalization behavior, and special-token policy. For Model Data's existing
packer, export the `token-vocabulary/v1` projection with the selected full
tokenizer revision. The packer consumes already encoded token IDs.

When fitting on a split manifest, keep its retained training order and
check the tokenizer's `corpus_sha256` against the ordered text array.
Lab tests that handoff with exact and lexical split policies.
Worked corpus check (local Lab record `docs/results/2026/11-19/lexical-group-splits.md`)

For token shards, load the pinned full artifact and supply its encoder and
vocabulary projection to Model Data. The Lab replay checks stored ordinary
token IDs by re-encoding each original document with that loaded artifact.
Token shard handoff (local Lab record `docs/results/2026/11-20/token-shards.md`)

If a study retains the fit corpus and merge budget, verify that the loaded
artifact's merge table reproduces from them before using it for comparison.
[Fit verification API](docs/specs/byte-bpe-v1.md#verify-the-fit)

[Target interfaces](docs/specs/README.md) ·
[Artifact requirements](docs/specs/artifacts.md) ·
[Extraction provenance](docs/provenance/lab-provenance.json)

MIT applies to the authored code and documentation. Corpora, imported tokenizer
artifacts, backend libraries, and models retain their own terms.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
