# Tokenizer component specification

Last updated: 2026-12-26

The [byte-BPE v1 contract](byte-bpe-v1.md) implements the local reference
backend. The broader product interfaces below outline future capabilities.

## Purpose and consumers

Provide tokenizer training, artifact inspection, and comparisons usable by
data researchers, model developers, and existing tokenizer users independently.
A user should be able to inspect or compare existing artifacts without training
a model or installing a dataset-curation system.

## Target standalone interfaces

| Capability | Explicit inputs | Intended outputs |
| --- | --- | --- |
| Train | Pinned corpus manifests/bytes, algorithm/backend, vocabulary size, sampling/seed, normalization and special-token policy | Tokenizer artifact bundle, content hash, complete training configuration/provenance, and tokenizer card |
| Inspect | Existing tokenizer artifact revision/hash and declared format/backend | Vocabulary/special-token/normalization summary, compatibility and integrity findings |
| Compare | Named artifact revisions/hashes and the same frozen evaluation corpus slices | Per-domain/language compression and token-count tables, applicable unknown-token behavior, coverage, and limitations |

A consumer can run the v1 training, inspection, projection and comparison
commands independently. Other artifact formats will have their own contracts.

## Boundary with dataset preparation

Model-data owns ingestion, curation, deduplication, split construction, dataset
manifests, and its encoding/packing pipeline. This component consumes an
explicitly supplied corpus; it does not silently broaden sources or choose a
train/evaluation split. It emits a selected tokenizer artifact rather than
rewriting another repository's dataset pipeline.

Corpus identity, slice membership, normalization, and measurement conventions
must be explicit for a comparison. Tokenizer compression measurements alone do
not prove downstream model quality. Open Evals remains the evaluation platform
when an experiment needs model-quality evidence.

## Next work

- [x] Implement a tiny CPU training and serialization path with a standard-library backend.
- [x] Load and inspect a pinned v1 artifact independently of training.
- [x] Define v1 vocabulary, normalization and special-token compatibility checks.
- [x] Compare two v1 artifacts on identical authored slices.
- [x] Emit an inspection summary and immutable artifact reference.
- [x] Exercise the existing pretokenized packer's projection interface across processes.
- [x] Extend [tokenizer cards](artifacts.md#reproduce-a-byte-bpe-card) with caller-maintained corpus rights and release provenance.

[Artifact requirements](artifacts.md) ·
[Original tokenizer blueprint](blueprint.md) · [Backlog](backlog.md)

## Acceptance

The standard-library archive runs independently under isolated Python.
V1 records the corpus, config and backend identity and verifies the artifact
after serialization. Wheel installation, external formats and downstream
training comparisons are separate acceptance scopes.
