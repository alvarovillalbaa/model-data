# Tokenizer artifact requirements

Last updated: 2026-12-26

These requirements describe the full artifact and provenance boundary.
The [local v1 artifact](byte-bpe-v1.md) defines the merge table and inspection
record for the reference backend.

A tokenizer artifact must have an explicit immutable revision and content hash.
The bundle/card should identify the serialization format and compatible backend,
vocabulary, normalization behavior, special-token IDs/policy, training corpus
manifest/hash and sampling/configuration/seed, dependency/code revisions, source
rights, and known limitations.

Inspection and comparison must preserve the supplied artifact identity.
Consumers must not interpret a mutable name as a pinned tokenizer or silently
substitute another artifact. Special-token IDs and normalization changes require
explicit compatibility decisions.

Model-data references the selected artifact when producing encoded/packed
shards; it owns those shard manifests and processing results. Model training
and inference consumers separately own their model/task compatibility checks.
Large artifact bytes live outside Git; this repository keeps small authorized
fixtures, specifications, configurations, cards, and references/hashes.

## Reproduce a byte-BPE card

`model_tokenizers.card.release_card(raw, expected_sha256=pin,
documents=ordered_texts, corpus_manifest_sha256=manifest_pin,
source_rights=rights, code_revision=revision, limitations=note)` verifies
the artifact, trains again on the supplied documents with the recorded
merge limit and requires identical serialized bytes. Use the original
ordered training corpus. The reference algorithm uses no random seed.

The result includes the card and the digest of its canonical UTF-8 JSON
with a trailing newline. The card preserves inspection metadata and the
declared provenance. Supply a nonempty list of rights references and a
specific source revision. The caller verifies the underlying permissions,
manifest and code revision independently.
