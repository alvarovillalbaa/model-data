# Deterministic token shards v1

Last updated: 2026-11-21

`model_data.shards.build_shards` consumes the exact bytes of a v1 or v2
[group split manifest](group-splits-v1.md), its independently expected SHA-256,
and one named split. Supply the SHA-256 of the selected full tokenizer, a
`TokenizerArtifact` loaded from its pinned vocabulary projection, and an
explicit `encode(text)` callable from that tokenizer. The encoder is a caller
dependency. Load its full artifact and check the relationship between it and
its vocabulary projection before making this call.

For a revision beginning with `byte-bpe/v1@sha256:`, the suffix must equal
the separately supplied full tokenizer SHA-256. The builder and both readers
reject a contradictory or malformed revision before encoding, opening shard
payloads, or visiting records. Other revision labels are caller-defined.
[Worked example](../references/theory.md#agree-on-the-full-tokenizer-before-encoding)

```python
from hashlib import sha256
from model_data.shards import build_shards, read_shards

bindings = dict(split_manifest=split_bytes, split_manifest_sha256=split_digest,
                split="train", tokenizer_sha256=tokenizer_digest,
                vocabulary_artifact=projection)
bundle = build_shards(**bindings, encode=selected_tokenizer.encode, max_tokens=1024)
manifest_digest = sha256(bundle.manifest).hexdigest()
# Carry the manifest digest through a trusted input record for the reader.
records = read_shards(bundle, expected_manifest_sha256=manifest_digest, **bindings)
```

## Source manifest checks

The builder and both readers verify the policy digest and the canonical
inventory digest for train, validation, and test. Every retained record ID
appears in exactly one split. For every retained record, the shard layer
recomputes the raw UTF-8 digest and the comparison digest under the declared
equivalence policy. `exact_bytes` uses the raw text. `normalized_exact`
case-folds the text and joins whitespace-delimited words with a single
space. The record's split and both digests must match its lineage entry.
The recorded group, non-null origin, comparison digest, and raw text digest
must each stay within a single split. Declared aliases must agree with their
representatives' group and comparison digest.

For all lineage entries, including dropped aliases, `exact_bytes` requires
the raw and comparison digests to be equal. Under `normalized_exact`, all
entries with the same raw digest must claim the same comparison digest.
[Worked alias check](../references/theory.md#check-duplicate-claims-for-discarded-rows)

For v2, the shard layer recomputes the lexical scores from the retained
representatives, using the representative's normalized text for each alias.
It evaluates every unordered pair of declared record IDs, including aliases.
The positive edges, pair count, and token work must agree with the manifest.
Every qualifying edge must stay within one split, even when an edge is absent
from the recorded evidence. V1 accepts no lexical link policy or evidence.
[Worked lexical replay](../references/theory.md#recalculate-lexical-links-from-retained-representatives)

The builder and readers reconstruct connected groups from the lineage's
comparison digests, origin IDs and, for v2, recomputed lexical links. They
recompute the group digests and smallest-ID representatives, then replay
the recorded seed and quotas. The group table, each row's lineage, and the
per-split group counts must agree with that reconstruction.
[Worked allocation example](../references/theory.md#replay-the-seeded-group-allocation-from-lineage)

These checks finish before encoding or any shard payload is read. An empty
validation inventory is supported. Different Unicode database versions are
compatible when the retained comparison digests and lexical evidence agree.
When an actual mapping differs, use a runtime with compatible Unicode data
to reproduce verification.
[Split independence example](../references/theory.md#check-split-independence-before-encoding)

### Replay the original catalogue

Supply `split_request` and `split_request_sha256` together to the builder
or either reader. The request is the original bounded UTF-8 v1 or v2
[split request](group-splits-v1.md), and its digest comes from a separate
trusted record. Keep the `split_manifest_sha256` binding as well.

```python
records = read_shards(
    bundle, expected_manifest_sha256=manifest_digest, **bindings,
    split_request=catalogue_bytes, split_request_sha256=expected_catalogue_digest,
    encode=selected_tokenizer.encode,
)
```

Model Data verifies the request digest and rebuilds the entire canonical
split manifest. The saved manifest must match byte for byte, including the
raw request digest, every discarded row's provenance, and the recorded
Unicode version when the policy uses it. Use the producer's Unicode database
version for exact replay of those policies. A native `prepare_split` result
has no raw-request digest. Use a manifest emitted by the split CLI or the
canonical output from `decode_request` when opting into this check.

Catalogue mismatches fail before the encoder, shard reader, or record visitor
runs. The request check is optional and leaves the shard format and payload
bytes unchanged. The caller still establishes whether the catalogue source
and its declared rights are trustworthy.
[Worked catalogue example](../references/theory.md#bind-the-split-to-the-original-catalogue)

## Ordered next-fit layout

The builder invokes the encoder once per retained document, in record-ID
order. Append a complete document to the current shard if it fits. Otherwise
start a new shard. Budgets range from 1 to 4,096 tokens per shard. Each document
must be nonempty after encoding and fit the budget. IDs must be ordinary
integer vocabulary tokens. Structural tokens, padding, and framing belong to
the downstream consumer. An empty validation split produces a manifest with
zero shards.

| Artifact | Recorded fields |
| --- | --- |
| `model-data.token-shard-manifest/v1` | Exact source-manifest and selected-split digests, split name, tokenizer revision and full digest, vocabulary digest, `ordered-next-fit/v1` policy and max tokens, aggregate counts, ordered shard index/digest/size/count descriptors |
| `model-data.token-shard/v1` | Zero-based index and ordered records with ID, UTF-8 text SHA-256, and ordinary token IDs |

Both outputs use canonical UTF-8 JSON with sorted keys, compact separators
and one final newline. The input split manifest is at most 2 MiB. A bundle
covers at most 128 records, with an independent 65,536-byte bound on the
transport manifest and each shard. The returned `TokenShards` contains the
manifest bytes plus an ordered tuple of shard bytes. The caller selects the
storage format, filesystem transaction, and transport authority.

## Readback

Supply the independent manifest digest, exact source and tokenizer bindings,
and every shard in index order. Both readers check the canonical manifest
bytes, declared policy, descriptor fields, aggregate counts and next-fit
constraints that follow from those counts before reading any shard.
The record counts must agree with the selected source split.
`read_shards` also verifies the actual payload contents, document identity,
ordering, vocabulary, counts and boundaries before returning any
`TokenizedRecord`. Missing, reordered, extra, or repinned incompatible
artifacts fail the read. To bind the group assignment and lineage to the
original source catalogue, pass the [catalogue inputs](#replay-the-original-catalogue).

### Verify the exact encoding

Pass `encode=selected_tokenizer.encode` to either reader to verify
each document against the selected tokenizer. Supply the encoder from
the tokenizer artifact loaded with its independently expected digest.
Model Data checks the provided artifact identities. The caller binds
the encoder to that full artifact.

```python
records = read_shards(bundle, expected_manifest_sha256=manifest_digest,
                      encode=selected_tokenizer.encode, **bindings)
```

Each encoder result must be a list or tuple of integer IDs exactly matching
the saved token sequence. The reader checks shard structure and integrity
before invoking the encoder. A mismatch prevents visits from that shard
and aborts the read. Omitting `encode` selects structural readback.
[Why exact token order matters](../references/theory.md#verify-the-token-sequence-used-for-training)

## Indexed readback

Use `open_indexed_shards(manifest_bytes, read_shard=..., expected_manifest_sha256=..., **bindings)`
with the same manifest, source and tokenizer identities. The `read_shard`
callback takes the zero-based shard index and returns its exact bytes. Opening
validates the manifest before invoking the callback. It then validates every
shard and the actual next-fit boundaries before returning a reader. The reader
retains record offsets and verified SHA-256 digests.
`len(reader)` is the selected record count. `reader.read(position)` reads only
the shard containing that zero-based record and verifies its bytes again.
With `encode` supplied, encoding verification takes place during open.
Later reads use the pinned shard bytes verified during that scan.

The caller owns the transport and the directory inventory. The reader asks
only for the shards declared in the pinned manifest. A caller with a file
directory can enforce an exact inventory and use bounded file reads in its
callback. The source manifest, vocabulary, shard and record limits stay in
effect. The reader holds no corpus of decoded shards after opening.
Eager and indexed training comparison (local Lab record `docs/results/2026/11-20/indexed-token-training.md`)

`reader.read_many(positions)` takes a list or tuple of up to 128 zero-based
positions and returns a tuple of records. It validates all positions before I/O,
groups requests by shard, and verifies the bytes of each selected shard once.
Results follow the input order and include repeated positions. An empty request
returns an empty tuple. Each call revalidates its shards, and a failed read or
digest check raises before returning any rows from the batch.
Batch readback and training measurements (local Lab record `docs/results/2026/11-20/indexed-token-batch.md`)

To derive a consumer identity during the initial scan, supply
`visit_record(position, record)` to `open_indexed_shards`. The callback receives
each record after its shard's content and descriptor checks, in logical order.
Later payload errors can still prevent the index from opening. Treat visits
as provisional and keep their effects private until open returns. If the
callback raises, the error aborts the open.
Single-pass startup and restore (local Lab record `docs/results/2026/11-20/indexed-token-scan.md`)

When using the visitor with Model Pretraining, open the index inside the
trainer's scan callback. The trainer can then check a caller-supplied
manifest identity before the first shard read. A compatible restore
still scans and verifies the full layout.
[Trainer restore ordering](https://github.com/alvarovillalbaa/model-pretraining/blob/main/docs/references/replay.md#check-compatibility-before-opening-the-dataset)

Lab's single-pass entry point uses the visitor to build the trainer's
ordered row hashes. It supplies the pinned encoder when opening, then uses
the verified shard hashes for later batch reads. Runnable comparison (local Lab record `experiments/indexed_token_training/README.md`)
