# Source-connected dataset splits v1

Last updated: 2026-11-19

Supply a complete local JSON catalogue. Each record has a unique
`record_id`, a nullable `group_id`, the original `text`, and declared
`source_uri`, `source_revision` and `license` fields. The split manifest
preserves these source assertions for every record, including discarded
duplicates. The caller selects the catalogue and its permitted usage.

```sh
PYTHONPATH=src python3 -B -m model_data.splits --input CATALOGUE.json \
  --sha256 EXPECTED_RAW_DIGEST --output NEW_MANIFEST.json
```

The input schema is `model-data.group-split-input/v1` with `records` and
`policy` fields. The Python API is `model_data.splits.prepare_split(records,
policy=...)`. The policy selects `exact_bytes` or `normalized_exact`,
a nonnegative signed 64-bit `seed`, and `group_counts` for train,
validation and test. Train and test each require at least one group.
Validation can have zero groups. Counts must sum to the connected-group count.

## Group, deduplicate, then assign

1. Connect two records whose comparison bytes match or whose non-null
   origin IDs match. `normalized_exact` compares Unicode casefolded text
   with whitespace collapsed. It records the runtime Unicode version
   and preserves the original text. `exact_bytes` compares UTF-8 bytes.
2. Identify whole connected groups from the full catalogue. For each
   equivalent text, keep the row with the smallest record ID. A dropped
   row still contributes its graph edges and retains its lineage.
3. Derive each group digest from its sorted distinct comparison digests
   and declared origin IDs. Order groups by the SHA-256 of the canonical
   JSON pair of seed and group digest, with the group digest as tie-break.
   Allocate whole groups to train, validation, then test, using the
   requested group counts. The retained rows inside each split are ordered
   by record ID.

If A shares normalized text with A2 and A2 shares an origin with B,
all three stay in the same split. A2 may be discarded as a duplicate.
B remains distinct and keeps its group membership through A2.
Quotas apply to groups. Unequal group sizes can yield unequal record
counts even when group counts are equal.

## Evidence and bounds

The `model-data.group-split-manifest/v1` result carries the canonical
catalogue and policy digests, allocation and retained text arrays, each
split's content digest, and one lineage row per source record. A lineage
row binds raw text, comparison bytes and the full canonical record.
The CLI also records the raw request digest. Permuting the input array
changes that raw digest and leaves the canonical split unchanged.
Canonical objects use sorted keys, compact UTF-8 JSON and a final newline.

The catalogue supports 2–128 records and text up to 4,096 UTF-8 bytes per
record. The CLI caps input and output at 2 MiB. It publishes to a new path
only after validating the manifest. It writes to stdout when the output
path is omitted, and exits 2 for invalid input or an I/O failure.

Disjointness covers the declared origin links and selected exact text
equivalence. Unrecorded relationships, paraphrases, substring overlap
and general contamination need separate evaluation. A tokenizer consumer
fits the retained training text and checks its own ordered corpus identity.

## Optional lexical links in v2

For near-duplicate candidates, submit `model-data.group-split-input/v2`
and add `lexical_link` to the existing policy. The native `prepare_split`
API selects v2 when the policy contains this field.

```json
{"method": "token_jaccard", "numerator": 2, "denominator": 3}
```

The splitter compares every unordered pair of distinct record IDs using
the overlap analyzer's casefolded whitespace token sets. It links records
at or above the threshold using integer cross-products. Each positive
pair joins the same graph as exact equivalence and declared origin.
Related records move together before quotas are checked. The selected
`equivalence` still controls which records are retained.

A `model-data.group-split-manifest/v2` includes `lexical_links` with
`pairs_compared`, `token_work` and ordered positive `edges`. Each edge
preserves `left_id`, `right_id`, `intersection` and `union`. The policy
binds the threshold, tokenization, normalization and Unicode version.
V2 supports up to 256 whitespace tokens per record and 2,097,152
pairwise work units, where each unordered pair costs the sum of its two
set sizes. The 2 MiB CLI output limit includes the edge evidence.
Choose group quotas against the connected-component count. A quota
mismatch reports the observed group count and publishes no manifest.

[Worked example and limits](../references/theory.md#near-duplicate-links-create-transitive-split-constraints)
