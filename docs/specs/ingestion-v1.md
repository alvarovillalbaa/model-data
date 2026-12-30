# Pinned JSON Lines ingestion

Last updated: 2026-12-26

```python
from model_data.ingest import ingest

release = ingest(raw_bytes, expected_sha256=source_pin, licenses=["authored"],
                 min_chars=2, max_chars=4096,
                 policy={"equivalence": "exact_bytes", "seed": 3,
                         "group_counts": {"train": 2, "validation": 1, "test": 1}})
texts = release["corpora"]["train"]["documents"]
```

Supply 2–128 UTF-8 JSON lines, at most 2 MiB together, one
[group-split record](group-splits-v1.md) per line. Each original document
must fit 4,096 UTF-8 bytes. Pin the whole file including line endings.
Confirm permissions independently before providing the license allowlist.
One unapproved license rejects the full input.

The pipeline normalizes to NFC and then constructs groups over every row.
A duplicate or short record can still connect two source groups. Set quotas
for connected groups before filtering. The smallest record ID in an
equivalence class represents that class. Length limits count Unicode code
points of its normalized text, inclusive. If filtering empties a requested
partition the call fails.

The result includes the original file pin, normalized split manifest pin,
configuration, per-row lineage and one ordered document array per split.
Each corpus digest covers its compact JSON text array encoded in UTF-8 with
a final newline. The byte-BPE trainer accepts that order directly.
Only the training view should reach fitting code. Keep the full result
private when it includes reserved evaluation text. This output is separate
from the unfiltered manifest consumed by the token-shard API.
