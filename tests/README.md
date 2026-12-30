# Test contract

Last updated: 2026-11-21

Use native unittest with the explicitly selected package/environment. Authored
fixtures are **T2**; no private, network, database or provider data is used.

The existing packing unit/adversarial suites retain their historical layout.
New overlap tests are routed as follows:

- `unit/test_overlap.py`: pure lexical logic, hand scores, normalization and identity.
- `adversarial/test_overlap_rejection.py`: defensive schema/type/hash/resource rejection.
- `integration/test_overlap_cli.py`: actual subprocess CLI, temporary authored files,
  exclusive output publication, symlink/no-clobber and failed-publication cleanup.

From an explicit source checkout (source evidence only):

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p 'test_overlap.py' -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/adversarial -p 'test_overlap_rejection.py' -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/integration -p 'test_overlap_cli.py' -v
```

Temporary integration directories are task-owned and automatically removed on
success or failure. Separately installed acceptance must run with the target
isolated interpreter and exact installed source identities; setting PYTHONPATH
does not prove installation isolation.

The split unit suite checks transitive source bridges, raw and normalized
equivalence, all permutations of a small catalogue, quotas, provenance
and invalid input. The split CLI suite checks raw identity, duplicate keys
and exclusive destination behavior through real processes.
V2 checks include a transitive lexical chain, an exact fraction at the
threshold, distinct texts with score one, work bounds, and schema/policy
agreement at the CLI. Lab independently enumerates the graph and checks
what reaches a real tokenizer fit process.
Handoff result (local Lab record `docs/results/2026/11-19/lexical-group-splits.md`)

`unit/test_shards.py` checks next-fit capacity and exact fits, empty
validation, Unicode document identity, deterministic layout, invalid token
IDs, altered source metadata, and readback with missing, stale, reordered,
or rehashed payloads. The Lab trainer replay (local Lab record `docs/results/2026/11-20/token-shards.md`)
uses the real tokenizer, optimizer and portable model export.

The manifest preflight tests cover eleven metadata faults with zero payload
reads and zero visitor calls. A separate case checks a feasible manifest
whose actual document lengths violate next-fit. Another enumerates all
353 ordered four-document length combinations under capacities two, three
and four and compares eager and indexed readback.
Lab manifest preflight replay (local Lab record `docs/results/2026/11-20/token-shard-manifest-preflight.md`)

The optional re-encoding tests compare eager and indexed readback, count
one encoder call per checked document, and confirm later indexed reads
reuse the verified shard identity. Bad encoder values, changed token IDs
and shard integrity failures exercise the rejection and visitor boundaries.
Same-text training comparison (local Lab record `docs/results/2026/11-20/token-shard-encoding-verification.md`)

The byte-BPE revision check covers build, eager readback, and indexed
readback with matching, conflicting, and malformed revisions. The
conflicting transport has a valid new manifest digest. All three paths
reject it before invoking an encoder or payload callback. An opaque
authored revision remains valid.
Tokenizer identity and trainer test (local Lab record `docs/results/2026/11-25/token-shard-tokenizer-identity.md`)

The split lineage tests recompute manifest hashes after copying a held-out
ID, separating records linked by origin or lexical overlap, or changing
retained text. Invalid splits fail before encoding or indexed payload
reads. Lab repeats the copied ID case with the pinned byte-pair tokenizer.
Lab split independence result (local Lab record `docs/results/2026/11-20/token-shard-split-disjointness.md`)

Catalogue replay tests exercise v1 and v2, exact input pins, both read
paths, and recorded Unicode versions. Altered alias metadata and
catalogue-wide claims fail before any consumer callback runs.
[Catalogue replay contract](../docs/specs/token-shards-v1.md#replay-the-original-catalogue)
