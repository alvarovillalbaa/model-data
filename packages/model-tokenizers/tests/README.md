# Reference tokenizer tests

Last updated: 2026-11-19

Run from the component checkout:

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

T1 cases check hand-calculated merges, overlap and tie rules, document
boundaries, UTF-8 roundtrips, special IDs, artifact validation, limits and
comparison denominators. T2 cases use authored files to exercise training,
inspection, projection, comparison and failure status through the real CLI.
They also build a zip archive and invoke it under isolated Python with site
initialization disabled.

Incremental decoding cases exercise a split UTF-8 character from raw byte
IDs and across a merge boundary, plus unfinished sequences, reserved IDs,
session closure and the cumulative decoded-byte limit.

`unit/test_fit.py` uses authored T1 corpora to check deterministic refit,
order and UTF-8 identity, the independently supplied merge budget, and
structurally valid alternate or truncated tables. The Lab handoff checks
both study entry points with real producer packages.
[Theory](../docs/references/theory.md#reproduce-the-learned-merges) · Lab integration tests (local Lab record `tests/integration/test_group_safe_splits.py`)
