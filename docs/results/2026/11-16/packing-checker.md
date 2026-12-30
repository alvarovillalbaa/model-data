# Pretokenized packing checker source result

Last updated: 2026-11-16

Status: bounded local prototype; source checks below retain their original
scope, with later installed acceptance linked below. The implementation renders
two declared chat templates, prefix-truncates and next-fit packs whole examples, and independently
audits origin, position, shifted-target and visibility semantics. Existing
blueprints, split provenance and source snapshots remain unchanged.

## Executed component checks

From model-data:

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/adversarial -v
PYTHONPATH=src python3 -B -m model_data --input examples/chat-packing.json
git diff --check
```

Observed for corrected source v2: 16 unit tests and six adversarial tests passed.
The unit suite includes
the 16-case product of two templates, padding sides, supervision policies and
message-end policies, with truncation enabled. Hand references cover exact token
IDs, target/query shifts, origins, reset positions, within-example context and
padding visibility. Other checks cover end-ID/pad-ID aliasing, empty content,
zero-target truncation, source-order next-fit grouping, immutable snapshots,
optional-artifact operation and actual raw artifact hash/revision retention.

The adversarial suite rejects 22 layout mutation controls across attention,
targets, source origins, positions, token identity, coverage, provenance and
strict JSON field/type semantics. Further probes reject malformed inputs,
duplicate IDs, mutable containers, invalid IDs/roles, hash mismatch, unknown
policies and all declared content/size limits. The original-content token limit
is checked before truncation. The CLI fixture passed; native CLI checks verified
audit failure and preservation of an existing output file.

The independent auditor does not call pack_examples or its rendering helper.
Packing works on already supplied token IDs with an explicit vocabulary and
without any tokenizer artifact or engine. Supplying the authored artifact is
an additional provenance check, never fitting or encoding.

## Resource correction and preserved v1

The initial 20-test source suite and 72-case Lab numerical result remain
historical v1 evidence. A read-only resource audit found a native-legal batch
whose 73,177-byte input produced a 17,139,461-byte report and required a
17,212,496-byte audit request, exceeding the 16 MiB input limit. The actual
[finding](../../../../../lab/docs/results/2026/11-16/packing-contract-resource-finding-v1.json)
and [pre-correction source archive](../../../sources/packing-contract-source-v1.json)
are preserved. The numerical comparison was valid for its recorded smaller
cases; it did not prove general CLI roundtrip resource behavior.

The v2 correction retains the 16 MiB limit and rejects before stdout/file
creation if either the actual report or prospective compact audit request
exceeds it. Two small mocked-cap regressions independently exercise report
overflow and audit-request overflow while the report still fits. Both verify
no output for a new path, unchanged existing bytes and empty stdout. Native
packing bounds are unchanged; the CLI is explicitly a transport-bounded subset.

## Cross-owner evidence and limits

Lab owns the [packed/unpacked numerical comparison](../../../../../lab/docs/results/2026/11-16/packing-contract.md)
and [v2 receipt](../../../../../lab/docs/results/2026/11-16/packing-contract-v2.json),
including exact source export identities, study inputs and computational fault
controls. This component owns only reusable layout/mask semantics; it imports
neither Lab nor a sibling checkout.

No wheel build, fresh installation, dependency download, network, provider,
GPU or model-training operation occurred in these source checks. Storage Guard
did not authorize build/install allocation at that stage, and the earlier closed
exception for other components supplied no authority.

A subsequent explicit 64 MiB approval covered one offline wheel build and one
fresh isolated environment for this exact uncommitted candidate. All 22
installed tests and actual CLI checks passed, with no network, downloads or
dependency changes. Observed peak temporary storage was 286720 bytes (280 KiB),
not an OS-enforced quota. The canonical
[installed report](../../../../../lab/docs/results/2026/11-16/packing-installed-acceptance.md)
and [receipt](../../../../../lab/docs/results/2026/11-16/packing-installed-acceptance-v1.json)
own that separate proof and exception lifecycle. Publication, composition pin
changes and external trainer integration remain outside this result.

These are source and authored-reference results, not arbitrary tokenizer/chat
template compatibility, a real SFT run, corpus-scale preparation or a scientific
release. Zero-target layouts remain explicit rather than being reported as
successful zero-loss training examples. The numerical model and its limits
belong to the separately recorded Lab study.
