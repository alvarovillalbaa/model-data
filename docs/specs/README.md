# model-data specification

Last updated: 2026-12-26

Local source supports [JSON Lines ingestion](ingestion-v1.md),
[group splits](group-splits-v1.md), [token shards](token-shards-v1.md) and
[chat packing and audits](chat-packing-v1.md). Package metadata declares empty
runtime dependencies. The earlier packing candidate passed offline wheel/fresh-install
acceptance under a new task-scoped 64 MiB exception; see
Lab's installed report (local Lab record `docs/results/2026/11-16/packing-installed-acceptance.md`)
and receipt (local Lab record `docs/results/2026/11-16/packing-installed-acceptance-v1.json`).

The newer [lexical-overlap/v1 candidate](lexical-overlap-v1.md) adds a bounded,
tokenizer-free API and separate module CLI. Fourteen source tests pass for
identity, hand similarity scores, defensive bounds and actual publication.
Its separate package phase passed all 36 installed model-data tests and actual
independent CLI checks. The separate complete A11 learning matrix, source repeat,
installed/source comparison and live readback also passed; the
A11 result (local Lab record `docs/results/2026/11-17/contamination-study.md`) records
that exact scope. Historical packing receipts retain their earlier boundary.

## Responsibility

Own dataset/document/shard preparation: ingestion, rights/source records,
normalization, filtering, exact/fuzzy deduplication, frozen train/validation/test
splits, mixing, manifests, deterministic sharding, packing, and data cards.

Tokenizer training and research are owned by
[model-tokenizers](../../packages/model-tokenizers/README.md). Teacher/task/verifier/preference record
semantics are owned by [model-distillation](https://github.com/alvarovillalbaa/model-distillation). The
[data schema scope](../../data/schemas/README.md) records these boundaries.

## Target standalone interface

| Operation | Explicit inputs | Intended outputs |
| --- | --- | --- |
| Prepare dataset | Source revisions/content hashes, data rights, preprocessing/filter configuration, split policy, seeds | Curated records and dataset/document manifests with lineage and split identity |
| Encode and pack, when needed | Prepared dataset manifest and a selected tokenizer artifact reference with revision/hash | Encoded/packed shards and manifests binding the exact dataset, tokenizer, and packing configuration |

These broader operations remain target capabilities. The narrower implemented
CLI and JSON layout follow [chat-packing-v1.md](chat-packing-v1.md).
A bounded [group-split interface](group-splits-v1.md) prepares a small local
catalogue with exact deduplication, group quotas and complete source lineage.
A bounded [token-shard contract](token-shards-v1.md) encodes a selected
split with an explicit caller-supplied tokenizer and provides exact readback.
A dataset pipeline can run without tokenizer processing. When tokenization is
requested, consume the selected artifact through its declared backend/interface;
do not fit a tokenizer, change its special-token IDs, or infer a mutable latest
revision inside dataset preparation.

## Next work

- [x] Implement [local JSONL ingestion, filtering and deduplication](ingestion-v1.md).
- [x] Define frozen group-disjoint splits and lineage for a bounded local catalogue.
- [ ] Extend deterministic manifest generation to general dataset and shard preparation.
- [x] Preserve declared source rights, input/output hashes, configuration and split lineage for JSONL.
- [x] Add bounded pretokenized chat packing with optional pinned vocabulary metadata; encoding remains planned.
- [x] Demonstrate standalone source execution and independent mask/layout audit without Lab or a tokenizer engine.
- [x] Validate the exact local wheel and fresh isolated installation under the separately approved 64 MiB task exception.

[Inherited data blueprint](blueprint.md) retains original data requirements.
Tokenize/pack steps there mean consuming a chosen tokenizer; tokenizer training
and comparison requirements now have their own owner. Historical provider/data
statements there are not newly verified facts.

[Dataset backlog](backlog.md) ·
[Preserved pre-split source](../provenance/pre-tokenizer-split/README.md)

## Acceptance

The bounded implementation declares its dependencies and includes authored
fixtures and focused unit/adversarial checks. Pretokenized packing can omit a
tokenizer artifact entirely; when supplied, original artifact bytes, revision,
vocabulary size and special IDs are validated and retained. No tokenizer is
fitted, invoked or inferred. An independent auditor reconstructs expected
rendering/packing without calling the packer.

[Component source checks](../results/2026/11-16/packing-checker.md),
Lab's standalone numerical report (local Lab record `docs/results/2026/11-16/packing-contract.md`)
and v2 receipt (local Lab record `docs/results/2026/11-16/packing-contract-v2.json`)
define the source and numerical boundaries. Separate installed acceptance
verified one offline wheel, one fresh environment, 22 installed tests and actual
CLI checks, without dependency changes or network. No publication, composition
pin update, general data engine, real SFT run or framework-wide correctness is
established.
The CLI enforces a 16 MiB report and prospective audit-request envelope before
publication, so it supports a transport-bounded subset of the native domain.
