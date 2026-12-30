# model-data

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Data preparation
<!-- project-family:end -->

Last updated: 2026-11-10

Prepare reproducible datasets and shards for independent model consumers.

**Status: planned.** This repository contains specifications and an
implementation backlog. It has no executable engine or installable package.

## Data and tokenizer delivery

[model-tokenizers](packages/model-tokenizers/README.md) lives in this checkout as an optional component. The tokenizer owner fits and exports a frozen vocabulary. Data preparation can consume that artifact or another one, and can prepare text without one. Keep the two entry points and tests independent. Neither engine exists yet.

[2027 implementation plan](docs/roadmap/2027.md) · [Import revisions and original pull requests](docs/roadmap/imports.json)

The import records preserve the main tree and the later documentation review tree. The latter is the proposed package snapshot. Compare its Git tree ID with `git rev-parse HEAD:packages/NAME` at the migration revision. History and old revision links remain in the original repository. Review any later changes there before retiring its write path.

## Independent use

Read [the component specification](docs/specs/README.md) and
[dataset preparation backlog](docs/specs/backlog.md). The first implementation
should prepare a tiny local dataset without Lab, a GPU, or a tokenizer when
the task does not need tokenization.

## Ownership

Dataset ingestion, normalization, filtering, deduplication, split construction,
mixing, document/shard manifests, packing, dataset lineage, and data cards.

Tokenizer training, vocabulary/special-token policy, artifact inspection,
compression experiments, and tokenizer comparisons belong to
[model-tokenizers](packages/model-tokenizers/README.md). Model-data may encode and pack data using an
explicitly selected, hash-pinned tokenizer artifact; it does not train or
silently replace that tokenizer.

[model-distillation](https://github.com/alvarovillalbaa/model-distillation) owns teacher-registry, task,
teacher-response, verifier-result, and preference-pair contracts. Model-data owns
dataset/document/shard schemas and preserves an external producer's records
without becoming their semantic owner.

## Compose

Use independently, or register a pinned version in
[Lab](https://github.com/alvarovillalbaa/ai-lab). The boundary is explicit dataset
and optional tokenizer artifact references; no sibling checkout is required.

[Specification](docs/specs/README.md) ·
[Extraction provenance](docs/provenance/lab-provenance.json) ·
[Tokenizer boundary migration](docs/provenance/tokenizer-boundary-map.json)

MIT applies to the authored code and documentation. External datasets, tokenizer
artifacts, models, and dependencies retain their own terms.

[References](REFERENCES.md) · [Sources](SOURCES.md) · [Evidence limits](GAPS.md)
