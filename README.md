# model-data

<!-- project-family:start -->
> **Project family:** [AI Research Lab](https://github.com/alvarovillalbaa#ai-research-lab) · **Area:** Data preparation
<!-- project-family:end -->

Last updated: 2026-12-30

Prepare reproducible datasets and shards for independent model consumers.

The [reference preparation API](docs/specs/reference-v1.md) binds a supplied
65,536-entry tokenizer, source permissions and four disjoint partitions.
Its small synthetic example exports only training and validation sequences.
The [predeclared catalogue](docs/specs/catalogue-v1.md) handles up to 8,192
records in memory, including the 2,048 full documents needed for a single
pass over the 300M engineering schedule. It verifies source permissions and
partition boundaries before exposing ordered train and validation views.

**Status: bounded local prototype, version 0.1.0.** A standard-library package
renders declared chat templates, prefix-truncates and packs pretokenized
examples, then independently audits loss targets, origin coverage, positions
and attention masks. [Pinned JSONL ingestion](docs/specs/ingestion-v1.md)
adds license admission, normalization, length filtering and disjoint
corpora. General quality scoring and fuzzy removal remain planned. Package metadata has no
runtime dependencies. The
packing-only candidate passed one offline wheel build, one fresh isolated
installation, 22 installed tests and actual CLI checks under a separately
approved 64 MiB task exception. The canonical
installed report (local Lab record `docs/results/2026/11-16/packing-installed-acceptance.md`)
and receipt (local Lab record `docs/results/2026/11-16/packing-installed-acceptance-v1.json`)
record that local proof. It does not establish publication, composition pin
changes or an external trainer integration.

An additional [lexical overlap candidate](docs/specs/lexical-overlap-v1.md) now
compares exact bytes, casefold/whitespace-normalized text and token-set Jaccard
signals with explicit rational thresholds and input/policy identities.
Fourteen focused source tests pass. Run `python -m model_data.overlap --help`;
no tokenizer/model is needed. The old packing installation receipt does not
cover this new module. Its new package phase (local Lab record `docs/results/2026/11-17/contamination-installed-packages-v1.json`)
passed three wheels, two isolated environments and all 36 installed model-data
tests, including a data-only consumer. The complete A11 matrix, exact source
repeat, installed/source comparison and actual artifact readback also passed;
all owned temporary roots are removed. Read
the bounded result (local Lab record `docs/results/2026/11-17/contamination-study.md`) and
frozen protocol (local Lab record `experiments/contamination/PROTOCOL-v1.md`) for observed
false positives, missed paraphrase pairs and measured benchmark effects.

The [group-split interface](docs/specs/group-splits-v1.md) builds a bounded
catalogue manifest by connecting declared origins and equivalent text before
selection. It retains one representative per text equivalence class and
preserves the dropped rows in lineage.
The v2 request can also keep token-set near-duplicate candidates together.
It records the passing links and uses the chosen exact policy for removals.
[Lexical grouping example](docs/references/theory.md#near-duplicate-links-create-transitive-split-constraints)

The [token-shard API](docs/specs/token-shards-v1.md) consumes one prepared
split and an explicit pinned tokenizer. It builds bounded ordered shards
and verifies every document before exposing records to a trainer.
Its indexed reader can retrieve one record from its source shard after a
complete verification pass. [Indexed readback](docs/specs/token-shards-v1.md#indexed-readback)

## Data and tokenizer delivery

[model-tokenizers](packages/model-tokenizers/README.md) lives in this checkout as an optional component. The tokenizer owner fits and exports a frozen vocabulary. Data preparation can consume that artifact or another one, and can prepare text without one. Keep the two entry points and tests independent. Each includes a bounded local implementation.

[2027 implementation plan](docs/roadmap/2027.md) · [Import revisions and original pull requests](docs/roadmap/imports.json)

The import records preserve the main tree and the later documentation review tree. The latter is the proposed package snapshot. Compare its Git tree ID with `git rev-parse HEAD:packages/NAME` at the migration revision. History and old revision links remain in the original repository. Review any later changes there before retiring its write path.

## Independent use

Read [dataset identity, leakage, and acceptance](docs/references/theory.md) for
the concepts and analytical examples behind the broader planned preparation
pipeline. The bounded packing implementation is documented below.

Run the authored fixture from this checkout without installing anything:

```sh
PYTHONPATH=src python3 -B -m model_data --input examples/chat-packing.json
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -v
PYTHONPATH=src python3 -B -m unittest discover -s tests/adversarial -v
```

The minimum-version acceptance (local Lab record `docs/results/2026/11-21/minimum-python-owner-suites.md`)
exercises the complete suite on Python 3.10, including the split CLI's raw
digest and exclusive-output checks.

The input contains token IDs already. An explicit `TokenVocabulary` supplies
the chosen IDs; no tokenizer artifact, engine, fitting or encoding is required.

```python
from model_data import (
    ChatExample, ChatMessage, PackingPolicy, TokenVocabulary,
    audit_layout, pack_examples,
)

vocabulary = TokenVocabulary(32, 1, 2, 3, 4, 0, 5, 6)
policy = PackingPolicy(block_size=8, max_example_tokens=8,
                       include_bos=True, supervise_message_end=True)
examples = (ChatExample("answer", (ChatMessage("assistant", (10,)),)),)
layout = pack_examples(examples, vocabulary=vocabulary, policy=policy)
assert layout.blocks[0].targets == (-100, 10, 4, -100, -100, -100, -100, -100)
assert audit_layout(layout.to_dict(), examples, vocabulary=vocabulary, policy=policy).passed
```

Targets are already next-token aligned: row q predicts token q+1 when that
token is eligible, adjacent and in the same example. The role-control query can
therefore predict assistant content while the control token itself is never a
target. Prompt tokens remain causal attention context. Padding never contributes
to targets or attention, including when its ID equals the real message-end ID.

To bind a supplied vocabulary metadata artifact, pass all explicit identities:

```sh
PYTHONPATH=src python3 -B -m model_data --input examples/chat-packing.json --tokenizer-artifact examples/token-vocabulary.json --tokenizer-sha256 1d42e6a29cddf1618776ce942e0e3e1293f3bf0f72005263d6ed3e1982287521 --tokenizer-revision authored/v1
```

The loader validates original raw bytes and declared IDs; it does not infer or
change tokenizer policy. `--output NEW_FILE` creates a new JSON report without
overwriting a result. `--operation audit` accepts an input with a candidate
`layout` and checks it independently. Exit codes are 0 for a valid layout, 1
for a detected layout violation, and 2 for invalid input/I/O or transport
overflow. Before publishing a pack result, the CLI requires both its report and
the compact original-input-plus-layout audit request to fit 16 MiB, including
their terminating newline. Large legal native batches can therefore be rejected
by the CLI resource gate without creating an output file.

[The packing contract](docs/specs/chat-packing-v1.md) defines templates, mask
semantics, truncation, bounds and serialization.
[Source checks](docs/results/2026/11-16/packing-checker.md) record 22 component
tests. Lab owns the separate packed/unpacked numerical study (local Lab record `docs/results/2026/11-16/packing-contract.md`)
and v2 receipt (local Lab record `docs/results/2026/11-16/packing-contract-v2.json`).
The [preserved v1 source archive](docs/provenance/packing-contract-source-v1.json)
and recorded CLI resource finding retain the pre-correction evidence.
Source-export execution alone was not an installation result. The subsequent
separately approved offline job supplies the installed proof linked above; the
earlier closed exception for other components supplied no authority for it.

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
