# Pretokenized chat packing and audit v1

Last updated: 2026-11-19

This bounded prototype consumes authored token IDs and explicit token policy.
It implements neither a tokenizer nor a neural model. Model-tokenizers remains
the owner of vocabulary/normalization policy and artifact selection. Lab owns
study-specific model computations and comparisons.

## Native inputs

`ChatMessage(role, tokens)` has role system, user or assistant and an immutable
tuple of integer token IDs. `ChatExample(example_id, messages)` has a unique,
nonempty UTF-8 ID and an immutable message tuple. Native input containers are
validated before any layout is constructed; outputs use frozen dataclasses,
tuples, strings and immutable artifact bytes without borrowed mutable lists.

`TokenVocabulary(vocab_size, system_id, user_id, assistant_id, end_id, pad_id,
start_id=None, bos_id=None)` explicitly declares IDs. Special role/start/end/BOS
IDs are distinct; padding may alias end only. Content IDs are checked against
the vocabulary and retain their declared content origin. Supervision and
occupancy depend on origin annotations rather than token-value comparisons.

`PackingPolicy` fields are:

| Field | Allowed/default values |
| --- | --- |
| block_size | Integer 1..128; default 16. |
| max_example_tokens | Integer 1..block_size; default 16. |
| template | role or delimited; default role. |
| include_bos | Strict bool; default False. |
| supervision | assistant_content or all_content; default assistant_content. |
| supervise_message_end | Strict bool; default False. |
| padding_side | left or right; default right. |

Default sizes are independent explicit fields: changing block_size below 16
also requires an appropriate max_example_tokens value.

`pack_examples(examples, *, vocabulary, policy=PackingPolicy(), artifact=None)`
returns `PackedLayout`. An explicit vocabulary suffices for already-tokenized
inputs. No artifact, fitting, text encoding, backend import or network is needed.

## Optional supplied artifact

`load_tokenizer_artifact(raw_bytes, *, expected_sha256, revision)` consumes
strict UTF-8 JSON vocabulary metadata with exact fields:

```json
{"schema":"token-vocabulary/v1","vocab_size":32,"special_ids":{"system":1,"user":2,"assistant":3,"end":4,"pad":0,"start":5,"bos":6}}
```

The start and bos keys are required and may be null. The loader checks SHA-256
of original bytes, including whitespace, and retains the caller's explicit
revision. Duplicate keys, malformed schema, invalid IDs or hash mismatch fail.
The packer/auditor revalidate original artifact bytes and require its vocabulary
to match the separately supplied declaration.

For the local byte-BPE producer, supply the digest of its `project` output as
`expected_sha256` and the full artifact revision from `inspect` as `revision`.
Two full tokenizers can produce identical vocabulary metadata while assigning
different byte expansions to the same content ID. The caller verifies the full
tokenizer before encoding and supplies its revision. The packer verifies the
projection bytes, and the auditor checks the projection digest and supplied
revision against the layout.

## Rendering, truncation and packing

The role template emits `[role_id] content [end_id]` for each message. The
delimited template emits `[start_id, role_id] content [end_id]`. Optional BOS is
emitted once per example. Every real token retains its example ID, zero-based
local position, kind and role. BOS has no role; message controls/content/end
carry their original message role.

The fully rendered example is right-truncated to a prefix of at most
max_example_tokens. No end token is invented after truncation. Metadata records
original length, retained length, dropped token count and a strict truncation
flag. Truncated or empty-content examples can have zero supervised targets;
layout validity does not imply training readiness or a defined average loss.

Greedy next-fit packing preserves source order and places each whole retained
example in the current block if it fits, otherwise starts a new block. It never
splits an example, reorders to fill space or carries context across blocks.
Remaining slots are padded entirely on the declared side. Padding origins have
null example/local position/role and kind padding. Padding position ID is zero;
real position IDs reset to the example-local position, including after left pad.

## Targets and visibility

Eligible target tokens are assistant content under assistant_content, or
content in all roles under all_content. Message end is additionally eligible
only when supervise_message_end=True and its role is eligible. BOS/start/role
control positions never become eligible targets.

Row q stores the **already shifted** token ID at q+1 only when both are real,
belong to the same example, have adjacent local positions and q+1 is eligible.
Otherwise its target is -100. Do not shift these targets a second time. A role
or prompt query can therefore contribute a next-token prediction even though
that query's own token is not an eligible target. `PackedBlock.loss_mask` is the
tuple `target != -100`, without conflating query and target eligibility.

Attention is a dense boolean matrix: query q can see key k exactly when both
are real, share an example ID, and local_position(k) <= local_position(q).
Prompt/context tokens remain visible even when their own content is unsupervised.
All padding query rows and key columns are False. Real message ends remain real
context, including when end_id == pad_id. No mask is derived from ID equality.
Model consumers own handling of all-masked padding queries; no attention kernel
is implemented here.

For a complete supervised example, the last loss-bearing query bounds
the real token context used by its objective. A later unsupervised
message can change the input file and packed token array while every
scored context and label stays the same. A consumer comparing training
and held-out examples can use the prefix and aligned targets through
that query. Preserve the example's local position order when moving it
between blocks or padding layouts.
[SFT split contract](https://github.com/alvarovillalbaa/model-posttraining/blob/main/docs/specs/sft-v1.md#targets-and-bounds)

## Independent audit and serialization

`audit_layout(layout_or_json, examples, *, vocabulary, policy, artifact=None)`
returns immutable `AuditReport(passed, violations, checked_blocks, checked_tokens)`.
Original input errors raise ValueError. Malformed/manipulated candidate layouts
return passed=False. The auditor imports only contracts/input validation, not
the packer or its renderer. It independently reconstructs rendering, truncation,
next-fit groups, target edges, positions and every attention pair. Comparisons
check exact JSON types, so integer 1 cannot impersonate boolean True.

`PackedLayout.to_dict()` has exact top-level fields schema=`packed-chat/v1`,
vocabulary, policy, tokenizer, examples and blocks. Tokenizer is null or a
sha256/revision identity object. Each example summary contains example_id,
original_length, retained_length, truncated and dropped_tokens. Each block has
token_ids, origins, position_ids, targets and attention_mask. Each origin contains
example_id, local_position, kind and role. Wire sequences are JSON arrays;
native sequences are immutable tuples.

`AuditReport.to_dict()` uses schema=`packing-audit/v1`, passed, violations,
checked_blocks and checked_tokens. Checked token count includes padding slots.
CLI reports wrap layout and audit under schema=`packing-check/v1`.

## Bounds, CLI and proof limits

Batches contain 1..128 examples, each with 1..64 messages and at most 256 content
tokens per message; original total content is capped at 16384 tokens. Vocabulary
size is 1..65536, IDs are exact integers in range, and booleans/floats cannot
impersonate integer fields. IDs/revisions are at most 256 UTF-8 bytes. Artifacts
are at most 65536 bytes, and JSON input transport is at most 16 MiB. Unknown
templates/policies, duplicate example IDs and invalid masks/metadata fail.

The CLI accepts `--operation pack|audit --input FILE [--output NEW_FILE]`.
Input schema chat-packing-input/v1 contains vocabulary, policy and examples;
audit additionally requires layout. Policy fields may use declared defaults.
Artifact use requires all three options --tokenizer-artifact, --tokenizer-sha256
and --tokenizer-revision. Existing output files are never overwritten. Exit
codes are 0 for audit pass, 1 for layout violation and 2 for invalid input/I/O
or transport overflow.

The CLI supports a resource-constrained subset of the native batch domain.
Before stdout or file creation, it requires the actual serialized report to fit
16 MiB. For pack operation it additionally checks the prospective audit request:
the original input object plus the produced layout, serialized with sorted keys,
compact separators, ensure_ascii=False, allow_nan=False and a terminating
newline, must also fit 16 MiB. Accepted pack envelopes can therefore be audited
canonically with the same original inputs and artifact options. Extra transport
whitespace can still exceed the cap. Repeated long IDs and dense masks can make
a native-legal batch exceed this CLI limit; it is rejected before any report
publication. The native packer/auditor retains its full declared bounded domain.

Source tests establish this bounded template/mask contract. A subsequent,
separately approved offline job verified the exact local wheel in a fresh
isolated environment with 22 installed tests and actual CLI checks; the
canonical installed report (local Lab record `docs/results/2026/11-16/packing-installed-acceptance.md`)
and receipt (local Lab record `docs/results/2026/11-16/packing-installed-acceptance-v1.json`)
own that evidence. It does not establish publication, composition pin changes,
external trainer integration, compatibility with arbitrary framework label
conventions, real tokenizer encoding, training quality, optimal packing, corpus
lineage or a general data engine. Original unretained source provenance belongs
in an external dataset record; the layout records explicit truncation counts
and retained origins.
