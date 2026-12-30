# Dataset identity, leakage, and reproducible preparation

Last updated: 2026-11-21

The local package implements bounded [pretokenized packing](../specs/chat-packing-v1.md)
and [source-connected splitting](../specs/group-splits-v1.md). The
[specification](../specs/README.md) describes the broader preparation targets.
The separate [lexical overlap contract](../specs/lexical-overlap-v1.md)
implements bounded exact/normalized/Jaccard analysis as a separate source
candidate. It does not deduplicate records, create splits or certify semantic
contamination. Its independent installed package checks and the controlled
main learning/replay/installed equivalence study passed. The
A11 result (local Lab record `docs/results/2026/11-17/contamination-study.md`) retains
known false positives, missed true pairs, model-performance effects and limits.

## The question a dataset pipeline answers

Which source records, transformations, and sampling decisions produced the bytes
that a model saw? A dataset name alone cannot answer this: an upstream revision,
normalization rule, filter threshold, or split policy can change the population.
Preserve original source identity, rights metadata, configuration, and output
content hashes. Retain counts of kept/rejected records and reasons so a failed
or unexpectedly small preparation run remains inspectable.

## Duplicate groups are the unit of split independence

Suppose normalization removes edge whitespace. Records `A = "alpha"` and
`A2 = " alpha "` have different original bytes but the same normalized text.
If A enters training and A2 enters evaluation, distinct record IDs do not make
the evaluation independent of training content. Lee et al. study how duplicate
data and train-test overlap affect language-model evaluation in
[Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499).

A conceptual exact-content group can use a hash of normalized bytes together
with the normalization policy identity. Keep the original-byte hash separately:
normalization may erase distinctions needed for source audit. Fuzzy grouping
needs its own similarity definition and thresholds; exact hashing cannot prove
the absence of near-duplicates, paraphrases, or semantic contamination.

## Worked split example

For four source records A, A2, B=`"beta"`, and C=`"gamma"`, the declared
normalization gives three content groups: `{A,A2}`, `{B}`, and `{C}`.
One tiny deterministic allocation is:

| Split | Content groups | Source records retained in lineage |
| --- | --- | --- |
| Train | alpha | A, A2 |
| Validation | beta | B |
| Test | gamma | C |

Whether the output keeps one canonical record or both weighted records is a
separate deduplication policy. In either case the alpha group stays in one
split. The acceptance invariant is empty intersection of group identities across
splits, alongside accounted source lineage. A fixed seed alone cannot enforce
this if split assignment happens before duplicate grouping.

Declared origins and duplicate links can overlap. Suppose A and A2 have
the same text after casefolding, and A2 and B came from one source.
Their connected component is `{A, A2, B}`. If deduplication discards A2
first, it also discards the link that connects B to A. Grouping first
preserves that bridge. The split manifest records both the discarded
duplicate and the surviving distinct text B. [Group allocation contract](../specs/group-splits-v1.md)

## Near-duplicate links create transitive split constraints

Jaccard resemblance divides the number of shared tokens by the total
number of distinct tokens in either record. To compare a score of `i/u`
with a threshold of `p/q`, check `i × q ≥ p × u`. Exact integer
comparison keeps pairs exactly on the cutoff. Broder defines the
same set ratio over document shingles. This implementation uses sets
of individual whitespace tokens. [Broder, On the Resemblance and Containment of Documents](https://www.cs.princeton.edu/courses/archive/spr05/cos598E/bib/broder97resemblance.pdf)

Suppose A contains `alpha bravo charlie delta echo`, B replaces `echo`
with `foxtrot`, and C replaces `delta` in B with `golf`. At a `2/3`
cutoff, A–B and B–C each have four shared tokens out of six. A–C
has three out of seven. The pair test is non-transitive, while its
split constraint is transitive. Putting either link across the split
violates the declared policy, so all three belong to one component.
Any declared origin sibling of C joins that component too.

Grouping changes where examples can land. Exact deduplication separately
decides which examples to keep. Taking the transitive closure can yield
a large component when many records share a template, which reduces the
number of usable independent groups. Word order and repeated tokens
are discarded by the score. Semantic equivalence needs stronger
evidence, including paraphrases that share little vocabulary.
Lab's audit and tokenizer handoff (local Lab record `docs/results/2026/11-19/lexical-group-splits.md`)

### Recalculate lexical links from retained representatives

Under `exact_bytes`, an alias shares the representative's raw bytes. Under
`normalized_exact`, it shares the representative's normalized text by the
declared duplicate rule. Token-set Jaccard uses that normalized text. This
lets the shard reader reconstruct lexical pairs for all declared record IDs
using retained text. Two aliases still count as two records when the producer
counts pairs and token work.

`red green blue` and `red green gold` share two words and have four words in
their union. A cutoff of `1` allows them in separate splits. A cutoff of `1/2`
links them, so the split must keep them together. Changing the cutoff and
recomputing the manifest digest leaves an old empty edge list inconsistent
with the rule. Shard preflight recalculates the edge before calling the shard
encoder or opening any payloads.
Lab threshold regression (local Lab record `docs/results/2026/11-20/token-shard-lexical-replay.md`)

### Check split independence before encoding

A hash binds a reader to a specific set of bytes. Split independence is a
property of the records described by those bytes. In the Lab fixture,
copying `holdout-needle` from test into train and recomputing both hashes
passed the original check. The extra document contributed 32 tokens,
increasing the training inventory from 48 to 80. Once the document enters
training, an evaluation on that document can no longer measure held-out
performance.

Different IDs can still describe related examples. Checking the split of
both endpoints of every declared link keeps each connected component in
one split. Along A–B–C, A and B must agree and B and C must agree, so A
and C must agree too. The shard preflight checks the source relationships
declared in lineage and recomputes the lexical edges for those records.
Audit the source catalogue separately for missing rows or source links.
Worked Lab example (local Lab record `docs/results/2026/11-20/token-shard-split-disjointness.md`) · [Source manifest checks](../specs/token-shards-v1.md#source-manifest-checks)

Under `normalized_exact`, `Reading room` and `  READING   ROOM ` both
become `reading room`. Their raw UTF-8 digests differ, and a lossless byte
tokenizer can recover each original from its distinct token sequence. The
equivalence policy uses case folding and whitespace collapse. It applies
no NFC or NFKC transformation. Recomputing the comparison digest from every
retained row tests whether the manifest describes the data under that policy.
A tokenizer fit verified against the ordered training rows establishes which
texts formed the vocabulary and merges. Held-out equivalence depends on
the texts in the other splits as well.
[Python case folding](https://docs.python.org/3/library/stdtypes.html#str.casefold) · Worked tokenizer handoff (local Lab record `docs/results/2026/11-20/token-shard-comparison-policy.md`)

### Check duplicate claims for discarded rows

Only the selected representative keeps its text after deduplication. Each
discarded row still lists a raw text digest and a comparison digest. Under
`exact_bytes`, both digests are computed from the same byte sequence. If a
discarded row claims the raw digest of `archive` and the comparison digest
of `catalogue`, the claim contradicts that policy even without either text.

Normalization can map different inputs to the same output. For example,
`Beta` and `  BETA  ` can belong to one class. The reverse constraint also
matters. The same raw bytes must always normalize to the same output under
one policy. If two rows share a raw digest and claim different comparison
digests, their declarations disagree. A valid fit on the retained training
rows does not test that relationship in the held-out data. Verifying the
claimed normalized text for a discarded row with a distinct raw digest
requires the original catalogue.
Lab shard and training regression (local Lab record `docs/results/2026/11-20/token-shard-alias-lineage.md`)

### Replay the seeded group allocation from lineage

Disjointness answers whether any declared relationship crosses splits.
Allocation answers which split each connected group was assigned to.
Suppose A and B share an origin and C stands alone. If the seed orders
`{A, B}` before `{C}` and train and test each have one group, then A and B
belong in train. Swapping the whole groups preserves disjointness and the
quotas but changes the training corpus. A tokenizer can reproduce its fit
on the swapped corpus because its fit check takes that corpus as input.

The shard reader reconstructs the components using comparison digests,
declared origins and verified lexical edges. For each component it hashes
the sorted distinct content digests and origins. It orders the result by
the policy's seeded hash, then assigns groups in quota order. This agrees
with the producer when the supplied lineage is complete. The reader also
checks that each duplicate class retains its smallest record ID, including
when a dropped alias still provides the link to a different source record.
Auditing discarded text and declarations of origin requires the original
catalogue.
Lab split-swap regression (local Lab record `docs/results/2026/11-20/token-shard-seeded-allocation.md`)

### Bind the split to the original catalogue

Deterministic preparation can map different catalogues to the same retained
rows. Suppose record `a` contains `Beta` and its discarded alias `a-copy`
contains `  BETA  `. Replacing the alias text with `beta ` and giving it a
different source URI leaves its comparison text equal to `beta`. The same
record survives, the connected group stays together, and the ordered training
corpus produces the same tokenizer and encoded rows.

Three digests answer different questions. The request digest binds the
producer's exact JSON bytes, including whitespace and array order. The
canonical catalogue digest binds the full source rows sorted by record ID.
The split's digest binds only its retained rows. In this example the first
two digests change and the third stays the same. Shard bytes can therefore
match across the two catalogues while their manifests bind different source
manifests.

Give the shard reader the original request and its digest from the study
protocol. It can replay normalization, grouping and selection and compare
the whole result, including the alias's original-text and record digests.
This verifies derivation from the chosen catalogue. Any claim about the
source's authenticity or rights needs its own evidence.
[Catalogue replay API](../specs/token-shards-v1.md#replay-the-original-catalogue)

## Token accounting and optional packing

Equal document counts do not imply equal token contributions: one 1000-token
document plus one 100-token document contributes about 91% versus 9% of tokens.
Declare whether a mixture weight targets documents, bytes, tokens, or draws.
Freeze both mixture configuration and the observed counts used in a result.

Dataset preparation can omit tokenization. When encoding is requested, bind the
selected tokenizer artifact/hash and packing policy. For a conceptual token
stream `[1,2,3,4,5]` and block length 3, one full block is `[1,2,3]`; the treatment
of `[4,5]` must be declared as retained, padded with a mask, or dropped. Silent
tail loss or undocumented document-boundary crossing changes training evidence.
Tokenizer fitting and special-token policy remain with model-tokenizers.

### Agree on the full tokenizer before encoding

Two byte-BPE tokenizers trained on `aaa` and `bbb` with one merge have the
same vocabulary size and special IDs. Their projection bytes have the
same digest. ID 263 expands to `aa` in one artifact and `bb` in the other.
The first tokenizer encodes `aaa` as `(263, 97)`. The second has no `aa`
merge, so it encodes the same text as `(97, 97, 97)`. Projection equality
checks the shape and control IDs, allowing different training targets.

A byte-BPE revision includes the full artifact digest after
`byte-bpe/v1@sha256:`. The shard interface also receives that digest as
a separate argument. Comparing them catches a caller that mixes references
from two tokenizers before any encoding takes place. A newly computed
manifest hash can cover contradictory fields just as easily as coherent
fields. The caller loads the full artifact and supplies its actual encoder,
and re-encoding checks the selected tokenizer's mapping against saved rows.
Worked shard and training example (local Lab record `docs/results/2026/11-25/token-shard-tokenizer-identity.md`)

## Shard boundaries and training order

A shard is a storage unit. A document supplies one logical record with a
fixed position in the dataset order. Suppose four documents contain 3, 4, 2,
and 3 tokens, and a shard holds at most 6. Ordered next-fit creates
`[3]`, `[4, 2]`, `[3]`. A different packing can make two full shards by
bringing the first and last documents together. Flattening those shards would
change record order and can change a seeded sampler's batches. Ordered
next-fit preserves record order and uses at most one open shard at a time.

With a 12-token cap all four documents fit in one shard. The shard hashes
and manifest change. Flattening either layout gives the same ordered
documents and token IDs. A deterministic trainer can therefore get the same
updates from both layouts. A resume policy may still require the exact
physical manifest to keep the original byte-level lineage. The Lab example
binds both the optimizer's ordered dataset identity and the shard manifest
into the checkpoint. Lab replay (local Lab record `docs/results/2026/11-20/token-shards.md`)

Starting a causal document with a BOS input gives a target for the first
ordinary token. If the document is `[a, b, c]`, the experiment uses
`[BOS, a, b]` as input and `[a, b, c]` as targets. Each document gets its
own positions and mask. No target crosses from the end of one document
to the start of another. Other framing choices can change both token
accounting and the training objective.

### Verify the token sequence used for training

A single string can have more than one valid token sequence. A byte-pair
tokenizer trained on `aaa` can assign ID 263 to `aa` and 97 to `a`.
It chooses `[263, 97]` by merging from the left. The sequence `[97, 263]`
also decodes to `aaa` and has exactly two tokens.
[Tokenizer derivation](../../packages/model-tokenizers/docs/references/theory.md#decoding-can-hide-an-alternate-token-sequence)

With next-token prediction, the canonical sequence asks the model to
predict 263 after BOS and 97 after token 263. The alternate asks it to
predict 97 after BOS and 263 after token 97. Changing both the targets
and their conditioning prefix can change the loss and gradient even when
the number of training targets is the same.

The shard digest pins the serialized sequence. With a caller-supplied
encoder, the reader also computes the expected sequence from the original
document and checks exact equality. An indexed reader can do this during
its initial scan and check that same shard digest on later lookups.
[Readback API](../specs/token-shards-v1.md#verify-the-exact-encoding) · Matched CPU training example (local Lab record `docs/results/2026/11-20/token-shard-encoding-verification.md`)

## Logical positions and physical shard offsets

Suppose three verified shards contain 2, 3 and 1 documents. Their starting
positions are 0, 2 and 5. Logical record 4 belongs to the shard that starts
at 2, at local position `4 − 2 = 2`. A sampler can shuffle all six logical
positions without changing the document order inside any shard. Indexing is
a translation from a stable logical position to a storage location.

Opening the index validates the manifest before fetching any payloads.
Canonical serialization checks the declared totals against the sum of the
descriptors. The descriptor record counts also have to add up to the number
of retained source documents. A hash pins the bytes containing those claims.
Arithmetic and schema checks establish whether the claims are consistent.

### Check which shard boundaries are possible

With next-fit, a boundary is valid only when the next document would exceed
the remaining capacity of the previous shard. If a shard declares `t` tokens
across `n` nonempty documents, its first document can use at most
`t − (n − 1)` tokens. Each of the other documents needs at least one token.
If even that upper bound fits in the previous shard, the boundary is
impossible from the metadata alone.

Suppose a shard contains three tokens and the next declares nine tokens
across three documents. At most seven tokens belong to the next shard's
first document. With capacity ten, seven tokens would still fit, so the
reader rejects the manifest without fetching either shard.
With capacity nine, a seven-token first document could justify the boundary.
If the actual lengths turn out to be four, four and one, the four-token
document fits in the previous shard and the payload check rejects it.
[Manifest and payload checks](../specs/token-shards-v1.md#readback)

The reader visits each verified payload once while building its index. It
keeps offsets and digests and can discard a decoded shard after the visit.
A later lookup verifies that shard again against the digest recorded at
open time. [Indexed readback API](../specs/token-shards-v1.md#indexed-readback)

Each lookup reads a complete shard. For sampled logical positions `i`, the
read volume is the sum of `size(shard(i))`, including repeated reads of the
same shard. For example, suppose two requested rows share a 4 KiB shard and
another row belongs to a separate 1 KiB shard. Fetching them separately
returns 9 KiB of payload. This can happen from an operating-system cache, so
payload volume describes the work presented to the parser. Physical disk
traffic requires a separate measurement. Matched shard-width measurements (local Lab record `docs/results/2026/11-20/indexed-token-cost.md`)

Batch readback sums bytes over distinct shards in each batch. In the example,
reading and validating each selected shard once returns `4 + 1 = 5 KiB`.
The reader assembles the rows in the original requested order after fetching
them by shard. This preserves the order seen by the objective and the per-row
identity checks. The savings depend on how often rows share a shard within a
batch. The next batch can read either shard again. Worked measurements (local Lab record `docs/results/2026/11-20/indexed-token-batch.md`)

### Share a sequential verification scan

When one layer checks shard bytes and a second layer checks the logical rows
derived from those bytes, both can consume the same decoded record during
startup. For shard `i` with `nᵢ` records and `bᵢ` payload bytes, opening once
and then rereading every row returns `(1 + nᵢ) × bᵢ` bytes for that shard.
The shared scan returns `bᵢ` bytes and still supplies all `nᵢ` rows. For two
shards with three records and 2 KiB each, startup falls from 16 KiB to 4 KiB.
The shard digests, manifest checks and logical row checks still apply.
[Consumer visitor contract](../specs/token-shards-v1.md#indexed-readback) · Matched startup measurements (local Lab record `docs/results/2026/11-20/indexed-token-scan.md`)

## Acceptance for the first local implementation

Use a tiny authored corpus with independent expected outputs. Check that:

- The normalization/filter/dedup configuration reproduces identical records and
  manifests under the declared ordering policy; source input bytes stay intact.
- Exact duplicate groups remain split-disjoint, including differently identified
  copies, and every retained/rejected record is accounted for in lineage/counts.
- A preparation-only path requires no tokenizer or model installation.
- Optional encoding retains the supplied tokenizer hash and rejects incompatible
  metadata; packing accounts for boundaries, tail tokens, padding, and masks.
- Changed source bytes/configuration are reflected in output identity; failures
  produce no falsely successful or complete manifest.

These checks would establish software behavior on a fixture. They would not prove
corpus-wide rights, complete near-duplicate removal, privacy, contamination-free
benchmarks, or better model quality. Those claims need their own source review
and controlled experiment with frozen held-out inputs.
