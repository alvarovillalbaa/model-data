# Subword encoding and tokenizer identity

Last updated: 2026-11-19

The [reference backend](../specs/byte-bpe-v1.md) fits a small merge table over
UTF-8 bytes. Its size limits keep the training rules easy to inspect.

## Why subwords exist

A finite whole-word vocabulary cannot assign a separate token to every future
word. A subword representation composes strings from smaller reusable units.
Sennrich, Haddow, and Birch describe the repeated selection of frequent
adjacent symbol pairs for character-based word segmentation. This reference
backend applies pair merging to bytes inside each supplied document.
[Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/)

## A tiny merge example

The text `abab` starts as UTF-8 byte IDs `[97, 98, 97, 98]`. Pair
`(97, 98)` occurs twice and `(98, 97)` occurs once. The winner becomes merge
ID 263, giving `[263, 263]`. With a larger merge budget the next round still
stops because the only remaining pair occurs once.

```text
Before merge: 4 code points / 4 tokens = 1 code point per token
After merge:  4 code points / 2 tokens = 2 code points per token
```

Counting overlaps and applying a merge are separate operations. In `aaa`,
the pair `(97, 97)` is counted twice. The left-to-right merge consumes the
first two bytes and leaves the final `a`, so the output is `[263, 97]`.
Training on three separate documents containing `a` has no adjacent pair.

```python
from model_tokenizers import train

tokenizer = train(["abab"], max_merges=4)
assert tokenizer.merges == ((97, 98),)
assert tokenizer.encode("abab") == (263, 263)
assert tokenizer.decode((263, 263)) == "abab"
```

## Encoding does not always preserve the original string

Write `N` for normalization, `E` for encoding and `D` for decoding.
The roundtrip target for a reversible tokenizer is `D(E(x)) = N(x)`.
Lowercasing would give `D(E("Lab")) = "lab"`. This backend uses identity
normalization, so `D(E(x)) = x` throughout its supported text bounds.
Precomposed `é` and `e` followed by a combining accent keep their distinct
bytes. The encoder treats marker-like strings as ordinary text. Structural
IDs are inserted by the downstream packing policy.

### Decoding can hide an alternate token sequence

For the `aaa` merge example, decoding concatenates the expansions of
the supplied IDs. It therefore gives the same string for either order
of these two tokens, even though the encoder always merges from the left.

```python
from model_tokenizers import train

tokenizer = train(["aaa"], max_merges=1)
assert tokenizer.encode("aaa") == (263, 97)
assert tokenizer.decode((263, 97)) == tokenizer.decode((97, 263)) == "aaa"
```

In symbols, `D(E(x)) = x` does not require `E(D(s)) = s` for every
valid token sequence `s`. Re-encoding the source checks the exact choice
that goes into the model inputs and targets.
Training example (local Lab record `docs/results/2026/11-20/token-shard-encoding-verification.md`)

### Keep the complete artifact identity

A complete tokenizer artifact records normalization, pre-tokenization,
merge/model data, special-token text/IDs, format/backend compatibility,
and the training configuration. The
[artifact requirements](../specs/artifacts.md) define that boundary.
The packer uses a metadata projection to check vocabulary size and special
IDs. For example, training on `abab` or `cdcd` can produce identical
projections with one merge apiece, while token 263 expands to different bytes.
The full artifact digests distinguish the merge tables. The packer keeps the
supplied full revision with the projection digest.

The shard interface receives both the revision and the full digest. For
byte-BPE v1, the digest embedded in the revision has to equal the full
digest supplied alongside it. This catches a mixed reference even when
both vocabulary projections are identical. [Model Data handoff](../../../../docs/references/theory.md#agree-on-the-full-tokenizer-before-encoding)

## Comparing artifacts fairly

Use identical frozen corpus slices and measurement conventions. Define whether
length means Unicode code points or UTF-8 bytes, and whether BOS/EOS and other
special tokens enter the token count. A multibyte character makes bytes/token
and code-points/token different quantities. Report each domain/language slice,
unknown/fallback behavior, input counts, and the exact artifact identities.

In the authored Spanish slice, `É` and `ééé` total eight UTF-8 bytes and
four code points. The byte-only baseline takes eight tokens. A learned
`é` merge changes the three lowercase occurrences to three tokens, and the
uppercase `É` still uses two. The totals become 1.6 bytes/token and 0.8
code points/token. The same comparison can show unchanged counts in other
slices when none of their adjacent byte pairs match a learned rule.
[Frozen example slices](../../examples/comparison-slices.json)

Vocabulary size also sets the model's embedding and output dimensions.
A downstream comparison needs a training protocol that accounts for changed
sequence lengths and model size, alongside the raw text budget.

## Incremental UTF-8

With no merges, the byte IDs 195 and 169 expand to UTF-8 bytes `C3` and
`A9`. The leading byte requires a continuation byte. Both token IDs are
observable even though the first completes zero characters.

```python
from model_tokenizers import train
from model_tokenizers.incremental import IncrementalText

tokenizer = train(["fixture"], max_merges=0)
decoder = IncrementalText(tokenizer)
assert decoder.feed(195) == ""
assert decoder.feed(169) == "é"
assert decoder.finish() == ""
assert tokenizer.decode([195, 169]) == "é"
```

Calling `finish()` after only 195 raises a decode error. A merge can also end
with a UTF-8 prefix, so the decoder expands each ID to bytes and retains the
unfinished prefix across calls. The same rule covers both raw bytes and merges.

## Checks for the reference backend

The [test suite](../../tests/README.md) uses authored corpora and covers:

- Independently known tiny merges or equivalent backend reference behavior,
  including deterministic tie handling.
- Documented roundtrip behavior for whitespace, multibyte text, combining marks,
  empty strings, unknown/fallback cases, and literal special-token text.
- Stable special-token IDs after serialization/reload, with malformed or
  mismatched artifacts rejected instead of silently substituted.
- Inspection and comparison of a supplied artifact without requiring training,
  dataset curation, a model runtime, or an implicit download.
- Correct byte/code-point/token denominators, explicit special-token counting,
  and identical slice membership across compared artifacts.
- Independent artifact consumption with retained revision/hash/backend identity.

A downstream quality study needs its own model, corpus, budget and evaluation
protocol. Corpus rights and large-scale coverage require separate evidence.

## Keep fit data independent of comparisons

A tokenizer is fitted before the model sees any token IDs. Its vocabulary
can already benefit from evaluation strings if those strings entered the
fit corpus. For a 32-byte string made entirely of `z`, exposing it during
a one-merge fit makes `zz` eligible as a learned pair. The string then
needs only 16 tokens. Holding the fit byte budget constant does not remove
that exposure. Compare the tokenizer's ordered corpus digest with the
declared training corpus before measuring a held-out slice.
Lab's matched-exposure control (local Lab record `docs/results/2026/11-19/group-safe-splits.md`)

## Reproduce the learned merges

Take `abababab` as one document and allow one merge. The adjacent pair
`ab` occurs four times and `ba` occurs three times. The fitter assigns
ID 263 to `ab`, so the document encodes as four copies of ID 263.

An artifact that defines ID 263 as `xy` can still have a valid merge
table, the same vocabulary size and a matching corpus digest field.
Both artifacts encode `zzz` as three tokens, so that held-out count
cannot distinguish them. The `xy` table encodes `abababab` as eight
tokens. The tokenizer hash identifies the chosen table. Refit compares
that table against the one derived from the ordered corpus and budget.

The corpus hash also distinguishes changes that preserve merge counts.
For example, swapping two whole documents leaves the sum of their pair
counts unchanged. It changes the ordered input recorded in the recipe.
[`verify_fit` contract](../specs/byte-bpe-v1.md#verify-the-fit) · Lab replay (local Lab record `docs/results/2026/11-20/tokenizer-fit-reproduction.md`)

With `ba` as the merge, the same `abababab` encodes as `a`, three copies of
ID 263, then `b`. Both tables decode to the original bytes. Causal language
model training counts one target per encoded token, so the extra token
affects the loss denominator and the training sequence. The indexed replay
tests this with a longer copy and rejects the alternate table before reading
any shards. Worked downstream result (local Lab record `docs/results/2026/11-21/shard-tokenizer-fit.md`)
