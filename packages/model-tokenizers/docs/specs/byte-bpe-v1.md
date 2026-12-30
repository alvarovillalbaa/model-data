# Reference byte-pair tokenizer v1

Last updated: 2026-11-19

## Text, training and IDs

`train(documents, max_merges=N)` uses 1 to 256 ordered strings encodable as UTF-8
totalling at most 16,384 UTF-8 bytes. `N` is an integer from 0 to 64. The
backend starts with one token per byte and preserves Unicode exactly.
Each round counts adjacent pairs within individual documents, including
overlapping occurrences in the count. It stops when the best pair has fewer
than two occurrences or the merge budget is exhausted. Ties use lexicographic
order of the numeric ID pair. Each chosen pair is replaced left to right in
non-overlapping steps and receives the next available merge ID.

IDs 0 to 255 represent bytes. IDs 256 to 262 are reserved respectively for
system, user, assistant, end, padding, start and BOS. The text encoder never
inserts these IDs. Merge IDs begin at 263. A caller uses the existing
packing policy to insert structural markers. Text that looks like a marker
is encoded as ordinary UTF-8 content.

The `ByteBPE` result provides `encode(text)`, `decode(ids)`,
`artifact_bytes()`, `inspect()` and `vocabulary_bytes()`. Text input and
decoded output each have the 16,384-byte limit. The decoder rejects reserved
and unknown IDs and byte sequences that fail UTF-8 decoding.

## Incremental decoding

`model_tokenizers.incremental.IncrementalText(tokenizer)` opens one decode
session on a loaded `ByteBPE`. Feed one ordinary byte or merge ID at a time.
`feed(id)` returns newly completed Unicode text and may return an empty string
if it has only the beginning of a character. The total expanded output has the
same 16,384-byte cap as buffered decoding. A malformed byte sequence, invalid
ID or limit error closes the session. Call `finish()` at the sequence boundary
to close the session and check that no unfinished UTF-8 character remains.
Handle structural IDs such as EOS in the caller.

The API uses the existing v1 artifact and merge rules. See the
[UTF-8 worked example](../references/theory.md#incremental-utf-8).

## Identity and wire format

The full artifact is canonical UTF-8 JSON with sorted keys, compact separators
and one final newline. Its fields are `schema` (`byte-bpe/v1`), `merges`
(ordered pairs), and `training` (`corpus_sha256` and `max_merges`).
The corpus digest covers the ordered array of text records in the same
canonical representation. Training uses a fixed tie rule and has no random
state. `load_artifact(raw, expected_sha256=...)` checks the exact bytes,
canonical form, training parameters and earlier-symbol references. The caller
must supply the expected digest independently when opening a persisted artifact.

Inspection reports the full-artifact digest and revision
`byte-bpe/v1@sha256:<digest>`. The separate `token-vocabulary/v1` projection
contains vocabulary size and the seven special IDs. Its digest verifies
those metadata bytes. Artifacts with the same vocabulary size and reserved
IDs can have different merge tables. Retain the full revision with the
projection and verify the full artifact when encoding or decoding text.

## Verify the fit

After loading an artifact with its independent pin, call
`model_tokenizers.fit.verify_fit(tokenizer, documents, max_merges=N)`.
Pass the ordered corpus and merge budget from the experiment's recipe.
The function reruns the bounded v1 trainer and checks the resulting
corpus digest, declared budget and every learned merge in order. It
returns `None` on success and raises `ValueError` on a mismatch. All
existing corpus and budget limits apply to the refit.

This check establishes reproducibility under the v1 implementation. The
caller identifies the correct corpus and recipe and keeps evaluation data
out of fit. [Worked example](../references/theory.md#reproduce-the-learned-merges)

## Commands and comparison

Use `python3 -B -m model_tokenizers` with the source path available, or build
the standard-library archive with `python3 -B -m zipapp src -o tokenizer.pyz`
and run `python3 -I -S -B tokenizer.pyz`:

| Command arguments | Output on stdout |
| --- | --- |
| `train CORPUS.json --max-merges N` | Canonical tokenizer artifact |
| `inspect ARTIFACT --sha256 DIGEST` | Full and projection identities, backend, configuration and vocabulary |
| `project ARTIFACT --sha256 DIGEST` | Canonical `token-vocabulary/v1` metadata bytes |
| `compare BASE CANDIDATE --baseline-sha256 B --candidate-sha256 C --slices SLICES.json` | Per-slice comparison and both full-artifact identities |

The comparison input maps up to 16 names to ordered arrays of documents with
the same document and byte limits as training. Empty slices are allowed.
It reports document count, bytes, code points, corpus hash and each artifact's
ordinary token count. Per-token ratios divide the slice totals by its token
count. Zero tokens yield null ratios. V1 does not insert structural tokens
during the comparison. Invalid inputs exit with code 1 and write a diagnostic
to stderr. Argument syntax errors exit with code 2.

See the [worked derivation](../references/theory.md) for the arithmetic.
