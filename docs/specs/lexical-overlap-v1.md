# Lexical overlap signals v1

Last updated: 2026-11-17

Status: local source candidate, independent of the existing packing API.
Import `TextRecord`, `OverlapPolicy` and `analyze_overlap` from
`model_data.overlap`, or run `python -m model_data.overlap`.

Inputs are separate ordered training/evaluation arrays of `TextRecord(record_id,
text)` values and an explicit policy. IDs must be unique within each split;
the same ID may occur across splits and never changes similarity. All text is
validated as bounded UTF-8 and preserved for original byte hashes.

| Method | Signal |
| --- | --- |
| `exact_bytes` | Original UTF-8 bytes equal |
| `normalized_exact` | Equal after Unicode casefold and Python whitespace collapse |
| `token_jaccard` | Intersection/union of normalized whitespace token sets |

Casefold is not Unicode normalization. Punctuation remains part of each token;
only Jaccard discards word order and multiplicity. The report includes the
Unicode database version. Equality requires threshold 1/1. Jaccard uses native
integer numerator/denominator in 1..1000, with numerator no greater than
denominator; comparisons use exact integer cross products rather than rounding.

The `lexical-overlap-report/v1` output retains all passing pairs in training-then-
evaluation input order, raw record hashes, rational score components, flagged
evaluation IDs, explicit method/normalization/tokenization/Unicode identity,
policy hash, canonical input hash and comparison/work counts. This is a candidate
signal, never a semantic-contamination verdict or a clean-benchmark certificate.
Same-template/different-fact records can match while lexical paraphrases fail.

The JSON CLI request has exactly `schema: lexical-overlap-input/v1`, `training`,
`evaluation` and `policy`. Every record has only `record_id`/`text`; policy has
exactly `method`, `numerator`, `denominator`. Duplicate keys, unknown fields,
oracle labels, malformed/native-type values and nonfinite JSON are rejected.

```sh
python -m model_data.overlap --input request.json --sha256 EXPECTED_RAW_SHA256 --output NEW_REPORT.json
```

The independently expected raw SHA-256 is optional; when supplied it is checked
before parsing. The CLI output also records that raw input hash. Native calls
bind canonical record bytes separately from raw JSON formatting. Exit 0 means
the analysis completed, including when overlaps were found. Exit 2 means
input/I/O/resource failure. No filtering, deduplication or split mutation occurs.

Limits: 128 records per split, 128 UTF-8 bytes per ID, 4096 per text, 256
whitespace tokens per record, 2 MiB raw/canonical input, 8 MiB serialized output
and 2,097,152 aggregate pairwise set-size work. Reject before output publication.
A new file is published through a same-directory temporary file and exclusive
link; existing files/symlinks are preserved and temporary files are cleaned on
failure. Standard-output mode emits only the completed serialized report.

Six pure unit, four defensive and four CLI integration tests pass on authored
T2 inputs. The Lab A11 protocol (local Lab record `experiments/contamination/PROTOCOL-v1.md`)
defines detection ground truth and the separate model-performance experiment.
The separate package phase (local Lab record `docs/results/2026/11-17/contamination-installed-packages-v1.json`)
passed all 36 installed model-data tests and independent module CLI checks.
The complete A11 source matrix/repeat and installed matrix comparison also passed,
including a pair-attribution audit (local Lab record `docs/results/2026/11-17/contamination-study.md`)
that distinguishes row flags from correct source-pair matches. General semantic
detection, natural-corpus performance and scalability
outside the explicit bounds remain unverified.
