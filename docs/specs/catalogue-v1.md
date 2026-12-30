# Predeclared reference catalogue

The [original reference producer](reference-v1.md) assigns small catalogues
and writes packed artifacts. This independent in-memory contract accepts
preassigned partitions and returns complete documents for a sampler. The
[300M schedule](https://github.com/alvarovillalbaa/model-pretraining/blob/2afd7c48dc02f3e4fbe4d3244f5f9dfc8ffbdeac/docs/specs/from-scratch.md)
requires 128 updates × 8,192 non-padding tokens. A single pass of 2,048
distinct 511-token texts, each followed by EOS, supplies 1,048,576 positions.
Shorter rows remain complete and reduce the available token count.

## Prepare at the protected producer

Supply an independently verified SHA-256 digest of the complete UTF-8 JSON
input, including whitespace. Use the pinned tokenizer identity in
[the small fixture](../../examples/reference.json). The dictionary contains
`revision`, `sha256`, `vocabulary_sha256` and `license`. The accepted
backend is the fixed 65,536-entry escaped UTF-16 tokenizer. Callers provide
its implementation explicitly.

The root contains exactly `schema` equal to `model-data.catalogue/v1`, a
catalogue `revision`, `tokenizer`, `sequence_length` equal to 512 and an
ordered `records` array. The source must fit 16 MiB and 4 to 8,192 rows.
Four nonempty splits are required. Each row has the following fields.

| Fields | Meaning |
|---|---|
| `record_id`, `group_id`, `split` | Unique record, related family and assigned role from train, validation, calibration or test |
| `source_uri`, `source_revision`, `license` | Absolute origin, frozen revision and declared license. Use a URI without credentials, query or fragment |
| `language`, `domain` | Grouping labels for exposure accounting |
| `text`, `text_sha256` | Nonblank text up to 4,096 UTF-8 bytes and SHA-256 of those exact bytes |
| `permission` | Object with `status` equal to `permission_confirmed`, a recorded `basis` and a list of distinct `allowed_uses` including the assigned split |

Use the same family ID for related documents, including variants. The
producer checks group IDs, source URIs and content across all four partitions
before encoding. NFKC, case folding and collapsed whitespace define equality.
A collision across partitions fails the whole input, even on a duplicate
row that would be removed. Within each partition the first occurrence of
equivalent text wins. No shuffling, truncation or padding occurs. Rights and
provenance are supplied declarations. Review them independently. A passing
check does not establish semantic independence, detect every URI alias or
find paraphrases. For additional lexical diagnostics see
[overlap analysis](lexical-overlap-v1.md).

```python
from model_data.catalogue import prepare_catalogue, verify_view
from model_tokenizers.utf16 import UTF16Tokenizer

data = prepare_catalogue(raw, expected_sha256=source_pin, tokenizer=UTF16Tokenizer())
train = data.manifest["splits"]["train"]
print(train["full_length_records"], train["non_padding_tokens"])
verify_view(data.train, split="train", manifest=data.manifest, expected_sha256=manifest_pin)
```

In the example, `raw` and `source_pin` come from the trusted producer input.
Supply `manifest_pin` independently to the consumer after reviewing the
producer's `data.sha256`. Each item of `data.train` and `data.validation`
is a pair of record ID and token tuple with one final EOS (3). Tokenizer
round-trip checks cover only these two splits. Calibration and test
documents contribute aggregate counts and digests only. Keep the source
and authorization material inside the protected producer.

## Reproducibility

Canonical JSON uses sorted keys, compact separators, UTF-8 without ASCII
escaping and a final newline. The manifest digest binds the source pin,
tokenizer, Unicode version, declared families, retained counts, deduplication
count and split summaries. For each partition, hash the concatenated
canonical original records in input order with `text` removed and
`text_sha256` retained. This includes every origin and permission declaration.
Only the resulting partition hash is exported.

For each visible split, `content_sha256` hashes the mapping from retained ID
to text digest. `order_sha256` hashes the ordered ID array. `exposure_sha256`
hashes the concatenated canonical pairs of ID and complete token array.
`weights_sha256` hashes the token counts by source URI, language and domain,
including EOS exactly once. With four content tokens in one English record
and six in another, the English exposure is 5 + 7 = 12. The consumer
recomputes order and exposure against the trusted manifest. Rechecking
rights, text and grouping requires producer replay.

Run the synthetic checks without installing a tokenizer or persisting shards.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests/unit -p 'test_catalogue.py'
```

The test with 2,048 full training rows uses generated ASCII strings and a
fixture encoder. It demonstrates capacity and bookkeeping only. Training
quality, a licensed production corpus and actual optimizer work remain open.
