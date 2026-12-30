# Reference preparation v1

The [six-family example](../../examples/reference.json) exercises admission,
packing and independent readback. It contains authored software fixtures.
It is far too small for a training run.

## Use

Supply a trusted tokenizer object exposing `artifact_bytes()`,
`vocabulary_bytes()`, `encode(text)` and `decode(tokens)`. The example pins
the fixed UTF-16 backend from model-tokenizers. A caller supplies the object
explicitly. Model Data does not load executable code from documents.

```python
from pathlib import Path
from model_data.reference import prepare_reference, write_reference, load_reference

raw = Path("examples/reference.json").read_bytes()
source_pin = "b8ff93ad6de7e3ef335170fd26586af7426b17f1334155a564d7af1b4ea5d875"
bundle = prepare_reference(raw, expected_sha256=source_pin, tokenizer=tokenizer)
pin = write_reference(bundle, "reference-output")
verified = load_reference("reference-output", expected_sha256=pin, tokenizer=tokenizer, source=raw)
assert verified == bundle
```

Run the full replay with the protected producer. An independent training
consumer receives only the output directory, tokenizer and trusted manifest
digest. Omit `source` to verify every byte, decode and re-encode documents,
recompute packing and reconcile counts without reading the protected catalogue.
This verifies a producer-selected inventory. Establishing the original split
assignment additionally requires producer replay.

## Invariants

- The source revision and text hash, license, permission basis, allowed uses,
  language, domain and family are declared before any encoding.
  Mark related documents with a shared `group_id`. The supported catalogue
  contains 4–128 authored records of at most 4,096 UTF-8 bytes each.
- The [group splitter](group-splits-v1.md) combines normalized duplicates,
  origin groups and lexical links before retention. Reserve the first
  calibration quota of the seeded test groups. Validate each original
  record's permitted role, including filtered aliases. A withheld family
  contributes a count and digest only. Its text never reaches the encoder.
- Each packed JSON file contains one sequence of 512 or 2,048 IDs. Complete
  documents retain their order and get an EOS. The next document starts
  a fresh segment. PAD fills only the suffix. A document too long for a
  single sequence fails. The trainer derives labels and resets attention.
- `data/manifests/baseline_mix_train_v001.jsonl` and
  `data/manifests/baseline_mix_val_v001.jsonl` enumerate the ordered shards.
  The manifest records non-padding token counts by source, language and
  domain, including EOS. Dividing by each split's non-padding token count
  gives its empirical weights. The sample has 402 train tokens with three
  EOS and 121 validation tokens with one EOS.
- Pin `manifest.json` independently. Source checks require stable local
  directories and a trusted caller-selected tokenizer. Unicode table versions
  affect the split policy. A rights declaration does not prove a license or
  establish freedom from semantic overlap, and these checks do not measure
  learning or establish corpus suitability.
