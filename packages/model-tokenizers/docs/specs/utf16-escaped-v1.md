# Fixed UTF-16 vocabulary v1

This deterministic backend gives an independently reloadable 65,536-entry
reference without fitting on development or test data. It has no training
corpus, learned merges, seed or external model assets. MIT applies to the
implementation. Source texts retain their own rights.

## Exact mapping

Encode Unicode scalar text into UTF-16 big-endian words, preserving spelling,
combining marks and literal byte order marks. IDs 0–6 designate system,
user, assistant, end, pad, start and BOS in that order. Ordinary words at
least 8 keep their numeric value. Represent a literal word `w` from 0 to 7
as the two IDs `[7, 8 + w]`. For example `A` is 65 and a literal U+0003 is
`[7, 11]`. The latter cannot insert an end-of-document marker. Supplementary
characters use both surrogate words. Decode complete documents strictly.
Reject standalone controls, incomplete escapes and invalid surrogate pairs.
A generated sequence can be malformed. Decoding also requires an explicit
boundary policy when a streaming consumer receives only part of a character.

## Pin and load

```sh
python3 -B -m model_tokenizers fixed-utf16 > tokenizer.json
digest=dc9fbd3ab49ca83dd28d3d1ae1adf57239c58c61d840e64a77e4f989c3338bb6
python3 -B -m model_tokenizers inspect tokenizer.json --backend utf16-escaped/v1 --sha256 "$digest"
python3 -B -m model_tokenizers project tokenizer.json --backend utf16-escaped/v1 --sha256 "$digest"
```

In Python use `model_tokenizers.utf16.load_artifact(raw, expected_sha256=pin)`.
The full revision binds the exact encoding rules. The vocabulary projection
pins only the size and special IDs. Its SHA-256 is
`6305d39786bb01e5f4ce3e72249f229567774ce5e1749b3b3b7b1fa7e4120120`.
The unit test round-trips all Unicode scalar values and confirms that every
ordinary ID is reachable. These are engineering checks. Compression, serving
throughput and model quality still require matched measurements.

## Constrain a generated answer

Use `model_tokenizers.continuation.allowed_answer_ids(generated, remaining=n)`
before each token, passing only the answer so far. Reserve a positive number
of remaining slots including the next token. Stop on ID 3 and remove it
before decoding. At the final slot, the function excludes an opening
escape or high surrogate. For example, with prefix `[7]` the next ID
must be in 8–15. An opening high surrogate permits only a low surrogate.
The caller still enforces the full prompt plus output context budget.
