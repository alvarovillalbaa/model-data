# Dataset preparation backlog

Last updated: 2026-12-26

This retains the original data-pipeline checklist from
[Lab](https://github.com/alvarovillalbaa/lab/blob/ba67e510bab2703b1042993744ce099490221c1f/docs/IMPLEMENTATION_BACKLOG.md). The tokenization item refers
to encoding with a selected, pinned tokenizer artifact; training and tokenizer
research are maintained by [model-tokenizers](https://github.com/alvarovillalbaa/model-tokenizers).
The [previous combined backlog](../sources/pre-tokenizer-split/backlog.md)
is historical evidence.

## Data Pipeline

The [JSONL path](ingestion-v1.md) handles bounded catalogues. Tokenization
and [sharding](token-shards-v1.md) use the separate group-split manifest.

- [x] Manifest schema for local ingestion.
- [x] Source ingestion from pinned JSON Lines.
- [x] Unicode NFC normalization.
- [ ] Boilerplate stripping.
- [ ] Language detection.
- [x] Length filters.
- [ ] Paragraph dedup.
- [x] Exact dedup.
- [ ] Fuzzy dedup.
- [ ] Quality scoring.
- [ ] Toxicity/safety/PII tagging.
- [ ] Domain classification.
- [x] License/source tracking.
- [x] Tokenization with a supplied pinned encoder.
- [x] Chat packing.
- [x] Deterministic sharding of prepared splits.
