# Tokenizer implementation backlog

Last updated: 2026-12-26

The following tokenizer checklist was extracted from
[Lab's original backlog](https://github.com/alvarovillalbaa/lab/blob/ba67e510bab2703b1042993744ce099490221c1f/docs/IMPLEMENTATION_BACKLOG.md)
via model-data. See the [reference backend](byte-bpe-v1.md) for the
bounded implementation and its artifact, comparison and projection interfaces.

## Tokenizer

The bounded byte-BPE API consumes every supplied document in order.

- [x] Tokenizer training config.
- [ ] Domain sampling strategy.
- [x] Special token policy.
- [x] Compression evaluation.
- [x] [Tokenizer card](artifacts.md#reproduce-a-byte-bpe-card).
- [x] Hash-pinned artifact.
