"""Deterministic readback of a byte-BPE training recipe."""

from .byte_bpe import ByteBPE, train


def verify_fit(tokenizer: ByteBPE, documents, *, max_merges: int) -> None:
    """Require a loaded tokenizer to reproduce from the caller's ordered corpus and budget."""
    if type(tokenizer) is not ByteBPE:
        raise ValueError("expected a ByteBPE tokenizer")
    rebuilt = train(documents, max_merges=max_merges)
    if tokenizer.corpus_sha256 != rebuilt.corpus_sha256 or tokenizer.max_merges != rebuilt.max_merges:
        raise ValueError("tokenizer lineage differs from the declared fit corpus or recipe")
    if tokenizer.merges != rebuilt.merges:
        raise ValueError("tokenizer merge table differs from the deterministic fit")
