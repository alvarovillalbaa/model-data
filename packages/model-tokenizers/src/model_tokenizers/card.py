"""Release metadata for a reproducible byte-BPE training artifact."""

from .byte_bpe import _canonical, _digest, _require_digest, load_artifact, train


def release_card(raw, *, expected_sha256, documents, corpus_manifest_sha256,
                 source_rights, code_revision, limitations):
    """Reproduce the training result before attaching caller-declared provenance."""
    _require_digest(corpus_manifest_sha256)
    if type(source_rights) not in (list, tuple) or not 1 <= len(source_rights) <= 256:
        raise ValueError("supply corpus rights references")
    for field in (*source_rights, code_revision, limitations):
        if type(field) is not str or not field.strip() or len(field.encode()) > 1024:
            raise ValueError("supply bounded source, release and limitation declarations")
    tokenizer = load_artifact(raw, expected_sha256=expected_sha256)
    replayed = train(documents, max_merges=tokenizer.max_merges)
    if replayed.artifact_bytes() != raw:
        raise ValueError("training corpus or learned merges differ")
    record = {"schema": "model-tokenizers.byte-bpe-card/v1", "inspection": tokenizer.inspect(),
              "corpus_manifest_sha256": corpus_manifest_sha256,
              "source_rights": sorted(set(source_rights)), "code_revision": code_revision,
              "sampling": "all-documents-in-order", "seed": None, "limitations": limitations}
    return {"card": record, "card_sha256": _digest(_canonical(record))}
