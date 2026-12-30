"""Prepare explicit, rights-filtered local JSON Lines for group-disjoint consumers."""

from unicodedata import normalize, unidata_version

from .contracts import read_json
from .overlap import _encoded, _sha, _text
from .splits import MAX_BYTES, MAX_RECORDS, _catalogue, prepare_split


def ingest(raw: bytes, *, expected_sha256, licenses, min_chars, max_chars, policy):
    """Build one corpus per split and retain a decision for every input record."""
    if type(raw) is not bytes or len(raw) > MAX_BYTES or _sha(raw) != expected_sha256:
        raise ValueError("expected bounded, pinned JSONL bytes")
    if type(licenses) not in (list, tuple) or not licenses:
        raise ValueError("declare approved licenses")
    for name in licenses:
        _text(name, 128, "license")
    if type(min_chars) is not int or type(max_chars) is not int or not 1 <= min_chars <= max_chars <= 4096:
        raise ValueError("invalid length limits")
    if raw.count(b"\n") > MAX_RECORDS:
        raise ValueError("too many rows")
    lines = raw.removesuffix(b"\n").split(b"\n")
    catalogue = _catalogue([read_json(line.decode("utf-8")) for line in lines])
    if any(row["license"] not in licenses for row in catalogue.values()):
        raise ValueError("unapproved source license")
    normalized = [{**row, "text": normalize("NFC", row["text"])} for row in catalogue.values()]
    # Keep even short bridge records in the connectivity graph. Filtering first
    # could put equivalent source families on opposite sides of a split.
    manifest = prepare_split(normalized, policy=policy)
    lineage = {row["record_id"]: dict(row, decision="duplicate",
               original_sha256=_sha(_encoded(catalogue[row["record_id"]]))) for row in manifest["lineage"]}
    corpora = {}
    for split, view in manifest["splits"].items():
        selected = []
        for record in view["records"]:
            keep = min_chars <= len(record["text"]) <= max_chars
            lineage[record["record_id"]]["decision"] = "retained" if keep else "length"
            if keep:
                selected.append(record)
        if view["groups"] and not selected:
            raise ValueError(f"length filter emptied {split} split")
        texts = [row["text"] for row in selected]
        corpora[split] = {"documents": texts, "ids": [row["record_id"] for row in selected],
                          "corpus_sha256": _sha(_encoded(texts))}
    return {"schema": "model-data.ingestion/v1", "raw_sha256": expected_sha256,
            "configuration": {"licenses": sorted(set(licenses)), "min_chars": min_chars,
                              "max_chars": max_chars, "normalization": "NFC", "unicode": unidata_version},
            "split_sha256": _sha(_encoded(manifest)), "policy": manifest["policy"],
            "lineage": list(lineage.values()), "corpora": corpora}
