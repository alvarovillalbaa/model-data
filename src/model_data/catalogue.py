"""Prepare preassigned 512-token documents without exposing calibration or test text."""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from unicodedata import normalize, unidata_version
from urllib.parse import urlsplit

from .contracts import MAX_JSON_BYTES, read_json
from .overlap import _encoded, _normalized_text, _sha, _text
from .reference import _vocabulary
from .splits import _fields, _id


_PARTITIONS = ("train", "validation", "calibration", "test")
_VISIBLE = ("train", "validation")
_DIMENSIONS = ("source_uri", "language", "domain")
_TOKENIZER = "dc9fbd3ab49ca83dd28d3d1ae1adf57239c58c61d840e64a77e4f989c3338bb6"
_VOCABULARY = "6305d39786bb01e5f4ce3e72249f229567774ce5e1749b3b3b7b1fa7e4120120"
_IDENTITY = {"revision": "utf16-escaped/v1@sha256:" + _TOKENIZER, "sha256": _TOKENIZER,
             "vocabulary_sha256": _VOCABULARY, "license": "MIT"}
_LENGTH = 512
_MAX_RECORDS = 8192
_Document = tuple[str, tuple[int, ...]]


@dataclass(frozen=True)
class Catalogue:
    train: tuple[_Document, ...] = field(repr=False)
    validation: tuple[_Document, ...] = field(repr=False)
    _manifest: bytes = field(repr=False)

    @property
    def manifest(self):
        return read_json(self._manifest.decode("utf-8"))

    @property
    def sha256(self):
        return _sha(self._manifest)


def _normalized(value):
    return _normalized_text(normalize("NFKC", value))


def _declaration(value, limit, field_name):
    _text(value, limit, field_name)
    if (value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value)
            or _normalized(value) in {"unknown", "none", "pending", "noassertion", "unverified", "tbd", "n/a"}):
        raise ValueError(f"unresolved {field_name}")


def _validate_row(row):
    _fields(row, {"split", "record_id", "group_id", "text", "text_sha256", "source_uri", "source_revision",
                  "license", "language", "domain", "permission"}, "catalogue record")
    for key in ("record_id", "group_id", "language", "domain"):
        _id(row[key], key)
    _declaration(row["source_uri"], 512, "source URI")
    uri = urlsplit(row["source_uri"])
    if (not uri.scheme or not (uri.netloc or uri.path) or uri.query or uri.fragment
            or uri.username is not None or any(c.isspace() for c in row["source_uri"])):
        raise ValueError("use an absolute source URI without credentials, query or fragment")
    for key in ("source_revision", "license"):
        _declaration(row[key], 128, key)
    if row["source_revision"].casefold() in {"head", "latest", "main", "master"}:
        raise ValueError("mutable source revision")
    if _sha(_text(row["text"], 4096, "source text")) != row["text_sha256"]:
        raise ValueError("source text digest mismatch")
    permission = row["permission"]
    _fields(permission, {"status", "basis", "allowed_uses"}, "permission")
    _declaration(permission["basis"], 256, "permission basis")
    uses = permission["allowed_uses"]
    if (permission["status"] != "permission_confirmed" or type(uses) is not list
            or not all(role in _PARTITIONS for role in uses) or len(uses) != len(set(uses))
            or row["split"] not in uses):
        raise ValueError("record lacks permission for its declared partition")


def _partition(records):
    if type(records) is not list or not 4 <= len(records) <= _MAX_RECORDS:
        raise ValueError("catalogue requires 4 to 8192 source records")
    kept = {s: [] for s in _PARTITIONS}
    groups = {s: set() for s in _PARTITIONS}
    lineage = {s: sha256() for s in _PARTITIONS}
    owners, record_ids = {}, set()
    for row in records:
        _validate_row(row)
        name = row["split"]
        if row["record_id"] in record_ids:
            raise ValueError("record IDs must be unique")
        record_ids.add(row["record_id"])
        group = _normalized(row["group_id"])
        groups[name].add(group)
        # Check all edges before deduplication, including aliases that will be dropped.
        text_key = ("content", _sha(_normalized(row["text"]).encode("utf-8")))
        duplicate = text_key in owners
        for key in (text_key, ("group", group), ("source", _normalized(row["source_uri"]))):
            if owners.setdefault(key, name) != name:
                raise ValueError(f"cross-partition {key[0]} leakage")
        lineage[name].update(_encoded({k: v for k, v in row.items() if k != "text"}))
        if not duplicate:
            kept[name].append(row)
    if not all(kept.values()):
        raise ValueError("all four predeclared partitions are required")
    return kept, {s: len(g) for s, g in groups.items()}, {s: h.hexdigest() for s, h in lineage.items()}


def _exposure(documents):
    ids, total, full = [], 0, 0
    digest = sha256()
    for pair in documents:
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("expected document ID and token tuple")
        record_id, tokens = pair
        _id(record_id, "record ID")
        if (type(tokens) is not tuple or not 2 <= len(tokens) <= _LENGTH
                or type(tokens[-1]) is not int or tokens[-1] != 3
                or any(type(i) is not int or not 7 <= i < 65536 for i in tokens[:-1])):
            raise ValueError("expected complete 1 to 511 token documents with one final EOS")
        ids.append(record_id)
        total += len(tokens)
        full += int(len(tokens) == _LENGTH)
        digest.update(_encoded((record_id, tokens)))
    if not ids or len(ids) != len(set(ids)) or len(ids) > _MAX_RECORDS:
        raise ValueError("invalid exposure record identities")
    return {"records": len(ids), "full_length_records": full, "non_padding_tokens": total,
            "order_sha256": _sha(_encoded(ids)), "exposure_sha256": digest.hexdigest()}


def _encode(rows, tokenizer):
    documents, content = [], {}
    weights = {k: Counter() for k in _DIMENSIONS}
    for row in rows:
        tokens = tokenizer.encode(row["text"])
        if type(tokens) is not tuple or not 1 <= len(tokens) < _LENGTH:
            raise ValueError("document must fit 512 tokens including EOS")
        if any(type(i) is not int or not 7 <= i < 65536 for i in tokens):
            raise ValueError("content emitted a control or invalid token")
        if tokenizer.decode(tokens) != row["text"]:
            raise ValueError("tokenizer failed lossless round trip")
        content[row["record_id"]] = row["text_sha256"]
        documents.append((row["record_id"], tokens + (3,)))
        for key, counts in weights.items():
            counts[row[key]] += len(tokens) + 1
    totals = {k: dict(c) for k, c in weights.items()}
    return tuple(documents), {**_exposure(documents), "content_sha256": _sha(_encoded(content)),
                              "weights": totals, "weights_sha256": _sha(_encoded(totals))}


def prepare_catalogue(raw: bytes, *, expected_sha256: str, tokenizer) -> Catalogue:
    """Validate all declarations and partition boundaries before calling the supplied tokenizer."""
    if type(raw) is not bytes or len(raw) > MAX_JSON_BYTES or _sha(raw) != expected_sha256:
        raise ValueError("catalogue source size or SHA-256 mismatch")
    spec = read_json(raw.decode("utf-8"))
    _fields(spec, {"schema", "revision", "tokenizer", "sequence_length", "records"}, "catalogue")
    _id(spec["revision"], "catalogue revision")
    if (spec["schema"] != "model-data.catalogue/v1" or type(spec["sequence_length"]) is not int
            or spec["sequence_length"] != _LENGTH or spec["tokenizer"] != _IDENTITY):
        raise ValueError("unsupported schema, sequence length or tokenizer identity")
    kept, families, partitions = _partition(spec["records"])
    _vocabulary(tokenizer, spec["tokenizer"])
    views, splits = {}, {}
    for name in _VISIBLE:
        views[name], splits[name] = _encode(kept[name], tokenizer)
    counts = {name: len(rows) for name, rows in kept.items()}
    manifest = {
        "schema": "model-data.catalogue-manifest/v1", "revision": spec["revision"],
        "source_sha256": expected_sha256, "tokenizer": {**_IDENTITY, "vocab_size": 65536, "eos_id": 3, "pad_id": 4},
        "sequence_length": _LENGTH, "partition_sha256": partitions, "family_counts": families,
        "retained_records": counts, "deduplicated": len(spec["records"]) - sum(counts.values()),
        "policy": {"normalization": "nfkc-casefold-whitespace/v1", "unicode_version": unidata_version,
                   "representative": "first-in-source-order/v1", "assignment": "predeclared/v1"},
        "splits": splits,
    }
    return Catalogue(views["train"], views["validation"], _encoded(manifest))


def verify_view(documents, *, split, manifest, expected_sha256):
    """Check a trainer-facing sequence against an independently pinned producer manifest."""
    if (split not in _VISIBLE or type(manifest) is not dict
            or manifest.get("schema") != "model-data.catalogue-manifest/v1"
            or _sha(_encoded(manifest)) != expected_sha256):
        raise ValueError("wrong split or catalogue manifest SHA-256")
    if type(documents) not in (tuple, list) or not 1 <= len(documents) <= _MAX_RECORDS:
        raise ValueError("expected a bounded document sequence")
    if type(manifest.get("splits")) is not dict or type(manifest["splits"].get(split)) is not dict:
        raise ValueError("missing visible partition")
    view = manifest["splits"][split]
    exposure = _exposure(documents)
    if any(exposure[k] != view.get(k) for k in exposure):
        raise ValueError("record order, identity or exposure mismatch")
    return exposure
