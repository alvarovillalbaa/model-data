"""A small, rights-declared reference corpus with protected family partitions."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

from .contracts import load_tokenizer_artifact, read_json
from .overlap import _encoded, _sha, _text
from .shards import TokenizedRecord, build_shards, read_shards
from .splits import MAX_BYTES, MAX_RECORDS, _fields, _id, prepare_split


SCHEMA = "model-data.reference/v1"
_ROLES = ("train", "validation", "calibration", "test")
_NAMES = {"train": "train", "validation": "val"}
_TOKENIZER = "data/tokenizer/tokenizer_v001"
_VOCABULARY = "data/tokenizer/vocabulary.json"


@dataclass(frozen=True)
class ReferenceData:
    manifest: dict
    files: dict[str, bytes]


def _vocabulary(tokenizer, identity):
    _fields(identity, {"revision", "sha256", "vocabulary_sha256", "license"}, "tokenizer")
    artifact = tokenizer.artifact_bytes()
    if (type(artifact) is not bytes or not 1 <= len(artifact) <= 65536 or _sha(artifact) != identity["sha256"]
            or type(identity["revision"]) is not str
            or not identity["revision"].endswith("@sha256:" + identity["sha256"])):
        raise ValueError("tokenizer bytes or revision differ from the selected identity")
    _text(identity["license"], 128, "tokenizer license")
    vocab = tokenizer.vocabulary_bytes()
    pinned = load_tokenizer_artifact(vocab, expected_sha256=identity["vocabulary_sha256"],
                                     revision=identity["revision"])
    spec = pinned.vocabulary
    if spec.vocab_size != 65536 or spec.end_id == spec.pad_id:
        raise ValueError("reference requires 65,536 tokens and distinct EOS and PAD")
    return pinned, {_TOKENIZER: artifact, _VOCABULARY: vocab}


def _partition(spec):
    """Deduplicate before allocating any groups, including the calibration reserve."""
    quotas = spec["family_counts"]
    _fields(quotas, set(_ROLES), "family counts")
    if any(type(n) is not int or n < 1 for n in quotas.values()):
        raise ValueError("each reference partition needs at least one family")
    rows = spec["records"]
    if type(rows) is not list or not 4 <= len(rows) <= MAX_RECORDS:
        raise ValueError("reference requires 4 to 128 records")
    fields = {"record_id", "group_id", "text", "source_uri", "source_revision", "license"}
    records, metadata = [], {}
    for item in rows:
        _fields(item, fields | {"language", "domain", "permission", "text_sha256"}, "source record")
        for field in ("language", "domain", "group_id", "record_id"):
            _id(item[field], field)
        if _sha(_text(item["text"], 4096, "source text")) != item["text_sha256"]:
            raise ValueError("declared source text digest mismatch")
        permission = item["permission"]
        _fields(permission, {"status", "basis", "allowed_uses"}, "permission")
        _text(permission["basis"], 256, "permission basis")
        uses = permission["allowed_uses"]
        if (permission["status"] != "permission_confirmed" or type(uses) is not list
                or not uses or not all(type(use) is str and use in _ROLES for use in uses)):
            raise ValueError("source use not approved")
        records.append({k: item[k] for k in fields})
        metadata[item["record_id"]] = {k: item[k] for k in item.keys() - {"text"}}
    # The existing three-way allocator orders complete connected groups.
    # Reserve the first calibration quota of the test bucket before encoding.
    policy = {"equivalence": "normalized_exact", "seed": spec["seed"],
              "lexical_link": spec["lexical_link"],
              "group_counts": {"train": quotas["train"], "validation": quotas["validation"],
                               "test": quotas["calibration"] + quotas["test"]}}
    split = prepare_split(records, policy=policy)
    allocations = {role: [] for role in _ROLES}
    for group in split["groups"]:
        role = group["split"]
        if role == "test" and len(allocations["calibration"]) < quotas["calibration"]:
            role = "calibration"
        for key in group["record_ids"]:
            if role not in metadata[key]["permission"]["allowed_uses"]:
                raise ValueError("assigned partition lacks permission")
        allocations[role].append(group["group_sha256"])
    return split, metadata, allocations


def _publish_split(split, records, metadata, files, length, vocab):
    """Next-fit complete documents with scored EOS and unscored right padding."""
    descriptors, documents, tokens = [], [], []
    weights = {key: Counter() for key in ("source_uri", "language", "domain")}

    def flush():
        index = len(descriptors)
        path = f"data/shards/{split}/{index:04d}.json"
        pad = length - len(tokens)
        raw = _encoded({"schema": "model-data.packed-documents/v1", "split": split, "index": index,
                        "documents": documents, "tokens": tokens + [vocab.pad_id] * pad})
        files[path] = raw
        descriptors.append({"path": path, "sha256": _sha(raw), "index": index, "records": len(documents),
                            "non_padding_tokens": len(tokens), "padding_tokens": pad})
        documents.clear()
        tokens.clear()

    for record in records:
        n = len(record.tokens) + 1
        if n > length:
            raise ValueError("document including EOS exceeds the sequence length")
        if len(tokens) + n > length:
            flush()
        item = metadata[record.record_id]
        for field, counts in weights.items():
            counts[item[field]] += n
        documents.append({**item, "offset": len(tokens), "tokens_including_eos": n})
        tokens.extend(record.tokens)
        tokens.append(vocab.end_id)
    flush()
    path = f"data/manifests/baseline_mix_{_NAMES[split]}_v001.jsonl"
    files[path] = b"".join(map(_encoded, descriptors))
    return {"manifest": path, "records": len(records), "shards": len(descriptors),
            "non_padding_tokens": sum(d["non_padding_tokens"] for d in descriptors),
            "padding_tokens": sum(d["padding_tokens"] for d in descriptors),
            "weights": {field: dict(counts) for field, counts in weights.items()}}


def prepare_reference(raw: bytes, *, expected_sha256: str, tokenizer) -> ReferenceData:
    """Run on a protected producer. Only training and validation reach the output."""
    if type(raw) is not bytes or len(raw) > MAX_BYTES or _sha(raw) != expected_sha256:
        raise ValueError("reference source size or SHA-256 mismatch")
    spec = read_json(raw.decode("utf-8"))
    _fields(spec, {"schema", "revision", "tokenizer", "sequence_length", "family_counts", "records",
                   "seed", "lexical_link"}, "reference source")
    _id(spec["revision"], "reference revision")
    length = spec["sequence_length"]
    if spec["schema"] != "model-data.reference-input/v1" or type(length) is not int or length not in (512, 2048):
        raise ValueError("unsupported reference schema or sequence length")
    vocab, files = _vocabulary(tokenizer, spec["tokenizer"])
    split, metadata, groups = _partition(spec)
    split_raw = _encoded(split)
    results = {}
    for name in _NAMES:
        inputs = dict(split_manifest_sha256=_sha(split_raw), split=name, encode=tokenizer.encode,
                      tokenizer_sha256=spec["tokenizer"]["sha256"], vocabulary_artifact=vocab)
        bundle = build_shards(split_raw, max_tokens=length - 1, **inputs)
        rows = read_shards(bundle, expected_manifest_sha256=_sha(bundle.manifest), split_manifest=split_raw,
                           **inputs)
        for record, source in zip(rows, split["splits"][name]["records"], strict=True):
            if tokenizer.decode(record.tokens) != source["text"]:
                raise ValueError("tokenizer failed lossless round trip")
        results[name] = _publish_split(name, rows, metadata, files, length, vocab.vocabulary)
    manifest = {"schema": SCHEMA, "revision": spec["revision"], "source_sha256": expected_sha256,
                "tokenizer": {**spec["tokenizer"], "vocab_size": vocab.vocabulary.vocab_size,
                              "eos_id": vocab.vocabulary.end_id, "pad_id": vocab.vocabulary.pad_id},
                "sequence_length": length, "family_counts": spec["family_counts"],
                "partition_sha256": {name: _sha(_encoded(members)) for name, members in groups.items()},
                "deduplicated": split["input_records"] - split["retained_records"],
                "split_policy": split["policy"], "splits": results, "files": _inventory(files)}
    return ReferenceData(manifest, files)


def _inventory(files):
    return {path: {"sha256": _sha(raw), "bytes": len(raw)} for path, raw in sorted(files.items())}


def _check_path(name):
    if (name not in (_TOKENIZER, _VOCABULARY)
            and not re.fullmatch(r"data/(shards/(train|validation)/[0-9]{4}\.json|"
                                 r"manifests/baseline_mix_(train|val)_v001\.jsonl)", name)):
        raise ValueError("invalid reference artifact path")


def _check_layout(manifest, files, artifacts, tokenizer, vocabulary):
    """Reconstruct visible pack boundaries, counts and assignments from decoded documents."""
    spec = manifest["tokenizer"]
    length = manifest["sequence_length"]
    if (spec["eos_id"] != vocabulary.end_id or spec["pad_id"] != vocabulary.pad_id
            or spec["vocab_size"] != vocabulary.vocab_size or length not in (512, 2048)):
        raise ValueError("inconsistent reference shape or controls")
    regenerated = dict(artifacts)
    assignments = {}
    seen = set()
    for role in _NAMES:
        info = manifest["splits"][role]
        rows = files[info["manifest"]].splitlines()
        metadata, records = {}, []
        for row in rows:
            packed = read_json(files[read_json(row.decode())["path"]].decode())
            for item in packed["documents"]:
                start = item.pop("offset")
                stop = start + item.pop("tokens_including_eos") - 1
                if not 0 <= start < stop < len(packed["tokens"]) == length:
                    raise ValueError("invalid packed document span")
                tokens = packed["tokens"][start:stop]
                text = tokenizer.decode(tokens)
                if (packed["tokens"][stop] != vocabulary.end_id
                        or _sha(text.encode()) != item["text_sha256"] or list(tokenizer.encode(text)) != tokens):
                    raise ValueError("tokenizer does not reproduce the pinned documents")
                key = item["record_id"]
                permission = item["permission"]
                if (key in seen or assignments.setdefault(item["group_id"], role) != role
                        or permission["status"] != "permission_confirmed" or role not in permission["allowed_uses"]):
                    raise ValueError("duplicate, cross-split or unapproved reference document")
                seen.add(key)
                metadata[key] = item
                records.append(TokenizedRecord(key, item["text_sha256"], tuple(tokens)))
        if not records or _publish_split(role, records, metadata, regenerated, length, vocabulary) != info:
            raise ValueError("reference split summary does not match reconstructed documents")
    if regenerated != files:
        raise ValueError("reference files differ from reconstructed packing")


def write_reference(bundle: ReferenceData, directory) -> str:
    """Publish to a new directory, committing the pinned inventory last."""
    if bundle.manifest["schema"] != SCHEMA or _inventory(bundle.files) != bundle.manifest["files"]:
        raise ValueError("reference contents changed")
    for name in bundle.files:
        _check_path(name)
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, payload in bundle.files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
    raw = _encoded(bundle.manifest)
    with (root / "manifest.json").open("xb") as stream:
        stream.write(raw)
    return _sha(raw)


def load_reference(directory, *, expected_sha256: str, tokenizer, source: bytes | None = None) -> ReferenceData:
    """Verify all bytes against a trusted inventory. A producer can also replay admission."""
    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("reference requires a regular directory")

    def pinned(name, pin):
        path = root / name
        if path.is_symlink() or not path.is_file() or path.resolve() != root.resolve() / name:
            raise ValueError("reference needs regular files without symlinks")
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES or _sha(raw) != pin:
            raise ValueError("reference file SHA-256 mismatch")
        return raw

    manifest = read_json(pinned("manifest.json", expected_sha256).decode("utf-8"))
    if manifest["schema"] != SCHEMA:
        raise ValueError("unknown reference schema")
    identity = {k: manifest["tokenizer"][k] for k in ("revision", "sha256", "vocabulary_sha256", "license")}
    vocab, artifacts = _vocabulary(tokenizer, identity)
    inventory = manifest["files"]
    for name in inventory:
        _check_path(name)
    allowed = {Path(name) for name in inventory} | {Path("manifest.json")}
    allowed.update(parent for name in inventory for parent in Path(name).parents)
    for path in root.rglob("*"):
        if path.is_symlink() or path.relative_to(root) not in allowed:
            raise ValueError("unexpected reference contents")
    files = {name: pinned(name, entry["sha256"]) for name, entry in inventory.items()}
    if _inventory(files) != inventory or any(files[name] != data for name, data in artifacts.items()):
        raise ValueError("inconsistent reference inventory")
    _check_layout(manifest, files, artifacts, tokenizer, vocab.vocabulary)
    bundle = ReferenceData(manifest, files)
    if source is not None and prepare_reference(source, expected_sha256=manifest["source_sha256"],
                                                tokenizer=tokenizer) != bundle:
        raise ValueError("reference differs from producer replay")
    return bundle
