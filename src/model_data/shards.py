"""Bind bounded deterministic token shards to one prepared split and tokenizer."""

from bisect import bisect_right
from dataclasses import dataclass
import re
from typing import Callable

from .contracts import TokenizerArtifact, load_tokenizer_artifact, read_json
from .overlap import _encoded, _normalized_text, _sha, _text
from .splits import (
    LEXICAL_MANIFEST_SCHEMA, MANIFEST_SCHEMA, MAX_BYTES, MAX_RECORDS, SPLITS, _assign_groups, _fields, _id,
    _lexical_links, _policy, decode_request,
)


SHARD_SCHEMA = "model-data.token-shard/v1"
SHARD_MANIFEST_SCHEMA = "model-data.token-shard-manifest/v1"
MAX_SHARD_BYTES = 65_536
MAX_SHARD_TOKENS = 4096
_LAYOUT_ERROR = "shard manifest or payloads differ from the canonical layout"
_BYTE_BPE_REVISION_PREFIX = "byte-bpe/v1@sha256:"


@dataclass(frozen=True)
class TokenShards:
    """A canonical manifest and its shard bytes in increasing index order."""

    manifest: bytes
    shards: tuple[bytes, ...]


@dataclass(frozen=True)
class TokenizedRecord:
    record_id: str
    text_sha256: str
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class IndexedTokenShards:
    """Verified record offsets with a caller-owned shard byte reader."""

    _offsets: tuple[int, ...]
    _pins: tuple[str, ...]
    _record_count: int
    _read_shard: Callable[[int], bytes]

    def __len__(self):
        return self._record_count

    def read(self, position):
        """Return a zero-based logical record from its pinned shard."""
        index, offset = self._locate(position)
        return self._record(self._load(index), offset)

    def read_many(self, positions):
        """Return records in caller order, verifying each requested shard once."""
        if type(positions) not in (list, tuple) or len(positions) > MAX_RECORDS:
            raise ValueError(f"provide a list or tuple of at most {MAX_RECORDS} record positions")
        groups = {}
        for output_position, position in enumerate(positions):
            index, offset = self._locate(position)
            groups.setdefault(index, []).append((output_position, offset))

        result = [None] * len(positions)
        for index, requests in groups.items():
            records = self._load(index)
            for output_position, offset in requests:
                result[output_position] = self._record(records, offset)
        return tuple(result)

    def _locate(self, position):
        if type(position) is not int or not 0 <= position < self._record_count:
            raise IndexError("tokenized record index is outside the selected split")
        index = bisect_right(self._offsets, position) - 1
        return index, position - self._offsets[index]

    def _load(self, index):
        shard = _parse(self._read_shard(index), MAX_SHARD_BYTES, "token shard", expected_sha256=self._pins[index])
        return shard["records"]

    @staticmethod
    def _record(records, offset):
        item = records[offset]
        return TokenizedRecord(item["record_id"], item["text_sha256"], tuple(item["tokens"]))


def _digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _parse(raw, limit, name, *, expected_sha256):
    if type(raw) is not bytes or len(raw) > limit:
        raise ValueError(f"{name} must be bounded bytes")
    if not _digest(expected_sha256) or _sha(raw) != expected_sha256:
        raise ValueError(f"{name} SHA-256 mismatch")
    return read_json(raw.decode("utf-8"))


def _retained_inventory(source, selected_split, equivalence):
    splits = source.get("splits")
    _fields(splits, set(SPLITS), "split inventory")
    retained = {}
    for split, partition in splits.items():
        label = "selected split" if split == selected_split else f"{split} split"
        _fields(partition, {"records", "sha256", "groups"}, label)
        rows, groups, pin = partition["records"], partition["groups"], partition["sha256"]
        if (type(rows) is not list or len(rows) > MAX_RECORDS or type(groups) is not int
                or not 0 <= groups <= len(rows) or bool(groups) != bool(rows) or (split != "validation" and not rows)
                or not _digest(pin) or _sha(_encoded(rows)) != pin):
            raise ValueError(f"{label} records or SHA-256 differ from the manifest")
        previous = ""
        for row in rows:
            _fields(row, {"record_id", "text"}, "retained record")
            key, text = row["record_id"], row["text"]
            _id(key, "record ID")
            raw = _text(text, 4096, "retained text")
            if key <= previous:
                raise ValueError("retained record IDs must be unique and sorted")
            if key in retained:
                raise ValueError("retained record ID occurs in multiple splits")
            previous = key
            text_pin = _sha(raw)
            comparison_pin = _sha(_normalized_text(text).encode("utf-8")) if equivalence == "normalized_exact" else text_pin
            retained[key] = (split, text_pin, comparison_pin)
    return retained


def _check_split_lineage(source, retained, policy):
    lineage = source.get("lineage")
    if type(lineage) is not list or not 2 <= len(lineage) <= MAX_RECORDS:
        raise ValueError("split manifest requires bounded record lineage")
    declared, owners, representatives = {}, {}, {}
    for entry in lineage:
        _fields(entry, {"record_id", "split", "group_id", "group_sha256", "representative_id",
                        "text_sha256", "comparison_sha256", "record_sha256",
                        "source_uri", "source_revision", "license"}, "split lineage")
        key, split, origin = entry["record_id"], entry["split"], entry["group_id"]
        _id(key, "lineage record ID")
        _id(entry["representative_id"], "lineage representative ID")
        if origin is not None:
            _id(origin, "lineage group ID")
        if (key in declared or split not in SPLITS or any(not _digest(entry[name]) for name in (
                "group_sha256", "comparison_sha256", "text_sha256"))):
            raise ValueError("invalid split lineage identity")
        for label, identity in (("group", entry["group_sha256"]), ("origin", origin),
                                ("text equivalence", entry["comparison_sha256"]), ("raw text", entry["text_sha256"])):
            if identity is not None and owners.setdefault((label, identity), split) != split:
                raise ValueError(f"declared {label} crosses splits")
        declared[key] = entry
        if entry["representative_id"] == key:
            representatives[key] = (split, entry["text_sha256"])
    if {key: (split, text_pin) for key, (split, text_pin, _) in retained.items()} != representatives:
        raise ValueError("retained split rows differ from their declared lineage")
    for key, (_, _, comparison_pin) in retained.items():
        if declared[key]["comparison_sha256"] != comparison_pin:
            raise ValueError("retained comparison digest differs from the declared policy")
    comparisons_by_text = {}
    for entry in declared.values():
        text_pin, comparison_pin = entry["text_sha256"], entry["comparison_sha256"]
        if policy["equivalence"] == "exact_bytes" and comparison_pin != text_pin:
            raise ValueError("exact-byte lineage comparison digest differs from its raw text digest")
        if comparisons_by_text.setdefault(text_pin, comparison_pin) != comparison_pin:
            raise ValueError("one raw text digest has conflicting comparison digests")
        representative = entry["representative_id"]
        if representative not in representatives or any(entry[field] != declared[representative][field]
                for field in ("split", "group_sha256", "comparison_sha256")):
            raise ValueError("declared representative differs from its lineage group")
    ordered = dict(sorted(declared.items()))
    comparison_pins = {key: entry["comparison_sha256"] for key, entry in ordered.items()}
    request = {key: policy.get(key) for key in ("equivalence", "seed", "group_counts")}
    lexical_policy = None
    if source["schema"] == LEXICAL_MANIFEST_SCHEMA:
        lexical_policy = policy.get("lexical_link")
        inputs = {"method", "numerator", "denominator"}
        _fields(lexical_policy, inputs | {"normalization", "tokenization", "unicode_version"}, "lexical link policy")
        request["lexical_link"] = {key: lexical_policy[key] for key in inputs}
    elif "lexical_link" in policy or "lexical_links" in source:
        raise ValueError("lexical links require a v2 split manifest")
    allocation = _policy(request)
    if any(policy.get(key) != allocation[key] for key in ("allocation", "representative")):
        raise ValueError("unknown split allocation or representative rule")

    edges = ()
    if lexical_policy is not None:
        checked_policy = allocation["lexical_link"]
        if (any(lexical_policy[key] != checked_policy[key] for key in ("normalization", "tokenization"))
                or type(lexical_policy["unicode_version"]) is not str or not lexical_policy["unicode_version"]):
            raise ValueError("unknown lexical normalization or tokenization policy")
        # Either duplicate policy guarantees that an alias and its representative share normalized text.
        normalized = {row["record_id"]: _normalized_text(row["text"])
                      for partition in source["splits"].values() for row in partition["records"]}
        normalized_by_id = {key: normalized[entry["representative_id"]] for key, entry in ordered.items()}
        evidence = _lexical_links(normalized_by_id, checked_policy)
        edges = evidence["edges"]
        if any(declared[edge["left_id"]]["split"] != declared[edge["right_id"]]["split"] for edge in edges):
            raise ValueError("lexical link crosses splits")
        if _encoded(source.get("lexical_links")) != _encoded(evidence):
            raise ValueError("lexical link evidence differs from the declared policy and texts")

    groups, first_by_comparison = _assign_groups(ordered, comparison_pins, comparison_pins, edges, allocation)
    message = "split manifest differs from the seeded group assignment"
    if groups != source.get("groups") or any(
            source["splits"][split]["groups"] != count for split, count in allocation["group_counts"].items()):
        raise ValueError(message)
    for group in groups:
        for key in group["record_ids"]:
            entry = declared[key]
            if (entry["split"] != group["split"] or entry["group_sha256"] != group["group_sha256"]
                    or entry["representative_id"] != first_by_comparison[comparison_pins[key]]):
                raise ValueError(message)


def _source(raw, expected_sha256, split, tokenizer_sha256, artifact, *, split_request, split_request_sha256):
    source = _parse(raw, MAX_BYTES, "split manifest", expected_sha256=expected_sha256)
    if type(source) is not dict or source.get("schema") not in (MANIFEST_SCHEMA, LEXICAL_MANIFEST_SCHEMA):
        raise ValueError("expected a prepared group split manifest")
    if split not in SPLITS:
        raise ValueError("select train, validation or test")
    if split_request is not None or split_request_sha256 is not None:
        if not _digest(split_request_sha256):
            raise ValueError("provide the independently expected split request SHA-256")
        expected = decode_request(split_request, expected_sha256=split_request_sha256)
        if raw != _encoded(expected):
            raise ValueError("split manifest differs from the pinned catalogue request")
    else:
        policy = source.get("policy")
        if (type(policy) is not dict or policy.get("equivalence") not in ("exact_bytes", "normalized_exact")
                or source.get("policy_sha256") != _sha(_encoded(policy))):
            raise ValueError("split comparison policy or its SHA-256 differs from the manifest")
        _check_split_lineage(source, _retained_inventory(source, split, policy["equivalence"]), policy)
    if not _digest(tokenizer_sha256) or type(artifact) is not TokenizerArtifact:
        raise ValueError("provide a full tokenizer SHA-256 and pinned vocabulary projection")
    verified = load_tokenizer_artifact(artifact.raw_bytes, expected_sha256=artifact.sha256, revision=artifact.revision)
    if verified != artifact:
        raise ValueError("vocabulary object differs from its pinned bytes")
    if (artifact.revision.startswith(_BYTE_BPE_REVISION_PREFIX)
            and artifact.revision != _BYTE_BPE_REVISION_PREFIX + tokenizer_sha256):
        raise ValueError("byte-BPE revision disagrees with the full tokenizer SHA-256")
    selected = source["splits"][split]
    binding = {"split_manifest_sha256": expected_sha256, "split": split, "split_sha256": selected["sha256"],
               "tokenizer": {"revision": artifact.revision, "sha256": tokenizer_sha256,
                             "vocabulary_sha256": artifact.sha256}}
    return selected["records"], binding


def _limit(max_tokens):
    if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_SHARD_TOKENS:
        raise ValueError("max_tokens must be between 1 and 4096")
    return max_tokens


def _record(row, tokens, vocabulary, max_tokens):
    if type(tokens) not in (tuple, list) or not 1 <= len(tokens) <= max_tokens:
        raise ValueError("each complete document must fit the token limit")
    controls = {vocabulary.system_id, vocabulary.user_id, vocabulary.assistant_id, vocabulary.end_id,
                vocabulary.pad_id, vocabulary.start_id, vocabulary.bos_id}
    if any(type(token) is not int or not 0 <= token < vocabulary.vocab_size or token in controls for token in tokens):
        raise ValueError("document contains an invalid or special token ID")
    return TokenizedRecord(row["record_id"], _sha(row["text"].encode("utf-8")), tuple(tokens))


def _pack_shard(index, records):
    raw = _encoded({"schema": SHARD_SCHEMA, "index": index, "records": [
        {"record_id": row.record_id, "text_sha256": row.text_sha256, "tokens": row.tokens} for row in records
    ]})
    if len(raw) > MAX_SHARD_BYTES:
        raise ValueError("shard exceeds its transport byte limit")
    return raw, {"index": index, "sha256": _sha(raw), "size_bytes": len(raw),
                 "records": len(records), "tokens": sum(len(row.tokens) for row in records)}


def _manifest(binding, max_tokens, descriptors):
    return _encoded({"schema": SHARD_MANIFEST_SCHEMA, **binding,
                     "policy": {"method": "ordered-next-fit/v1", "max_tokens": max_tokens},
                     "record_count": sum(item["records"] for item in descriptors),
                     "token_count": sum(item["tokens"] for item in descriptors), "shards": descriptors})


def _assemble(records, binding, max_tokens):
    groups = []
    available = 0
    for record in records:
        size = len(record.tokens)
        if size > available:
            groups.append([])
            available = max_tokens
        groups[-1].append(record)
        available -= size

    payloads, descriptors = [], []
    for index, group in enumerate(groups):
        shard, descriptor = _pack_shard(index, group)
        payloads.append(shard)
        descriptors.append(descriptor)
    return TokenShards(_manifest(binding, max_tokens, descriptors), tuple(payloads))


def build_shards(split_manifest, *, split_manifest_sha256, split, tokenizer_sha256, vocabulary_artifact,
                 encode, max_tokens, split_request=None, split_request_sha256=None):
    """Encode each retained document once using the explicitly selected caller backend."""
    max_tokens = _limit(max_tokens)
    if not callable(encode):
        raise ValueError("provide an explicit text encoder")
    rows, binding = _source(split_manifest, split_manifest_sha256, split, tokenizer_sha256, vocabulary_artifact,
                            split_request=split_request, split_request_sha256=split_request_sha256)
    records = [_record(row, encode(row["text"]), vocabulary_artifact.vocabulary, max_tokens) for row in rows]
    return _assemble(records, binding, max_tokens)


def _check_descriptors(descriptors, max_tokens, record_count):
    previous_tokens = 0
    total_records = 0
    for index, descriptor in enumerate(descriptors):
        _fields(descriptor, {"index", "sha256", "size_bytes", "records", "tokens"}, "shard descriptor")
        records, tokens = descriptor["records"], descriptor["tokens"]
        if (any(type(descriptor[field]) is not int for field in ("index", "size_bytes", "records", "tokens"))
                or descriptor["index"] != index or not _digest(descriptor["sha256"])
                or not 1 <= descriptor["size_bytes"] <= MAX_SHARD_BYTES
                or not 1 <= records <= tokens <= max_tokens):
            raise ValueError(_LAYOUT_ERROR)
        # Every other record consumes at least one token in this shard.
        largest_first_record = tokens - (records - 1)
        if index and previous_tokens + largest_first_record <= max_tokens:
            raise ValueError(_LAYOUT_ERROR)
        previous_tokens = tokens
        total_records += records
    if total_records != record_count:
        raise ValueError(_LAYOUT_ERROR)


def _verify_shards(manifest_bytes, read_shard, *, expected_manifest_sha256, split_manifest, split_manifest_sha256, split,
                   tokenizer_sha256, vocabulary_artifact, shard_count=None, collected=None, visit_record=None,
                   encode=None, split_request, split_request_sha256):
    if encode is not None and not callable(encode):
        raise ValueError("encoder must be callable")
    manifest = _parse(manifest_bytes, MAX_SHARD_BYTES, "shard manifest", expected_sha256=expected_manifest_sha256)
    rows, binding = _source(split_manifest, split_manifest_sha256, split, tokenizer_sha256, vocabulary_artifact,
                            split_request=split_request, split_request_sha256=split_request_sha256)
    _fields(manifest, set(binding) | {"schema", "policy", "record_count", "token_count", "shards"}, "shard manifest")
    if manifest["schema"] != SHARD_MANIFEST_SCHEMA or any(manifest[key] != value for key, value in binding.items()):
        raise ValueError("shard manifest split or tokenizer identity mismatch")
    _fields(manifest["policy"], {"method", "max_tokens"}, "shard policy")
    max_tokens = _limit(manifest["policy"]["max_tokens"])
    descriptors = manifest["shards"]
    if (type(descriptors) is not list or len(descriptors) > len(rows)
            or (shard_count is not None and len(descriptors) != shard_count)):
        raise ValueError("incomplete or extra shard payloads")
    _check_descriptors(descriptors, max_tokens, len(rows))
    if manifest_bytes != _manifest(binding, max_tokens, descriptors):
        raise ValueError(_LAYOUT_ERROR)

    offsets = []
    count = 0
    for index, descriptor in enumerate(descriptors):
        raw = read_shard(index)
        shard = _parse(raw, MAX_SHARD_BYTES, "token shard", expected_sha256=descriptor["sha256"])
        _fields(shard, {"schema", "index", "records"}, "token shard")
        items = shard["records"]
        if type(items) is not list or not 1 <= len(items) <= len(rows) - count:
            raise ValueError("unexpected shard record count")
        local = []
        for position, item in enumerate(items, start=count):
            _fields(item, {"record_id", "text_sha256", "tokens"}, "tokenized record")
            row = _record(rows[position], item["tokens"], vocabulary_artifact.vocabulary, max_tokens)
            if item["record_id"] != row.record_id or item["text_sha256"] != row.text_sha256:
                raise ValueError("shard records differ from the selected split order or text identity")
            local.append(row)
        canonical, details = _pack_shard(index, local)
        if (raw != canonical or descriptor != details
                or (index and descriptors[index - 1]["tokens"] + len(local[0].tokens) <= max_tokens)):
            raise ValueError(_LAYOUT_ERROR)
        if encode is not None:
            for position, record in enumerate(local, start=count):
                expected = encode(rows[position]["text"])
                if (type(expected) not in (tuple, list) or len(expected) != len(record.tokens)
                        or any(type(token) is not int or token != actual
                               for token, actual in zip(expected, record.tokens))):
                    raise ValueError("shard tokens differ from the pinned tokenizer and source text")
        if visit_record is not None:
            for position, record in enumerate(local, start=count):
                visit_record(position, record)
        offsets.append(count)
        count += len(local)
        if collected is not None:
            collected.extend(local)
    return IndexedTokenShards(tuple(offsets), tuple(item["sha256"] for item in descriptors), count, read_shard)


def open_indexed_shards(manifest_bytes, *, read_shard, expected_manifest_sha256, split_manifest,
                        split_manifest_sha256, split, tokenizer_sha256, vocabulary_artifact, visit_record=None,
                        encode=None, split_request=None, split_request_sha256=None):
    """Verify all shards, optionally checking encodings before visiting records."""
    if not callable(read_shard):
        raise ValueError("provide an explicit shard byte reader")
    if visit_record is not None and not callable(visit_record):
        raise ValueError("record visitor must be callable")
    return _verify_shards(manifest_bytes, read_shard, expected_manifest_sha256=expected_manifest_sha256,
                          split_manifest=split_manifest, split_manifest_sha256=split_manifest_sha256, split=split,
                          tokenizer_sha256=tokenizer_sha256, vocabulary_artifact=vocabulary_artifact,
                          visit_record=visit_record, encode=encode,
                          split_request=split_request, split_request_sha256=split_request_sha256)


def read_shards(bundle, *, expected_manifest_sha256, split_manifest, split_manifest_sha256, split,
                tokenizer_sha256, vocabulary_artifact, encode=None, split_request=None, split_request_sha256=None):
    """Verify the ordered bundle and optionally re-encode its documents."""
    if type(bundle) is not TokenShards or type(bundle.shards) is not tuple or len(bundle.shards) > MAX_RECORDS:
        raise ValueError("expected one bounded ordered shard bundle")
    records = []
    _verify_shards(bundle.manifest, bundle.shards.__getitem__, expected_manifest_sha256=expected_manifest_sha256,
                    split_manifest=split_manifest, split_manifest_sha256=split_manifest_sha256, split=split,
                    tokenizer_sha256=tokenizer_sha256, vocabulary_artifact=vocabulary_artifact,
                   shard_count=len(bundle.shards), collected=records, encode=encode,
                   split_request=split_request, split_request_sha256=split_request_sha256)
    return tuple(records)
