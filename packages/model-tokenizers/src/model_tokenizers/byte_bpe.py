"""Deterministic reference BPE over UTF-8 bytes and explicit document boundaries."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import re

_SCHEMA = "byte-bpe/v1"
_SPECIAL_IDS = dict(zip(("system", "user", "assistant", "end", "pad", "start", "bos"), range(256, 263)))
_FIRST_MERGE = 263
_MAX_BYTES = 16384
_MAX_MERGES = 64
_MAX_DOCUMENTS = 256
_MAX_SLICES = 16


def _canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def _digest(raw):
    return sha256(raw).hexdigest()


def _require_digest(value):
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA-256 digest")


def _merge_limit(value):
    if type(value) is not int or not 0 <= value <= _MAX_MERGES:
        raise ValueError("max_merges must be an integer from 0 to 64")


def _text_bytes(text):
    if type(text) is not str or len(text) > _MAX_BYTES:
        raise ValueError("expected text of at most 16,384 UTF-8 bytes")
    raw = text.encode("utf-8")
    if len(raw) > _MAX_BYTES:
        raise ValueError("text exceeds 16,384 UTF-8 bytes")
    return raw


def _document_bytes(documents, *, allow_empty=False):
    minimum = 0 if allow_empty else 1
    if type(documents) not in (list, tuple) or not minimum <= len(documents) <= _MAX_DOCUMENTS:
        raise ValueError(f"expected {minimum} to 256 text documents")
    rows, total = [], 0
    for text in documents:
        payload = _text_bytes(text)
        total += len(payload)
        if total > _MAX_BYTES:
            raise ValueError("total document length exceeds 16,384 UTF-8 bytes")
        rows.append(payload)
    return rows, total


def _replace_pair(tokens, pair, merged):
    result = []
    index = 0
    left, right = pair
    while index < len(tokens):
        token = tokens[index]
        if token == left and index + 1 < len(tokens) and tokens[index + 1] == right:
            result.append(merged)
            index += 2
        else:
            result.append(token)
            index += 1
    return result


def _expansions(merges):
    expansions = {i: bytes([i]) for i in range(256)}
    seen = set()
    for merged, pair in enumerate(merges, _FIRST_MERGE):
        if (type(pair) is not tuple or len(pair) != 2
                or any(type(symbol) is not int or symbol not in expansions for symbol in pair)):
            raise ValueError("merge symbols must be byte IDs or earlier merge IDs")
        if pair in seen:
            raise ValueError("duplicate merge pair")
        seen.add(pair)
        left, right = (expansions[symbol] for symbol in pair)
        if len(left) + len(right) > _MAX_BYTES:
            raise ValueError("a merge expands beyond the 16,384-byte limit")
        expansions[merged] = left + right
    return expansions


@dataclass(frozen=True)
class ByteBPE:
    """An ordered merge table and the identity of the small training input."""

    merges: tuple[tuple[int, int], ...]
    corpus_sha256: str
    max_merges: int

    def __post_init__(self):
        _require_digest(self.corpus_sha256)
        _merge_limit(self.max_merges)
        if type(self.merges) is not tuple or len(self.merges) > self.max_merges:
            raise ValueError("merge table must fit its declared max_merges")
        _expansions(self.merges)

    def encode(self, text: str) -> tuple[int, ...]:
        """Encode ordinary text without inserting or recognizing special IDs."""
        tokens = _text_bytes(text)
        for merged, pair in enumerate(self.merges, _FIRST_MERGE):
            tokens = _replace_pair(tokens, pair, merged)
        return tuple(tokens)

    def decode(self, tokens: tuple[int, ...] | list[int]) -> str:
        """Decode ordinary tokens, requiring the result to be valid UTF-8."""
        if type(tokens) not in (tuple, list) or len(tokens) > _MAX_BYTES:
            raise ValueError("expected an array of at most 16,384 token IDs")
        expansions = _expansions(self.merges)
        result = bytearray()
        for token in tokens:
            if type(token) is not int or token not in expansions:
                raise ValueError("expected a byte or merge token ID")
            part = expansions[token]
            if len(result) + len(part) > _MAX_BYTES:
                raise ValueError("decoded text exceeds 16,384 UTF-8 bytes")
            result.extend(part)
        return result.decode("utf-8")

    def artifact_bytes(self) -> bytes:
        return _canonical({"schema": _SCHEMA, "training": {
            "max_merges": self.max_merges, "corpus_sha256": self.corpus_sha256,
        }, "merges": self.merges})

    def vocabulary_bytes(self) -> bytes:
        """Project only the vocabulary shape and IDs accepted by Model Data."""
        return _canonical({"schema": "token-vocabulary/v1", "special_ids": _SPECIAL_IDS,
                           "vocab_size": _FIRST_MERGE + len(self.merges)})

    def inspect(self) -> dict:
        digest = _digest(self.artifact_bytes())
        return {
            "schema": "byte-bpe-inspection/v1", "backend": _SCHEMA, "normalization": "identity",
            "revision": f"{_SCHEMA}@sha256:{digest}", "artifact_sha256": digest,
            "vocabulary_sha256": _digest(self.vocabulary_bytes()),
            "training": {"corpus_sha256": self.corpus_sha256, "max_merges": self.max_merges},
            "merge_count": len(self.merges), "vocab_size": _FIRST_MERGE + len(self.merges),
            "special_ids": dict(_SPECIAL_IDS),
        }


def train(documents, *, max_merges: int) -> ByteBPE:
    """Fit frequent pairs, breaking ties by ascending pair ID."""
    _merge_limit(max_merges)
    rows, _ = _document_bytes(documents)
    merges = []
    for merged in range(_FIRST_MERGE, _FIRST_MERGE + max_merges):
        counts = Counter(pair for row in rows for pair in zip(row, row[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda item: (-counts[item], item))
        if counts[pair] < 2:
            break
        merges.append(pair)
        rows = [_replace_pair(row, pair, merged) for row in rows]
    return ByteBPE(tuple(merges), _digest(_canonical(documents)), max_merges)


def _read_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("expected bounded UTF-8 JSON") from exc


def load_artifact(raw: bytes, *, expected_sha256: str) -> ByteBPE:
    """Load an independently pinned, canonical v1 artifact."""
    _require_digest(expected_sha256)
    if type(raw) is not bytes or len(raw) > _MAX_BYTES:
        raise ValueError("expected at most 16,384 raw artifact bytes")
    if _digest(raw) != expected_sha256:
        raise ValueError("tokenizer artifact hash mismatch")
    data = _read_json(raw)
    if type(data) is not dict or set(data) != {"schema", "merges", "training"} or data["schema"] != _SCHEMA:
        raise ValueError("expected a byte-bpe/v1 artifact")
    training, merges = data["training"], data["merges"]
    if type(training) is not dict or set(training) != {"corpus_sha256", "max_merges"}:
        raise ValueError("invalid artifact training identity")
    if type(merges) is not list or any(type(pair) is not list for pair in merges):
        raise ValueError("invalid artifact merge table")
    model = ByteBPE(tuple(tuple(pair) for pair in merges), **training)
    if model.artifact_bytes() != raw:
        raise ValueError("artifact serialization must be canonical")
    return model


def compare(baseline: ByteBPE, candidate: ByteBPE, slices: dict) -> dict:
    """Measure both artifacts on each identical ordered slice."""
    if type(slices) is not dict or not 1 <= len(slices) <= _MAX_SLICES:
        raise ValueError("comparison needs 1 to 16 named slices")
    report = {}
    for name, documents in slices.items():
        if type(name) is not str or not name.strip() or len(_text_bytes(name)) > 128:
            raise ValueError("slice names must contain 1 to 128 UTF-8 bytes")
        _, size = _document_bytes(documents, allow_empty=True)
        points = sum(map(len, documents))
        entry = {"documents": len(documents), "utf8_bytes": size, "code_points": points,
                 "corpus_sha256": _digest(_canonical(documents))}
        for label, model in (("baseline", baseline), ("candidate", candidate)):
            tokens = sum(len(model.encode(text)) for text in documents)
            entry[label] = {"tokens": tokens, "bytes_per_token": size / tokens if tokens else None,
                            "code_points_per_token": points / tokens if tokens else None}
        report[name] = entry
    return {"schema": "byte-bpe-comparison/v1", "baseline_sha256": _digest(baseline.artifact_bytes()),
            "candidate_sha256": _digest(candidate.artifact_bytes()), "slices": report}
