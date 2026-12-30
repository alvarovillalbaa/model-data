"""Immutable inputs and outputs for a bounded pretokenized packing contract."""

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
import re


ROLES = ("system", "user", "assistant")
IGNORE_TARGET = -100
MAX_BLOCK_SIZE = 128
MAX_EXAMPLES = 128
MAX_JSON_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class ChatMessage:
    role: str
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class ChatExample:
    example_id: str
    messages: tuple[ChatMessage, ...]


@dataclass(frozen=True)
class TokenVocabulary:
    vocab_size: int
    system_id: int
    user_id: int
    assistant_id: int
    end_id: int
    pad_id: int
    start_id: int | None = None
    bos_id: int | None = None


@dataclass(frozen=True)
class PackingPolicy:
    block_size: int = 16
    max_example_tokens: int = 16
    template: str = "role"
    include_bos: bool = False
    supervision: str = "assistant_content"
    supervise_message_end: bool = False
    padding_side: str = "right"


@dataclass(frozen=True)
class TokenizerArtifact:
    raw_bytes: bytes = field(repr=False)
    sha256: str
    revision: str
    vocabulary: TokenVocabulary

    def to_dict(self):
        return {"sha256": self.sha256, "revision": self.revision}


@dataclass(frozen=True)
class TokenOrigin:
    example_id: str | None
    local_position: int | None
    kind: str
    role: str | None


@dataclass(frozen=True)
class PackedBlock:
    token_ids: tuple[int, ...]
    origins: tuple[TokenOrigin, ...]
    position_ids: tuple[int, ...]
    targets: tuple[int, ...]
    attention_mask: tuple[tuple[bool, ...], ...]

    @property
    def loss_mask(self):
        return tuple(target != IGNORE_TARGET for target in self.targets)

    def to_dict(self):
        return {"token_ids": list(self.token_ids), "origins": [asdict(origin) for origin in self.origins],
                "position_ids": list(self.position_ids), "targets": list(self.targets),
                "attention_mask": [list(row) for row in self.attention_mask]}


@dataclass(frozen=True)
class ExampleSummary:
    example_id: str
    original_length: int
    retained_length: int
    truncated: bool
    dropped_tokens: int


@dataclass(frozen=True)
class PackedLayout:
    vocabulary: TokenVocabulary
    policy: PackingPolicy
    tokenizer: TokenizerArtifact | None
    examples: tuple[ExampleSummary, ...]
    blocks: tuple[PackedBlock, ...]

    def to_dict(self):
        return {"schema": "packed-chat/v1", "vocabulary": asdict(self.vocabulary), "policy": asdict(self.policy),
                "tokenizer": self.tokenizer.to_dict() if self.tokenizer is not None else None,
                "examples": [asdict(example) for example in self.examples],
                "blocks": [block.to_dict() for block in self.blocks]}


@dataclass(frozen=True)
class AuditReport:
    passed: bool
    violations: tuple[str, ...]
    checked_blocks: int
    checked_tokens: int

    def to_dict(self):
        return {"schema": "packing-audit/v1", "passed": self.passed, "violations": list(self.violations),
                "checked_blocks": self.checked_blocks, "checked_tokens": self.checked_tokens}


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonempty UTF-8 string")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be valid UTF-8") from exc
    if len(encoded) > 256:
        raise ValueError(f"{name} exceeds 256 UTF-8 bytes")


def validate_vocabulary(vocabulary):
    if type(vocabulary) is not TokenVocabulary:
        raise ValueError("provide an explicit TokenVocabulary")
    _integer(vocabulary.vocab_size, "vocab_size", 1, 65536)
    controls = [vocabulary.system_id, vocabulary.user_id, vocabulary.assistant_id, vocabulary.end_id]
    for value in (vocabulary.start_id, vocabulary.bos_id):
        if value is not None:
            controls.append(value)
    for value in controls + [vocabulary.pad_id]:
        _integer(value, "special token ID", 0, vocabulary.vocab_size - 1)
    if len(controls) != len(set(controls)):
        raise ValueError("role/start/end/BOS token IDs must be distinct")
    if vocabulary.pad_id in controls and vocabulary.pad_id != vocabulary.end_id:
        raise ValueError("padding may alias only the message-end special ID")


def read_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    def invalid_constant(_value):
        raise ValueError("nonfinite JSON constant")

    def finite_float(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError("nonfinite JSON number")
        return parsed

    if type(text) is not str:
        raise ValueError("JSON transport must be a UTF-8 string")
    try:
        if len(text.encode("utf-8")) > MAX_JSON_BYTES:
            raise ValueError("JSON transport exceeds 16 MiB")
        return json.loads(text, object_pairs_hook=unique, parse_constant=invalid_constant, parse_float=finite_float)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("invalid UTF-8 or excessively nested JSON") from exc


def load_tokenizer_artifact(raw: bytes, *, expected_sha256: str, revision: str) -> TokenizerArtifact:
    """Read a pinned vocabulary metadata artifact; never fit or invoke a tokenizer."""
    if type(raw) is not bytes or len(raw) > 65536:
        raise ValueError("artifact must be raw bytes of at most 65536 bytes")
    if type(expected_sha256) is not str or re.fullmatch("[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("tokenizer artifact hash mismatch")
    _text(revision, "artifact revision")
    try:
        data = read_json(raw.decode("utf-8"))
    except UnicodeError as exc:
        raise ValueError("artifact must contain UTF-8 JSON") from exc
    if type(data) is not dict or set(data) != {"schema", "vocab_size", "special_ids"} or data["schema"] != "token-vocabulary/v1":
        raise ValueError("expected token-vocabulary/v1 metadata")
    ids = data["special_ids"]
    if type(ids) is not dict or set(ids) != {"system", "user", "assistant", "end", "pad", "start", "bos"}:
        raise ValueError("artifact special ID fields must match the declared schema")
    vocabulary = TokenVocabulary(data["vocab_size"], ids["system"], ids["user"], ids["assistant"], ids["end"], ids["pad"], ids["start"], ids["bos"])
    validate_vocabulary(vocabulary)
    return TokenizerArtifact(raw, expected_sha256, revision, vocabulary)


def validate_inputs(examples, vocabulary, policy, artifact):
    validate_vocabulary(vocabulary)
    if type(policy) is not PackingPolicy:
        raise ValueError("provide a PackingPolicy")
    _integer(policy.block_size, "block_size", 1, MAX_BLOCK_SIZE)
    _integer(policy.max_example_tokens, "max_example_tokens", 1, policy.block_size)
    if (type(policy.template) is not str or type(policy.supervision) is not str or type(policy.padding_side) is not str
            or policy.template not in ("role", "delimited") or policy.supervision not in ("assistant_content", "all_content")
            or policy.padding_side not in ("left", "right")):
        raise ValueError("unknown packing/template/supervision policy")
    if type(policy.include_bos) is not bool or type(policy.supervise_message_end) is not bool:
        raise ValueError("BOS/end supervision flags must be bool")
    if policy.include_bos and vocabulary.bos_id is None:
        raise ValueError("BOS requested without a declared BOS ID")
    if policy.template == "delimited" and vocabulary.start_id is None:
        raise ValueError("delimited template requires a start ID")
    if artifact is not None:
        if type(artifact) is not TokenizerArtifact:
            raise ValueError("artifact must come from load_tokenizer_artifact")
        loaded = load_tokenizer_artifact(artifact.raw_bytes, expected_sha256=artifact.sha256, revision=artifact.revision)
        if loaded.vocabulary != artifact.vocabulary or artifact.vocabulary != vocabulary:
            raise ValueError("artifact/vocabulary declarations disagree")
    if type(examples) not in (tuple, list) or not 1 <= len(examples) <= MAX_EXAMPLES:
        raise ValueError("provide 1..128 examples")
    result, seen, content_count = tuple(examples), set(), 0
    for example in result:
        if type(example) is not ChatExample:
            raise ValueError("example must be ChatExample")
        _text(example.example_id, "example_id")
        if example.example_id in seen:
            raise ValueError("example IDs must be unique")
        seen.add(example.example_id)
        if type(example.messages) is not tuple or not 1 <= len(example.messages) <= 64:
            raise ValueError("each example needs an immutable tuple of 1..64 messages")
        for message in example.messages:
            if type(message) is not ChatMessage or type(message.role) is not str or message.role not in ROLES:
                raise ValueError("message role must be system, user or assistant")
            if type(message.tokens) is not tuple or len(message.tokens) > 256:
                raise ValueError("message content needs an immutable tuple of at most 256 token IDs")
            for token in message.tokens:
                _integer(token, "content token ID", 0, vocabulary.vocab_size - 1)
            content_count += len(message.tokens)
    if content_count > 16384:
        raise ValueError("batch content exceeds 16384 tokens")
    return result
