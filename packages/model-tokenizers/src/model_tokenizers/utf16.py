"""A fixed 65,536-entry vocabulary for reproducible from-scratch reference runs."""

from hashlib import sha256
import struct

from .byte_bpe import _canonical


_SCHEMA = "utf16-escaped/v1"
_SPECIAL = dict(zip(("system", "user", "assistant", "end", "pad", "start", "bos"), range(7)))
_ESCAPE = 7


class UTF16Tokenizer:
    """Encode UTF-16 words without allowing ordinary text to emit control IDs."""

    @staticmethod
    def encode(text: str) -> tuple[int, ...]:
        if not isinstance(text, str):
            raise ValueError("expected text")
        ids = []
        for (word,) in struct.iter_unpack(">H", text.encode("utf-16-be")):
            if word <= _ESCAPE:
                ids.extend((_ESCAPE, 8 + word))
            else:
                ids.append(word)
        return tuple(ids)

    @staticmethod
    def decode(tokens: tuple[int, ...] | list[int]) -> str:
        if not isinstance(tokens, (tuple, list)):
            raise ValueError("expected an array of token IDs")
        words = bytearray()
        escaped = False
        for token in tokens:
            if type(token) is not int or not _ESCAPE <= token < 65536:
                raise ValueError("invalid or special token ID")
            if escaped:
                if not 8 <= token <= 15:
                    raise ValueError("invalid escape payload")
                token -= 8
                escaped = False
            elif token == _ESCAPE:
                escaped = True
                continue
            words.extend(struct.pack(">H", token))
        if escaped:
            raise ValueError("incomplete escape")
        return words.decode("utf-16-be")

    @staticmethod
    def vocabulary_bytes() -> bytes:
        return _canonical({"schema": "token-vocabulary/v1", "special_ids": _SPECIAL, "vocab_size": 65536})

    def artifact_bytes(self) -> bytes:
        return _canonical({"schema": _SCHEMA, "encoding": "utf-16-be", "normalization": "identity",
                           "vocab_size": 65536, "special_ids": _SPECIAL, "escape_id": _ESCAPE,
                           "literal_offset": 8, "training": None, "license": "MIT"})

    def inspect(self) -> dict:
        pin = sha256(self.artifact_bytes()).hexdigest()
        return {"schema": "utf16-escaped-inspection/v1", "backend": _SCHEMA,
                "revision": f"{_SCHEMA}@sha256:{pin}", "artifact_sha256": pin,
                "vocabulary_sha256": sha256(self.vocabulary_bytes()).hexdigest(),
                "vocab_size": 65536, "special_ids": dict(_SPECIAL),
                "normalization": "identity", "training": None, "license": "MIT"}


def load_artifact(raw: bytes, *, expected_sha256: str) -> UTF16Tokenizer:
    """Only accept the canonical artifact for this exact fixed mapping."""
    tokenizer = UTF16Tokenizer()
    if type(raw) is not bytes or raw != tokenizer.artifact_bytes() or sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("unexpected fixed tokenizer artifact or SHA-256")
    return tokenizer
