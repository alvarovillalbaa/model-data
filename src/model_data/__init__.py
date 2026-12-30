"""Bounded, independently usable pretokenized loss-mask and packing checks."""

from .contracts import (
    AuditReport, ChatExample, ChatMessage, ExampleSummary, IGNORE_TARGET,
    PackedBlock, PackedLayout, PackingPolicy, TokenOrigin, TokenVocabulary,
    TokenizerArtifact, load_tokenizer_artifact,
)
from .packing import pack_examples
from .audit import audit_layout

__version__ = "0.1.0"

__all__ = [
    "AuditReport", "ChatExample", "ChatMessage", "ExampleSummary", "IGNORE_TARGET",
    "PackedBlock", "PackedLayout", "PackingPolicy", "TokenOrigin", "TokenVocabulary",
    "TokenizerArtifact", "load_tokenizer_artifact", "pack_examples", "audit_layout",
]
