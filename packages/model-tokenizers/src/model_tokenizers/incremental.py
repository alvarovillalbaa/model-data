"""Decode a ByteBPE token sequence incrementally with strict UTF-8 semantics."""

from codecs import getincrementaldecoder

from .byte_bpe import ByteBPE, _MAX_BYTES, _expansions


class IncrementalText:
    """One bounded decode session over the ordinary tokens of a pinned tokenizer."""

    def __init__(self, tokenizer):
        if type(tokenizer) is not ByteBPE:
            raise ValueError("expected a ByteBPE tokenizer")
        self._expansions = _expansions(tokenizer.merges)
        self._decoder = getincrementaldecoder("utf-8")("strict")
        self._size = 0
        self._closed = False

    def feed(self, token):
        """Return the newly completed characters, or an empty string for a prefix."""
        if self._closed:
            raise ValueError("text decoder is closed")
        try:
            if type(token) is not int or token not in self._expansions:
                raise ValueError("expected a byte or merge token ID")
            piece = self._expansions[token]
            self._size += len(piece)
            if self._size > _MAX_BYTES:
                raise ValueError("decoded text exceeds 16,384 UTF-8 bytes")
            return self._decoder.decode(piece)
        except ValueError:
            self._closed = True
            raise

    def finish(self):
        """Close the decoder. An unfinished UTF-8 character is an error."""
        if self._closed:
            raise ValueError("text decoder is closed")
        self._closed = True
        return self._decoder.decode(b"", final=True)
