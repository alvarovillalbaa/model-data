"""Valid answer continuations for utf16-escaped/v1, with room to finish an open scalar."""
from functools import lru_cache

from .utf16 import UTF16Tokenizer


@lru_cache(maxsize=2)
def _ordinary(can_start_pair):
    end = UTF16Tokenizer().inspect()["special_ids"]["end"]
    return frozenset((end, *range(7 if can_start_pair else 8, 0xDC00 if can_start_pair else 0xD800),
                      *range(0xE000, 65536)))


def allowed_answer_ids(generated, *, remaining):
    """Supply generated answer IDs only. The caller must stop on the end marker."""
    if (type(generated) not in (tuple, list) or type(remaining) is not int
            or not 1 <= remaining <= 2048 - len(generated)):
        raise ValueError("expected answer prefix and positive remaining context")
    if generated and type(generated[-1]) is int:
        tail = generated[-1]
        if tail == 7 or 0xD800 <= tail < 0xDC00:
            UTF16Tokenizer.decode(generated[:-1])
            return range(8, 16) if tail == 7 else range(0xDC00, 0xE000)
    UTF16Tokenizer.decode(generated)
    return _ordinary(remaining >= 2)
