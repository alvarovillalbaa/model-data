"""T1 strict incremental decoding over actual byte-BPE artifacts."""

import unittest

from model_tokenizers import train
from model_tokenizers.incremental import IncrementalText


class IncrementalTextTests(unittest.TestCase):
    def test_split_characters_and_empty_deltas(self):
        tokenizer = train(["fixture"], max_merges=0)
        decoder = IncrementalText(tokenizer)
        text = "Añ🙂"
        tokens = tokenizer.encode(text)
        deltas = [decoder.feed(token) for token in tokens]
        self.assertEqual(deltas, ["A", "", "ñ", "", "", "", "🙂"])
        self.assertEqual("".join(deltas) + decoder.finish(), tokenizer.decode(tokens))
        for operation in (decoder.finish, lambda: decoder.feed(65)):
            with self.assertRaisesRegex(ValueError, "closed"):
                operation()

    def test_merged_symbols_can_straddle_unicode_boundaries(self):
        # The first merge joins the continuation byte of é to the following A.
        tokenizer = train(["éAéA", "éA"], max_merges=3)
        for text in ("éA", "AéAé", "é", "abc", ""):
            with self.subTest(text=text):
                tokens = tokenizer.encode(text)
                decoder = IncrementalText(tokenizer)
                self.assertEqual("".join(decoder.feed(token) for token in tokens) + decoder.finish(),
                                 tokenizer.decode(tokens))

    def test_decode_errors_are_terminal_and_special_ids_are_not_text(self):
        tokenizer = train(["fixture"], max_merges=0)
        for invalid in (255, 259, 263, -1, True):
            with self.subTest(invalid=invalid):
                decoder = IncrementalText(tokenizer)
                with self.assertRaises(ValueError):
                    decoder.feed(invalid)
                with self.assertRaisesRegex(ValueError, "closed"):
                    decoder.finish()
        decoder = IncrementalText(tokenizer)
        self.assertEqual(decoder.feed(195), "")
        with self.assertRaises(UnicodeDecodeError):
            decoder.finish()

    def test_decoded_byte_limit_counts_buffered_prefix_bytes(self):
        decoder = IncrementalText(train(["fixture"], max_merges=0))
        for _ in range(16_383):
            self.assertEqual(decoder.feed(65), "A")
        self.assertEqual(decoder.feed(195), "")
        with self.assertRaisesRegex(ValueError, "16,384"):
            decoder.feed(169)
