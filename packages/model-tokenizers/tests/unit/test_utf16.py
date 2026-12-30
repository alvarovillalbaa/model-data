"""Known-answer and lossless 65,536-entry vocabulary checks."""

from hashlib import sha256
import json
import unittest

from model_tokenizers.utf16 import UTF16Tokenizer, load_artifact


class FixedTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.encoder = UTF16Tokenizer()

    def test_explicit_code_units_including_literal_controls(self):
        self.assertEqual(self.encoder.encode("A😀\0\u0007\u0008"), (65, 0xD83D, 0xDE00, 7, 8, 7, 15, 8))
        self.assertNotEqual(self.encoder.encode("á"), self.encoder.encode("a\u0301"))
        self.assertEqual(self.encoder.decode([7, 11, 7, 12]), "\x03\x04")

    def test_all_unicode_scalars_and_no_reachable_control_tokens(self):
        reached = set()
        for base in range(0, 0x110000, 4096):
            text = "".join(chr(n) for n in range(base, base + 4096) if not 0xD800 <= n <= 0xDFFF)
            tokens = self.encoder.encode(text)
            reached.update(tokens)
            self.assertEqual(self.encoder.decode(tokens), text)
        self.assertEqual(reached, set(range(7, 65536)))

    def test_reject_controls_out_of_range_broken_escape_and_surrogates(self):
        for tokens in ([0], [3], [4], [-1], [65536], [7, 7], [7, 16], [7], [True], [0xD800], [0xDC00]):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                self.encoder.decode(tokens)
        with self.assertRaises(ValueError):
            self.encoder.encode("\ud800")

    def test_reject_rehashed_noncanonical_artifact_or_untrusted_pin(self):
        raw = self.encoder.artifact_bytes()
        pin = sha256(raw).hexdigest()
        self.assertEqual(pin, "dc9fbd3ab49ca83dd28d3d1ae1adf57239c58c61d840e64a77e4f989c3338bb6")
        other = load_artifact(raw, expected_sha256=pin)
        self.assertEqual(other.inspect(), self.encoder.inspect())
        self.assertEqual(json.loads(other.vocabulary_bytes())["special_ids"], self.encoder.inspect()["special_ids"])
        self.assertEqual(self.encoder.inspect()["vocabulary_sha256"], sha256(other.vocabulary_bytes()).hexdigest())
        with self.assertRaises(ValueError):
            load_artifact(raw, expected_sha256="0" * 64)
        with self.assertRaises(ValueError):
            load_artifact(raw + b" ", expected_sha256=sha256(raw + b" ").hexdigest())
