import unittest

from model_tokenizers.continuation import allowed_answer_ids
from model_tokenizers.utf16 import UTF16Tokenizer


class Continuation(unittest.TestCase):
    def test_budget_boundaries(self):
        for left in (1, 2):
            valid = allowed_answer_ids((), remaining=left)
            for i in range(65536):
                expected = (i == 3 or 8 <= i < 0xD800 or i >= 0xE000
                            or (left > 1 and (i == 7 or 0xD800 <= i < 0xDC00)))
                self.assertEqual(i in valid, expected, i)

    def test_complete_characters_and_control_literals(self):
        values = UTF16Tokenizer.encode("\x03\x07🌿a")
        for i, token in enumerate(values):
            self.assertIn(token, allowed_answer_ids(values[:i], remaining=len(values) - i))
        self.assertEqual(list(allowed_answer_ids([7], remaining=1)), list(range(8, 16)))
        self.assertEqual(list(allowed_answer_ids([0xDBFF], remaining=1)), list(range(0xDC00, 0xE000)))

    def test_invalid_prefix(self):
        for prefix in ([True], [3], [7, 7], [0xD800, 65], [0xD800, 7], [0xDC00]):
            with self.assertRaises(ValueError):
                allowed_answer_ids(prefix, remaining=1)
        for remaining in (True, 0, 2049):
            with self.assertRaises(ValueError):
                allowed_answer_ids([], remaining=remaining)
