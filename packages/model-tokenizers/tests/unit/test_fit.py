"""T1 deterministic tokenizer recipe checks against bounded authored corpus inputs."""

from dataclasses import replace
from hashlib import sha256
import unittest

from model_tokenizers import load_artifact, train
from model_tokenizers.fit import verify_fit


class FitTests(unittest.TestCase):
    def test_loaded_tokenizer_reproduces_with_utf8_and_ordered_corpus(self):
        corpus = ("éé", "abababab", "abababab")
        raw = train(corpus, max_merges=2).artifact_bytes()
        tokenizer = load_artifact(raw, expected_sha256=sha256(raw).hexdigest())
        self.assertEqual(tokenizer.merges, ((97, 98), (263, 263)))
        verify_fit(tokenizer, corpus, max_merges=2)
        verify_fit(tokenizer, list(corpus), max_merges=2)
        self.assertEqual(tokenizer.artifact_bytes(), raw)
        for changed in (corpus[::-1], ("e\u0301e\u0301", *corpus[1:])):
            with self.subTest(corpus=changed), self.assertRaisesRegex(ValueError, "tokenizer lineage"):
                verify_fit(tokenizer, changed, max_merges=2)

    def test_budget_is_bound_even_if_every_candidate_learns_zero_merges(self):
        corpus = ["x"]
        tokenizer = train(corpus, max_merges=2)
        self.assertEqual(tokenizer.merges, ())
        verify_fit(tokenizer, corpus, max_merges=2)
        with self.assertRaisesRegex(ValueError, "tokenizer lineage"):
            verify_fit(tokenizer, corpus, max_merges=1)
        with self.assertRaisesRegex(ValueError, "max_merges"):
            verify_fit(tokenizer, corpus, max_merges=True)

    def test_valid_alternate_or_missing_merges_fail_reproduction(self):
        corpus = ["abababab"]
        tokenizer = train(corpus, max_merges=2)
        for merges in (((120, 121), (263, 263)), tokenizer.merges[:1], ()):
            raw = replace(tokenizer, merges=merges).artifact_bytes()
            alternate = load_artifact(raw, expected_sha256=sha256(raw).hexdigest())
            with self.subTest(merges=merges), self.assertRaisesRegex(ValueError, "deterministic fit"):
                verify_fit(alternate, corpus, max_merges=2)
