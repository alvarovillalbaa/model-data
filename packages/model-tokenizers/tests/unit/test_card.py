"""T2. Reproduce the exact vocabulary before issuing a card."""

import unittest
from model_tokenizers import train
from model_tokenizers.card import release_card


class CardTests(unittest.TestCase):
    def setUp(self):
        self.documents = ["ababab", "banana"]
        self.encoder = train(self.documents, max_merges=2)
        self.args = dict(expected_sha256=self.encoder.inspect()["artifact_sha256"], documents=self.documents,
                         corpus_manifest_sha256="a"*64, source_rights=["authored"], code_revision="fixture/v1",
                         limitations="Synthetic example only")

    def test_metadata_and_identity(self):
        result = release_card(self.encoder.artifact_bytes(), **self.args)
        self.assertEqual(result["card"]["inspection"], self.encoder.inspect())
        second = release_card(self.encoder.artifact_bytes(), **{**self.args, "code_revision": "fixture/v2"})
        self.assertNotEqual(second["card_sha256"], result["card_sha256"])

    def test_unreproducible_or_incomplete_declaration(self):
        for change in ({"source_rights": []}, {"code_revision": ""}, {"documents": self.documents[::-1]},
                       {"corpus_manifest_sha256": None}, {"expected_sha256": "b"*64}):
            with self.assertRaises(ValueError):
                release_card(self.encoder.artifact_bytes(), **{**self.args, **change})
