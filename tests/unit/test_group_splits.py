"""T1 exact equivalence, source graph, split quotas, and lineage."""

from copy import deepcopy
from hashlib import sha256
import itertools
import unittest

from model_data.splits import prepare_split


def row(key, text, group=None):
    return {"record_id": key, "text": text, "group_id": group,
            "source_uri": "fixture:" + key, "source_revision": "v1", "license": "MIT"}


def policy(mode="normalized_exact", seed=2, counts=None):
    return {"seed": seed, "equivalence": mode, "group_counts": counts or {"train": 1, "validation": 1, "test": 1}}


class SplitPreparationTests(unittest.TestCase):
    def setUp(self):
        self.catalogue = [row("a", " Alpha ", "origin-a"), row("bridge", "ALPHA", "origin-b"),
                          row("b", "beta", "origin-b"), row("c", "gamma"), row("d", "delta")]

    def test_bridge_group_is_built_before_a_duplicate_is_dropped(self):
        manifest = prepare_split(self.catalogue, policy=policy())
        lineage = {item["record_id"]: item for item in manifest["lineage"]}
        self.assertEqual(len(manifest["groups"]), 3)
        linked = next(group for group in manifest["groups"] if "bridge" in group["record_ids"])
        self.assertEqual(linked["record_ids"], ["a", "b", "bridge"])
        self.assertEqual(linked["retained_ids"], ["a", "b"])
        self.assertEqual({lineage[key]["split"] for key in linked["record_ids"]}, {linked["split"]})
        self.assertEqual(lineage["bridge"]["representative_id"], "a")
        self.assertNotEqual(lineage["bridge"]["text_sha256"], lineage["a"]["text_sha256"])
        self.assertEqual(lineage["bridge"]["comparison_sha256"], lineage["a"]["comparison_sha256"])
        self.assertEqual(lineage["a"]["text_sha256"], sha256(b" Alpha ").hexdigest())
        self.assertEqual(lineage["bridge"]["source_uri"], "fixture:bridge")
        self.assertEqual(lineage["bridge"]["license"], "MIT")
        rows = manifest["splits"][linked["split"]]["records"]
        self.assertIn({"record_id": "a", "text": " Alpha "}, rows)
        self.assertEqual((manifest["input_records"], manifest["retained_records"]), (5, 4))

    def test_all_permutations_reproduce_semantic_manifest(self):
        original = deepcopy(self.catalogue)
        expected = prepare_split(original, policy=policy())
        for ordering in itertools.permutations(self.catalogue):
            self.assertEqual(prepare_split(ordering, policy=policy()), expected)
        self.assertEqual(self.catalogue, original)

    def test_exact_and_normalized_equivalence_are_distinct_and_never_rewrite_text(self):
        exact = prepare_split(self.catalogue, policy=policy("exact_bytes", counts={"train": 2, "validation": 1, "test": 1}))
        self.assertEqual(exact["retained_records"], 5)
        self.assertEqual(len(exact["groups"]), 4)
        self.assertIsNone(exact["policy"]["unicode_version"])
        unicode_not_rewritten = [row("a", "é"), row("b", "e\u0301")]
        distinct = prepare_split(unicode_not_rewritten, policy=policy(counts={"train": 1, "validation": 0, "test": 1}))
        self.assertEqual(distinct["retained_records"], 2)

    def test_origin_labels_connect_distinct_text_without_deduplicating_it(self):
        records = [row("a", "one", "shared"), row("b", "two", "shared"), row("c", "three")]
        result = prepare_split(records, policy=policy(counts={"train": 1, "validation": 0, "test": 1}))
        self.assertEqual(result["retained_records"], 3)
        pair = next(group for group in result["groups"] if len(group["record_ids"]) == 2)
        self.assertEqual(pair["record_ids"], pair["retained_ids"])
        self.assertEqual(result["splits"]["validation"]["records"], [])

    def test_source_metadata_and_seed_are_bound_separately_from_text(self):
        before = prepare_split(self.catalogue, policy=policy())
        self.catalogue[1]["source_revision"] = "v2"
        after = prepare_split(self.catalogue, policy=policy())
        self.assertNotEqual(before["catalogue_sha256"], after["catalogue_sha256"])
        self.assertEqual(before["groups"], after["groups"])
        self.assertEqual(before["splits"], after["splits"])
        self.assertGreater(len({prepare_split(self.catalogue, policy=policy(seed=seed))["splits"]["train"]["sha256"]
                                for seed in range(8)}), 1)

    def test_reject_incomplete_quota_and_malformed_catalogue_fields(self):
        invalid = [
            (self.catalogue, policy(counts={"train": 1, "validation": 0, "test": 1}), "exactly"),
            (self.catalogue, policy(counts={"train": 0, "validation": 0, "test": 3}), "each require"),
            (self.catalogue, policy(seed=True), "seed"),
            ([*self.catalogue, self.catalogue[0]], policy(), "unique"),
            ([dict(self.catalogue[0], group_id=True), *self.catalogue[1:]], policy(), "group ID"),
            ([dict(self.catalogue[0], source_uri="fixture:\n"), *self.catalogue[1:]], policy(), "control"),
            ([dict(self.catalogue[0], text="x" * 4097), *self.catalogue[1:]], policy(), "byte limit"),
            ([dict(self.catalogue[0], text="\ud800"), *self.catalogue[1:]], policy(), "UTF-8"),
            ([dict(self.catalogue[0], labels=[]), *self.catalogue[1:]], policy(), "record fields"),
        ]
        for records, configuration, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                prepare_split(records, policy=configuration)

    def test_lexical_chain_connects_all_members_at_the_inclusive_rational_boundary(self):
        records = [row("a", "ALPHA bravo charlie delta echo"), row("b", "alpha bravo charlie delta foxtrot"),
                   row("c", "alpha bravo charlie foxtrot golf", "origin-c"),
                   row("d", "elsewhere unsimilar", "origin-c"), row("e", "independent")]
        counts = {"train": 1, "validation": 0, "test": 1}
        configuration = {**policy("exact_bytes", counts=counts),
                         "lexical_link": {"method": "token_jaccard", "numerator": 2, "denominator": 3}}
        report = prepare_split(records, policy=configuration)
        self.assertEqual(report["schema"], "model-data.group-split-manifest/v2")
        self.assertEqual(report["retained_records"], 5)
        linked = next(group for group in report["groups"] if "a" in group["record_ids"])
        self.assertEqual(linked["record_ids"], ["a", "b", "c", "d"])
        self.assertEqual(linked["record_ids"], linked["retained_ids"])
        self.assertEqual(report["lexical_links"], {"pairs_compared": 10, "token_work": 72, "edges": [
            {"left_id": "a", "right_id": "b", "intersection": 4, "union": 6},
            {"left_id": "b", "right_id": "c", "intersection": 4, "union": 6},
        ]})
        self.assertIsNone(report["policy"]["unicode_version"])
        self.assertRegex(report["policy"]["lexical_link"]["unicode_version"], r"^\d+\.\d+\.\d+$")
        for ordering in itertools.permutations(records):
            self.assertEqual(prepare_split(ordering, policy=configuration), report)

        configuration["lexical_link"] = {**configuration["lexical_link"], "numerator": 667, "denominator": 1000}
        with self.assertRaisesRegex(ValueError, "4 found"):
            prepare_split(records, policy=configuration)
        counts.update(train=2, test=2)
        stricter = prepare_split(records, policy=configuration)
        self.assertEqual(stricter["lexical_links"]["edges"], [])
        self.assertNotEqual(report["policy_sha256"], stricter["policy_sha256"])

    def test_token_set_score_one_preserves_distinct_exact_text(self):
        records = [row("a", "red red blue"), row("b", "blue red"), row("c", "green")]
        configuration = {**policy(counts={"train": 1, "validation": 0, "test": 1}),
                         "lexical_link": {"method": "token_jaccard", "numerator": 1, "denominator": 1}}
        report = prepare_split(records, policy=configuration)
        self.assertEqual(report["lexical_links"]["edges"], [
            {"left_id": "a", "right_id": "b", "intersection": 2, "union": 2}])
        self.assertEqual(report["retained_records"], 3)
        self.assertEqual([row["representative_id"] for row in report["lineage"]], ["a", "b", "c"])

    def test_lexical_policy_validation_and_work_bounds(self):
        base = {"method": "token_jaccard", "numerator": 2, "denominator": 3}
        for change, error in (({"method": "normalized_exact"}, "require token_jaccard"),
                              ({"numerator": True}, "native integers"), ({"denominator": 1}, "positive fraction"),
                              ({"denominator": 1001}, "positive fraction"), ({"extra": 1}, "fields")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                prepare_split(self.catalogue, policy={**policy(), "lexical_link": {**base, **change}})
        with self.assertRaisesRegex(ValueError, "whitespace-token limit"):
            prepare_split([row("a", "x " * 257), row("b", "other")], policy={**policy(), "lexical_link": base})
        text = " ".join(f"t{i}" for i in range(256))
        records = [row(f"r{i}", text) for i in range(128)]
        with self.assertRaisesRegex(ValueError, "token-work budget"):
            prepare_split(records, policy={**policy(), "lexical_link": base})
