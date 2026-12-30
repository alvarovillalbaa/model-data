"""Shard capacity, provenance, and complete readback of a prepared split."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
import unittest

from model_data import load_tokenizer_artifact
from model_data.shards import SHARD_MANIFEST_SCHEMA, TokenShards, build_shards, open_indexed_shards, read_shards
from model_data.splits import decode_request, prepare_split


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


class TokenShardTests(unittest.TestCase):
    def setUp(self):
        catalogue = [{"record_id": name, "text": text, "group_id": group, "source_uri": f"fixture:{name}",
                      "source_revision": "v1", "license": "MIT"} for name, text, group in (
            ("a", "aaa", "fit"), ("b", "éé", "fit"), ("c", "cccc", "fit"), ("d", "d", "fit"),
            ("other", "other", "heldout"))]
        policy = {"equivalence": "exact_bytes", "seed": 0, "group_counts": {"train": 1, "validation": 0, "test": 1}}
        self.source = prepare_split(catalogue, policy=policy)
        self.split = next(split for split, piece in self.source["splits"].items() if len(piece["records"]) == 4)
        self.source_raw = encode(self.source)
        vocabulary = encode({"schema": "token-vocabulary/v1", "vocab_size": 263, "special_ids": {
            "pad": 0, "system": 1, "user": 2, "assistant": 3, "end": 4, "bos": 5, "start": 6}})
        self.vocab = load_tokenizer_artifact(vocabulary, expected_sha256=digest(vocabulary), revision="authored/v1")
        self.args = {"split_manifest": self.source_raw, "split_manifest_sha256": digest(self.source_raw),
                     "split": self.split, "tokenizer_sha256": "a" * 64, "vocabulary_artifact": self.vocab}

    def build(self, size=6, *, encoder=lambda text: [item + 7 for item in text.encode()], **overrides):
        return build_shards(**{**self.args, **overrides}, encode=encoder, max_tokens=size)

    def read(self, bundle, **overrides):
        return read_shards(bundle, **{**self.args, "expected_manifest_sha256": digest(bundle.manifest), **overrides})

    def open_index(self, bundle, read_shard, **overrides):
        return open_indexed_shards(bundle.manifest, read_shard=read_shard,
                                   **{**self.args, "expected_manifest_sha256": digest(bundle.manifest), **overrides})

    def test_uses_next_fit_and_preserves_unicode_documents_and_order(self):
        calls = []

        def encoder(text):
            calls.append(text)
            return [item + 7 for item in text.encode()]

        bundle = self.build(6, encoder=encoder)
        manifest = json.loads(bundle.manifest)
        self.assertEqual(calls, ["aaa", "éé", "cccc", "d"])
        self.assertEqual(manifest["schema"], SHARD_MANIFEST_SCHEMA)
        self.assertEqual(manifest["token_count"], 12)
        self.assertEqual([shard["tokens"] for shard in manifest["shards"]], [3, 4, 5])
        self.assertEqual([shard["records"] for shard in manifest["shards"]], [1, 1, 2])
        records = self.read(bundle)
        self.assertEqual(tuple(row.record_id for row in records), ("a", "b", "c", "d"))
        self.assertEqual(records[1].text_sha256, digest("éé".encode()))
        self.assertEqual(records[1].tokens, (202, 176, 202, 176))
        self.assertEqual(self.read(self.build(12)), records)
        self.assertEqual(self.build(6), bundle)
        self.assertEqual(len(self.build(12).shards), 1)

    def test_byte_bpe_revision_must_bind_the_full_digest_before_any_callbacks(self):
        full = self.args["tokenizer_sha256"]

        def binding(revision):
            return {"vocabulary_artifact": load_tokenizer_artifact(
                self.vocab.raw_bytes, expected_sha256=self.vocab.sha256, revision=revision,
            )}

        matching = binding("byte-bpe/v1@sha256:" + full)
        control = self.build(**matching)
        opaque = self.build()
        expected = self.read(opaque)
        self.assertEqual(control.shards, opaque.shards)
        self.assertEqual(self.read(control, **matching), expected)
        self.assertEqual(self.open_index(control, control.shards.__getitem__, **matching).read_many([3, 0]),
                         (expected[3], expected[0]))
        for claimed in ("b" * 64, "not-a-digest"):
            mismatch = binding("byte-bpe/v1@sha256:" + claimed)
            manifest = json.loads(control.manifest)
            manifest["tokenizer"]["revision"] = mismatch["vocabulary_artifact"].revision
            repinned = TokenShards(encode(manifest), control.shards)

            def unread(*_):
                self.fail("contradictory tokenizer identity reached a callback")

            for mode, action in (
                ("build", lambda: self.build(encoder=unread, **mismatch)),
                ("eager", lambda: self.read(repinned, encode=unread, **mismatch)),
                ("indexed", lambda: self.open_index(repinned, unread, encode=unread,
                                                    visit_record=unread, **mismatch)),
            ):
                with self.subTest(claimed=claimed, mode=mode), self.assertRaisesRegex(ValueError, "revision.*full"):
                    action()

    def catalogue_fixture(self, *, lexical=False):
        records = [
            {"record_id": "a", "text": "aaa", "group_id": "fit", "source_uri": "fixture:a",
             "source_revision": "v1", "license": "MIT"},
            {"record_id": "a-copy", "text": " AAA " if lexical else "aaa", "group_id": "fit",
             "source_uri": "fixture:alias", "source_revision": "v1", "license": "MIT"},
            {"record_id": "b", "text": "other", "group_id": "heldout", "source_uri": "fixture:b",
             "source_revision": "v1", "license": "MIT"},
        ]
        policy = {"equivalence": "normalized_exact" if lexical else "exact_bytes", "seed": 0,
                  "group_counts": {"train": 1, "validation": 0, "test": 1}}
        if lexical:
            policy["lexical_link"] = {"method": "token_jaccard", "numerator": 1, "denominator": 1}
        version = "v2" if lexical else "v1"
        request = encode({"schema": f"model-data.group-split-input/{version}", "records": records, "policy": policy})
        source = encode(decode_request(request))
        return request, {"split_manifest": source, "split_manifest_sha256": digest(source)}

    def test_pinned_request_reproduces_v1_and_v2_without_changing_shard_bytes(self):
        for lexical in (False, True):
            with self.subTest(lexical=lexical):
                request, bindings = self.catalogue_fixture(lexical=lexical)
                strict = {**bindings, "split_request": request, "split_request_sha256": digest(request)}
                control = self.build(**bindings)
                self.assertEqual(self.build(**strict), control)
                rows = self.read(control, **strict)
                self.assertEqual(rows, self.read(control, **bindings))
                index = self.open_index(control, control.shards.__getitem__, **strict)
                self.assertEqual(index.read_many(list(range(len(rows)))), rows)

    def test_pinned_request_requires_both_inputs_and_exact_raw_identity(self):
        request, bindings = self.catalogue_fixture()
        unread = lambda _: self.fail("invalid catalogue reached the encoder")
        for options, error in (
            ({"split_request": request}, "independently expected split request SHA-256"),
            ({"split_request_sha256": digest(request)}, "bounded UTF-8 bytes"),
            ({"split_request": request, "split_request_sha256": ""}, "independently expected split request SHA-256"),
            ({"split_request": request + b" ", "split_request_sha256": digest(request)}, "raw split input SHA-256"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, error):
                self.build(**bindings, **options, encoder=unread)

    def test_pinned_request_rejects_claims_outside_the_retained_inventory(self):
        request, bindings = self.catalogue_fixture()
        changes = (
            ("discarded alias provenance", lambda manifest: manifest["lineage"][1].update(license="Unknown")),
            ("discarded alias digest", lambda manifest: manifest["lineage"][1].update(record_sha256="0" * 64)),
            ("catalogue count", lambda manifest: manifest.update(input_records=2)),
            ("canonical catalogue digest", lambda manifest: manifest.update(catalogue_sha256="0" * 64)),
            ("request digest", lambda manifest: manifest.update(raw_input_sha256="0" * 64)),
            ("noncanonical numeric type", lambda manifest: manifest.update(retained_records=2.0)),
            ("unrecognized metadata", lambda manifest: manifest.update(note="extra field")),
        )
        unread = lambda *_: self.fail("invalid catalogue reached a consumer callback")
        for label, alter in changes:
            manifest = json.loads(bindings["split_manifest"])
            alter(manifest)
            raw = encode(manifest)
            changed = {"split_manifest": raw, "split_manifest_sha256": digest(raw)}
            structural = self.build(**changed)
            strict = {**changed, "split_request": request, "split_request_sha256": digest(request)}
            for entry, invoke in (
                ("build", lambda: self.build(**strict, encoder=unread)),
                ("read", lambda: self.read(structural, **strict, encode=unread)),
                ("index", lambda: self.open_index(structural, unread, **strict, visit_record=unread)),
            ):
                with self.subTest(alteration=label, entry=entry), self.assertRaisesRegex(
                        ValueError, "split manifest differs from the pinned catalogue request"):
                    invoke()

    def test_pinned_request_reproduces_the_recorded_unicode_version(self):
        request, bindings = self.catalogue_fixture(lexical=True)
        manifest = json.loads(bindings["split_manifest"])
        manifest["policy"]["unicode_version"] = "0.0.0"
        manifest["policy"]["lexical_link"]["unicode_version"] = "0.0.0"
        manifest["policy_sha256"] = digest(encode(manifest["policy"]))
        changed = encode(manifest)
        bindings = {"split_manifest": changed, "split_manifest_sha256": digest(changed)}
        self.assertTrue(self.build(**bindings).shards)
        with self.assertRaisesRegex(ValueError, "split manifest differs from the pinned catalogue request"):
            self.build(**bindings, split_request=request, split_request_sha256=digest(request))

    def test_empty_validation_and_exact_capacity_document(self):
        bundle = self.build(4, split="validation", encoder=lambda _: self.fail("unexpected encoder call"))
        self.assertEqual(bundle.shards, ())
        self.assertEqual(self.read(bundle, split="validation"), ())
        self.assertEqual([row["tokens"] for row in json.loads(self.build(4).manifest)["shards"]], [3, 4, 4, 1])

    def test_rejects_wrong_pins_incomplete_and_reordered_shards(self):
        bundle = self.build()
        for changed, overrides, error in (
                (bundle, {"expected_manifest_sha256": "0" * 64}, "shard manifest SHA-256"),
                (bundle, {"split_manifest_sha256": "0" * 64}, "split manifest SHA-256"),
                (bundle, {"tokenizer_sha256": "0" * 64}, "tokenizer identity"),
                (replace(bundle, shards=bundle.shards[:-1]), {}, "incomplete"),
                (replace(bundle, shards=bundle.shards[::-1]), {}, "token shard SHA-256"),
                (replace(bundle, shards=(bundle.shards[0] + b" ", *bundle.shards[1:])), {}, "token shard SHA-256")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.read(changed, **overrides)

    def test_rehashed_shards_cannot_change_record_order_or_rebind_layout(self):
        bundled = self.build()
        manifest = json.loads(bundled.manifest)
        first = json.loads(bundled.shards[0])
        first["records"][0]["record_id"] = "other"
        altered = encode(first)
        manifest["shards"][0].update(sha256=digest(altered), size_bytes=len(altered))
        with self.assertRaisesRegex(ValueError, "split order"):
            self.read(TokenShards(encode(manifest), (altered, *bundled.shards[1:])))
        manifest = json.loads(bundled.manifest)
        manifest["policy"]["max_tokens"] = 12
        with self.assertRaisesRegex(ValueError, "canonical layout"):
            self.read(TokenShards(encode(manifest), bundled.shards))

    def test_rejects_bad_encoder_output_and_inconsistent_source(self):
        for output in ([], [0], [True], [263], [7] * 7, iter((8,))):
            with self.subTest(output=output), self.assertRaises(ValueError):
                self.build(encoder=lambda _: output)
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            self.build(True)
        with self.assertRaisesRegex(ValueError, "vocabulary object"):
            self.build(vocabulary_artifact=replace(self.vocab, vocabulary=replace(self.vocab.vocabulary, vocab_size=266)))
        self.source["splits"][self.split]["records"][0]["text"] = "edited"
        changed = encode(self.source)
        with self.assertRaisesRegex(ValueError, "selected split records or SHA-256"):
            self.build(split_manifest=changed, split_manifest_sha256=digest(changed))

    def test_rehashed_split_with_duplicate_ids_fails_before_encoding_or_reads(self):
        bundle = self.build()
        heldout = "test" if self.split == "train" else "train"
        copied = self.source["splits"][self.split]["records"][0]
        outside = self.source["splits"][heldout]
        outside["records"].insert(0, copied)
        outside["sha256"] = digest(encode(outside["records"]))
        raw = encode(self.source)
        args = {"split_manifest": raw, "split_manifest_sha256": digest(raw)}

        with self.assertRaisesRegex(ValueError, "retained record ID occurs in multiple splits"):
            self.build(encoder=lambda _: self.fail("a leaking split must not reach the encoder"), **args)

        manifest = json.loads(bundle.manifest)
        manifest["split_manifest_sha256"] = args["split_manifest_sha256"]
        repinned = replace(bundle, manifest=encode(manifest))
        with self.assertRaisesRegex(ValueError, "retained record ID occurs in multiple splits"):
            self.open_index(repinned, lambda _: self.fail("a leaking split must not trigger shard reads"), **args)

    def test_declared_origin_cannot_cross_splits_when_ids_and_digests_are_unique(self):
        heldout = "test" if self.split == "train" else "train"
        inside, outside = (self.source["splits"][label] for label in (self.split, heldout))
        moved = inside["records"].pop(0)
        outside["records"].insert(0, moved)
        for part in (inside, outside):
            part["sha256"] = digest(encode(part["records"]))
        member = next(row for row in self.source["lineage"] if row["record_id"] == moved["record_id"])
        destination = next(row for row in self.source["lineage"] if row["record_id"] == "other")
        member.update(split=heldout, group_sha256=destination["group_sha256"])
        raw = encode(self.source)
        with self.assertRaisesRegex(ValueError, "declared origin crosses splits"):
            self.build(split_manifest=raw, split_manifest_sha256=digest(raw),
                       encoder=lambda _: self.fail("crossing origin must not trigger encoding"))

    def test_rehashed_retained_text_must_match_lineage(self):
        selected = self.source["splits"][self.split]
        selected["records"][0]["text"] = "substitute"
        selected["sha256"] = digest(encode(selected["records"]))
        raw = encode(self.source)
        with self.assertRaisesRegex(ValueError, "retained split rows differ from their declared lineage"):
            self.build(split_manifest=raw, split_manifest_sha256=digest(raw),
                       encoder=lambda _: self.fail("changed lineage must not trigger encoding"))

    def test_exact_policy_checks_the_retained_comparison_digest(self):
        self.source["lineage"][0]["comparison_sha256"] = "0" * 64
        raw = encode(self.source)
        with self.assertRaisesRegex(ValueError, "retained comparison digest"):
            self.build(split_manifest=raw, split_manifest_sha256=digest(raw))

    def test_dropped_alias_cannot_claim_an_inconsistent_text_identity(self):
        for equivalence, with_lexical in product(("exact_bytes", "normalized_exact"), (False, True)):
            catalogue = [{"record_id": key, "text": text, "group_id": group, "source_uri": f"fixture:{key}",
                          "source_revision": "v1", "license": "MIT"} for key, text, group in (
                ("alpha", "alpha", "fit"), ("beta", "beta", "fit"),
                ("copy-beta", "beta" if equivalence == "exact_bytes" else "  BETA  ", "fit"),
                ("other", "reserved", "heldout"),
            )]
            policy = {"equivalence": equivalence, "seed": 0,
                      "group_counts": {"train": 1, "validation": 0, "test": 1}}
            if with_lexical:
                policy["lexical_link"] = {"method": "token_jaccard", "numerator": 1, "denominator": 1}
            manifest = prepare_split(catalogue, policy=policy)
            lineage = {row["record_id"]: row for row in manifest["lineage"]}
            alias = lineage["copy-beta"]
            self.assertEqual((alias["split"], alias["representative_id"]), (lineage["alpha"]["split"], "beta"))
            original = encode(manifest)
            valid = {"split": alias["split"], "split_manifest": original, "split_manifest_sha256": digest(original)}
            bundle = self.build(**valid)
            self.assertEqual([row.record_id for row in self.read(bundle, **valid)], ["alpha", "beta"])

            alias["text_sha256"] = (digest(b"unrelated discarded text") if equivalence == "exact_bytes"
                                    else lineage["alpha"]["text_sha256"])
            changed = encode(manifest)
            invalid = {**valid, "split_manifest": changed, "split_manifest_sha256": digest(changed)}
            shard_manifest = json.loads(bundle.manifest)
            shard_manifest["split_manifest_sha256"] = invalid["split_manifest_sha256"]
            repinned = replace(bundle, manifest=encode(shard_manifest))
            error = "exact-byte lineage" if equivalence == "exact_bytes" else "conflicting comparison digests"
            for operation, run in (
                ("build", lambda: self.build(encoder=lambda _: self.fail("unexpected encoding"), **invalid)),
                ("eager read", lambda: self.read(repinned, **invalid)),
                ("indexed open", lambda: self.open_index(repinned, lambda _: self.fail("unexpected shard read"),
                                                        **invalid)),
            ):
                with self.subTest(equivalence=equivalence, lexical=with_lexical, operation=operation):
                    with self.assertRaisesRegex(ValueError, error):
                        run()

    def test_comparison_policy_must_be_bound_to_the_retained_policy_digest(self):
        self.source["policy"]["equivalence"] = "normalized_exact"
        raw = encode(self.source)
        with self.assertRaisesRegex(ValueError, "split comparison policy"):
            self.build(split_manifest=raw, split_manifest_sha256=digest(raw))

    def test_normalized_comparison_is_checked_for_an_unselected_split_before_shard_io(self):
        catalogue = [{"record_id": key, "text": text, "group_id": key, "source_uri": f"fixture:{key}",
                      "source_revision": "v1", "license": "MIT"}
                     for key, text in (("alpha", "Café slot"), ("beta", "Museum pass"))]
        source = prepare_split(catalogue, policy={"equivalence": "normalized_exact", "seed": 0,
            "group_counts": {"train": 1, "validation": 0, "test": 1}})
        valid = encode(source)
        args = {"split": "train", "split_manifest": valid, "split_manifest_sha256": digest(valid)}
        bundle = self.build(size=32, **args)
        self.assertEqual(len(self.read(bundle, **args)), 1)

        train, = source["splits"]["train"]["records"]
        test_partition = source["splits"]["test"]
        test_row, = test_partition["records"]
        test_row["text"] = "  " + train["text"].upper().replace(" ", "   ") + " "
        test_partition["sha256"] = digest(encode(test_partition["records"]))
        heldout_lineage = next(row for row in source["lineage"] if row["record_id"] == test_row["record_id"])
        heldout_lineage["text_sha256"] = digest(test_row["text"].encode())
        altered = encode(source)
        bad = {**args, "split_manifest": altered, "split_manifest_sha256": digest(altered)}
        with self.assertRaisesRegex(ValueError, "retained comparison digest"):
            self.build(size=32, **bad)

        manifest = json.loads(bundle.manifest)
        manifest["split_manifest_sha256"] = bad["split_manifest_sha256"]
        repinned = replace(bundle, manifest=encode(manifest))
        with self.assertRaisesRegex(ValueError, "retained comparison digest"):
            self.read(replace(repinned, shards=(b"unexpected payload",)), **bad)
        with self.assertRaisesRegex(ValueError, "retained comparison digest"):
            self.open_index(repinned, lambda _: self.fail("comparison mismatch must precede shard reads"), **bad)

    def test_lexical_link_cannot_cross_splits_after_declared_membership_changes(self):
        catalogue = [{"record_id": key, "text": text, "group_id": None, "source_uri": f"fixture:{key}",
                      "source_revision": "v1", "license": "MIT"}
                     for key, text in (("a", "alpha beta gamma"), ("b", "alpha beta delta"), ("c", "elsewhere"))]
        source = prepare_split(catalogue, policy={"equivalence": "exact_bytes", "seed": 0,
            "group_counts": {"train": 1, "validation": 0, "test": 1},
            "lexical_link": {"method": "token_jaccard", "numerator": 1, "denominator": 2}})
        rows = {row["record_id"]: row for row in source["lineage"]}
        self.assertEqual(rows["a"]["split"], rows["b"]["split"])
        self.assertNotEqual(rows["b"]["split"], rows["c"]["split"])
        original, moved_to = rows["b"]["split"], rows["c"]["split"]
        valid = encode(source)
        bindings = {"split": original, "split_manifest": valid, "split_manifest_sha256": digest(valid)}
        bundle = self.build(encoder=lambda _: [7], **bindings)
        self.assertEqual([record.record_id for record in self.read(bundle, **bindings)], ["a", "b"])
        before, after = (source["splits"][label] for label in (original, moved_to))
        after["records"].insert(0, before["records"].pop())
        for part in (before, after):
            part["sha256"] = digest(encode(part["records"]))
        rows["b"].update(split=moved_to, group_sha256=rows["c"]["group_sha256"])
        raw = encode(source)
        with self.assertRaisesRegex(ValueError, "lexical link crosses splits"):
            self.build(split=original, split_manifest=raw, split_manifest_sha256=digest(raw),
                       encoder=lambda _: self.fail("crossing lexical link must not trigger encoding"))

    def test_lexical_evidence_is_recomputed_including_discarded_aliases(self):
        for equivalence in ("exact_bytes", "normalized_exact"):
            alias = "alpha beta gamma" if equivalence == "exact_bytes" else " ALPHA  BETA GAMMA "
            catalogue = [{"record_id": key, "text": text, "group_id": group, "source_uri": f"fixture:{key}",
                          "source_revision": "v1", "license": "MIT"} for key, text, group in (
                ("a", "alpha beta gamma", "fit"), ("a-copy", alias, "fit"),
                ("b", "alpha beta delta", "fit"), ("c", "unrelated", "fit"), ("d", "heldout", None),
            )]
            source = prepare_split(catalogue, policy={"equivalence": equivalence, "seed": 0,
                "group_counts": {"train": 1, "validation": 0, "test": 1},
                "lexical_link": {"method": "token_jaccard", "numerator": 1, "denominator": 2}})
            lexical = source["lexical_links"]
            self.assertEqual((lexical["pairs_compared"], lexical["token_work"]), (10, 44))
            self.assertEqual([(edge["left_id"], edge["right_id"], edge["intersection"], edge["union"])
                              for edge in lexical["edges"]], [("a", "a-copy", 3, 3), ("a", "b", 2, 4),
                                                             ("a-copy", "b", 2, 4)])
            original = encode(source)
            selected = next(row["split"] for row in source["lineage"] if row["record_id"] == "a")
            valid = {"split": selected, "split_manifest": original, "split_manifest_sha256": digest(original)}
            bundle = self.build(encoder=lambda _: [7], **valid)
            self.assertEqual([row.record_id for row in self.read(bundle, **valid)], ["a", "b", "c"])

            false_edge = {"left_id": "a", "right_id": "c", "intersection": 2, "union": 4}
            corrupt_evidence = (
                {**lexical, "edges": lexical["edges"][:-1]},
                {**lexical, "edges": [*lexical["edges"], false_edge]},
                {**lexical, "edges": [{**lexical["edges"][0], "intersection": 2}, *lexical["edges"][1:]]},
                {**lexical, "pairs_compared": 10.0},
                {**lexical, "token_work": 43},
            )
            for index, evidence in enumerate(corrupt_evidence):
                changed = encode({**source, "lexical_links": evidence})
                bad = {**valid, "split_manifest": changed, "split_manifest_sha256": digest(changed)}
                manifest = json.loads(bundle.manifest)
                manifest["split_manifest_sha256"] = bad["split_manifest_sha256"]
                repinned = replace(bundle, manifest=encode(manifest))
                for operation, check in (
                    ("build", lambda: self.build(encoder=lambda _: self.fail("unexpected encoding"), **bad)),
                    ("eager read", lambda: self.read(repinned, **bad)),
                    ("indexed open", lambda: self.open_index(repinned, lambda _: self.fail("unexpected read"), **bad)),
                ):
                    with self.subTest(equivalence=equivalence, evidence=index, operation=operation):
                        with self.assertRaisesRegex(ValueError, "lexical link evidence differs"):
                            check()

    def test_lexical_fields_cannot_hide_under_the_v1_schema(self):
        catalogue = [{"record_id": key, "text": text, "group_id": group, "source_uri": f"fixture:{key}",
                      "source_revision": "v1", "license": "MIT"} for key, text, group in (
            ("a", "alpha beta gamma", "fit"), ("b", "alpha beta delta", "fit"), ("c", "heldout", None),
        )]
        source = prepare_split(catalogue, policy={"equivalence": "exact_bytes", "seed": 0,
            "group_counts": {"train": 1, "validation": 0, "test": 1},
            "lexical_link": {"method": "token_jaccard", "numerator": 1, "denominator": 2}})
        source["schema"] = "model-data.group-split-manifest/v1"
        changed = encode(source)
        with self.assertRaisesRegex(ValueError, "lexical links require a v2 split manifest"):
            self.build(split="train", split_manifest=changed, split_manifest_sha256=digest(changed),
                       encoder=lambda _: self.fail("unexpected encoding"))

    def test_whole_group_swap_cannot_override_seeded_split_assignment(self):
        original = self.build()
        swap = {"train": "test", "test": "train"}
        splits = self.source["splits"]
        splits["train"], splits["test"] = splits["test"], splits["train"]
        for row in self.source["lineage"] + self.source["groups"]:
            row["split"] = swap[row["split"]]
        raw = encode(self.source)
        selected = swap[self.split]
        changed = {"split": selected, "split_manifest": raw, "split_manifest_sha256": digest(raw)}
        with self.assertRaisesRegex(ValueError, "seeded group assignment"):
            self.build(encoder=lambda _: [7], **changed)

        manifest = json.loads(original.manifest)
        manifest.update(split=selected, split_manifest_sha256=digest(raw))
        repinned = replace(original, manifest=encode(manifest))
        with self.assertRaisesRegex(ValueError, "seeded group assignment"):
            self.read(repinned, **changed)
        calls = []
        with self.assertRaisesRegex(ValueError, "seeded group assignment"):
            self.open_index(repinned, lambda index: calls.append(index) or original.shards[index], **changed)
        self.assertEqual(calls, [])

    def test_group_membership_and_split_counts_are_reconstructed_from_lineage(self):
        for field in ("record_ids", "group_sha256", "lineage", "groups"):
            with self.subTest(field=field):
                source = deepcopy(self.source)
                group = next(row for row in source["groups"] if row["split"] == self.split)
                if field == "record_ids":
                    group[field].pop()
                elif field == "group_sha256":
                    group[field] = "e" * 64
                elif field == "lineage":
                    for row in source["lineage"]:
                        if row["split"] == self.split:
                            row["group_sha256"] = "e" * 64
                else:
                    source["splits"][self.split][field] = 2
                raw = encode(source)
                with self.assertRaisesRegex(ValueError, "seeded group assignment"):
                    self.build(split_manifest=raw, split_manifest_sha256=digest(raw))

    def test_compatible_alias_digest_still_requires_the_smallest_record_id(self):
        catalogue = [{"record_id": key, "text": text, "group_id": group, "source_uri": f"fixture:{key}",
                      "source_revision": "v1", "license": "MIT"}
                     for key, text, group in (("a", "same text", None), ("b", "same text", "bridge"),
                                              ("c", "connected", "bridge"), ("d", "held out", None))]
        source = prepare_split(catalogue, policy={"equivalence": "exact_bytes", "seed": 0,
            "group_counts": {"train": 1, "validation": 0, "test": 1}})
        first, alias, child, _ = source["lineage"]
        self.assertEqual(first["group_sha256"], child["group_sha256"])
        self.assertEqual(first["representative_id"], alias["representative_id"])
        split = first["split"]
        raw = encode(source)
        clean = self.build(split=split, split_manifest=raw, split_manifest_sha256=digest(raw), encoder=lambda _: [7])
        self.assertTrue(clean.shards)

        partition = source["splits"][split]
        partition["records"][0]["record_id"] = "b"
        partition["sha256"] = digest(encode(partition["records"]))
        first["representative_id"] = alias["representative_id"] = "b"
        raw = encode(source)
        with self.assertRaisesRegex(ValueError, "seeded group assignment"):
            self.build(split=split, split_manifest=raw, split_manifest_sha256=digest(raw), encoder=lambda _: [7])

    def test_index_verifies_all_shards_then_reads_only_the_requested_shard(self):
        bundle = self.build()
        calls = []

        def read_shard(index):
            calls.append(index)
            return bundle.shards[index]

        indexed = self.open_index(bundle, read_shard)
        expected = self.read(bundle)
        self.assertEqual(calls, [0, 1, 2])
        self.assertEqual(len(indexed), 4)
        calls.clear()
        for record in (3, 0, 2, 1, 3):
            self.assertEqual(indexed.read(record), expected[record])
        self.assertEqual(calls, [2, 0, 2, 1, 2])
        for invalid in (-1, True, 4):
            with self.assertRaises(IndexError):
                indexed.read(invalid)
        self.assertEqual(len(calls), 5)

    def test_index_rechecks_bytes_at_access_and_refuses_incomplete_initial_scan(self):
        bundle = self.build()
        storage = list(bundle.shards)
        indexed = self.open_index(bundle, storage.__getitem__)
        original = storage[-1]
        storage[-1] = original + b" "
        self.assertEqual(indexed.read(0).record_id, "a")
        with self.assertRaisesRegex(ValueError, "token shard SHA-256"):
            indexed.read(3)
        with self.assertRaisesRegex(ValueError, "token shard SHA-256"):
            self.open_index(bundle, storage.__getitem__)
        storage[-1] = original
        self.assertEqual(indexed.read(3).record_id, "d")

    def test_empty_index_avoids_payload_reads_and_invalid_manifest_fails_before_reads(self):
        empty = self.build(split="validation")
        unexpected = lambda _: self.fail("invalid or empty manifest must not fetch payloads")
        indexed = self.open_index(empty, unexpected, split="validation")
        self.assertEqual(len(indexed), 0)
        with self.assertRaises(IndexError):
            indexed.read(0)
        with self.assertRaisesRegex(ValueError, "shard manifest SHA-256"):
            self.open_index(self.build(), unexpected, expected_manifest_sha256="0" * 64)

    def test_read_many_loads_each_shard_once_and_restores_order_and_duplicates(self):
        bundle = self.build()
        reads = []

        def fetch(index):
            reads.append(index)
            return bundle.shards[index]

        indexed = self.open_index(bundle, fetch)
        eager = self.read(bundle)
        reads.clear()
        positions = (3, 0, 2, 3, 1)
        self.assertEqual(indexed.read_many(positions), tuple(eager[index] for index in positions))
        self.assertEqual(reads, [2, 0, 1])
        self.assertEqual(indexed.read_many([2, 2]), (eager[2], eager[2]))
        self.assertEqual(reads, [2, 0, 1, 2])

    def test_read_many_validates_all_positions_before_loading_shards(self):
        bundle = self.build()
        reads = []

        def fetch(index):
            reads.append(index)
            return bundle.shards[index]

        indexed = self.open_index(bundle, fetch)
        reads.clear()
        self.assertEqual(indexed.read_many([]), ())
        for invalid in ((0, True), (0, 4), (0, -1)):
            with self.subTest(invalid=invalid), self.assertRaises(IndexError):
                indexed.read_many(invalid)
        for invalid in (iter([0]), [0] * 129):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "at most 128"):
                indexed.read_many(invalid)
        self.assertEqual(reads, [])

    def test_read_many_rechecks_each_shard_after_opening_and_between_batches(self):
        bundle = self.build()
        payloads = list(bundle.shards)
        indexed = self.open_index(bundle, payloads.__getitem__)
        expected = indexed.read_many((0, 3))
        payloads[-1] += b" "
        with self.assertRaisesRegex(ValueError, "token shard SHA-256 mismatch"):
            indexed.read_many((0, 3, 2))
        payloads[-1] = bundle.shards[-1]
        self.assertEqual(indexed.read_many((0, 3)), expected)

    def test_open_visits_each_decoded_record_without_refetching_shards(self):
        bundle = self.build()
        reads, visits = [], []

        def fetch(index):
            reads.append(index)
            return bundle.shards[index]

        indexed = self.open_index(bundle, fetch, visit_record=lambda position, row: visits.append((position, row)))
        expected = self.read(bundle)
        self.assertEqual(reads, [0, 1, 2])
        self.assertEqual(visits, list(enumerate(expected)))
        self.assertEqual(indexed.read_many((3, 0, 1)), (expected[3], expected[0], expected[1]))
        self.assertEqual(reads, [0, 1, 2, 2, 0, 1])

    def test_open_does_not_visit_records_from_a_conflicting_shard_descriptor(self):
        bundle = self.build()
        manifest = json.loads(bundle.manifest)
        manifest["shards"][-1]["size_bytes"] += 1
        modified = replace(bundle, manifest=encode(manifest))
        visits = []
        with self.assertRaisesRegex(ValueError, "canonical layout"):
            self.open_index(modified, modified.shards.__getitem__, visit_record=lambda position, _: visits.append(position))
        self.assertEqual(visits, [0, 1])

    def test_manifest_preflight_rejects_invalid_metadata_before_reads_or_visits(self):
        bundle = self.build()
        faults = (
            ("record total", lambda manifest: manifest.update(record_count=5)),
            ("token total type", lambda manifest: manifest.update(token_count=12.0)),
            ("layout method", lambda manifest: manifest["policy"].update(method="other/v1")),
            ("last index", lambda manifest: manifest["shards"][-1].update(index=3)),
            ("last digest", lambda manifest: manifest["shards"][-1].update(sha256="x" * 64)),
            ("last size type", lambda manifest: manifest["shards"][-1].update(size_bytes=True)),
            ("last size bound", lambda manifest: manifest["shards"][-1].update(size_bytes=65_537)),
            ("last record count", lambda manifest: manifest["shards"][-1].update(records=1)),
            ("last token count", lambda manifest: manifest["shards"][-1].update(tokens=7)),
            ("impossible shard boundary", lambda manifest: manifest["policy"].update(max_tokens=7)),
            ("noncanonical bytes", lambda _: None),
        )
        for label, change in faults:
            with self.subTest(label=label):
                manifest = json.loads(bundle.manifest)
                change(manifest)
                raw = encode(manifest) + (b" " if label == "noncanonical bytes" else b"")
                modified = replace(bundle, manifest=raw)
                with self.assertRaises(ValueError):
                    self.open_index(
                        modified, lambda _: self.fail("invalid manifest must not read a shard"),
                        visit_record=lambda *_: self.fail("invalid manifest must not visit a record"),
                    )

    def test_metadata_feasibility_still_requires_the_actual_first_record_length(self):
        bundle = self.build()
        manifest = json.loads(bundle.manifest)
        manifest["policy"]["max_tokens"] = 9
        first, second, last = (json.loads(raw) for raw in bundle.shards)
        second["records"].extend(last["records"])
        combined = encode(second)
        manifest["shards"] = [manifest["shards"][0], {
            "index": 1, "sha256": digest(combined), "size_bytes": len(combined), "records": 3, "tokens": 9,
        }]
        modified = TokenShards(encode(manifest), (encode(first), combined))
        reads = []

        def fetch(index):
            reads.append(index)
            return modified.shards[index]

        with self.assertRaisesRegex(ValueError, "canonical layout"):
            self.open_index(modified, fetch)
        self.assertEqual(reads, [0, 1])

    def test_manifest_preflight_accepts_all_small_next_fit_layouts(self):
        for cap in (2, 3, 4):
            for lengths in product(range(1, cap + 1), repeat=4):
                with self.subTest(cap=cap, lengths=lengths):
                    tokens = tuple((97 + index,) * length for index, length in enumerate(lengths))
                    pending = iter(tokens)
                    bundle = self.build(cap, encoder=lambda _: next(pending))
                    records = self.read(bundle)
                    self.assertEqual(tuple(row.tokens for row in records), tokens)
                    indexed = self.open_index(bundle, bundle.shards.__getitem__)
                    self.assertEqual(indexed.read_many((3, 0, 1, 2)),
                                     (records[3], records[0], records[1], records[2]))

    def test_readers_reencode_each_verified_document_once(self):
        bundle = self.build()
        calls = []

        def encode(text):
            calls.append(text)
            return [byte + 7 for byte in text.encode()]

        eager = self.read(bundle, encode=encode)
        self.assertEqual(calls, ["aaa", "éé", "cccc", "d"])
        calls.clear()
        visits = []
        indexed = self.open_index(bundle, bundle.shards.__getitem__, encode=encode,
                                  visit_record=lambda position, row: visits.append((position, row)))
        self.assertEqual(visits, list(enumerate(eager)))
        self.assertEqual(indexed.read(1), eager[1])
        self.assertEqual(indexed.read_many((2, 0, 2)), (eager[2], eager[0], eager[2]))
        self.assertEqual(calls, ["aaa", "éé", "cccc", "d"])

    def test_encoding_mismatch_blocks_all_visits_from_the_affected_shard(self):
        bundle = self.build()
        visits = []

        def encode(text):
            return [108] if text == "d" else [byte + 7 for byte in text.encode()]

        with self.assertRaisesRegex(ValueError, "pinned tokenizer and source text"):
            self.read(bundle, encode=encode)
        with self.assertRaisesRegex(ValueError, "pinned tokenizer and source text"):
            self.open_index(bundle, bundle.shards.__getitem__, encode=encode,
                            visit_record=lambda position, _: visits.append(position))
        self.assertEqual(visits, [0, 1])

    def test_reencoding_rejects_invalid_calls_and_nonstrict_token_ids(self):
        bundle = self.build()
        with self.assertRaisesRegex(ValueError, "encoder must be callable"):
            self.open_index(bundle, lambda _: self.fail("must validate encoder before I/O"), encode=False)
        for output in (None, iter((104, 104, 104)), [104.0, 104, 104]):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "pinned tokenizer and source text"):
                self.read(bundle, encode=lambda _: output)

    def test_reencoding_waits_for_shard_integrity(self):
        bundle = self.build()
        corrupted = replace(bundle, shards=(bundle.shards[0] + b" ", *bundle.shards[1:]))
        with self.assertRaisesRegex(ValueError, "token shard SHA-256"):
            self.read(corrupted, encode=lambda _: self.fail("must verify shard before re-encoding"))
