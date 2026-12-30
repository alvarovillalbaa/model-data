"""Prepare a bounded corpus with source- and duplicate-group-disjoint splits."""

import argparse
from itertools import combinations
from pathlib import Path
import re
import sys
from unicodedata import unidata_version

from .contracts import read_json
from .overlap import (
    MAX_COMPARISON_WORK, NORMALIZATION, TOKENIZATION, OverlapPolicy, _encoded, _jaccard,
    _normalized_text, _policy as _overlap_policy, _sha, _text, _token_set, _write_new,
)


INPUT_SCHEMA = "model-data.group-split-input/v1"
MANIFEST_SCHEMA = "model-data.group-split-manifest/v1"
LEXICAL_INPUT_SCHEMA = "model-data.group-split-input/v2"
LEXICAL_MANIFEST_SCHEMA = "model-data.group-split-manifest/v2"
SPLITS = ("train", "validation", "test")
MAX_RECORDS = 128
MAX_BYTES = 2 * 1024 * 1024
_RECORD_FIELDS = {"record_id", "group_id", "text", "source_uri", "source_revision", "license"}


def _fields(value, expected, label):
    if type(value) is not dict or value.keys() != expected:
        raise ValueError(f"invalid {label} fields")


def _id(value, label):
    if type(value) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", value) is None:
        raise ValueError(f"invalid {label}")


def _policy(policy):
    fields = {"equivalence", "seed", "group_counts"}
    if type(policy) is dict and "lexical_link" in policy:
        fields.add("lexical_link")
    _fields(policy, fields, "split policy")
    if policy["equivalence"] not in ("exact_bytes", "normalized_exact"):
        raise ValueError("unknown duplicate equivalence")
    if type(policy["seed"]) is not int or not 0 <= policy["seed"] < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    quotas = policy["group_counts"]
    _fields(quotas, set(SPLITS), "group counts")
    if any(type(count) is not int or not 0 <= count <= MAX_RECORDS for count in quotas.values()):
        raise ValueError("group counts must be nonnegative bounded integers")
    if quotas["train"] < 1 or quotas["test"] < 1:
        raise ValueError("train and test each require a group")
    result = {**policy, "group_counts": dict(quotas),
              "unicode_version": unidata_version if policy["equivalence"] == "normalized_exact" else None,
              "representative": "smallest-record-id/v1", "allocation": "seeded-sha256-group-order/v1"}
    if "lexical_link" in policy:
        link = policy["lexical_link"]
        _fields(link, {"method", "numerator", "denominator"}, "lexical link policy")
        if link["method"] != "token_jaccard":
            raise ValueError("lexical links require token_jaccard")
        _overlap_policy(OverlapPolicy(**link))
        result["lexical_link"] = {**link, "normalization": NORMALIZATION,
                                  "tokenization": TOKENIZATION, "unicode_version": unidata_version}
    return result


def _catalogue(records):
    if type(records) not in (list, tuple) or not 2 <= len(records) <= MAX_RECORDS:
        raise ValueError("catalogue requires 2–128 records")
    catalogue = {}
    for row in records:
        _fields(row, _RECORD_FIELDS, "record")
        _id(row["record_id"], "record ID")
        if row["group_id"] is not None:
            _id(row["group_id"], "group ID")
        _text(row["text"], 4096, "record text")
        for field, limit in (("source_uri", 512), ("source_revision", 128), ("license", 128)):
            _text(row[field], limit, field)
            if any(ord(char) < 32 or ord(char) == 127 for char in row[field]):
                raise ValueError(f"{field} contains a control character")
        if row["record_id"] in catalogue:
            raise ValueError("record IDs must be unique")
        catalogue[row["record_id"]] = dict(row)
    return dict(sorted(catalogue.items()))


def _lexical_links(normalized, policy):
    token_sets = {key: _token_set(text) for key, text in normalized.items()}
    count = len(token_sets)
    # Each distinct pair contributes the sizes of its two sets to the work budget.
    work = (count - 1) * sum(map(len, token_sets.values()))
    if work > MAX_COMPARISON_WORK:
        raise ValueError("pairwise token-work budget exceeded")
    edges = []
    for left, right in combinations(token_sets, 2):
        intersection, union = _jaccard(token_sets[left], token_sets[right])
        if intersection * policy["denominator"] >= policy["numerator"] * union:
            edges.append({"left_id": left, "right_id": right, "intersection": intersection, "union": union})
    return {"pairs_compared": count * (count - 1) // 2, "token_work": work, "edges": edges}


def _components(catalogue, comparisons, lexical_edges):
    parent = {key: key for key in catalogue}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    owners = {}
    for key, row in catalogue.items():
        links = [("content", comparisons[key])]
        if row["group_id"] is not None:
            links.append(("origin", row["group_id"]))
        for link in links:
            parent[root(key)] = root(owners.setdefault(link, key))

    for edge in lexical_edges:
        parent[root(edge["left_id"])] = root(edge["right_id"])

    groups = {}
    for key in catalogue:
        groups.setdefault(root(key), []).append(key)
    return groups.values()


def _assign_groups(catalogue, comparisons, comparison_pins, lexical_edges, policy):
    # Catalogue and comparison records arrive in record-ID order.
    representatives = {}
    for key, content in comparisons.items():
        representatives.setdefault(content, key)

    groups = []
    for members in _components(catalogue, comparisons, lexical_edges):
        group = {"content": sorted({comparison_pins[key] for key in members}),
                 "origins": sorted({catalogue[key]["group_id"] for key in members
                                    if catalogue[key]["group_id"] is not None})}
        groups.append((_sha(_encoded(group)), members))
    quotas = policy["group_counts"]
    if sum(quotas.values()) != len(groups):
        raise ValueError(f"group counts must account for exactly the connected groups ({len(groups)} found)")
    groups.sort(key=lambda group: (_sha(_encoded({"seed": policy["seed"], "group_sha256": group[0]})), group[0]))

    assignments = []
    offset = 0
    for split in SPLITS:
        for pin, members in groups[offset:offset + quotas[split]]:
            retained = [key for key in members if representatives[comparisons[key]] == key]
            assignments.append({"group_sha256": pin, "split": split,
                                "record_ids": members, "retained_ids": retained})
        offset += quotas[split]
    return assignments, representatives


def prepare_split(records, *, policy):
    """Group the complete catalogue before retaining one row per equivalent text."""
    selected = _policy(policy)
    catalogue = _catalogue(records)
    texts = {key: row["text"].encode("utf-8") for key, row in catalogue.items()}
    normalized = {key: _normalized_text(row["text"]) for key, row in catalogue.items()} if (
        selected["equivalence"] == "normalized_exact" or "lexical_link" in selected) else {}
    comparisons = texts if selected["equivalence"] == "exact_bytes" else {
        key: text.encode("utf-8") for key, text in normalized.items()}
    lexical = _lexical_links(normalized, selected["lexical_link"]) if "lexical_link" in selected else None
    text_pins = {key: _sha(raw) for key, raw in texts.items()}
    comparison_pins = {key: _sha(raw) for key, raw in comparisons.items()}
    edges = lexical["edges"] if lexical is not None else ()
    assignments, representatives = _assign_groups(catalogue, comparisons, comparison_pins, edges, selected)

    lineage, kept = {}, {split: [] for split in SPLITS}
    for group in assignments:
        split, pin = group["split"], group["group_sha256"]
        kept[split].extend(group["retained_ids"])
        for key in group["record_ids"]:
            row = catalogue[key]
            lineage[key] = {"record_id": key, "group_id": row["group_id"], "group_sha256": pin, "split": split,
                            "representative_id": representatives[comparisons[key]],
                            "source_uri": row["source_uri"], "source_revision": row["source_revision"],
                            "license": row["license"], "text_sha256": text_pins[key],
                            "comparison_sha256": comparison_pins[key], "record_sha256": _sha(_encoded(row))}
    splits = {}
    for split, keys in kept.items():
        output = [{"record_id": key, "text": catalogue[key]["text"]} for key in sorted(keys)]
        splits[split] = {"records": output, "sha256": _sha(_encoded(output)), "groups": selected["group_counts"][split]}
    manifest = {"schema": MANIFEST_SCHEMA, "policy": selected, "policy_sha256": _sha(_encoded(selected)),
                "catalogue_sha256": _sha(_encoded(list(catalogue.values()))),
                "input_records": len(catalogue), "retained_records": len(representatives),
                "groups": assignments, "lineage": [lineage[key] for key in catalogue], "splits": splits}
    if lexical is not None:
        manifest.update(schema=LEXICAL_MANIFEST_SCHEMA, lexical_links=lexical)
    return manifest


def decode_request(raw, *, expected_sha256=None):
    """Verify the raw catalogue request and return its canonical manifest."""
    if type(raw) is not bytes or len(raw) > MAX_BYTES:
        raise ValueError("request must be bounded UTF-8 bytes")
    pin = _sha(raw)
    if expected_sha256 is not None and pin != expected_sha256:
        raise ValueError("raw split input SHA-256 mismatch")
    document = read_json(raw.decode("utf-8"))
    _fields(document, {"schema", "records", "policy"}, "split request")
    if document["schema"] not in (INPUT_SCHEMA, LEXICAL_INPUT_SCHEMA):
        raise ValueError("unsupported split input schema")
    policy = document["policy"]
    if type(policy) is not dict or ("lexical_link" in policy) != (document["schema"] == LEXICAL_INPUT_SCHEMA):
        raise ValueError("split request schema and lexical link policy disagree")
    return {**prepare_split(document["records"], policy=policy), "raw_input_sha256": pin}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sha256", help="Independently expected raw input SHA-256")
    parser.add_argument("--output", type=Path, help="Exclusive destination; omit for stdout")
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        report = _encoded(decode_request(raw, expected_sha256=args.sha256))
        if len(report) > MAX_BYTES:
            raise ValueError("manifest exceeds output byte limit")
        if args.output is None:
            sys.stdout.buffer.write(report)
        else:
            _write_new(args.output, report)
    except (OSError, ValueError, RecursionError) as error:
        print("model-data.splits: " + str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
