"""Bounded lexical train/evaluation overlap signals; never a semantic oracle."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unicodedata import unidata_version

from .contracts import read_json


MAX_INPUT_BYTES = 2 * 1024 * 1024
MAX_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_RECORDS = 128
MAX_TEXT_BYTES = 4096
MAX_TOKENS = 256
MAX_COMPARISON_WORK = 2 * 1024 * 1024
NORMALIZATION = "unicode-casefold-python-whitespace/v1"
TOKENIZATION = "normalized-whitespace-set/v1"


def _encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _text(value, limit, name):
    if type(value) is not str or not value.strip():
        raise ValueError(name + " must be nonempty text")
    try:
        raw = value.encode("utf-8")
    except UnicodeError as error:
        raise ValueError(name + " must be valid UTF-8") from error
    if len(raw) > limit:
        raise ValueError(name + " exceeds byte limit")
    return raw


@dataclass(frozen=True)
class TextRecord:
    record_id: str
    text: str


@dataclass(frozen=True)
class OverlapPolicy:
    method: str = "exact_bytes"
    numerator: int = 1
    denominator: int = 1


def _policy(policy):
    if type(policy) is not OverlapPolicy or policy.method not in (
            "exact_bytes", "normalized_exact", "token_jaccard"):
        raise ValueError("unknown overlap policy")
    if any(type(value) is not int for value in (policy.numerator, policy.denominator)):
        raise ValueError("threshold must contain native integers")
    if not 1 <= policy.numerator <= policy.denominator <= 1000:
        raise ValueError("threshold must be a positive fraction no greater than one")
    if policy.method != "token_jaccard" and (policy.numerator, policy.denominator) != (1, 1):
        raise ValueError("equality policies require threshold 1/1")


def _normalized_text(text):
    return " ".join(text.casefold().split())


def _token_set(normalized):
    tokens = normalized.split(" ")
    if len(tokens) > MAX_TOKENS:
        raise ValueError("record exceeds whitespace-token limit")
    return frozenset(tokens)


def _jaccard(left, right):
    intersection = len(left & right)
    return intersection, len(left) + len(right) - intersection


def _records(records, label):
    if type(records) not in (list, tuple) or not 1 <= len(records) <= MAX_RECORDS:
        raise ValueError(label + " needs 1..128 records")
    result = []
    for record in records:
        if type(record) is not TextRecord:
            raise ValueError("records must be explicit TextRecord values")
        _text(record.record_id, 128, "record ID")
        raw = _text(record.text, MAX_TEXT_BYTES, "record text")
        normalized = _normalized_text(record.text)
        result.append((record, raw, normalized, _token_set(normalized)))
    if len({row[0].record_id for row in result}) != len(result):
        raise ValueError(label + " has duplicate record IDs")
    return result


def analyze_overlap(training, evaluation, *, policy=OverlapPolicy()):
    """Return every threshold-passing pair in input order, bound to input bytes.

    Whitespace splitting preserves punctuation, word order is discarded only by
    token_jaccard, and Unicode casefolding does not apply Unicode normalization.
    Record IDs are scoped to their split and never participate in similarity.
    """
    _policy(policy)
    left, right = _records(training, "training"), _records(evaluation, "evaluation")
    work = sum(len(a[3]) + len(b[3]) for a in left for b in right)
    if work > MAX_COMPARISON_WORK:
        raise ValueError("pairwise token-work budget exceeded")
    inputs = {"training": [asdict(row[0]) for row in left],
              "evaluation": [asdict(row[0]) for row in right]}
    if len(_encoded(inputs)) > MAX_INPUT_BYTES:
        raise ValueError("records exceed canonical input byte limit")
    policy_value = {**asdict(policy), "normalization": NORMALIZATION, "unicode_version": unidata_version,
                    "tokenization": TOKENIZATION}
    pairs = []
    for a in left:
        for b in right:
            if policy.method == "exact_bytes":
                numerator, denominator = int(a[1] == b[1]), 1
            elif policy.method == "normalized_exact":
                numerator, denominator = int(a[2] == b[2]), 1
            else:
                numerator, denominator = _jaccard(a[3], b[3])
            if numerator * policy.denominator >= policy.numerator * denominator:
                pairs.append({"training_id": a[0].record_id, "evaluation_id": b[0].record_id,
                              "training_sha256": _sha(a[1]), "evaluation_sha256": _sha(b[1]),
                              "intersection_or_match": numerator, "union_or_one": denominator})
    report = {"schema": "lexical-overlap-report/v1", "policy": policy_value,
              "policy_sha256": _sha(_encoded(policy_value)), "inputs_sha256": _sha(_encoded(inputs)),
              "training_records": len(left), "evaluation_records": len(right),
              "pairs_compared": len(left) * len(right), "token_work": work,
              "candidate_pairs": pairs,
              "flagged_evaluation_ids": [row[0].record_id for row in right
                  if any(pair["evaluation_id"] == row[0].record_id for pair in pairs)],
              "interpretation": "Lexical overlap candidates only; no semantic-contamination verdict"}
    if len(_encoded(report)) > MAX_OUTPUT_BYTES:
        raise ValueError("overlap report exceeds output byte limit")
    return report


def decode_request(raw, *, expected_sha256=None):
    if type(raw) is not bytes or len(raw) > MAX_INPUT_BYTES:
        raise ValueError("request must be bounded UTF-8 bytes")
    if expected_sha256 is not None and (type(expected_sha256) is not str
            or len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256)
            or _sha(raw) != expected_sha256):
        raise ValueError("raw input SHA-256 mismatch")
    data = read_json(raw.decode("utf-8"))
    if type(data) is not dict or set(data) != {"schema", "training", "evaluation", "policy"} or data["schema"] != "lexical-overlap-input/v1":
        raise ValueError("request fields must match lexical-overlap-input/v1")
    if type(data["policy"]) is not dict or set(data["policy"]) != {"method", "numerator", "denominator"}:
        raise ValueError("explicit complete overlap policy required")
    def records(value):
        if type(value) is not list:
            raise ValueError("record arrays required")
        result = []
        for item in value:
            if type(item) is not dict or set(item) != {"record_id", "text"}:
                raise ValueError("each record needs only record_id/text; oracle labels are not inputs")
            result.append(TextRecord(**item))
        return result
    return analyze_overlap(records(data["training"]), records(data["evaluation"]),
                           policy=OverlapPolicy(**data["policy"]))


def _write_new(path, raw):
    descriptor, name = tempfile.mkstemp(prefix=".overlap-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sha256", help="Optional independently expected raw input digest")
    parser.add_argument("--output", type=Path, help="New output path; never overwrite")
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as handle:
            raw = handle.read(MAX_INPUT_BYTES + 1)
        report = decode_request(raw, expected_sha256=args.sha256)
        encoded = _encoded({**report, "raw_input_sha256": _sha(raw)})
        if len(encoded) > MAX_OUTPUT_BYTES:
            raise ValueError("serialized output exceeds byte limit")
        if args.output is None:
            sys.stdout.buffer.write(encoded)
        else:
            _write_new(args.output, encoded)
        return 0
    except (OSError, ValueError, TypeError, KeyError, UnicodeError, RecursionError) as error:
        print("ERROR: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
