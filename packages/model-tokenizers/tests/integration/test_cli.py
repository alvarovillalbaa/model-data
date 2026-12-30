"""T2 CLI tests with independently pinned, authored tokenizer artifacts."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipapp

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(find_spec("model_tokenizers").origin).resolve().parent


class TokenizerCliTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.corpus = self.root / "corpus.json"
        self.corpus.write_text('["abab","éé"]', encoding="utf-8")

    def invoke(self, *args, command=("-S", "-m", "model_tokenizers")):
        return subprocess.run([sys.executable, "-B", *command, *map(str, args)],
                              cwd=self.root, env={"PYTHONPATH": str(PACKAGE.parent)},
                              capture_output=True, timeout=10)

    def success(self, *args, **kwargs):
        result = self.invoke(*args, **kwargs)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, b"")
        return result.stdout

    def create(self, merges):
        raw = self.success("train", self.corpus, "--max-merges", merges)
        path = self.root / f"merges-{merges}.json"
        path.write_bytes(raw)
        return path, sha256(raw).hexdigest()

    def test_fixed_artifact_requires_explicit_backend_and_a_pin(self):
        raw = self.success("fixed-utf16")
        path = self.root / "fixed.json"
        path.write_bytes(raw)
        digest = sha256(raw).hexdigest()
        self.assertNotEqual(self.invoke("inspect", path, "--sha256", digest).returncode, 0)
        args = [path, "--sha256", digest, "--backend", "utf16-escaped/v1"]
        details = json.loads(self.success("inspect", *args))
        vocabulary = self.success("project", *args)
        self.assertEqual(details["artifact_sha256"], digest)
        self.assertEqual(details["vocabulary_sha256"], sha256(vocabulary).hexdigest())
        self.assertEqual(json.loads(vocabulary)["vocab_size"], 65536)

    def test_train_repeat_inspect_projection_and_compare(self):
        base, base_hash = self.create(0)
        candidate, candidate_hash = self.create(2)
        self.assertEqual(candidate.read_bytes(), self.success("train", self.corpus, "--max-merges", 2))
        inspect = json.loads(self.success("inspect", candidate, "--sha256", candidate_hash))
        projected = self.success("project", candidate, "--sha256", candidate_hash)
        self.assertEqual(inspect["artifact_sha256"], candidate_hash)
        self.assertEqual(inspect["merge_count"], 2)
        self.assertEqual(inspect["vocabulary_sha256"], sha256(projected).hexdigest())
        self.assertEqual(json.loads(projected)["vocab_size"], 265)
        slices = self.root / "slices.json"
        slices.write_text('{"ascii":["abab"],"spanish":["éé"]}', encoding="utf-8")
        comparison = json.loads(self.success("compare", base, candidate,
                            "--baseline-sha256", base_hash, "--candidate-sha256", candidate_hash,
                            "--slices", slices))
        self.assertEqual(comparison["candidate_sha256"], candidate_hash)
        for name in ("ascii", "spanish"):
            self.assertEqual(comparison["slices"][name]["baseline"]["tokens"], 4)
            self.assertEqual(comparison["slices"][name]["candidate"]["tokens"], 2)

    def test_wrong_pins_and_duplicate_slice_names_emit_no_report(self):
        artifact, digest = self.create(1)
        slices = self.root / "slices.json"
        slices.write_bytes(b'{"test":["a"],"test":["b"]}')
        for args, diagnostic in (
            (("inspect", artifact, "--sha256", "0" * 64), b"hash mismatch"),
            (("compare", artifact, artifact, "--baseline-sha256", digest, "--candidate-sha256",
              digest, "--slices", slices), b"duplicate JSON key"),
        ):
            with self.subTest(args=args):
                result = self.invoke(*args)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertEqual(result.stdout, b"")
                self.assertIn(diagnostic, result.stderr)

    def test_standalone_archive_trains_and_verifies_pins_under_isolated_python(self):
        path, digest = self.create(1)
        archive = self.root / "tokenizer.pyz"
        source = self.root / "archive-source"
        source.mkdir()
        shutil.copyfile(ROOT / "src/__main__.py", source / "__main__.py")
        shutil.copytree(PACKAGE, source / PACKAGE.name, ignore=shutil.ignore_patterns("__pycache__"))
        zipapp.create_archive(source, archive)
        command = ("-I", "-S", str(archive))
        raw = self.success("train", self.corpus, "--max-merges", 1, command=command)
        self.assertEqual(raw, path.read_bytes())
        self.assertEqual(json.loads(self.success("inspect", path, "--sha256", digest,
                         command=command))["artifact_sha256"], digest)
        result = self.invoke("project", path, "--sha256", "0" * 64, command=command)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, b"")
