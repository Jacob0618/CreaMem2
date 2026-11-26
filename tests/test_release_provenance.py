"""Validate historical snapshots without importing archived source modules."""

import ast
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ProvenanceTests(unittest.TestCase):
    def test_historical_snapshots_match_manifest(self):
        directory = ROOT / "historical"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "provenance_only_not_standalone_runners")
        for row in manifest["sources"]:
            with self.subTest(source=row["source_relative_path"]):
                path = directory / row["snapshot"]
                self.assertTrue(path.name.endswith(".py.txt"))
                text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), row["normalized_snapshot_sha256"])
                ast.parse(text)


if __name__ == "__main__":
    unittest.main()
