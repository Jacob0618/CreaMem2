"""Offline regression tests for MemEye caching, checkpointing and provenance."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.memeye import run
from benchmarks.memeye.historical.protocol import describe_task


class FakeClients:
    def __init__(self, fail_stage=None, fail_answer_number=None):
        self.calls = []
        self.fail_stage = fail_stage
        self.fail_answer_number = fail_answer_number

    def complete(self, messages, *, stage, **kwargs):
        self.calls.append(stage)
        if stage == self.fail_stage or (
            stage == "answer" and self.calls.count("answer") == self.fail_answer_number
        ):
            raise RuntimeError("simulated interrupted request")
        return '{"score": 1, "reasoning": "matched"}' if stage == "judge" else "A"


class MemEyeReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.args = SimpleNamespace(
            cache_dir=self.root / "cache", data_root=self.root,
            work_model="test-work", judge_model="test-judge",
            gemini_base_url="https://work.invalid", judge_base_url="https://judge.invalid",
            skip_judge=False, fresh_evaluation=False, runs=1, max_questions=None,
            usage_ledger=run.UsageLedger(),
        )
        self.qa = {"question_id": "q1", "question": "Which?", "answer": "A"}

    def test_memory_fingerprint_changes_with_source_subset_or_image_bytes(self):
        image_root = self.root / "images"
        image_root.mkdir()
        image = image_root / "one.png"
        image.write_bytes(b"old pixels")
        rows = [{"round": "1", "images": ["one.png"], "user": "first"}]
        before = run.memory_source_fingerprint(rows, image_root)
        self.assertEqual(before, run.memory_source_fingerprint(rows, image_root))
        more = rows + [{"round": "2", "images": [], "user": "second"}]
        self.assertNotEqual(before, run.memory_source_fingerprint(more, image_root))
        self.assertNotEqual(before, run.memory_source_fingerprint(
            [{**rows[0], "user": "changed"}], image_root
        ))
        image.write_bytes(b"new pixels")
        self.assertNotEqual(before, run.memory_source_fingerprint(rows, image_root))

    def test_checkpoint_guard_changes_with_inputs_and_models(self):
        path, state = run.evaluation_checkpoint(self.args, "task", "open", self.qa, "ctx", [1], 1)
        state["answer"] = "cached"
        run.write_json(path, state)
        same_path, same = run.evaluation_checkpoint(self.args, "task", "open", self.qa, "ctx", [1], 1)
        self.assertEqual(path, same_path)
        self.assertEqual(same["answer"], "cached")
        for qa, ctx, ids, index in [
            ({**self.qa, "answer": "B"}, "ctx", [1], 1),
            (self.qa, "different", [1], 1), (self.qa, "ctx", [2], 1),
            (self.qa, "ctx", [1], 2),
        ]:
            changed, _ = run.evaluation_checkpoint(self.args, "task", "open", qa, ctx, ids, index)
            self.assertNotEqual(path, changed)
        self.args.work_model = "different-model"
        changed, _ = run.evaluation_checkpoint(self.args, "task", "open", self.qa, "ctx", [1], 1)
        self.assertNotEqual(path, changed)
        self.args.work_model = "test-work"
        self.args.fresh_evaluation = True
        _, fresh = run.evaluation_checkpoint(self.args, "task", "open", self.qa, "ctx", [1], 1)
        self.assertNotIn("answer", fresh)

    @patch.object(run, "retrieve", return_value=("context", [1]))
    def test_open_resume_keeps_answer_after_judge_interruption(self, retrieve):
        first = FakeClients(fail_stage="judge")
        with self.assertRaises(RuntimeError):
            run.evaluate_open("task", {}, [self.qa], first, None, None, self.args)
        resumed = FakeClients()
        rows = run.evaluate_open("task", {}, [self.qa], resumed, None, None, self.args)
        self.assertEqual(resumed.calls, ["judge"])
        self.assertEqual(rows[0]["judge"], 1.0)
        again = FakeClients()
        self.assertEqual(rows, run.evaluate_open("task", {}, [self.qa], again, None, None, self.args))
        self.assertEqual(again.calls, [])

    @patch.object(run, "retrieve", return_value=("context", [1]))
    def test_mcq_resumes_after_each_rotation(self, retrieve):
        qa = {**self.qa, "options": [
            {"A": "one", "B": "two", "answer": "A"},
            {"A": "two", "B": "one", "answer": "B"},
        ]}
        first = FakeClients(fail_answer_number=2)
        with self.assertRaises(RuntimeError):
            run.evaluate_mcq("task", {}, [qa], first, None, None, self.args)
        resumed = FakeClients()
        rows = run.evaluate_mcq("task", {}, [qa], resumed, None, None, self.args)
        self.assertEqual(resumed.calls, ["answer"])
        self.assertEqual(len(rows[0]["rotations"]), 2)
        self.assertEqual(rows[0]["em"], 0.5)
        again = FakeClients()
        self.assertEqual(rows, run.evaluate_mcq("task", {}, [qa], again, None, None, self.args))
        self.assertEqual(again.calls, [])

    def test_historical_variant_is_explicit_and_source_snapshots_match(self):
        social = describe_task("Social_Chat_Memory_Test")
        self.assertEqual(social["memory"], "joint-writer")
        self.assertEqual(social["open_top_k"], 30)
        self.assertEqual(social["open_answer"], "structured-fused")
        self.assertTrue(social["mcq_evidence_aggregation"])
        self.assertIsNone(social["pre_rerank_dense_cap"])
        with self.assertRaises(ValueError):
            describe_task("unknown")
        directory = Path(run.__file__).parent / "historical"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for source in manifest["sources"]:
            text = (directory / source["archive_file"]).read_text(encoding="utf-8")
            self.assertEqual(
                hashlib.sha256(text.encode("utf-8")).hexdigest(), source["excerpt_sha256"]
            )
            for span in source["ranges"]:
                self.assertIn(f"--- Original lines {span} ---", text)


if __name__ == "__main__":
    unittest.main()
