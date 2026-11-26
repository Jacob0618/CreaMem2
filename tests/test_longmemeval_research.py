"""Offline regressions: no credentials, network requests, or paid models."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.longmemeval import run
from benchmarks.longmemeval.clients import ModelStack
from benchmarks.longmemeval.memory import LongMemEvalMGTM, MemoryProtocol


def item(question_id="q0"):
    return {
        "question_id": question_id,
        "question_type": "temporal-reasoning",
        "question": "What did the user do after the project?",
        "answer": "Went running.",
        "question_date": "2025-05-29",
        "haystack_dates": ["2025-05-28"],
        "haystack_session_ids": ["s0"],
        "haystack_sessions": [[{"role": "user", "content": "I went running."}]],
    }


class LocalClients(run._OfflineClients):
    answer_failures = 0
    write_calls = 0
    answer_calls = 0

    def __init__(self, cache_dir, stack):
        super().__init__()
        self.stack = stack

    def generate(self, prompt, **kwargs):
        if kwargs.get("tag") == "read":
            type(self).answer_calls += 1
            if type(self).answer_failures:
                type(self).answer_failures -= 1
                raise RuntimeError("simulated temporary API outage")
        if kwargs.get("tag") == "write":
            type(self).write_calls += 1
        return super().generate(prompt, **kwargs)


class ProtocolTests(unittest.TestCase):
    def test_defaults_remain_frozen(self):
        self.assertEqual(MemoryProtocol().as_dict(), {
            "sessions_per_tree": 3, "summary_top_k": 20,
            "dense_top_k": 40, "bm25_top_k": 40,
            "candidate_cap": 240, "rerank_top_k": 30,
            "embedding_dim": 3072,
        })

    def test_invalid_settings_rejected(self):
        for kwargs in ({"sessions_per_tree": 0}, {"dense_top_k": -1},
                       {"candidate_cap": 501}, {"rerank_top_k": 241},
                       {"summary_top_k": 0, "dense_top_k": 0, "bm25_top_k": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MemoryProtocol(**kwargs)

    def test_cache_changes_only_with_construction_protocol(self):
        stack = ModelStack.for_provider("gemini")
        base = run._memory_fingerprint(item(), stack)
        self.assertEqual(base, run._memory_fingerprint(
            item(), stack, MemoryProtocol(rerank_top_k=20)))
        self.assertEqual(base, run._memory_fingerprint(
            item(), stack, MemoryProtocol(summary_top_k=0, candidate_cap=100)))
        self.assertNotEqual(base, run._memory_fingerprint(
            item(), stack, MemoryProtocol(sessions_per_tree=1)))

    def test_state_rejects_changed_protocol(self):
        source = LongMemEvalMGTM(run._OfflineClients())
        target = LongMemEvalMGTM(run._OfflineClients(), MemoryProtocol(rerank_top_k=20))
        with self.assertRaisesRegex(ValueError, "different retrieval protocol"):
            target.load_state_dict(source.state_dict())

    def test_explicit_retrieval_override_keeps_new_settings(self):
        source = LongMemEvalMGTM(run._OfflineClients())
        source.ingest(run._sessions(item()))
        target = LongMemEvalMGTM(run._OfflineClients(), MemoryProtocol(rerank_top_k=1))
        target.load_state_dict(source.state_dict(), allow_retrieval_override=True)
        self.assertEqual(target.protocol.rerank_top_k, 1)
        self.assertEqual(target.search(item()["question"]).count("  - "), 1)
        changed_grouping = LongMemEvalMGTM(
            run._OfflineClients(), MemoryProtocol(sessions_per_tree=1))
        with self.assertRaisesRegex(ValueError, "construction protocol"):
            changed_grouping.load_state_dict(source.state_dict(), allow_retrieval_override=True)

    def test_channel_zero_and_k_are_respected(self):
        memory = LongMemEvalMGTM(
            run._OfflineClients(),
            MemoryProtocol(summary_top_k=0, dense_top_k=2, bm25_top_k=0,
                           candidate_cap=2, rerank_top_k=1),
        )
        memory.ingest(run._sessions(item()))
        context = memory.search(item()["question"])
        self.assertEqual(context.count("  - "), 1)
        # Removing expansion does not remove tree-aware context rendering.
        self.assertIn("[Summary]", context)

    def test_nondefault_write_size(self):
        memory = LongMemEvalMGTM(run._OfflineClients(), MemoryProtocol(sessions_per_tree=1))
        with self.assertRaises(ValueError):
            memory.ingest(run._sessions(item()) * 2)


class ResumeTests(unittest.TestCase):
    def test_retries_collapse_without_erasing_success(self):
        error = {"question_id": "q", "correct": None, "error": "timeout"}
        success = {"question_id": "q", "correct": 0, "error": ""}
        self.assertEqual(run._latest_rows([error, success, error]), [success])
        self.assertEqual(len(run._latest_rows([error, error])), 1)

    def test_errors_not_presented_as_complete_accuracy(self):
        result = run._aggregate([
            {"question_id": "q0", "question_type": "t", "correct": 1, "error": ""},
            {"question_id": "q1", "question_type": "t", "correct": None, "error": "timeout"},
        ])
        self.assertIsNone(result["overall"]["accuracy"])
        self.assertEqual(result["overall"]["scored_questions"], 1)
        self.assertEqual(result["overall"]["accuracy_lower_bound"], .5)

    def test_missing_or_mismatched_config_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            with self.assertRaises(SystemExit):
                run._check_resume_config(path, {"a": 1}, has_results=True)
            path.write_text('{"a": 2}', encoding="utf-8")
            with self.assertRaises(SystemExit):
                run._check_resume_config(path, {"a": 1}, has_results=True)

    def test_partial_json_is_not_silently_discarded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text('{"question_id":', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "repair the log"):
                run._read_rows(path)

    def test_full_resume_retries_failure_once_and_reuses_memory(self):
        LocalClients.answer_failures = 1
        LocalClients.answer_calls = LocalClients.write_calls = 0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data.json"
            data.write_text(json.dumps([item()]), encoding="utf-8")
            output = root / "output"
            args = ["--data", str(data), "--output", str(output),
                    "--cache-dir", str(root / "cache")]
            with patch.object(run, "APIClients", LocalClients), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run.main(args), 0)
                first = json.loads((output / "summary.json").read_text())
                self.assertEqual(first["status"], "incomplete")
                self.assertIsNone(first["overall"]["accuracy"])
                self.assertEqual(run.main(args), 0)
                self.assertEqual(run.main(args), 0)  # successful run is not repeated
            rows = run._read_rows(output / "rows.jsonl")
            attempts = run._read_rows(output / "attempts.jsonl")
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(attempts), 2)
            self.assertEqual(summary["completed_question_ids"], 1)
            self.assertEqual(summary["overall"]["accuracy"], 1.0)
            self.assertEqual(LocalClients.write_calls, 1)
            self.assertEqual(LocalClients.answer_calls, 2)
            # A different retrieval run gets a distinct result directory while
            # reusing precisely the same generated memory.
            sweep_args = ["--data", str(data), "--output", str(root / "sweep"),
                          "--cache-dir", str(root / "cache"), "--top-k", "1"]
            with patch.object(run, "APIClients", LocalClients), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run.main(sweep_args), 0)
            self.assertEqual(LocalClients.write_calls, 1)
            sweep = run._read_rows(root / "sweep" / "rows.jsonl")[0]
            self.assertTrue(sweep["memory_cache_hit"])
            self.assertEqual(sweep["retrieved_context"].count("  - "), 1)
            # Changing the data in place must be rejected before API client init.
            changed = item()
            changed["answer"] = "changed answer"
            data.write_text(json.dumps([changed]), encoding="utf-8")
            with patch.object(run, "APIClients", side_effect=AssertionError("client must not be created")):
                with self.assertRaises(SystemExit):
                    run.main(args)

    def test_fail_fast_preserves_failed_row_and_summary(self):
        LocalClients.answer_failures = 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data.json"
            data.write_text(json.dumps([item(), item("q1")]), encoding="utf-8")
            output = root / "output"
            with patch.object(run, "APIClients", LocalClients), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "temporary API outage"):
                    run.main(["--data", str(data), "--output", str(output),
                              "--cache-dir", str(root / "cache"), "--fail-fast"])
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "incomplete")
            self.assertEqual(summary["unprocessed_questions"], 1)
            self.assertEqual(len(run._read_rows(output / "attempts.jsonl")), 1)


if __name__ == "__main__":
    unittest.main()
