"""Offline LoCoMo regression tests: no credentials, networks or paid calls."""
from __future__ import annotations

import ast
import copy
import json
import io
import pickle
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path

from benchmarks.locomo import run
from benchmarks.locomo.prompts import WRITE_PROMPT, QA_PROMPT, JUDGE_PROMPT
from experiments.common import BM25Index
from research_loop.build_tnorm2b import display_text, process
from benchmarks.longmemeval.clients import UsageLedger

ROOT = Path(__file__).resolve().parents[1]


class FakeClients:
    stack = types.SimpleNamespace(writer="fake")

    def __init__(self):
        self.embedded = []
        self.reranked = []

    def generate(self, prompt, **kwargs):
        return json.dumps({"batch_summary": "Summary", "atomic_facts": [
            "Alice ran yesterday (said on 2026-07-20)"]})

    def embed(self, texts):
        self.embedded.extend(texts)
        return [[1.0, 0.0] for text in texts]

    def rerank(self, query, docs, instruction):
        self.reranked = list(docs)
        return list(reversed(range(len(docs))))


def arguments(**updates):
    values = vars(run.parser().parse_args([]))
    values.update(updates)
    return types.SimpleNamespace(**values)


def memory():
    return {"SUMMARIES": [
        {"id": 0, "text": "First", "emb": [1.0, 0.0]},
        {"id": 1, "text": "Second", "emb": [0.0, 1.0]},
    ], "FACTS": [
        {"id": 0, "parent_summary_id": 0, "text": "alpha", "emb": [1.0, 0.0]},
        {"id": 1, "parent_summary_id": 0, "text": "beta", "emb": [0.8, 0.2]},
        {"id": 2, "parent_summary_id": 1, "text": "needle", "emb": [0.0, 1.0]},
    ]}


class LoCoMoTests(unittest.TestCase):
    def test_official_category_mapping(self):
        self.assertEqual(run.CATEGORY_MAP, {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"})

    def test_writer_and_qa_prompt_parity(self):
        def literal(path, name):
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8-sig"))
            node = next(node for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets))
            return ast.literal_eval(node.value)
        self.assertEqual(WRITE_PROMPT, literal("experiments/round3_camp_a_mgtm.py", "INGEST_PROMPT"))
        self.assertEqual(QA_PROMPT, literal("harness.py", "MEMGAS_PROMPT"))
        self.assertIn("[[yes]]", JUDGE_PROMPT)

    def test_group_shuffle_is_size_and_source_preserving(self):
        ordered = run.group_indices(45, 20, "chronological", 7)
        shuffled = run.group_indices(45, 20, "shuffled", 7)
        self.assertEqual(sorted(map(len, ordered)), sorted(map(len, shuffled)))
        self.assertEqual(sorted(index for group in shuffled for index in group), list(range(45)))
        self.assertTrue(all(group == sorted(group) for group in shuffled))
        self.assertNotEqual(ordered, shuffled)
        self.assertEqual(shuffled, run.group_indices(45, 20, "shuffled", 7))
        self.assertNotEqual(shuffled, run.group_indices(45, 20, "shuffled", 7, "another-conversation"))
        self.assertEqual(shuffled, sorted(shuffled, key=lambda group: (group[len(group) // 2], group[0], len(group))))

    def test_temporal_annotation_idempotent(self):
        raw = "Alice ran yesterday (said on 2026-07-20)"
        shown = display_text(raw)
        self.assertIn("yesterday=2026-07-19", shown)
        self.assertEqual(display_text(shown), shown)
        self.assertEqual(display_text("An undated event yesterday"), "An undated event yesterday")

    def test_raw_vectors_not_reembedded(self):
        clients = FakeClients()
        built = run.build_memory([{"timestamp": "2026-07-20", "speaker": "Alice", "text": "Yesterday"}],
                                 [[0]], clients, arguments())
        fact = built["FACTS"][0]
        self.assertNotEqual(fact["raw_text"], fact["text"])
        self.assertEqual(clients.embedded, ["Summary", fact["raw_text"]])
        legacy_clients = FakeClients()
        run.build_memory([{"timestamp": "2026-07-20", "speaker": "Alice", "text": "Yesterday"}],
                         [[0]], legacy_clients, arguments(temporal_mode="legacy-reembed"))
        self.assertEqual(legacy_clients.embedded[-1], fact["text"])

    def test_tnorm2b_pickle_preserves_vectors(self):
        raw = {"FACTS": [{"text": "Alice ran yesterday (said on 2026-07-20)", "emb": [0.2, 0.8]}]}
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / "raw.pkl", Path(tmp) / "shown.pkl"
            with source.open("wb") as handle:
                pickle.dump(raw, handle)
            self.assertEqual(process(source, destination), (1, 1))
            with destination.open("rb") as handle:
                changed = pickle.load(handle)
            self.assertEqual(changed["FACTS"][0]["emb"], raw["FACTS"][0]["emb"])
            with self.assertRaises(FileExistsError):
                process(source, destination)

    def test_parent_order_follows_retained_facts(self):
        store = memory()
        text = run.assemble([store["FACTS"][2], store["FACTS"][0]], store["SUMMARIES"])
        self.assertLess(text.index("Second"), text.index("First"))
        self.assertNotIn("beta", text)

    def test_structural_and_direct_channels_independent(self):
        store = memory()
        args = arguments(channels="structural", top_summaries=1, no_rerank=True)
        text, trace = run.retrieve(store, "needle", FakeClients(), args)
        self.assertEqual(trace["selected_ids"], [0, 1])
        self.assertNotIn("Second", text)
        args = arguments(channels="lexical", no_rerank=True)
        text, trace = run.retrieve(store, "needle", FakeClients(), args)
        self.assertEqual(trace["selected_ids"], [2])
        self.assertIn("[Summary] Second", text)
        args.omit_parent_summaries = True
        text, trace = run.retrieve(store, "needle", FakeClients(), args)
        self.assertEqual(text, "- needle")

    def test_union_deduplicates_before_cap_and_rerank(self):
        clients = FakeClients()
        text, trace = run.retrieve(memory(), "needle", clients, arguments(candidate_cap=2, top_k=1))
        self.assertEqual(len(trace["union_ids"]), 3)
        self.assertEqual(len(trace["capped_ids"]), 2)
        self.assertEqual(len(trace["selected_ids"]), 1)
        self.assertEqual(len(clients.reranked), 2)

    def test_legacy_bm25_invalidates_same_length_and_inplace_text(self):
        # Evaluate only this function's AST: no model imports or client calls.
        tree = ast.parse((ROOT / "research_loop/arch_rerank.py").read_text(encoding="utf-8-sig"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_ensure_bm25")
        base = types.SimpleNamespace(FACTS=[{"id": 0, "text": "apple"}])
        namespace = {"base": base, "BM25Index": BM25Index, "_bm25": None,
                     "_bm25_size": -1, "_bm25_signature": None}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<isolated cache>", "exec"), namespace)
        first = namespace["_ensure_bm25"]()
        base.FACTS = [{"id": 0, "text": "banana"}]
        second = namespace["_ensure_bm25"]()
        self.assertIsNot(first, second)
        self.assertTrue(second.search("banana"))
        self.assertFalse(second.search("apple"))
        base.FACTS[0]["text"] = "coconut"
        self.assertTrue(namespace["_ensure_bm25"]().search("coconut"))

    def test_legacy_assembly_order(self):
        tree = ast.parse((ROOT / "full_locomo/ablations.py").read_text(encoding="utf-8-sig"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_assemble_tree_fragments")
        store = memory()
        namespace = {"base": types.SimpleNamespace(SUMMARIES=store["SUMMARIES"])}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<isolated assembly>", "exec"), namespace)
        text = namespace["_assemble_tree_fragments"]([store["FACTS"][2], store["FACTS"][0]], [], {0, 1})
        self.assertLess(text.index("Second"), text.index("First"))

    def test_judge_invalid_response_not_silent_failure(self):
        self.assertTrue(run.parse_judge("[[yes]]"))
        self.assertFalse(run.parse_judge("[[no]]"))
        with self.assertRaises(ValueError):
            run.parse_judge("maybe")

    def test_full_fake_pipeline_resume_and_protocol_guards(self):
        clients_created = []

        class FakeAPI(FakeClients):
            def __init__(self, cache_dir, stack):
                super().__init__()
                self.stack = stack
                self.usage = UsageLedger()
                self.calls = []
                clients_created.append(self)

            def generate(self, prompt, **kwargs):
                stage = kwargs["tag"]
                self.calls.append(stage)
                self.usage.add(stage, prompt_tokens=10, output_tokens=2, model=kwargs["model"])
                if stage == "write":
                    return super().generate(prompt, **kwargs)
                return "[[yes]]" if stage == "judge" else "Alice ran."

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "locomo.json"
            data.write_text(json.dumps([{"sample_id": "conv-test", "conversation": {
                "session_1_date_time": "2026-07-20", "session_1": [{"speaker": "Alice", "text": "I ran yesterday."}]},
                "qa": [{"question": "Who ran?", "answer": "Alice", "category": 4}]}]), encoding="utf-8")
            output = root / "output"
            argv = ["run.py", "--data", str(data), "--output", str(output), "--cache-dir", str(root / "cache")]
            with patch.object(run, "APIClients", FakeAPI), patch("sys.argv", argv), redirect_stdout(io.StringIO()):
                run.main()
                self.assertEqual(clients_created[-1].calls, ["write", "qa", "judge"])
                run.main()
                self.assertEqual(clients_created[-1].calls, [])
                metrics = json.loads((output / "metrics.json").read_text())
                self.assertEqual(metrics["single-hop"]["correct"], 1)
                self.assertEqual(metrics["answer_input_per_question"], 10)
                self.assertEqual(metrics["write_usage_including_reused_memory"]["prompt_tokens"], 10)
                self.assertEqual(json.loads((output / "current_invocation_usage.json").read_text()), {})
                with patch.object(run, "source_hashes", return_value={"changed.py": "changed"}):
                    with self.assertRaisesRegex(ValueError, "another protocol"):
                        run.main()
                (output / "protocol.json").unlink()
                with self.assertRaisesRegex(ValueError, "without protocol"):
                    run.main()


if __name__ == "__main__":
    unittest.main()
