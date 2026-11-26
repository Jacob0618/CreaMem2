"""Run the minimal MGTM LongMemEval-s reproduction pipeline."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

if __package__:
    from .clients import APIClients, ModelStack
    from .memory import (
        BM25_FACTS,
        CANDIDATE_CAP,
        DENSE_FACTS,
        EMBEDDING_DIM,
        LongMemEvalMGTM,
        MemoryProtocol,
        RERANK_TOP_K,
        TOP_SUMMARIES,
        UNITS_PER_TREE,
    )
    from .prompts import JUDGE_PROMPT, QA_SYSTEM_PROMPT, RERANK_INSTRUCTION, WRITE_PROMPT
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from clients import APIClients, ModelStack
    from memory import (
        BM25_FACTS,
        CANDIDATE_CAP,
        DENSE_FACTS,
        EMBEDDING_DIM,
        LongMemEvalMGTM,
        MemoryProtocol,
        RERANK_TOP_K,
        TOP_SUMMARIES,
        UNITS_PER_TREE,
    )
    from prompts import JUDGE_PROMPT, QA_SYSTEM_PROMPT, RERANK_INSTRUCTION, WRITE_PROMPT


REQUIRED_FIELDS = {
    "question_id",
    "question_type",
    "question",
    "answer",
    "question_date",
    "haystack_dates",
    "haystack_session_ids",
    "haystack_sessions",
}


def _sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _chunks(values: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _read_dataset(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError("LongMemEval-s data must be a JSON list")
    return [dict(row) for row in value]


def _validate_item(item: Mapping[str, Any], index: int) -> None:
    missing = sorted(REQUIRED_FIELDS - set(item))
    if missing:
        raise ValueError(f"item {index} is missing fields: {', '.join(missing)}")
    dates = item["haystack_dates"]
    session_ids = item["haystack_session_ids"]
    sessions = item["haystack_sessions"]
    if not isinstance(dates, list) or not isinstance(session_ids, list) or not isinstance(sessions, list):
        raise ValueError(f"item {index} haystack fields must be lists")
    if not (len(dates) == len(session_ids) == len(sessions)):
        raise ValueError(f"item {index} has misaligned session fields")
    if not sessions:
        raise ValueError(f"item {index} has no haystack sessions")
    for session_index, session in enumerate(sessions):
        if not isinstance(session, list):
            raise ValueError(f"item {index}, session {session_index} must be a list")
        for turn_index, turn in enumerate(session):
            if not isinstance(turn, dict) or "role" not in turn or "content" not in turn:
                raise ValueError(
                    f"item {index}, session {session_index}, turn {turn_index} "
                    "must contain role and content"
                )


def _sessions(item: Mapping[str, Any]) -> list[tuple[str, list[dict[str, Any]], str]]:
    return [
        (str(session_date), list(turns), str(session_id))
        for session_date, turns, session_id in zip(
            item["haystack_dates"],
            item["haystack_sessions"],
            item["haystack_session_ids"],
        )
    ]


def _source_hashes() -> dict[str, str]:
    """Bind resumed experiments to the implementation, not only the prompts."""
    root = Path(__file__).resolve().parent
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("run.py", "memory.py", "clients.py", "prompts.py")
    }


def _memory_fingerprint(
    item: Mapping[str, Any], stack: ModelStack,
    protocol: MemoryProtocol | None = None,
) -> str:
    protocol = protocol or MemoryProtocol()
    return _sha256(
        {
            "question_id": str(item["question_id"]),
            "sessions": _sessions(item),
            "writer": stack.writer,
            "provider": stack.provider,
            "embedding": stack.embedding,
            "write_prompt": WRITE_PROMPT,
            "construction_protocol": {
                "sessions_per_tree": protocol.sessions_per_tree,
                "embedding_dim": protocol.embedding_dim,
            },
            "memory_source_sha256": _source_hashes()["memory.py"],
            "client_source_sha256": _source_hashes()["clients.py"],
            "fact_guidance": "10-70",
        }
    )


def _save_gzip_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False)
    temporary.replace(path)


def _load_gzip_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


_USAGE_NUMERIC_FIELDS = (
    "prompt_tokens",
    "output_tokens",
    "thought_tokens",
    "calls",
)


def _usage_delta(
    after: Mapping[str, Any], before: Mapping[str, Any]
) -> dict[str, Any]:
    """Subtract two usage snapshots while retaining per-model call counts."""

    delta: dict[str, Any] = {}
    for stage in sorted(set(after) | set(before)):
        current = dict(after.get(stage, {}) or {})
        previous = dict(before.get(stage, {}) or {})
        row: dict[str, Any] = {
            field: int(current.get(field, 0) or 0)
            - int(previous.get(field, 0) or 0)
            for field in _USAGE_NUMERIC_FIELDS
        }
        current_models = dict(current.get("models", {}) or {})
        previous_models = dict(previous.get("models", {}) or {})
        row["models"] = {
            model: int(current_models.get(model, 0) or 0)
            - int(previous_models.get(model, 0) or 0)
            for model in sorted(set(current_models) | set(previous_models))
            if int(current_models.get(model, 0) or 0)
            - int(previous_models.get(model, 0) or 0)
            != 0
        }
        if any(row[field] != 0 for field in _USAGE_NUMERIC_FIELDS) or row["models"]:
            delta[stage] = row
    return delta


def _merge_stage_usage(*snapshots: Mapping[str, Any]) -> dict[str, Any]:
    """Add stage-level usage objects from cached and live execution."""

    merged: dict[str, Any] = {}
    for snapshot in snapshots:
        for stage, raw_row in snapshot.items():
            row = dict(raw_row or {})
            target = merged.setdefault(
                stage,
                {
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "thought_tokens": 0,
                    "calls": 0,
                    "models": {},
                },
            )
            for field in _USAGE_NUMERIC_FIELDS:
                target[field] += int(row.get(field, 0) or 0)
            for model, calls in dict(row.get("models", {}) or {}).items():
                target["models"][str(model)] = (
                    int(target["models"].get(str(model), 0)) + int(calls or 0)
                )
    return merged


def _aggregate_usage_ledger(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Combine resumable per-question ledgers without hiding missing history."""

    provider_totals: dict[str, dict[str, Any]] = {}
    complete_rows = 0
    incomplete_rows = 0
    missing_rows = 0
    for row in rows:
        payload = row.get("usage_delta")
        if not isinstance(payload, Mapping):
            missing_rows += 1
            continue
        provider = str(payload.get("provider") or row.get("provider") or "unknown")
        stages = payload.get("stages")
        if not isinstance(stages, Mapping):
            # Accept an early stage-only schema while marking its provenance.
            stages = {
                key: value
                for key, value in payload.items()
                if key not in {"provider", "complete", "incomplete_reason"}
            }
        provider_totals[provider] = _merge_stage_usage(
            provider_totals.get(provider, {}), stages
        )
        if payload.get("complete") is True:
            complete_rows += 1
        else:
            incomplete_rows += 1

    if not rows or (missing_rows == len(rows)):
        status = "unknown"
    elif missing_rows or incomplete_rows:
        status = "partial"
    else:
        status = "complete"
    note = (
        "Totals include every completed row."
        if status == "complete"
        else "Known totals exclude missing or unavailable historical usage; do not "
        "interpret them as complete-run token totals."
    )
    return {
        "status": status,
        "rows": len(rows),
        "complete_rows": complete_rows,
        "incomplete_rows": incomplete_rows,
        "missing_rows": missing_rows,
        "provider_totals": provider_totals,
        "note": note,
    }


def _build_or_load_memory(
    item: Mapping[str, Any],
    clients: APIClients,
    cache_dir: Path,
    *,
    rebuild: bool,
    protocol: MemoryProtocol | None = None,
) -> tuple[LongMemEvalMGTM, bool, dict[str, Any] | None, bool]:
    protocol = protocol or MemoryProtocol()
    fingerprint = _memory_fingerprint(item, clients.stack, protocol)
    cache_path = (
        cache_dir
        / "memory"
        / clients.stack.provider
        / f"{str(item['question_id'])}_{fingerprint[:16]}.json.gz"
    )
    memory = LongMemEvalMGTM(clients, protocol)
    if cache_path.exists() and not rebuild:
        cached = _load_gzip_json(cache_path)
        if isinstance(cached, Mapping) and cached.get("cache_version") == 2:
            memory.load_state_dict(cached["memory_state"], allow_retrieval_override=True)
            build_usage = cached.get("build_usage")
            build_usage_known = isinstance(build_usage, Mapping)
            return (
                memory,
                True,
                dict(build_usage) if build_usage_known else None,
                build_usage_known,
            )
        # Version-1 caches contain the memory state but no token provenance.
        memory.load_state_dict(cached, allow_retrieval_override=True)
        return memory, True, None, False
    before_build = clients.usage.snapshot()
    sessions = _sessions(item)
    for block in _chunks(sessions, protocol.sessions_per_tree):
        memory.ingest(block)
    build_usage = _usage_delta(clients.usage.snapshot(), before_build)
    _save_gzip_json(
        cache_path,
        {
            "cache_version": 2,
            "memory_state": memory.state_dict(),
            "build_usage": build_usage,
        },
    )
    return memory, False, build_usage, True


def _answer(
    clients: APIClients,
    context: str,
    question: str,
    question_date: str,
) -> str:
    system = QA_SYSTEM_PROMPT.format(
        context=context,
        qdate=question_date,
        question=question,
    )
    return clients.generate(
        question,
        model=clients.stack.answerer,
        tag="read",
        system=system,
        max_tokens=500,
    ).strip()


def _judge(
    clients: APIClients,
    question: str,
    reference: str,
    predicted: str,
) -> tuple[int, str]:
    prompt = JUDGE_PROMPT.format(
        question=question,
        reference=reference,
        predicted=predicted,
    )
    last_output = ""
    for attempt in range(5):
        last_output = clients.generate(
            prompt,
            model=clients.stack.judge,
            tag="judge",
            max_tokens=min(3200, 200 * (2**attempt)),
        ).strip()
        tags = re.findall(r"\[\[(yes|no)\]\]", last_output.lower())
        if len(tags) == 1:
            return int(tags[0] == "yes"), last_output
    raise RuntimeError(f"judge did not return one binary tag: {last_output[:200]}")


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[str(row["question_type"])].append(row)

    def metrics(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        successful = [row for row in group if not row.get("error")]
        correct = sum(int(row.get("correct", 0) or 0) for row in successful)
        errors = len(group) - len(successful)
        return {
            "questions": len(group),
            "scored_questions": len(successful),
            "errors": errors,
            "correct": correct,
            # Do not silently treat an API failure as an incorrect model answer,
            # or report success-only accuracy as a completed benchmark score.
            "accuracy": correct / len(group) if group and not errors else None,
            "accuracy_on_scored_questions": (
                correct / len(successful) if successful else None
            ),
            "accuracy_lower_bound": correct / len(group) if group else None,
        }

    return {
        "overall": metrics(rows),
        "by_question_type": {
            key: metrics(value) for key, value in sorted(by_type.items())
        },
    }


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path.name}:{line_number}; preserve and repair the log before resuming") from exc
        if not isinstance(row, dict) or "question_id" not in row:
            raise ValueError(f"missing question_id at {path.name}:{line_number}")
        rows.append(row)
    return rows


def _latest_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One result per question; a later failed retry cannot erase a success."""
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row["question_id"])
        previous = by_id.get(key)
        if previous is None or previous.get("error") or not row.get("error"):
            by_id[key] = dict(row)
    return list(by_id.values())


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _check_resume_config(
    config_path: Path, config: Mapping[str, Any], *, has_results: bool,
) -> None:
    if not has_results:
        return
    if not config_path.exists():
        raise SystemExit("existing results have no config.json; use a new output directory")
    previous = json.loads(config_path.read_text(encoding="utf-8"))
    if previous != config:
        raise SystemExit(
            "existing output uses a different or legacy configuration; choose a new "
            "--output directory (recommended) or explicitly pass --overwrite"
        )


class _OfflineClients:
    """Deterministic stand-in used only by ``--validate-only``."""

    def __init__(self) -> None:
        self.stack = ModelStack.for_provider("gemini")
        self.usage = SimpleNamespace(snapshot=lambda: {})

    def generate(self, prompt: str, **kwargs: Any) -> str:
        del kwargs
        if "Output STRICT JSON" in prompt:
            return json.dumps(
                {
                    "batch_summary": "The user discussed a project deadline and a run.",
                    "atomic_facts": [
                        "The user finished the project on Friday (said on 2025-05-28).",
                        "The user went running after finishing the project (said on 2025-05-28).",
                    ],
                }
            )
        return "[[yes]]"

    @staticmethod
    def embed(texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(str(text).encode("utf-8")).digest()
            vector = [0.0] * EMBEDDING_DIM
            for index, value in enumerate(digest):
                vector[index] = (value - 127.5) / 127.5
            vectors.append(vector)
        return vectors

    @staticmethod
    def rerank(
        query: str, documents: Sequence[str], instruction: str
    ) -> list[float]:
        del instruction
        query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [
            float(len(query_tokens & set(re.findall(r"[a-z0-9]+", doc.lower()))))
            for doc in documents
        ]


def _validate_only(data_path: Path | None) -> dict[str, Any]:
    checked_items = 0
    if data_path is not None:
        data = _read_dataset(data_path)
        for index, item in enumerate(data):
            _validate_item(item, index)
        checked_items = len(data)

    synthetic_sessions = [
        (
            "2025-05-28",
            [
                {"role": "user", "content": "The project deadline is Friday."},
                {"role": "assistant", "content": "I will remember that."},
            ],
            "s0",
        ),
        (
            "2025-05-28",
            [{"role": "user", "content": "I finished the project."}],
            "s1",
        ),
        (
            "2025-05-28",
            [{"role": "user", "content": "I went running afterwards."}],
            "s2",
        ),
    ]
    memory = LongMemEvalMGTM(_OfflineClients())  # type: ignore[arg-type]
    memory.ingest(synthetic_sessions)
    context = memory.search("What did the user do after the project?")
    assert "[Summary]" in context
    assert memory.stats["trees"] == 1
    assert memory.stats["facts"] == 2
    assert len(memory.summaries[0]["embedding"]) == EMBEDDING_DIM
    assert (
        TOP_SUMMARIES,
        DENSE_FACTS,
        BM25_FACTS,
        CANDIDATE_CAP,
        RERANK_TOP_K,
    ) == (20, 40, 40, 240, 30)
    QA_SYSTEM_PROMPT.format(context="x", qdate="2025-01-01", question="q")
    JUDGE_PROMPT.format(question="q", reference="a", predicted="p")
    WRITE_PROMPT.format(unit_count=3, unit_label="sessions", batch="x")
    synthetic_resumed_rows = [
        {
            "provider": "gemini",
            "usage_delta": {
                "provider": "gemini",
                "complete": True,
                "incomplete_reason": "",
                "stages": {
                    "write": {
                        "prompt_tokens": 100,
                        "output_tokens": 20,
                        "thought_tokens": 0,
                        "calls": 1,
                        "models": {"gemini-2.5-flash": 1},
                    },
                    "read": {
                        "prompt_tokens": 40,
                        "output_tokens": 10,
                        "thought_tokens": 0,
                        "calls": 1,
                        "models": {"gemini-2.5-flash": 1},
                    },
                },
            },
        },
        {
            "provider": "gemini",
            "usage_delta": {
                "provider": "gemini",
                "complete": True,
                "incomplete_reason": "",
                "stages": {
                    "write": {
                        "prompt_tokens": 200,
                        "output_tokens": 30,
                        "thought_tokens": 0,
                        "calls": 2,
                        "models": {"gemini-2.5-flash": 2},
                    },
                    "judge": {
                        "prompt_tokens": 50,
                        "output_tokens": 2,
                        "thought_tokens": 0,
                        "calls": 1,
                        "models": {"gemini-3-flash-preview": 1},
                    },
                },
            },
        },
    ]
    resumed_ledger = _aggregate_usage_ledger(synthetic_resumed_rows)
    assert resumed_ledger["status"] == "complete"
    assert (
        resumed_ledger["provider_totals"]["gemini"]["write"]["prompt_tokens"]
        == 300
    )
    legacy_ledger = _aggregate_usage_ledger(
        [*synthetic_resumed_rows, {"provider": "gemini"}]
    )
    assert legacy_ledger["status"] == "partial"
    assert legacy_ledger["missing_rows"] == 1
    return {
        "status": "ok",
        "dataset_items_checked": checked_items,
        "offline_tree_nodes": 1 + memory.stats["facts"],
        "protocol": {
            "sessions_per_tree": UNITS_PER_TREE,
            "fact_guidance": "10-70 (soft)",
            "channels": [TOP_SUMMARIES, DENSE_FACTS, BM25_FACTS],
            "candidate_cap": CANDIDATE_CAP,
            "rerank_top_k": RERANK_TOP_K,
            "embedding_model": "gemini-embedding-001",
            "embedding_dim": EMBEDDING_DIM,
        },
        "prompt_sha256": {
            "writer": _sha256(WRITE_PROMPT),
            "qa": _sha256(QA_SYSTEM_PROMPT),
            "judge": _sha256(JUDGE_PROMPT),
            "rerank": _sha256(RERANK_INSTRUCTION),
        },
        "resume_ledger_check": {
            "complete_status": resumed_ledger["status"],
            "combined_write_prompt_tokens": resumed_ledger["provider_totals"]
            ["gemini"]["write"]["prompt_tokens"],
            "legacy_status": legacy_ledger["status"],
            "legacy_missing_rows": legacy_ledger["missing_rows"],
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproduce MGTM on LongMemEval-s with explicit artifact paths."
    )
    parser.add_argument("--data", type=Path, help="path to longmemeval_s.json")
    parser.add_argument("--output", type=Path, help="directory for rows and summary")
    parser.add_argument("--cache-dir", type=Path, help="embedding, rerank, and memory cache")
    parser.add_argument("--provider", choices=("gemini", "deepseek"), default="gemini")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--smoke", action="store_true", help="run one dataset item")
    parser.add_argument("--validate-only", action="store_true", help="offline static smoke")
    parser.add_argument("--rebuild-memory", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="discard existing rows")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--writer-model")
    parser.add_argument("--answer-model")
    parser.add_argument("--judge-model")
    parser.add_argument("--sessions-per-tree", type=int, default=UNITS_PER_TREE)
    parser.add_argument("--summary-top-k", type=int, default=TOP_SUMMARIES)
    parser.add_argument("--dense-top-k", type=int, default=DENSE_FACTS)
    parser.add_argument("--bm25-top-k", type=int, default=BM25_FACTS)
    parser.add_argument("--candidate-cap", type=int, default=CANDIDATE_CAP)
    parser.add_argument("--top-k", type=int, default=RERANK_TOP_K)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        raise SystemExit("--offset must be non-negative and --limit must be positive")
    try:
        protocol = MemoryProtocol(
            sessions_per_tree=args.sessions_per_tree,
            summary_top_k=args.summary_top_k,
            dense_top_k=args.dense_top_k,
            bm25_top_k=args.bm25_top_k,
            candidate_cap=args.candidate_cap,
            rerank_top_k=args.top_k,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.validate_only:
        report = _validate_only(args.data.resolve() if args.data else None)
        report["requested_protocol"] = protocol.as_dict()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    if args.data is None or args.output is None or args.cache_dir is None:
        raise SystemExit("live runs require --data, --output, and --cache-dir")

    data_path = args.data.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    data = _read_dataset(data_path)
    for index, item in enumerate(data):
        _validate_item(item, index)
    if len({str(item["question_id"]) for item in data}) != len(data):
        raise SystemExit("dataset contains duplicate question_id values")
    selected = data[args.offset :]
    if args.limit is not None:
        selected = selected[: args.limit]
    if args.smoke:
        selected = selected[:1]
    if not selected:
        raise SystemExit("the selected dataset slice is empty")

    base_stack = ModelStack.for_provider(args.provider)
    stack = ModelStack(
        provider=base_stack.provider,
        writer=args.writer_model or base_stack.writer,
        answerer=args.answer_model or base_stack.answerer,
        judge=args.judge_model or base_stack.judge,
        embedding=base_stack.embedding,
        reranker=base_stack.reranker,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / "rows.jsonl"
    attempts_path = output_dir / "attempts.jsonl"

    config = {
        "dataset": str(data_path),
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "source_sha256": _source_hashes(),
        "runner_schema": 2,
        "provider": stack.provider,
        "models": {
            "writer": stack.writer,
            "answerer": stack.answerer,
            "judge": stack.judge,
            "embedding": stack.embedding,
            "reranker": stack.reranker,
        },
        "protocol": {
            **protocol.as_dict(),
            "fact_guidance": "10-70 (soft; facts are not padded or truncated)",
        },
        "prompt_sha256": {
            "writer": _sha256(WRITE_PROMPT),
            "qa": _sha256(QA_SYSTEM_PROMPT),
            "judge": _sha256(JUDGE_PROMPT),
            "rerank": _sha256(RERANK_INSTRUCTION),
        },
        "slice": {"offset": args.offset, "items": len(selected)},
    }
    config_path = output_dir / "config.json"
    if not args.overwrite:
        _check_resume_config(
            config_path, config,
            has_results=rows_path.exists() or attempts_path.exists(),
        )
    # Validate configuration before loading credentials or making any calls.
    clients = APIClients(cache_dir, stack)
    if args.overwrite:
        _write_rows(rows_path, [])
        _write_rows(attempts_path, [])
    existing = _latest_rows([*_read_rows(rows_path), *_read_rows(attempts_path)])
    selected_ids = {str(item["question_id"]) for item in selected}
    if any(str(row["question_id"]) not in selected_ids for row in existing):
        raise SystemExit("existing results contain questions outside the configured slice")
    completed = {str(row["question_id"]) for row in existing if not row.get("error")}
    if existing and not attempts_path.exists():
        _write_rows(attempts_path, existing)
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    new_rows: list[dict[str, Any]] = []
    fatal_error: Exception | None = None
    for position, item in enumerate(selected, start=1):
        question_id = str(item["question_id"])
        if question_id in completed:
            print(f"[{position}/{len(selected)}] {question_id}: already complete")
            continue
        usage_before_question = clients.usage.snapshot()
        memory_cache_hit = False
        cached_build_usage: dict[str, Any] | None = None
        cached_build_usage_known = True
        failure: Exception | None = None
        try:
            (
                memory,
                memory_cache_hit,
                cached_build_usage,
                cached_build_usage_known,
            ) = _build_or_load_memory(
                item, clients, cache_dir, rebuild=args.rebuild_memory, protocol=protocol
            )
            question = str(item["question"])
            context = memory.search(question)
            response = _answer(
                clients, context, question, str(item["question_date"])
            )
            correct, judge_output = _judge(
                clients, question, str(item["answer"]), response
            )
            row = {
                "question_id": question_id,
                "provider": stack.provider,
                "question_type": str(item["question_type"]),
                "is_abstention": question_id.endswith("_abs"),
                "question": question,
                "question_date": str(item["question_date"]),
                "reference": str(item["answer"]),
                "response": response,
                "judge_output": judge_output,
                "correct": correct,
                "retrieved_context": context,
                "retrieved_characters": len(context),
                "sessions": len(item["haystack_sessions"]),
                "memory_cache_hit": memory_cache_hit,
                "memory_stats": memory.stats,
                "error": "",
            }
        except Exception as exc:
            row = {
                "question_id": question_id,
                "provider": stack.provider,
                "question_type": str(item["question_type"]),
                "is_abstention": question_id.endswith("_abs"),
                "question": str(item["question"]),
                "question_date": str(item["question_date"]),
                "reference": str(item["answer"]),
                "response": "",
                "judge_output": "",
                "correct": None,
                "retrieved_context": "",
                "retrieved_characters": 0,
                "sessions": len(item["haystack_sessions"]),
                "memory_cache_hit": False,
                "memory_stats": {},
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            }
            failure = exc
        live_usage = _usage_delta(clients.usage.snapshot(), usage_before_question)
        usage_complete = True
        incomplete_reason = ""
        if memory_cache_hit:
            if cached_build_usage_known and cached_build_usage is not None:
                row_usage = _merge_stage_usage(cached_build_usage, live_usage)
            else:
                row_usage = live_usage
                usage_complete = False
                incomplete_reason = (
                    "memory was loaded from a legacy cache without write-stage usage"
                )
        else:
            row_usage = live_usage
        if row.get("error"):
            usage_complete = False
            incomplete_reason = "question failed; failed requests may not expose usage"
        row["usage_delta"] = {
            "provider": stack.provider,
            "complete": usage_complete,
            "incomplete_reason": incomplete_reason,
            "stages": row_usage,
        }
        row["live_usage_delta"] = {
            "provider": stack.provider,
            "complete": not bool(row.get("error")),
            "incomplete_reason": "failed requests may not expose usage" if row.get("error") else "",
            "stages": live_usage,
        }
        with attempts_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        new_rows.append(row)
        _write_rows(rows_path, _latest_rows([*existing, *new_rows]))
        print(
            f"[{position}/{len(selected)}] {question_id}: "
            f"correct={row['correct']} error={bool(row['error'])}",
            flush=True,
        )
        if failure is not None and args.fail_fast:
            fatal_error = failure
            break

    all_rows = _latest_rows([*existing, *new_rows])
    _write_rows(rows_path, all_rows)
    attempts = _read_rows(attempts_path)
    summary = {
        **_aggregate(all_rows),
        "status": "incomplete" if any(row.get("error") for row in all_rows) else "complete",
        "completed_question_ids": sum(not bool(row.get("error")) for row in all_rows),
        "unprocessed_questions": len(selected) - len(all_rows),
        "errors": sum(bool(row.get("error")) for row in all_rows),
        "usage_ledger": _aggregate_usage_ledger(all_rows),
        "attempt_usage_ledger": _aggregate_usage_ledger([
            {"provider": row.get("provider"), "usage_delta": row.get("live_usage_delta")}
            for row in attempts
        ]),
        "usage_scope": "usage_ledger describes final per-question workloads including reused build costs; attempt_usage_ledger records known live generative usage, not a complete API bill",
        "config": config,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary["overall"], indent=2))
    if fatal_error is not None:
        raise fatal_error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
