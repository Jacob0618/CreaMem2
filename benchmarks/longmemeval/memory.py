"""Minimal MGTM memory used by the LongMemEval-s reference runner."""

from __future__ import annotations

import calendar
import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any, Mapping, Sequence

try:
    from .clients import APIClients
    from .prompts import RERANK_INSTRUCTION, WRITE_PROMPT
except ImportError:  # direct execution through run.py
    from clients import APIClients
    from prompts import RERANK_INSTRUCTION, WRITE_PROMPT


UNITS_PER_TREE = 3
TOP_SUMMARIES = 20
DENSE_FACTS = 40
BM25_FACTS = 40
CANDIDATE_CAP = 240
RERANK_TOP_K = 30
EMBEDDING_DIM = 3072


@dataclass(frozen=True)
class MemoryProtocol:
    """Explicit experiment settings; defaults retain the released protocol."""

    sessions_per_tree: int = UNITS_PER_TREE
    summary_top_k: int = TOP_SUMMARIES
    dense_top_k: int = DENSE_FACTS
    bm25_top_k: int = BM25_FACTS
    candidate_cap: int = CANDIDATE_CAP
    rerank_top_k: int = RERANK_TOP_K
    embedding_dim: int = EMBEDDING_DIM

    def __post_init__(self) -> None:
        for name in ("sessions_per_tree", "candidate_cap", "rerank_top_k"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("summary_top_k", "dense_top_k", "bm25_top_k"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if not (self.summary_top_k or self.dense_top_k or self.bm25_top_k):
            raise ValueError("at least one retrieval channel must be enabled")
        if self.candidate_cap > 500:
            raise ValueError("candidate_cap exceeds the reranker limit of 500")
        if self.rerank_top_k > self.candidate_cap:
            raise ValueError("rerank_top_k must not exceed candidate_cap")
        if self.embedding_dim != EMBEDDING_DIM:
            raise ValueError("this protocol uses native 3,072-dimensional embeddings")

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_ANCHOR_RE = re.compile(
    r"\(said on (\d{4}-\d{2}-\d{2})(?:[^)]*)\)", re.IGNORECASE
)
_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
_NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "ten": 10,
}


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text or "")]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = math.fsum(float(a) * float(b) for a, b in zip(left, right))
    norm_left = math.sqrt(math.fsum(float(value) ** 2 for value in left))
    norm_right = math.sqrt(math.fsum(float(value) ** 2 for value in right))
    if not norm_left or not norm_right:
        return 0.0
    return dot / (norm_left * norm_right)


def _add_months(anchor: date, months: int) -> date:
    index = anchor.year * 12 + anchor.month - 1 + months
    year, month_zero = divmod(index, 12)
    month = month_zero + 1
    day = min(anchor.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _add_years(anchor: date, years: int) -> date:
    year = anchor.year + years
    day = min(anchor.day, calendar.monthrange(year, anchor.month)[1])
    return date(year, anchor.month, day)


def resolve_relative_times(text: str, anchor: date) -> list[tuple[str, str]]:
    """Resolve the deterministic temporal phrase set used in evaluation."""

    output: list[tuple[str, str]] = []
    lowered = (text or "").lower()
    pattern = (
        r"(\d+|a|an|one|two|three|four|five|ten)\s+"
        r"(day|week|month|year)s?\s+ago"
    )
    for match in re.finditer(pattern, lowered):
        raw_number = match.group(1)
        number = int(raw_number) if raw_number.isdigit() else _NUMBER_WORDS[raw_number]
        unit = match.group(2)
        if unit == "day":
            resolved = anchor - timedelta(days=number)
        elif unit == "week":
            resolved = anchor - timedelta(weeks=number)
        elif unit == "month":
            resolved = _add_months(anchor, -number)
        else:
            resolved = _add_years(anchor, -number)
        rendered = str(resolved.year) if unit == "year" else resolved.isoformat()
        output.append((match.group(0), rendered))

    if "yesterday" in lowered:
        output.append(("yesterday", (anchor - timedelta(days=1)).isoformat()))
    if re.search(r"\btoday\b|this morning|this evening|this afternoon|tonight", lowered):
        output.append(("today", anchor.isoformat()))
    if "tomorrow" in lowered:
        output.append(("tomorrow", (anchor + timedelta(days=1)).isoformat()))

    for match in re.finditer(
        r"(last|next|this)\s+"
        r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
        lowered,
    ):
        relation = match.group(1)
        weekday = _WEEKDAYS[match.group(2)]
        if relation == "last":
            days = (anchor.weekday() - weekday) % 7 or 7
            resolved = anchor - timedelta(days=days)
        elif relation == "next":
            days = (weekday - anchor.weekday()) % 7 or 7
            resolved = anchor + timedelta(days=days)
        else:
            resolved = anchor + timedelta(days=weekday - anchor.weekday())
        output.append((match.group(0), resolved.isoformat()))

    if "last week" in lowered:
        output.append(("last week", f"week of {(anchor - timedelta(weeks=1)).isoformat()}"))
    if "next week" in lowered:
        output.append(("next week", f"week of {(anchor + timedelta(weeks=1)).isoformat()}"))
    if "last month" in lowered:
        output.append(("last month", _add_months(anchor, -1).strftime("%Y-%m")))
    if "next month" in lowered:
        output.append(("next month", _add_months(anchor, 1).strftime("%Y-%m")))
    if "last year" in lowered:
        output.append(("last year", str(anchor.year - 1)))
    if re.search(r"\bthis year\b", lowered):
        output.append(("this year", str(anchor.year)))
    return output


def temporal_display_text(text: str) -> tuple[str, bool]:
    """Append resolved dates for lexical retrieval without changing embeddings."""

    match = _ANCHOR_RE.search(text or "")
    if not match:
        return text, False
    try:
        anchor = date.fromisoformat(match.group(1))
    except ValueError:
        return text, False
    resolved = resolve_relative_times(text, anchor)
    if not resolved:
        return text, False
    unique: list[str] = []
    seen: set[tuple[str, str]] = set()
    for phrase, value in resolved:
        key = (phrase, value)
        if key not in seen:
            unique.append(f"{phrase} -> {value}")
            seen.add(key)
    return f"{text} [resolved: {'; '.join(unique)}]", True


def _parse_writer_json(raw: str) -> tuple[str, list[str]]:
    text = (raw or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("writer output contains no JSON object")
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("writer output must be a JSON object")
    summary = str(value.get("batch_summary") or "").strip()
    raw_facts = value.get("atomic_facts")
    if not summary:
        raise ValueError("writer output has an empty batch_summary")
    if not isinstance(raw_facts, list):
        raise ValueError("writer output atomic_facts must be a list")
    facts: list[str] = []
    for item in raw_facts:
        if isinstance(item, str):
            fact = item.strip()
        elif isinstance(item, Mapping):
            fact = next(
                (
                    str(item[key]).strip()
                    for key in ("statement", "text", "content", "fact")
                    if item.get(key)
                ),
                "",
            )
        else:
            fact = ""
        if fact:
            facts.append(fact)
    return summary, facts


class BM25Index:
    """Compact BM25 implementation with k1=1.5 and b=0.75."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.ids: list[int] = []
        self.docs: list[list[str]] = []
        self.document_frequency: Counter[str] = Counter()
        self.average_length = 0.0

    def add(self, document_id: int, text: str) -> None:
        tokens = _tokens(text)
        self.ids.append(int(document_id))
        self.docs.append(tokens)
        for token in set(tokens):
            self.document_frequency[token] += 1
        count = len(self.docs)
        self.average_length = (
            (self.average_length * (count - 1) + len(tokens)) / count
        )

    def search(self, query: str, top_k: int) -> list[int]:
        if not self.docs:
            return []
        scores = [0.0] * len(self.docs)
        count = len(self.docs)
        for term in _tokens(query):
            frequency = self.document_frequency.get(term, 0)
            if not frequency:
                continue
            inverse = math.log((count - frequency + 0.5) / (frequency + 0.5) + 1)
            for index, document in enumerate(self.docs):
                term_frequency = document.count(term)
                if not term_frequency:
                    continue
                length = len(document)
                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * length / max(self.average_length, 1.0)
                )
                scores[index] += inverse * term_frequency * (self.k1 + 1) / denominator
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [self.ids[index] for index in ranked[:top_k] if scores[index] > 0]


class LongMemEvalMGTM:
    """Two-level memory with the frozen LongMemEval-s retrieval protocol."""

    def __init__(
        self, clients: APIClients, protocol: MemoryProtocol | None = None
    ) -> None:
        self.clients = clients
        self.protocol = protocol or MemoryProtocol()
        self.summaries: list[dict[str, Any]] = []
        self.facts: list[dict[str, Any]] = []
        self._bm25: BM25Index | None = None
        self.stats: dict[str, int] = {
            "writer_calls": 0,
            "writer_retries": 0,
            "trees": 0,
            "facts": 0,
            "search_calls": 0,
        }

    @staticmethod
    def render_sessions(
        sessions: Sequence[tuple[str, Sequence[Mapping[str, Any]], str]],
    ) -> str:
        lines: list[str] = []
        for session_date, turns, session_id in sessions:
            lines.append(f"[Session {session_id} at {session_date}]")
            for turn in turns:
                speaker = "User" if str(turn.get("role", "user")) == "user" else "Assistant"
                lines.append(f"{speaker}: {turn.get('content', '')}")
        return "\n".join(lines)

    def ingest(
        self,
        sessions: Sequence[tuple[str, Sequence[Mapping[str, Any]], str]],
    ) -> None:
        if not sessions or len(sessions) > self.protocol.sessions_per_tree:
            raise ValueError("write size must be between one and sessions_per_tree")
        label = "session" if len(sessions) == 1 else "sessions"
        prompt = WRITE_PROMPT.format(
            unit_count=len(sessions),
            unit_label=label,
            batch=self.render_sessions(sessions),
        )
        last_error = "unknown writer error"
        for attempt in range(3):
            self.stats["writer_calls"] += 1
            if attempt:
                self.stats["writer_retries"] += 1
            try:
                raw = self.clients.generate(
                    prompt,
                    model=self.clients.stack.writer,
                    tag="write",
                    max_tokens=8192,
                    json_mode=True,
                )
                summary, facts = _parse_writer_json(raw)
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < 2:
                    time.sleep(3.0 * (attempt + 1))
        else:
            raise RuntimeError(f"writer failed after three attempts: {last_error}")

        vectors = self.clients.embed([summary, *facts])
        if any(len(vector) != EMBEDDING_DIM for vector in vectors):
            raise RuntimeError("all stored vectors must have 3,072 dimensions")
        summary_id = len(self.summaries)
        first_fact = len(self.facts)
        metadata = {
            "session_ids": [str(session[2]) for session in sessions],
            "session_dates": [str(session[0]) for session in sessions],
            "unit_count": len(sessions),
        }
        self.summaries.append(
            {
                "id": summary_id,
                "text": summary,
                "embedding": vectors[0],
                "fact_ids": list(range(first_fact, first_fact + len(facts))),
                "metadata": metadata,
            }
        )
        for offset, (fact, vector) in enumerate(zip(facts, vectors[1:])):
            display, grounded = temporal_display_text(fact)
            self.facts.append(
                {
                    "id": first_fact + offset,
                    "parent_id": summary_id,
                    "text": fact,
                    "display_text": display,
                    "embedding": vector,
                    "temporally_grounded": grounded,
                }
            )
        self.stats["trees"] += 1
        self.stats["facts"] += len(facts)
        self._bm25 = None

    def _ensure_bm25(self) -> BM25Index:
        if self._bm25 is None:
            index = BM25Index()
            for fact in self.facts:
                index.add(fact["id"], fact["display_text"])
            self._bm25 = index
        return self._bm25

    @staticmethod
    def _top_dense(
        rows: Sequence[Mapping[str, Any]],
        query_vector: Sequence[float],
        top_k: int,
    ) -> list[Mapping[str, Any]]:
        return sorted(
            rows,
            key=lambda row: _cosine(query_vector, row["embedding"]),
            reverse=True,
        )[:top_k]

    def search(self, question: str) -> str:
        self.stats["search_calls"] += 1
        if not self.facts:
            return ""
        query_vector = self.clients.embed([question])[0]
        summaries = self._top_dense(
            self.summaries, query_vector, self.protocol.summary_top_k
        )
        structural_ids = {
            fact_id for summary in summaries for fact_id in summary["fact_ids"]
        }
        dense_ids = {
            int(fact["id"])
            for fact in self._top_dense(self.facts, query_vector, self.protocol.dense_top_k)
        }
        lexical_ids = set(self._ensure_bm25().search(question, self.protocol.bm25_top_k))
        union = structural_ids | dense_ids | lexical_ids
        candidates = [fact for fact in self.facts if fact["id"] in union]
        candidates.sort(
            key=lambda fact: _cosine(query_vector, fact["embedding"]), reverse=True
        )
        candidates = candidates[:self.protocol.candidate_cap]
        if not candidates:
            return ""
        scores = self.clients.rerank(
            question,
            [fact["display_text"] for fact in candidates],
            RERANK_INSTRUCTION,
        )
        if len(scores) != len(candidates):
            raise RuntimeError("reranker score count does not match candidate count")
        selected = [
            fact
            for _, fact in sorted(
                zip(scores, candidates), key=lambda pair: pair[0], reverse=True
            )[:self.protocol.rerank_top_k]
        ]
        summaries_by_id = {summary["id"]: summary for summary in self.summaries}
        parent_order: list[int] = []
        children: dict[int, list[str]] = {}
        for fact in selected:
            parent = int(fact["parent_id"])
            if parent not in children:
                parent_order.append(parent)
                children[parent] = []
            children[parent].append(str(fact["display_text"]))
        lines: list[str] = []
        for parent in parent_order:
            lines.append(f"[Summary] {summaries_by_id[parent]['text']}")
            lines.extend(f"  - {fact}" for fact in children[parent])
        return "\n".join(lines)

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "protocol": self.protocol.as_dict(),
            "summaries": self.summaries,
            "facts": self.facts,
            "stats": self.stats,
        }

    def load_state_dict(
        self, state: Mapping[str, Any], *, allow_retrieval_override: bool = False
    ) -> None:
        protocol = dict(state.get("protocol", {}))
        expected = self.state_dict()["protocol"]
        if allow_retrieval_override:
            # Retrieval controls do not change the already-written forest.
            # Keep this instance's retrieval settings, but never reuse a forest
            # built with different grouping or embedding dimensions.
            build_fields = ("sessions_per_tree", "embedding_dim")
            if any(protocol.get(key) != expected[key] for key in build_fields):
                raise ValueError("cached memory uses a different construction protocol")
        elif protocol != expected:
            raise ValueError("cached memory uses a different retrieval protocol")
        self.summaries = list(state.get("summaries", []))
        self.facts = list(state.get("facts", []))
        self.stats.update({key: int(value) for key, value in state.get("stats", {}).items()})
        summary_ids = {int(summary["id"]) for summary in self.summaries}
        if any(int(fact["parent_id"]) not in summary_ids for fact in self.facts):
            raise ValueError("cached memory contains an invalid parent reference")
        self._bm25 = None


__all__ = [
    "BM25_FACTS",
    "CANDIDATE_CAP",
    "DENSE_FACTS",
    "EMBEDDING_DIM",
    "LongMemEvalMGTM",
    "MemoryProtocol",
    "RERANK_TOP_K",
    "TOP_SUMMARIES",
    "UNITS_PER_TREE",
]
