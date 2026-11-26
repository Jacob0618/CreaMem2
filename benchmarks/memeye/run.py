"""From-scratch MGTM reference evaluation for MemEye.

The script rebuilds visual memory from raw images and dialogues. Historical
captions, trees, retrieval results, and answers are deliberately not bundled.
This is the portable reference protocol, not the historical paper-results runner.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import mimetypes
import os
import re
import string
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np

try:
    from .prompts import (
        CAPTION_CONTEXT_SUMMARY_PROMPT,
        CHILD_FACTS_PROMPT,
        IMAGE_READ_PROMPT,
        JUDGE_PROMPT,
        MCQ_QA_PROMPT,
        OPEN_QA_PROMPT,
        PARENT_SUMMARY_PROMPT,
        RERANK_INSTRUCTION,
    )
except ImportError:  # Support `python benchmarks/memeye/run.py`.
    from prompts import (
        CAPTION_CONTEXT_SUMMARY_PROMPT,
        CHILD_FACTS_PROMPT,
        IMAGE_READ_PROMPT,
        JUDGE_PROMPT,
        MCQ_QA_PROMPT,
        OPEN_QA_PROMPT,
        PARENT_SUMMARY_PROMPT,
        RERANK_INSTRUCTION,
    )


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DASHSCOPE_RERANK_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
)
ARTICLES = re.compile(r"\b(a|an|the)\s+(?=\w)")
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")
REFERENCE_PROTOCOL = "memeye-reference-v2"
USAGE_STAGES = (
    "image_caption",
    "caption_history",
    "parent_summary",
    "child_facts",
    "embedding",
    "rerank",
    "answer",
    "judge",
)


def stable_hash(*parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def text_sha256(text: str) -> str:
    """Return the literal SHA-256 digest of a released prompt."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Fingerprint image bytes so replacing a file cannot reuse stale memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def memory_source_fingerprint(rounds: list[dict[str, Any]], image_root: Path) -> str:
    images = sorted({image for row in rounds for image in row["images"]})
    image_hashes = {image: file_sha256(resolve_image(image_root, image)) for image in images}
    return stable_hash(rounds, image_hashes)


def prompt_hashes() -> dict[str, str]:
    return {
        "image": text_sha256(IMAGE_READ_PROMPT),
        "caption_history": text_sha256(CAPTION_CONTEXT_SUMMARY_PROMPT),
        "parent": text_sha256(PARENT_SUMMARY_PROMPT),
        "facts": text_sha256(CHILD_FACTS_PROMPT),
        "open_qa": text_sha256(OPEN_QA_PROMPT),
        "mcq": text_sha256(MCQ_QA_PROMPT),
        "judge": text_sha256(JUDGE_PROMPT),
        "reranker": text_sha256(RERANK_INSTRUCTION),
    }


def _mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    for method in ("model_dump", "to_dict"):
        converter = getattr(value, method, None)
        if callable(converter):
            try:
                converted = converter()
                if isinstance(converted, dict):
                    return converted
            except Exception:
                pass
    try:
        return vars(value)
    except TypeError:
        return {}


def observable_token_usage(value: Any) -> dict[str, int]:
    """Normalize only token counts explicitly reported by a provider."""
    data = _mapping(value)
    aliases = {
        "input_tokens": (
            "input_tokens",
            "prompt_tokens",
            "prompt_token_count",
            "input_token_count",
        ),
        "output_tokens": (
            "output_tokens",
            "completion_tokens",
            "candidates_token_count",
            "output_token_count",
        ),
        "total_tokens": ("total_tokens", "total_token_count"),
    }
    result: dict[str, int] = {}
    for target, names in aliases.items():
        for name in names:
            raw = data.get(name)
            if isinstance(raw, (int, float)) and raw >= 0:
                result[target] = int(raw)
                break
    return result


def textual_character_count(value: Any) -> int:
    """Count textual request content without treating image base64 as text."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        return sum(textual_character_count(item) for item in value)
    if isinstance(value, dict):
        if value.get("type") == "image_url":
            return 0
        return sum(textual_character_count(item) for item in value.values())
    return 0


class UsageLedger:
    """Thread-safe accounting of provider-observable API token usage."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stages: dict[str, dict[str, Any]] = {
            stage: {
                "api_requests": 0,
                "failed_requests": 0,
                "cache_hits": 0,
                "text_characters_submitted": 0,
                "documents_submitted": 0,
                "tokens": {field: 0 for field in TOKEN_FIELDS},
                "observations": {field: 0 for field in TOKEN_FIELDS},
            }
            for stage in USAGE_STAGES
        }

    def _row(self, stage: str) -> dict[str, Any]:
        if stage not in self._stages:
            raise ValueError(f"unknown usage stage: {stage}")
        return self._stages[stage]

    def record_api(
        self,
        stage: str,
        usage: dict[str, int],
        *,
        text_characters: int = 0,
        documents: int = 0,
    ) -> None:
        with self._lock:
            row = self._row(stage)
            row["api_requests"] += 1
            row["text_characters_submitted"] += max(0, int(text_characters))
            row["documents_submitted"] += max(0, int(documents))
            for field, value in usage.items():
                if field in TOKEN_FIELDS:
                    row["tokens"][field] += int(value)
                    row["observations"][field] += 1

    def record_failure(self, stage: str) -> None:
        with self._lock:
            self._row(stage)["failed_requests"] += 1

    def record_cache(self, stage: str) -> None:
        with self._lock:
            self._row(stage)["cache_hits"] += 1

    def export(self) -> dict[str, Any]:
        with self._lock:
            stages: dict[str, Any] = {}
            for stage, source in self._stages.items():
                requests = source["api_requests"]
                tokens = {
                    field: source["tokens"][field]
                    if source["observations"][field]
                    else None
                    for field in TOKEN_FIELDS
                }
                unavailable = [
                    field
                    for field in TOKEN_FIELDS
                    if requests and source["observations"][field] < requests
                ]
                stages[stage] = {
                    "api_requests": requests,
                    "failed_requests": source["failed_requests"],
                    "cache_hits": source["cache_hits"],
                    "text_characters_submitted": source["text_characters_submitted"],
                    "documents_submitted": source["documents_submitted"],
                    "tokens": tokens,
                    "unavailable_token_fields": unavailable,
                }
        return {
            "scope": "Provider-reported usage observed during this invocation.",
            "stages": stages,
            "notes": [
                "Null token values mean that the provider did not expose that field; no token count is estimated.",
                "Cache hits count reused cache artifacts, not reconstructed API calls; they make no API request and do not replay historical usage.",
                "Failed requests are counted separately because providers may not return usage for failed attempts.",
            ],
        }


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write checkpoints atomically; an interrupted process must not leave a
    # truncated cache file that is mistaken for a completed prediction.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(data, handle, ensure_ascii=False, indent=2)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluation_checkpoint(
    args: argparse.Namespace, task: str, fmt: str, qa: dict[str, Any],
    context: str, fact_ids: list[int], run: int,
) -> tuple[Path, dict[str, Any]]:
    """Reuse only predictions with identical inputs, prompts, and model settings."""
    image_hashes = []
    for reference in question_image_references(qa):
        path, record = resolve_question_image(args.data_root, task, reference)
        image_hashes.append((reference, file_sha256(path) if path else record["status"]))
    guard = {
        "protocol": REFERENCE_PROTOCOL,
        "implementation_sha256": file_sha256(Path(__file__)),
        "task": task, "format": fmt, "qa": qa, "context": context,
        "fact_ids": fact_ids, "run": run, "question_images": image_hashes,
        "work_model": args.work_model, "judge_model": args.judge_model,
        "work_endpoint": args.gemini_base_url, "judge_endpoint": args.judge_base_url,
        "skip_judge": args.skip_judge, "prompts": prompt_hashes(),
        "retrieval": {
            name: getattr(args, name, None)
            for name in (
                "embedding_model", "rerank_model", "summary_top_n", "dense_top_n",
                "bm25_top_n", "candidate_cap", "top_k",
            )
        },
    }
    key = stable_hash(guard)
    path = args.cache_dir / "evaluation" / task / fmt / f"{key}.json"
    if path.exists() and not getattr(args, "fresh_evaluation", False):
        cached = read_json(path)
        if cached.get("fingerprint") == key:
            return path, cached
    return path, {"fingerprint": key}


def parse_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except Exception:
        match = re.search(r"\{.*\}", text or "", re.DOTALL)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else {}
        except Exception:
            return {}


def image_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class ModelClients:
    """Lazy OpenAI-compatible clients for Gemini and the GPT judge."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self._work = None
        self._judge = None

    def work(self):
        if self._work is None:
            from openai import OpenAI

            key = os.environ.get(self.args.gemini_key_env)
            if not key:
                raise RuntimeError(f"{self.args.gemini_key_env} is not set")
            self._work = OpenAI(
                base_url=self.args.gemini_base_url,
                api_key=key,
                timeout=self.args.timeout,
            )
        return self._work

    def judge(self):
        if self._judge is None:
            from openai import OpenAI

            key = os.environ.get(self.args.judge_key_env)
            if not key:
                raise RuntimeError(f"{self.args.judge_key_env} is not set")
            self._judge = OpenAI(
                base_url=self.args.judge_base_url,
                api_key=key,
                timeout=self.args.timeout,
            )
        return self._judge

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        model: str,
        max_tokens: int,
        json_mode: bool = False,
        judge: bool = False,
    ) -> str:
        client = self.judge() if judge else self.work()
        last_error: Exception | None = None
        for attempt in range(self.args.retries):
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                }
                if not judge:
                    kwargs.update(temperature=0, reasoning_effort="none")
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                response = client.chat.completions.create(**kwargs)
                self.args.usage_ledger.record_api(
                    stage,
                    observable_token_usage(getattr(response, "usage", None)),
                    text_characters=textual_character_count(messages),
                )
                return (response.choices[0].message.content or "").strip()
            except Exception as exc:  # API errors include provider-specific subclasses.
                self.args.usage_ledger.record_failure(stage)
                last_error = exc
                if attempt + 1 < self.args.retries:
                    time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"completion failed after retries: {last_error}")


class Embedder:
    """Gemini Embedding 001 with a caller-selected disk cache."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.cache_dir = args.cache_dir / "embeddings"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = None

    def client(self):
        if self._client is None:
            from google import genai

            key = os.environ.get(self.args.gemini_key_env)
            if not key:
                raise RuntimeError(f"{self.args.gemini_key_env} is not set")
            self._client = genai.Client(api_key=key)
        return self._client

    def one(self, text: str) -> list[float]:
        key = stable_hash(self.args.embedding_model, text)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.args.usage_ledger.record_cache("embedding")
            return read_json(path)["embedding"]
        try:
            response = self.client().models.embed_content(
                model=self.args.embedding_model,
                contents=(text or " ")[:8000],
            )
        except Exception:
            self.args.usage_ledger.record_failure("embedding")
            raise
        self.args.usage_ledger.record_api(
            "embedding",
            observable_token_usage(getattr(response, "usage_metadata", None)),
            text_characters=len((text or " ")[:8000]),
        )
        vector = [float(x) for x in response.embeddings[0].values]
        write_json(path, {"model": self.args.embedding_model, "embedding": vector})
        return vector

    def many(self, texts: list[str]) -> list[list[float]]:
        return [self.one(text) for text in texts]


class BM25:
    """Small dependency-free BM25 index using k1=1.5 and b=0.75."""

    def __init__(self, rows: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.rows = rows
        self.k1 = k1
        self.b = b
        self.docs = [[x.lower() for x in TOKEN_RE.findall(row["text"])] for row in rows]
        self.df: Counter[str] = Counter()
        for doc in self.docs:
            self.df.update(set(doc))
        self.avgdl = mean([len(doc) for doc in self.docs]) if self.docs else 0.0

    def search(self, query: str, top_n: int) -> list[int]:
        if not self.docs:
            return []
        scores = [0.0] * len(self.docs)
        for term in [x.lower() for x in TOKEN_RE.findall(query)]:
            df = self.df.get(term, 0)
            if not df:
                continue
            idf = math.log((len(self.docs) - df + 0.5) / (df + 0.5) + 1)
            for index, doc in enumerate(self.docs):
                tf = doc.count(term)
                if not tf:
                    continue
                denom = tf + self.k1 * (
                    1 - self.b + self.b * len(doc) / max(self.avgdl, 1.0)
                )
                scores[index] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.rows[i]["id"] for i in ranked[:top_n] if scores[i] > 0]


class QwenReranker:
    """DashScope Qwen3-Rerank client with an explicit disk cache."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.cache_dir = args.cache_dir / "rerank"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def scores(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        if len(documents) > self.args.candidate_cap:
            raise ValueError("candidate pool exceeds the configured pre-rerank cap")
        key = stable_hash(self.args.rerank_model, RERANK_INSTRUCTION, query, documents)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            self.args.usage_ledger.record_cache("rerank")
            return read_json(path)["scores"]
        api_key = os.environ.get(self.args.rerank_key_env)
        if not api_key:
            raise RuntimeError(f"{self.args.rerank_key_env} is not set")
        body = {
            "model": self.args.rerank_model,
            "input": {"query": query, "documents": documents},
            "parameters": {
                "return_documents": False,
                "top_n": len(documents),
                "instruct": RERANK_INSTRUCTION,
            },
        }
        request = urllib.request.Request(
            DASHSCOPE_RERANK_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.args.retries):
            try:
                with urllib.request.urlopen(request, timeout=self.args.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                self.args.usage_ledger.record_api(
                    "rerank",
                    observable_token_usage(payload.get("usage")),
                    text_characters=len(query) + sum(len(item) for item in documents),
                    documents=len(documents),
                )
                scores = [0.0] * len(documents)
                for item in payload["output"]["results"]:
                    scores[int(item["index"])] = float(item["relevance_score"])
                write_json(path, {"model": self.args.rerank_model, "scores": scores})
                return scores
            except (urllib.error.URLError, KeyError, ValueError) as exc:
                self.args.usage_ledger.record_failure("rerank")
                last_error = exc
                if attempt + 1 < self.args.retries:
                    time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"reranking failed after retries: {last_error}")


def session_sort_key(session: dict[str, Any], index: int) -> tuple[Any, ...]:
    numbers = [int(x) for x in re.findall(r"\d+", str(session.get("session_id", "")))]
    return session.get("date", ""), numbers[0] if numbers else index, index


def collect_rounds(data: dict[str, Any], max_rounds: int | None = None) -> list[dict[str, Any]]:
    rounds: list[dict[str, Any]] = []
    for session_index, session in enumerate(data.get("multi_session_dialogues", [])):
        session_id = session.get("session_id", f"S{session_index + 1}")
        for round_index, item in enumerate(session.get("dialogues", []), start=1):
            images = item.get("input_image") or []
            image_ids = item.get("image_id") or []
            if not isinstance(images, list):
                images = [images]
            if not isinstance(image_ids, list):
                image_ids = [image_ids]
            rounds.append(
                {
                    "date": session.get("date", ""),
                    "session_id": session_id,
                    "round": item.get("round") or f"{session_id}:R{round_index}",
                    "user": item.get("user", ""),
                    "assistant": item.get("assistant", ""),
                    "images": images,
                    "image_ids": image_ids,
                    "_sort": (session_sort_key(session, session_index), round_index),
                }
            )
    rounds.sort(key=lambda row: row["_sort"])
    return rounds[:max_rounds] if max_rounds else rounds


def make_write_units(
    rounds: list[dict[str, Any]], max_images: int = 10, max_rounds: int = 10
) -> list[list[dict[str, Any]]]:
    """Pack complete rounds while enforcing the image limit for every tree."""
    units: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    image_count = 0
    for item in rounds:
        item_images = len(item["images"])
        if item_images > max_images:
            raise ValueError(
                f"round {item['round']} has {item_images} images; it cannot be kept intact "
                f"under max_images={max_images}"
            )
        if current and (
            image_count + item_images > max_images or len(current) >= max_rounds
        ):
            units.append(current)
            current = []
            image_count = 0
        current.append(item)
        image_count += item_images
        if image_count == max_images or len(current) == max_rounds:
            units.append(current)
            current = []
            image_count = 0
    if current:
        units.append(current)
    return units


def resolve_image(image_root: Path, relative_path: str) -> Path:
    candidates = [image_root / relative_path, image_root / Path(relative_path).name]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"image not found: {relative_path}")


def question_image_references(qa: dict[str, Any]) -> list[str]:
    raw = qa.get("question_image")
    if raw in (None, "", []):
        return []
    values = raw if isinstance(raw, list) else [raw]
    return [str(value).strip() for value in values if str(value).strip()]


def resolve_question_image(
    data_root: Path, task: str, reference: str
) -> tuple[Path | None, dict[str, str]]:
    """Resolve a QA image without exposing a machine-specific path in results."""
    normalized = Path(reference.replace("\\", "/"))
    dialog_dir = data_root / "data" / "dialog"
    image_root = data_root / "data" / "image"
    candidates: list[Path] = []
    if normalized.is_absolute():
        candidates.append(normalized)
    candidates.extend(
        [
            dialog_dir / normalized,
            data_root / normalized,
            data_root / "data" / normalized,
            image_root / normalized,
            image_root / task / normalized,
            image_root / task / normalized.name,
            image_root / normalized.name,
        ]
    )
    seen: set[str] = set()
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        if resolved.is_file():
            try:
                portable = resolved.relative_to(data_root.resolve()).as_posix()
            except ValueError:
                portable = normalized.name
            return resolved, {
                "reference": reference,
                "status": "available",
                "resolved_dataset_path": portable,
            }
    return None, {"reference": reference, "status": "missing"}


def answer_user_content(
    prompt: str, qa: dict[str, Any], task: str, data_root: Path
) -> tuple[str | list[dict[str, Any]], list[dict[str, str]]]:
    """Attach every available question image while retaining auditable status."""
    content: list[dict[str, Any]] = []
    metadata: list[dict[str, str]] = []
    for reference in question_image_references(qa):
        path, record = resolve_question_image(data_root, task, reference)
        metadata.append(record)
        if path is not None:
            content.append(
                {"type": "image_url", "image_url": {"url": image_data_uri(path)}}
            )
    if not content:
        return prompt, metadata
    content.append({"type": "text", "text": prompt})
    return content, metadata


def caption_images(
    task: str,
    rounds: list[dict[str, Any]],
    image_root: Path,
    clients: ModelClients,
    args: argparse.Namespace,
) -> dict[str, str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for item in rounds:
        for image in item["images"]:
            if image not in seen:
                seen.add(image)
                ordered.append(image)
    captions: dict[str, str] = {}
    history: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    cache_dir = args.cache_dir / "captions" / task
    cache_dir.mkdir(parents=True, exist_ok=True)
    for index, relative_path in enumerate(ordered, start=1):
        recent = history[-9:]
        raw_start = recent[0]["index"] if recent else index
        older = [item for item in summaries if item["end"] < raw_start][-2:]
        context = [
            f"Task: {task}",
            f"Current image: {relative_path}",
            f"Chronological image index: {index}/{len(ordered)}",
        ]
        if recent:
            context.append("Recent chronological captions:")
            context.extend(f"- {item['image']}: {item['caption']}" for item in recent)
        if older:
            context.append("Earlier caption-window summaries:")
            context.extend(f"- images {item['start']}-{item['end']}: {item['text']}" for item in older)
        context.append("Describe the current image for long-term memory.")
        image_path = resolve_image(image_root, relative_path)
        cache_key = stable_hash(
            REFERENCE_PROTOCOL, args.work_model, args.gemini_base_url,
            IMAGE_READ_PROMPT, file_sha256(image_path), context,
        )
        cache_path = cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            args.usage_ledger.record_cache("image_caption")
            caption = read_json(cache_path)["caption"]
        else:
            caption = clients.complete(
                [
                    {"role": "system", "content": IMAGE_READ_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_data_uri(image_path)}},
                            {"type": "text", "text": "\n".join(context)},
                        ],
                    },
                ],
                stage="image_caption",
                model=args.work_model,
                max_tokens=2400,
            )
            write_json(cache_path, {"image": relative_path, "caption": caption})
        captions[relative_path] = caption
        history.append({"index": index, "image": relative_path, "caption": caption})
        if len(history) % 10 == 0:
            window = history[-10:]
            prompt = CAPTION_CONTEXT_SUMMARY_PROMPT.format(
                window="\n\n".join(
                    f"[Image {item['index']} | {item['image']}]\n{item['caption']}"
                    for item in window
                )
            )
            summary_key = stable_hash(
                REFERENCE_PROTOCOL, args.work_model, args.gemini_base_url, prompt
            )
            summary_path = cache_dir / f"history_{summary_key}.json"
            if summary_path.exists():
                args.usage_ledger.record_cache("caption_history")
                result = read_json(summary_path)
            else:
                result = parse_json_object(
                    clients.complete(
                        [{"role": "user", "content": prompt}],
                        stage="caption_history",
                        model=args.work_model,
                        max_tokens=1400,
                        json_mode=True,
                    )
                )
                write_json(summary_path, result)
            summaries.append(
                {
                    "start": window[0]["index"],
                    "end": window[-1]["index"],
                    "text": str(result.get("caption_summary", "")).strip(),
                }
            )
        if index % 20 == 0 or index == len(ordered):
            print(f"[{task}] captioned {index}/{len(ordered)} images", flush=True)
    return captions


def render_write_unit(unit: list[dict[str, Any]], captions: dict[str, str]) -> str:
    occurrences: list[tuple[dict[str, Any], int, str]] = []
    for item in unit:
        occurrences.extend((item, i, image) for i, image in enumerate(item["images"]))
    order = {(item["round"], i, image): pos for pos, (item, i, image) in enumerate(occurrences, 1)}
    lines = ["## Chronological image order"]
    for pos, (item, i, image) in enumerate(occurrences, 1):
        image_id = item["image_ids"][i] if i < len(item["image_ids"]) else ""
        lines.append(
            f"{pos}/{len(occurrences)}: [{item['date']} | {item['session_id']} | "
            f"{item['round']}] {image} {image_id}".rstrip()
        )
    for item in unit:
        lines.append(f"\n[{item['date']} | {item['session_id']} | {item['round']}]")
        if item["user"]:
            lines.append(f"User: {item['user']}")
        if item["assistant"]:
            lines.append(f"Assistant: {item['assistant']}")
        for i, image in enumerate(item["images"]):
            image_id = item["image_ids"][i] if i < len(item["image_ids"]) else ""
            pos = order[(item["round"], i, image)]
            lines.append(
                f"Image order {pos}/{len(occurrences)}: {image} {image_id}\n"
                f"Direct visual caption: {captions[image]}".rstrip()
            )
    return "\n".join(lines)


def build_tree(
    task: str,
    rounds: list[dict[str, Any]],
    image_root: Path,
    clients: ModelClients,
    embedder: Embedder,
    args: argparse.Namespace,
) -> dict[str, Any]:
    tree_path = args.cache_dir / "trees" / f"{task}.json"
    protocol = {
        "reference_protocol": REFERENCE_PROTOCOL,
        "implementation_sha256": file_sha256(Path(__file__)),
        "source_fingerprint": memory_source_fingerprint(rounds, image_root),
        "work_model": args.work_model,
        "work_endpoint": args.gemini_base_url,
        "embedding_model": args.embedding_model,
        "max_images_per_tree": args.images_per_tree,
        "max_rounds_per_tree": args.rounds_per_tree,
        "caption_prompt": text_sha256(IMAGE_READ_PROMPT),
        "caption_history_prompt": text_sha256(CAPTION_CONTEXT_SUMMARY_PROMPT),
        "summary_prompt": text_sha256(PARENT_SUMMARY_PROMPT),
        "facts_prompt": text_sha256(CHILD_FACTS_PROMPT),
    }
    if tree_path.exists() and not args.rebuild_memory:
        cached = read_json(tree_path)
        if cached.get("protocol") == protocol:
            for stage in (
                "image_caption",
                "caption_history",
                "parent_summary",
                "child_facts",
                "embedding",
            ):
                args.usage_ledger.record_cache(stage)
            return cached
    captions = caption_images(task, rounds, image_root, clients, args)
    units = make_write_units(rounds, args.images_per_tree, args.rounds_per_tree)
    rendered = [render_write_unit(unit, captions) for unit in units]

    def ingest(index: int) -> tuple[int, str, list[str]]:
        summary_data = parse_json_object(
            clients.complete(
                [{"role": "user", "content": PARENT_SUMMARY_PROMPT.format(batch=rendered[index])}],
                stage="parent_summary",
                model=args.work_model,
                max_tokens=1200,
                json_mode=True,
            )
        )
        facts_data = parse_json_object(
            clients.complete(
                [{"role": "user", "content": CHILD_FACTS_PROMPT.format(batch=rendered[index])}],
                stage="child_facts",
                model=args.work_model,
                max_tokens=16000,
                json_mode=True,
            )
        )
        summary = str(summary_data.get("batch_summary", "")).strip()
        facts = [
            str(value).strip()
            for value in facts_data.get("atomic_facts", [])
            if str(value).strip()
        ]
        if not summary or not facts:
            raise RuntimeError(f"empty summary or facts for {task} write unit {index}")
        return index, summary, facts

    results: list[tuple[str, list[str]] | None] = [None] * len(units)
    with ThreadPoolExecutor(max_workers=args.ingest_workers) as executor:
        futures = [executor.submit(ingest, index) for index in range(len(units))]
        for done, future in enumerate(as_completed(futures), start=1):
            index, summary, facts = future.result()
            results[index] = (summary, facts)
            if done % 10 == 0 or done == len(futures):
                print(f"[{task}] ingested {done}/{len(futures)} write units", flush=True)

    summaries: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    for index, result in enumerate(results):
        assert result is not None
        summary, child_facts = result
        unit = units[index]
        summaries.append(
            {
                "id": index,
                "text": summary,
                "start": f"{unit[0]['date']} {unit[0]['round']}",
                "end": f"{unit[-1]['date']} {unit[-1]['round']}",
                "rounds": len(unit),
                "images": sum(len(item["images"]) for item in unit),
            }
        )
        for child in child_facts:
            facts.append({"id": len(facts), "parent_id": index, "text": child})
    summary_vectors = embedder.many([row["text"] for row in summaries])
    fact_vectors = embedder.many([row["text"] for row in facts])
    for row, vector in zip(summaries, summary_vectors):
        row["embedding"] = vector
    for row, vector in zip(facts, fact_vectors):
        row["embedding"] = vector
    tree = {"task": task, "protocol": protocol, "summaries": summaries, "facts": facts}
    write_json(tree_path, tree)
    return tree


def cosine(a: list[float], b: list[float]) -> float:
    av = np.asarray(a, dtype=np.float32)
    bv = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(np.dot(av, bv) / denom) if denom else 0.0


def retrieve(
    tree: dict[str, Any],
    query: str,
    embedder: Embedder,
    reranker: QwenReranker,
    args: argparse.Namespace,
) -> tuple[str, list[int]]:
    query_vector = embedder.one(query)
    summaries = tree["summaries"]
    facts = tree["facts"]
    summary_ranked = sorted(
        summaries,
        key=lambda row: cosine(query_vector, row["embedding"]),
        reverse=True,
    )[: args.summary_top_n]
    fact_dense = sorted(
        facts,
        key=lambda row: cosine(query_vector, row["embedding"]),
        reverse=True,
    )
    pool: dict[int, dict[str, Any]] = {}
    selected_parents = {row["id"] for row in summary_ranked}
    for fact in facts:
        if fact["parent_id"] in selected_parents:
            pool[fact["id"]] = fact
    for fact in fact_dense[: args.dense_top_n]:
        pool[fact["id"]] = fact
    by_id = {row["id"]: row for row in facts}
    for fact_id in BM25(facts).search(query, args.bm25_top_n):
        pool[fact_id] = by_id[fact_id]
    candidates = list(pool.values())
    if len(candidates) > args.candidate_cap:
        dense_position = {row["id"]: index for index, row in enumerate(fact_dense)}
        candidates.sort(key=lambda row: dense_position[row["id"]])
        candidates = candidates[: args.candidate_cap]
    scores = reranker.scores(query, [row["text"] for row in candidates])
    retained = [
        row
        for row, _ in sorted(
            zip(candidates, scores), key=lambda pair: pair[1], reverse=True
        )[: args.top_k]
    ]
    summary_by_id = {row["id"]: row for row in summaries}
    grouped: dict[int, list[dict[str, Any]]] = {}
    parent_order: list[int] = []
    for fact in retained:
        parent_id = fact["parent_id"]
        if parent_id not in grouped:
            grouped[parent_id] = []
            parent_order.append(parent_id)
        grouped[parent_id].append(fact)
    context: list[str] = []
    for parent_id in parent_order:
        summary = summary_by_id[parent_id]
        context.append(f"[Summary {summary['start']} to {summary['end']}] {summary['text']}")
        context.extend(f"  - [Fact {row['id']}] {row['text']}" for row in grouped[parent_id])
    return "\n".join(context), [row["id"] for row in retained]


def normalize(text: str) -> str:
    value = str(text or "").lower()
    value = re.sub(r"(?<=\d)\.(?=\d)", "DOTPLACEHOLDER", value)
    value = value.replace("_", "UNDERSCOREPLACEHOLDER")
    value = ARTICLES.sub(" ", value)
    value = "".join(ch if ch not in string.punctuation else " " for ch in value)
    return " ".join(
        value.replace("DOTPLACEHOLDER", ".")
        .replace("UNDERSCOREPLACEHOLDER", "_")
        .split()
    )


def bleu1(prediction: str, reference: str) -> float:
    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

        pred = normalize(prediction).split()
        gold = normalize(reference).split()
        if not pred or not gold:
            return 0.0
        return float(
            sentence_bleu(
                [gold], pred, weights=(1, 0, 0, 0), smoothing_function=SmoothingFunction().method1
            )
        )
    except ImportError:
        pred = normalize(prediction).split()
        gold_counts = Counter(normalize(reference).split())
        overlap = 0
        for token in pred:
            if gold_counts[token] > 0:
                overlap += 1
                gold_counts[token] -= 1
        return overlap / len(pred) if pred else 0.0


def format_options(option_map: dict[str, str]) -> str:
    return "\n".join(
        f"{key}. {option_map[key]}" for key in sorted(option_map) if key != "answer"
    )


def extract_choice(text: str, keys: set[str]) -> str:
    value = str(text or "").strip().upper()
    if value in keys:
        return value
    match = re.search(rf"\b({'|'.join(sorted(keys))})\b", value)
    return match.group(1) if match else "INVALID"


def judge_answer(
    clients: ModelClients,
    args: argparse.Namespace,
    question: str,
    reference: str,
    answer: str,
) -> tuple[float | None, float | None, str]:
    response = clients.complete(
        [
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    question=question, ground_truth=reference, model_output=answer
                ),
            }
        ],
        stage="judge",
        model=args.judge_model,
        max_tokens=400,
        json_mode=True,
        judge=True,
    )
    data = parse_json_object(response)
    try:
        raw = float(data["score"])
    except (KeyError, TypeError, ValueError):
        return None, None, str(data.get("reasoning", response[:200]))
    official = 0.0 if raw < 0.25 else 0.5 if raw < 0.75 else 1.0
    return raw, official, str(data.get("reasoning", ""))


def question_points(qa: dict[str, Any]) -> tuple[str, str]:
    points = qa.get("point") or []
    xs = points[0] if len(points) > 0 else []
    ys = points[1] if len(points) > 1 else []
    return str(xs[0] if xs else "X?"), str(ys[0] if ys else "Y?")


def evaluate_open(
    task: str,
    tree: dict[str, Any],
    qas: list[dict[str, Any]],
    clients: ModelClients,
    embedder: Embedder,
    reranker: QwenReranker,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for qa in qas[: args.max_questions or None]:
        question = str(qa.get("question", ""))
        reference = str(qa.get("answer", ""))
        context, fact_ids = retrieve(tree, question, embedder, reranker, args)
        x, y = question_points(qa)
        qa_prompt = OPEN_QA_PROMPT.format(context=context, question=question)
        user_content, question_images = answer_user_content(
            qa_prompt, qa, task, args.data_root
        )
        for run in range(1, args.runs + 1):
            checkpoint_path, checkpoint = evaluation_checkpoint(
                args, task, "open", qa, context, fact_ids, run
            )
            if "row" in checkpoint:
                args.usage_ledger.record_cache("answer")
                if not args.skip_judge:
                    args.usage_ledger.record_cache("judge")
                rows.append(checkpoint["row"])
                continue
            if "answer" in checkpoint:
                answer = checkpoint["answer"]
                args.usage_ledger.record_cache("answer")
            else:
                answer = clients.complete(
                    [{"role": "user", "content": user_content}],
                    stage="answer", model=args.work_model, max_tokens=500,
                )
                checkpoint["answer"] = answer
                write_json(checkpoint_path, checkpoint)
            raw, judge_score, reasoning = (None, None, "")
            if not args.skip_judge:
                raw, judge_score, reasoning = judge_answer(
                    clients, args, question, reference, answer
                )
            rows.append(
                {
                    "task": task,
                    "format": "open",
                    "question_id": qa.get("question_id"),
                    "run": run,
                    "x": x,
                    "y": y,
                    "question": question,
                    "question_images": question_images,
                    "reference": reference,
                    "answer": answer,
                    "retrieved_fact_ids": fact_ids,
                    "bleu1": bleu1(answer, reference),
                    "judge_raw": raw,
                    "judge": judge_score,
                    "judge_reasoning": reasoning,
                }
            )
            if args.skip_judge or judge_score is not None:
                checkpoint["row"] = rows[-1]
                write_json(checkpoint_path, checkpoint)
    return rows


def evaluate_mcq(
    task: str,
    tree: dict[str, Any],
    qas: list[dict[str, Any]],
    clients: ModelClients,
    embedder: Embedder,
    reranker: QwenReranker,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for qa in qas[: args.max_questions or None]:
        question = str(qa.get("question", ""))
        option_texts: list[str] = []
        for rotation in qa.get("options", []):
            for key, value in rotation.items():
                if key != "answer" and value not in option_texts:
                    option_texts.append(str(value))
        retrieval_query = question + "\nCandidate answers:\n" + "\n".join(option_texts)
        context, fact_ids = retrieve(tree, retrieval_query, embedder, reranker, args)
        x, y = question_points(qa)
        for run in range(1, args.runs + 1):
            checkpoint_path, checkpoint = evaluation_checkpoint(
                args, task, "mcq", qa, context, fact_ids, run
            )
            if "row" in checkpoint:
                for _ in checkpoint["row"]["rotations"]:
                    args.usage_ledger.record_cache("answer")
                rows.append(checkpoint["row"])
                continue
            rotations: list[dict[str, Any]] = checkpoint.get("rotations", [])
            for _ in rotations:
                args.usage_ledger.record_cache("answer")
            question_images: list[dict[str, str]] = []
            for rotation_index, option_map in enumerate(qa.get("options", [])):
                qa_prompt = MCQ_QA_PROMPT.format(
                    context=context,
                    question=question,
                    options=format_options(option_map),
                )
                user_content, question_images = answer_user_content(
                    qa_prompt, qa, task, args.data_root
                )
                if rotation_index < len(rotations):
                    continue
                answer = clients.complete(
                    [
                        {
                            "role": "user",
                            "content": user_content,
                        }
                    ],
                    stage="answer",
                    model=args.work_model,
                    max_tokens=20,
                )
                valid = {key for key in option_map if key != "answer"}
                choice = extract_choice(answer, valid)
                rotations.append(
                    {
                        "answer": answer,
                        "choice": choice,
                        "reference_choice": option_map.get("answer"),
                        "correct": choice == option_map.get("answer"),
                    }
                )
                checkpoint["rotations"] = rotations
                write_json(checkpoint_path, checkpoint)
            rows.append(
                {
                    "task": task,
                    "format": "mcq",
                    "question_id": qa.get("question_id"),
                    "run": run,
                    "x": x,
                    "y": y,
                    "question": question,
                    "question_images": question_images,
                    "retrieved_fact_ids": fact_ids,
                    "em": mean([float(item["correct"]) for item in rotations]) if rotations else 0.0,
                    "rotations": rotations,
                }
            )
            checkpoint["row"] = rows[-1]
            write_json(checkpoint_path, checkpoint)
    return rows


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_format: dict[str, Any] = {}
    for fmt in ("open", "mcq"):
        subset = [row for row in rows if row["format"] == fmt]
        if not subset:
            continue
        per_run: dict[str, dict[str, float]] = {}
        for run in sorted({row["run"] for row in subset}):
            run_rows = [row for row in subset if row["run"] == run]
            if fmt == "open":
                per_run[str(run)] = {
                    "bleu1": mean([row["bleu1"] for row in run_rows]),
                    "judge": mean([row["judge"] for row in run_rows if row["judge"] is not None])
                    if any(row["judge"] is not None for row in run_rows)
                    else None,
                }
            else:
                per_run[str(run)] = {"em": mean([row["em"] for row in run_rows])}
        aggregate: dict[str, dict[str, float | None]] = {}
        keys = sorted({key for metrics in per_run.values() for key in metrics})
        for key in keys:
            values = [metrics[key] for metrics in per_run.values() if metrics[key] is not None]
            aggregate[key] = {
                "mean": mean(values) if values else None,
                "sample_sd": stdev(values) if len(values) > 1 else 0.0 if values else None,
            }
        by_format[fmt] = {"rows": len(subset), "per_run": per_run, "aggregate": aggregate}
    return by_format


def discover_tasks(dialog_dir: Path) -> list[str]:
    return sorted(
        path.name.removesuffix("_Open.json")
        for path in dialog_dir.glob("*_Open.json")
        if not path.name.startswith("concat_")
    )


def validate_static_protocol(args: argparse.Namespace) -> None:
    synthetic = [
        {"round": "R1", "images": [f"a{i}.png" for i in range(6)]},
        {"round": "R2", "images": [f"b{i}.png" for i in range(5)]},
        {"round": "R3", "images": [], "user": "text only"},
    ]
    units = make_write_units(synthetic, max_images=10, max_rounds=10)
    assert [sum(len(row["images"]) for row in unit) for unit in units] == [6, 5]
    assert all(len(row["images"]) <= 10 for unit in units for row in unit)
    assert args.top_k == 100, "the released MemEye protocol uses K=100"
    required = {
        "image": IMAGE_READ_PROMPT,
        "summary": PARENT_SUMMARY_PROMPT,
        "facts": CHILD_FACTS_PROMPT,
        "open_qa": OPEN_QA_PROMPT,
        "mcq_qa": MCQ_QA_PROMPT,
        "judge": JUDGE_PROMPT,
    }
    assert all(value.strip() for value in required.values())
    assert set(prompt_hashes()) == {
        "image",
        "caption_history",
        "parent",
        "facts",
        "open_qa",
        "mcq",
        "judge",
        "reranker",
    }
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        image = root / "data" / "image" / "Synthetic" / "qa.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"synthetic-image-bytes")
        qa = {"question_image": "Synthetic/qa.png"}
        content, metadata = answer_user_content("Question text", qa, "Synthetic", root)
        assert isinstance(content, list) and content[-1]["type"] == "text"
        assert content[0]["type"] == "image_url"
        assert metadata[0]["status"] == "available"
        missing_content, missing_metadata = answer_user_content(
            "Question text", {"question_image": "Synthetic/missing.png"}, "Synthetic", root
        )
        assert isinstance(missing_content, str)
        assert missing_metadata[0]["status"] == "missing"
    print(
        "MemEye static validation passed: prompts load, K=100, rounds remain intact, "
        "and question-image payloads resolve without network access."
    )


def load_repository_env() -> None:
    """Load the repository-root .env without replacing exported variables."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    repository_root = Path(__file__).resolve().parents[2]
    load_dotenv(repository_root / ".env", override=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/memeye"))
    parser.add_argument("--output", type=Path, default=Path("outputs/memeye.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/memeye"))
    parser.add_argument("--format", choices=("open", "mcq", "both"), default="both")
    parser.add_argument("--tasks", nargs="*", default=None, help="Task base names without .json.")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--images-per-tree", type=int, default=10)
    parser.add_argument("--rounds-per-tree", type=int, default=10)
    parser.add_argument("--summary-top-n", type=int, default=10)
    parser.add_argument("--dense-top-n", type=int, default=20)
    parser.add_argument("--bm25-top-n", type=int, default=20)
    parser.add_argument("--candidate-cap", type=int, default=500)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--work-model", default="gemini-2.5-flash-lite")
    parser.add_argument("--embedding-model", default="gemini-embedding-001")
    parser.add_argument("--rerank-model", default="qwen3-rerank")
    parser.add_argument("--judge-model", default="openai/gpt-5.2")
    parser.add_argument("--gemini-base-url", default=GEMINI_BASE_URL)
    parser.add_argument("--judge-base-url", default=OPENROUTER_BASE_URL)
    parser.add_argument("--gemini-key-env", default="GEMINI_API_KEY")
    parser.add_argument("--rerank-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--judge-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--ingest-workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument("--rebuild-memory", action="store_true")
    parser.add_argument(
        "--fresh-evaluation", action="store_true",
        help="Regenerate answers/judgments instead of resuming identical cached runs.",
    )
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_repository_env()
    args.usage_ledger = UsageLedger()
    if args.validate_only:
        validate_static_protocol(args)
        return
    dialog_dir = args.data_root / "data" / "dialog"
    image_root = args.data_root / "data" / "image"
    if not dialog_dir.is_dir() or not image_root.is_dir():
        raise SystemExit("data root must contain data/dialog and data/image")
    tasks = args.tasks or discover_tasks(dialog_dir)
    if args.smoke:
        tasks = tasks[:1]
        args.max_rounds = args.max_rounds or 3
        args.max_questions = args.max_questions or 1
        args.runs = 1
    if not tasks:
        raise SystemExit("no MemEye task files were selected")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    clients = ModelClients(args)
    embedder = Embedder(args)
    reranker = QwenReranker(args)
    all_rows: list[dict[str, Any]] = []
    reports: dict[str, Any] = {}
    for task in tasks:
        open_path = dialog_dir / f"{task}_Open.json"
        mcq_path = dialog_dir / f"{task}.json"
        source_path = open_path if open_path.exists() else mcq_path
        if not source_path.exists():
            raise FileNotFoundError(f"missing dialogue file for task {task}")
        source_data = read_json(source_path)
        rounds = collect_rounds(source_data, args.max_rounds)
        tree = build_tree(task, rounds, image_root, clients, embedder, args)
        reports[task] = {
            "rounds": len(rounds),
            "trees": len(tree["summaries"]),
            "facts": len(tree["facts"]),
            "max_images_in_tree": max((row["images"] for row in tree["summaries"]), default=0),
        }
        if args.format in ("open", "both"):
            if not open_path.exists():
                raise FileNotFoundError(open_path)
            all_rows.extend(
                evaluate_open(
                    task,
                    tree,
                    read_json(open_path).get("human-annotated QAs", []),
                    clients,
                    embedder,
                    reranker,
                    args,
                )
            )
        if args.format in ("mcq", "both"):
            if not mcq_path.exists():
                raise FileNotFoundError(mcq_path)
            all_rows.extend(
                evaluate_mcq(
                    task,
                    tree,
                    read_json(mcq_path).get("human-annotated QAs", []),
                    clients,
                    embedder,
                    reranker,
                    args,
                )
            )
        print(f"[{task}] evaluation complete", flush=True)
    payload = {
        "protocol": {
            "name": REFERENCE_PROTOCOL,
            "scope": "Portable reference; not the historical paper-results pipeline.",
            "data_root": str(args.data_root),
            "work_model": args.work_model,
            "embedding_model": args.embedding_model,
            "rerank_model": args.rerank_model,
            "judge_model": None if args.skip_judge else args.judge_model,
            "runs": args.runs,
            "images_per_tree": args.images_per_tree,
            "rounds_are_never_split": True,
            "summary_top_n": args.summary_top_n,
            "dense_top_n": args.dense_top_n,
            "bm25_top_n": args.bm25_top_n,
            "candidate_cap": args.candidate_cap,
            "top_k": args.top_k,
            "memory_and_retrieval_fixed_across_runs": True,
            "question_images_are_attached_to_answer_requests_when_available": True,
            "prompt_sha256": prompt_hashes(),
        },
        "reports": reports,
        "metrics": metric_summary(all_rows),
        "question_image_status": dict(
            Counter(
                record["status"]
                for row in all_rows
                for record in row.get("question_images", [])
            )
        ),
        "token_ledger": args.usage_ledger.export(),
        "rows": all_rows,
    }
    write_json(args.output, payload)
    print(json.dumps(payload["metrics"], indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
