"""Small, path-configurable clients used by the LongMemEval-s release runner.

Generative calls are intentionally not cached. Embeddings and reranker scores
are cached below the caller-provided cache directory because they are
deterministic inputs to the retrieval pipeline.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
DASHSCOPE_RERANK_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/"
    "text-rerank/text-rerank"
)


def _load_repository_env() -> None:
    """Load ``<repository>/.env`` without replacing exported variables."""

    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


@dataclass(frozen=True)
class ModelStack:
    """Provider-specific frozen models for writing, answering, and judging."""

    provider: str
    writer: str
    answerer: str
    judge: str
    embedding: str = "gemini-embedding-001"
    reranker: str = "qwen3-rerank"

    @classmethod
    def for_provider(cls, provider: str) -> "ModelStack":
        if provider == "gemini":
            return cls(
                provider="gemini",
                writer="gemini-2.5-flash",
                answerer="gemini-2.5-flash",
                judge="gemini-3-flash-preview",
            )
        if provider == "deepseek":
            return cls(
                provider="deepseek",
                writer="deepseek-v4-flash",
                answerer="deepseek-v4-flash",
                judge="deepseek-v4-pro",
            )
        raise ValueError(f"unsupported provider: {provider}")


class UsageLedger:
    """Accumulate provider-reported generative tokens by pipeline stage."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, Any]] = {}

    def add(
        self,
        tag: str,
        *,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        thought_tokens: int = 0,
        model: str = "",
    ) -> None:
        row = self._data.setdefault(
            tag,
            {
                "prompt_tokens": 0,
                "output_tokens": 0,
                "thought_tokens": 0,
                "calls": 0,
                "models": {},
            },
        )
        row["prompt_tokens"] += int(prompt_tokens or 0)
        row["output_tokens"] += int(output_tokens or 0)
        row["thought_tokens"] += int(thought_tokens or 0)
        row["calls"] += 1
        if model:
            models = row["models"]
            models[model] = int(models.get(model, 0)) + 1

    def snapshot(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._data, sort_keys=True))


class APIClients:
    """Generation, Gemini embedding, and Qwen reranking clients."""

    def __init__(
        self,
        cache_dir: str | Path,
        stack: ModelStack,
        *,
        gemini_api_key: str | None = None,
        deepseek_api_key: str | None = None,
        dashscope_api_key: str | None = None,
        deepseek_base_url: str | None = None,
        max_retries: int = 8,
    ) -> None:
        _load_repository_env()
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_cache = self.cache_dir / "embeddings"
        self.rerank_cache = self.cache_dir / "rerank"
        self.embedding_cache.mkdir(exist_ok=True)
        self.rerank_cache.mkdir(exist_ok=True)
        self.stack = stack
        self.gemini_api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
        self.deepseek_api_key = deepseek_api_key or os.environ.get(
            "DEEPSEEK_API_KEY", ""
        )
        self.dashscope_api_key = dashscope_api_key or os.environ.get(
            "DASHSCOPE_API_KEY", ""
        )
        self.deepseek_base_url = (
            deepseek_base_url
            or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        ).rstrip("/")
        self.max_retries = int(max_retries)
        self.usage = UsageLedger()

        if not self.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required for Gemini Embedding 001")
        if stack.provider == "deepseek" and not self.deepseek_api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is required for the DeepSeek stack")
        if not self.dashscope_api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is required for Qwen3 reranking")

    @staticmethod
    def _cache_key(parts: Iterable[Any]) -> str:
        payload = json.dumps(list(parts), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _atomic_json(path: Path, value: Any) -> None:
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)

    def _post(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        bearer: str | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        last_error = "unknown transport error"
        for attempt in range(self.max_retries):
            try:
                request = urllib.request.Request(
                    url, data=body, headers=headers, method="POST"
                )
                with urllib.request.urlopen(request, timeout=300) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                last_error = f"HTTP {exc.code}: {detail}"
                if exc.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(last_error) from exc
            except Exception as exc:  # network failure or timeout
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < self.max_retries:
                time.sleep(min(60.0, 2.0**attempt + random.random()))
        raise RuntimeError(f"request failed after retries: {last_error}")

    def generate(
        self,
        prompt: str,
        *,
        model: str,
        tag: str,
        system: str | None = None,
        max_tokens: int = 8192,
        json_mode: bool = False,
    ) -> str:
        """Generate with the frozen no-thinking provider configuration."""

        if model.startswith("gemini"):
            generation: dict[str, Any] = {
                "temperature": 0.0,
                "maxOutputTokens": int(max_tokens),
            }
            if json_mode:
                generation["responseMimeType"] = "application/json"
            if model.startswith("gemini-2.5"):
                generation["thinkingConfig"] = {"thinkingBudget": 0}
            elif model.startswith("gemini-3"):
                generation["thinkingConfig"] = {"thinkingLevel": "minimal"}
            payload: dict[str, Any] = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": generation,
            }
            if system:
                payload["systemInstruction"] = {"parts": [{"text": system}]}
            response = self._post(
                f"{GEMINI_BASE}/models/{model}:generateContent?key="
                f"{self.gemini_api_key}",
                payload,
            )
            try:
                parts = response["candidates"][0]["content"]["parts"]
                text = "".join(str(part.get("text", "")) for part in parts)
            except (KeyError, IndexError, TypeError) as exc:
                feedback = response.get("promptFeedback", {})
                raise RuntimeError(
                    f"Gemini returned no text candidate: {feedback}"
                ) from exc
            usage = response.get("usageMetadata", {}) or {}
            thoughts = int(usage.get("thoughtsTokenCount", 0) or 0)
            self.usage.add(
                tag,
                prompt_tokens=int(usage.get("promptTokenCount", 0) or 0),
                output_tokens=int(usage.get("candidatesTokenCount", 0) or 0)
                + thoughts,
                thought_tokens=thoughts,
                model=str(response.get("modelVersion", model)),
            )
            return text

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": min(8192, int(max_tokens)),
            "thinking": {"type": "disabled"},
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        response = self._post(
            f"{self.deepseek_base_url}/chat/completions",
            payload,
            bearer=self.deepseek_api_key,
        )
        try:
            text = str(response["choices"][0]["message"].get("content") or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("DeepSeek returned no text candidate") from exc
        usage = response.get("usage", {}) or {}
        self.usage.add(
            tag,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            model=str(response.get("model", model)),
        )
        return text

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed text with Gemini Embedding 001 at its native 3,072 dimensions.

        The historical protocol supplied neither a task-type hint nor an output
        dimensionality override. This function preserves that behavior.
        """

        output: list[list[float] | None] = [None] * len(texts)
        missing: list[int] = []
        keys: list[str] = []
        for index, text in enumerate(texts):
            key = self._cache_key(["embed.v1", self.stack.embedding, str(text)])
            keys.append(key)
            path = self.embedding_cache / f"{key}.json"
            if path.exists():
                output[index] = [
                    float(value)
                    for value in json.loads(path.read_text(encoding="utf-8"))
                ]
            else:
                missing.append(index)

        for start in range(0, len(missing), 100):
            batch = missing[start : start + 100]
            payload = {
                "requests": [
                    {
                        "model": f"models/{self.stack.embedding}",
                        "content": {"parts": [{"text": str(texts[index])}]},
                    }
                    for index in batch
                ]
            }
            response = self._post(
                f"{GEMINI_BASE}/models/{self.stack.embedding}:"
                f"batchEmbedContents?key={self.gemini_api_key}",
                payload,
            )
            embeddings = response.get("embeddings", [])
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    f"embedding count mismatch: {len(embeddings)} != {len(batch)}"
                )
            for index, embedding in zip(batch, embeddings):
                vector = [float(value) for value in embedding.get("values", [])]
                if len(vector) != 3072:
                    raise RuntimeError(
                        f"Gemini embedding has {len(vector)} dimensions; expected 3072"
                    )
                output[index] = vector
                self._atomic_json(self.embedding_cache / f"{keys[index]}.json", vector)

        if any(vector is None for vector in output):
            raise RuntimeError("one or more embeddings were not produced")
        return [list(vector) for vector in output if vector is not None]

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        instruction: str,
    ) -> list[float]:
        """Return Qwen3 relevance scores aligned with ``documents``."""

        if not documents:
            return []
        if len(documents) > 500:
            raise ValueError("Qwen3 reranking accepts at most 500 documents")
        key = self._cache_key(
            ["rerank.v1", self.stack.reranker, instruction, query, list(documents)]
        )
        path = self.rerank_cache / f"{key}.json"
        if path.exists():
            return [float(value) for value in json.loads(path.read_text(encoding="utf-8"))]
        payload: dict[str, Any] = {
            "model": self.stack.reranker,
            "input": {"query": query, "documents": list(documents)},
            "parameters": {
                "return_documents": False,
                "top_n": len(documents),
                "instruct": instruction,
            },
        }
        response = self._post(
            DASHSCOPE_RERANK_URL,
            payload,
            bearer=self.dashscope_api_key,
        )
        scores = [0.0] * len(documents)
        try:
            for row in response["output"]["results"]:
                scores[int(row["index"])] = float(row["relevance_score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("invalid Qwen3 reranker response") from exc
        self._atomic_json(path, scores)
        return scores


__all__ = ["APIClients", "ModelStack", "UsageLedger"]
