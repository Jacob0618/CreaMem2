"""
Shared helpers for round-1 experiments.

Uses Gemini API exclusively (only key available in .env):
  - Chat (extraction + QA): gemini-2.5-flash via OpenAI-compatible endpoint
  - Embeddings: gemini-embedding-001 (3072-dim) via native google-genai SDK
"""
import os
import re
import math
import time
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np

# Load .env from project root
_proj_root = Path(__file__).resolve().parents[3]
_env_path = _proj_root / ".env"
if _env_path.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env_path)
    except ImportError:
        # Manual parse
        for line in _env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip(); v = v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v


# Models
CHAT_MODEL = "gemini-2.5-flash"
EMB_MODEL = "gemini-embedding-001"   # 3072-dim
EMB_DIM = 3072

GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


# --- Clients (lazy) ---
_chat_client = None
_genai_client = None


def get_chat_client():
    """Returns an OpenAI client pointed at Gemini's OpenAI-compatible endpoint."""
    global _chat_client
    if _chat_client is None:
        from openai import OpenAI
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not set")
        _chat_client = OpenAI(base_url=GEMINI_OPENAI_BASE, api_key=key, timeout=120.0)
    return _chat_client


def get_genai_client():
    """Native google-genai client (used for embeddings). 60 s timeout per request."""
    global _genai_client
    if _genai_client is None:
        from google import genai
        from google.genai import types as _gtypes
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY not set")
        _genai_client = genai.Client(
            api_key=key,
            http_options=_gtypes.HttpOptions(timeout=60_000),  # 60 s in ms
        )
    return _genai_client


# --- Embedding cache ---
_emb_cache = {}

# --- Deferred-retry queue: items that failed transient errors get re-tried later ---
# Items: list of (md5_hash, text, model). Caller flushes via `retry_deferred_embeds()`
# at end of ingest. Until flushed, those items are mapped to zero vectors in cache
# so downstream code doesn't crash.
_emb_deferred = []


def _is_deterministic_400(exc) -> bool:
    """Distinguish a permanent 4xx (don't retry, won't help) from transient errors.
    Common deterministic causes: empty input, too-long input, malformed Part."""
    s = str(exc)
    return ("400" in s and "INVALID_ARGUMENT" in s) or "empty Part" in s


# Fast backoff for transient errors only: 1, 2, 2, 2, 2 (total ~9s before deferring)
_FAST_BACKOFF = [1.0, 2.0, 2.0, 2.0, 2.0]
_MAX_TRANSIENT_RETRIES = 5


def embed_one(text, model=EMB_MODEL):
    h = hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()
    if h in _emb_cache:
        return _emb_cache[h]
    # Skip empty / whitespace-only — deterministic 400, no point in calling
    if not text or not str(text).strip():
        v = np.zeros(EMB_DIM, dtype=np.float32)
        _emb_cache[h] = v
        return v
    global _genai_client
    for retry in range(_MAX_TRANSIENT_RETRIES):
        try:
            r = get_genai_client().models.embed_content(model=model, contents=text[:8000])
            v = np.array(r.embeddings[0].values, dtype=np.float32)
            _emb_cache[h] = v
            return v
        except Exception as e:
            # Deterministic client error -> fail fast, don't retry
            if _is_deterministic_400(e):
                print(f"  [embed deterministic 400, skip] {str(e)[:120]}")
                v = np.zeros(EMB_DIM, dtype=np.float32)
                _emb_cache[h] = v
                return v
            _genai_client = None  # drop possibly-stuck httpx connection pool
            if retry < _MAX_TRANSIENT_RETRIES - 1:
                time.sleep(_FAST_BACKOFF[retry])
            else:
                # Transient failure persists -> defer to end-of-conv, return zero for now
                print(f"  [embed transient fail x{_MAX_TRANSIENT_RETRIES}, deferred] "
                      f"{type(e).__name__}: {str(e)[:80]}")
                _emb_deferred.append((h, text, model))
                v = np.zeros(EMB_DIM, dtype=np.float32)
                _emb_cache[h] = v
                return v


def embed_batch(texts, model=EMB_MODEL, batch_size=100):
    """Batched Gemini embeddings.

    Policy:
      - Empty strings: skipped (zero vector) — won't trigger 400.
      - Deterministic 4xx on batch: fall back to per-item to isolate bad input.
      - Transient errors: fast backoff (1-2s) x5, then defer to _emb_deferred.
    """
    out = [None] * len(texts)
    todo_idx = []
    todo_text = []
    for i, t in enumerate(texts):
        h = hashlib.md5(t.encode("utf-8", errors="ignore")).hexdigest()
        if h in _emb_cache:
            out[i] = _emb_cache[h]
        elif not t or not str(t).strip():
            # Empty -> zero vec, no API call
            v = np.zeros(EMB_DIM, dtype=np.float32)
            _emb_cache[h] = v
            out[i] = v
        else:
            todo_idx.append(i)
            todo_text.append(t[:8000])
    if not todo_text:
        return out
    global _genai_client
    for start in range(0, len(todo_text), batch_size):
        batch = todo_text[start:start + batch_size]
        succeeded = False
        for retry in range(_MAX_TRANSIENT_RETRIES):
            try:
                r = get_genai_client().models.embed_content(model=model, contents=batch)
                for j, e in enumerate(r.embeddings):
                    v = np.array(e.values, dtype=np.float32)
                    out_i = todo_idx[start + j]
                    out[out_i] = v
                    h = hashlib.md5(todo_text[start + j].encode("utf-8", errors="ignore")).hexdigest()
                    _emb_cache[h] = v
                succeeded = True
                break
            except Exception as e:
                if _is_deterministic_400(e):
                    # Don't retry the batch; fall through to per-item to find bad input
                    print(f"  [embed batch 400, fallback per-item to isolate]")
                    break
                _genai_client = None  # drop possibly-stuck httpx connection pool
                if retry < _MAX_TRANSIENT_RETRIES - 1:
                    time.sleep(_FAST_BACKOFF[retry])
                else:
                    print(f"  [embed batch transient fail x{_MAX_TRANSIENT_RETRIES}, "
                          f"fallback per-item] {type(e).__name__}: {str(e)[:80]}")
        if not succeeded:
            # Per-item recovery (embed_one defers its own failures)
            for j, txt in enumerate(batch):
                out_i = todo_idx[start + j]
                out[out_i] = embed_one(txt, model=model)
    return out


def retry_deferred_embeds(max_passes=2):
    """Call at end of ingest (or end of conv) to retry any items that hit
    transient failures. Items that still fail after this become permanent
    zero vectors. Returns (n_recovered, n_still_failed)."""
    global _emb_deferred
    if not _emb_deferred:
        return (0, 0)
    print(f"  [retry_deferred_embeds] attempting {len(_emb_deferred)} deferred items")
    recovered = 0
    for _pass in range(max_passes):
        if not _emb_deferred:
            break
        queue = _emb_deferred
        _emb_deferred = []
        for h, text, model in queue:
            try:
                r = get_genai_client().models.embed_content(model=model, contents=text[:8000])
                v = np.array(r.embeddings[0].values, dtype=np.float32)
                _emb_cache[h] = v   # overwrite zero
                recovered += 1
            except Exception:
                _emb_deferred.append((h, text, model))   # keep deferring
        if _emb_deferred:
            time.sleep(2.0)
    still_failed = len(_emb_deferred)
    print(f"  [retry_deferred_embeds] recovered {recovered}, still failed {still_failed}")
    return (recovered, still_failed)


def cosine(a, b):
    na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# --- BM25 ---
_token_re = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(s):
    return [t.lower() for t in _token_re.findall(s or "")]


class BM25Index:
    """Tiny BM25 (k1=1.5, b=0.75)."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1; self.b = b
        self.docs = []
        self.doc_ids = []
        self.doc_freq = Counter()
        self.avgdl = 0.0
        self.N = 0

    def add(self, doc_id, text):
        toks = tokenize(text)
        self.docs.append(toks)
        self.doc_ids.append(doc_id)
        for t in set(toks):
            self.doc_freq[t] += 1
        self.N += 1
        self.avgdl = (self.avgdl * (self.N - 1) + len(toks)) / self.N if self.N else 0

    def search(self, query, top_n=40):
        if self.N == 0:
            return []
        q = tokenize(query)
        scores = [0.0] * self.N
        for term in q:
            df = self.doc_freq.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self.N - df + 0.5) / (df + 0.5) + 1)
            for i, toks in enumerate(self.docs):
                tf = toks.count(term)
                if tf == 0:
                    continue
                dl = len(toks)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1))
                scores[i] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_n]
        return [(self.doc_ids[i], s) for i, s in ranked if s > 0]


def rrf(rank_lists, k=60):
    fused = {}
    for rl in rank_lists:
        for rank, (doc_id, _) in enumerate(rl):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)
