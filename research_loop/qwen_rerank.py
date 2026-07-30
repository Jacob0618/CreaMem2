"""DashScope qwen3-rerank cross-encoder client with disk cache.

rerank(query, docs, instruct) -> list of float scores aligned to docs (index i = score of docs[i]).
Cached on md5(model+instruct+query+joined docs) so re-runs / different top-k cuts reuse calls.
"""
import os, json, time, hashlib, urllib.request, urllib.error
from pathlib import Path

def _load_project_env():
    # Load an optional repository-local .env when the key is not already exported.
    if os.environ.get("DASHSCOPE_API_KEY"):
        return
    env = Path(__file__).resolve().parent.parent / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip(); v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


_load_project_env()

URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
MODEL = "qwen3-rerank"
MAX_DOCS = 500            # DashScope qwen3-rerank hard cap
_CACHE_DIR = Path(
    os.environ.get("MGTM_RERANK_CACHE", Path(__file__).resolve().parent / ".rerank_cache")
)
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_mem = {}


def _key(query, docs, instruct):
    h = hashlib.md5()
    h.update((MODEL + "\x00" + (instruct or "") + "\x00" + query + "\x00").encode("utf-8", "ignore"))
    for d in docs:
        h.update(d.encode("utf-8", "ignore")); h.update(b"\x01")
    return h.hexdigest()


def _call_api(query, docs, instruct):
    body = {"model": MODEL, "input": {"query": query, "documents": docs},
            "parameters": {"return_documents": False, "top_n": len(docs)}}
    if instruct:
        body["parameters"]["instruct"] = instruct
    data = json.dumps(body).encode()
    headers = {"Authorization": f"Bearer {os.environ['DASHSCOPE_API_KEY']}",
               "Content-Type": "application/json"}
    last = None
    for retry in range(5):
        try:
            req = urllib.request.Request(URL, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=90) as r:
                resp = json.loads(r.read().decode())
            scores = [0.0] * len(docs)
            for item in resp["output"]["results"]:
                scores[item["index"]] = float(item["relevance_score"])
            return scores
        except urllib.error.HTTPError as e:
            body_txt = e.read().decode()[:200]
            last = f"HTTP {e.code}: {body_txt}"
            if e.code in (400, 401, 403):  # deterministic -> don't retry
                raise RuntimeError(last)
            time.sleep(1.5 * (retry + 1))
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(1.5 * (retry + 1))
    raise RuntimeError(f"qwen3-rerank failed after retries: {last}")


def rerank(query, docs, instruct=None):
    if not docs:
        return []
    if len(docs) > MAX_DOCS:
        raise ValueError(f"{len(docs)} docs exceeds qwen3-rerank cap {MAX_DOCS}")
    k = _key(query, docs, instruct)
    if k in _mem:
        return _mem[k]
    fp = _CACHE_DIR / f"{k}.json"
    if fp.exists():
        scores = json.loads(fp.read_text())
        _mem[k] = scores
        return scores
    scores = _call_api(query, docs, instruct)
    fp.write_text(json.dumps(scores))
    _mem[k] = scores
    return scores
