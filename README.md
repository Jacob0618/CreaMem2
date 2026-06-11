# CreaMem2 — Reranked, Image-Aware, mem0-style Memory for Long-Dialogue QA

A long-term conversational-memory pipeline for the **LoCoMo** benchmark. It builds a 2-level
(summary → fact) memory tree from a **mem0-style extraction prompt**, optionally **reads images with
Gemini 2.5 Pro** during ingest, retrieves with a **dual-pool + Qwen3-Reranker** stack, and answers
with the **mem0 QA prompt** (Gemini 2.5 Flash *or* GPT-4.1-mini), judged by an LLM.

On LoCoMo (10 conversations, 1540 non-adversarial QA) this reaches **~88–93%** LLM-judge accuracy
depending on backbone, at **~2.3–2.9k retrieval tokens / question**.
这个代码是完整流程，包含了读image的部分，但是在locomo上实测带image准度实际上不如不带image所以不存在各模型组件之间信息量不平的的情况仅作声明并且sota的值是不带image测的如果需要复现实验结果可以把image关掉

---

## Pipeline

```
  dialogue (20-turn batches)
        │
        ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ INGEST  — mem0-style extraction prompt                        │
  │   • batch_summary + atomic_facts  →  2-level (summary→fact) tree
  │   • image turns with a URL  →  read by Gemini 2.5 Pro         │  (optional, image-aware)
  │   • temporal-grounding layer: relative dates → absolute       │
  └─────────────────────────────────────────────────────────────┘
        │
  question
        ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ RETRIEVE  — dual-pool → cosine pre-rank → Qwen3-Reranker      │
  │   • tree co-retrieval: top-K summaries → their child facts    │
  │   • dense: top-20 facts by cos(q, fact)                       │
  │   • lexical: top-20 facts by BM25                             │
  │   • merge+dedupe → cosine pre-rank to 120 → qwen3-rerank top-k│
  └─────────────────────────────────────────────────────────────┘
        │
        ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ ANSWER  — mem0 QA prompt                                      │
  │   backbone: gemini-2.5-flash  |  gpt-4.1-mini (OpenRouter)    │
  ├─────────────────────────────────────────────────────────────┤
  │ JUDGE   — gemini-3-flash  and/or  gpt-4o-mini                 │
  └─────────────────────────────────────────────────────────────┘
```

## Repository layout

| File | Role |
|---|---|
| `sota/prompts.py` | **mem0-style** `INGEST_PROMPT_V2`, `QA_PROMPT_MEM0`, `JUDGE_PROMPT_MEM0` |
| `sota/build_cache_v2.py` | Ingest: 20-turn batch → summary + atomic facts (2-level tree) → temporal layer |
| `sota/build_cache_v2_img.py` | Same, but image turns are **read by Gemini 2.5 Pro** instead of LoCoMo's blip caption |
| `sota/image_caption_pro.py` | Gemini-2.5-Pro image reader (QA-oriented prompt, disk cache, single-shot + 2-pass retry + blip fallback) |
| `research_loop/arch_rerank.py` | **Dual-pool retrieval + Qwen3-Reranker** (cosine pre-rank cap 120 → rerank → top-k) |
| `research_loop/qwen_rerank.py` | DashScope `qwen3-rerank` cross-encoder client (disk-cached, with instruction support) |
| `research_loop/build_tnorm2.py` | Deterministic temporal-grounding layer (relative → absolute dates, zero extra LLM calls) |
| `sota/eval_sota.py` | End-to-end eval: retrieve → mem0 QA (gemini / openrouter) → gemini-3 judge → metrics |
| `sota/rejudge_4omini.py` | Re-judge saved predictions with `gpt-4o-mini` (OpenRouter) |
| `experiments/common.py` | Gemini embeddings (`gemini-embedding-001`), cosine, BM25 index |
| `experiments/round3_camp_a_mgtm.py` | Base 2-level (summary, fact) store + `_topn` retrieval helper |
| `full_locomo/ablations.py` | Tree-fragment context assembler (`[Summary] … - fact`) |
| `harness.py` | LoCoMo loading, 20-turn-stream extraction, QA helper |

## Setup

```bash
pip install -r requirements.txt
```

Provide API keys via environment (none are committed):

```bash
export GEMINI_API_KEY=...      # gemini-embedding-001, QA backbone (gemini-2.5-flash), gemini-3 judge
export DASHSCOPE_API_KEY=...   # Qwen3-Reranker  (Aliyun DashScope text-rerank, model: `qwen3-rerank`)
export OPENROUTER_API_KEY=...  # optional: gpt-4.1-mini QA backbone and/or gpt-4o-mini judge
```

Then obtain the **LoCoMo** dataset (`locomo10.json`) and point `LOCOMO_PATH` in `harness.py` to it.

> Embeddings are always `gemini-embedding-001`. The reranker is **embedding-agnostic** — a
> cross-encoder over `(query, fact-text)` pairs — so it composes with any first-stage retriever.

## Run

```bash
# 1) Build the memory cache (2-level summary→fact tree + temporal layer)
python sota/build_cache_v2.py            # text only (uses LoCoMo's blip captions for images)
python sota/build_cache_v2_img.py        # image-aware (Gemini 2.5 Pro reads each image URL)

# 2) Evaluate: dual-pool + Qwen3-Reranker (top-k) → mem0 QA → gemini-3 judge
SOTA_CACHE=cache_v2 python sota/eval_sota.py my_run_k30 30            # gemini-2.5-flash backbone

SOTA_CACHE=cache_v2_img QA_PROVIDER=openrouter QA_MODEL=openai/gpt-4.1-mini \
    python sota/eval_sota.py my_img_run_k20 20                        # gpt-4.1-mini backbone

# 3) (optional) re-judge with gpt-4o-mini
python sota/rejudge_4omini.py my_run_k30
```

Useful env knobs: `SOTA_CACHE` (memory cache dir), `QA_PROVIDER` (`gemini`|`openrouter`),
`QA_MODEL`; the rerank cut `k` is the 2nd CLI arg, the candidate cap lives in `arch_rerank.py`.

## Notes

- The reranker on DashScope is **`qwen3-rerank`** (not `qwen3-reranker-4b`); it honors a task
  `instruct` field. `gte-rerank` is being retired upstream.
- Image reading calls the Gemini API directly on the image URL — **no local vision model** is
  downloaded. Captions are cached per URL; unreadable URLs fall back to LoCoMo's blip caption.
- **LLM-judge accuracy is the primary metric.** n-gram metrics (BLEU/ROUGE) systematically
  under-score extraction-based memory because answers paraphrase the source and LoCoMo gold
  answers are very short.

## Acknowledgement

The QA / extraction / judge prompts follow **mem0**; the reranker is Alibaba's **Qwen3-Reranker**;
image reading uses **Gemini 2.5 Pro**; evaluated on the **LoCoMo** long-conversation benchmark.
