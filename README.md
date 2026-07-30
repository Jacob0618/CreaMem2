# Multi-Granular Tree Memory (MGTM)

This repository contains the reference implementation for **Multi-Granular Tree Memory**. MGTM changes memory construction from *atomize then reconnect* to *group then decompose*: one write call converts an ordered local interaction group into a parent summary and co-written atomic child facts. At query time, summary-triggered child expansion is combined with direct dense and BM25 fact retrieval, followed by Qwen3 reranking.

The release includes:

- the existing LoCoMo implementation;
- a portable LongMemEval-s reference runner;
- a from-scratch MemEye reference runner; and
- an AAAI-formatted reproduction supplement containing the environment, protocol, and prompts.

Datasets, API credentials, caches, and result artifacts are intentionally not included.

## Method overview

```text
ordered interactions
       |
       | one write per disjoint local group
       v
parent summary ---- child fact 1
       |----------- child fact 2
       |----------- ...

query --> summary expansion + dense facts + BM25 facts
      --> union and deduplication --> Qwen3 rerank --> answer
```

## Repository layout

| Path | Purpose |
|---|---|
| `benchmarks/longmemeval/` | LongMemEval-s data adapter, MGTM runner, exact prompts, and commands |
| `benchmarks/memeye/` | MemEye image-to-memory runner, exact prompts, evaluation, and commands |
| `sota/` | Existing LoCoMo cache construction, prompts, and end-to-end evaluation |
| `experiments/common.py` | Gemini Embedding 001, cosine similarity, and BM25 utilities |
| `research_loop/qwen_rerank.py` | DashScope Qwen3 reranking client |
| `supplement/` | AAAI-formatted reproduction supplement |
| `harness.py` | Legacy LoCoMo evaluation harness with portable data and judge paths |

## Environment

Python 3.11 is recommended. Install the public dependencies with:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Export only the keys needed by the selected provider:

```bash
export GEMINI_API_KEY=...        # writing, answering, image reading, embeddings
export DASHSCOPE_API_KEY=...     # Qwen3 reranking
export DEEPSEEK_API_KEY=...      # optional DeepSeek writer/answer/judge stack
export OPENROUTER_API_KEY=...    # GPT-5.2 MemEye judge
```

An optional repository-local `.env` file is supported and is excluded by `.gitignore`. Never add credentials to source files or command history.

The released pipelines use hosted models and do not require a local GPU. CPU and memory requirements are modest; network throughput and provider rate limits dominate runtime.

## Data

Download each benchmark from its official distribution and follow the benchmark-specific README:

- [`benchmarks/longmemeval/README.md`](benchmarks/longmemeval/README.md)
- [`benchmarks/memeye/README.md`](benchmarks/memeye/README.md)

For the existing LoCoMo scripts, set `LOCOMO_PATH` to `locomo10.json`. The repository does not redistribute benchmark content.

## Reproduction entry points

Run the local validation checks before making API calls:

```bash
python benchmarks/longmemeval/run.py --validate-only
python benchmarks/memeye/run.py --validate-only
```

Full and one-item smoke commands are documented beside each runner. The scripts write caches and predictions only to user-supplied output and cache paths.

## Reproduction scope

The two benchmark directories are compact reference pipelines intended to reconstruct MGTM from raw benchmark inputs with the released prompts and settings. Historical local caches and intermediate experiment directories are not required and are not part of this release. Stochastic hosted-model outputs and provider-side model revisions can cause small run-to-run differences; the paper reports repeated answer-generation and judging runs where specified.

## Supplementary material

The source and compiled reproduction supplement are in `supplement/`. It records the model stack, retrieval settings, prompts, data layout, and commands needed for the AAAI reproducibility checklist.

## Security and anonymous submission

- Do not commit `.env`, datasets, caches, predictions, logs, SQLite files, or model weights.
- Build the anonymous submission archive from tracked files only, for example with `git archive`, so that `.git` metadata and local artifacts are excluded.
- Inspect the archive for credentials and absolute paths before upload.

## Acknowledgements

The implementation uses Gemini Embedding 001 for dense retrieval and the DashScope Qwen3 reranker. Dataset licenses and terms remain those of LoCoMo, LongMemEval, and MemEye.
