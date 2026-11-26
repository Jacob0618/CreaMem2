# LoCoMo: repaired stringent reference runner

`run.py` is the recommended entry point for new MGTM experiments. It uses the
historical stringent writer, MemGAS-style QA and judge prompts, B=20,
summary/dense/BM25=10/20/20, cosine cap=120 and Qwen3 top-K=30. Facts retain their
original dense vectors; deterministic resolved dates affect display text, BM25,
reranking and QA. Parent summaries are rendered in first-retained-fact order.

This is a **repaired reference implementation**, not a byte-identical replay of
historical provider outputs. Native provider transports, fail-fast validation,
correct category labels and deterministic context ordering are recorded choices.
The runner does not claim that a new run will equal a published score.

## Run

Install the repository requirements, obtain official `locomo10.json`, and set
`GEMINI_API_KEY` and `DASHSCOPE_API_KEY`. The DeepSeek stack additionally requires
`DEEPSEEK_API_KEY`. Do not commit datasets, keys or result files.

```bash
# No credentials or API calls; optionally add --data to validate the dataset.
python benchmarks/locomo/run.py --validate-only

# One conversation / two questions (memory still uses its full source history).
python benchmarks/locomo/run.py --data /path/to/locomo10.json --provider gemini \
  --limit-conversations 1 --limit-questions 2 \
  --output outputs/locomo-smoke --cache-dir .cache/locomo

# Full 10-conversation / 1540 non-adversarial QA run on the official distribution.
python benchmarks/locomo/run.py --data /path/to/locomo10.json --provider gemini \
  --output outputs/locomo-full --cache-dir .cache/locomo
```

Use `--provider deepseek` for its provider-matched stack. Historical model aliases
can change or become unavailable; `--writer-model`, `--answerer-model` and
`--judge-model` provide provider-local alias overrides recorded in `protocol.json`.
They do not switch API providers; use the separate SOTA recipe for OpenRouter.

`protocol.json` stores dataset, prompt and implementation fingerprints plus all
settings. Both run resumption and memory-cache reuse invalidate on source edits.
Per-conversation `rows.json` stores question/category, answer, judge response,
selected fact IDs, context and separate QA/judge usage. Memory caches store their
construction usage. `metrics.json` reports accuracy, QA **input** tokens per
question and construction usage, including reused memories. The current-run
usage file is separate: cache reuse is not a new construction charge. This is
generative-token accounting, not total monetary/compute cost.

Question rows resume within the same protocol; incompatible output directories
are rejected. Completed conversation memories are cached. A failure during a
conversation's construction requires rebuilding that conversation; partial trees
are never silently accepted. Use a new output directory for an independent
answer/judge repetition. To rebuild memories independently, also use a new
cache directory. `--seed` controls shuffling, **not** hosted-model randomness.

## Explicit experiments, not ambiguous historical labels

| Setting | Exact intervention |
|---|---|
| `--channels dense,lexical` | Disable summary-to-child candidate expansion; selected facts still receive parent summaries in context. |
| `--channels structural` | Disable both direct fact channels; keep the same top-10 summary budget. |
| `--channels structural,dense` | Disable BM25 only. |
| `--channels dense` | Dense candidates only; parent rendering still enabled. |
| `--omit-parent-summaries` | Disable parent rendering, independently of candidate channels. |
| `--no-rerank` | Retain dense-cap order instead of learned reranking. |
| `--temporal-mode off` | Disable temporal display annotation. |
| `--temporal-mode legacy-reembed` | Explicit legacy alternative: embed the date-augmented fact. |
| `--grouping-mode shuffled --seed 1` | Shuffle membership with the historical conversation-derived seed, preserve the group-size multiset/source coverage/within-group source order, and order groups by median source position. |

The historic label **“w/o channel union” is not automatically mapped to any
option**: its archived execution provenance must be resolved before attaching
old table scores to a new configuration. `full_locomo/ablations.py` contains
legacy MMR/entity variants, not the final paper's clean channel controls.
Similarly, legacy `treewide` uses 15 summaries and is not identical to the new
fixed-budget structural-only control. The shuffled experiment is a new explicit
configuration; output tokens/fact counts are model-determined, not forcibly
matched. Cached embeddings and generations from other settings are fingerprinted
separately. B/K and channel widths can be changed with documented CLI options.

## Retained alternative LoCoMo recipe

`sota/` preserves the older Mem0-style writer/QA/judge and optional image-caption
experiments. It is separate from this stringent runner. Its temporal builder
still deliberately uses the legacy **re-embedding** variant. For the available
common-protocol generation/judging path set `QA_PROVIDER=openrouter`,
`QA_MODEL=openai/gpt-4.1-mini` and `OPENROUTER_API_KEY`, then use
`sota/rejudge_4omini.py` for GPT-4o-mini judging. Select the cache explicitly with
`SOTA_CACHE`; none of these scripts should be assumed to exactly reproduce 93.18.

For a trusted existing raw pickle, `research_loop/build_tnorm2b.py SOURCE DEST`
adds date annotations without touching vectors. `build_tnorm2.py` remains the
explicit old re-embedding implementation. Never unpickle untrusted input.

Offline regression tests: `python -m unittest discover -s tests -p "test_locomo*.py"`.
