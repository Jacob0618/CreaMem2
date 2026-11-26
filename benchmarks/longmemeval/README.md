# LongMemEval-s minimal reproduction

This directory contains the smallest self-contained LongMemEval-s reference
runner used for the MGTM experiments. Each question is independent: the runner
builds memory only from that question's haystack sessions and never retrieves
from another question.

## Frozen protocol

- Three consecutive sessions form one two-level tree.
- A single writer call emits one parent summary and a softly guided range of
  10--70 atomic child facts. Supported facts are never padded or truncated to
  satisfy the range.
- Retrieval unions the children of the top 20 summaries, the top 40 dense
  facts, and the top 40 BM25 facts.
- The dense pre-reranking cap is 240 facts. Qwen3 reranking retains 30 facts.
- Dense retrieval uses `gemini-embedding-001` at its native 3,072 dimensions,
  without a task-type or dimensionality override.
- The exact writer, answer, judge, and reranker prompts are frozen in
  [`prompts.py`](prompts.py).

The Gemini stack uses Gemini 2.5 Flash for writing and answering and Gemini 3
Flash Preview for judging. The DeepSeek stack uses DeepSeek V4 Flash for
writing and answering and DeepSeek V4 Pro for judging. Thinking is disabled;
Gemini 3 uses its minimum supported thinking level.

## Input data

Download the public LongMemEval-s JSON file from the benchmark release. Pass
its location explicitly with `--data`; the dataset is not redistributed here.
The file must be a JSON list with these fields per item:

```text
question_id, question_type, question, answer, question_date,
haystack_dates, haystack_session_ids, haystack_sessions
```

The three `haystack_*` lists must have the same length. Each
`haystack_sessions[i]` value is a list of turns with `role` and `content`
fields. The reference release contains 500 question items.

## Environment

The runner itself uses only the Python 3.10+ standard library. API credentials
may be exported by the shell or placed in `.env` at the repository root. Shell
variables take precedence: loading `.env` never replaces an already exported
value. Keys are never written to artifacts.

```text
GEMINI_API_KEY        required for Gemini generation and all embeddings
DASHSCOPE_API_KEY     required for Qwen3 reranking
DEEPSEEK_API_KEY      required only for --provider deepseek
DEEPSEEK_BASE_URL     optional, defaults to https://api.deepseek.com/v1
```

All variable artifacts are placed under the explicit `--output` and
`--cache-dir` paths. Generative calls are not cached. Embeddings, reranker
scores, and completed memory builds are cached so interrupted runs can resume.
Each memory cache also stores the provider-reported write-stage token ledger;
therefore, reusing a completed memory does not erase its construction cost from
the corresponding question row.

## Offline validation

The validation command makes no network calls. With `--data`, it also checks
all dataset fields before running a deterministic synthetic tree/retrieval
test.

```bash
python benchmarks/longmemeval/run.py --validate-only
python benchmarks/longmemeval/run.py \
  --validate-only \
  --data /path/to/longmemeval_s.json
```

## Smoke run

The smoke command runs the first selected question through writing, retrieval,
answering, and judging.

```bash
python benchmarks/longmemeval/run.py \
  --provider gemini \
  --data /path/to/longmemeval_s.json \
  --output /path/to/results/lme_gemini_smoke \
  --cache-dir /path/to/cache/lme \
  --smoke
```

## Full runs

```bash
python benchmarks/longmemeval/run.py \
  --provider gemini \
  --data /path/to/longmemeval_s.json \
  --output /path/to/results/lme_gemini \
  --cache-dir /path/to/cache/lme

python benchmarks/longmemeval/run.py \
  --provider deepseek \
  --data /path/to/longmemeval_s.json \
  --output /path/to/results/lme_deepseek \
  --cache-dir /path/to/cache/lme
```

Use `--offset` and `--limit` to create disjoint shards. Reusing the same cache
directory is safe because memory keys include the question content, provider,
writer model, embedding model, prompt, and construction protocol. `attempts.jsonl` records
each attempt. `rows.jsonl` is atomically updated to contain one effective row
per question. Successful answers, including genuine incorrect answers scored
zero, are skipped on resume; rows with an execution error are retried
automatically. A failed retry never replaces a successful answer. The final
summary counts each question once, not once per attempt. An incomplete run
has `overall.accuracy: null`; its explicitly named
`accuracy_on_scored_questions` and `accuracy_lower_bound` are diagnostics, not
completed-benchmark scores. `--fail-fast` saves the failed attempt and an
incomplete summary before stopping.

Resume requires matching dataset content, slice, models, prompts, protocol,
and source-code hashes. Changing any of these requires a new `--output`
directory. Outputs from the older release lack these hashes and must be kept
separate rather than silently mixed into a new run. `--overwrite` explicitly
discards the selected output's current rows and attempt history; prefer a new
directory when preserving earlier experimental results matters. Malformed
JSON logs fail closed and are never silently discarded.

The output directory contains:

- `config.json`: model, protocol, and prompt hashes;
- `rows.jsonl`: predictions, judge outputs, retrieved contexts, per-item memory
  statistics, and a provider/stage `usage_delta` ledger;
- `attempts.jsonl`: append-only execution history, including unsuccessful
  attempts and their known live generative usage;
- `summary.json`: overall and question-type accuracy plus a merged
  `usage_ledger` across all rows.

`usage_ledger.status` is `complete` only when every row contains complete write,
answer, and judge usage. Rows produced by an older release may not contain
`usage_delta`, and older memory caches may lack their original write usage. In
either case the summary reports `partial` or `unknown`, counts the affected
rows, and labels the available values as known partial totals rather than a
complete-run total.

Model override flags are exposed for portability, but reported paper results
use the frozen defaults above.

## Controlled parameter experiments

The default behavior and prompts remain the released reference protocol.
These optional switches make experimental variants explicit in `config.json`:

```text
--sessions-per-tree 3
--summary-top-k 20
--dense-top-k 40
--bm25-top-k 40
--candidate-cap 240
--top-k 30
```

Set a channel's top-k to zero to disable candidate retrieval through that
channel; at least one channel must remain enabled. For example,
`--summary-top-k 0` disables summary-triggered child expansion, but retained
facts still receive their parent summary in the final context. It does **not**
disable tree-aware context rendering. `--dense-top-k 0 --bm25-top-k 0` retains
only summary-triggered expansion. These switches define new explicit variants;
they do not establish a mapping to every historical ablation-table label.

Changing the number of sessions does not silently change the 10--70 soft fact
guidance or writer prompt. Such runs are parameter experiments, not claims of
exact historical reproduction. `--candidate-cap` must be at most 500 and at
least `--top-k`, matching the hosted reranker's supported input count.

Memory caches bind the history, writer, write prompt, embedding configuration,
group size, and implementation hashes. Retrieval-only changes to channel sizes,
candidate cap, or final K reuse exactly the same written forest when using the
same `--cache-dir`; choose a new `--output` for every setting. This supports
fixed-memory retrieval sweeps without repeating writes. A change to group size
or construction inputs creates a separate cache; source changes conservatively
invalidate cached builds. `--rebuild-memory` explicitly overrides reuse and
therefore should not be used for a fixed-memory control. Embedding and rerank
response caches remain reusable when their own exact inputs match. Completed
memory builds are cached per question, not per tree; a failed partial build
may incur repeated writer work on retry.

`usage_ledger` represents the final per-question workloads, including the
recorded cost of reused memory builds. `attempt_usage_ledger` separately sums
known live generation usage across attempts, without charging cache hits
again. Neither is a complete end-to-end bill: embedding, reranking, local
compute, and unreported failed-request usage are not accounted for here.

Run the offline regression suite with:

```bash
python -m unittest discover -s tests -p "test_longmemeval*.py" -v
```
