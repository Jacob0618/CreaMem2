# MemEye reproduction

This directory contains a minimal from-scratch MGTM **reference** pipeline
for MemEye, not the exact historical paper-results runner. It rebuilds captions,
local summary-to-fact trees, embeddings, and
retrieval results from the raw MemEye dialogues and images. Historical caches
and paper-result artifacts are not distributed.

The separate [`historical/`](historical/README.md) archive preserves the recovered
historical choices, prompts and source excerpts with source hashes. The historical
workflow used mixed tree versions, task-routed open-answer K and evidence
aggregation/fused answering. Those features are not silently equated with this
reference pipeline; consult the comparison before continuing old experiments.

## Protocol

- Gemini 2.5 Flash Lite reads each image directly and produces a detailed
  visual caption. A caption may use the nine most recent captions and up to two
  older caption-window summaries as chronological context.
- Complete dialogue rounds are packed chronologically. A round is never split,
  and each local tree contains at most 10 images. The reference implementation
  also caps a tree at 10 rounds.
- Two separate completions produce the parent summary and atomic child facts.
- Retrieval unions all children of the top 10 summaries, the top 20 dense
  facts, and the top 20 BM25 facts. The union is capped at 500 candidates and
  Qwen3-Rerank retains `K=100` facts.
- Open questions use BLEU-1 and a GPT-5.2 LLM judge. Multiple-choice exact
  match is averaged over the four option rotations supplied by MemEye.
- If a QA item declares `question_image`, the script resolves it relative to
  the dataset root, dialogue directory, or task image directory and attaches
  the available image to the answer request. Retrieval continues to use the
  question text. A missing optional file is recorded as `missing` in the row
  metadata rather than aborting evaluation.
- The default evaluation performs three independent answer-generation and
  judging runs while keeping memory and retrieval fixed.

All prompts are readable in [`prompts.py`](prompts.py).

## Data layout

Download MemEye separately and point `--data-root` to a directory with:

```text
data/
  dialog/
    Brand_Memory_Test.json
    Brand_Memory_Test_Open.json
    ...
  image/
    Brand_Memory_Test/
      ...
```

The script uses every non-`concat_` task pair found in `data/dialog` unless
`--tasks` is supplied. Task names are base names without `.json`, for example
`Brand_Memory_Test`.

## Environment

Python 3.10 or newer is recommended.

```bash
python -m pip install -r benchmarks/memeye/requirements.txt
```

Set these environment variables without committing them:

```bash
GEMINI_API_KEY=...       # captioning, tree writing, answering, embeddings
DASHSCOPE_API_KEY=...    # Qwen3-Rerank
OPENROUTER_API_KEY=...   # GPT-5.2 judge
```

They may be exported by the shell or placed in the repository-root `.env`.
Existing exported values take precedence; `.env` never overwrites them.

Provider endpoints, model names, and environment-variable names remain CLI
options so the released script does not embed credentials or machine paths.

## Commands

Run the static, network-free protocol check:

```bash
python -m benchmarks.memeye.run --validate-only
```

Run a one-task, one-question smoke test from raw data:

```bash
python -m benchmarks.memeye.run \
  --data-root /path/to/MemEye \
  --cache-dir .cache/memeye-smoke \
  --output outputs/memeye-smoke.json \
  --smoke
```

Run the full open-answer and multiple-choice evaluation:

```bash
python -m benchmarks.memeye.run \
  --data-root /path/to/MemEye \
  --cache-dir .cache/memeye \
  --output outputs/memeye-full.json \
  --format both \
  --runs 3 \
  --top-k 100
```

Use `--rebuild-memory` to ignore compatible tree caches. Cache and output
locations are always caller-selected and are safe to place outside the source
tree for an archival AAAI reproduction bundle.

Memory cache validation includes the selected rounds and referenced image bytes,
so a partial smoke run, modified source text, or replaced image cannot silently
supply an old tree. Caption-history summaries are also cached by their complete
prompt and model configuration. `--rebuild-memory` rebuilds trees but may reuse
compatible lower-level caption and embedding caches; use a new cache directory
for a completely uncached construction.

Answers are checkpointed per question and independent run; MCQ answers are also
saved after each option rotation. Restart the same command to resume. Checkpoints
are guarded by the question, references/options, actual retrieved context, prompt
hashes, question-image bytes and model/endpoints. Changing these inputs creates a
new checkpoint. Add `--fresh-evaluation` to explicitly regenerate answers/judgments;
use a new cache directory for an independently archived experiment. Resuming an
existing run is not an additional independent repeat. The final aggregate JSON is
written when evaluation completes; partial checkpoints remain under
`<cache-dir>/evaluation/` if a request fails.

## Output metadata

The final JSON records the SHA-256 digest of every released prompt: image
reading, caption-history summarization, parent summary, child facts, open QA,
MCQ QA, judging, and reranking. Every answer row also records the resolution
status of its optional question image.

`token_ledger` reports provider-observable usage separately for image
captioning, caption-history summarization, parent and fact generation,
embedding, reranking, answering, and judging. It includes request, failure,
and cache-hit counts as well as provider-reported input, output, and total
tokens. A null token field means that the corresponding API did not expose
that value; the script does not invent estimates. Cache hits likewise do not
replay the historical API usage that originally created a cache entry.
