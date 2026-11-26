# Continuing MGTM experiments

Last reviewed: 2026-11-26. This is a code-maintenance note, not a new evaluation
or an amendment to any published result.

## Version boundaries

| Track | Use | Important boundary |
|---|---|---|
| `benchmarks/locomo/` | New stringent-protocol LoCoMo experiments | Explicit settings and named interventions; do not automatically attach old scores to new runs |
| `sota/` | Retained Mem0-style / image-enhanced LoCoMo workflow | Different writer/QA/judge protocol; not interchangeable with stringent evaluation |
| `benchmarks/longmemeval/` | New LME-s experiments | Default 3 sessions, channels 20/40/40, cap 240, K 30 |
| `benchmarks/memeye/` | Portable visual-memory reference experiments | Uniform separate summary/fact completions and direct answering by default |
| `benchmarks/memeye/historical/` | Trace the paper-associated MemEye workflow | Task-specific memories, retrieval budgets, and evidence-aggregation/answering paths |
| `historical/` | Inspect additional preserved implementations | Source evidence only; not standalone runners |

The July release is preserved by its immutable Git commit. New fixes do not
retroactively change the provenance of an old score. Keep newly generated
results in a new output directory with their complete configuration.

## Known distinctions that must not be erased

### Temporal normalization

The legacy `research_loop/build_tnorm2.py` recalculates embeddings after
appending resolved dates. This is intentionally retained as a legacy variant.
The final intended text-memory design uses original-fact vectors and normalized
display text for lexical retrieval, reranking, and answering. Use the separately
named raw-vector-preserving path for that design. Do not reuse a re-embedded
cache as if it contained the original vectors.

### Retrieval ablations

Record the actual switches, not just a paper row label:

- Disable summary expansion: omit summary-to-children candidate expansion;
  direct fact channels may still contribute facts whose parent summaries are
  rendered in the final context.
- Disable direct fact channels: retain summary-triggered child expansion only.
  Keep the same summary budget unless changing it is an explicit intervention.
- Dense-only, lexical-only, no-rerank, and no-temporal-normalization are distinct
  interventions and should have distinct run names.

The historical label **w/o channel union** is not assigned a new definition by
this update. A new dense-only or tree-only switch is not proof of what that old
row measured. The old `full_locomo/ablations.py` also contains early MMR/entity
experiments; do not relabel them as the final leave-one-component-out table.

### MemEye reference versus historical results

The reference runner must not be advertised as the exact generator of the
paper's 0.5202 / 0.2800 / 0.4533 results. The retained repeat-run evidence uses a
joint-writer Social Chat tree, other retained trees, task-specific open-answer
budgets, and evidence aggregation or fused answering. The reference runner also
supports available question images, whereas the retained historical evaluator
did not pass those images to the answerer. These are protocol differences, not
merely stochastic variation. Both versions are kept and labeled for this reason.

## New-run checklist

1. Run the offline validation and regression tests before making API calls.
2. Record the Git commit, data fingerprint, provider/model names, prompt hashes,
   write grouping, channel budgets, candidate cap, final K, and answer/judge setup.
3. Use a fresh output directory when changing the protocol. Reuse memory only
   when the cache fingerprint matches the data, writer, and construction settings.
4. Inspect failures and question coverage; do not count transport failures as
   ordinary incorrect answers without disclosing them.
5. Save new baselines under the same protocol before interpreting score changes.
6. Record whether repetitions rebuild memory or only regenerate answers/judgments.
   A grouping seed is not a hosted-model sampling seed.

## Cost and remaining archival work

Write-stage generative tokens mean writer input plus writer output; QA input
tokens and total QA tokens are different quantities. Evaluation judge usage is
separate from deployment cost. API bills, embedding usage, reranker usage,
latency, and local resources must be recorded separately if an end-to-end claim
is made. Missing usage is unknown, not zero; cache-hit requests are not new
generation, but do not erase the cost of the original build.

The October/November local cost audits combine measured ledgers with explicitly
labeled reconstructions and scenario estimates. Their raw inputs and generated
reports are not copied wholesale into this source release, and this update does
not claim to make those historical analyses standalone. Likewise, exact old
paper-table ablation-to-run mappings still need their original artifact trail.
These remaining archival tasks are intentionally distinguished from the core
method code and new experiment entry points.

## What this update does not do

- It does not run paid model evaluations or promise exact historical scores.
- It does not change the paper, supplementary PDF/TeX, or historical result files.
- It does not upload benchmark data, API keys, private paths, or local caches.
- It does not replace uncertain historical variants with an invented consensus.
