# Historical MemEye protocol archive

This directory preserves evidence for the historical paper-results workflow.
It is **not an executable exact reproduction** and is not used by the reference
runner. `protocol.py` is a dependency-free description of the recovered choices.
`snapshots/*.txt` retains original source excerpts, including the relevant prompts,
write/answer paths, and retrieval logic. It deliberately does not silently replace
these historical choices with the simpler defaults in `../run.py`.

## Two distinct versions

| Component | Portable reference (`../run.py`) | Historical reported-run evidence |
|---|---|---|
| Trees | Two completions per write unit, all tasks | Joint-writer Social Chat tree; retained V9 trees for the other seven tasks |
| Fact writing | Released compact high-recall prompt | Mem0 additive extraction plus visual custom instructions/override; a joint-output override for Social Chat |
| Retrieval | Summary 10, dense 20, BM25 20; dense cap 500 | Summary 10, dense 20, BM25 20; rerank the union in batches without that dense cap |
| Open-answer K | 100 for every task | 30, 35, 40, or 100, as recorded in `protocol.py` |
| Open-answer path | Direct QA | Structured fused answer for Social Chat/navigation; focused evidence aggregation followed by QA for the remaining tasks |
| Multiple choice | Direct QA, K=100 | Evidence aggregation then QA, K=100 |
| Question images | Attached when available | The inspected historical answer path uses question text and does not attach question images |

These are protocol differences, not evidence that either variant is better. New
experiments must state which version is used; reference-run numbers must not be
presented as a rerun of the old pipeline without matching and verifying it.
Historical task routing is preserved as provenance, not recommended as a new
validation policy or proof that the settings were selected on held-out data.

## Evidence map

- `repeat_reported_memeye.txt`: mixed-tree selection, repeat scope and MCQ aggregation.
- `eval_joint_ingest_tree.txt`: task-routed retrieval and both open-answer paths.
- `open_task_routes.txt` / `fused_task_routes.txt`: the original lookup tables.
- `joint_writer.txt`: joint summary/fact output override and writer logic.
- `legacy_prompts_and_pipeline.txt`: image/summary/fact/QA/judge prompts, Mem0
  user-message format, separate writing and evidence aggregation.
- `focused_answer_and_render.txt`: focused planning prompt and context rendering.
- `structured_fused_prompt.txt`: combined evidence-planning and answer prompt.
- `legacy_retrieval.txt`: original retrieval and parent/child assembly excerpt.

`manifest.json` records each original source file's SHA-256, original line ranges,
and the archived excerpt hash (UTF-8, LF, one terminal newline). Source paths are
relative provenance identifiers, not dependencies expected in this release.
Excerpts are intentionally plain text and may start or end inside a function.
No credentials, personal machine paths, datasets, result rows or memory artifacts
are included.

## What remains necessary for exact historical reproduction

The original frozen V9 caption/tree artifacts and Social Chat joint-writer trees
are not distributed here. The historical scripts also depend on their surrounding
modules (`cost_profile`, clients, cache layouts, Mem0 prompt loader, embedding and
reranking adapters). The base Mem0 additive extraction prompt and its exact
upstream version must be recovered/verified before rebuilding those trees.

Thus the archive preserves algorithm and prompt evidence but does not claim
bytewise equivalence to the frozen memories or published scores. A future portable
historical runner needs explicit artifact/configuration migration and an end-to-end
comparison. Use the runnable reference version for a fresh, clearly labeled study
until that work is completed.
