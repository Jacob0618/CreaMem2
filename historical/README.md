# Historical source preservation

These files preserve source provenance; they are **not additional runnable
benchmarks**. The `.py.txt` suffix prevents accidentally treating an archived
module as the maintained implementation.

The original public release is retained in Git at
`8e0885bf8027f4b799d3ebb0bcb3fd81fe6f69a3` (2026-07-31). For example:

```bash
git show 8e0885b:research_loop/arch_rerank.py
git show 8e0885b:benchmarks/memeye/run.py
```

## Additional local source snapshots

`manifest.json` records the source-relative paths and original SHA-256 hashes.
Line endings and terminal newlines may have been normalized in the text
snapshots; the manifest also records each normalized snapshot hash.

| Snapshot | Why it is kept |
|---|---|
| `mgtm_eval/mgtm_system.py.txt` | Instance-local memory implementation and its older defaults; depends on a separate evaluation client |
| `mgtm_eval/mgtm_7935_system.py.txt` | Historical-protocol subclass, including 3-session LME grouping and original-fact embeddings |
| `mgtm_eval/protocol_7935.py.txt` | Historical stringent QA/judge prompts and call structure |

Do not infer an experiment configuration from the base class defaults alone.
The subclass, runner, prompts, cache provenance, and recorded invocation all
matter. For example, the older base-class documentation mentions five sessions,
whereas the retained historical-protocol subclass uses three for LME.

These snapshots are retained to make differences inspectable rather than
silently choosing a version. They do not include the external client,
historical memory caches, predictions, datasets, or credentials. Use the
maintained `benchmarks/` runners for new work.

Historical MemEye routing and answering evidence is stored separately in
`benchmarks/memeye/historical/`; its README explains the remaining dependencies.
