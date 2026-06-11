"""
Round 3 Camp A — MGTM (Multi-Granular Tree Memory)

Auto-research provenance:
  - Researcher selected RAPTOR (arxiv:2401.18059) multi-level tree
    + GraphRAG (arxiv:2404.16130) multi-granularity summarization.
  - Architect: 2-level tree (Summary → Fact), 1 LLM call to ingest,
    1 LLM call (GranularityRouter) to retrieve, then conditional tree drill.
  - Critic verdict: PROCEED. Novelty pass: True. Predicted Δ: temporal +12,
    multi +8, open +4, single +2.

Implementation matches Architect's spec verbatim.
"""
import sys
import json
import time
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import get_chat_client, embed_one, embed_batch, cosine, CHAT_MODEL
from harness import run_experiment

INGEST_PROMPT = """You analyze a batch of 20 dialogue turns and emit a 2-level memory.

Output STRICT JSON: {"batch_summary": "<3-4 sentence summary of main events/topics>",
                     "atomic_facts": ["<fact 1>", "<fact 2>", ...]}.

CRITICAL — TIME PHRASES:
You MUST preserve verbatim relative time expressions exactly as spoken in the atomic_facts.
NEVER normalize them to absolute dates:
  "last Friday" stays "last Friday"
  "two weeks ago" stays "two weeks ago"
  "yesterday" / "today" / "next Tuesday" stays as-is
  "10 years ago" stays "10 years ago"
The downstream system needs these phrases for temporal reasoning.

You MAY include the speaker-turn timestamp in parentheses for absolute reference, e.g.:
  "Melanie went to the pottery workshop last Friday (said on 2023-07-15 evening)"

For the batch_summary: 3-4 sentences capturing the narrative arc and main entities/events. Include the date range of the batch if known.

For atomic_facts: 10-30 atomic statements, ~10-25 words each, resolved pronouns, preserving verbatim time phrases.

Dialogue batch:
{batch}"""

ROUTER_PROMPT = """Classify the following question for a multi-granular memory system.

Output STRICT JSON: {"category": "open-domain|single-hop|multi-hop"}.

- "open-domain": question requires synthesizing a broad opinion / aggregation / general trait (e.g., "Would X be likely to do Y?", "What kind of person is X?")
- "single-hop": question asks one specific fact (e.g., "What did X eat?", "Where does X live?")
- "multi-hop": question requires combining 2+ facts or time-anchored events (e.g., "When did X happen?", "How long after X did Y?")

Question: {question}"""

# Storage — flat lists with parent links + embeddings
SUMMARIES = []   # [{"id", "text", "emb"}]
FACTS = []       # [{"id", "parent_summary_id", "text", "emb"}]


def format_batch(turns):
    return "\n".join(f"[{t.get('timestamp','')}] {t.get('speaker','?')}: {t.get('text','')}" for t in turns)


def ingest(turns):
    client = get_chat_client()
    prompt = INGEST_PROMPT.replace("{batch}", format_batch(turns))
    summary = ""
    facts = []
    for retry in range(3):
        try:
            resp = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=3000, temperature=0,
                reasoning_effort="none",
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            summary = str(data.get("batch_summary", "")).strip()
            facts = [str(f).strip() for f in data.get("atomic_facts", []) if str(f).strip()]
            break
        except Exception as e:
            if retry < 2:
                time.sleep(3 * (retry + 1))
            else:
                print(f"    [ingest fail] {type(e).__name__}: {str(e)[:80]}")
    if not summary and not facts:
        return 0
    # Embed summary + facts together for efficiency
    to_embed = ([summary] if summary else []) + facts
    vecs = embed_batch(to_embed)
    parent_id = None
    if summary:
        sid = len(SUMMARIES)
        SUMMARIES.append({"id": sid, "text": summary, "emb": vecs[0]})
        parent_id = sid
        fact_vecs = vecs[1:]
    else:
        fact_vecs = vecs
    for f, v in zip(facts, fact_vecs):
        fid = len(FACTS)
        FACTS.append({"id": fid, "parent_summary_id": parent_id, "text": f, "emb": v})
    return (1 if summary else 0) + len(facts)


def _topn(items, qv, n):
    scored = [(cosine(qv, m["emb"]), m) for m in items]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored[:n]]


def _route(question):
    """1 LLM call → category string. Falls back to 'multi-hop' on error."""
    client = get_chat_client()
    prompt = ROUTER_PROMPT.replace("{question}", question)
    for retry in range(2):
        try:
            resp = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=100, temperature=0,
                reasoning_effort="none",
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            cat = str(data.get("category", "")).strip().lower()
            if cat in ("open-domain", "single-hop", "multi-hop"):
                return cat
        except Exception:
            if retry < 1:
                time.sleep(2)
    return "multi-hop"  # safe default — pulls both summaries and facts


def retrieve(question, top_k=20):
    if not FACTS and not SUMMARIES:
        return ""
    category = _route(question)
    qv = embed_one(question)
    if category == "open-domain":
        # top-10 summaries, then top-2 child facts per summary (cosine to query)
        top_summaries = _topn(SUMMARIES, qv, 10)
        chosen = []
        for s in top_summaries:
            chosen.append(("summary", s))
            child_facts = [f for f in FACTS if f["parent_summary_id"] == s["id"]]
            scored = [(cosine(qv, f["emb"]), f) for f in child_facts]
            scored.sort(key=lambda x: x[0], reverse=True)
            for _, f in scored[:2]:
                chosen.append(("fact", f))
    elif category == "single-hop":
        # top-20 facts, then their parent summary
        top_facts = _topn(FACTS, qv, 20)
        parent_ids = set()
        chosen = []
        for f in top_facts:
            chosen.append(("fact", f))
            if f["parent_summary_id"] is not None and f["parent_summary_id"] not in parent_ids:
                parent = SUMMARIES[f["parent_summary_id"]]
                chosen.append(("summary", parent))
                parent_ids.add(f["parent_summary_id"])
    else:  # multi-hop
        # top-5 summaries (all child facts) + top-10 facts (parent summary)
        top_summaries = _topn(SUMMARIES, qv, 5)
        chosen = []
        seen_sum = set()
        for s in top_summaries:
            chosen.append(("summary", s))
            seen_sum.add(s["id"])
            for f in FACTS:
                if f["parent_summary_id"] == s["id"]:
                    chosen.append(("fact", f))
        top_facts = _topn(FACTS, qv, 10)
        for f in top_facts:
            chosen.append(("fact", f))
            if f["parent_summary_id"] is not None and f["parent_summary_id"] not in seen_sum:
                chosen.append(("summary", SUMMARIES[f["parent_summary_id"]]))
                seen_sum.add(f["parent_summary_id"])
    # Format as tree fragments — group facts under their summary
    seen_ids = set()
    by_sum = {}    # summary_id → list of fact_texts
    sum_order = []
    orphan_facts = []
    for kind, item in chosen:
        key = (kind, item["id"])
        if key in seen_ids:
            continue
        seen_ids.add(key)
        if kind == "summary":
            sid = item["id"]
            if sid not in by_sum:
                by_sum[sid] = {"text": item["text"], "facts": []}
                sum_order.append(sid)
        else:  # fact
            psid = item["parent_summary_id"]
            if psid in by_sum:
                by_sum[psid]["facts"].append(item["text"])
            else:
                orphan_facts.append(item["text"])
    out = []
    for sid in sum_order:
        out.append(f"[Summary] {by_sum[sid]['text']}")
        for ft in by_sum[sid]["facts"]:
            out.append(f"  - {ft}")
    for ft in orphan_facts:
        out.append(f"- {ft}")
    return "\n".join(out)


if __name__ == "__main__":
    run_experiment("round3_camp_a_mgtm", ingest, retrieve)
