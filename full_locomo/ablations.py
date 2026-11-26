"""
Legacy MMR/entity ablations, not the final paper's leave-one-component-out rows.
Use benchmarks/locomo for explicitly named current channel controls.

Configs (selected via CLI arg):
  full       : tree + MMR + entity   (v4b)
  no_entity  : tree + MMR            (= v1 / drops Contribution 3)
  no_mmr     : tree + entity         (drops Contribution 2 — no diversity rerank)
  no_tree    : flat facts + MMR + entity (drops Contribution 1 — no Summary nodes)

Usage:
  python ablations.py <conv_id> <config>
  e.g. python ablations.py conv-30 no_mmr
"""
import sys
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
sys.path.insert(0, str(HERE.parent))

import round3_camp_a_mgtm as base
from common import embed_one, cosine
from harness import run_experiment


MMR_LAMBDA = 0.7
MMR_TOP_N_FACTS = 25

_STOP = {"The", "A", "An", "I", "What", "When", "Where", "Why", "How", "Did",
         "Is", "Are", "Do", "Does", "Has", "Have", "Will", "Would", "Could",
         "Should", "May", "Might", "Can", "This", "That", "These", "Those",
         "He", "She", "It", "They", "We", "You", "Yes", "No"}
_CAP_RE = re.compile(r"\b([A-Z][a-z]{2,})\b")


def _query_entities(q):
    return {t for t in _CAP_RE.findall(q or "") if t not in _STOP}


_ent_index_size = -1
_ent_index = {}


def _ensure_entity_index():
    global _ent_index_size, _ent_index
    if len(base.FACTS) == _ent_index_size:
        return _ent_index
    _ent_index = {}
    for f in base.FACTS:
        for tok in _CAP_RE.findall(f.get("text", "")):
            _ent_index.setdefault(tok.lower(), set()).add(f["id"])
    _ent_index_size = len(base.FACTS)
    return _ent_index


def mmr_select(items, query_emb, n_select, lam=MMR_LAMBDA):
    if not items: return []
    if len(items) <= n_select: return items[:]
    remaining = list(items)
    rel = {id(m): cosine(query_emb, m["emb"]) for m in remaining}
    first = max(remaining, key=lambda m: rel[id(m)])
    selected = [first]; remaining.remove(first)
    while len(selected) < n_select and remaining:
        best_score = -1e9; best = None
        for m in remaining:
            r = rel[id(m)]
            d = max(cosine(m["emb"], s["emb"]) for s in selected)
            mmr = lam * r - (1.0 - lam) * d
            if mmr > best_score:
                best_score = mmr; best = m
        if best is None: break
        selected.append(best); remaining.remove(best)
    return selected


def _assemble_tree_fragments(diverse_facts, top_summaries, seen_sum_ids):
    """Bundle facts with their parent summaries (co-retrieval)."""
    summaries_to_show = []
    # Preserve first appearance among retained facts, never set iteration order.
    parent_order = list(dict.fromkeys(f.get("parent_summary_id") for f in diverse_facts))
    parent_order += [s["id"] for s in top_summaries if s["id"] not in parent_order]
    for sid in parent_order:
        if sid not in seen_sum_ids: continue
        if sid is None: continue
        children = [f for f in diverse_facts if f.get("parent_summary_id") == sid]
        if children or any(s["id"] == sid for s in top_summaries):
            summaries_to_show.append(base.SUMMARIES[sid])

    by_sum = {}; sum_order = []
    for s in summaries_to_show:
        by_sum[s["id"]] = {"text": s["text"], "facts": []}
        sum_order.append(s["id"])
    orphans = []
    for f in diverse_facts:
        psid = f.get("parent_summary_id")
        if psid is not None and psid in by_sum:
            by_sum[psid]["facts"].append(f["text"])
        else:
            orphans.append(f["text"])
    out = []
    for sid in sum_order:
        out.append(f"[Summary] {by_sum[sid]['text']}")
        for ft in by_sum[sid]["facts"]:
            out.append(f"  - {ft}")
    for ft in orphans:
        out.append(f"- {ft}")
    return "\n".join(out)


# ────────────────────────────────────────────────────────────────
# Four retrieve variants
# ────────────────────────────────────────────────────────────────

def retrieve_full(question, top_k=20):
    """v4b: tree + MMR + entity."""
    if not base.FACTS and not base.SUMMARIES: return ""
    qv = embed_one(question)
    top_summaries = base._topn(base.SUMMARIES, qv, 5)
    candidate_facts = []; seen_fact_ids = set(); seen_sum_ids = set()
    for s in top_summaries:
        seen_sum_ids.add(s["id"])
        for f in base.FACTS:
            if f["parent_summary_id"] == s["id"] and f["id"] not in seen_fact_ids:
                candidate_facts.append(f); seen_fact_ids.add(f["id"])
    for f in base._topn(base.FACTS, qv, 10):
        if f["id"] not in seen_fact_ids:
            candidate_facts.append(f); seen_fact_ids.add(f["id"])
        if f["parent_summary_id"] is not None and f["parent_summary_id"] not in seen_sum_ids:
            seen_sum_ids.add(f["parent_summary_id"])
    q_ents = _query_entities(question)
    ent_idx = _ensure_entity_index() if q_ents else {}
    by_id = {f["id"]: f for f in base.FACTS}
    for ent in q_ents:
        for fid in ent_idx.get(ent.lower(), ()):
            if fid not in seen_fact_ids:
                f = by_id[fid]
                candidate_facts.append(f); seen_fact_ids.add(fid)
                psid = f.get("parent_summary_id")
                if psid is not None and psid not in seen_sum_ids:
                    seen_sum_ids.add(psid)
    diverse = mmr_select(candidate_facts, qv, MMR_TOP_N_FACTS, lam=MMR_LAMBDA)
    return _assemble_tree_fragments(diverse, top_summaries, seen_sum_ids)


def retrieve_no_entity(question, top_k=20):
    """v1: tree + MMR (drop entity channel)."""
    if not base.FACTS and not base.SUMMARIES: return ""
    qv = embed_one(question)
    top_summaries = base._topn(base.SUMMARIES, qv, 5)
    candidate_facts = []; seen_fact_ids = set(); seen_sum_ids = set()
    for s in top_summaries:
        seen_sum_ids.add(s["id"])
        for f in base.FACTS:
            if f["parent_summary_id"] == s["id"] and f["id"] not in seen_fact_ids:
                candidate_facts.append(f); seen_fact_ids.add(f["id"])
    for f in base._topn(base.FACTS, qv, 10):
        if f["id"] not in seen_fact_ids:
            candidate_facts.append(f); seen_fact_ids.add(f["id"])
        if f["parent_summary_id"] is not None and f["parent_summary_id"] not in seen_sum_ids:
            seen_sum_ids.add(f["parent_summary_id"])
    diverse = mmr_select(candidate_facts, qv, MMR_TOP_N_FACTS, lam=MMR_LAMBDA)
    return _assemble_tree_fragments(diverse, top_summaries, seen_sum_ids)


def retrieve_no_mmr(question, top_k=20):
    """tree + entity (drop MMR — just take all candidates up to a cap)."""
    if not base.FACTS and not base.SUMMARIES: return ""
    qv = embed_one(question)
    top_summaries = base._topn(base.SUMMARIES, qv, 5)
    candidate_facts = []; seen_fact_ids = set(); seen_sum_ids = set()
    for s in top_summaries:
        seen_sum_ids.add(s["id"])
        for f in base.FACTS:
            if f["parent_summary_id"] == s["id"] and f["id"] not in seen_fact_ids:
                candidate_facts.append(f); seen_fact_ids.add(f["id"])
    for f in base._topn(base.FACTS, qv, 10):
        if f["id"] not in seen_fact_ids:
            candidate_facts.append(f); seen_fact_ids.add(f["id"])
        if f["parent_summary_id"] is not None and f["parent_summary_id"] not in seen_sum_ids:
            seen_sum_ids.add(f["parent_summary_id"])
    q_ents = _query_entities(question)
    ent_idx = _ensure_entity_index() if q_ents else {}
    by_id = {f["id"]: f for f in base.FACTS}
    for ent in q_ents:
        for fid in ent_idx.get(ent.lower(), ()):
            if fid not in seen_fact_ids:
                f = by_id[fid]
                candidate_facts.append(f); seen_fact_ids.add(fid)
                psid = f.get("parent_summary_id")
                if psid is not None and psid not in seen_sum_ids:
                    seen_sum_ids.add(psid)
    # No MMR — sort by cosine + cap at MMR_TOP_N_FACTS
    scored = [(cosine(qv, f["emb"]), f) for f in candidate_facts]
    scored.sort(key=lambda x: x[0], reverse=True)
    diverse = [f for _, f in scored[:MMR_TOP_N_FACTS]]
    return _assemble_tree_fragments(diverse, top_summaries, seen_sum_ids)


def retrieve_no_tree(question, top_k=20):
    """Flat facts + MMR + entity (drop tree co-retrieval — facts only, no summaries shown)."""
    if not base.FACTS: return ""
    qv = embed_one(question)
    # Pure top-K facts (no summary anchor)
    candidate_facts = list(base._topn(base.FACTS, qv, 30))   # broader vector pool
    seen_fact_ids = {f["id"] for f in candidate_facts}
    q_ents = _query_entities(question)
    ent_idx = _ensure_entity_index() if q_ents else {}
    by_id = {f["id"]: f for f in base.FACTS}
    for ent in q_ents:
        for fid in ent_idx.get(ent.lower(), ()):
            if fid not in seen_fact_ids:
                candidate_facts.append(by_id[fid]); seen_fact_ids.add(fid)
    diverse = mmr_select(candidate_facts, qv, MMR_TOP_N_FACTS, lam=MMR_LAMBDA)
    # No tree fragments — just bullet list of facts
    return "\n".join(f"- {f['text']}" for f in diverse)


# ────────────────────────────────────────────────────────────────
# Chrono-Spine: temporal-query-gated chronological-neighbor expansion
#   = retrieve_full + (for temporal queries only) inject the time-adjacent
#     summary windows (id-1, id, id+1) of the single top-cosine summary.
#   Summary id == 20-turn batch index == chronological order, so id±1 are
#   the immediately-preceding / following episodes. This adds before/after
#   context that cosine-over-date-embedded-facts cannot address directly.
#   Keeps verbatim NL facts intact (avoids Camp B's time-anchor loss); no
#   PPR / no extra LLM call (avoids the PPR -15.79 failure).
# ────────────────────────────────────────────────────────────────

_TEMPORAL_RE = re.compile(
    r"\b(when|before|after|then|first|last|earlier|later|ago|since|until|"
    r"during|recently|prior|previous|next|following|begin|began|start|end|"
    r"how long|what year|what month|what day|"
    r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"yesterday|today|tomorrow|week|month|year|date)\b",
    re.IGNORECASE,
)

CHRONO_TOP_N_FACTS = 32   # bumped from 25 to give adjacent-window facts room


def _is_temporal_query(q):
    return bool(_TEMPORAL_RE.search(q or ""))


def retrieve_chrono_spine(question, top_k=20):
    """retrieve_full + temporal-gated chronological neighbor injection."""
    if not base.FACTS and not base.SUMMARIES:
        return ""
    qv = embed_one(question)
    top_summaries = base._topn(base.SUMMARIES, qv, 5)
    candidate_facts = []; seen_fact_ids = set(); seen_sum_ids = set()
    for s in top_summaries:
        seen_sum_ids.add(s["id"])
        for f in base.FACTS:
            if f["parent_summary_id"] == s["id"] and f["id"] not in seen_fact_ids:
                candidate_facts.append(f); seen_fact_ids.add(f["id"])
    for f in base._topn(base.FACTS, qv, 10):
        if f["id"] not in seen_fact_ids:
            candidate_facts.append(f); seen_fact_ids.add(f["id"])
        if f["parent_summary_id"] is not None and f["parent_summary_id"] not in seen_sum_ids:
            seen_sum_ids.add(f["parent_summary_id"])
    # entity inverted index channel (same as full)
    q_ents = _query_entities(question)
    ent_idx = _ensure_entity_index() if q_ents else {}
    by_id = {f["id"]: f for f in base.FACTS}
    for ent in q_ents:
        for fid in ent_idx.get(ent.lower(), ()):
            if fid not in seen_fact_ids:
                f = by_id[fid]
                candidate_facts.append(f); seen_fact_ids.add(fid)
                psid = f.get("parent_summary_id")
                if psid is not None and psid not in seen_sum_ids:
                    seen_sum_ids.add(psid)

    # --- CHRONO-SPINE: only for temporal queries ---
    temporal = _is_temporal_query(question)
    if temporal and top_summaries:
        anchor_sid = top_summaries[0]["id"]          # single best-cos window
        n_sum = len(base.SUMMARIES)
        neighbor_sids = [sid for sid in (anchor_sid - 1, anchor_sid, anchor_sid + 1)
                         if 0 <= sid < n_sum]
        for sid in neighbor_sids:
            seen_sum_ids.add(sid)
            for f in base.FACTS:
                if f["parent_summary_id"] == sid and f["id"] not in seen_fact_ids:
                    candidate_facts.append(f); seen_fact_ids.add(f["id"])

    cap = CHRONO_TOP_N_FACTS if temporal else MMR_TOP_N_FACTS
    diverse = mmr_select(candidate_facts, qv, cap, lam=MMR_LAMBDA)
    return _assemble_tree_fragments(diverse, top_summaries, seen_sum_ids)


RETRIEVE_FUNCS = {
    "full":         retrieve_full,
    "no_entity":    retrieve_no_entity,
    "no_mmr":       retrieve_no_mmr,
    "no_tree":      retrieve_no_tree,
    "chrono_spine": retrieve_chrono_spine,
}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python ablations.py <conv_id> <full|no_entity|no_mmr|no_tree>")
        sys.exit(2)
    conv_id = sys.argv[1]
    cfg = sys.argv[2]
    if cfg not in RETRIEVE_FUNCS:
        print(f"unknown config '{cfg}'; choices: {list(RETRIEVE_FUNCS)}"); sys.exit(2)
    name = f"locomo_{conv_id}_{cfg}"
    run_experiment(name, base.ingest, RETRIEVE_FUNCS[cfg], conv_id=conv_id)
