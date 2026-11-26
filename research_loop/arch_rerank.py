"""Two-stage retrieval: candidate pool -> qwen3-rerank cross-encoder -> top-k -> tree assemble.

Variant A (dp_rerank):  original dual_pool channels (sum10 all-children + dense20 + bm25-20),
                        i.e. swap the final cosine-top50 for a cross-encoder rerank.
Variant B (treewide):   cos top-15 summaries -> ALL their children (no dense/bm25).
Both: cosine pre-rank cap to RERANK_CAP, qwen3-rerank, take top-k, assemble.
(Doubling the pool was dropped: convs hold only ~20-30 summaries, so a doubled pool
 pulls essentially every summary's children and degenerates.)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/"full_locomo")); sys.path.insert(0, str(ROOT/"experiments")); sys.path.insert(0, str(ROOT/"research_loop"))
import round3_camp_a_mgtm as base
import ablations
from common import embed_one, cosine, BM25Index
import qwen_rerank

# variant A: original iter21 dual_pool channel sizes
A_SUMS, A_DENSE, A_BM25 = 10, 20, 20
# variant B
B_SUMS = 15
RERANK_CAP = 120          # cosine pre-rank cap fed to the reranker
INSTRUCT = ("Given a question about a conversation, retrieve dialogue facts that "
            "answer it, attending to dates and time.")

_bm25 = None; _bm25_size = -1; _bm25_signature = None


def _ensure_bm25():
    global _bm25, _bm25_size, _bm25_signature
    # Count alone is unsafe when switching conversations or ablation stores.
    signature = tuple((f["id"], f["text"]) for f in base.FACTS)
    if _bm25_signature == signature and _bm25 is not None:
        return _bm25
    bm = BM25Index()
    for f in base.FACTS:
        bm.add(f["id"], f["text"])
    _bm25, _bm25_size = bm, len(base.FACTS)
    _bm25_signature = signature
    return _bm25


def _pool_dualpool(question, qv):
    top_summaries = base._topn(base.SUMMARIES, qv, A_SUMS)
    cands = []; seen = set(); seen_sum = set()
    for s in top_summaries:
        seen_sum.add(s["id"])
        for f in base.FACTS:
            if f["parent_summary_id"] == s["id"] and f["id"] not in seen:
                cands.append(f); seen.add(f["id"])
    for f in base._topn(base.FACTS, qv, A_DENSE):
        if f["id"] not in seen:
            cands.append(f); seen.add(f["id"])
        psid = f.get("parent_summary_id")
        if psid is not None:
            seen_sum.add(psid)
    by_id = {f["id"]: f for f in base.FACTS}
    for fid, _ in _ensure_bm25().search(question, top_n=A_BM25):
        if fid not in seen and fid in by_id:
            cands.append(by_id[fid]); seen.add(fid)
            psid = by_id[fid].get("parent_summary_id")
            if psid is not None:
                seen_sum.add(psid)
    return cands, top_summaries, seen_sum


def _pool_treewide(question, qv):
    top_summaries = base._topn(base.SUMMARIES, qv, B_SUMS)
    cands = []; seen = set(); seen_sum = set()
    for s in top_summaries:
        seen_sum.add(s["id"])
        for f in base.FACTS:
            if f["parent_summary_id"] == s["id"] and f["id"] not in seen:
                cands.append(f); seen.add(f["id"])
    return cands, top_summaries, seen_sum


def _rerank_assemble(question, qv, cands, k):
    if not cands:
        return ""
    # cosine pre-rank -> cap candidate count fed to the cross-encoder
    cands = sorted(cands, key=lambda f: cosine(qv, f["emb"]), reverse=True)[:RERANK_CAP]
    scores = qwen_rerank.rerank(question, [f["text"] for f in cands], instruct=INSTRUCT)
    ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)[:k]
    survivors = [f for f, _ in ranked]
    # only show summaries that have a surviving child (reranker decides relevance);
    # pass top_summaries=[] so no childless summary header leaks into context.
    seen_sum = {f.get("parent_summary_id") for f in survivors if f.get("parent_summary_id") is not None}
    return ablations._assemble_tree_fragments(survivors, [], seen_sum)


def make_retrieve(pool_fn, k):
    def retrieve(question, top_k=20):
        if not base.FACTS:
            return ""
        qv = embed_one(question)
        cands, _top_summaries, _seen_sum = pool_fn(question, qv)
        return _rerank_assemble(question, qv, cands, k)
    return retrieve


retrieve_dp_rerank_50 = make_retrieve(_pool_dualpool, 50)
retrieve_dp_rerank_30 = make_retrieve(_pool_dualpool, 30)
retrieve_treewide_50 = make_retrieve(_pool_treewide, 50)
retrieve_treewide_30 = make_retrieve(_pool_treewide, 30)
