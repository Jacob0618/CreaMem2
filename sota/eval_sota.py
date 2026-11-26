"""Evaluation: V2 cache + reranking + mem0 QA + mem0 lenient judge.

Separate from the paper pipeline (loop_eval / MemGAS). Compares against the existing
best 79.35 (which used MemGAS QA+judge) — note the judge differs, so the delta reflects
the complete pipeline, not an isolated ingest ablation.

Usage: python eval_sota.py <variant_name> <top_k>
  e.g. python eval_sota.py sota_dp_rerank_30 30
"""
import sys, os, json, pickle, time, re
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
for p in ("experiments", "full_locomo", "research_loop", "."):
    sys.path.insert(0, str(ROOT / p))
import round3_camp_a_mgtm as base
import ablations
import arch_rerank
from harness import get_question_date, load_conv
from openai import OpenAI
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import QA_PROMPT_MEM0, JUDGE_PROMPT_MEM0

HERE = Path(__file__).resolve().parent
CACHE = HERE / os.environ.get("SOTA_CACHE", "cache_v2")
RESULTS = HERE / "results"; RESULTS.mkdir(exist_ok=True)
TSV = HERE / "results_sota.tsv"
CATMAP = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
QA_PROVIDER = os.environ.get("QA_PROVIDER", "gemini")  # gemini | openrouter
QA_MODEL = os.environ.get("QA_MODEL", "gemini-2.5-flash")
JUDGE_MODEL = "gemini-3-flash-preview"


def _client():
    if QA_PROVIDER == "openrouter":
        return OpenAI(base_url="https://openrouter.ai/api/v1",
                      api_key=os.environ["OPENROUTER_API_KEY"], timeout=120.0)
    return OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                  api_key=os.environ["GEMINI_API_KEY"], timeout=120.0)


def _judge_client():
    """The gemini-3-flash judge ALWAYS uses the Gemini key (company), never OpenRouter (personal)."""
    return OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                  api_key=os.environ["GEMINI_API_KEY"], timeout=120.0)


QA_MAXWORDS = os.environ.get("QA_MAXWORDS")  # if set, force a concise final answer


def qa(client, context, qdate, question):
    prompt = (QA_PROMPT_MEM0.replace("{context}", context)
              .replace("{qdate}", str(qdate)).replace("{question}", question))
    if QA_MAXWORDS:
        prompt += (f"\n\nIMPORTANT: Output ONLY the final answer, no reasoning or explanation. "
                   f"Your final answer must be {QA_MAXWORDS} words or fewer.")
    if os.environ.get("QA_PRECISION"):
        prompt += (
            "\n\nPRECISION REQUIREMENTS (keep your reasoning, only sharpen the FINAL answer):\n"
            "- Copy specific entities (exact names, dates, numbers, places, titles) VERBATIM from the "
            "memory; never approximate or generalize (give the exact job title, not a broad category).\n"
            "- Commit to the single most directly relevant fact; do not hedge, merge candidates, or list "
            "alternatives when one specific answer is asked.\n"
            "- Answer exactly what is asked; never substitute a related-but-different fact.\n"
            "- For 'when' questions, give the resolved absolute date.")
    kw = {"reasoning_effort": "none"} if QA_PROVIDER == "gemini" else {}
    for r in range(4):
        try:
            resp = client.chat.completions.create(
                model=QA_MODEL, messages=[{"role": "user", "content": prompt}],
                max_tokens=600, temperature=0, **kw)
            u = resp.usage
            return (resp.choices[0].message.content or "").strip(), \
                   (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)
        except Exception as e:
            if r < 3:
                time.sleep(3 * (r + 1)); continue
            return f"[ERROR] {type(e).__name__}", 0, 0


def judge(client, question, gold, pred):
    prompt = (JUDGE_PROMPT_MEM0.replace("{question}", question)
              .replace("{gold_answer}", str(gold)).replace("{generated_answer}", str(pred)))
    for r in range(4):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}],
                max_tokens=200, temperature=0, reasoning_effort="none")
            out = resp.choices[0].message.content or ""
            m = re.search(r'"label"\s*:\s*"?(CORRECT|WRONG)', out, re.I)
            if m:
                return m.group(1).upper() == "CORRECT"
            up = out.upper()
            if "CORRECT" in up and "WRONG" not in up:
                return True
            if "WRONG" in up and "CORRECT" not in up:
                return False
            return False
        except Exception as e:
            if r < 3:
                time.sleep(3 * (r + 1)); continue
            return False


def _load_questions():
    """Build the evaluation list from the public LoCoMo file.

    Older internal runs used a derived ``devset_full.json`` file. Reconstructing
    the same rows here removes that unpublished intermediate dependency.
    """
    rows = []
    for cache_path in sorted(CACHE.glob("conv-*.pkl")):
        cid = cache_path.stem
        conv = load_conv(cid)
        for qa_item in conv.get("qa", []):
            category = qa_item.get("category")
            if category == 5 or str(category).lower() == "adversarial":
                continue
            rows.append({
                "conv": cid,
                "question": str(qa_item.get("question", "")),
                "answer": str(qa_item.get("answer", "")),
                "category": category,
            })
    return rows


def run(variant, k):
    dev = _load_questions()
    by_conv = defaultdict(list)
    for d in dev:
        by_conv[d["conv"]].append(d)
    retrieve = arch_rerank.make_retrieve(arch_rerank._pool_dualpool, k)
    cli = _client()
    results = []
    t0 = time.time()
    for cid, items in by_conv.items():
        store = pickle.load(open(CACHE / f"{cid}.pkl", "rb"))
        base.SUMMARIES = store["SUMMARIES"]; base.FACTS = store["FACTS"]
        ablations._ent_index_size = -1
        qdate = get_question_date(load_conv(cid))
        for d in items:
            q = d["question"]
            try:
                ctx = retrieve(q)
            except Exception as e:
                ctx = ""; print(f"  [{cid}] retrieve ERR {type(e).__name__}: {str(e)[:60]}", flush=True)
            pred, ti, to = qa(cli, ctx, qdate, q)
            results.append({"question": q, "reference": d["answer"], "predicted": pred,
                            "category": CATMAP.get(d["category"], str(d["category"])),
                            "conv": cid, "tokens_in": ti, "tokens_out": to})
        print(f"  [{cid}] {len(items)} Q done ({time.time()-t0:.0f}s)", flush=True)

    print(f"[judge mem0-lenient, {JUDGE_MODEL} via Gemini key] {len(results)} Q ...", flush=True)
    jcli = _judge_client()   # gemini-3 judge on Gemini key, NOT the (possibly OpenRouter) QA client
    for i, r in enumerate(results, 1):
        r["correct"] = judge(jcli, r["question"], r["reference"], r["predicted"])
        if i % 200 == 0:
            print(f"  judged {i}/{len(results)}", flush=True)

    out_dir = RESULTS / variant; out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{variant}_detailed.json").write_text(
        json.dumps({"variant": variant, "k": k, "qa_results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    cor = tot = 0
    cat = defaultdict(lambda: [0, 0]); pc = defaultdict(lambda: [0, 0])
    avg_tok = sum(r["tokens_in"] + r["tokens_out"] for r in results) / max(1, len(results))
    for r in results:
        c = r["category"]; ok = r["correct"]
        tot += 1; cat[c][1] += 1; pc[r["conv"]][1] += 1
        if ok:
            cor += 1; cat[c][0] += 1; pc[r["conv"]][0] += 1
    acc = round(100 * cor / tot, 2) if tot else 0
    catacc = {kk: round(100 * a / b, 1) if b else None for kk, (a, b) in cat.items()}
    pcacc = {kk: round(100 * a / b, 1) if b else None for kk, (a, b) in sorted(pc.items())}

    hdr = "variant\tk\toverall\tn\tsingle\tmulti\ttemporal\topen\tavg_tok\tjudge\n"
    if not TSV.exists():
        TSV.write_text(hdr, encoding="utf-8")
    with open(TSV, "a", encoding="utf-8") as f:
        f.write(f"{variant}\t{k}\t{acc:.2f}\t{tot}\t{catacc.get('single-hop')}\t{catacc.get('multi-hop')}\t"
                f"{catacc.get('temporal')}\t{catacc.get('open-domain')}\t{avg_tok:.0f}\t{JUDGE_MODEL}\n")

    (out_dir / f"{variant}_metrics.json").write_text(json.dumps(
        {"variant": variant, "k": k, "overall": acc, "n": tot, "per_cat": catacc,
         "per_conv": pcacc, "avg_tok": round(avg_tok), "judge": JUDGE_MODEL,
         "qa": "mem0", "note": "V2 cache + dp_rerank + mem0 QA + mem0 lenient judge"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n===== {variant} (k={k}): {acc:.2f}% ({cor}/{tot}) | tok/Q={avg_tok:.0f} =====")
    print("  per-cat :", catacc)
    print("  per-conv:", pcacc)
    return acc, catacc


if __name__ == "__main__":
    variant = sys.argv[1]
    k = int(sys.argv[2])
    run(variant, k)
