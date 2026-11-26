"""
Legacy pluggable-memory evaluation harness for LoCoMo.

Each experiment provides 2 callables:
  ingest(turns: List[dict]) -> List[memory_entry]   # called once per 20-turn batch
  retrieve(question: str, top_k: int) -> List[memory_entry]

Harness handles:
  - Load conv-26 (419 turns → 250+ turn-pairs)
  - Chunk turns into 20-turn batches → call experiment.ingest()
  - Store entries in shared list (the "memory")
  - For each non-adversarial QA: experiment.retrieve(question, top_k=20)
  - QA via gpt-4o-mini + MemGAS paper PROMPT_Multigran
  - Judge via judge_memgas.py (gpt-4o)
  - Output: {name, Judge-J, F1, avg_tokens, ingest_calls, ingest_tokens, qa_calls, qa_tokens}
    (Judge-J is the verdict of JUDGE_MODEL, default gemini-2.5-pro.)

Usage from experiment script:
    from harness import run_experiment
    from my_system import ingest, retrieve
    run_experiment("camp_a_round1_v1", ingest, retrieve)
"""
import os
import sys
import json
import re
import time
import subprocess
from pathlib import Path
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Load an optional repository-local .env. Exported variables take precedence.
_env = HERE / ".env"
if _env.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env)
    except ImportError:
        for line in _env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                k = k.strip(); v = v.strip().strip('"').strip("'")
                if k and v and k not in os.environ:
                    os.environ[k] = v

LOCOMO_PATH = Path(os.environ.get("LOCOMO_PATH", HERE / "data" / "locomo10.json"))
CONV_ID = "conv-26"
BATCH_TURNS = 20
TOP_K = 20
BACKBONE = os.environ.get("MGTM_BACKBONE", "gemini-2.5-flash")
JUDGE_MODEL = os.environ.get("MGTM_JUDGE_MODEL", "gemini-2.5-pro")
JUDGE_PROVIDER = os.environ.get("MGTM_JUDGE_PROVIDER", "google_ai")
JUDGE_SCRIPT = Path(os.environ.get("MGTM_JUDGE_SCRIPT", HERE / "benchmarks" / "locomo" / "judge.py"))

CATEGORY_MAP = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}

MEMGAS_PROMPT = (
    "You are an intelligent dialog bot. You will be shown History "
    "Dialogs. Please read, memorize, and understand the given Dialogs, "
    "then generate one concise, coherent and helpful response for the "
    "Question.\n\n"
    "History Dialogs: {context}\n\n"
    "Question Date: {qdate}\n\n"
    "Question: {question}"
)


def load_conv26():
    return load_conv(CONV_ID)


def load_conv(conv_id):
    """Load any conv by sample_id (e.g. 'conv-26', 'conv-30', ...)."""
    if not LOCOMO_PATH.exists():
        raise FileNotFoundError(
            f"LoCoMo data not found at {LOCOMO_PATH}. Set LOCOMO_PATH to locomo10.json."
        )
    ds = json.load(open(LOCOMO_PATH, encoding="utf-8"))
    for conv in ds:
        if str(conv.get("sample_id", "")).strip() == conv_id:
            return conv
    raise RuntimeError(f"{conv_id} not found")


def extract_turn_stream(conv):
    """Return ordered list of turn dicts: {session, ts, speaker, text}."""
    cd = conv["conversation"]
    turns = []
    session_keys = sorted(
        [k for k in cd if k.startswith("session_") and not k.endswith("_date_time")],
        key=lambda x: int(x.split("_")[1])
    )
    for k in session_keys:
        ts = cd.get(f"{k}_date_time", "")
        for t in cd[k]:
            txt = t.get("text") or ""
            if "blip_caption" in t and t["blip_caption"]:
                txt = f"{txt} (image: {t['blip_caption']})"
            turns.append({"session": k, "timestamp": ts, "speaker": t.get("speaker", "?"), "text": txt})
    return turns


def get_question_date(conv):
    cd = conv["conversation"]
    max_idx = 0; qd = ""
    for k in cd:
        m = re.match(r"session_(\d+)_date_time", k)
        if m and int(m.group(1)) > max_idx:
            max_idx = int(m.group(1)); qd = cd[k]
    return str(qd)[:60]


def chunk(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def call_qa_llm(client, context, qdate, question):
    prompt = MEMGAS_PROMPT.format(context=context, qdate=qdate, question=question)
    for retry in range(4):
        try:
            resp = client.chat.completions.create(
                model=BACKBONE,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": question},
                ],
                max_tokens=500, temperature=0,
                reasoning_effort="none",
            )
            text = (resp.choices[0].message.content or "").strip()
            tok_in = resp.usage.prompt_tokens if resp.usage else 0
            tok_out = resp.usage.completion_tokens if resp.usage else 0
            return text, tok_in, tok_out
        except Exception as e:
            if retry < 3:
                time.sleep(3 * (retry + 1))
                continue
            return f"[ERROR] {type(e).__name__}", 0, 0
    return "[ERROR exhausted]", 0, 0


def run_experiment(name, ingest_fn, retrieve_fn, fmt_fn=None, limit=None, conv_id=None):
    """
    Args:
      name: short slug for this experiment
      ingest_fn(turns: List[dict]) -> int  (returns # memories added; called per 20-turn batch)
      retrieve_fn(question: str, top_k: int) -> str  (returns formatted context string)
        OR returns List[dict], we'll format ourselves
      fmt_fn(memories) -> str  (optional formatter; default: bullet list)
      limit: cap QA count for smoke test
      conv_id: which LoCoMo conv to run on. Defaults to CONV_ID (conv-26).
    """
    gk = os.environ.get("GEMINI_API_KEY")
    if not gk:
        print("ERROR: GEMINI_API_KEY not set"); sys.exit(1)

    from openai import OpenAI
    client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                    api_key=gk, timeout=120.0)

    cid = conv_id or CONV_ID
    conv = load_conv(cid)
    turns = extract_turn_stream(conv)
    qa_pairs = conv["qa"]
    qdate = get_question_date(conv)
    speaker_a = conv["conversation"]["speaker_a"]
    speaker_b = conv["conversation"]["speaker_b"]

    print(f"\n{'='*70}")
    print(f"EXPERIMENT: {name}")
    print(f"{'='*70}")
    print(f"  Turns: {len(turns)} | QA: {len(qa_pairs)} | batch: {BATCH_TURNS}")

    # --- INGEST ---
    print(f"\n[ingest] running ingest in {(len(turns)+BATCH_TURNS-1)//BATCH_TURNS} batches of {BATCH_TURNS}...")
    ing_t0 = time.time()
    total_added = 0
    for i, batch in enumerate(chunk(turns, BATCH_TURNS), 1):
        n_added = ingest_fn(batch)
        total_added += n_added
        if i % 3 == 0 or i == 1:
            print(f"  batch {i}: +{n_added} memories ({time.time()-ing_t0:.0f}s)", flush=True)
    ing_elapsed = time.time() - ing_t0
    print(f"  ingest done: {total_added} memories, {ing_elapsed:.0f}s")

    # --- QA ---
    if limit:
        qa_pairs = qa_pairs[:limit]
    results = []
    qa_t0 = time.time()
    print(f"\n[qa] {len(qa_pairs)} QA pairs (skip adversarial)...")
    n_real = 0
    for i, qa in enumerate(qa_pairs):
        q = str(qa["question"])
        ref = str(qa.get("answer", "") or qa.get("adversarial_answer", "") or "")
        cat_raw = qa["category"]
        cat = CATEGORY_MAP.get(cat_raw, f"cat-{cat_raw}") if isinstance(cat_raw, int) else str(cat_raw)
        if cat == "adversarial":
            results.append({"question": q, "reference": ref, "predicted": "I don't know",
                             "category": cat, "tokens_in": 0, "tokens_out": 0})
            continue
        n_real += 1
        # retrieve
        try:
            r = retrieve_fn(q, TOP_K)
            if isinstance(r, str):
                ctx = r
            else:
                # default formatter
                ctx = "\n".join(f"- {m if isinstance(m, str) else m.get('content', str(m))}" for m in r)
        except Exception as e:
            ctx = ""
            print(f"  Q{i+1} retrieve ERR: {type(e).__name__}: {str(e)[:80]}")
        # QA
        pred, tok_in, tok_out = call_qa_llm(client, ctx, qdate, q)
        results.append({"question": q, "reference": ref, "predicted": pred,
                         "category": cat, "tokens_in": tok_in, "tokens_out": tok_out})
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(qa_pairs)}] avg tok={sum(r['tokens_in']+r['tokens_out'] for r in results)//(i+1)}",
                  flush=True)
    qa_elapsed = time.time() - qa_t0
    print(f"  qa done: {qa_elapsed:.0f}s")

    # --- WRITE detailed.json ---
    out_dir = RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    detailed_path = out_dir / f"{name}_detailed.json"
    payload = {
        "conversation_id": cid,
        "experiment_name": name,
        "ingest": {"batches": (len(turns)+BATCH_TURNS-1)//BATCH_TURNS, "memories_added": total_added,
                   "elapsed_s": round(ing_elapsed, 1)},
        "qa_results": results,
    }
    with open(detailed_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # --- JUDGE ---
    print(f"\n[judge] {JUDGE_MODEL} judging {n_real} non-adv questions ...")
    verdict_path = out_dir / f"{name}_memgas_verdicts.jsonl"
    judge_t0 = time.time()
    subprocess.run([sys.executable, str(JUDGE_SCRIPT),
                    "--input", str(detailed_path),
                    "--judge-provider", JUDGE_PROVIDER,
                    "--judge-model", JUDGE_MODEL], check=True)
    judge_elapsed = time.time() - judge_t0

    # --- METRICS ---
    cor = tot = 0
    cat_stats = defaultdict(lambda: {"cor": 0, "tot": 0})
    if verdict_path.exists():
        with open(verdict_path, encoding="utf-8") as f:
            for line in f:
                v = json.loads(line)
                if v.get("category") == "adversarial": continue
                tot += 1
                cs = cat_stats[v.get("category", "?")]
                cs["tot"] += 1
                if v.get("verdict") == "correct":
                    cor += 1; cs["cor"] += 1
    acc = 100 * cor / tot if tot else 0
    non_adv = [r for r in results if r["category"] != "adversarial"]
    avg_tok = sum(r["tokens_in"] + r["tokens_out"] for r in non_adv) / len(non_adv) if non_adv else 0

    summary = {
        "name": name,
        "judge_J": round(acc, 2),
        "judge_model": JUDGE_MODEL,
        # Legacy alias retained for compatibility with older result readers.
        "4o_J": round(acc, 2),
        "N": tot,
        "avg_qa_tokens": round(avg_tok),
        "ingest_batches": (len(turns)+BATCH_TURNS-1)//BATCH_TURNS,
        "ingest_memories_added": total_added,
        "ingest_elapsed_s": round(ing_elapsed, 1),
        "qa_elapsed_s": round(qa_elapsed, 1),
        "judge_elapsed_s": round(judge_elapsed, 1),
        "per_category": {k: {"acc": round(100*v["cor"]/v["tot"], 2) if v["tot"] else 0,
                              "n": v["tot"]} for k, v in cat_stats.items()},
    }
    with open(out_dir / f"{name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*70}")
    print(f"  SUMMARY: {name}")
    print(f"{'='*70}")
    print(f"  Judge-J ({JUDGE_MODEL}): {acc:.2f}% ({cor}/{tot})")
    print(f"  Avg tokens: {avg_tok:.0f}/Q")
    print(f"  Ingest:     {summary['ingest_batches']} batches, {total_added} mems, {ing_elapsed:.0f}s")
    print(f"  QA time:    {qa_elapsed:.0f}s   Judge: {judge_elapsed:.0f}s")
    for cat, st in cat_stats.items():
        print(f"    {cat:<14} {st['cor']}/{st['tot']} = {100*st['cor']/st['tot']:.1f}%" if st['tot'] else f"    {cat}: -")
    print(f"\nOutput: {out_dir}")
    return summary
