"""Build the V2 (max-coverage) ingest cache, SEPARATE from the paper baseline.

Step 1: re-ingest each conv with INGEST_PROMPT_V2 (max_tokens raised — V2 emits more/richer
        facts) -> sota/cache_v2_raw/<conv>.pkl
Step 2: apply the SAME deterministic tnorm2 temporal resolver as the baseline -> sota/cache_v2/<conv>.pkl
        (so the only change vs the SOTA retrieval pipeline is the extraction prompt)
"""
import sys, json, pickle, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("autoresearch_loop", "experiments", "research_loop", "."):
    sys.path.insert(0, str(ROOT / p))
import round3_camp_a_mgtm as base
from harness import load_conv, extract_turn_stream, BATCH_TURNS, chunk
from build_tnorm2 import process as tnorm_process
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import INGEST_PROMPT_V2

CONVS = ["conv-26", "conv-30", "conv-41", "conv-42", "conv-43",
         "conv-44", "conv-47", "conv-48", "conv-49", "conv-50"]
HERE = Path(__file__).resolve().parent
RAW = HERE / "cache_v2_raw"; RAW.mkdir(exist_ok=True)
OUT = HERE / "cache_v2"; OUT.mkdir(exist_ok=True)
INGEST_MAX_TOKENS = 8000   # V2 emits 15-40 rich facts; baseline 3000 would truncate


def ingest_v2(turns):
    client = base.get_chat_client()
    prompt = INGEST_PROMPT_V2.replace("{batch}", base.format_batch(turns))
    summary, facts = "", []
    for retry in range(3):
        try:
            resp = client.chat.completions.create(
                model=base.CHAT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=INGEST_MAX_TOKENS, temperature=0, reasoning_effort="none")
            data = json.loads(resp.choices[0].message.content or "{}")
            summary = str(data.get("batch_summary", "")).strip()
            facts = [str(f).strip() for f in data.get("atomic_facts", []) if str(f).strip()]
            break
        except Exception as e:
            if retry < 2:
                time.sleep(3 * (retry + 1))
            else:
                print(f"    [ingest fail] {type(e).__name__}: {str(e)[:80]}", flush=True)
    if not summary and not facts:
        return 0
    to_embed = ([summary] if summary else []) + facts
    vecs = base.embed_batch(to_embed)
    pid = None
    if summary:
        sid = len(base.SUMMARIES)
        base.SUMMARIES.append({"id": sid, "text": summary, "emb": vecs[0]})
        pid = sid; fv = vecs[1:]
    else:
        fv = vecs
    for f, v in zip(facts, fv):
        fid = len(base.FACTS)
        base.FACTS.append({"id": fid, "parent_summary_id": pid, "text": f, "emb": v})
    return len(facts) + (1 if summary else 0)


def build(convs=None):
    for cid in (convs or CONVS):
        raw = RAW / f"{cid}.pkl"; out = OUT / f"{cid}.pkl"
        if out.exists():
            print(f"[{cid}] cache_v2 exists, skip", flush=True); continue
        if not raw.exists():
            base.SUMMARIES = []; base.FACTS = []
            turns = extract_turn_stream(load_conv(cid))
            nb = (len(turns) + BATCH_TURNS - 1) // BATCH_TURNS
            print(f"[{cid}] ingest {len(turns)} turns / {nb} batches (V2)", flush=True)
            t0 = time.time()
            for i, b in enumerate(chunk(turns, BATCH_TURNS), 1):
                ingest_v2(b)
                if i % 5 == 0 or i == nb:
                    print(f"  {cid} {i}/{nb} ({time.time()-t0:.0f}s) facts={len(base.FACTS)}", flush=True)
            pickle.dump({"SUMMARIES": base.SUMMARIES, "FACTS": base.FACTS}, open(raw, "wb"))
            print(f"[{cid}] RAW: {len(base.SUMMARIES)} sums / {len(base.FACTS)} facts "
                  f"(avg {len(base.FACTS)/max(1,len(base.SUMMARIES)):.1f} facts/sum)", flush=True)
        c, n = tnorm_process(raw, out)
        print(f"[{cid}] tnorm resolved {c}/{n} facts -> cache_v2", flush=True)
    print("CACHE_V2 BUILT", flush=True)


if __name__ == "__main__":
    build(sys.argv[1:] or None)
