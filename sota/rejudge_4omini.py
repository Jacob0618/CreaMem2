"""Re-judge the SOTA variants' existing predictions with GPT-4o-mini (OpenRouter) +
mem0 lenient judge prompt — the faithful mem0 eval protocol (mem0's paper used 4o-mini judge).

Reuses existing <variant>_detailed.json predictions (no re-QA). Writes
<variant>_4omini_metrics.json + appends results_sota_4omini.tsv.
"""
import sys, os, json, re, time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import JUDGE_PROMPT_MEM0

RESULTS = HERE / "results"
TSV = HERE / "results_sota_4omini.tsv"
VARIANTS = ["sota_dp_rerank_30", "sota_dp_rerank_50", "sota_dp_rerank_70"]
MODEL = "openai/gpt-4o-mini"
WORKERS = 8


def _client():
    return OpenAI(base_url="https://openrouter.ai/api/v1",
                  api_key=os.environ["OPENROUTER_API_KEY"], timeout=60.0)


def judge_one(client, rec):
    prompt = (JUDGE_PROMPT_MEM0.replace("{question}", rec["question"])
              .replace("{gold_answer}", str(rec["reference"]))
              .replace("{generated_answer}", str(rec["predicted"])))
    for r in range(4):
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": prompt}],
                max_tokens=200, temperature=0)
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
        except Exception:
            if r < 3:
                time.sleep(2 * (r + 1)); continue
            return False


def rejudge(variant):
    detailed = RESULTS / variant / f"{variant}_detailed.json"
    data = json.load(open(detailed, encoding="utf-8"))
    rows = data["qa_results"]
    cli = _client()
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        verdicts = list(ex.map(lambda r: judge_one(cli, r), rows))
    for r, v in zip(rows, verdicts):
        r["correct_4omini"] = v
    json.dump(data, open(detailed, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    cor = tot = 0
    cat = defaultdict(lambda: [0, 0]); pc = defaultdict(lambda: [0, 0])
    for r in rows:
        c = r["category"]; ok = r["correct_4omini"]
        tot += 1; cat[c][1] += 1; pc[r["conv"]][1] += 1
        if ok:
            cor += 1; cat[c][0] += 1; pc[r["conv"]][0] += 1
    acc = round(100 * cor / tot, 2) if tot else 0
    catacc = {k: round(100 * a / b, 1) if b else None for k, (a, b) in cat.items()}
    pcacc = {k: round(100 * a / b, 1) if b else None for k, (a, b) in sorted(pc.items())}
    k = data.get("k")
    (RESULTS / variant / f"{variant}_4omini_metrics.json").write_text(json.dumps(
        {"variant": variant, "k": k, "overall": acc, "n": tot, "per_cat": catacc,
         "per_conv": pcacc, "judge": "gpt-4o-mini (openrouter)"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{variant}] 4o-mini judge: {acc:.2f}%  ({time.time()-t0:.0f}s)  per-cat={catacc}", flush=True)
    return variant, k, acc, catacc


def main():
    global VARIANTS
    if len(sys.argv) > 1:
        VARIANTS = sys.argv[1:]
    if not TSV.exists():
        TSV.write_text("variant\tk\toverall\tn\tsingle\tmulti\ttemporal\topen\tjudge\n", encoding="utf-8")
    rows = []
    for v in VARIANTS:
        rows.append(rejudge(v))
    print("\n===== 4o-mini judge summary =====")
    print(f"{'variant':<22}{'k':>4}{'overall':>9}{'single':>8}{'multi':>8}{'temporal':>10}{'open':>7}")
    for v, k, acc, cat in rows:
        with open(TSV, "a", encoding="utf-8") as f:
            f.write(f"{v}\t{k}\t{acc}\t1540\t{cat.get('single-hop')}\t{cat.get('multi-hop')}\t"
                    f"{cat.get('temporal')}\t{cat.get('open-domain')}\tgpt-4o-mini\n")
        print(f"{v:<22}{k:>4}{acc:>9}{cat.get('single-hop','-'):>8}{cat.get('multi-hop','-'):>8}"
              f"{cat.get('temporal','-'):>10}{cat.get('open-domain','-'):>7}")


if __name__ == "__main__":
    main()
