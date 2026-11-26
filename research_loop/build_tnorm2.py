"""
LEGACY re-embedding temporal variant (tnorm2), retained for explicit comparison.
This is NOT the final raw-vector-preserving tnorm2b protocol. Use
build_tnorm2b.py or benchmarks/locomo/run.py for that protocol.

Post-process the BASELINE caches: for each fact that has BOTH a "(said on YYYY-MM-DD...)"
anchor AND a relative time phrase, RULE-RESOLVE the phrase to an absolute date (no LLM) and
append it. All other facts stay byte-identical (so single-hop/open are not disturbed, unlike
iter4 which re-extracted everything). Re-embed only changed facts.

Output: full_locomo/ingest_cache_tnorm2/<conv>.pkl
"""
import sys, re, pickle, glob
from pathlib import Path
from datetime import timedelta
from dateutil import parser as dparser
from dateutil.relativedelta import relativedelta

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from common import embed_one

WD = {"monday":0,"tuesday":1,"wednesday":2,"thursday":3,"friday":4,"saturday":5,"sunday":6}
ANCHOR_RE = re.compile(r"said on (\d{4}-\d{2}-\d{2})")


def resolve(text, anchor):
    """Return list of (phrase, resolved_str) found in text relative to anchor date."""
    out = []
    low = text.lower()
    def add(ph, d): out.append((ph, d))
    # N <unit> ago
    for m in re.finditer(r"(\d+|a|an|one|two|three|four|five|ten)\s+(day|week|month|year)s?\s+ago", low):
        num = {"a":1,"an":1,"one":1,"two":2,"three":3,"four":4,"five":5,"ten":10}.get(m.group(1), None)
        num = int(m.group(1)) if num is None and m.group(1).isdigit() else (num or 1)
        u = m.group(2)
        d = {"day": anchor-timedelta(days=num), "week": anchor-timedelta(weeks=num),
             "month": anchor-relativedelta(months=num), "year": anchor-relativedelta(years=num)}[u]
        add(m.group(0), str(d.year) if u == "year" else d.strftime("%Y-%m-%d"))
    # yesterday / today / tomorrow
    if "yesterday" in low: add("yesterday", (anchor-timedelta(days=1)).strftime("%Y-%m-%d"))
    if re.search(r"\btoday\b|this morning|this evening|this afternoon|tonight", low): add("today", anchor.strftime("%Y-%m-%d"))
    if "tomorrow" in low: add("tomorrow", (anchor+timedelta(days=1)).strftime("%Y-%m-%d"))
    # last/next <weekday>
    for m in re.finditer(r"(last|next|this)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", low):
        rel, wd = m.group(1), WD[m.group(2)]
        if rel == "last":
            back = (anchor.weekday() - wd) % 7 or 7
            d = anchor - timedelta(days=back)
        elif rel == "next":
            fwd = (wd - anchor.weekday()) % 7 or 7
            d = anchor + timedelta(days=fwd)
        else:
            d = anchor + timedelta(days=(wd - anchor.weekday()))
        add(m.group(0), d.strftime("%Y-%m-%d"))
    # last/next week|month|year
    if "last week" in low: add("last week", f"week of {(anchor-timedelta(weeks=1)).strftime('%Y-%m-%d')}")
    if "next week" in low: add("next week", f"week of {(anchor+timedelta(weeks=1)).strftime('%Y-%m-%d')}")
    if "last month" in low: add("last month", (anchor-relativedelta(months=1)).strftime("%Y-%m"))
    if "next month" in low: add("next month", (anchor+relativedelta(months=1)).strftime("%Y-%m"))
    if "last year" in low: add("last year", str(anchor.year-1))
    if re.search(r"\bthis year\b", low): add("this year", str(anchor.year))
    return out


def process(cache_in, cache_out):
    d = pickle.load(open(cache_in, "rb"))
    changed = 0
    for f in d["FACTS"]:
        t = f["text"]
        am = ANCHOR_RE.search(t)
        if not am: continue
        try: anchor = dparser.parse(am.group(1)).date()
        except Exception: continue
        res = resolve(t, anchor)
        if res:
            tag = "; ".join(f"{ph}={dt}" for ph, dt in dict(res).items())
            f["text"] = t + f" [resolved: {tag}]"
            f["emb"] = embed_one(f["text"])
            changed += 1
    pickle.dump(d, open(cache_out, "wb"))
    return changed, len(d["FACTS"])


if __name__ == "__main__":
    src = ROOT / "full_locomo" / "ingest_cache"
    dst = ROOT / "full_locomo" / "ingest_cache_tnorm2"; dst.mkdir(exist_ok=True)
    convs = sys.argv[1:] or [Path(p).stem for p in glob.glob(str(src / "*.pkl"))]
    for cid in convs:
        c, n = process(src / f"{cid}.pkl", dst / f"{cid}.pkl")
        print(f"[{cid}] resolved {c}/{n} facts", flush=True)
    print("TNORM2 BUILT", flush=True)
