"""Build the image-enhanced V2 cache (NEW data store, separate from cache_v2).

Difference vs cache_v2: for every dialogue turn carrying an `img_url`, replace LoCoMo's
`blip_caption` with a gemini-2.5-pro reading of the actual image. Turns without an img_url
keep their blip_caption. Everything else (INGEST_PROMPT_V2 extraction, tnorm2 temporal layer)
is identical, so the only variable is image grounding.

Steps:
  1. pre-caption all unique img_urls (concurrent, disk-cached) -> sota/img_cache_pro/
  2. build image-aware 20-turn batches -> INGEST_PROMPT_V2 -> sota/cache_v2_img_raw/
  3. tnorm2 temporal resolver -> sota/cache_v2_img/
"""
import sys, pickle, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("autoresearch_loop", "experiments", "research_loop", "."):
    sys.path.insert(0, str(ROOT / p))
import round3_camp_a_mgtm as base
from harness import load_conv, BATCH_TURNS, chunk
from build_tnorm2 import process as tnorm_process
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_cache_v2 import ingest_v2
from image_caption_pro import caption_once, read_cached, write_fallback, _norm_url

CONVS = ["conv-26", "conv-30", "conv-41", "conv-42", "conv-43",
         "conv-44", "conv-47", "conv-48", "conv-49", "conv-50"]
RAW = HERE / "cache_v2_img_raw"; RAW.mkdir(exist_ok=True)
OUT = HERE / "cache_v2_img"; OUT.mkdir(exist_ok=True)


def _img_turns(conv):
    """Image-aware turn stream: pro caption for img_url turns, blip otherwise."""
    cd = conv["conversation"]
    skeys = sorted([k for k in cd if k.startswith("session_") and not k.endswith("_date_time")],
                   key=lambda x: int(x.split("_")[1]))
    turns = []
    for k in skeys:
        ts = cd.get(f"{k}_date_time", "")
        for t in cd[k]:
            txt = t.get("text") or ""
            url = _norm_url(t.get("img_url"))
            blip = t.get("blip_caption")
            if url:
                cap = read_cached(t.get("img_url")) or blip   # precaption finalized every URL
                if cap:
                    txt = f"{txt} (image: {cap})"
            elif blip:
                txt = f"{txt} (image: {blip})"
            turns.append({"session": k, "timestamp": ts, "speaker": t.get("speaker", "?"), "text": txt})
    return turns


def _precaption_all():
    """Single-threaded, fail-fast captioning of every unique img_url.
    Pass 1: one attempt each. Pass 2: retry only the ones that failed.
    Finalize: write the LoCoMo blip caption as fallback for any still unread (so the build
    never stalls re-trying a dead URL)."""
    jobs = {}  # url -> blip fallback
    for cid in CONVS:
        cd = load_conv(cid)["conversation"]
        for k in cd:
            if k.startswith("session_") and not k.endswith("_date_time") and isinstance(cd[k], list):
                for t in cd[k]:
                    u = _norm_url(t.get("img_url"))
                    if u and u not in jobs:
                        jobs[u] = t.get("blip_caption")
    items = list(jobs.items())

    def one_pass(todo, label):
        t0 = time.time(); failed = []
        for i, (url, blip) in enumerate(todo, 1):
            if caption_once(url) is None:
                failed.append((url, blip))
            if i % 50 == 0:
                print(f"  [{label}] {i}/{len(todo)} done, {len(failed)} failed ({time.time()-t0:.0f}s)", flush=True)
        print(f"[{label}] {len(todo)-len(failed)}/{len(todo)} read, {len(failed)} failed ({time.time()-t0:.0f}s)", flush=True)
        return failed

    print(f"[precaption] {len(items)} unique image URLs (single-thread, gemini-2.5-pro)", flush=True)
    failed = one_pass(items, "pass1")
    if failed:
        print(f"[precaption] retrying {len(failed)} failed images once...", flush=True)
        failed = one_pass(failed, "pass2-retry")
    for url, blip in failed:          # still unread -> blip fallback so build can proceed
        write_fallback(url, blip)
    print(f"[precaption] DONE — {len(failed)} images fell back to blip_caption", flush=True)


def build(convs=None):
    _precaption_all()
    for cid in (convs or CONVS):
        raw = RAW / f"{cid}.pkl"; out = OUT / f"{cid}.pkl"
        if out.exists():
            print(f"[{cid}] cache_v2_img exists, skip", flush=True); continue
        if not raw.exists():
            base.SUMMARIES = []; base.FACTS = []
            turns = _img_turns(load_conv(cid))
            nb = (len(turns) + BATCH_TURNS - 1) // BATCH_TURNS
            print(f"[{cid}] ingest {len(turns)} turns / {nb} batches (V2+img)", flush=True)
            t0 = time.time()
            for i, b in enumerate(chunk(turns, BATCH_TURNS), 1):
                ingest_v2(b)
                if i % 5 == 0 or i == nb:
                    print(f"  {cid} {i}/{nb} ({time.time()-t0:.0f}s) facts={len(base.FACTS)}", flush=True)
            pickle.dump({"SUMMARIES": base.SUMMARIES, "FACTS": base.FACTS}, open(raw, "wb"))
            print(f"[{cid}] RAW: {len(base.SUMMARIES)} sums / {len(base.FACTS)} facts", flush=True)
        c, n = tnorm_process(raw, out)
        print(f"[{cid}] tnorm resolved {c}/{n} -> cache_v2_img", flush=True)
    print("CACHE_V2_IMG BUILT", flush=True)


if __name__ == "__main__":
    build(sys.argv[1:] or None)
