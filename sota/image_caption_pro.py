"""Read LoCoMo image URLs with gemini-2.5-pro and return QA-oriented descriptions.

For turns that carry an `img_url`, we replace LoCoMo's own `blip_caption` (which is short and
often wrong) with a gemini-2.5-pro reading of the actual image. Disk-cached per URL.
Own prompt (the upstream Mirix-AI/MIRIX repo has no standalone image-caption prompt — its
vision handling is embedded in multi-agent screen-monitor prompts), tuned for LoCoMo QA:
people / objects / brands+titles / setting / visible-text-transcribed.

Fallback chain per image: gemini-2.5-pro -> gemini-2.5-flash -> LoCoMo blip_caption.
"""
import os, json, time, hashlib
from pathlib import Path
from openai import OpenAI

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL_CHAIN = ["gemini-2.5-pro", "gemini-2.5-flash"]
CACHE_DIR = Path(__file__).resolve().parent / "img_cache_pro"
CACHE_DIR.mkdir(exist_ok=True)
TIMEOUT = 60.0

CAPTION_PROMPT = (
    "You are an image describer for a long-term conversational memory system used to answer "
    "questions later. Describe the image in 1-4 sentences capturing CONCRETE, queryable details:\n"
    "- People: count, apparent relationships, what they are doing.\n"
    "- Objects: names, quantities, and any brand names / titles / logos visible.\n"
    "- Setting: place type, indoor/outdoor, event/occasion, time of day if clear.\n"
    "- Visible text: transcribe EXACTLY any signs, captions, posters, book/album covers, labels.\n"
    "- The main subject or purpose of the image (e.g., a specific mural, a brochure, a painting).\n"
    "Be factual and specific. Do NOT speculate beyond what is visible. No emotional commentary. "
    "Do NOT start with 'the image shows' — state the content directly."
)

_client = None


def _cli():
    global _client
    if _client is None:
        _client = OpenAI(base_url=ENDPOINT, api_key=os.environ["GEMINI_API_KEY"], timeout=TIMEOUT)
    return _client


def _norm_url(img_url):
    if isinstance(img_url, list):
        return img_url[0] if img_url else ""
    return img_url or ""


def _cache_path(url):
    return CACHE_DIR / f"{hashlib.md5(url.encode('utf-8')).hexdigest()}.json"


def read_cached(img_url):
    """Return cached caption (incl. blip_fallback) or None if not yet captioned."""
    url = _norm_url(img_url)
    if not url:
        return None
    cp = _cache_path(url)
    if cp.exists():
        try:
            return json.loads(cp.read_text(encoding="utf-8")).get("caption")
        except Exception:
            return None
    return None


def write_fallback(img_url, blip):
    """Persist the LoCoMo blip caption as the final fallback for an image we couldn't read."""
    url = _norm_url(img_url)
    if not url:
        return
    _cache_path(url).write_text(json.dumps({"url": url, "caption": blip, "model": "blip_fallback"},
                                           ensure_ascii=False), encoding="utf-8")


def caption_once(img_url):
    """One pass: ONE attempt per model (no sleep-retry). Returns a successful pro/flash caption
    or None. A successful read is cached; failures are NOT cached (so they can be retried later).
    A prior successful cache short-circuits; a prior blip_fallback is re-attempted."""
    url = _norm_url(img_url)
    if not url:
        return None
    cp = _cache_path(url)
    if cp.exists():
        try:
            d = json.loads(cp.read_text(encoding="utf-8"))
            if d.get("model") != "blip_fallback" and d.get("caption"):
                return d["caption"]            # already successfully read
        except Exception:
            pass
    cli = _cli()
    for model in MODEL_CHAIN:
        try:
            resp = cli.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": CAPTION_PROMPT},
                          {"role": "user", "content": [
                              {"type": "image_url", "image_url": {"url": url}},
                              {"type": "text", "text": "Describe this image."}]}],
                max_tokens=2000, temperature=0,
                extra_body={"reasoning_effort": "minimal"})
            cap = (resp.choices[0].message.content or "").strip()
            if cap:
                cp.write_text(json.dumps({"url": url, "caption": cap, "model": model},
                                         ensure_ascii=False), encoding="utf-8")
                return cap
        except Exception:
            continue   # one shot per model, no sleep — failures handled by the retry pass
    return None


def caption_image(img_url, fallback=None):
    """Cache-first lookup used at build time (after precaption has finalized every URL)."""
    c = read_cached(img_url)
    if c is not None:
        return c
    c = caption_once(img_url)
    return c if c is not None else fallback
