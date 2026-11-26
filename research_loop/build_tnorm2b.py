"""Display-only temporal annotations with unchanged original fact embeddings.

Only load trusted pickle caches. The original re-embedding implementation is
preserved separately in build_tnorm2.py for legacy experiment comparisons.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tnorm2 import ANCHOR_RE, dparser, resolve


def display_text(text: str) -> str:
    """Append the historical annotation once, without altering raw text."""
    if " [resolved: " in text:
        return text
    match = ANCHOR_RE.search(text)
    if not match:
        return text
    try:
        resolved = resolve(text, dparser.parse(match.group(1)).date())
    except (ValueError, OverflowError):
        return text
    if not resolved:
        return text
    tag = "; ".join(f"{phrase}={date}" for phrase, date in dict(resolved).items())
    return text + f" [resolved: {tag}]"


def process(cache_in: Path, cache_out: Path) -> tuple[int, int]:
    if cache_in.resolve() == cache_out.resolve():
        raise ValueError("Use a separate output cache; preserve the source artifact")
    if cache_out.exists():
        raise FileExistsError(cache_out)
    with cache_in.open("rb") as handle:
        state = pickle.load(handle)
    changed = 0
    for fact in state["FACTS"]:
        old = fact["text"]
        fact["text"] = display_text(old)
        changed += fact["text"] != old
        # Deliberately never replace fact['emb'] or invoke an embedding client.
    cache_out.parent.mkdir(parents=True, exist_ok=True)
    with cache_out.open("xb") as handle:
        pickle.dump(state, handle)
    return changed, len(state["FACTS"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    changed, total = process(args.source, args.destination)
    print(f"Annotated {changed}/{total} facts; embeddings unchanged")
