"""Portable MemGAS-style judge adapter for the legacy LoCoMo harness.

The modern runner invokes the same prompt directly. This adapter exists so the
retained historical harness does not depend on an unpublished judge script.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.locomo.prompts import JUDGE_PROMPT
from benchmarks.locomo.run import parse_judge


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--judge-provider", choices=("google_ai", "gemini", "deepseek"), default="google_ai")
    parser.add_argument("--judge-model", default="gemini-3-flash-preview")
    args = parser.parse_args()
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    deepseek = args.judge_provider == "deepseek"
    key_name = "DEEPSEEK_API_KEY" if deepseek else "GEMINI_API_KEY"
    if not os.environ.get(key_name):
        raise RuntimeError(f"{key_name} is required")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1") if deepseek else "https://generativelanguage.googleapis.com/v1beta/openai/"
    client = OpenAI(base_url=base_url, api_key=os.environ[key_name], timeout=120.0)
    source = json.loads(args.input.read_text(encoding="utf-8"))
    rows = source.get("qa_results", []) if isinstance(source, dict) else source
    output = args.output or args.input.with_name(args.input.stem.removesuffix("_detailed") + "_memgas_verdicts.jsonl")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite judge results: {output}")
    with output.open("x", encoding="utf-8") as handle:
        for row in rows:
            if row.get("category") == "adversarial":
                continue
            prompt = JUDGE_PROMPT.format(question=row["question"], reference=str(row["reference"]), predicted=str(row["predicted"]))
            kwargs = {"extra_body": {"thinking": {"type": "disabled"}}} if deepseek else {"reasoning_effort": "low" if "pro" in args.judge_model else "none"}
            response = client.chat.completions.create(model=args.judge_model, messages=[{"role": "user", "content": prompt}],
                                                       temperature=0, max_tokens=1500 if "pro" in args.judge_model else 200, **kwargs)
            raw = response.choices[0].message.content or ""
            record = {"question": row["question"], "category": row["category"],
                      "verdict": "correct" if parse_judge(raw) else "incorrect", "raw": raw}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


if __name__ == "__main__":
    main()
