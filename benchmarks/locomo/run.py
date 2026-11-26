"""Portable stringent LoCoMo runner; no network calls in --validate-only mode.

This repaired reference implementation does not silently overwrite historical
artifacts or equate new explicit channel variants with ambiguous paper labels.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.longmemeval.clients import APIClients, ModelStack
from benchmarks.locomo.prompts import WRITE_PROMPT, QA_PROMPT, JUDGE_PROMPT, RERANK_INSTRUCTION
from experiments.common import BM25Index, cosine
from research_loop.build_tnorm2b import display_text

CATEGORY_MAP = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
CHANNELS = {"structural", "dense", "lexical"}
VERSION = "locomo-stringent-reference-v1"


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def source_hashes() -> dict[str, str]:
    """Invalidate protocol/memory reuse after implementation changes."""
    paths = ("benchmarks/locomo/run.py", "benchmarks/locomo/prompts.py",
             "benchmarks/longmemeval/clients.py", "experiments/common.py",
             "research_loop/build_tnorm2.py", "research_loop/build_tnorm2b.py")
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def extract_turns(conversation: dict) -> list[dict]:
    """Use official session order, turn dates, and supplied image captions."""
    data = conversation["conversation"]
    keys = sorted((key for key in data if re.fullmatch(r"session_\d+", key)),
                  key=lambda key: int(key.split("_")[1]))
    result = []
    for key in keys:
        for turn in data[key]:
            text = str(turn.get("text") or "")
            if turn.get("blip_caption"):
                text += f" (image: {turn['blip_caption']})"
            result.append({"timestamp": data.get(f"{key}_date_time", ""),
                           "speaker": turn.get("speaker", "?"), "text": text})
    return result


def question_date(conversation: dict) -> str:
    data = conversation["conversation"]
    keys = [key for key in data if re.fullmatch(r"session_\d+_date_time", key)]
    if not keys:
        return ""
    return str(data[max(keys, key=lambda key: int(key.split("_")[1]))])[:60]


def group_indices(count: int, size: int, mode: str, seed: int, conv_id: str = "") -> list[list[int]]:
    """Match historical conv-derived shuffle and median-source group ordering."""
    if size <= 0 or count < 0:
        raise ValueError("Invalid group size/count")
    indices = list(range(count))
    if mode == "shuffled":
        payload = f"mgtm-grouping-v1\0{seed}\0{conv_id}".encode("utf-8")
        derived_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        random.Random(derived_seed).shuffle(indices)
    elif mode != "chronological":
        raise ValueError(mode)
    groups = [sorted(indices[start:start + size]) for start in range(0, count, size)]
    if mode == "shuffled":
        groups.sort(key=lambda group: (group[len(group) // 2], group[0], len(group)))
    return groups


def writer_prompt(turns: list[dict], batch_size: int) -> str:
    # Preserve the historical fixed-width instruction even in a short last group.
    template = WRITE_PROMPT.replace("batch of 20 dialogue turns", f"batch of {batch_size} dialogue turns")
    rendered = "\n".join(f"[{turn['timestamp']}] {turn['speaker']}: {turn['text']}" for turn in turns)
    return template.replace("{batch}", rendered)


def top(items: list[dict], vector: list, count: int) -> list[dict]:
    # Python's stable sort preserves stored fact-ID order on score ties.
    return sorted(items, key=lambda item: cosine(vector, item["emb"]), reverse=True)[:count]


def assemble(facts: list[dict], summaries: list[dict], include_parents: bool = True) -> str:
    """Group selected facts in first-parent-appearance order, without expansion."""
    if not include_parents:
        return "\n".join(f"- {fact['text']}" for fact in facts)
    summary_by_id = {summary["id"]: summary for summary in summaries}
    groups: dict[Any, list[dict]] = {}
    for fact in facts:
        groups.setdefault(fact.get("parent_summary_id"), []).append(fact)
    lines = []
    for parent, children in groups.items():
        if parent in summary_by_id:
            lines.append(f"[Summary] {summary_by_id[parent]['text']}")
            lines.extend(f"  - {fact['text']}" for fact in children)
        else:
            lines.extend(f"- {fact['text']}" for fact in children)
    return "\n".join(lines)


def build_memory(turns: list[dict], groups: list[list[int]], clients: Any, args: Any) -> dict:
    summaries, facts = [], []
    for block, indices in enumerate(groups):
        raw = clients.generate(writer_prompt([turns[index] for index in indices], args.batch_size),
                               model=clients.stack.writer, tag="write", max_tokens=3000, json_mode=True)
        result = json.loads(raw)
        summary = result.get("batch_summary")
        values = result.get("atomic_facts")
        if not isinstance(summary, str) or not summary.strip() or not isinstance(values, list):
            raise ValueError(f"Writer returned invalid tree for block {block}; refusing partial memory")
        if any(not isinstance(value, str) for value in values):
            raise ValueError(f"Writer facts must be strings in block {block}")
        values = [value.strip() for value in values if value.strip()]
        summary = summary.strip()
        vectors = clients.embed([summary] + values)
        if len(vectors) != len(values) + 1:
            raise ValueError("Embedding count mismatch")
        summaries.append({"id": block, "text": summary, "emb": vectors[0]})
        for value, vector in zip(values, vectors[1:]):
            shown = value if args.temporal_mode == "off" else display_text(value)
            if args.temporal_mode == "legacy-reembed" and shown != value:
                vector = clients.embed([shown])[0]
            facts.append({"id": len(facts), "parent_summary_id": block, "raw_text": value,
                          "text": shown, "emb": vector})
    return {"SUMMARIES": summaries, "FACTS": facts, "groups": groups}


def retrieve(memory: dict, question: str, clients: Any, args: Any) -> tuple[str, dict]:
    summaries, facts = memory["SUMMARIES"], memory["FACTS"]
    qv = clients.embed([question])[0]
    channels = set(args.channels.split(","))
    found: dict[str, list[int]] = {}
    candidates: dict[int, dict] = {}
    if "structural" in channels:
        parent_ids = [item["id"] for item in top(summaries, qv, args.top_summaries)]
        selected = [fact for parent in parent_ids for fact in facts if fact["parent_summary_id"] == parent]
        found["structural"] = [fact["id"] for fact in selected]
        candidates.update((fact["id"], fact) for fact in selected)
    if "dense" in channels:
        selected = top(facts, qv, args.dense_facts)
        found["dense"] = [fact["id"] for fact in selected]
        candidates.update((fact["id"], fact) for fact in selected)
    if "lexical" in channels:
        # Instance-local rebuild prevents stale indices across equal-sized stores.
        bm25 = BM25Index(k1=1.5, b=0.75)
        for fact in facts:
            bm25.add(fact["id"], fact["text"])
        found["lexical"] = [fid for fid, _ in bm25.search(question, args.bm25_facts)]
        by_id = {fact["id"]: fact for fact in facts}
        candidates.update((fid, by_id[fid]) for fid in found["lexical"])
    capped = top(list(candidates.values()), qv, args.candidate_cap)
    if capped and not args.no_rerank:
        scores = clients.rerank(question, [fact["text"] for fact in capped], RERANK_INSTRUCTION)
        if len(scores) != len(capped):
            raise ValueError("Rerank count mismatch")
        selected = [item for item, score in sorted(zip(capped, scores), key=lambda pair: pair[1], reverse=True)][:args.top_k]
    else:
        selected = capped[:args.top_k]
    return assemble(selected, summaries, not args.omit_parent_summaries), {
        "channels": found, "union_ids": list(candidates), "capped_ids": [fact["id"] for fact in capped],
        "selected_ids": [fact["id"] for fact in selected], "candidate_pool": len(candidates),
        "rerank_input": 0 if args.no_rerank else len(capped), "selected": len(selected)}


def parse_judge(text: str) -> bool:
    lower = text.strip().lower()
    if "[[yes]]" in lower and "[[no]]" not in lower:
        return True
    if "[[no]]" in lower and "[[yes]]" not in lower:
        return False
    if lower in {"yes", "no"}:
        return lower == "yes"
    raise ValueError("Malformed judge response; refusing to silently count it as incorrect")


def usage_delta(after: dict, before: dict, stage: str) -> dict:
    return {key: after.get(stage, {}).get(key, 0) - before.get(stage, {}).get(key, 0)
            for key in ("prompt_tokens", "output_tokens", "thought_tokens", "calls")}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path)
    result.add_argument("--output", type=Path)
    result.add_argument("--cache-dir", type=Path)
    result.add_argument("--provider", choices=("gemini", "deepseek"), default="gemini")
    for role in ("writer", "answerer", "judge"):
        result.add_argument(f"--{role}-model")
    result.add_argument("--conv", action="append", help="Optional sample_id; may be repeated")
    result.add_argument("--limit-conversations", type=int)
    result.add_argument("--limit-questions", type=int, help="Per conversation; marks run as a subset")
    result.add_argument("--batch-size", type=int, default=20)
    result.add_argument("--top-summaries", type=int, default=10)
    result.add_argument("--dense-facts", type=int, default=20)
    result.add_argument("--bm25-facts", type=int, default=20)
    result.add_argument("--candidate-cap", type=int, default=120)
    result.add_argument("--top-k", type=int, default=30)
    result.add_argument("--channels", default="structural,dense,lexical")
    result.add_argument("--no-rerank", action="store_true")
    result.add_argument("--omit-parent-summaries", action="store_true")
    result.add_argument("--temporal-mode", choices=("raw-vector", "legacy-reembed", "off"), default="raw-vector")
    result.add_argument("--grouping-mode", choices=("chronological", "shuffled"), default="chronological")
    result.add_argument("--seed", type=int, default=0, help="Membership shuffle only; not an API seed")
    result.add_argument("--validate-only", action="store_true")
    return result


def main() -> None:
    arg_parser = parser()
    args = arg_parser.parse_args()
    if not set(args.channels.split(",")) <= CHANNELS or not args.channels:
        arg_parser.error("--channels must be a comma-separated subset of structural,dense,lexical")
    for name in ("batch_size", "top_summaries", "dense_facts", "bm25_facts", "candidate_cap", "top_k"):
        if getattr(args, name) <= 0:
            arg_parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("limit_conversations", "limit_questions"):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            arg_parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.candidate_cap > 500 and not args.no_rerank:
        arg_parser.error("Qwen3 accepts at most 500 candidates")
    if args.top_k > args.candidate_cap:
        arg_parser.error("--top-k cannot exceed --candidate-cap")
    stack = ModelStack.for_provider(args.provider)
    stack = replace(stack, **{role: getattr(args, role + "_model") for role in ("writer", "answerer", "judge")
                              if getattr(args, role + "_model")})
    implementation = source_hashes()
    protocol = {"version": VERSION, "stack": asdict(stack), "source_hashes": implementation, "settings": {
        name: value for name, value in vars(args).items()
        if name not in {"data", "output", "cache_dir", "validate_only"}},
        "prompts": {name: hashlib.sha256(value.encode("utf-8")).hexdigest() for name, value in {
            "write": WRITE_PROMPT, "qa": QA_PROMPT, "judge": JUDGE_PROMPT,
            "rerank": RERANK_INSTRUCTION}.items()}}
    conversations = []
    if args.data:
        conversations = json.loads(args.data.read_text(encoding="utf-8"))
        if not isinstance(conversations, list):
            raise ValueError("LoCoMo data must be a JSON array")
        ids = [row.get("sample_id") for row in conversations]
        if any(not isinstance(cid, str) or not cid for cid in ids) or len(set(ids)) != len(ids):
            raise ValueError("Conversation sample_id values must be unique nonempty strings")
        protocol["dataset_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
        if args.conv:
            requested = set(args.conv)
            conversations = [row for row in conversations if row.get("sample_id") in requested]
            if {row.get("sample_id") for row in conversations} != requested:
                raise ValueError("One or more --conv IDs were not found")
        if args.limit_conversations:
            conversations = conversations[:args.limit_conversations]
        for row in conversations:
            if not extract_turns(row):
                raise ValueError("Conversation has no source turns")
            for qa in row["qa"]:
                if not {"question", "answer", "category"} <= set(qa):
                    raise ValueError("QA item must include question, answer and category")
                if int(qa["category"]) not in {*CATEGORY_MAP, 5}:
                    raise ValueError("Unknown official LoCoMo category")
        protocol["conversation_count"] = len(conversations)
        protocol["question_count"] = sum(len([qa for qa in row["qa"] if int(qa["category"]) != 5]
                                              [:args.limit_questions]) for row in conversations)
    if args.validate_only:
        print(json.dumps({"validated": True, "network_calls": 0, "protocol": protocol}, indent=2))
        return
    if not conversations or not args.output or not args.cache_dir:
        arg_parser.error("A nonempty --data, --output and --cache-dir are required")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_file = args.output / "protocol.json"
    if not protocol_file.exists() and any(args.output.iterdir()):
        raise ValueError("Output contains artifacts without protocol.json; use a new empty directory")
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Output directory belongs to another protocol; use a new directory")
    save_json(protocol_file, protocol)
    clients = APIClients(args.cache_dir, stack)
    save_json(args.output / "current_invocation_usage.json", clients.usage.snapshot())
    all_rows = []
    write_usage = []
    for conversation in conversations:
        cid = str(conversation["sample_id"])
        slug = digest(cid)[:16]  # do not trust a dataset ID as a filesystem path
        directory = args.output / slug
        directory.mkdir(exist_ok=True)
        turns = extract_turns(conversation)
        groups = group_indices(len(turns), args.batch_size, args.grouping_mode, args.seed, cid)
        memory_key = digest({"version": VERSION, "construction_source_hashes": implementation,
                             "turns": turns, "groups": groups, "writer": stack.writer,
                             "embedding": stack.embedding, "prompt": WRITE_PROMPT,
                             "batch_size": args.batch_size, "temporal": args.temporal_mode})
        memory_file = args.cache_dir / "memories" / f"{memory_key}.json.gz"
        if memory_file.exists():
            with gzip.open(memory_file, "rt", encoding="utf-8") as handle:
                memory = json.load(handle)
            if memory.get("fingerprint") != memory_key:
                raise ValueError("Cached memory fingerprint mismatch")
        else:
            before = clients.usage.snapshot()
            memory = build_memory(turns, groups, clients, args)
            memory["write_usage"] = usage_delta(clients.usage.snapshot(), before, "write")
            memory["fingerprint"] = memory_key
            memory_file.parent.mkdir(parents=True, exist_ok=True)
            temp = memory_file.with_suffix(".tmp")
            with gzip.open(temp, "wt", encoding="utf-8") as handle:
                json.dump(memory, handle)
            temp.replace(memory_file)
        write_usage.append(memory["write_usage"])
        save_json(directory / "memory_manifest.json", {"conversation": cid, "fingerprint": memory_key,
                  "groups": groups, "tree_count": len(memory["SUMMARIES"]), "fact_count": len(memory["FACTS"]),
                  "write_usage": memory["write_usage"]})
        rows_path = directory / "rows.json"
        rows = json.loads(rows_path.read_text(encoding="utf-8")) if rows_path.exists() else []
        questions = [qa for qa in conversation["qa"] if int(qa["category"]) != 5][:args.limit_questions]
        for index, qa in enumerate(questions):
            if index < len(rows):
                continue
            context, trace = retrieve(memory, qa["question"], clients, args)
            before = clients.usage.snapshot()
            answer = clients.generate(qa["question"], system=QA_PROMPT.format(
                                      context=context, qdate=question_date(conversation), question=qa["question"]),
                                      model=stack.answerer, tag="qa", max_tokens=500)
            qa_usage = usage_delta(clients.usage.snapshot(), before, "qa")
            before = clients.usage.snapshot()
            verdict = clients.generate(JUDGE_PROMPT.format(question=qa["question"], reference=str(qa["answer"]),
                                       predicted=answer), model=stack.judge, tag="judge", max_tokens=200)
            rows.append({"conversation": cid, "index": index, "question": qa["question"], "reference": qa["answer"],
                         "category": CATEGORY_MAP[int(qa["category"])], "predicted": answer,
                         "correct": parse_judge(verdict), "judge_response": verdict, "context": context,
                         "retrieval": trace, "qa_usage": qa_usage,
                         "judge_usage": usage_delta(clients.usage.snapshot(), before, "judge")})
            save_json(rows_path, rows)
            save_json(args.output / "current_invocation_usage.json", clients.usage.snapshot())
        all_rows.extend(rows)
        print(f"{cid}: {len(rows)}/{len(questions)} questions complete", flush=True)
    metrics = {}
    for label in ["overall"] + list(CATEGORY_MAP.values()):
        selected = [row for row in all_rows if label == "overall" or row["category"] == label]
        metrics[label] = {"n": len(selected), "correct": sum(row["correct"] for row in selected),
                          "accuracy_percent": 100 * sum(row["correct"] for row in selected) / len(selected) if selected else None}
    metrics["answer_input_per_question"] = sum(row["qa_usage"]["prompt_tokens"] for row in all_rows) / len(all_rows) if all_rows else None
    for stage in ("qa", "judge"):
        metrics[f"{stage}_usage_including_resumed_rows"] = {
            key: sum(row[f"{stage}_usage"][key] for row in all_rows)
            for key in ("prompt_tokens", "output_tokens", "thought_tokens", "calls")}
    metrics["write_usage_including_reused_memory"] = {key: sum(row[key] for row in write_usage)
                                                     for key in ("prompt_tokens", "output_tokens", "thought_tokens", "calls")}
    metrics["note"] = "Reference rerun; not a claim to reproduce historical stochastic scores. Seed controls grouping only."
    save_json(args.output / "metrics.json", metrics)
    save_json(args.output / "current_invocation_usage.json", clients.usage.snapshot())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
