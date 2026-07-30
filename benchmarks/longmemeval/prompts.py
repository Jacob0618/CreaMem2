"""Frozen prompts for the LongMemEval-s MGTM reference pipeline."""

from __future__ import annotations


WRITE_PROMPT = """You analyze a batch of {unit_count} dialogue {unit_label} and emit a 2-level memory.

Output STRICT JSON: {{"batch_summary": "<3-4 sentence summary of main events/topics>",
                     "atomic_facts": ["<fact 1>", "<fact 2>", ...]}}.

CRITICAL - TIME PHRASES:
You MUST preserve verbatim relative time expressions exactly as spoken in the atomic_facts.
NEVER normalize them to absolute dates:
  "last Friday" stays "last Friday"
  "two weeks ago" stays "two weeks ago"
  "yesterday" / "today" / "next Tuesday" stays as-is
  "10 years ago" stays "10 years ago"
The downstream system needs these phrases for temporal reasoning.

You MAY include the speaker-turn timestamp in parentheses for absolute reference, e.g.:
  "Melanie went to the pottery workshop last Friday (said on 2023-07-15 evening)"

For the batch_summary: 3-4 sentences capturing the narrative arc and main entities/events. Include the date range of the batch if known.

For atomic_facts: 10-70 atomic statements, ~10-25 words each, resolved pronouns, preserving verbatim time phrases.

For LongMemEval memory, prioritize user-specific experiences, attributes, preferences, plans, decisions, and recommendations that may be asked about later. Compress long general-purpose explanations or enumerated how-to lists into a small number of faithful topic-level facts instead of creating one fact per list item.

Dialogue batch:
{batch}"""


QA_SYSTEM_PROMPT = (
    "You are an intelligent dialog bot. You will be shown History "
    "Dialogs. Please read, memorize, and understand the given Dialogs, "
    "then generate one concise, coherent and helpful response for the "
    "Question.\n\n"
    "History Dialogs: {context}\n\n"
    "Question Date: {qdate}\n\n"
    "Question: {question}"
)


JUDGE_PROMPT = (
    "I will give you a question, a reference answer, and a response from a model. "
    "Please answer [[yes]] if the response contains the reference answer. Otherwise, "
    "answer [[no]]. If the response is equivalent to the correct answer or contains "
    "all the intermediate steps to get the reference answer, you should also answer "
    "[[yes]]. If the response only contains a subset of the information required by "
    "the answer, answer [[no]].\n\n"
    "Question: {question}\n"
    "Reference answer: {reference}\n"
    "Response: {predicted}"
)


RERANK_INSTRUCTION = (
    "Given a question about a conversation, retrieve dialogue facts that "
    "answer it, attending to dates and time."
)


__all__ = [
    "JUDGE_PROMPT",
    "QA_SYSTEM_PROMPT",
    "RERANK_INSTRUCTION",
    "WRITE_PROMPT",
]
