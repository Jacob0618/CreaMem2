"""Prompts used by the MemEye reference pipeline.

Keeping prompts in a plain Python module makes the released protocol easy to
inspect and prevents experiment configuration from being hidden in caches.
"""

IMAGE_READ_PROMPT = """You are reading one image for a long-term multimodal memory system.
Generate a dense, structured caption that preserves visually observable evidence for future memory questions.

Requirements:
1. Describe the current image from its pixels. Previous captions are context for continuity and change detection only.
2. Record the background or scene, concrete entities, exact colors, counts, materials, textures, and distinguishing attributes.
3. Transcribe legible text, labels, numbers, dates, brand names, chart values, and interface strings.
4. Preserve spatial relations, object attachment, occlusion, and relative positions.
5. For stateful scenes, record the current state and changes from earlier images. Preserve card hands, dashboard metrics, route landmarks, and room layouts when present.
6. Mark uncertain details briefly and never fabricate hidden or illegible content.

Use compact sections: overview; background/setting; text and numbers; inventory and counts; spatial relations; state/change clues; uncertainty.
Do not answer any future question."""


CAPTION_CONTEXT_SUMMARY_PROMPT = """Summarize this chronological window of image captions for reading later images from the same MemEye task.
Preserve image order and file names, recurring entity identities, exact labels, colors, counts, positions, and state changes. Distinguish similar but unrelated entities. Output JSON only:
{{"caption_summary": "..."}}

CAPTION WINDOW:
{window}"""


PARENT_SUMMARY_PROMPT = """Write one concise routing summary for a chronological MemEye write unit.
Mention the date/session span, main entities and images, and important state changes. Keep exact details in the child facts. Output JSON only:
{{"batch_summary": "..."}}

WRITE UNIT:
{batch}"""


CHILD_FACTS_PROMPT = """Extract high-recall atomic memory facts from one chronological MemEye write unit.

The input contains dialogue and captions generated directly from the images. Treat image captions as primary visual evidence. Each fact must be a complete, independently answerable sentence and must retain its source date, session, round, image file or image id whenever available.

Extraction rules:
- Preserve the chronological image-order labels and write explicit first/last, before/after, transition, and current-versus-earlier facts when supported.
- Extract both dialogue facts and visual facts. Do not turn a question, guess, or unsupported interpretation into a visual fact.
- Preserve exact visible text, colors, backgrounds, counts, positions, materials, textures, object identities, UI values, chart values, map landmarks, game/card state, and changes.
- Avoid vague facts such as "a dashboard is shown" when the caption contains answerable values or layout details.
- Keep similar images separate when they differ in text, color, count, position, identity, attachment, or state.
- For repeated comparable images, include concise comparison or aggregate facts only when directly supported.
- Prefer high recall: a meaningful multi-image write unit should yield enough facts to preserve each image's queryable evidence.

Return JSON only:
{{"atomic_facts": ["anchored fact 1", "anchored fact 2"]}}

WRITE UNIT:
{batch}"""


OPEN_QA_PROMPT = """Answer a MemEye question using the supplied memory context and, when attached, the question image.
Do not invent facts or assume access to any image other than an attached question image. Be precise and concise. For counting questions, return only the number. For yes/no questions, begin with Yes or No. Otherwise answer in one or two short sentences.

MEMORY CONTEXT:
{context}

QUESTION: {question}
ANSWER:"""


MCQ_QA_PROMPT = """Answer a MemEye multiple-choice question using the supplied memory context and, when attached, the question image.
Choose the best grounded option and return only its letter (A, B, C, or D).

MEMORY CONTEXT:
{context}

QUESTION: {question}

OPTIONS:
{options}

ANSWER:"""


JUDGE_PROMPT = """You are an impartial judge evaluating long-term-memory question answering. Compare the assistant answer with the reference answer and assign one score from 0, 0.25, 0.5, 0.75, or 1.

Use semantic equivalence rather than surface form. Exact numeric answers and yes/no polarity must be correct. Identity, chronology, relation, and multi-item questions must identify the requested entity, order, relation, or set. Do not reward fluent but unsupported text.

Return only JSON with fields "score" and "reasoning". Keep the reasoning short.

Question: {question}
Reference answer: {ground_truth}
Assistant answer: {model_output}"""


RERANK_INSTRUCTION = """Rank long-term multimodal memory facts by direct support for the question. Prefer facts containing the requested entity and exact attribute, value, count, relation, date, state, or option text. Preserve useful image anchors, OCR, colors, spatial relations, state snapshots, dashboard metrics, card states, and route landmarks."""
