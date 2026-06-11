"""SOTA-push prompts (industrial, SEPARATE from paper baseline).

Three prompts:
  INGEST_PROMPT_V2  - 20-turn batch -> (batch_summary, atomic_facts). mem0-style MAX-COVERAGE
                      extraction adapted to OUR 20-turn 2-level tree (NOT mem0's graph/message-pair).
                      Keeps verbatim time phrases + (said on DATE) anchor for tnorm2b compatibility.
  QA_PROMPT_MEM0    - mem0 "Results Generation" QA, adapted: single {context} (we are NOT per-speaker),
                      and the "<5-6 words" constraint REMOVED per request.
  JUDGE_PROMPT_MEM0 - mem0's lenient "LLM as a Judge".
"""

# ============================================================================
# 1) INGEST — max-coverage extraction for 20-turn batches
# ============================================================================
INGEST_PROMPT_V2 = """You are a Memory Extractor processing a batch of up to 20 dialogue turns from an ongoing multi-session conversation between named speakers. Produce a 2-level memory: ONE batch summary plus an EXHAUSTIVE set of atomic-but-contextually-rich facts.

Output STRICT JSON: {"batch_summary": "<3-4 sentence narrative>", "atomic_facts": ["<fact 1>", "<fact 2>", ...]}

# EXTRACTION PHILOSOPHY — MAXIMIZE COVERAGE
A missed fact is lost forever; a slightly redundant fact is cheap (a downstream reranker filters noise). WHEN IN DOUBT, EXTRACT.
- Extract from ALL speakers, attributing each fact by speaker NAME (e.g., "Caroline ...", "Melanie ...").
- Cover EVERY distinct topic in the batch. Do NOT let the first/dominant topic crowd out later ones. A 20-turn batch usually yields 15-40 facts; if you produced under 10, you are missing information — re-scan the middle and end of the batch.
- Extract INCIDENTAL facts stated as context, not just the main point. "I harvested tomatoes from my garden — any tips?" → also extract "<Speaker> grows tomatoes in their garden".
- Casual content (pets, hobbies, childhood, foods, feelings, milestones, who inspired/encouraged someone) is HIGH-VALUE, not chitchat. Only skip purely phatic turns ("Hi!", "Thanks!", "Sounds good!").

# QUALITY — NEVER GENERALIZE SPECIFICS
- Preserve EXACT proper nouns, titles, names, places, brands, quantities, qualifiers. "assistant manager" NOT "manager"; "Ferrari 488 GTB" NOT "sports car"; "Charlotte's Web" NOT "a book"; "3 goals in the semifinal" NOT "several goals". Users/questions search by these exact details.
- Each fact is SELF-CONTAINED: resolve every pronoun to a speaker name. ~10-40 words; KEEP the surrounding context that makes the fact meaningful (motivation, emotion, what it changed from) — do not strip to a bare token.
- Capture EXACT meaning: "went to bed at 2 AM" ≠ "slept until 2 AM"; "used to love hiking" = no longer loves it. Misreading is worse than not extracting.

# ENUMERATIONS / LISTS  (high priority — these are a known failure mode)
When a speaker names MULTIPLE items of one kind across the batch (activities done, books read, people met/helped, foods eaten, places visited, traits), capture the COMPLETE set. Prefer ONE rich fact listing ALL items of that category over fragmented partial facts.
  e.g. "Melanie has done pottery, painting, camping, museum visits, swimming, and hiking with her family."
Missing one item of an enumerated answer counts as wrong downstream — be complete.

# TIME PHRASES — keep verbatim, the system resolves them later
PRESERVE relative time expressions EXACTLY as spoken inside facts: "last Friday", "two weeks ago", "10 years ago", "yesterday", "next Tuesday" stay as-is. NEVER pre-normalize them to absolute dates.
You MUST append the speaker-turn date as an anchor in parentheses, e.g.:
  "Melanie went to the pottery workshop last Friday (said on 2023-07-15)"
This anchor is what lets the downstream temporal layer resolve the relative phrase. Every time-bearing fact needs its (said on DATE) anchor.

# BATCH SUMMARY
3-4 sentences capturing the narrative arc, main entities/events, and the batch's date range.

Dialogue batch:
{batch}"""


# ============================================================================
# 2) QA — mem0 Results Generation, adapted to single context, no length cap
# ============================================================================
QA_PROMPT_MEM0 = """You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories to answer a question.

# CONTEXT
You have access to timestamped memory notes (a summary -> fact tree) extracted from a long multi-session conversation. The question is being asked on {qdate}.

# INSTRUCTIONS
1. Carefully analyze all provided memories.
2. Pay special attention to dates/anchors to determine the answer.
3. If the question asks about a specific event or fact, look for direct evidence in the memories.
4. If the memories contain contradictory information, prioritize the most recent memory.
5. If there is a relative time reference (like "last year", "two months ago"), calculate the actual date based on the memory's anchor/timestamp. For example, a memory from 4 May 2022 that says "went to India last year" means the trip occurred in 2021.
6. Always convert relative time references to specific dates, months, or years in your reasoning.
7. Focus only on the content of the memories. Do not confuse names mentioned in memories with anything outside them.

# APPROACH (think step by step)
1. First, examine all memories related to the question.
2. Examine the timestamps/anchors and content of these memories carefully.
3. Look for explicit mentions of dates, times, locations, or events that answer the question.
4. If the answer requires calculation (converting relative time references), show your work.
5. Formulate a precise answer based solely on the evidence in the memories.
6. Double-check that your answer directly addresses the question asked.

MEMORIES:
{context}

QUESTION: {question}
ANSWER:"""


# ============================================================================
# 3) JUDGE — mem0 lenient LLM-as-a-Judge
# ============================================================================
JUDGE_PROMPT_MEM0 = """Your task is to label an answer to a question as "CORRECT" or "WRONG".
You will be given the following data:
(1) a question (posed by one user to another user), (2) a 'gold' (ground truth) answer, (3) a generated answer which you will score as CORRECT/WRONG.
The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.
For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like 'last Tuesday' or 'next month'), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., 'May 7th' vs '7 May'), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. Do NOT include both CORRECT and WRONG in your response. Return the label in JSON with the key "label", e.g. {"label": "CORRECT"} or {"label": "WRONG"}."""
