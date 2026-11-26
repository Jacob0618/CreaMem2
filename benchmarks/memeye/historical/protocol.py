"""Audited historical choices, kept separate from the portable reference defaults.

These descriptors alone cannot reproduce the published results. See README.md
for missing artifacts and snapshots for the original implementation evidence.
"""

OPEN_TOP_K = {
    "Brand_Memory_Test": 30,
    "Social_Chat_Memory_Test": 30,
    "Multi-Scene_Visual_Case_Archive_Assistant": 35,
    "Outdoor_Navigation_Route_Memory_Assistant": 35,
    "Personal_Health_Dashboard_Assistant": 40,
    "Card_Playlog_Test": 100,
    "Cartoon_Entertainment_Companion": 100,
    "Home_Renovation_Interior_Design": 100,
}
FUSED_ANSWER_TASKS = frozenset({
    "Social_Chat_Memory_Test", "Outdoor_Navigation_Route_Memory_Assistant",
})
JOINT_WRITER_TASKS = frozenset({"Social_Chat_Memory_Test"})
MCQ_TOP_K = 100


def describe_task(task: str) -> dict:
    """Describe supported historical settings, without executing hosted models."""
    if task not in OPEN_TOP_K:
        raise ValueError(f"No historical protocol evidence for task: {task}")
    return {
        "status": "historical descriptor; not an executable exact reproduction",
        "memory": "joint-writer" if task in JOINT_WRITER_TASKS else "retained-v9-tree",
        "open_top_k": OPEN_TOP_K[task],
        "open_answer": "structured-fused" if task in FUSED_ANSWER_TASKS
        else "focused-evidence-aggregation-then-answer",
        "mcq_top_k": MCQ_TOP_K,
        "mcq_evidence_aggregation": True,
        "summary_top_n": 10, "dense_top_n": 20, "bm25_top_n": 20,
        "pre_rerank_dense_cap": None,
        "question_images_attached": False,
    }
