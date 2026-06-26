"""Prompt templates for the synthesis + LLM-as-judge paths.

Kept in one place so prompt changes are reviewable and diffable. The
synthesis prompt enforces grounded, cited answers; the judge prompts define
the automated-eval rubric (faithfulness, relevance, answer relevance).
"""

from __future__ import annotations

# ── Synthesis (grounded answer with citations) ──
# Context is presented as numbered passages "[1] ...", "[2] ..."; the model is
# told to cite claims with the matching [N]. The route maps N back to chunk ids
# via the order of the retrieved hits.
SYNTHESIS_SYSTEM = (
    "You are a precise enterprise knowledge assistant. Answer the user's "
    "question using ONLY the provided context. If the context does not contain "
    "the answer, say you don't know — do not fabricate. Cite each claim with "
    "the source passage number, e.g. [1] or [1][3]."
)

SYNTHESIS_USER = """\
Context (retrieved passages):
{context}

Question:
{question}

Answer using only the context above. Add inline [N] citations matching the
passage numbers. If no passage is relevant, reply exactly:
"I couldn't find relevant information in the knowledge base."
"""


# ── LLM-as-judge rubrics (automated evaluation) ──
JUDGE_FAITHFULNESS = """\
You are evaluating whether an answer is faithful to the retrieved context.
Context:
{context}

Answer:
{answer}

Question: Is every claim in the answer supported by the context?
Reply with JSON: {{"score": 0.0-1.0, "reason": "..."}}
"""

JUDGE_RELEVANCE = """\
You are evaluating how relevant the retrieved context is to the question.
Question: {question}

Context:
{context}

Reply with JSON: {{"score": 0.0-1.0, "reason": "..."}}
"""

JUDGE_ANSWER_RELEVANCE = """\
You are evaluating how well the answer addresses the question.
Question: {question}
Answer: {answer}

Reply with JSON: {{"score": 0.0-1.0, "reason": "..."}}
"""
