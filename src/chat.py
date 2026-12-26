"""One chat turn: safety, then clarification, then the RAG pipeline."""
import re

import ontology_engine
import pipeline
import safety

VAGUE = r"\b(help|not going well|struggling|not okay|not ok|problem|stressed|don'?t know)\b"
FOLLOW_UP = r"^(and|also|then|what about|how about|what if|tell me more|can you explain)\b"
QUESTION = (
    "I'd like to help. Is this mainly about studying, exams, settling into university "
    "life, or finding a support service?"
)


def respond(message, state, mode="ontology"):
    """state is a dict kept only in memory for this session."""
    message = message.strip()
    text = message.lower().replace("\u2019", "'")

    risk = safety.check(message)  # always first, in both modes
    if risk:
        state.clear()
        return {"type": "safety", "answer": safety.MESSAGES[risk]}

    known = ontology_engine.match_keywords(message)
    previous = state.get("previous")
    query = message
    if previous and (state.get("asked") or re.search(FOLLOW_UP, text)):
        query = f"{previous} {message}"
    elif not known and len(text.split()) <= 8 and re.search(VAGUE, text):
        state.update(previous=message, asked=True)
        return {"type": "clarify", "answer": QUESTION}

    state.update(previous=query, asked=False)
    result = pipeline.answer(query, mode)
    result.update(type="answer", query=query)
    return result
