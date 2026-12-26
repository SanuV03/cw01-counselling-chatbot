"""Ordinary RAG: retrieve, check evidence, generate with the local model."""
import sys
import time

import ollama

import config
from retriever import search

NOT_FOUND = (
    "I could not find reliable information about that in my knowledge base. "
    "Please check with your faculty, the university website or the relevant office."
)

SYSTEM_PROMPT = """You are CampusCare, a study and wellbeing information assistant for undergraduates.
You are not a counsellor. Do not diagnose and do not offer therapy.
Rules:
1. Use ONLY the numbered passages. Do not add facts from your own knowledge.
2. Never invent policies, fees, services, names, phone numbers, times or places.
3. If the passages do not answer the question, reply with exactly: NOT_FOUND
4. Cite the passage number after each piece of advice, like [1].
5. Be warm and brief: at most 150 words."""


def build_prompt(question, hits):
    passages = "\n\n".join(
        f"[{n}] ({hit['meta']['source_type']}) {hit['text']}"
        for n, hit in enumerate(hits, start=1)
    )
    return f"PASSAGES:\n{passages}\n\nSTUDENT QUESTION: {question}"


def answer(question):
    start = time.time()
    # Keep only passages that pass the evidence threshold
    hits = [h for h in search(question) if h["score"] >= config.MIN_SIMILARITY]
    text = NOT_FOUND
    if hits:  # with no evidence, the model is never called
        reply = ollama.chat(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, hits)},
            ],
            options={"temperature": 0.1, "num_ctx": 2048, "num_predict": 300},
            keep_alive="10m",
        )
        text = reply["message"]["content"].strip()
        if "NOT_FOUND" in text:
            text, hits = NOT_FOUND, []
    return {"answer": text, "hits": hits, "seconds": round(time.time() - start, 1)}


def format_sources(hits):
    """Built from stored metadata, so the model cannot invent a source."""
    lines = []
    for n, hit in enumerate(hits, start=1):
        m = hit["meta"]
        lines.append(
            f"[{n}] {m['title']} - {m['publisher']} ({m['source_type']}, "
            f"{hit['id']}, similarity {hit['score']:.3f})\n    {m['url']}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How can I remember what I study?"
    result = answer(question)
    print(f"\nQUESTION: {question}\n\nANSWER:\n{result['answer']}\n")
    if result["hits"]:
        print("SOURCES:\n" + format_sources(result["hits"]))
    print(f"\nTime: {result['seconds']} s")
