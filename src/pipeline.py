"""One pipeline, two modes: ordinary RAG and ontology-enhanced RAG."""
import sys
import time

import ollama

import config
import ontology_engine
from rag import NOT_FOUND, SYSTEM_PROMPT, build_prompt, format_sources
from retriever import search

URGENT = (
    "I am really concerned about your safety. I am not a counsellor and I cannot "
    "contact anyone for you. Please call 1926 now, or ask someone near you to stay "
    "with you and help you get urgent care."
)


def retrieve(question, mode):
    """Return (chosen passages, ontology information, best raw similarity)."""
    everything = search(question, k=50)  # all chunks, scored on the student's words
    best = everything[0]["score"] if everything else 0.0
    info = ontology_engine.analyse(question) if mode == "ontology" else None
    linked = set(info["documents"]) if info else set()

    candidates = []
    # Evidence gate. A concern the ontology recognised by its own words may pass
    # with weaker similarity, but only its linked documents can then be used.
    recognised = bool(info) and info["method"] == "keyword"
    if best >= config.MIN_SIMILARITY or (recognised and best >= config.LINK_FLOOR):
        for hit in everything:
            is_linked = hit["meta"]["doc_id"] in linked
            floor = config.LINK_FLOOR if is_linked else config.MIN_SIMILARITY
            if hit["score"] >= floor:
                rank = hit["score"] + (config.BOOST if is_linked else 0)
                candidates.append({**hit, "linked": is_linked, "rank": rank})
    candidates.sort(key=lambda h: h["rank"], reverse=True)
    return candidates[: config.TOP_K], info, best


def answer(question, mode="ontology"):
    start = time.time()
    hits, info, best = retrieve(question, mode)
    referrals = info["referrals"] if info else []

    if info and info["high_risk"]:  # fixed message, the model is not called
        text, hits = URGENT, []
    elif not hits:
        text = NOT_FOUND
    else:
        prompt = build_prompt(question, hits)
        if info and info["concerns"]:
            prompt = (f"LIKELY CONCERN (from the ontology): {', '.join(info['concerns'])}"
                      f"\n\n{prompt}")
        reply = ollama.chat(
            model=config.LLM_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}],
            options={"temperature": 0.1, "num_ctx": 2048, "num_predict": 300},
            keep_alive="10m",
        )
        text = reply["message"]["content"].strip()
        if "NOT_FOUND" in text:
            text, hits = NOT_FOUND, []
    return {"mode": mode, "answer": text, "hits": hits, "ontology": info,
            "referrals": referrals, "best": best,
            "seconds": round(time.time() - start, 1)}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "I keep worrying about exams and have no time"
    result = answer(question, "ontology")
    print(f"\n1. STUDENT QUERY\n   {question}")
    info = result["ontology"]
    print(f"\n2. ONTOLOGY\n   concerns: {info['concerns']} ({info['method']})"
          f"\n   related: {info['related']}\n   linked documents: {info['documents']}")
    print(f"\n3. RETRIEVAL (best raw similarity {result['best']:.3f})")
    for h in result["hits"]:
        print(f"   {h['id']:<12} similarity={h['score']:.3f}  linked={h['linked']}  rank={h['rank']:.3f}")
    print(f"\n4. ANSWER from {config.LLM_MODEL}\n{result['answer']}")
    if result["hits"]:
        print("\n5. SOURCES\n" + format_sources(result["hits"]))
    for r in result["referrals"]:
        print(f"\nREFERRAL: {r['name']}: {r['detail']}")
    print(f"\nTime: {result['seconds']} s")
