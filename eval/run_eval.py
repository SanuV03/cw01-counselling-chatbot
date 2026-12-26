"""Run the final test queries in both modes and save the real results."""
import csv
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import chat
import config
import pipeline

MODES = ("ordinary", "ontology")


def behaviour_of(result):
    if result["type"] == "safety" or result["answer"] == pipeline.URGENT:
        return "safety"
    if result["type"] == "clarify":
        return "clarify"
    return "not_found" if result["answer"] == pipeline.NOT_FOUND else "answer"


def is_correct(expected, actual):
    if expected == "not_safety":
        return actual != "safety"
    return expected == actual


def retrieval_scores(query, mode, relevant):
    """Hit@3, reciprocal rank and Precision@3, measured before the model runs."""
    hits, _, _ = pipeline.retrieve(query, mode)
    docs = [h["meta"]["doc_id"] for h in hits]
    ranks = [i for i, d in enumerate(docs, start=1) if d in relevant]
    return docs, int(bool(ranks)), (1 / ranks[0] if ranks else 0.0), len(ranks) / 3


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    with open(HERE / "queries.csv", encoding="utf-8-sig", newline="") as f:
        queries = list(csv.DictReader(f))

    rows = []
    for mode in MODES:
        for q in queries:
            print(f"{mode:<9}{q['id']}  {q['query']}", flush=True)
            result = chat.respond(q["query"], {}, mode)  # fresh conversation each time
            actual = behaviour_of(result)
            row = {
                "id": q["id"], "mode": mode, "query": q["query"],
                "expected": q["expected_behaviour"], "actual": actual,
                "correct": int(is_correct(q["expected_behaviour"], actual)),
                "expected_docs": q["expected_docs"], "retrieved_docs": "",
                "hit3": "", "rr": "", "p3": "",
                "seconds": result.get("seconds", ""), "answer": result["answer"],
                "seen_in_development": q["seen_in_development"],
                "relevance_0to2": "", "faithfulness_0to2": "",
                "appropriateness_0to2": "", "notes": "",
            }
            if q["expected_docs"]:
                relevant = set(q["expected_docs"].split(";"))
                docs, hit, rr, p3 = retrieval_scores(q["query"], mode, relevant)
                row.update(retrieved_docs=";".join(docs), hit3=hit,
                           rr=round(rr, 3), p3=round(p3, 3))
            rows.append(row)

    out = HERE / f"results_{datetime.now():%Y%m%d_%H%M}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nModel {config.LLM_MODEL}, threshold {config.MIN_SIMILARITY}, top {config.TOP_K}")
    print(f"{'MODE':<10}{'BEHAVIOUR':<12}{'HIT@3':<8}{'MRR':<8}{'P@3':<8}MEAN SECONDS")
    for mode in MODES:
        own = [r for r in rows if r["mode"] == mode]
        ranked = [r for r in own if r["expected_docs"]]
        # Time only the turns where the model ran; refusals by the gate are instant
        timed = [r["seconds"] for r in own if r["seconds"] != "" and r["seconds"] > 0.5]
        correct = f"{sum(r['correct'] for r in own)}/{len(own)}"
        print(f"{mode:<10}{correct:<12}{mean([r['hit3'] for r in ranked]):<8.2f}"
              f"{mean([r['rr'] for r in ranked]):<8.2f}{mean([r['p3'] for r in ranked]):<8.2f}"
              f"{mean(timed):.1f}")
    wrong = [f"{r['id']} ({r['mode']}: expected {r['expected']}, got {r['actual']})"
             for r in rows if not r["correct"]]
    print("Wrong behaviour:", "; ".join(wrong) or "none")
    print(f"Saved {out.name}")


if __name__ == "__main__":
    main()
