"""Compare which passages each mode retrieves (the model is not called)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pipeline import retrieve

QUERIES = [
    "I keep worrying about exams and have no time to prepare",
    "I failed a module and I cannot keep up with lectures",
    "I feel alone since moving into the hostel",
    "Everything is piling up and I don't know how to revise",
    "I want to talk to someone at a support service",
]

for q in QUERIES:
    print(f"\nQUERY: {q}")
    for mode in ("ordinary", "ontology"):
        hits, info, best = retrieve(q, mode)
        ids = ", ".join(f"{h['id']} ({h['score']:.2f})" for h in hits) or "nothing (abstains)"
        print(f"  {mode:<9} {ids}")
    print(f"  concerns: {info['concerns']}  related: {info['related']}")
