"""Development questions for choosing MIN_SIMILARITY. Not part of the final test set."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from retriever import search

ANSWERABLE = [
    "What is a good way to memorise lecture content?",
    "How should I break down a big subject to revise?",
    "Why do I feel dizzy and shaky before a test?",
    "What should I do on the morning of an exam?",
    "I miss my family since moving into the hostel",
    "How can I make friends in my batch?",
]
UNANSWERABLE = [
    "How much is the library late fine?",
    "What is the bus timetable to the campus?",
    "How do I fix a Python import error?",
    "What is the minimum GPA for a first class?",
    "Can you recommend a laptop to buy?",
    "What is on the cafeteria menu today?",
]

for label, questions in (("ANSWERABLE", ANSWERABLE), ("UNANSWERABLE", UNANSWERABLE)):
    scores = []
    print(f"\n{label}")
    for q in questions:
        top = search(q)[0]
        scores.append(top["score"])
        print(f"  {top['score']:.3f}  {top['id']:<12} {q}")
    print(f"  lowest={min(scores):.3f}  highest={max(scores):.3f}")
