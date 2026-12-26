"""Load the ontology, run the reasoner and answer questions about student concerns."""
import re
import sys

import owlrl
from rdflib import RDF, Graph, Namespace
from rdflib.namespace import SKOS

import config

CC = Namespace("http://example.org/campuscare#")
_graph = None


def load():
    """Parse the ontology once and add the facts that follow from it."""
    global _graph
    if _graph is None:
        graph = Graph().parse(config.ONTOLOGY_PATH, format="turtle")
        asserted = len(graph)
        owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(graph)
        print(f"Ontology: {asserted} asserted triples, {len(graph)} after reasoning")
        _graph = graph
    return _graph


def _values(subject, predicate):
    return sorted(str(o) for o in load().objects(subject, predicate))


def concerns():
    """All concern individuals. Reasoning makes subclass members appear here."""
    query = "SELECT DISTINCT ?c WHERE { ?c a cc:StudentConcern ; cc:conceptTag ?t . }"
    return sorted((row.c for row in load().query(query, initNs={"cc": CC})), key=str)


def match_keywords(text):
    """Count how many of each concern's labels appear as whole words."""
    text = text.lower()
    scores = {}
    for concern in concerns():
        hits = [a for a in _values(concern, SKOS.altLabel)
                if re.search(rf"\b{re.escape(a)}\b", text)]
        if hits:
            scores[concern] = len(hits)
    return scores


def match_meaning(text):
    """Fallback for paraphrases: compare the text with each concern description."""
    import retriever

    retriever._load()
    items = concerns()
    labels = [f"{_values(c, CC.title)[0]}. {_values(c, CC.description)[0]}" for c in items]
    vectors = retriever._model.encode([text] + labels, normalize_embeddings=True).tolist()
    scores = [sum(a * b for a, b in zip(vectors[0], v)) for v in vectors[1:]]
    best = max(range(len(items)), key=scores.__getitem__)
    return {items[best]: scores[best]} if scores[best] >= config.MIN_CONCERN else {}


def analyse(text):
    """Return everything the ontology knows that is relevant to the message."""
    graph = load()
    scores, method = match_keywords(text), "keyword"
    if not scores:
        scores, method = match_meaning(text), "similarity"
    matched = sorted(scores, key=lambda c: (-scores[c], str(c)))[:2]

    # hasConcern: a temporary, anonymous record of this student, never saved
    session = Graph()
    for concern in matched:
        session.add((CC.sessionStudent, CC.hasConcern, concern))

    related, referrals, documents, tags = set(), set(), set(), set()
    high_risk = False
    for concern in session.objects(CC.sessionStudent, CC.hasConcern):
        related.update(graph.objects(concern, CC.relatedTo))
        referrals.update(graph.objects(concern, CC.requiresReferral))
        high_risk = high_risk or (concern, RDF.type, CC.HighRiskConcern) in graph
    for concern in set(matched) | related:
        tags.update(_values(concern, CC.conceptTag))
        for doc in graph.objects(concern, CC.supportedBy):
            documents.update(_values(doc, CC.docId))

    name = lambda uri: _values(uri, CC.title)[0]
    return {
        "method": method if matched else "none",
        "concerns": [name(c) for c in matched],
        "related": sorted(name(c) for c in related if c not in matched),
        "concept_tags": sorted(tags),
        "documents": sorted(documents),
        "referrals": [{"name": name(s), "detail": _values(s, CC.description)[0]}
                      for s in sorted(referrals, key=str)],
        "high_risk": high_risk,
    }


if __name__ == "__main__":
    message = " ".join(sys.argv[1:]) or "I can't sleep because of my exams"
    result = analyse(message)
    print(f"MESSAGE: {message}")
    for key, value in result.items():
        print(f"  {key}: {value}")
