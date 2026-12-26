"""Print the class hierarchy, relationships and one inferred fact."""
from rdflib import OWL, RDF, RDFS, BNode, Graph

import config
import ontology_engine as oe

raw = Graph().parse(config.ONTOLOGY_PATH, format="turtle")  # before reasoning
short = lambda uri: str(uri).split("#")[-1]
classes = {c for c in raw.subjects(RDF.type, OWL.Class) if not isinstance(c, BNode)}


def parents(c):
    return [p for p in raw.objects(c, RDFS.subClassOf) if p in classes]


def tree(c, depth):
    print("    " * depth + "- " + short(c))
    for child in sorted(x for x in classes if c in parents(x)):
        tree(child, depth + 1)


print("CLASS HIERARCHY")
for root in sorted(c for c in classes if not parents(c)):
    tree(root, 0)

print("\nOBJECT PROPERTIES (domain -> range)")
for p in sorted(raw.subjects(RDF.type, OWL.ObjectProperty)):
    d, r = raw.value(p, RDFS.domain), raw.value(p, RDFS.range)
    print(f"  {short(p):<18} {short(d) if d else '-'} -> {short(r) if r else '-'}")

graph = oe.load()
for label, g in (("\nBEFORE REASONING", raw), ("AFTER REASONING", graph)):
    s = oe.CC.SevereDistress
    print(label)
    print("  SevereDistress is a HighRiskConcern:", (s, RDF.type, oe.CC.HighRiskConcern) in g)
    print("  SevereDistress requires Helpline1926:", (s, oe.CC.requiresReferral, oe.CC.Helpline1926) in g)
