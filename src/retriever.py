"""Semantic retrieval with an evidence threshold."""
import sys

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

import config

_model = None
_collection = None


def _load():
    """Load the model and index once, then reuse them."""
    global _model, _collection
    if _model is None:
        _model = SentenceTransformer(config.EMBED_MODEL)
        client = chromadb.PersistentClient(
            path=str(config.DB_DIR), settings=Settings(anonymized_telemetry=False)
        )
        _collection = client.get_collection(config.COLLECTION)


def search(query, k=config.TOP_K):
    """Return the k closest chunks, best first."""
    _load()
    vector = _model.encode([query], normalize_embeddings=True).tolist()
    result = _collection.query(query_embeddings=vector, n_results=k)
    return [
        {"id": i, "score": 1 - d, "text": t, "meta": m}  # cosine similarity
        for i, d, t, m in zip(
            result["ids"][0], result["distances"][0],
            result["documents"][0], result["metadatas"][0],
        )
    ]


def has_evidence(hits):
    return bool(hits) and hits[0]["score"] >= config.MIN_SIMILARITY


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How can I remember what I study?"
    hits = search(question)
    print(f"QUERY: {question}\n")
    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. {hit['id']}  similarity={hit['score']:.3f}  [{hit['meta']['source_type']}]")
        print(f"   {hit['text'][:160]}...")
        print(f"   Source: {hit['meta']['publisher']}\n")
    print("ENOUGH EVIDENCE" if has_evidence(hits) else "NOT ENOUGH EVIDENCE")
