"""Read the knowledge base, split it into chunks, embed them and store them."""
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

import config

REQUIRED = ["doc_id", "title", "category", "source_type", "publisher", "url", "concepts"]


def read_document(path):
    """Return (metadata, body) from a Markdown file with front matter."""
    text = path.read_text(encoding="utf-8-sig")  # utf-8-sig ignores a Windows BOM
    parts = text.split("---", 2)
    if len(parts) != 3:
        raise ValueError(f"{path.name}: front matter is missing")
    meta = {}
    for line in parts[1].strip().splitlines():
        key, value = line.split(":", 1)  # split once, so URLs stay whole
        meta[key.strip()] = value.strip()
    missing = [k for k in REQUIRED if not meta.get(k)]
    if missing:
        raise ValueError(f"{path.name}: missing {missing}")
    return meta, parts[2].strip()


def chunk_text(body, max_words=config.MAX_CHUNK_WORDS):
    """Group whole paragraphs into chunks of at most max_words words.
    A single paragraph longer than the limit is split by words."""
    chunks, current = [], []
    for paragraph in body.split("\n\n"):
        words = paragraph.split()
        if current and len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = []
        current += words
        while len(current) > max_words:
            chunks.append(" ".join(current[:max_words]))
            current = current[max_words:]
    if current:
        chunks.append(" ".join(current))
    return chunks


def main():
    model = SentenceTransformer(config.EMBED_MODEL)

    ids, texts, metadatas = [], [], []
    files = sorted(config.KB_DIR.glob("*.md"))
    for path in files:
        meta, body = read_document(path)
        for number, chunk in enumerate(chunk_text(body), start=1):
            chunk_id = f"{meta['doc_id']}_c{number:02d}"
            ids.append(chunk_id)
            texts.append(f"{meta['title']}. {chunk}")  # the title adds context
            metadatas.append({**meta, "chunk_id": chunk_id})

    tokens = [len(model.tokenizer(t)["input_ids"]) for t in texts]
    vectors = model.encode(texts, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(
        path=str(config.DB_DIR), settings=Settings(anonymized_telemetry=False)
    )
    # Rebuild from scratch so old chunks never linger
    if config.COLLECTION in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION)
    collection = client.create_collection(
        config.COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=vectors)

    print(f"{'CHUNK ID':<14}{'CATEGORY':<26}{'SOURCE TYPE':<20}TOKENS")
    for chunk_id, meta, count in zip(ids, metadatas, tokens):
        print(f"{chunk_id:<14}{meta['category']:<26}{meta['source_type']:<20}{count}")
    print(f"\nDocuments: {len(files)}  Chunks stored: {collection.count()}")
    print(f"Longest chunk: {max(tokens)} tokens (model limit: {model.max_seq_length})")
    print(f"\nSample chunk {ids[0]}:\n{texts[0]}")


if __name__ == "__main__":
    main()
