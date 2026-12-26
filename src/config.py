from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "kb"
DB_DIR = ROOT / "data" / "chroma_db"

COLLECTION = "campuscare_kb"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2:3b"

MAX_CHUNK_WORDS = 90  # keeps each chunk well inside the embedding model's limit

TOP_K = 3
MIN_SIMILARITY = 0.28  # tuned on eval/tune_threshold.py

ONTOLOGY_PATH = ROOT / "ontology" / "counselling.ttl"
MIN_CONCERN = 0.35  # provisional

BOOST = 0.10       # added to chunks the ontology links to the concern
LINK_FLOOR = 0.15  # linked chunks below this similarity are still ignored

BOOST = 0.10       # added to chunks the ontology links to the concern
LINK_FLOOR = 0.15  # linked chunks below this similarity are still ignored
