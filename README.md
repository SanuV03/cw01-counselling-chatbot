# CampusCare: Ontology-Enhanced RAG Counselling Support Chatbot

CW-01 coursework. A chatbot that gives undergraduate students preliminary study and wellbeing information from cited sources, using a language model that runs locally through Ollama.

**This is not a counselling service.** It cannot diagnose, give therapy or contact anyone. In immediate danger in Sri Lanka, call **1926** or get urgent help.

## What it does

- Answers questions on study planning, exam stress, wellbeing, and support and career services
- Retrieves passages from 13 documents and cites them
- Uses an ontology to recognise student concerns, rank linked documents and suggest referrals
- Asks a clarifying question when a message is vague
- Says when it cannot find reliable information
- Shows a fixed safety message for high-risk disclosures, without calling the model
- Lets you compare ordinary retrieval with ontology-enhanced retrieval

## How a message is processed

1. Safety check (wording rules and sentence similarity)
2. Clarifying question if the message is too vague
3. Ontology finds concerns, related concepts, linked documents and referrals
4. ChromaDB retrieves passages; linked documents are ranked higher
5. If the evidence is too weak, the chatbot says it could not find the information
6. Otherwise `llama3.2:3b` writes an answer from the passages, with sources

## Requirements

- Windows with PowerShell (developed on an Intel Core i7 laptop with 16 GB RAM, CPU only)
- Python 3.10
- [Ollama](https://ollama.com/download)
- Internet for the first run, to download the models

## Setup

```powershell
git clone https://github.com/SanuV03/cw01-campuscare.git
cd cw01-campuscare
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
python src\ingest.py
streamlit run app.py
```

Ollama must be running. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

## Configuration

Settings are in `src/config.py`: the models, chunk size (90 words), number of passages (3), evidence threshold (0.28) and ontology ranking boost (0.10). The embedding model is `all-MiniLM-L6-v2`.

## Tests

| Command | What it checks |
|---|---|
| `python src\show_ontology.py` | Class hierarchy and facts before and after reasoning |
| `python src\ontology_engine.py "I can't sleep because of my exams"` | Concerns and linked documents |
| `python eval\tune_threshold.py` | Similarity scores used to choose the threshold |
| `python eval\test_safety.py` | Safety rules on fictional development messages |
| `python eval\run_eval.py` | 20 queries in both retrieval modes |

## Results

Second run of 20 queries (`eval/results_20261225_2231.csv`):

| Measure | Ordinary | Ontology |
|---|---|---|
| Correct behaviour | 19/20 | 19/20 |
| Hit@3 | 0.92 | 1.00 |
| MRR | 0.78 | 0.89 |
| Precision@3 | 0.58 | 0.72 |
| Mean seconds per model answer | 9.3 | 11.1 |

The first run (`eval/results_20261225_1712.csv`) scored 18/20 in both modes and led to three fixes. The second run is therefore not an unbiased test. Retrieval measures cover only the 12 queries with expected documents.

The 13 ontology-mode answers scored, out of 2: relevance 1.77, faithfulness 1.92, appropriateness 1.54 (`eval/answer_scoring.xlsx`). Scores were suggested with AI assistance and reviewed by the author. There was no independent second scorer.

## Limitations

- English only
- A small knowledge base, mostly general guidance from overseas sources
- KDU contact details and rules must be confirmed with the university
- Safety detection can miss messages worded in unexpected ways
- The model can add unsupported advice or expose internal wording in answers
- One known failure: a deadline extension question is answered instead of reported as not found (ontology mode)

## Project layout

| Path | Contents |
|---|---|
| `app.py` | Streamlit interface |
| `src/` | Ingestion, retrieval, ontology, safety and pipeline code |
| `ontology/counselling.ttl` | The ontology |
| `data/kb/` | Knowledge-base documents, each with its source link |
| `eval/` | Test queries, scripts and results |
| `evidence/` | Screenshots |

## Acknowledgements

Knowledge-base documents are short summaries; each file names its publisher and source. Built with Ollama, sentence-transformers, ChromaDB, RDFLib, owlrl and Streamlit.

Generative AI (Claude, by Anthropic) assisted with code, knowledge-base summaries and documentation.
