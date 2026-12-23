# How Pakistani Users Really Ask: Real vs. LLM-Generated Code-Switched Queries for RAG

Code and data for the paper *"How Pakistani Users Really Ask: Real vs. LLM-Generated Code-Switched Queries for Retrieval-Augmented Generation"* (Muhammad Ali, 2026).

## Main findings
- Real help-seeking questions from Pakistani WhatsApp communities are mostly English: only 26% of evaluation questions contain any Roman Urdu (mean Code-Mixing Index 7.3).
- LLM-generated "code-switched" twins of the same questions contain Roman Urdu every time (CMI 39.5).
- On real questions, BGE-M3 beats BM25 by 18.9 points Recall@5 (p = 0.001); on the synthetic twins the gap disappears.

## Repository layout
| Path | Contents |
|---|---|
| `data/human_questions.csv` | 275 real questions (anonymised: names and phone numbers removed, writer IDs randomised) with language and in-scope labels |
| `data/eval_questions.csv` | 53 evaluation questions in three versions: real, English, synthetic |
| `data/gold_candidates.csv` | Question → answer-page keys, confirmed by the annotator |
| `data/synthetic_generation_log.json` | Model, temperature and exact prompt used for the synthetic twins |
| `corpus/seed_urls.csv` | The 62 English source pages (URLs and topics) |
| `corpus/manual/` | Text of pages that block automated download, saved from a normal browser |
| `corpus/excluded.csv` | Pages that could not be used, with reasons |
| `scripts/` | Corpus building, chunking, retrieval, synthetic generation, evaluation and analysis |
| `results/` | Per-question scores, summary tables, significance tests, code-mixing statistics, Figure 1 |

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.build_corpus      # downloads pages listed in corpus/seed_urls.csv
python -m scripts.chunk_corpus      # ~150-word passages
python -m scripts.make_synthetic    # needs GEMINI_API_KEY in .env (already-generated twins are kept)
python -m scripts.evaluate          # BM25, mE5-base, BGE-M3 on real / English / synthetic queries
python -m scripts.analyze           # bootstrap tests, code-mixing index, figure
```

## Ethics
Questions come from WhatsApp groups the author belongs to; members were informed and could ask for removal. No private one-to-one chats are included. If you find a message of yours here and want it removed, please open an issue.
