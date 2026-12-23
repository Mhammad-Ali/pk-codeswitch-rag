"""Retrieve passages for every question with one method and save a ranked run.

Run:  python -m scripts.retrieve --method bm25
      python -m scripts.retrieve --method dense --model intfloat/multilingual-e5-base
      python -m scripts.retrieve --method dense --model BAAI/bge-m3
Output: runs/<run_name>.jsonl  (one line per question: question_id, ranked passage ids + scores)
"""
import argparse, csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP_K = 20


def load():
    passages = [json.loads(l) for l in open(ROOT / "corpus" / "passages.jsonl", encoding="utf-8")]
    questions = list(csv.DictReader(open(ROOT / "data" / "human_questions.csv", encoding="utf-8")))
    return passages, questions


def tokenize(s: str):
    return re.findall(r"[a-z0-9]+", s.lower())


def run_bm25(passages, questions):
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi([tokenize(p["title"] + " " + p["text"]) for p in passages])
    for q in questions:
        scores = bm25.get_scores(tokenize(q["question_verbatim"]))
        yield q["question_id"], scores


def run_dense(passages, questions, model_name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    e5 = "e5" in model_name.lower()  # e5 models expect these prefixes
    p_texts = [("passage: " if e5 else "") + p["title"] + "\n" + p["text"] for p in passages]
    q_texts = [("query: " if e5 else "") + q["question_verbatim"] for q in questions]
    P = model.encode(p_texts, normalize_embeddings=True, batch_size=16, show_progress_bar=True)
    Q = model.encode(q_texts, normalize_embeddings=True, batch_size=16, show_progress_bar=True)
    sims = Q @ P.T
    for q, row in zip(questions, sims):
        yield q["question_id"], row.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["bm25", "dense"], required=True)
    ap.add_argument("--model", default="intfloat/multilingual-e5-base")
    a = ap.parse_args()
    passages, questions = load()
    gen = run_bm25(passages, questions) if a.method == "bm25" else run_dense(passages, questions, a.model)
    name = "bm25" if a.method == "bm25" else "dense_" + a.model.split("/")[-1]
    (ROOT / "runs").mkdir(exist_ok=True)
    with open(ROOT / "runs" / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for qid, scores in gen:
            top = sorted(range(len(scores)), key=lambda i: -scores[i])[:TOP_K]
            f.write(json.dumps(dict(question_id=qid,
                                    ranking=[[passages[i]["passage_id"], round(float(scores[i]), 4)] for i in top])) + "\n")
    print(f"saved runs/{name}.jsonl for {len(questions)} questions")


if __name__ == "__main__":
    main()
