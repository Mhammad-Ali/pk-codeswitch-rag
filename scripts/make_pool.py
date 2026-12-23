"""Pool the top passages from every run into one sheet for human relevance labelling.

Run: python -m scripts.make_pool --depth 3   ->  data/relevance_pool.csv
Label column `label_human`: 2 = answers the question, 1 = partly / related, 0 = not relevant.
The pool does not show which system found a passage, so labels are not biased by method.
"""
import argparse, csv, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=3)
    a = ap.parse_args()
    passages = {p["passage_id"]: p for p in map(json.loads, open(ROOT / "corpus" / "passages.jsonl", encoding="utf-8"))}
    questions = {q["question_id"]: q for q in csv.DictReader(open(ROOT / "data" / "human_questions.csv", encoding="utf-8"))}
    pool = {}
    for run in sorted((ROOT / "runs").glob("*.jsonl")):
        for line in open(run, encoding="utf-8"):
            r = json.loads(line)
            pool.setdefault(r["question_id"], set()).update(pid for pid, _ in r["ranking"][:a.depth])
    rows = []
    rng = random.Random(13)
    for qid in sorted(pool):
        pids = sorted(pool[qid]); rng.shuffle(pids)
        for pid in pids:
            p = passages[pid]
            rows.append(dict(question_id=qid, question_verbatim=questions[qid]["question_verbatim"],
                             passage_id=pid, title=p["title"], passage_text=p["text"],
                             label_human="", label_llm_draft="", notes=""))
    with open(ROOT / "data" / "relevance_pool.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} question-passage pairs for {len(pool)} questions -> data/relevance_pool.csv")


if __name__ == "__main__":
    main()
