"""Run every retrieval system on every query version of the evaluation set and score it.

Run: python -m scripts.evaluate                       (all systems, all available query columns)
     python -m scripts.evaluate --systems bm25        (quick check)
Inputs : data/eval_questions.csv (question_real, question_english, question_synthetic if present)
         data/gold_candidates.csv (confirmed_human == yes) and corpus/docs.jsonl / passages.jsonl
Outputs: results/scores_per_question.csv, results/summary.csv
Scoring is at document level: a passage counts for the page it was cut from.
"""
import argparse, csv, json, math, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"bm25": None, "e5": "intfloat/multilingual-e5-base", "bge-m3": "BAAI/bge-m3"}
CONDITIONS = ["question_real", "question_english", "question_synthetic"]


def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def load():
    passages = [json.loads(l) for l in open(ROOT / "corpus/passages.jsonl", encoding="utf-8")]
    url2doc = {json.loads(l)["url"]: json.loads(l)["doc_id"] for l in open(ROOT / "corpus/docs.jsonl", encoding="utf-8")}
    gold = {}
    for r in csv.DictReader(open(ROOT / "data/gold_candidates.csv", encoding="utf-8")):
        if r["confirmed_human"] == "yes" and r["candidate_answer_url"] in url2doc:
            gold.setdefault(r["question_id"], set()).add(url2doc[r["candidate_answer_url"]])
    qs = [q for q in csv.DictReader(open(ROOT / "data/eval_questions.csv", encoding="utf-8")) if q["question_id"] in gold]
    return passages, gold, qs


def doc_ranking(scores, passages):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    seen = []
    for i in order:
        d = passages[i]["doc_id"]
        if d not in seen:
            seen.append(d)
        if len(seen) == 20:
            break
    return seen


def metrics(ranked, rel):
    ranks = [i for i, d in enumerate(ranked) if d in rel]
    dcg = sum(1 / math.log2(i + 2) for i in ranks if i < 10)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), 10)))
    return {"R@1": float(ranked[0] in rel), "R@5": float(any(i < 5 for i in ranks)),
            "MRR": 1 / (ranks[0] + 1) if ranks else 0.0, "nDCG@10": dcg / idcg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    a = ap.parse_args()
    passages, gold, qs = load()
    conds = [c for c in CONDITIONS if c in qs[0] and all(q.get(c) for q in qs)]
    p_text = [p["title"] + "\n" + p["text"] for p in passages]
    rows = []
    for sysname in a.systems:
        if sysname == "bm25":
            from rank_bm25 import BM25Okapi
            bm = BM25Okapi([tok(t) for t in p_text])
            score_fn = lambda texts: [bm.get_scores(tok(t)) for t in texts]
        else:
            from sentence_transformers import SentenceTransformer
            model_name = SYSTEMS[sysname]
            m = SentenceTransformer(model_name)
            e5 = "e5" in model_name
            P = m.encode([("passage: " if e5 else "") + t for t in p_text], normalize_embeddings=True, batch_size=16)
            score_fn = lambda texts: (m.encode([("query: " if e5 else "") + t for t in texts],
                                               normalize_embeddings=True, batch_size=16) @ P.T).tolist()
        for c in conds:
            all_scores = score_fn([q[c] for q in qs])
            for q, s in zip(qs, all_scores):
                ranked = doc_ranking(list(s), passages)
                rows.append(dict(system=sysname, condition=c, question_id=q["question_id"],
                                 language=q["language_human"], top1=ranked[0], **metrics(ranked, gold[q["question_id"]])))
        print("done:", sysname)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results/scores_per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    groups = {}
    for r in rows:
        for lang in ("all", "english" if r["language"] == "english" else "code_switched"):
            groups.setdefault((r["system"], r["condition"], lang), []).append(r)
    summ = []
    for (s, c, lang), g in sorted(groups.items()):
        summ.append(dict(system=s, condition=c, subset=lang, n=len(g),
                         **{k: round(sum(r[k] for r in g) / len(g), 3) for k in ("R@1", "R@5", "MRR", "nDCG@10")}))
    with open(ROOT / "results/summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summ[0].keys()); w.writeheader(); w.writerows(summ)
    for r in summ:
        print(f"{r['system']:7} {r['condition']:19} {r['subset']:14} n={r['n']:3}  R@1 {r['R@1']:.2f}  R@5 {r['R@5']:.2f}  MRR {r['MRR']:.2f}  nDCG@10 {r['nDCG@10']:.2f}")


if __name__ == "__main__":
    main()
