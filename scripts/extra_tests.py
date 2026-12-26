"""Holm correction for Table 5 and a direct test of the change in the BGE-M3 - BM25 gap.

Run: python -m scripts.extra_tests   (reads results/, writes results/extra_tests.csv)
"""
import csv, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = 10000
TABLE5 = ["bge-m3 vs bm25 on real", "bge-m3 vs bm25 on synthetic", "bge-m3: real -> synthetic (all)",
          "e5: real -> synthetic (all)", "bm25: real -> synthetic (all)", "bge-m3: real -> English (code-switched)"]


def main():
    sig = [r for r in csv.DictReader(open(ROOT / "results/significance.csv"))
           if r["comparison"] in TABLE5 and r["metric"] in ("R@5", "MRR")]
    out, running = [], 0.0
    for i, r in enumerate(sorted(sig, key=lambda r: float(r["p_value"]))):
        running = max(running, min(1.0, float(r["p_value"]) * (len(sig) - i)))
        out.append(dict(test=r["comparison"], metric=r["metric"], diff=r["diff"], ci95_low=r["ci95_low"],
                        ci95_high=r["ci95_high"], p_value=r["p_value"], p_holm=round(running, 4)))
    s = {(r["system"], r["condition"], r["question_id"]): r
         for r in csv.DictReader(open(ROOT / "results/scores_per_question.csv"))}
    qids = sorted({k[2] for k in s}); rng = random.Random(42)
    for m in ("R@5", "MRR"):
        gap = lambda c, q: float(s["bge-m3", c, q][m]) - float(s["bm25", c, q][m])
        d = [gap("question_real", q) - gap("question_synthetic", q) for q in qids]; n = len(d)
        b = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
        p = min(1.0, 2 * min(sum(v <= 0 for v in b), sum(v >= 0 for v in b)) / B)
        out.append(dict(test="gap (bge-m3 - bm25): real minus synthetic", metric=m, diff=round(sum(d) / n, 3),
                        ci95_low=round(b[int(.025 * B)], 3), ci95_high=round(b[int(.975 * B)], 3),
                        p_value=round(p, 4), p_holm=""))
    with open(ROOT / "results/extra_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys()); w.writeheader(); w.writerows(out)
    for r in out: print(r)


if __name__ == "__main__":
    main()
