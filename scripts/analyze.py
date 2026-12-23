"""Significance tests, code-mixing measurement and the main figure.

Run: python -m scripts.analyze
Outputs: results/significance.csv, results/code_mixing.csv, results/fig_recall_at5.png
"""
import csv, random, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = 10000  # bootstrap resamples
RNG = random.Random(42)

# Frequent Roman Urdu function/content words with common spelling variants. A token is
# tagged Urdu if it is in this list; other alphabetic tokens are tagged English.
# Names, numbers and [NAME]/[PHONE] are language-neutral. (Lexicon-based tagging is a
# stated limitation.)
URDU = set("""
aap ap apna apni apne aur or bhi bi hai hain hy hen haen ha h hoga hogi honge hota hoti hote ho hon
ka ki ke k ko kya kia kyun kyu kaise kese kaisay kesa kaisa kaun kon konsa konsi kahan kidhar kab kitna kitni kitne
mein me main mai mujhe mjhe mera meri mere hum hm hamara hamari tum tm tumhara yeh ye woh wo vo is us un in
se sy say tak par pe pr liye leye lye wala wali wale nahi nhi nahin na mat sab sb koi kuch kch bohat bahut bht
raha rahi rahe rha rhi rhe tha thi thay the kar kr karna krna karo kro karen kren karein krein karwaen karwana
krwa karwa lena lene leta deta dena dene diya liya gaya gya gayi gai jata jati jaye jayega jaega mil milta milti
sakta sakti sakte skta skte chahiye chahye chahiya chahta chahti bata batao bataye btao btaen batain
yar yaar bhai bhae bhaiyon bhaiyo bro jee ji acha achha theek thik sahi galat abhi abi phir fir bas baki baqi
agar lekin lekn magar kyunke kyunki q kay jab tab waise wese yahan wahan pehle pehly baad bad sath saath
paisa paise paisay pese hisaab tareeqa tarika tareeka masla maslah mashwara madad
khatam hojata hojaye hogaye hogya hogai krnay karnay seekhna seekhnay sikhna mil jaye ga esmay ismein usmein
ush ka leya bhe beghair baghair sakhta hian hein sakty hm busiens wagaira waghera uni ielts
""".split())
# English homographs removed from the lexicon so English text is not tagged Urdu
URDU -= set("or me main mai is us un in the bad mat tab bas h k ha na bro uni ielts mil ho hm hum ji bi q kay sab sb ap ye tm hen ga say".split())
NEUTRAL = re.compile(r"^(\d+|name|phone)$")


def tag(text):
    toks = [t.lower() for t in re.findall(r"[A-Za-z]+|\d+", text)]
    langs = []
    for t in toks:
        if NEUTRAL.match(t):
            continue
        langs.append("ur" if t in URDU else "en")
    return langs


def cmi(langs):
    """Code-Mixing Index (Das & Gambäck 2014), 0 = monolingual, up to 50 for two languages."""
    if not langs:
        return 0.0
    return 100 * (1 - max(langs.count("ur"), langs.count("en")) / len(langs))


def code_mixing():
    qs = list(csv.DictReader(open(ROOT / "data/eval_questions.csv", encoding="utf-8")))
    out = []
    for col in ("question_real", "question_synthetic", "question_english"):
        tags = [tag(q[col]) for q in qs]
        ur_share = [l.count("ur") / len(l) if l else 0 for l in tags]
        out.append(dict(condition=col, n=len(qs),
                        pct_questions_with_urdu=round(100 * sum(s > 0 for s in ur_share) / len(qs), 1),
                        mean_urdu_token_share=round(100 * sum(ur_share) / len(qs), 1),
                        mean_CMI=round(sum(cmi(l) for l in tags) / len(qs), 1),
                        mean_tokens=round(sum(len(l) for l in tags) / len(qs), 1)))
    return out


def paired_bootstrap(a, b):
    """Mean difference b-a with 95% CI and two-sided p from paired bootstrap."""
    n = len(a); d = [y - x for x, y in zip(a, b)]
    obs = sum(d) / n
    boots = []
    for _ in range(B):
        s = [d[RNG.randrange(n)] for _ in range(n)]
        boots.append(sum(s) / n)
    boots.sort()
    lo, hi = boots[int(0.025 * B)], boots[int(0.975 * B)]
    p = 2 * min(sum(x <= 0 for x in boots), sum(x >= 0 for x in boots)) / B
    return obs, lo, hi, min(p, 1.0)


def significance():
    rows = list(csv.DictReader(open(ROOT / "results/scores_per_question.csv", encoding="utf-8")))
    get = {}
    for r in rows:
        get[(r["system"], r["condition"], r["question_id"])] = r
    qids = sorted({r["question_id"] for r in rows})
    lang = {r["question_id"]: r["language"] for r in rows}
    cs = [q for q in qids if lang[q] != "english"]
    en = [q for q in qids if lang[q] == "english"]
    tests = []
    for metric in ("R@1", "R@5", "MRR"):
        for s in ("bm25", "e5", "bge-m3"):
            tests.append((f"{s}: real -> synthetic (all)", metric, [(s, "question_real")] * 2, qids, (s, "question_synthetic")))
            tests.append((f"{s}: real -> synthetic (originally English)", metric, None, en, (s, "question_synthetic")))
            tests.append((f"{s}: real -> English (code-switched)", metric, None, cs, (s, "question_english")))
        tests.append(("bge-m3 vs bm25 on real", metric, ("bm25", "question_real"), qids, ("bge-m3", "question_real")))
        tests.append(("bge-m3 vs bm25 on synthetic", metric, ("bm25", "question_synthetic"), qids, ("bge-m3", "question_synthetic")))
    out = []
    for name, metric, base, sub, comp in tests:
        if base is None or isinstance(base, list):
            base = (comp[0], "question_real")
        a = [float(get[(base[0], base[1], q)][metric]) for q in sub]
        b = [float(get[(comp[0], comp[1], q)][metric]) for q in sub]
        obs, lo, hi, p = paired_bootstrap(a, b)
        out.append(dict(comparison=name, metric=metric, n=len(sub), diff=round(obs, 3),
                        ci95_low=round(lo, 3), ci95_high=round(hi, 3), p_value=round(p, 4)))
    return out


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ = [r for r in csv.DictReader(open(ROOT / "results/summary.csv")) if r["subset"] == "all"]
    systems = ["bm25", "e5", "bge-m3"]; labels = ["BM25", "mE5-base", "BGE-M3"]
    conds = [("question_real", "Real", "#257de0"), ("question_english", "English version", "#f47230"),
             ("question_synthetic", "LLM-generated (synthetic)", "#00b894")]
    val = {(r["system"], r["condition"]): float(r["R@5"]) for r in summ}
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
    w = 0.26
    for j, (c, name, col) in enumerate(conds):
        xs = [i + (j - 1) * (w + 0.02) for i in range(3)]
        ys = [val[(s, c)] * 100 for s in systems]
        ax.bar(xs, ys, width=w, color=col, label=name, edgecolor="white", linewidth=1)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1, f"{y:.0f}", ha="center", va="bottom", fontsize=7, color="#191919")
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9, color="#191919")
    ax.set_ylabel("Recall@5 (%)", fontsize=9, color="#666666"); ax.set_ylim(0, 108)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb"); ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#666666", labelsize=8); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(ROOT / "results/fig_recall_at5.png")


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


def main():
    cm = code_mixing(); write(ROOT / "results/code_mixing.csv", cm)
    for r in cm: print(r)
    sig = significance(); write(ROOT / "results/significance.csv", sig)
    for r in sig:
        star = " *" if r["p_value"] < 0.05 else ""
        print(f"{r['comparison']:45} {r['metric']:4} n={r['n']:2} diff {r['diff']:+.3f} [{r['ci95_low']:+.3f},{r['ci95_high']:+.3f}] p={r['p_value']:.3f}{star}")
    figure(); print("saved results/fig_recall_at5.png")


if __name__ == "__main__":
    main()
