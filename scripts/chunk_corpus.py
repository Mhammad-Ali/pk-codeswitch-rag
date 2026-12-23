"""Split corpus/docs.jsonl into passages of ~150 words (paragraph-aware, 30-word overlap).

Run: python -m scripts.chunk_corpus   ->  corpus/passages.jsonl
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET, OVERLAP = 150, 30


def chunk(text: str):
    paras = [p.split() for p in text.split("\n") if p.strip()]
    cur = []
    for words in paras:
        while len(words) > TARGET:  # very long paragraph: cut it
            head, words = words[:TARGET], words[TARGET - OVERLAP:]
            if cur:
                yield cur
                cur = cur[-OVERLAP:]
            yield cur + head
            cur = head[-OVERLAP:]
        if len(cur) + len(words) > TARGET and len(cur) > OVERLAP:
            yield cur
            cur = cur[-OVERLAP:]
        cur = cur + words
    if len(cur) > OVERLAP:
        yield cur


def main() -> None:
    out = []
    for line in open(ROOT / "corpus" / "docs.jsonl", encoding="utf-8"):
        d = json.loads(line)
        for i, words in enumerate(chunk(d["text"])):
            out.append(dict(passage_id=f"{d['doc_id']}_p{i:02d}", doc_id=d["doc_id"],
                            topic=d["topic"], title=d["title"], url=d["url"],
                            text=" ".join(words)))
    with open(ROOT / "corpus" / "passages.jsonl", "w", encoding="utf-8") as f:
        for p in out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"{len(out)} passages from {len({p['doc_id'] for p in out})} documents")


if __name__ == "__main__":
    main()
