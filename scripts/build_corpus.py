"""Download the seed pages and save their main text as the English document corpus.

Run from the repo root:  python -m scripts.build_corpus
Output: corpus/raw/<doc_id>.html|pdf, corpus/docs.jsonl, corpus/fetch_log.csv

Pages that block scripts were opened in a normal browser and their main article
text saved as corpus/manual/<doc_id>.txt (first line = title, second = source URL);
.pdf or .html saves also work. Unreachable pages are listed in corpus/excluded.csv.
Manual files are used first, then cached downloads, then a fresh download.
"""
import csv, hashlib, io, json, time
from pathlib import Path
from urllib.robotparser import RobotFileParser
from urllib.parse import urlparse

import requests
import trafilatura
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ROOT / "corpus" / "seed_urls.csv"
RAW = ROOT / "corpus" / "raw"
MANUAL = ROOT / "corpus" / "manual"
OUT = ROOT / "corpus" / "docs.jsonl"
LOG = ROOT / "corpus" / "fetch_log.csv"
UA = "pk-codeswitch-rag research crawler (academic project; contact via GitHub Mhammad-Ali)"
DELAY = 2.0  # seconds between requests, to be polite

_robots = {}


def allowed(url: str) -> bool:
    base = "{0.scheme}://{0.netloc}".format(urlparse(url))
    if base not in _robots:
        rp = RobotFileParser(base + "/robots.txt")
        try:
            rp.read()
        except Exception:
            rp = None
        _robots[base] = rp
    rp = _robots[base]
    return True if rp is None else rp.can_fetch(UA, url)


def extract(url: str, content: bytes, ctype: str) -> tuple[str, str]:
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        return "", text
    html = content.decode("utf-8", errors="replace")
    meta = trafilatura.extract_metadata(html)
    text = trafilatura.extract(html, include_comments=False, include_tables=True) or ""
    return (meta.title if meta and meta.title else ""), text


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    seeds = list(csv.DictReader(open(SEEDS, encoding="utf-8")))
    docs, log = [], []
    for i, s in enumerate(seeds, 1):
        url = s["url"].strip()
        doc_id = "D" + hashlib.sha1(url.encode()).hexdigest()[:8]
        status, note, n_words = "", "", 0
        manual = [p for p in (MANUAL / f"{doc_id}.txt", MANUAL / f"{doc_id}.pdf",
                              MANUAL / f"{doc_id}.html") if p.exists()]
        cached = [p for p in (RAW / f"{doc_id}.pdf", RAW / f"{doc_id}.html") if p.exists()]
        try:
            if manual or cached:
                src = (manual or cached)[0]
                status = "manual" if manual else "cached"
                if src.suffix == ".txt":
                    text = src.read_text(encoding="utf-8")
                    title = text.splitlines()[0].strip()
                else:
                    ctype = "pdf" if src.suffix == ".pdf" else "html"
                    title, text = extract(url, src.read_bytes(), ctype)
                n_words = len(text.split())
                if n_words < 80:
                    note = "too_little_text"
                else:
                    docs.append(dict(doc_id=doc_id, url=url, topic=s["topic"],
                                     source_kind=s["source_kind"], title=title, text=text,
                                     collection="manual_browser_save" if manual else "script"))
            elif not allowed(url):
                status = "robots_disallowed"
            else:
                r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
                status = str(r.status_code)
                if r.ok:
                    ctype = r.headers.get("content-type", "")
                    ext = "pdf" if ("pdf" in ctype or url.lower().endswith(".pdf")) else "html"
                    (RAW / f"{doc_id}.{ext}").write_bytes(r.content)
                    title, text = extract(url, r.content, ctype)
                    n_words = len(text.split())
                    if n_words < 80:
                        note = "too_little_text (login wall or JS page?)"
                    else:
                        docs.append(dict(doc_id=doc_id, url=url, topic=s["topic"],
                                         source_kind=s["source_kind"], title=title, text=text,
                                         collection="script"))
        except Exception as e:  # keep going; failures are logged, not hidden
            status, note = "error", f"{type(e).__name__}: {e}"[:200]
        log.append(dict(doc_id=doc_id, url=url, status=status, words=n_words, note=note))
        print(f"[{i}/{len(seeds)}] {status:>17} {n_words:>6} words  {url[:80]}")
        if status not in ("manual", "cached"):
            time.sleep(DELAY)

    with open(OUT, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(LOG, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "url", "status", "words", "note"])
        w.writeheader()
        w.writerows(log)
    print(f"\nSaved {len(docs)} documents to {OUT.relative_to(ROOT)}; "
          f"{len(seeds) - len(docs)} need attention (see {LOG.relative_to(ROOT)}).")


if __name__ == "__main__":
    main()
