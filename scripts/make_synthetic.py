"""Generate one synthetic code-switched (Roman Urdu-English) twin per evaluation question.

The model sees ONLY the English version of each question (never the real WhatsApp text),
so the twin reflects how an LLM imagines Pakistani users write.
Run: python -m scripts.make_synthetic      (needs GEMINI_API_KEY in .env)
Output: adds column `question_synthetic` to data/eval_questions.csv and logs the prompt/model
        to data/synthetic_generation_log.json
"""
import csv, json, os, time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemini-2.5-flash"
TEMPERATURE = 0.7
PROMPT = (
    "You are helping build a research dataset. Rewrite the following question the way a young "
    "Pakistani freelancer or agency owner would type it in a WhatsApp community group, using "
    "code-switched Roman Urdu and English (Urdu written in Latin letters, mixed with English words). "
    "Keep the meaning exactly the same; do not add or remove information. "
    "Return only the rewritten question, nothing else.\n\nQuestion: {q}"
)


def main():
    load_dotenv(ROOT / ".env")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    path = ROOT / "data/eval_questions.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    fields = list(rows[0].keys()) + ([] if "question_synthetic" in rows[0] else ["question_synthetic"])

    def save():  # write after every question so a crash loses nothing
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    for i, r in enumerate(rows, 1):
        if r.get("question_synthetic"):
            continue
        for attempt in range(6):  # the free tier is often busy (503/429): wait and retry
            try:
                resp = client.models.generate_content(
                    model=MODEL, contents=PROMPT.format(q=r["question_english"]),
                    config=types.GenerateContentConfig(temperature=TEMPERATURE))
                break
            except (errors.ServerError, errors.ClientError) as e:
                wait = 10 * (attempt + 1)
                print(f"  busy ({getattr(e, 'code', '?')}), retrying in {wait}s")
                time.sleep(wait)
        else:
            print("  still failing; run the script again later, it continues where it stopped")
            save()
            return
        r["question_synthetic"] = " ".join(resp.text.split())
        print(f"[{i}/{len(rows)}] {r['question_id']}: {r['question_synthetic'][:90]}")
        save()
        time.sleep(1)
    json.dump({"model": MODEL, "temperature": TEMPERATURE, "prompt": PROMPT,
               "input_column": "question_english", "n": len(rows),
               "generated_at": datetime.now(timezone.utc).isoformat()},
              open(ROOT / "data/synthetic_generation_log.json", "w"), indent=2)
    print("saved question_synthetic for", len(rows), "questions")


if __name__ == "__main__":
    main()
