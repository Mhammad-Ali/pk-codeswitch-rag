# How Pakistani users really ask: real vs. LLM-generated code-switched queries for RAG

Work in progress (December 2026).

## Questions
1. How do real Pakistani users phrase help questions (English, Roman Urdu, mixed)?
2. Do LLM-generated code-switched queries resemble real ones?
3. Does the difference change retrieval-augmented generation (RAG) results?

## Data
- `data/human_questions.csv`: 275 real questions from three WhatsApp groups (two professional community groups, one friends group), copied verbatim, with names and phone numbers removed. Language labels by a native speaker (`language_human`); LLM draft labels kept separately for agreement analysis.
- `corpus/seed_urls.csv`: English help pages, mostly official sources, on the topics the questions ask about.

## Ethics
Questions are anonymised (no names, numbers or author identities). Group members are informed and can ask for their messages to be removed.
