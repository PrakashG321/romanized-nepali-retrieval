# Romanized Nepali Retrieval

## Research question
Nepali RAG retrieval works well with Devanagari queries. How much does accuracy drop when
people type the way they really type (Romanized Nepali or Nepali-English code-mixing),
and does converting the query to Devanagari first fix it?

## Experiment
- Documents: Nepali passages in Devanagari with known correct answers.
- Queries: each question in 3 versions: `devanagari`, `romanized`, `mixed`.
  Romanized and mixed versions are typed by real human volunteers.
- Retrieval methods: BM25 (rank_bm25), dense (BAAI/bge-m3, intfloat/multilingual-e5),
  hybrid (BM25 + dense with reciprocal rank fusion), optional cross-encoder reranker.
- Fix: transliterate romanized/mixed queries to Devanagari (rule-based library and an LLM),
  then search again.
- Metrics: Recall@1, Recall@5, Recall@10, MRR, nDCG@10, latency per query.

## Related work (verified — read these first, cite only these unless I add more)
- Multi-task Nepali LLM/embedding benchmark ("How Well Does AI Understand Nepali?");
  code and data: github.com/RameshKadariya/nepali-llm-benchmark. BGE-M3 ~84% Recall@1
  on Devanagari passage retrieval. This is our Devanagari baseline to reproduce.
- Nepali legal RAG: arXiv 2606.07523. BM25 beat off-the-shelf multilingual embeddings.
- Romanized Nepali small-model adaptation: arXiv 2611.12628. Cites 61.0% Romanized
  queries in a Nepali health chatbot; says it does not test natural spelling variation
  or code-switching (our gap).
- Script Gap (arXiv 2512.10780): LLM triage on real user messages in native vs Roman script,
  including 212 Nepali messages. Romanized input scored lower for every model; normalizing to
  native script recovered most of the gap. Did NOT evaluate retrieval or embeddings. Our project
  extends this question to the retrieval step of RAG.
- Nepali Passport QA retrieval dataset: arXiv 2603.13320 (BM25 vs embeddings vs hybrid).
- Starter tooling, no human-validated data yet: github.com/Rahulchaube1/nepali-retrieval-eval.
- Background: Lewis et al. 2020 (original RAG paper); Thakur et al. 2021 (BEIR benchmark).
- If you suggest any other paper, say whether you have verified it exists, and give a
  link I can check. Never present an unverified paper as real.

## Project layout
- `data/raw/` — original data, including volunteer submissions. Read-only.
- `data/processed/` — cleaned data produced by scripts.
- `src/` — reusable code (retrieval, metrics, transliteration, data loading).
- `experiments/` — scripts that run experiments and write to `results/`.
- `results/` — output files from experiments only.
- `report/` — write-up and charts.

## Commands
- Activate environment (Windows): `.venv\Scripts\activate`
- Activate environment (Mac/Linux): `source .venv/bin/activate`
- Setup test: `python test_setup.py`
- Run all scripts from the repository root.

## Rules (always follow)
- NEVER write, generate, edit or "correct" romanized or mixed queries. Real human spelling
  variation is the point of the dataset. If queries are missing, stop and ask me.
- NEVER modify any file in `data/raw/`. Write cleaned versions to `data/processed/`.
- NEVER create, edit or estimate numbers in `results/`. Results come only from running scripts.
- Ask before installing any new package. Add every package to `requirements.txt` with its version.
- Ask before running `git commit` or `git push`.
- Use fixed random seeds so every result is reproducible.
- Code style: small functions, type hints, a short docstring on each function,
  comments explaining any ML/IR step.
- After every change, explain in plain language what you changed and why.
- Stay in scope: no fine-tuning, no web app, no extra languages. Suggest ideas instead of building them.
- Cite related work in the report; never invent papers, citations or findings.