# Romanized Nepali Retrieval

## Research Question
Nepali RAG retrieval works well with Devanagari queries. How much does accuracy drop when people type the way they really type (Romanized Nepali or Nepali-English code-mixing), and does converting the query to Devanagari first fix it?

## Current Status
Work in progress: reproducing the Devanagari baseline.

## Project Layout
- `data/raw/` — original data, including volunteer submissions. (Read-only)
- `data/processed/` — cleaned data produced by scripts.
- `src/` — reusable code (retrieval, metrics, transliteration, data loading).
- `experiments/` — scripts that run experiments and write to `results/`.
- `results/` — output files from experiments only.
- `report/` — write-up and charts.

## Quick Start
To run the initial setup test, execute:
```bash
python test_setup.py
```
