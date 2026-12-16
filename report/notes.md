# Reading notes

## 1. Script Gap (Khullar et al., 2025)

**Citation:** Manurag Khullar, Utkarsh Desai, Poorva Malviya, Aman Dalmia, Zheyuan Ryan Shi. "Script Gap: Evaluating LLM Triage on Indian Languages in Native vs Roman Scripts in a Real World Setting." arXiv:2512.10780, December 2025. https://arxiv.org/abs/2512.10780

**Task:** LLMs classify maternal and newborn health messages into 3 classes: Emergency / Non-emergency / Insufficient Information.

### Data:

- Real user messages from a partner organisation's WhatsApp service.
- Five Indian languages (Hindi, Telugu, Kannada, Marathi, Punjabi) + Nepali, English baseline.
- Nepali: 212 messages (125 native script, 87 Roman script). Small sample.
- Also tested on a second dataset (HealthBench-based).

**Models:** GPT-4o, Claude Sonnet 4.5, DeepSeek V3, LLaMA 4 Maverick, Qwen3-80B, plus smaller and Indic-focused models (GPT-OSS-20B, Mixtral, Qwen2.5-7B, Sarvam).

### Key findings:

- Romanized input scored lower than native script for every model.
- Nepali had the largest drops in the WhatsApp data: often over 15 F1 points, up to about 24. (TODO: check exact Nepali numbers in the results table before quoting.)
- Strong models: about 1-8 points drop on average. Smaller models: much larger drops.
- Fixes (weighted F1):

| Model | Romanized | + English translation | + native-script conversion | Native baseline |
|---|---|---|---|---|
| GPT-4o | 75.9 | 78.9 | 80.1 | 78.5 |
| Qwen3-80B | 70.5 | 77.1 | 78.0 | 78.2 |

-> Converting to native script recovered more than translating to English; for GPT-4o it fully closed the gap.

-> Translating NATIVE-script input to English made scores worse.

### Failure analysis (Qwen3-32B reasoning, judged by GPT-5.1), romanized errors on real data:

- Two types: comprehension failure (did not understand) vs triage failure (understood, but wrong label).
- Nepali: 65.6% comprehension failures, 34.4% triage failures.
- For comparison: Hindi 27.4% comprehension; Kannada 80.6%; Telugu 73.9%.
- So for Nepali, most errors come from the model not understanding Romanized text.

**Proposed method:** Uncertainty-based Selective Routing. First pass labels directly; only "Insufficient Information" cases go to a second pass that converts text to native script.

### What they did NOT do (our gap):

- No retrieval / RAG evaluated. Knowledge base was pasted directly into the prompt.
- Their limitations section says it is an open question whether the same degradation appears in other domains and settings.
- Small Nepali sample (212 messages); single organisation's data.

### How to describe our project relative to this paper:

Prior work shows LLMs often fail to understand Romanized Nepali, and that converting queries to native script largely fixes this (Khullar et al., 2025). However, retrieval was not tested. In a RAG system the embedding model may misread a Romanized query and fetch the wrong documents, so the LLM never sees the right information. We measure whether retrieval shows the same script gap, and whether native-script conversion also fixes it.

**Careful wording:** say "they did not test retrieval", NOT "their results show retrieval is the cause". Their system had no retrieval step.

**Idea for later (out of scope until March):** selective routing for retrieval: transliterate the query only when retrieval confidence is low.

## 2. How Well Does AI Understand Nepali? (Kadariya, 2026)

**Citation:** Ramesh Kadariya. "How Well Does AI Understand Nepali? A Multi-Task Benchmark of Large Language Models and Embedding Models on a Low-Resource Language." 2026. Code, data and paper PDF: https://github.com/RameshKadariya/nepali-llm-benchmark (paper/paper.pdf). README says published on Zenodo and ResearchGate, but gives no link. (TODO: search zenodo.org for the title and use its DOI if one exists.)

**Source note:** all numbers below checked against paper/paper.pdf (Dec 12). The PDF shows no year; 2026 comes from the repo's CITATION.cff.

**Task:** a benchmark with several tasks. Two matter for us: tokenization cost and passage retrieval.

### Data:

- Passages from Belebele (parallel Nepali-English passages).
- Retrieval corpus: 488 unique Nepali passages.
- Queries: 200, one question per unique passage, each in a Nepali and an English version.
- Each query has exactly one correct (gold) passage: the one the question was written against.

### Retrieval settings (only two):

- Monolingual: Nepali query -> Nepali passages.
- Cross-lingual: English query -> Nepali passages.
- No Romanized or code-mixed queries.

**Models (embeddings):** BGE-M3, multilingual-e5-small, multilingual-e5-base, LaBSE, paraphrase-multilingual-MiniLM-L12-v2, and all-MiniLM-L6-v2 as an English-only control.

**Method:** cosine similarity over L2-normalized embeddings; E5 models get their "query:" / "passage:" prefixes.

### Key findings:

**Retrieval (Table V, Recall@1, mono / cross):**

| Model | Mono R@1 | Cross R@1 |
|---|---|---|
| BGE-M3 | 84.0 | 81.0 |
| multilingual-e5-small | 77.5 | 79.0 |
| multilingual-e5-base | 77.0 | 76.5 |
| LaBSE | 58.0 | 63.5 |
| paraphrase-multilingual-MiniLM | 15.0 | 52.5 |
| all-MiniLM-L6 (English-only control) | 1.0 | 4.5 |

BGE-M3 mono also: Recall@10 95.0, MRR 0.879. Cross: Recall@10 96.0, MRR 0.863.

-> 84.0% = BGE-M3, monolingual, Recall@1. This is our Devanagari baseline to reproduce.

-> The control near 1% shows the task needs real Nepali understanding, not string overlap (random chance = 1/488, about 0.2%).

**Tokenization (Table I):** Nepali needs more tokens than English for the same content.

- GPT-4 tokenizer (cl100k): 4.79x on average (mean of per-passage ratios, SD 0.58). Range across 12 tokenizers: about 0.47x (NepBERTa) to 7.59x (GPT-2).
- Paper's claim: Nepali users pay about 5x more per unit of information and fit about 5x less into the same context window.

**Methodology finding (Sec. V-C, not retrieval):** LLMs answered with Devanagari digits (e.g. ३), and an ASCII-only parser counted them as wrong. Llama 3.1 8B seemed to abstain on 71 of 200 Nepali items. Fixing the parser raised its Nepali accuracy from 40.5% to 57.0%.

-> Lesson for us: २०८१ and 2081 are different strings. BM25 will not match them. Consider digit normalization in data cleaning.

### Inconsistencies to be careful about:

- Conclusion says 84% top-1 "monolingually and cross-lingually alike", but Table V gives 81.0% cross-lingual. Quote Table V, not the conclusion.
- Method section says Recall@5 is reported, but Table V has no Recall@5 column.

### What they did NOT do (our gap):

- Only Devanagari and English queries. The paper describes its sentiment data as containing "romanized fragments, code-mixing", but never evaluates them. Limitations section does not mention Romanized text.
- Limitations admits the retrieval setting is "favorable": questions were written against their passages, so they share many words.
- No transliteration fix tested.

### Claims in the paper that our project directly tests (quote these exactly):

- Sec. V-F: retrieval "is a solved problem at this scale with current open models." -> Solved for Devanagari and English queries. We test whether it still holds for Romanized queries.
- Sec. V-F: "Systems can therefore accept English queries over Nepali document collections, or mix query languages, without a dedicated translation step." -> They only tested pure English queries, never mixed ones. Our mixed queries test this claim directly.
- Sec. VI-B: "real users write in the informal register. A model selection decision based on Belebele-style scores alone would materially overestimate deployed quality." -> The author says this about LLMs (sentiment task). It supports our motivation: benchmarks use clean, formal queries, while real users type informally.

### How to describe our project relative to this paper:

Kadariya (2026) shows that multilingual embeddings retrieve Nepali passages well from Devanagari queries (BGE-M3: 84.0% Recall@1) and English queries (81.0%). We reproduce this Devanagari baseline and test the query form real users often type, Romanized and code-mixed Nepali, which the benchmark does not cover.

**Careful wording:** say "84.0% Recall@1 for BGE-M3 on Devanagari queries", NOT "Nepali retrieval is solved" in our own voice. The author does call it "a solved problem at this scale", but the setting is favorable and small (200 queries, 488 passages). Quote the author's claim, then say what we test.

**Useful for Week 2 reproduction:** embeddings were run locally on CPU, seed 42, frozen files in data/frozen/ (retrieval_corpus_ne.jsonl, retrieval_queries.jsonl). Should run on our laptop.
