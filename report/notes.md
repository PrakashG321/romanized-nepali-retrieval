Reading notes
1. Script Gap (Khullar et al., 2025)

Citation: Manurag Khullar, Utkarsh Desai, Poorva Malviya, Aman Dalmia, Zheyuan Ryan Shi. "Script Gap: Evaluating LLM Triage on Indian Languages in Native vs Roman Scripts in a Real World Setting." arXiv:2512.10780, December 2025. https://arxiv.org/abs/2512.10780

Task: LLMs classify maternal and newborn health messages into 3 classes: Emergency / Non-emergency / Insufficient Information.

Data:

Real user messages from a partner organisation's WhatsApp service.
Five Indian languages (Hindi, Telugu, Kannada, Marathi, Punjabi) + Nepali, English baseline.
Nepali: 212 messages (125 native script, 87 Roman script). Small sample.
Also tested on a second dataset (HealthBench-based).

Models: GPT-4o, Claude Sonnet 4.5, DeepSeek V3, LLaMA 4 Maverick, Qwen3-80B, plus smaller and Indic-focused models (GPT-OSS-20B, Mixtral, Qwen2.5-7B, Sarvam).

Key findings:

Romanized input scored lower than native script for every model.
Nepali had the largest drops in the WhatsApp data: often over 15 F1 points, up to about 24. (TODO: check exact Nepali numbers in the results table before quoting.)
Strong models: about 1-8 points drop on average. Smaller models: much larger drops.
Fixes (weighted F1):
Model	Romanized	+ English translation	+ native-script conversion	Native baseline
GPT-4o	75.9	78.9	80.1	78.5
Qwen3-80B	70.5	77.1	78.0	78.2

-> Converting to native script recovered more than translating to English; for GPT-4o it fully closed the gap. -> Translating NATIVE-script input to English made scores worse.

Failure analysis (Qwen3-32B reasoning, judged by GPT-5.1), romanized errors on real data:

Two types: comprehension failure (did not understand) vs triage failure (understood, but wrong label).
Nepali: 65.6% comprehension failures, 34.4% triage failures.
For comparison: Hindi 27.4% comprehension; Kannada 80.6%; Telugu 73.9%.
So for Nepali, most errors come from the model not understanding Romanized text.

Proposed method: Uncertainty-based Selective Routing. First pass labels directly; only "Insufficient Information" cases go to a second pass that converts text to native script.

What they did NOT do (our gap):

No retrieval / RAG evaluated. Knowledge base was pasted directly into the prompt.
Their limitations section says it is an open question whether the same degradation appears in other domains and settings.
Small Nepali sample (212 messages); single organisation's data.

How to describe our project relative to this paper:

Prior work shows LLMs often fail to understand Romanized Nepali, and that converting queries to native script largely fixes this (Khullar et al., 2025). However, retrieval was not tested. In a RAG system the embedding model may misread a Romanized query and fetch the wrong documents, so the LLM never sees the right information. We measure whether retrieval shows the same script gap, and whether native-script conversion also fixes it.

Careful wording: say "they did not test retrieval", NOT "their results show retrieval is the cause". Their system had no retrieval step.

Idea for later (out of scope until March): selective routing for retrieval: transliterate the query only when retrieval confidence is low.