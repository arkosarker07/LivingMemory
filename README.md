---
title: LivingMemory
app_file: main_chatbot.py
sdk: gradio
sdk_version: 5.25.0
---

# Living Memory

A dynamic memory management middleware for LLM agents, built as a thesis prototype and evaluated on the LoCoMo benchmark.

Most chatbot memory systems just append every message to a vector database and hope cosine similarity finds the right chunk later. Over time, that fills the database with filler, duplicates, and outdated facts. Living Memory sits between the chat loop and ChromaDB to decide what is worth saving, what should fade over time, and when related fragments should be merged into a single summary.

## Demo

![Living Memory Gradio demo recalling favorite sports from persistent ChromaDB memory](demo.png)

The Gradio interface runs the full pipeline live—retrieving ranked memories for each turn, filtering new turns through the write path, tracking active vs. archived (contradicted) entries, and showing the countdown to the next background consolidation pass.

## Benchmark Results (LoCoMo)

Evaluated across **10 LoCoMo conversations (1,540 QA pairs)** using a 4-condition ablation study with `qwen2.5:7b` (via local Ollama), simulated 72-hour gaps between sessions, and token-level F1 with Porter stemming (adversarial questions excluded).

| Condition | Overall F1 | Tokens / Query | Active Memories |
|---|---:|---:|---:|
| Naive RAG (Baseline) | 0.0575 | 341 | 588 |
| Scoring Only | 0.0524 | 281 | 276 |
| Consolidation Only | 0.0527 | 239 | 572 |
| **Full Living Memory** | **0.0537** | **278** | **271** |

### F1 by Question Type

| Condition | Single-Hop | Multi-Hop | Temporal | Open-Domain |
|---|---:|---:|---:|---:|
| Naive RAG (Baseline) | 0.0536 | 0.0148 | 0.0504 | 0.0768 |
| Scoring Only | 0.0581 | 0.0118 | 0.0622 | 0.0651 |
| Consolidation Only | 0.0600 | 0.0087 | 0.0605 | 0.0672 |
| **Full Living Memory** | 0.0576 | 0.0118 | **0.0628** | 0.0677 |

**Key takeaways:**
- **53.9% smaller memory store** (`588 → 271` active memories)
- **18.5% fewer tokens per query** (`341 → 278`; Consolidation Only reaches `239`)
- **+24.6% on temporal questions** (`0.0504 → 0.0628`) and **+7.5% on single-hop** (`0.0536 → 0.0576`)
- **Honest tradeoff:** overall F1 dipped slightly (`0.0575 → 0.0537`, `-0.0038`), mostly on open-domain and multi-hop questions. Raw token-level F1 scores are also modest across all conditions because local 7B answers tend to be wordier than LoCoMo's short ground-truth spans.

![Memory count and token efficiency chart across ablation conditions](efficiency_chart_10convo.png)

![F1 score by question type across ablation conditions](f1_by_type_chart_10convo.png)

Full raw results live in [`evaluation_report_10.md`](evaluation_report_10.md) and [`evaluation_results_10.json`](evaluation_results_10.json).

## How It Works

![Living Memory system overview](overview.png)

The middleware is split into three independent paths backed by a shared local ChromaDB collection (`all-MiniLM-L6-v2` default embeddings—no embedding API cost):

### 1. Write Path (`middleware/write_path.py`)
![Write path diagram](write.png)

Every incoming message passes through a cheap filter before hitting the LLM:
- **Exact duplicate cutoff:** discards messages with cosine similarity `>= 0.98` to an existing memory.
- **Collision override:** if similarity is `>= 0.75`, skips the math filter and sends the message straight to the LLM so potential contradictions are never silently dropped.
- **Math filter:** computes `0.4 × semantic_density + 0.6 × novelty` over the last 5 active memories; discards below `0.35`.
- **Single LLM evaluation:** one JSON call scores importance (`0–10`, saved when `>= 5`) and checks for contradictions against the top-3 similar memories. Contradicted memories are **archived**, not deleted, keeping an audit trail.

### 2. Read Path (`middleware/read_path.py`)
![Read path diagram](read.png)

On each user query, the read path fetches the top-20 active memories for the session and ranks them by dynamic utility:

```text
U = S * [I(m) * max(floor, e^(-λ * Δt)) * (1 + log(1 + access_count))]
```

- `S`: cosine similarity to the query
- `I(m)`: normalized importance score (`0.0–1.0`)
- `e^(-λ * Δt)`: exponential decay over hours elapsed (`λ = 0.001`, ~30-day half-life) with a `0.20` floor so important memories never vanish completely
- `1 + log(1 + access_count)`: spacing-effect boost for frequently retrieved memories

Memories below `0.10` utility are filtered out, and the top-5 are injected into the prompt. Retrieved memories then have their `access_count` incremented and `last_accessed_at` refreshed.

### 3. Background Consolidator (`middleware/consolidator.py`)
![Consolidator diagram](consolidator.png)

Every `50` saves (when at least `6` active episodic memories exist), a background thread:
1. Groups active episodic memories **per session** using average-linkage agglomerative clustering (`similarity >= 0.75`, so no fixed `K` is needed).
2. Merges clusters of `3+` memories into one concise semantic summary via a single LLM call.
3. Inherits metadata using the **MAX rule** (`max` importance and `access_count`, earliest `created_at`, latest `last_accessed_at`) so consolidated memories don't compound forever and become immortal.
4. Hard-deletes the original fragments only after the summary is saved (with rollback on delete failure) and keeps `source_ids` for traceability.

## Design Decisions Worth Noting

- **One LLM call on write, not two:** combining importance scoring and contradiction detection with a short reasoning field cuts latency and API usage in half.
- **Archive vs. hard-delete:** contradictions are *archived* because intent detection can be wrong; consolidated fragments are *hard-deleted* because compression is meant to reduce retrieval noise and token usage.
- **Session isolation everywhere:** retrieval, collision checks, and consolidation all scope queries by `session_id`, covered by unit tests in `middleware/test_regressions.py`.
- **Rate-limit resilience:** Groq API calls wrap `429` responses in exponential backoff (`2s → 4s → 8s → 16s`).

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=qwen/qwen3.8-27b
```

### 3. Run the chatbot
```bash
python main_chatbot.py
```
This launches the Gradio UI at `http://localhost:7860` with persistent storage under `./data/middleware_db`.

### 4. Run regression tests
```bash
python -m unittest discover -s middleware -p "test_regressions.py" -v
```

### 5. Reproduce the LoCoMo evaluation
Requires [Ollama](https://ollama.com/) running locally with `qwen2.5:7b` pulled:
```bash
# Quick check (5 QA pairs per condition)
python evaluate.py --dry-run

# Full ablation run across all 4 conditions
python evaluate.py
```

## Project Structure

```text
LivingMemory/
├── main_chatbot.py            # Gradio UI + background consolidation trigger
├── evaluate.py                # 4-condition LoCoMo benchmark harness
├── generate_charts_10convo.py # Benchmark plotting script
├── baseline/
│   └── naive_rag.py           # Baseline vector store without filtering/decay
├── middleware/
│   ├── memory_schema.py       # MemoryObject dataclass & ChromaDB serialization
│   ├── write_path.py          # Math filter, collision override, importance + contradiction check
│   ├── read_path.py           # Utility scoring, decay, spacing-effect reinforcement
│   ├── consolidator.py        # Agglomerative clustering + LLM merge + MAX inheritance
│   └── test_regressions.py    # Unit tests for session isolation & safety checks
├── evaluation_report_10.md    # 10-conversation ablation report
└── requirements.txt
```

## Tech Stack

- **LLM Inference:** Groq API (`qwen/qwen3.8-27b`) for the live app, Ollama (`qwen2.5:7b`) for reproducible local evaluation
- **Vector DB & Embeddings:** ChromaDB with local default sentence-transformer embeddings
- **Clustering & Scoring:** scikit-learn, NumPy, NLTK (Porter stemmer for F1)
- **UI:** Gradio 5.25.0

## Known Limitations & Next Steps

- **Single-user demo session:** `main_chatbot.py` currently uses a fixed `default_user` session ID so local memories persist across refreshes; deploying multi-user requires proper auth/per-user session IDs.
- **Evaluation metrics:** Porter-stemmed token F1 penalizes paraphrased answers from smaller models. Adding an LLM-as-a-judge metric alongside F1 and testing larger models would give a clearer picture of answer quality.
- **Dependency pinning:** `requirements.txt` allows `gradio>=4.0.0`, while the app and Space metadata target `gradio==5.25.0`. Pinning it avoids breaking changes on Gradio 6+.
