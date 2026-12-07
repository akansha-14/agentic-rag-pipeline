# Agentic RAG Pipeline

[![Unit Tests](https://github.com/akansha-14/agentic-rag-pipeline/actions/workflows/tests.yml/badge.svg?branch=feature/agentic-rag)](https://github.com/akansha-14/agentic-rag-pipeline/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue)
![Implementation](https://img.shields.io/badge/Custom%20Python%20Implementation-No%20RAG%20Frameworks-informational)
![Tests](https://img.shields.io/badge/Unit%20Tests-50%20Passing%20(Mocked)-brightgreen)

A Python implementation of a **Retrieval-Augmented Generation (RAG) pipeline** using Google's `google-genai` SDK and Gemini (`gemini-3.5-flash-lite`).

The project implements two approaches:

- **Traditional RAG:** Retrieves relevant document chunks and generates an answer in a single pass.
- **Agentic RAG:** Evaluates generated answers and retries retrieval with a refined query when the available context is insufficient.

The pipeline was developed across eight milestones, covering document processing, chunking, TF-based retrieval, context preparation, answer generation, Critic evaluation, query refinement, and benchmarking.

No LangChain, LangGraph, or external vector database is used. Retrieval, similarity calculations, and evaluation metrics are implemented directly in Python.

---

## Why This Project

The objective was to understand and implement the main components of a RAG system rather than rely on an existing RAG framework.

The implementation includes:

- Custom document chunking and term-frequency vectorization.
- Cosine similarity-based document retrieval (`TF-based Vector Retriever`).
- Precision@K and Mean Reciprocal Rank (MRR).
- Context construction with source and chunk references.
- Gemini-based answer generation with context-grounded prompting and abstention.
- Critic-based evaluation of relevance, groundedness, and completeness.
- Query refinement based on evaluation feedback and iterative retrieval.
- Comparison of Traditional RAG and Agentic RAG using a 40-question benchmark dataset.

The benchmark also tracks API calls, token usage, and latency to examine the additional cost of iterative retrieval.

---

## Benchmark Results: Traditional RAG vs. Agentic RAG

Measured differences in benchmark performance across the **40-question benchmark dataset** (`33` answerable, `7` unanswerable) over 5 documents (`22` chunks, `top_k=2`, `max_attempts=3`, `0` API errors):

| Metric | Traditional (Single-Pass) | Agentic RAG | Delta |
| :--- | :---: | :---: | :---: |
| **Acceptance Rate (Answerable)** | `42.4%` | `72.7%` | `+30.3%` |
| **Key-Fact Recall (Reference)** | `37.8%` | `53.5%` | `+15.7%` |
| **Doc Retrieval Hit Rate / MRR** | `84.8%` / `0.8030` | `93.9%` / `0.8939` | `+9.1%` / `+0.0909` |
| **Chunk Hit Rate / MRR** | `78.8%` / `0.7121` | `87.9%` / `0.7879` | `+9.1%` / `+0.0758` |
| **Grounded Rate (Critic)** | `100.0%` | `100.0%` | `+0.0%` |
| **Abstention Accuracy (Unanswerable)** | `100.0%` | `100.0%` | `+0.0%` |
| **Refinement Recovery Rate** | N/A | `52.6%` | — |
| **Avg Attempts / Query** | `1.00` | `2.02` | `+1.02` |
| **Total LLM Calls (40 queries)** | `53` | `144` | `+91` (`2.72x`) |
| **Total Tokens** | `21,547` | `56,968` | `+35,421` (`2.64x`) |
| **Mean / P50 / P95 Latency (ms)** | `2,295.6` / `1,105.2` / `10,072.3` | `3,283.8` / `3,410.6` / `5,323.2` | — |

> **Note on Grounded Rate:** `100.0%` grounded rate means the Critic judged every returned output as supported by the retrieved context or as a valid abstention. In [`critic.py`](critic.py), empty-context responses and explicit abstentions short-circuit before calling Gemini and are recorded as `grounded=True` (since no unsupported claim was generated). Groundedness measures context consistency rather than independent factual truth.

### Category-Wise Breakdown

| Category | $N$ | Traditional Acc / Abst | Agentic Acc / Abst | Traditional Fact Recall | Agentic Fact Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `straightforward` | 8 | `100.0%` | `100.0%` | `77.1%` | `77.1%` |
| `paraphrased` | 7 | `28.6%` | `42.9%` | `23.8%` | `38.1%` |
| `multi_chunk` | 7 | `42.9%` | `85.7%` | `46.4%` | `66.7%` |
| `multi_hop` | 6 | `0.0%` | `50.0%` | `6.7%` | `30.6%` |
| `ambiguous` | 5 | `20.0%` | `80.0%` | `20.0%` | `46.7%` |
| `unanswerable` | 7 | `100.0%` | `100.0%` | N/A | N/A |

---

## Benchmark Methodology

- **Live API Execution:** Both Traditional RAG and Agentic RAG were evaluated sequentially against live Gemini API calls (`gemini-3.5-flash-lite`) using a shared [`RateLimitedClient`](telemetry.py) (`13` requests/min) over the same 5-document corpus and 40-question dataset.
- **Expected Chunks:** Each answerable question in [`benchmark_dataset.py`](benchmark_dataset.py) maps to explicit `expected_sources` and `expected_chunks` validated programmatically against the actual `CHUNK_SIZE=150`, `CHUNK_OVERLAP=30` sliding-window output in [`tests/test_benchmark_dataset.py`](tests/test_benchmark_dataset.py).
- **Key-Fact Recall:** Calculated deterministically in [`evaluator.py`](evaluator.py) as the fraction of reference `key_facts` matched in the generated answer (returning `0.0` on abstentions or API errors), kept separate from Critic scores.
- **Retrieval MRR:** Computed at both document level and chunk level as `1 / rank` of the earliest retrieved result matching any expected target (`0.0` if none match in top-$K$).
- **Latency Measurement:** Measured per query with `time.perf_counter()` after initializing the shared Gemini client beforehand; rate-limit pacing wait time (`rate_limit_wait_ms`) is tracked and subtracted so latency reflects execution time rather than quota throttling.

See [results/milestone8_benchmark_report.md](results/milestone8_benchmark_report.md) for the full benchmark report.

---

## System Architecture

```mermaid
flowchart TD
    Q["User Question"] --> RET["TF-based Vector Retriever (Cosine Similarity)"]
    RET --> CTX["Context Builder (Source & Chunk ID Formatting)"]
    CTX --> GEN["Gemini Generator (Context-Grounded Prompt)"]
    GEN --> CRIT["Pydantic Critic (Relevance / Groundedness / Completeness)"]
    CRIT --> DEC{"Decision Maker"}
    DEC -- "ACCEPT (Grounded & Relevant)" --> OUT["Final Answer + Execution Trace"]
    DEC -- "ABSTAIN (Insufficient Context / Max Retries)" --> ABS["Abstention Response"]
    DEC -- "RETRY (Attempt < 3)" --> REF["Gemini Query Refiner"]
    REF --> RET
```

### Component Summary
1. **TF-based Vector Retriever (`vector_utils.py`, `retriever.py`):** Tokenizes text, builds a corpus vocabulary, encodes chunks and queries as term-frequency (TF) vectors, and ranks Top-$K$ chunks by cosine similarity. *(Dense neural embeddings and hybrid retrieval are planned future improvements.)*
2. **Context Builder (`context_builder.py`):** Formats retrieved chunks with `[source_document | Chunk ID: ...]` labels and returns a clear fallback when no chunks match.
3. **Generator & Critic (`generator.py`, `critic.py`):** The generator is prompted to use only supplied context and cite chunk IDs; the Critic returns Pydantic-validated JSON (`relevant`, `grounded`, `complete`, `score`, `decision`, `feedback`) and overrides `accept` to `retry` whenever `grounded` is `false`.
4. **Agent Loop & Decision Maker (`agent/`):** Orchestrates up to 3 attempts, refines queries from Critic feedback (`query_refiner.py`), prioritizes `grounded=True` when tracking the best candidate (`agent_loop.py`), and records an `execution_trace`.
5. **Telemetry (`telemetry.py`):** Records per-role API calls (`generator`, `critic`, `refiner`), Gemini `usage_metadata` token counts, and `Mean` / `P50` / `P95` latencies.

---

## Example Execution Traces

* **Paraphrased Query Recovery (`para_05`):**
  * *Query*: `"Why do repeated occurrences of a term stop increasing scores linearly in BM25?"`
  * *Attempt 1*: Term-frequency retrieval missed `advanced_retrieval_techniques.txt_chunk_2` $\rightarrow$ `RETRY`.
  * *Refined Query*: `"BM25 term frequency saturation diminishing returns parameter k1 formula"`
  * *Attempt 2*: Retrieved `advanced_retrieval_techniques.txt_chunk_2` & `chunk_3` $\rightarrow$ `ACCEPT`.
* **Domain-Adjacent Unanswerable Query (`trap_01`):**
  * *Query*: `"What are the exact k1 and b hyperparameter values used in the BM25 equation?"`
  * Although BM25 is discussed in the corpus, `k1` and `b` values are not present. After 3 attempts, the system returned `ABSTAIN` (`"The provided context is insufficient to answer this question."`) rather than filling in values from model memory.

---

## Limitations and Future Improvements

1. **Term-Frequency Vocabulary Mismatch (`paraphrased`: `42.9%` acceptance):** Exact-word TF vectors miss synonyms and conceptual phrasing on the first pass when keywords do not overlap. Adding dense embeddings and hybrid search (BM25 + dense vectors) is the main retrieval upgrade needed.
2. **`top_k=2` Constraint on Multi-Hop Queries (`multi_hop`: `30.6%` fact recall):** Questions spanning 3–4 chunks across multiple documents cannot fit all required chunks within `top_k=2`.
3. **Fixed-Length Character Chunking (`150` chars, `30` overlap):** Splits sentences mid-word; sentence-boundary or recursive chunking would preserve complete statements.
4. **Cost and Latency Overhead:** Iterative retries increased total LLM calls (`53` $\rightarrow$ `144`) and total tokens (`21,547` $\rightarrow$ `56,968`) across the 40-question run.

---

## Repository Structure

```text
agentic-rag-pipeline/
├── .github/workflows/tests.yml       # CI workflow running pytest & unittest on Python 3.11–3.13
├── agent/
│   ├── __init__.py
│   ├── agent_loop.py                 # Max-3 attempt orchestration, best-candidate tracking & trace
│   ├── decision_maker.py             # ACCEPT / RETRY / ABSTAIN decision rules
│   └── query_refiner.py              # Query refinement based on Critic feedback
├── documents/                        # 5-document knowledge base (22 chunks)
├── results/
│   └── milestone8_benchmark_report.md
├── tests/                            # 7 unit test suites (50 mocked tests, zero API cost)
├── benchmark_dataset.py              # 40-question benchmark dataset with validated chunk IDs
├── context_builder.py                # Traceable [source | Chunk ID] context formatting
├── critic.py                         # Pydantic-validated LLM answer evaluator
├── evaluator.py                      # Traditional vs. Agentic benchmark suite & CLI
├── generator.py                      # Gemini answer generation with key redaction
├── main.py                           # CLI (--query, --mode, --compare) & milestone walkthrough
├── retriever.py                      # TF-based VectorRetriever, Precision@K, and MRR
├── telemetry.py                      # Per-role call/token tracker, RateLimitedClient, P50/P95
├── vector_utils.py                   # Tokenization, TF vectors, cosine similarity
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Quickstart & Usage

### 1. Install Dependencies & Configure API Key
```powershell
git clone https://github.com/akansha-14/agentic-rag-pipeline.git
cd agentic-rag-pipeline
pip install -r requirements.txt
```

Create a local `.env` file (excluded from Git via `.gitignore`) based on `.env.example`:
```ini
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 2. Run via CLI (`main.py`)
```powershell
# Ask a question using Agentic RAG
python main.py --query "How does BM25 improve upon TF-IDF?" --mode agentic

# Compare Traditional vs. Agentic RAG on one question
python main.py --compare --query "Why might lexical search miss synonyms?"

# Run the full milestone walkthrough
python main.py
```

### 3. Run the 40-Question Benchmark (`evaluator.py`)
```powershell
python evaluator.py --top-k 2 --max-attempts 3 --rpm 13
```

### 4. Run Unit Tests (Zero API Cost)
```powershell
pytest
# or
python -m unittest discover -s tests -v
```
