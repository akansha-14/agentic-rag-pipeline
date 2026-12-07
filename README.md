# Agentic RAG Pipeline (Mini RAG Lab)

An educational, hands-on Retrieval-Augmented Generation (RAG) pipeline built step-by-step from scratch in pure Python, progressing from basic document loading all the way to autonomous self-correction and agentic retrieval loops.

---

## Agentic RAG Architecture

```text
                     [ User Question ]
                             │
                             ▼
 ┌─────────────────────────────────────────────────────────┐
 │                   AGENTIC RETRIEVAL LOOP                │
 │                     (Max 3 Attempts)                    │
 │                                                         │
 │   ┌─────────────────┐                                   │
 │   │  Current Query  │ ◄─────────────────────────────┐   │
 │   └────────┬────────┘                               │   │
 │            │                                        │   │
 │            ▼                                        │   │
 │   ┌─────────────────┐                               │   │
 │   │ VectorRetriever │ (Cosine Similarity Search)    │   │
 │   └────────┬────────┘                               │   │
 │            │                                        │   │
 │            ▼                                        │   │
 │   ┌─────────────────┐                               │   │
 │   │ Context Builder │ (Provenance Tagging)          │   │
 │   └────────┬────────┘                               │   │
 │            │                                        │   │
 │            ▼                                        │   │
 │   ┌─────────────────┐                               │   │
 │   │ AnswerGenerator │ (Grounded Gemini Generation)  │   │
 │   └────────┬────────┘                               │   │
 │            │                                        │   │
 │            ▼                                        │   │
 │   ┌─────────────────┐                               │   │
 │   │ Critic Evaluator│ (Relevance, Groundedness,     │   │
 │   │                 │  Completeness, Score)         │   │
 │   └────────┬────────┘                               │   │
 │            │                                        │   │
 │            ▼                                        │   │
 │   ┌─────────────────┐                               │   │
 │   │ Decision Maker  │ ── RETRY ──► [Query Refiner] ─┘   │
 │   └────────┬────────┘              (Targeted Reformulation)
 │            │                                            │
 │      ACCEPT or ABSTAIN                                  │
 └────────────┼────────────────────────────────────────────┘
              │
              ▼
   [Final Answer + Execution Trace]
```

---

## Milestone 7: Agentic Retrieval Loop

### 1. What the Agent Loop Does
Traditional RAG is passive and single-pass: if the initial retrieval misses relevant context, the generator produces an incomplete answer or hallucinates, and the system fails silently.

The **Agentic Retrieval Loop** transforms RAG into an active, self-correcting system:
1. **Retrieves** initial context and generates a candidate answer.
2. **Evaluates** the candidate answer using the **Critic**.
3. **Decides** whether the answer is acceptable (`ACCEPT`), needs better context (`RETRY`), or whether the system must abstain (`ABSTAIN`).
4. **Refines the Query** if retrying, using Gemini to diagnose what information is missing and formulate a more targeted search query.
5. **Tracks the Best Answer** across all attempts so that a weaker retry never replaces a stronger previous candidate.

### 2. Decision-Making Mechanism (`decision_maker.py`)
Decisions are strictly controlled by evidence:
- **`ACCEPT`**: Only granted when `grounded=True`, `relevant=True`, and the Critic decision is `accept`.
- **`RETRY`**: Triggered when the answer contains ungrounded claims, missing aspects, or low relevance, **and** remaining attempts are available (`attempt < max_attempts`).
- **`ABSTAIN`**: Triggered when the retrieved context is inherently empty/unrelated, or when the 3-attempt retry limit is exhausted without an acceptable answer.
*Rule: An answer containing ungrounded claims is NEVER accepted, regardless of its score.*

### 3. Query Refinement (`query_refiner.py`)
When a retry is needed, the Query Refiner:
- Analyzes the original query, the previous query, the context retrieved, and the Critic's specific feedback.
- Produces a direct, keyword-dense search query aimed at retrieving the exact missing concepts.
- Preserves user intent and avoids drifting off-topic.
- Includes automatic fallback to the original query if the model returns invalid text.

### 4. Retry Limits & Best-Answer Tracking
- **Attempt Cap**: Capped at exactly **3 attempts** to prevent infinite loops and limit API quota consumption.
- **Candidate Ranking**:
  1. **Groundedness takes absolute precedence**: An ungrounded answer can *never* replace a grounded answer.
  2. Between two grounded answers, the candidate with the higher Critic score wins.
  3. Completeness acts as a final tie-breaker.

### 5. Structured Execution Trace
Every run produces an audit trail recording each attempt:
```json
{
  "attempt": 1,
  "retrieval_query": "What is semantic retrieval?",
  "chunks_retrieved": 2,
  "generated_answer": "...",
  "critic_evaluation": {
    "relevant": true,
    "grounded": true,
    "complete": true,
    "score": 1.0,
    "decision": "accept",
    "feedback": "..."
  },
  "decision": "ACCEPT",
  "refined_query": null
}
```

---

## Milestone 8: Evaluation & Benchmarking

`evaluator.py` benchmarks **Traditional (Single-Pass) RAG** against **Agentic RAG** on the same set of answerable and out-of-domain queries (`DEFAULT_BENCHMARK_CASES`).

### Measured Metrics
- **Retrieval Hit Rate**: Fraction of answerable queries that retrieved the expected source document.
- **Mean Reciprocal Rank (MRR)** & **Precision@K**: Measures ranking quality using the retrieval evaluation utilities in `retriever.py`.
- **Grounded Rate**: Percentage of responses verified by the Critic as strictly supported by retrieved context.
- **Acceptance Rate (Answerable)**: How often answerable queries achieve an `ACCEPT` decision.
- **Abstention Accuracy (Out-of-Domain)**: How often unanswerable / out-of-vocabulary queries correctly trigger `ABSTAIN` without hallucination.
- **Average Critic Score, Attempts & Latency**: Tracks quality gains vs. retry cost (`avg_attempts` and `avg_latency_ms`).

---

## Project Structure

- `documents/` — Raw text documents forming the knowledge base.
- `vector_utils.py` — Tokenization, vocabulary construction, term-frequency vectorization, and cosine similarity.
- `retriever.py` — In-memory `VectorRetriever` with Top-$K$ search, score thresholding, Precision@K, and Reciprocal Rank metrics.
- `context_builder.py` — Context formatting with source document and chunk ID provenance tags.
- `generator.py` — Grounded answer generation using the official `google-genai` SDK and `gemini-3.5-flash-lite`.
- `critic.py` — LLM-based Critic component evaluating answers for relevance, groundedness, and completeness.
- `agent/`
  - `__init__.py` — Package interface.
  - `decision_maker.py` — Rule-based interpreter for Critic evaluations.
  - `query_refiner.py` — Autonomous search query reformulator.
  - `agent_loop.py` — Multi-attempt orchestration loop with best-candidate tracking and execution tracing.
- `evaluator.py` — End-to-end benchmark runner comparing Traditional vs. Agentic RAG across retrieval, groundedness, acceptance, abstention, and latency metrics.
- `main.py` — End-to-end executable pipeline integrating ingestion, retrieval benchmarks, single-pass RAG, agentic loop, and Milestone 8 comparison.
- `test_context_builder.py` — Unit tests for context formatting and edge cases.
- `test_generator.py` — Mock unit tests for answer generation without API calls.
- `test_critic.py` — Mock unit tests for the Critic component.
- `test_agent.py` — Comprehensive mock unit tests for the Agentic loop, decision maker, and query refiner.
- `test_evaluator.py` — Mock unit tests for the Milestone 8 evaluation and benchmark comparison module.

---

## Setup & Running

### 1. Configure the API Key
Copy `.env.example` to `.env` and add your Google AI Studio API key:
```ini
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```
*(Your `.env` file is excluded in `.gitignore` and is never committed to GitHub).*

### 2. Run the Full Pipeline
```powershell
python main.py
```

### 3. Run All Unit Tests
Run the entire 36-test suite (all tests use mocks; zero API quota consumed):
```powershell
python test_context_builder.py; python test_generator.py; python test_critic.py; python test_agent.py; python test_evaluator.py
```
