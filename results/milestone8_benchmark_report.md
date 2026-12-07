# Milestone 8 Benchmark Report: Traditional RAG vs. Agentic RAG

- **Model**: `gemini-3.5-flash-lite` (via `google-genai`)
- **Corpus**: 5 knowledge documents (`22` chunks, `CHUNK_SIZE=150`, `CHUNK_OVERLAP=30`)
- **Dataset**: 40-question benchmark dataset (`33` answerable, `7` unanswerable) across 6 categories
- **Settings**: `top_k=2`, `max_attempts=3`, `score_threshold=0.0`, shared `RateLimitedClient` (`--rpm 13`, rate-limit wait excluded from execution latency)
- **API Errors**: `0` across all 80 pipeline executions

---

## 1. Overall Comparison

| Metric | Traditional RAG | Agentic RAG | Delta |
| :--- | :---: | :---: | :---: |
| **Doc Retrieval Hit Rate** | `84.8%` | `93.9%` | **`+9.1%`** |
| **Doc MRR** | `0.8030` | `0.8939` | **`+0.0909`** |
| **Chunk Hit Rate** | `78.8%` | `87.9%` | **`+9.1%`** |
| **Chunk Precision@K** | `0.5606` | `0.6061` | **`+0.0455`** |
| **Chunk MRR** | `0.7121` | `0.7879` | **`+0.0758`** |
| **Chunk Recall** | `51.8%` | `57.6%` | **`+5.8%`** |
| **Key-Fact Recall (Reference)** | `37.8%` | `53.5%` | **`+15.7%`** |
| **Acceptance Rate (Answerable)** | `42.4%` | `72.7%` | **`+30.3%`** |
| **Abstention Accuracy (Unanswerable)** | `100.0%` | `100.0%` | `+0.0%` |
| **Grounded Rate (Critic)** | `100.0%` | `100.0%` | `+0.0%` |
| **Average Critic Score (Separate)** | `0.36` | `0.66` | `+0.30` |
| **Average Attempts / Query** | `1.00` | `2.02` | `+1.02` |
| **Retry Rate** | `0.0%` | `62.5%` | `+62.5%` |
| **Refinement Recovery Rate** | N/A | `52.6%` | — |
| **Refinement Chunk Improvement** | N/A | `31.6%` | — |
| **Refinement Chunk MRR Delta** | N/A | `+0.1316` | — |
| **Avg Generator / Critic / Refiner Calls** | `0.97` / `0.35` / `0.00` | `1.95` / `0.62` / `1.02` | — |
| **Total LLM Calls** | `53` | `144` | `+91` (`2.72x`) |
| **Total Tokens (Prompt / Completion)** | `21,547` (`18,908` / `2,639`) | `56,968` (`50,960` / `6,008`) | `+35,421` (`2.64x`) |
| **Avg Tokens / Query** | `538.7` | `1,424.2` | `+885.5` |
| **Mean Latency (ms)** | `2,295.6` | `3,283.8` | `+988.1` |
| **P50 Latency (ms)** | `1,105.2` | `3,410.6` | `+2,305.4` |
| **P95 Latency (ms)** | `10,072.3` | `5,323.2` | `-4,749.2` |

---

## 2. Category-Wise Breakdown

| Category | $N$ | Traditional Acc / Abst | Agentic Acc / Abst | Traditional Fact Recall | Agentic Fact Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `straightforward` | 8 | `100.0%` | `100.0%` | `77.1%` | `77.1%` |
| `paraphrased` | 7 | `28.6%` | **`42.9%`** | `23.8%` | **`38.1%`** |
| `multi_chunk` | 7 | `42.9%` | **`85.7%`** | `46.4%` | **`66.7%`** |
| `multi_hop` | 6 | `0.0%` | **`50.0%`** | `6.7%` | **`30.6%`** |
| `ambiguous` | 5 | `20.0%` | **`80.0%`** | `20.0%` | **`46.7%`** |
| `unanswerable` | 7 | `100.0%` | `100.0%` | N/A | N/A |

---

## 3. Verified Execution Case Studies

### Case A — Paraphrased Query Recovery (`para_05`)
- **Query**: `"Why do repeated occurrences of a term stop increasing scores linearly in BM25?"`
- **Attempt 1**: Retrieved `embeddings_and_vector_similarity.txt_chunk_1` & `advanced_retrieval_techniques.txt_chunk_4` (missed `chunk_2`) $\rightarrow$ `RETRY`.
- **Refined Query**: `"BM25 term frequency saturation diminishing returns parameter k1 formula"`
- **Attempt 2**: Retrieved `advanced_retrieval_techniques.txt_chunk_2` & `advanced_retrieval_techniques.txt_chunk_3` $\rightarrow$ **`ACCEPT`**.

### Case B — Domain-Adjacent Trap Abstention (`trap_01`)
- **Query**: `"What are the exact k1 and b hyperparameter values used in the BM25 equation?"`
- **Attempt 1**: Stop-word overlap pulled `retrieval_evaluation_metrics.txt_chunk_2` & `chunk_3` $\rightarrow$ `RETRY`.
- **Attempt 2 & 3**: Refined query retrieved `advanced_retrieval_techniques.txt_chunk_3` & `semantic_and_keyword_retrieval.txt_chunk_2`. Although BM25 is mentioned in the corpus, the `k1`/`b` values are absent; the generator and critic refused to fabricate numbers from parametric memory and returned **`ABSTAIN`** (`100%` grounded).
