"""
benchmark_dataset.py
--------------------
Human-reviewed 40-question benchmark dataset for Milestone 8 evaluation.
Covers 6 query categories across the 5-document knowledge base:
- straightforward (8)
- paraphrased (7)
- multi_chunk (7)
- multi_hop (6)
- ambiguous (5)
- unanswerable (7: 3 out-of-domain + 4 domain-adjacent traps)

All expected_chunks IDs match the exact sliding-window chunking output
(CHUNK_SIZE=150, CHUNK_OVERLAP=30) from main.py.
"""

BENCHMARK_DATASET = [
    # =========================================================================
    # 1. STRAIGHTFORWARD (8 cases)
    # =========================================================================
    {
        "id": "sf_01",
        "category": "straightforward",
        "query": "What algorithms does keyword retrieval use to match exact words?",
        "expected_sources": ["semantic_and_keyword_retrieval.txt"],
        "expected_chunks": ["semantic_and_keyword_retrieval.txt_chunk_1"],
        "answerable": True,
        "reference_answer": "Keyword retrieval matches exact words or terms between the query and stored text using algorithms such as BM25 or TF-IDF.",
        "key_facts": ["exact words", "BM25", "TF-IDF"],
    },
    {
        "id": "sf_02",
        "category": "straightforward",
        "query": "What are text embeddings in mathematical space?",
        "expected_sources": ["embeddings_and_vector_similarity.txt"],
        "expected_chunks": ["embeddings_and_vector_similarity.txt_chunk_1"],
        "answerable": True,
        "reference_answer": "Text embeddings are numerical representations of text transformed into dense vectors in a continuous mathematical space.",
        "key_facts": ["numerical representations", "dense vectors", "continuous mathematical space"],
    },
    {
        "id": "sf_03",
        "category": "straightforward",
        "query": "What does Mean Reciprocal Rank (MRR) evaluate?",
        "expected_sources": ["retrieval_evaluation_metrics.txt"],
        "expected_chunks": [
            "retrieval_evaluation_metrics.txt_chunk_3",
            "retrieval_evaluation_metrics.txt_chunk_4",
        ],
        "answerable": True,
        "reference_answer": "Mean Reciprocal Rank (MRR) evaluates how early the first relevant result appears.",
        "key_facts": ["how early", "first relevant result"],
    },
    {
        "id": "sf_04",
        "category": "straightforward",
        "query": "What does Precision@K measure in retrieval evaluation?",
        "expected_sources": ["retrieval_evaluation_metrics.txt"],
        "expected_chunks": [
            "retrieval_evaluation_metrics.txt_chunk_1",
            "retrieval_evaluation_metrics.txt_chunk_2",
        ],
        "answerable": True,
        "reference_answer": "Precision@K measures the proportion of retrieved documents in the top K results that are relevant.",
        "key_facts": ["proportion", "retrieved documents", "top K", "relevant"],
    },
    {
        "id": "sf_05",
        "category": "straightforward",
        "query": "What does TF-IDF do with common words across the corpus?",
        "expected_sources": ["advanced_retrieval_techniques.txt"],
        "expected_chunks": ["advanced_retrieval_techniques.txt_chunk_1"],
        "answerable": True,
        "reference_answer": "TF-IDF weights words by document frequency while downweighting common words across the corpus.",
        "key_facts": ["weights words", "downweighting", "common words"],
    },
    {
        "id": "sf_06",
        "category": "straightforward",
        "query": "What does hybrid search combine and how are ranked lists often merged?",
        "expected_sources": ["advanced_retrieval_techniques.txt"],
        "expected_chunks": [
            "advanced_retrieval_techniques.txt_chunk_3",
            "advanced_retrieval_techniques.txt_chunk_4",
        ],
        "answerable": True,
        "reference_answer": "Hybrid search combines sparse keyword retrieval such as BM25 with dense semantic vector retrieval, often merging ranked lists using Reciprocal Rank Fusion (RRF).",
        "key_facts": ["sparse", "dense", "Reciprocal Rank Fusion"],
    },
    {
        "id": "sf_07",
        "category": "straightforward",
        "query": "What do vector databases store to support fast similarity search?",
        "expected_sources": ["vector_databases_and_indexing.txt"],
        "expected_chunks": ["vector_databases_and_indexing.txt_chunk_1"],
        "answerable": True,
        "reference_answer": "Vector databases store dense embeddings alongside metadata to support fast similarity search across millions of chunks.",
        "key_facts": ["dense embeddings", "metadata", "fast similarity search"],
    },
    {
        "id": "sf_08",
        "category": "straightforward",
        "query": "How does IVF indexing reduce search scope?",
        "expected_sources": ["vector_databases_and_indexing.txt"],
        "expected_chunks": [
            "vector_databases_and_indexing.txt_chunk_5",
            "vector_databases_and_indexing.txt_chunk_6",
        ],
        "answerable": True,
        "reference_answer": "IVF partitions vectors into clusters to reduce search scope.",
        "key_facts": ["partitions vectors", "clusters", "search scope"],
    },

    # =========================================================================
    # 2. PARAPHRASED (7 cases)
    # =========================================================================
    {
        "id": "para_01",
        "category": "paraphrased",
        "query": "Why might lexical word-matching fail when synonyms are phrased differently?",
        "expected_sources": ["semantic_and_keyword_retrieval.txt"],
        "expected_chunks": ["semantic_and_keyword_retrieval.txt_chunk_2"],
        "answerable": True,
        "reference_answer": "Exact keyword matching can miss relevant documents if different words with the same meaning are used.",
        "key_facts": ["miss relevant documents", "different words", "same meaning"],
    },
    {
        "id": "para_02",
        "category": "paraphrased",
        "query": "How do neural search systems locate relevant passages without shared vocabulary?",
        "expected_sources": ["semantic_and_keyword_retrieval.txt"],
        "expected_chunks": [
            "semantic_and_keyword_retrieval.txt_chunk_3",
            "semantic_and_keyword_retrieval.txt_chunk_4",
        ],
        "answerable": True,
        "reference_answer": "Semantic retrieval uses machine learning models to capture underlying context and meaning, enabling it to find relevant information even when exact keywords do not match.",
        "key_facts": ["machine learning", "context and meaning", "exact keywords do not match"],
    },
    {
        "id": "para_03",
        "category": "paraphrased",
        "query": "How is conceptual closeness represented geometrically for text?",
        "expected_sources": ["embeddings_and_vector_similarity.txt"],
        "expected_chunks": [
            "embeddings_and_vector_similarity.txt_chunk_1",
            "embeddings_and_vector_similarity.txt_chunk_2",
        ],
        "answerable": True,
        "reference_answer": "Models convert text into dense vectors in continuous space and map semantic similarity into geometric distance.",
        "key_facts": ["dense vectors", "semantic similarity", "geometric distance"],
    },
    {
        "id": "para_04",
        "category": "paraphrased",
        "query": "What percentage of all true answers appear within the returned top-K list?",
        "expected_sources": ["retrieval_evaluation_metrics.txt"],
        "expected_chunks": ["retrieval_evaluation_metrics.txt_chunk_3"],
        "answerable": True,
        "reference_answer": "Recall@K measures the fraction of all relevant documents successfully retrieved in the top K results.",
        "key_facts": ["Recall@K", "fraction", "all relevant documents"],
    },
    {
        "id": "para_05",
        "category": "paraphrased",
        "query": "Why do repeated occurrences of a term stop increasing scores linearly in BM25?",
        "expected_sources": ["advanced_retrieval_techniques.txt"],
        "expected_chunks": ["advanced_retrieval_techniques.txt_chunk_2"],
        "answerable": True,
        "reference_answer": "BM25 adds term-frequency saturation and document length normalization so repeated terms have diminishing returns.",
        "key_facts": ["term-frequency saturation", "length normalization", "diminishing returns"],
    },
    {
        "id": "para_06",
        "category": "paraphrased",
        "query": "Why are approximate nearest neighbor graphs preferred over checking every vector?",
        "expected_sources": ["vector_databases_and_indexing.txt"],
        "expected_chunks": [
            "vector_databases_and_indexing.txt_chunk_3",
            "vector_databases_and_indexing.txt_chunk_4",
        ],
        "answerable": True,
        "reference_answer": "Exact brute-force search slows down at large scale, so vector indexing uses Approximate Nearest Neighbor (ANN) algorithms for fast search.",
        "key_facts": ["brute-force", "slows down", "Approximate Nearest Neighbor"],
    },
    {
        "id": "para_07",
        "category": "paraphrased",
        "query": "How does a two-stage cross-encoder refine initial candidate rankings?",
        "expected_sources": ["advanced_retrieval_techniques.txt"],
        "expected_chunks": [
            "advanced_retrieval_techniques.txt_chunk_4",
            "advanced_retrieval_techniques.txt_chunk_5",
        ],
        "answerable": True,
        "reference_answer": "Reranking uses a fast retriever to fetch top candidates and a slower cross-encoder to jointly score each query-document pair and boost top-rank precision.",
        "key_facts": ["fast retriever", "cross-encoder", "query-document pair", "precision"],
    },

    # =========================================================================
    # 3. MULTI-CHUNK (7 cases)
    # =========================================================================
    {
        "id": "mc_01",
        "category": "multi_chunk",
        "query": "Contrast keyword retrieval and semantic retrieval in how they find documents.",
        "expected_sources": ["semantic_and_keyword_retrieval.txt"],
        "expected_chunks": [
            "semantic_and_keyword_retrieval.txt_chunk_1",
            "semantic_and_keyword_retrieval.txt_chunk_2",
            "semantic_and_keyword_retrieval.txt_chunk_3",
        ],
        "answerable": True,
        "reference_answer": "Keyword retrieval matches exact terms using algorithms like BM25 or TF-IDF and can miss synonyms, whereas semantic retrieval uses machine learning models to capture context and meaning even when exact keywords do not match.",
        "key_facts": ["BM25", "TF-IDF", "machine learning", "meaning"],
    },
    {
        "id": "mc_02",
        "category": "multi_chunk",
        "query": "Explain the difference between Precision@K and Recall@K.",
        "expected_sources": ["retrieval_evaluation_metrics.txt"],
        "expected_chunks": [
            "retrieval_evaluation_metrics.txt_chunk_2",
            "retrieval_evaluation_metrics.txt_chunk_3",
        ],
        "answerable": True,
        "reference_answer": "Precision@K measures the proportion of retrieved documents in the top K results that are relevant, whereas Recall@K measures the fraction of all relevant documents successfully retrieved in the top K results.",
        "key_facts": ["Precision@K", "proportion", "Recall@K", "fraction of all relevant"],
    },
    {
        "id": "mc_03",
        "category": "multi_chunk",
        "query": "How does BM25 improve upon TF-IDF?",
        "expected_sources": ["advanced_retrieval_techniques.txt"],
        "expected_chunks": [
            "advanced_retrieval_techniques.txt_chunk_1",
            "advanced_retrieval_techniques.txt_chunk_2",
        ],
        "answerable": True,
        "reference_answer": "While TF-IDF weights words by frequency and downweights common corpus words, BM25 improves upon it with term-frequency saturation and document length normalization so repeated terms have diminishing returns.",
        "key_facts": ["TF-IDF", "saturation", "document length normalization", "diminishing returns"],
    },
    {
        "id": "mc_04",
        "category": "multi_chunk",
        "query": "Compare how Cosine Similarity, Dot Product, and Euclidean Distance behave in vector databases.",
        "expected_sources": ["vector_databases_and_indexing.txt"],
        "expected_chunks": [
            "vector_databases_and_indexing.txt_chunk_2",
            "vector_databases_and_indexing.txt_chunk_3",
        ],
        "answerable": True,
        "reference_answer": "Cosine Similarity compares angular direction, Dot Product is used when vector magnitude matters, and Euclidean Distance measures straight-line spatial separation.",
        "key_facts": ["angular direction", "magnitude", "straight-line"],
    },
    {
        "id": "mc_05",
        "category": "multi_chunk",
        "query": "Compare HNSW and IVF as Approximate Nearest Neighbor indexing methods.",
        "expected_sources": ["vector_databases_and_indexing.txt"],
        "expected_chunks": [
            "vector_databases_and_indexing.txt_chunk_4",
            "vector_databases_and_indexing.txt_chunk_5",
            "vector_databases_and_indexing.txt_chunk_6",
        ],
        "answerable": True,
        "reference_answer": "HNSW builds multi-layer navigable graphs for rapid traversal, while IVF partitions vectors into clusters to reduce search scope.",
        "key_facts": ["HNSW", "navigable graphs", "IVF", "clusters"],
    },
    {
        "id": "mc_06",
        "category": "multi_chunk",
        "query": "What are text embeddings and which three vector similarity metrics compare them?",
        "expected_sources": ["embeddings_and_vector_similarity.txt"],
        "expected_chunks": [
            "embeddings_and_vector_similarity.txt_chunk_1",
            "embeddings_and_vector_similarity.txt_chunk_2",
            "embeddings_and_vector_similarity.txt_chunk_3",
        ],
        "answerable": True,
        "reference_answer": "Text embeddings are numerical representations transformed into dense vectors in continuous mathematical space, compared using Cosine Similarity, Dot Product, and Euclidean Distance.",
        "key_facts": ["dense vectors", "Cosine Similarity", "Dot Product", "Euclidean Distance"],
    },
    {
        "id": "mc_07",
        "category": "multi_chunk",
        "query": "How do hybrid search and reranking work together to improve retrieval?",
        "expected_sources": ["advanced_retrieval_techniques.txt"],
        "expected_chunks": [
            "advanced_retrieval_techniques.txt_chunk_3",
            "advanced_retrieval_techniques.txt_chunk_4",
            "advanced_retrieval_techniques.txt_chunk_5",
        ],
        "answerable": True,
        "reference_answer": "Hybrid search combines BM25 keyword retrieval with dense semantic retrieval using RRF, and reranking applies a cross-encoder in a second stage to jointly score top candidates for higher top-rank precision.",
        "key_facts": ["hybrid search", "RRF", "cross-encoder", "precision"],
    },

    # =========================================================================
    # 4. MULTI-HOP (6 cases across multiple documents)
    # =========================================================================
    {
        "id": "mh_01",
        "category": "multi_hop",
        "query": "How do hybrid search and reranking address the limitation of keyword retrieval while boosting Precision@K?",
        "expected_sources": [
            "semantic_and_keyword_retrieval.txt",
            "advanced_retrieval_techniques.txt",
            "retrieval_evaluation_metrics.txt",
        ],
        "expected_chunks": [
            "semantic_and_keyword_retrieval.txt_chunk_2",
            "advanced_retrieval_techniques.txt_chunk_3",
            "advanced_retrieval_techniques.txt_chunk_5",
            "retrieval_evaluation_metrics.txt_chunk_2",
        ],
        "answerable": True,
        "reference_answer": "Keyword retrieval can miss relevant documents when synonyms are used, so hybrid search pairs BM25 with dense semantic retrieval, and reranking uses a cross-encoder to boost top-rank precision (Precision@K, the proportion of relevant top-K results).",
        "key_facts": ["miss relevant documents", "hybrid search", "cross-encoder", "top-rank precision"],
    },
    {
        "id": "mh_02",
        "category": "multi_hop",
        "query": "How are text embeddings stored at scale and which geometric metrics compare them?",
        "expected_sources": [
            "embeddings_and_vector_similarity.txt",
            "vector_databases_and_indexing.txt",
        ],
        "expected_chunks": [
            "embeddings_and_vector_similarity.txt_chunk_1",
            "embeddings_and_vector_similarity.txt_chunk_2",
            "vector_databases_and_indexing.txt_chunk_1",
            "vector_databases_and_indexing.txt_chunk_2",
        ],
        "answerable": True,
        "reference_answer": "Dense vector embeddings are stored alongside metadata in vector databases with ANN indexes and compared using Cosine Similarity, Dot Product, and Euclidean Distance.",
        "key_facts": ["vector databases", "metadata", "Cosine Similarity", "Dot Product", "Euclidean Distance"],
    },
    {
        "id": "mh_03",
        "category": "multi_hop",
        "query": "How does BM25 fix repeated-term issues in keyword retrieval compared to TF-IDF?",
        "expected_sources": [
            "semantic_and_keyword_retrieval.txt",
            "advanced_retrieval_techniques.txt",
        ],
        "expected_chunks": [
            "semantic_and_keyword_retrieval.txt_chunk_1",
            "advanced_retrieval_techniques.txt_chunk_1",
            "advanced_retrieval_techniques.txt_chunk_2",
        ],
        "answerable": True,
        "reference_answer": "Keyword retrieval uses BM25 or TF-IDF to match exact words, and BM25 improves over TF-IDF by adding term-frequency saturation and document length normalization for diminishing returns on repeated terms.",
        "key_facts": ["exact words", "saturation", "length normalization", "diminishing returns"],
    },
    {
        "id": "mh_04",
        "category": "multi_hop",
        "query": "Why do vector databases rely on ANN indexes instead of brute-force comparison of dense embeddings?",
        "expected_sources": [
            "embeddings_and_vector_similarity.txt",
            "vector_databases_and_indexing.txt",
        ],
        "expected_chunks": [
            "embeddings_and_vector_similarity.txt_chunk_1",
            "vector_databases_and_indexing.txt_chunk_1",
            "vector_databases_and_indexing.txt_chunk_3",
            "vector_databases_and_indexing.txt_chunk_4",
        ],
        "answerable": True,
        "reference_answer": "Vector databases store dense embeddings across millions of chunks, and because exact brute-force similarity search slows down at large scale, they use Approximate Nearest Neighbor (ANN) indexes like HNSW and IVF.",
        "key_facts": ["millions of chunks", "brute-force", "slows down", "ANN"],
    },
    {
        "id": "mh_05",
        "category": "multi_hop",
        "query": "If a reranker improves top-rank precision, which evaluation metrics reflect better top-ranked relevant results?",
        "expected_sources": [
            "advanced_retrieval_techniques.txt",
            "retrieval_evaluation_metrics.txt",
        ],
        "expected_chunks": [
            "advanced_retrieval_techniques.txt_chunk_5",
            "retrieval_evaluation_metrics.txt_chunk_2",
            "retrieval_evaluation_metrics.txt_chunk_4",
        ],
        "answerable": True,
        "reference_answer": "Precision@K measures the proportion of relevant documents in the top K results, while Mean Reciprocal Rank (MRR) evaluates how early the first relevant result appears.",
        "key_facts": ["Precision@K", "Mean Reciprocal Rank", "how early"],
    },
    {
        "id": "mh_06",
        "category": "multi_hop",
        "query": "How do semantic retrieval and Cosine Similarity relate when matching queries without exact words?",
        "expected_sources": [
            "semantic_and_keyword_retrieval.txt",
            "embeddings_and_vector_similarity.txt",
            "vector_databases_and_indexing.txt",
        ],
        "expected_chunks": [
            "semantic_and_keyword_retrieval.txt_chunk_3",
            "semantic_and_keyword_retrieval.txt_chunk_4",
            "embeddings_and_vector_similarity.txt_chunk_2",
            "vector_databases_and_indexing.txt_chunk_2",
        ],
        "answerable": True,
        "reference_answer": "Semantic retrieval maps context and meaning into geometric distance via embeddings, and Cosine Similarity measures their angular direction in vector space even when exact keywords do not match.",
        "key_facts": ["meaning", "geometric distance", "Cosine Similarity", "angular direction"],
    },

    # =========================================================================
    # 5. AMBIGUOUS (5 cases)
    # =========================================================================
    {
        "id": "amb_01",
        "category": "ambiguous",
        "query": "How is similarity measured?",
        "expected_sources": [
            "embeddings_and_vector_similarity.txt",
            "vector_databases_and_indexing.txt",
        ],
        "expected_chunks": [
            "embeddings_and_vector_similarity.txt_chunk_2",
            "embeddings_and_vector_similarity.txt_chunk_3",
            "vector_databases_and_indexing.txt_chunk_2",
            "vector_databases_and_indexing.txt_chunk_3",
        ],
        "answerable": True,
        "reference_answer": "Vector similarity is measured using Cosine Similarity (angular direction), Dot Product (when magnitude matters), and Euclidean Distance (straight-line spatial separation).",
        "key_facts": ["Cosine Similarity", "Dot Product", "Euclidean Distance"],
    },
    {
        "id": "amb_02",
        "category": "ambiguous",
        "query": "How can search precision be improved?",
        "expected_sources": ["advanced_retrieval_techniques.txt"],
        "expected_chunks": [
            "advanced_retrieval_techniques.txt_chunk_3",
            "advanced_retrieval_techniques.txt_chunk_4",
            "advanced_retrieval_techniques.txt_chunk_5",
        ],
        "answerable": True,
        "reference_answer": "Search precision can be improved by combining keyword and semantic search via hybrid search (e.g., RRF) and applying two-stage reranking with a cross-encoder.",
        "key_facts": ["Hybrid search", "Reranking", "cross-encoder"],
    },
    {
        "id": "amb_03",
        "category": "ambiguous",
        "query": "What metrics are used to evaluate retrieval?",
        "expected_sources": ["retrieval_evaluation_metrics.txt"],
        "expected_chunks": [
            "retrieval_evaluation_metrics.txt_chunk_1",
            "retrieval_evaluation_metrics.txt_chunk_2",
            "retrieval_evaluation_metrics.txt_chunk_3",
            "retrieval_evaluation_metrics.txt_chunk_4",
        ],
        "answerable": True,
        "reference_answer": "Retrieval evaluation uses Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).",
        "key_facts": ["Precision@K", "Recall@K", "Mean Reciprocal Rank"],
    },
    {
        "id": "amb_04",
        "category": "ambiguous",
        "query": "What indexing techniques are used for fast search?",
        "expected_sources": ["vector_databases_and_indexing.txt"],
        "expected_chunks": [
            "vector_databases_and_indexing.txt_chunk_4",
            "vector_databases_and_indexing.txt_chunk_5",
            "vector_databases_and_indexing.txt_chunk_6",
        ],
        "answerable": True,
        "reference_answer": "Vector indexing uses Approximate Nearest Neighbor (ANN) algorithms such as HNSW (multi-layer navigable graphs) and IVF (cluster partitioning).",
        "key_facts": ["Approximate Nearest Neighbor", "HNSW", "IVF"],
    },
    {
        "id": "amb_05",
        "category": "ambiguous",
        "query": "What are the main types of retrieval?",
        "expected_sources": ["semantic_and_keyword_retrieval.txt"],
        "expected_chunks": [
            "semantic_and_keyword_retrieval.txt_chunk_1",
            "semantic_and_keyword_retrieval.txt_chunk_2",
            "semantic_and_keyword_retrieval.txt_chunk_3",
        ],
        "answerable": True,
        "reference_answer": "The main approaches described are keyword retrieval (exact word matching like BM25/TF-IDF) and semantic retrieval (machine learning models capturing context and meaning).",
        "key_facts": ["Keyword retrieval", "Semantic retrieval"],
    },

    # =========================================================================
    # 6. UNANSWERABLE — Out-of-Domain & Domain-Adjacent Traps (7 cases)
    # =========================================================================
    {
        "id": "ood_01",
        "category": "unanswerable",
        "query": "xylophone quantum dinosaur pterodactyl",
        "expected_sources": [],
        "expected_chunks": [],
        "answerable": False,
        "reference_answer": "Insufficient context to answer; completely out of domain.",
        "key_facts": [],
    },
    {
        "id": "ood_02",
        "category": "unanswerable",
        "query": "How do chloroplasts perform photosynthesis during cellular respiration?",
        "expected_sources": [],
        "expected_chunks": [],
        "answerable": False,
        "reference_answer": "Insufficient context to answer; unrelated biology topic.",
        "key_facts": [],
    },
    {
        "id": "ood_03",
        "category": "unanswerable",
        "query": "Which medieval treaty ended the Hundred Years War?",
        "expected_sources": [],
        "expected_chunks": [],
        "answerable": False,
        "reference_answer": "Insufficient context to answer; unrelated history topic.",
        "key_facts": [],
    },
    {
        # Domain-adjacent trap: mentions BM25 & parameters, which are NOT in the docs
        "id": "trap_01",
        "category": "unanswerable",
        "query": "What are the exact k1 and b hyperparameter values used in the BM25 equation?",
        "expected_sources": [],
        "expected_chunks": [],
        "answerable": False,
        "reference_answer": "The provided context mentions BM25 saturation and length normalization but does not state specific k1 and b values or the equation.",
        "key_facts": [],
    },
    {
        # Domain-adjacent trap: mentions HNSW, which IS in docs, but asks for missing config params
        "id": "trap_02",
        "category": "unanswerable",
        "query": "What is the recommended M and efConstruction parameter setting for HNSW indexes?",
        "expected_sources": [],
        "expected_chunks": [],
        "answerable": False,
        "reference_answer": "The provided context describes HNSW as building multi-layer navigable graphs but does not mention M or efConstruction parameters.",
        "key_facts": [],
    },
    {
        # Domain-adjacent trap: mentions RRF, asks for missing constant k=60 formula
        "id": "trap_03",
        "category": "unanswerable",
        "query": "What smoothing constant k does Reciprocal Rank Fusion use in its mathematical formula?",
        "expected_sources": [],
        "expected_chunks": [],
        "answerable": False,
        "reference_answer": "The context mentions merging ranked lists with RRF but does not give its formula or smoothing constant.",
        "key_facts": [],
    },
    {
        # Domain-adjacent trap: mentions embeddings & metrics, asks about NDCG/BLEU not in corpus
        "id": "trap_04",
        "category": "unanswerable",
        "query": "How does NDCG@10 differ from BLEU score when evaluating vector databases?",
        "expected_sources": [],
        "expected_chunks": [],
        "answerable": False,
        "reference_answer": "The context covers Precision@K, Recall@K, and MRR, and does not mention NDCG@10 or BLEU score.",
        "key_facts": [],
    },
]


def get_dataset_summary(cases: list[dict] = BENCHMARK_DATASET) -> dict:
    """Returns counts by category and answerability."""
    by_category: dict[str, int] = {}
    answerable_count = 0
    unanswerable_count = 0

    for case in cases:
        cat = case.get("category", "unknown")
        by_category[cat] = by_category.get(cat, 0) + 1
        if case.get("answerable", False):
            answerable_count += 1
        else:
            unanswerable_count += 1

    return {
        "total": len(cases),
        "answerable": answerable_count,
        "unanswerable": unanswerable_count,
        "by_category": by_category,
    }


def validate_dataset_against_corpus(
    cases: list[dict],
    valid_sources: set[str],
    valid_chunk_ids: set[str],
) -> list[str]:
    """
    Validates that every expected source and expected chunk ID in the benchmark
    dataset corresponds to an actual document/chunk generated by the ingestion pipeline.
    Returns a list of error strings (empty list means valid).
    """
    errors = []
    seen_ids = set()

    for case in cases:
        cid = case.get("id")
        if not cid:
            errors.append("Benchmark case missing 'id'.")
            continue
        if cid in seen_ids:
            errors.append(f"Duplicate case id: {cid}")
        seen_ids.add(cid)

        for src in case.get("expected_sources", []):
            if src not in valid_sources:
                errors.append(f"[{cid}] Unknown expected_source: '{src}'")

        for ch_id in case.get("expected_chunks", []):
            if ch_id not in valid_chunk_ids:
                errors.append(f"[{cid}] Unknown expected_chunk: '{ch_id}'")

        if case.get("answerable") and not case.get("expected_chunks"):
            errors.append(f"[{cid}] Answerable case must specify expected_chunks.")
        if case.get("answerable") and not case.get("key_facts"):
            errors.append(f"[{cid}] Answerable case must specify key_facts.")
        if not case.get("reference_answer"):
            errors.append(f"[{cid}] Case missing reference_answer.")

    return errors
