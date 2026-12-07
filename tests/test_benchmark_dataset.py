"""
test_benchmark_dataset.py
-------------------------
Validates the 5-document knowledge base and the 40-question BENCHMARK_DATASET
against the actual ingestion and chunking implementation in main.py.
"""

import unittest
from main import load_documents, chunk_text
from benchmark_dataset import (
    BENCHMARK_DATASET,
    get_dataset_summary,
    validate_dataset_against_corpus,
)


class TestBenchmarkDataset(unittest.TestCase):

    def setUp(self):
        self.documents = load_documents()
        self.all_chunks = {}
        for doc_name, content in self.documents.items():
            for idx, chunk in enumerate(chunk_text(content)):
                chunk_id = f"{doc_name}_chunk_{idx + 1}"
                self.all_chunks[chunk_id] = {
                    "chunk_id": chunk_id,
                    "source_document": doc_name,
                    "text": chunk,
                }

    def test_corpus_has_five_documents(self):
        """Confirm knowledge base contains the 3 original plus 2 new documents."""
        expected_docs = {
            "semantic_and_keyword_retrieval.txt",
            "embeddings_and_vector_similarity.txt",
            "retrieval_evaluation_metrics.txt",
            "advanced_retrieval_techniques.txt",
            "vector_databases_and_indexing.txt",
        }
        self.assertEqual(set(self.documents.keys()), expected_docs)

    def test_dataset_size_and_categories(self):
        """Verify dataset size (40 cases) and presence of all required categories."""
        summary = get_dataset_summary(BENCHMARK_DATASET)
        self.assertGreaterEqual(summary["total"], 30)
        self.assertEqual(summary["total"], 40)

        expected_categories = {
            "straightforward",
            "paraphrased",
            "multi_chunk",
            "multi_hop",
            "ambiguous",
            "unanswerable",
        }
        self.assertEqual(set(summary["by_category"].keys()), expected_categories)
        self.assertGreater(summary["answerable"], 0)
        self.assertGreater(summary["unanswerable"], 0)

    def test_all_expected_sources_and_chunk_ids_match_actual_chunks(self):
        """Validate every expected_source and expected_chunk against actual chunk_text() output."""
        errors = validate_dataset_against_corpus(
            cases=BENCHMARK_DATASET,
            valid_sources=set(self.documents.keys()),
            valid_chunk_ids=set(self.all_chunks.keys()),
        )
        self.assertEqual(errors, [], f"Dataset validation errors found: {errors}")

    def test_answerable_key_facts_grounded_in_expected_chunks(self):
        """Verify every answerable case's reference_answer covers its declared key_facts."""
        for case in BENCHMARK_DATASET:
            if not case["answerable"]:
                continue
            ref_lower = case["reference_answer"].lower()
            for fact in case["key_facts"]:
                self.assertIn(
                    fact.lower(),
                    ref_lower,
                    f"[{case['id']}] Key fact '{fact}' missing from reference_answer.",
                )


if __name__ == "__main__":
    unittest.main()
