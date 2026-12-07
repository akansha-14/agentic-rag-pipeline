"""
test_evaluator.py
-----------------
Unit tests for evaluator.py (Milestone 8: Evaluation & Benchmarking).
Uses mocks to verify all metrics, side-by-side comparisons, and edge cases
without making real Gemini API calls or incurring quota costs.
"""

import unittest
from unittest.mock import MagicMock, patch
from evaluator import (
    evaluate_pipeline,
    compare_pipelines,
    format_comparison_report,
    run_traditional_rag,
    run_agentic_rag,
)
from generator import INSUFFICIENT_CONTEXT_RESPONSE


class TestEvaluator(unittest.TestCase):

    def setUp(self):
        self.mock_retriever = MagicMock()
        self.chunk_wrong = {
            "chunk_id": "other_doc.txt_chunk_1",
            "source_document": "other_doc.txt",
            "text": "Unrelated introductory text.",
            "score": 0.25,
        }
        self.chunk_right = {
            "chunk_id": "metrics.txt_chunk_1",
            "source_document": "metrics.txt",
            "text": "Precision@K measures relevant retrieved items.",
            "score": 0.85,
        }
        self.benchmark_cases = [
            {
                "id": "ans_1",
                "query": "What does Precision@K measure?",
                "expected_source": "metrics.txt",
                "answerable": True,
            },
            {
                "id": "ood_1",
                "query": "xylophone quantum pterodactyl",
                "expected_source": None,
                "answerable": False,
            },
        ]

    @patch("evaluator.evaluate_answer")
    @patch("evaluator.generate_answer")
    def test_run_traditional_rag_single_pass(self, mock_gen, mock_critic):
        """Verify Traditional RAG runs 1 attempt and returns standardized fields."""
        self.mock_retriever.retrieve.return_value = [self.chunk_right]
        mock_gen.return_value = "Precision@K measures relevant items [metrics.txt | Chunk ID: metrics.txt_chunk_1]."
        mock_critic.return_value = {
            "relevant": True,
            "grounded": True,
            "complete": True,
            "score": 0.92,
            "decision": "accept",
            "feedback": "Grounded and complete.",
        }

        result = run_traditional_rag(self.mock_retriever, "What does Precision@K measure?", top_k=2)

        self.assertEqual(result["decision"], "ACCEPT")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["refined_queries"], [])
        self.assertEqual(result["retrieved_sources"], ["metrics.txt"])
        self.assertGreaterEqual(result["latency_ms"], 0.0)

    @patch("evaluator.run_agent_loop")
    def test_run_agentic_rag_captures_refinements(self, mock_agent_loop):
        """Verify Agentic runner extracts attempts, refined queries, and best critic evaluation."""
        mock_agent_loop.return_value = {
            "question": "What does Precision@K measure?",
            "final_answer": "Precision@K measures relevant items.",
            "decision": "ACCEPT",
            "total_attempts": 2,
            "best_candidate": {
                "retrieved_chunks": [self.chunk_right],
                "critic_evaluation": {
                    "relevant": True,
                    "grounded": True,
                    "complete": True,
                    "score": 0.95,
                    "decision": "accept",
                    "feedback": "Great.",
                },
            },
            "execution_trace": [
                {
                    "attempt": 1,
                    "retrieval_query": "What does Precision@K measure?",
                    "retrieved_chunks": [self.chunk_wrong],
                    "critic_evaluation": {"score": 0.40, "grounded": True, "relevant": False},
                    "refined_query": "Precision@K relevant retrieved definition",
                },
                {
                    "attempt": 2,
                    "retrieval_query": "Precision@K relevant retrieved definition",
                    "retrieved_chunks": [self.chunk_right],
                    "critic_evaluation": {"score": 0.95, "grounded": True, "relevant": True},
                    "refined_query": None,
                },
            ],
        }

        result = run_agentic_rag(self.mock_retriever, "What does Precision@K measure?", top_k=2)

        self.assertEqual(result["decision"], "ACCEPT")
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["refined_queries"], ["Precision@K relevant retrieved definition"])
        self.assertEqual(result["retrieved_sources"], ["metrics.txt"])
        self.assertEqual(result["critic_evaluation"]["score"], 0.95)

    def test_compare_pipelines_shows_agentic_improvement(self):
        """Verify compare_pipelines accurately computes positive deltas when Agentic RAG recovers a missed query."""
        def fake_retrieve(query, top_k=2, score_threshold=0.0):
            if "refined" in query:
                return [self.chunk_right]
            if "xylophone" in query:
                return []
            return [self.chunk_wrong]

        self.mock_retriever.retrieve.side_effect = fake_retrieve

        with patch("evaluator.run_traditional_rag") as mock_trad, patch("evaluator.run_agentic_rag") as mock_agent:
            # Traditional misses the answerable case, abstains properly on OOD
            mock_trad.side_effect = [
                {
                    "query": self.benchmark_cases[0]["query"],
                    "answer": INSUFFICIENT_CONTEXT_RESPONSE,
                    "decision": "ABSTAIN",
                    "attempts": 1,
                    "refined_queries": [],
                    "retrieved_sources": ["other_doc.txt"],
                    "critic_evaluation": {"relevant": False, "grounded": True, "score": 0.30},
                    "latency_ms": 100.0,
                },
                {
                    "query": self.benchmark_cases[1]["query"],
                    "answer": INSUFFICIENT_CONTEXT_RESPONSE,
                    "decision": "ABSTAIN",
                    "attempts": 1,
                    "refined_queries": [],
                    "retrieved_sources": [],
                    "critic_evaluation": {"relevant": True, "grounded": True, "score": 1.00},
                    "latency_ms": 5.0,
                },
            ]

            # Agentic recovers the answerable case on attempt 2, abstains properly on OOD
            mock_agent.side_effect = [
                {
                    "query": self.benchmark_cases[0]["query"],
                    "answer": "Precision@K measures relevant retrieved items.",
                    "decision": "ACCEPT",
                    "attempts": 2,
                    "refined_queries": ["Precision@K definition"],
                    "retrieved_sources": ["metrics.txt"],
                    "critic_evaluation": {"relevant": True, "grounded": True, "score": 0.95},
                    "latency_ms": 250.0,
                },
                {
                    "query": self.benchmark_cases[1]["query"],
                    "answer": INSUFFICIENT_CONTEXT_RESPONSE,
                    "decision": "ABSTAIN",
                    "attempts": 1,
                    "refined_queries": [],
                    "retrieved_sources": [],
                    "critic_evaluation": {"relevant": True, "grounded": True, "score": 1.00},
                    "latency_ms": 6.0,
                },
            ]

            comparison = compare_pipelines(
                retriever=self.mock_retriever,
                benchmark_cases=self.benchmark_cases,
                top_k=2,
            )

        trad_metrics = comparison["traditional"]["metrics"]
        agent_metrics = comparison["agentic"]["metrics"]
        deltas = comparison["deltas"]

        self.assertEqual(trad_metrics["acceptance_rate"], 0.0)
        self.assertEqual(agent_metrics["acceptance_rate"], 1.0)
        self.assertEqual(deltas["acceptance_rate_delta"], 1.0)
        self.assertEqual(trad_metrics["abstention_accuracy"], 1.0)
        self.assertEqual(agent_metrics["abstention_accuracy"], 1.0)
        self.assertEqual(trad_metrics["retrieval_hit_rate"], 0.0)
        self.assertEqual(agent_metrics["retrieval_hit_rate"], 1.0)
        self.assertEqual(agent_metrics["mrr"], 1.0)
        self.assertEqual(agent_metrics["avg_attempts"], 1.5)

        report_text = format_comparison_report(comparison)
        self.assertIn("MILESTONE 8: TRADITIONAL RAG vs. AGENTIC RAG", report_text)
        self.assertIn("Acceptance Rate (Answerable)", report_text)
        self.assertIn("+100.0%", report_text)

    def test_evaluate_pipeline_empty_cases_safe(self):
        """Verify empty benchmark list returns zeroed metrics without ZeroDivisionError."""
        report = evaluate_pipeline(
            pipeline_name="Empty Test",
            runner_fn=run_traditional_rag,
            retriever=self.mock_retriever,
            benchmark_cases=[],
        )
        self.assertEqual(report["metrics"]["total_cases"], 0)
        self.assertEqual(report["metrics"]["acceptance_rate"], 0.0)
        self.assertEqual(report["metrics"]["grounded_rate"], 0.0)
        self.assertEqual(report["case_results"], [])

    def test_abstention_accuracy_penalizes_hallucinated_ood_accept(self):
        """Verify abstention accuracy drops to 0.0 if an unanswerable query is mistakenly accepted."""
        ood_only = [
            {
                "id": "ood_only",
                "query": "unanswerable query",
                "expected_source": None,
                "answerable": False,
            }
        ]

        def bad_runner(ret, q, top_k=2, client=None, model=None):
            return {
                "query": q,
                "answer": "Made up answer",
                "decision": "ACCEPT",
                "attempts": 1,
                "refined_queries": [],
                "retrieved_sources": [],
                "critic_evaluation": {"relevant": True, "grounded": False, "score": 0.2},
                "latency_ms": 10.0,
            }

        report = evaluate_pipeline("Faulty RAG", bad_runner, self.mock_retriever, ood_only)
        self.assertEqual(report["metrics"]["abstention_accuracy"], 0.0)
        self.assertEqual(report["metrics"]["grounded_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
