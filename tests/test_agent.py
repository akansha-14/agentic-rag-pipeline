"""
test_agent.py
-------------
Comprehensive unit test suite for Milestone 7: Agentic Retrieval Loop.
Mocks all external Gemini API calls and verifies:
1. Answer accepted on first attempt.
2. First answer rejected and second answer accepted.
3. All attempts fail and system abstains.
4. Maximum retry limit is respected (exactly 3 attempts).
5. Query refinement works correctly.
6. Invalid query refinement response (fallback to original query).
7. Better previous answer is preserved (best answer tracking).
8. Empty retrieval results handled cleanly.
9. Critic API errors handled gracefully.
10. Generator API errors handled gracefully.
"""

import json
import unittest
from unittest.mock import MagicMock, patch
from agent.decision_maker import decide_next_action, Decision
from agent.query_refiner import refine_query
from agent.agent_loop import run_agent_loop, _is_better_candidate
from generator import INSUFFICIENT_CONTEXT_RESPONSE


class TestAgenticRetrievalLoop(unittest.TestCase):

    def setUp(self):
        # Create a mock retriever that returns mock chunks
        self.mock_retriever = MagicMock()
        self.mock_chunk_1 = {
            "chunk_id": "doc1_chunk_1",
            "source_document": "doc1.txt",
            "text": "Vector similarity measures geometric closeness in continuous space.",
            "score": 0.85,
        }
        self.mock_chunk_2 = {
            "chunk_id": "doc2_chunk_1",
            "source_document": "doc2.txt",
            "text": "Cosine similarity computes the dot product divided by norms.",
            "score": 0.90,
        }

    # 1. Answer accepted on first attempt
    @patch("agent.agent_loop.evaluate_answer")
    @patch("agent.agent_loop.generate_answer")
    def test_answer_accepted_on_first_attempt(self, mock_generate, mock_critic):
        self.mock_retriever.retrieve.return_value = [self.mock_chunk_1]
        mock_generate.return_value = "Vector similarity measures geometric closeness [doc1.txt | Chunk ID: doc1_chunk_1]."
        mock_critic.return_value = {
            "relevant": True,
            "grounded": True,
            "complete": True,
            "score": 0.95,
            "decision": "accept",
            "feedback": "Perfect answer fully supported by context.",
        }

        result = run_agent_loop(self.mock_retriever, "What is vector similarity?", top_k=1)

        self.assertEqual(result["decision"], "ACCEPT")
        self.assertEqual(result["total_attempts"], 1)
        self.assertEqual(len(result["execution_trace"]), 1)
        self.assertIn("Vector similarity", result["final_answer"])
        self.assertEqual(mock_generate.call_count, 1)
        self.assertEqual(mock_critic.call_count, 1)

    # 2. First answer rejected and second answer accepted
    @patch("agent.agent_loop.refine_query")
    @patch("agent.agent_loop.evaluate_answer")
    @patch("agent.agent_loop.generate_answer")
    def test_first_answer_rejected_second_accepted(self, mock_generate, mock_critic, mock_refine):
        self.mock_retriever.retrieve.side_effect = [
            [self.mock_chunk_1],  # Attempt 1 chunks
            [self.mock_chunk_2],  # Attempt 2 chunks
        ]
        mock_generate.side_effect = [
            "Attempt 1 answer containing hallucinations.",
            "Attempt 2 answer fully grounded [doc2.txt | Chunk ID: doc2_chunk_1].",
        ]
        mock_critic.side_effect = [
            {
                "relevant": True,
                "grounded": False,
                "complete": True,
                "score": 0.40,
                "decision": "retry",
                "feedback": "Contains hallucinations.",
            },
            {
                "relevant": True,
                "grounded": True,
                "complete": True,
                "score": 0.95,
                "decision": "accept",
                "feedback": "Fully grounded and accurate.",
            },
        ]
        mock_refine.return_value = "cosine similarity formula dot product"

        result = run_agent_loop(self.mock_retriever, "Explain cosine similarity", top_k=1)

        self.assertEqual(result["decision"], "ACCEPT")
        self.assertEqual(result["total_attempts"], 2)
        self.assertEqual(len(result["execution_trace"]), 2)
        self.assertEqual(result["execution_trace"][0]["refined_query"], "cosine similarity formula dot product")
        self.assertIn("Attempt 2 answer", result["final_answer"])
        mock_refine.assert_called_once()

    # 3. All attempts fail and system abstains
    @patch("agent.agent_loop.refine_query")
    @patch("agent.agent_loop.evaluate_answer")
    @patch("agent.agent_loop.generate_answer")
    def test_all_attempts_fail_and_system_abstains(self, mock_generate, mock_critic, mock_refine):
        self.mock_retriever.retrieve.return_value = [self.mock_chunk_1]
        mock_generate.return_value = "Ungrounded response."
        mock_critic.return_value = {
            "relevant": True,
            "grounded": False,
            "complete": False,
            "score": 0.30,
            "decision": "retry",
            "feedback": "Not grounded.",
        }
        mock_refine.return_value = "refined query attempt"

        result = run_agent_loop(self.mock_retriever, "Unanswerable query", max_attempts=3)

        self.assertEqual(result["decision"], "ABSTAIN")
        self.assertEqual(result["total_attempts"], 3)
        self.assertEqual(result["final_answer"], INSUFFICIENT_CONTEXT_RESPONSE)

    # 4. Maximum retry limit is respected
    @patch("agent.agent_loop.refine_query")
    @patch("agent.agent_loop.evaluate_answer")
    @patch("agent.agent_loop.generate_answer")
    def test_max_retry_limit_strictly_respected(self, mock_generate, mock_critic, mock_refine):
        self.mock_retriever.retrieve.return_value = [self.mock_chunk_1]
        mock_generate.return_value = "Bad answer."
        mock_critic.return_value = {
            "relevant": False,
            "grounded": False,
            "complete": False,
            "score": 0.10,
            "decision": "retry",
            "feedback": "Irrelevant.",
        }
        mock_refine.return_value = "retry search"

        # Test with max_attempts = 2
        result = run_agent_loop(self.mock_retriever, "Question", max_attempts=2)
        self.assertEqual(result["total_attempts"], 2)
        self.assertEqual(mock_generate.call_count, 2)
        self.assertEqual(mock_refine.call_count, 1)  # Only 1 refinement needed between 2 attempts

    # 5. Query refinement works correctly
    def test_query_refinement_logic(self):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "BM25 keyword retrieval algorithm ranking"
        mock_client.models.generate_content.return_value = mock_response

        refined = refine_query(
            original_query="What is keyword search?",
            previous_query="keyword search",
            retrieved_context="Some context...",
            generated_answer="Some answer...",
            critic_feedback="Missing mention of BM25 algorithm.",
            client=mock_client,
        )

        self.assertEqual(refined, "BM25 keyword retrieval algorithm ranking")
        mock_client.models.generate_content.assert_called_once()

    # 6. Invalid query refinement response (fallback)
    def test_invalid_query_refinement_response_fallback(self):
        mock_client = MagicMock()
        # Mock returns empty text or raises error
        mock_response = MagicMock()
        mock_response.text = ""
        mock_client.models.generate_content.return_value = mock_response

        refined = refine_query(
            original_query="What is BM25?",
            previous_query="BM25",
            retrieved_context="Context",
            generated_answer="Answer",
            critic_feedback="Feedback",
            client=mock_client,
        )

        # Must fall back cleanly to original query
        self.assertEqual(refined, "What is BM25?")

    # 7. Better previous answer is preserved
    def test_better_previous_answer_is_preserved(self):
        # Candidate 1: Grounded answer with score 0.80
        cand_1 = {
            "attempt": 1,
            "critic_evaluation": {
                "grounded": True,
                "relevant": True,
                "complete": True,
                "score": 0.80,
            },
        }

        # Candidate 2: Ungrounded hallucinated answer with higher raw score 0.95
        cand_2 = {
            "attempt": 2,
            "critic_evaluation": {
                "grounded": False,
                "relevant": True,
                "complete": True,
                "score": 0.95,
            },
        }

        # Priority rule: Cand 2 must NOT replace Cand 1 because Cand 2 is ungrounded
        self.assertFalse(_is_better_candidate(cand_2, cand_1))

        # Candidate 3: Grounded answer with score 0.90
        cand_3 = {
            "attempt": 3,
            "critic_evaluation": {
                "grounded": True,
                "relevant": True,
                "complete": True,
                "score": 0.90,
            },
        }
        # Cand 3 IS better than Cand 1 because both are grounded and Cand 3 has higher score
        self.assertTrue(_is_better_candidate(cand_3, cand_1))

    # 8. Empty retrieval results
    @patch("agent.agent_loop.evaluate_answer")
    @patch("agent.agent_loop.generate_answer")
    def test_empty_retrieval_results_abstention(self, mock_generate, mock_critic):
        self.mock_retriever.retrieve.return_value = []
        mock_generate.return_value = INSUFFICIENT_CONTEXT_RESPONSE
        mock_critic.return_value = {
            "relevant": True,
            "grounded": True,
            "complete": False,
            "score": 1.0,
            "decision": "abstain",
            "feedback": "Context is empty.",
        }

        result = run_agent_loop(self.mock_retriever, "xylophone quantum pterodactyl")

        self.assertEqual(result["decision"], "ABSTAIN")
        self.assertEqual(result["total_attempts"], 1)  # Abstains immediately without useless retries
        self.assertEqual(result["final_answer"], INSUFFICIENT_CONTEXT_RESPONSE)

    # 9. Critic API errors handled gracefully
    @patch("agent.agent_loop.evaluate_answer")
    @patch("agent.agent_loop.generate_answer")
    def test_critic_api_error_handling(self, mock_generate, mock_critic):
        self.mock_retriever.retrieve.return_value = [self.mock_chunk_1]
        mock_generate.return_value = "Answer generated."
        # Critic returns an error structure
        mock_critic.return_value = {
            "relevant": False,
            "grounded": False,
            "complete": False,
            "score": 0.0,
            "decision": "retry",
            "feedback": "API Error: Critic evaluation failed (ServerError: 503)",
        }

        result = run_agent_loop(self.mock_retriever, "Some question", max_attempts=1)
        self.assertEqual(result["decision"], "ABSTAIN")
        self.assertEqual(result["total_attempts"], 1)

    # 10. Generator API errors handled gracefully
    @patch("agent.agent_loop.evaluate_answer")
    @patch("agent.agent_loop.generate_answer")
    def test_generator_api_error_handling(self, mock_generate, mock_critic):
        self.mock_retriever.retrieve.return_value = [self.mock_chunk_1]
        mock_generate.return_value = "API Error: Failed to generate answer (TimeoutError)"
        mock_critic.return_value = {
            "relevant": False,
            "grounded": False,
            "complete": False,
            "score": 0.0,
            "decision": "retry",
            "feedback": "Answer contains API error.",
        }

        result = run_agent_loop(self.mock_retriever, "Some question", max_attempts=1)
        self.assertEqual(result["decision"], "ABSTAIN")
        self.assertEqual(result["total_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
