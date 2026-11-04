"""
test_critic.py
--------------
Unit tests for critic.py using mocks.
Verifies all evaluation logic, structured outputs, decision branches,
and error handling without making real network calls or consuming API quota.
"""

import json
import os
import unittest
from unittest.mock import MagicMock, patch
from critic import evaluate_answer, CriticResult
from context_builder import NO_CONTEXT_MESSAGE
from generator import INSUFFICIENT_CONTEXT_RESPONSE, DEFAULT_MODEL


class TestCritic(unittest.TestCase):

    def setUp(self):
        # Create a mock client mimicking genai.Client
        self.mock_client = MagicMock()

    def test_relevant_and_grounded_answer(self):
        """Verify that a high-quality, grounded, and complete answer receives an 'accept' decision."""
        mock_payload = {
            "relevant": True,
            "grounded": True,
            "complete": True,
            "score": 0.95,
            "decision": "accept",
            "feedback": "The answer accurately addresses the question and is fully supported by the context.",
        }
        mock_response = MagicMock()
        mock_response.text = json.dumps(mock_payload)
        self.mock_client.models.generate_content.return_value = mock_response

        question = "What is semantic retrieval?"
        context = "[doc.txt | Chunk ID: c1]\nSemantic retrieval uses machine learning to capture meaning."
        answer = "Semantic retrieval uses machine learning models to capture the meaning of text [doc.txt | Chunk ID: c1]."

        result = evaluate_answer(question, context, answer, client=self.mock_client)

        self.assertTrue(result["relevant"])
        self.assertTrue(result["grounded"])
        self.assertTrue(result["complete"])
        self.assertEqual(result["decision"], "accept")
        self.assertGreaterEqual(result["score"], 0.75)
        self.assertIn("fully supported", result["feedback"])
        self.mock_client.models.generate_content.assert_called_once()

    def test_relevant_but_hallucinated_answer(self):
        """Verify that an answer introducing ungrounded claims is rejected with a 'retry' decision."""
        mock_payload = {
            "relevant": True,
            "grounded": False,
            "complete": True,
            "score": 0.40,
            "decision": "retry",
            "feedback": "The answer claims semantic retrieval was invented in 1982 by NASA, which is unsupported.",
        }
        mock_response = MagicMock()
        mock_response.text = json.dumps(mock_payload)
        self.mock_client.models.generate_content.return_value = mock_response

        question = "What is semantic retrieval?"
        context = "[doc.txt | Chunk ID: c1]\nSemantic retrieval uses machine learning."
        answer = "Semantic retrieval was invented in 1982 by NASA and uses machine learning."

        result = evaluate_answer(question, context, answer, client=self.mock_client)

        self.assertTrue(result["relevant"])
        self.assertFalse(result["grounded"])
        self.assertEqual(result["decision"], "retry")
        self.assertIn("unsupported", result["feedback"])

    def test_grounded_false_overrides_accidental_accept_decision(self):
        """Ensure guardrail overrides decision to 'retry' if the model mistakenly outputs 'accept' for ungrounded claims."""
        mock_payload = {
            "relevant": True,
            "grounded": False,
            "complete": True,
            "score": 0.50,
            "decision": "accept",  # Faulty model output
            "feedback": "Contains hallucinations.",
        }
        mock_response = MagicMock()
        mock_response.text = json.dumps(mock_payload)
        self.mock_client.models.generate_content.return_value = mock_response

        result = evaluate_answer("Question", "Context", "Hallucinated Answer", client=self.mock_client)

        self.assertFalse(result["grounded"])
        self.assertEqual(result["decision"], "retry")
        self.assertIn("Overridden", result["feedback"])

    def test_irrelevant_answer(self):
        """Verify that an answer failing to address the user question receives 'retry'."""
        mock_payload = {
            "relevant": False,
            "grounded": True,
            "complete": False,
            "score": 0.20,
            "decision": "retry",
            "feedback": "The answer discusses baking bread, which is irrelevant to vector embeddings.",
        }
        mock_response = MagicMock()
        mock_response.text = json.dumps(mock_payload)
        self.mock_client.models.generate_content.return_value = mock_response

        question = "What are vector embeddings?"
        context = "[doc.txt | Chunk ID: c1]\nEmbeddings are numerical vectors."
        answer = "Baking bread requires flour, yeast, and warm water."

        result = evaluate_answer(question, context, answer, client=self.mock_client)

        self.assertFalse(result["relevant"])
        self.assertEqual(result["decision"], "retry")

    def test_incomplete_answer(self):
        """Verify that an answer missing key context details receives 'complete: False' and 'retry'."""
        mock_payload = {
            "relevant": True,
            "grounded": True,
            "complete": False,
            "score": 0.60,
            "decision": "retry",
            "feedback": "The answer mentions Precision@K but omits Recall@K, which was specifically asked.",
        }
        mock_response = MagicMock()
        mock_response.text = json.dumps(mock_payload)
        self.mock_client.models.generate_content.return_value = mock_response

        question = "Explain both Precision@K and Recall@K."
        context = "[metrics.txt | Chunk ID: c1]\nPrecision@K measures precision. Recall@K measures coverage."
        answer = "Precision@K measures the proportion of retrieved documents that are relevant."

        result = evaluate_answer(question, context, answer, client=self.mock_client)

        self.assertFalse(result["complete"])
        self.assertEqual(result["decision"], "retry")

    def test_insufficient_retrieved_context(self):
        """Verify that insufficient context leads to 'abstain' without making an API call."""
        # Case A: context is NO_CONTEXT_MESSAGE
        result_empty_ctx = evaluate_answer(
            question="What is quantum gravity?",
            context=NO_CONTEXT_MESSAGE,
            answer="I do not know.",
            client=self.mock_client,
        )
        self.assertEqual(result_empty_ctx["decision"], "abstain")
        self.mock_client.models.generate_content.assert_not_called()

        # Case B: answer is generator's INSUFFICIENT_CONTEXT_RESPONSE
        result_insufficient_ans = evaluate_answer(
            question="What is quantum gravity?",
            context="Some arbitrary context.",
            answer=INSUFFICIENT_CONTEXT_RESPONSE,
            client=self.mock_client,
        )
        self.assertEqual(result_insufficient_ans["decision"], "abstain")
        self.mock_client.models.generate_content.assert_not_called()

    def test_invalid_or_malformed_llm_response(self):
        """Verify fallback handling when Gemini returns invalid JSON."""
        mock_response = MagicMock()
        mock_response.text = "This is plain text, not valid JSON { broken : true "
        self.mock_client.models.generate_content.return_value = mock_response

        result = evaluate_answer("Question", "Context", "Answer", client=self.mock_client)

        self.assertFalse(result["relevant"])
        self.assertEqual(result["decision"], "retry")
        self.assertIn("Failed to parse structured evaluation output", result["feedback"])

    def test_api_exception_handling_and_key_redaction(self):
        """Verify that API exceptions are caught and any embedded secret key is redacted."""
        secret_key = "AIzaSySecretFakeApiKey12345"

        with patch.dict(os.environ, {"GEMINI_API_KEY": secret_key}):
            self.mock_client.models.generate_content.side_effect = RuntimeError(
                f"Authentication failed for key {secret_key}: Service unavailable"
            )

            result = evaluate_answer(
                question="What is RAG?",
                context="Some context",
                answer="Some answer",
                client=self.mock_client,
            )

            self.assertEqual(result["decision"], "retry")
            self.assertIn("API Error: Critic evaluation failed", result["feedback"])
            self.assertNotIn(secret_key, result["feedback"])
            self.assertIn("[REDACTED]", result["feedback"])

    def test_empty_question_or_answer(self):
        """Verify that empty inputs are handled cleanly without invoking API."""
        result_empty_q = evaluate_answer("", "Context", "Answer", client=self.mock_client)
        self.assertEqual(result_empty_q["decision"], "retry")
        self.assertIn("must both be non-empty", result_empty_q["feedback"])

        result_empty_a = evaluate_answer("Question", "Context", "   ", client=self.mock_client)
        self.assertEqual(result_empty_a["decision"], "retry")
        self.assertIn("must both be non-empty", result_empty_a["feedback"])
        self.mock_client.models.generate_content.assert_not_called()


if __name__ == "__main__":
    unittest.main()
