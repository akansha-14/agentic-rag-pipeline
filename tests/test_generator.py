"""
test_generator.py
-----------------
Unit tests for generator.py using mocks.
These tests verify all behaviors without making real network calls
or consuming Gemini API quota.
"""

import os
import unittest
from unittest.mock import MagicMock, patch
from generator import (
    generate_answer,
    INSUFFICIENT_CONTEXT_RESPONSE,
    SYSTEM_INSTRUCTION,
    DEFAULT_MODEL,
)
from context_builder import NO_CONTEXT_MESSAGE


class TestGenerator(unittest.TestCase):

    def setUp(self):
        # Create a mock client mimicking genai.Client
        self.mock_client = MagicMock()

    def test_successful_answer_generation(self):
        """Verify standard successful answer generation using mock response."""
        mock_response = MagicMock()
        mock_response.text = (
            "Cosine similarity measures the angle between vectors "
            "[embeddings_and_vector_similarity.txt | Chunk ID: chunk_1]."
        )
        self.mock_client.models.generate_content.return_value = mock_response

        question = "What does cosine similarity measure?"
        context = (
            "[embeddings_and_vector_similarity.txt | Chunk ID: chunk_1]\n"
            "Cosine similarity measures how closely related two embeddings are in vector space."
        )

        answer = generate_answer(question, context, client=self.mock_client)

        self.assertEqual(answer, mock_response.text)
        self.mock_client.models.generate_content.assert_called_once()
        call_kwargs = self.mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], DEFAULT_MODEL)
        self.assertIn(question, call_kwargs["contents"])
        self.assertIn(context, call_kwargs["contents"])

    def test_empty_question(self):
        """Verify that empty or whitespace questions return an error without calling API."""
        result_empty = generate_answer("", "Some context here.", client=self.mock_client)
        result_whitespace = generate_answer("   ", "Some context here.", client=self.mock_client)

        self.assertIn("Error: A non-empty question must be provided", result_empty)
        self.assertIn("Error: A non-empty question must be provided", result_whitespace)
        self.mock_client.models.generate_content.assert_not_called()

    def test_empty_or_missing_context(self):
        """Verify that empty, whitespace, or None context returns insufficient context without calling API."""
        result_empty = generate_answer("What is RAG?", "", client=self.mock_client)
        result_none = generate_answer("What is RAG?", None, client=self.mock_client)
        result_whitespace = generate_answer("What is RAG?", "   ", client=self.mock_client)

        self.assertEqual(result_empty, INSUFFICIENT_CONTEXT_RESPONSE)
        self.assertEqual(result_none, INSUFFICIENT_CONTEXT_RESPONSE)
        self.assertEqual(result_whitespace, INSUFFICIENT_CONTEXT_RESPONSE)
        self.mock_client.models.generate_content.assert_not_called()

    def test_no_relevant_context_message_skips_api(self):
        """Verify that NO_CONTEXT_MESSAGE immediately returns insufficient context without calling API."""
        result = generate_answer("What is RAG?", NO_CONTEXT_MESSAGE, client=self.mock_client)

        self.assertEqual(result, INSUFFICIENT_CONTEXT_RESPONSE)
        self.mock_client.models.generate_content.assert_not_called()

    def test_api_exception_handling(self):
        """Verify that SDK/API errors are caught and returned as clean error strings."""
        self.mock_client.models.generate_content.side_effect = RuntimeError(
            "Service unavailable: 503 Overloaded"
        )

        result = generate_answer(
            question="What is Precision@K?",
            context="Some valid context.",
            client=self.mock_client,
        )

        self.assertIn("API Error: Failed to generate answer", result)
        self.assertIn("RuntimeError", result)
        self.assertIn("503 Overloaded", result)

    def test_api_key_redaction_in_error_message(self):
        """Ensure that if an exception message contains the secret API key, it is redacted."""
        secret_key = "AIzaSySecretFakeApiKey12345"

        with patch.dict(os.environ, {"GEMINI_API_KEY": secret_key}):
            self.mock_client.models.generate_content.side_effect = Exception(
                f"Authentication failed for key {secret_key}: Invalid credentials"
            )

            result = generate_answer(
                question="What is Recall?",
                context="Valid context text.",
                client=self.mock_client,
            )

            # The raw secret key must NEVER appear in the returned message
            self.assertNotIn(secret_key, result)
            self.assertIn("[REDACTED]", result)

    def test_missing_api_key_configuration(self):
        """Verify clean error message when GEMINI_API_KEY is not set and no client is provided."""
        with patch.dict(os.environ, {}, clear=True):
            result = generate_answer("What is MRR?", "Some context.")
            self.assertIn("GEMINI_API_KEY environment variable is not set", result)


if __name__ == "__main__":
    unittest.main()
