"""
test_telemetry.py
-----------------
Unit tests for telemetry.py and non-breaking telemetry hooks in
generator.py, critic.py, and agent/query_refiner.py.
Uses mocks so zero real API calls or quota are consumed.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from telemetry import track_usage, compute_percentile, create_shared_client, RateLimitedClient
from generator import generate_answer
from critic import evaluate_answer
from agent.query_refiner import refine_query
from context_builder import NO_CONTEXT_MESSAGE


class TestTelemetry(unittest.TestCase):

    def test_tracks_calls_and_tokens_across_roles(self):
        """Verify Generator, Critic, and Refiner calls and token counts are tracked separately."""
        mock_client = MagicMock()

        gen_resp = MagicMock()
        gen_resp.text = "BM25 improves upon TF-IDF [advanced_retrieval_techniques.txt | Chunk ID: c1]."
        gen_resp.usage_metadata = SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=25,
            total_token_count=125,
        )

        critic_resp = MagicMock()
        critic_resp.text = (
            '{"relevant": true, "grounded": true, "complete": false, '
            '"score": 0.65, "decision": "retry", "feedback": "Missing details."}'
        )
        critic_resp.usage_metadata = SimpleNamespace(
            prompt_token_count=200,
            candidates_token_count=40,
            total_token_count=240,
        )

        refiner_resp = MagicMock()
        refiner_resp.text = "BM25 saturation length normalization"
        refiner_resp.usage_metadata = SimpleNamespace(
            prompt_token_count=150,
            candidates_token_count=10,
            total_token_count=160,
        )

        mock_client.models.generate_content.side_effect = [gen_resp, critic_resp, refiner_resp]

        with track_usage() as tracker:
            ans = generate_answer("How does BM25 work?", "[doc | Chunk ID: c1]\nBM25 text.", client=mock_client)
            ev = evaluate_answer("How does BM25 work?", "[doc | Chunk ID: c1]\nBM25 text.", ans, client=mock_client)
            ref = refine_query(
                "How does BM25 work?",
                "How does BM25 work?",
                "[doc | Chunk ID: c1]\nBM25 text.",
                ans,
                ev["feedback"],
                client=mock_client,
            )

        summary = tracker.summary()
        self.assertEqual(ref, "BM25 saturation length normalization")
        self.assertEqual(summary["generator_calls"], 1)
        self.assertEqual(summary["critic_calls"], 1)
        self.assertEqual(summary["refiner_calls"], 1)
        self.assertEqual(summary["total_calls"], 3)
        self.assertEqual(summary["prompt_tokens"], 450)
        self.assertEqual(summary["completion_tokens"], 75)
        self.assertEqual(summary["total_tokens"], 525)

    def test_short_circuit_records_zero_calls(self):
        """Verify empty/no-context short circuits record zero API calls and zero tokens."""
        mock_client = MagicMock()
        with track_usage() as tracker:
            ans = generate_answer("Unrelated?", NO_CONTEXT_MESSAGE, client=mock_client)
            ev = evaluate_answer("Unrelated?", NO_CONTEXT_MESSAGE, ans, client=mock_client)

        summary = tracker.summary()
        self.assertEqual(ev["decision"], "abstain")
        self.assertEqual(summary["total_calls"], 0)
        self.assertEqual(summary["total_tokens"], 0)
        mock_client.models.generate_content.assert_not_called()

    def test_handles_magicmock_usage_metadata_safely(self):
        """Verify MagicMock usage_metadata does not raise TypeError and defaults to 0."""
        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "Valid response."
        mock_client.models.generate_content.return_value = mock_resp

        with track_usage() as tracker:
            generate_answer("Question?", "Valid context.", client=mock_client)

        summary = tracker.summary()
        self.assertEqual(summary["generator_calls"], 1)
        self.assertEqual(summary["total_tokens"], 0)

    def test_compute_percentile(self):
        """Verify P50 and P95 calculations on empty, single, and multi-item lists."""
        self.assertEqual(compute_percentile([], 50), 0.0)
        self.assertEqual(compute_percentile([42.0], 95), 42.0)
        self.assertEqual(compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50), 30.0)
        p95 = compute_percentile([10.0, 20.0, 30.0, 40.0, 100.0], 95)
        self.assertAlmostEqual(p95, 88.0, places=4)

    def test_create_shared_client_without_key_returns_none(self):
        """Verify create_shared_client returns None when GEMINI_API_KEY is unset."""
        with patch("telemetry.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(create_shared_client())

    @patch("telemetry.time.sleep")
    def test_rate_limited_client_retries_429_and_tracks_wait_ms(self, mock_sleep):
        """Verify RateLimitedClient retries 429 errors and records rate_limit_wait_ms."""
        base = MagicMock()
        ok_resp = MagicMock()
        ok_resp.text = "Recovered."
        base.models.generate_content.side_effect = [
            RuntimeError("429 RESOURCE_EXHAUSTED retry in 2.0s"),
            ok_resp,
        ]
        wrapped = RateLimitedClient(base, max_rpm=60, max_retries=2)

        with track_usage() as tracker:
            resp = wrapped.models.generate_content(model="m", contents="q")

        self.assertEqual(resp.text, "Recovered.")
        self.assertEqual(base.models.generate_content.call_count, 2)
        mock_sleep.assert_called()
        self.assertGreater(tracker.summary()["rate_limit_wait_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
