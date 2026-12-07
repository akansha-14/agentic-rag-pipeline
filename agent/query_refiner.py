"""
agent/query_refiner.py
----------------------
Refines retrieval queries using Gemini to overcome retrieval failures,
address Critic feedback, and target missing information without drifting
away from the user's original intent.
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from generator import DEFAULT_MODEL
from telemetry import record_llm_call, record_llm_response

# Automatically load environment variables from .env if present
load_dotenv()

REFINER_SYSTEM_INSTRUCTION = (
    "You are an expert search query refiner for an Agentic RAG system.\n"
    "Your objective is to reformulate the user's search query to retrieve the missing information "
    "identified by the Critic.\n\n"
    "Guidelines:\n"
    "1. Preserve the user's core intent. Do NOT change the topic or invent unrelated concepts.\n"
    "2. Use specific keywords and technical terminology likely to appear in relevant knowledge documents.\n"
    "3. Keep the query concise, direct, and keyword-rich (avoid conversational filler like 'Please find...').\n"
    "4. Return ONLY the refined search query string as plain text. Do NOT add quotes, markdown, or commentary."
)


def refine_query(
    original_query: str,
    previous_query: str,
    retrieved_context: str,
    generated_answer: str,
    critic_feedback: str,
    client: genai.Client | None = None,
    model: str | None = None,
) -> str:
    """
    Generates a targeted, refined search query based on Critic feedback and previous retrieval.

    :param original_query: The user's initial question.
    :param previous_query: The query used in the preceding attempt.
    :param retrieved_context: The context string retrieved in the previous attempt.
    :param generated_answer: The answer that failed or needed improvement.
    :param critic_feedback: Feedback from the Critic explaining what was missing or ungrounded.
    :param client: Optional pre-configured genai.Client (useful for testing).
    :param model: Optional Gemini model override.
    :return: A refined query string, or a safe fallback to original_query on failure.
    """
    # Defensive check: if original query is empty, nothing to refine
    if not original_query or not original_query.strip():
        return ""

    fallback_query = original_query.strip()

    # Resolve API key and client if not provided
    api_key = os.getenv("GEMINI_API_KEY")

    if client is None:
        if not api_key:
            # Fallback gracefully if API key is not set
            return fallback_query
        try:
            client = genai.Client(api_key=api_key)
        except Exception:
            return fallback_query

    selected_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    prompt = (
        f"Original User Question:\n{original_query.strip()}\n\n"
        f"Previous Query Used:\n{previous_query.strip()}\n\n"
        f"Retrieved Context:\n{retrieved_context[:500]}...\n\n"
        f"Generated Answer:\n{generated_answer[:400]}...\n\n"
        f"Critic Feedback (Why it needs improvement):\n{critic_feedback}\n\n"
        "Generate a more targeted search query string to retrieve the missing information:"
    )

    try:
        record_llm_call("refiner")
        response = client.models.generate_content(
            model=selected_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=REFINER_SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
        record_llm_response("refiner", response)

        if response and response.text:
            cleaned = response.text.strip().strip('"').strip("'")
            # If the model returned an empty string or useless commentary, use fallback
            if cleaned:
                return cleaned

        return fallback_query

    except Exception:
        # Fallback to the original user query on any API error
        return fallback_query
