"""
critic.py
---------
Module responsible for Milestone 6: Critic / Answer Evaluation.
Evaluates generated answers against retrieved context on:
- Relevance: Does the answer address the user's question?
- Groundedness: Are the claims supported by the retrieved context?
- Completeness: Does the answer sufficiently address the question based on available context?

Returns a consistent structured dictionary with decision ('accept', 'retry', 'abstain').
"""

import json
import os
import re
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError
from context_builder import NO_CONTEXT_MESSAGE
from generator import INSUFFICIENT_CONTEXT_RESPONSE, DEFAULT_MODEL
from telemetry import record_llm_call, record_llm_response

# Automatically load environment variables from .env if present
load_dotenv()


class CriticResult(BaseModel):
    """Structured evaluation schema for the Critic component."""
    relevant: bool = Field(description="True if the answer directly addresses the question.")
    grounded: bool = Field(description="True if all claims in the answer are strictly supported by context.")
    complete: bool = Field(description="True if the answer sufficiently addresses the question using available context.")
    score: float = Field(ge=0.0, le=1.0, description="Overall quality score between 0.0 and 1.0.")
    decision: Literal["accept", "retry", "abstain"] = Field(
        description="Final action decision: 'accept' (good), 'retry' (needs revision), or 'abstain' (context insufficient)."
    )
    feedback: str = Field(description="Specific constructive feedback explaining the evaluation.")


CRITIC_SYSTEM_INSTRUCTION = (
    "You are an impartial, rigorous Critic evaluating an AI-generated answer in a Retrieval-Augmented Generation (RAG) system.\n\n"
    "You will be given:\n"
    "1. Question: The user's query.\n"
    "2. Context: The retrieved document excerpts provided to the generator.\n"
    "3. Answer: The generated answer to be evaluated.\n\n"
    "Evaluate the answer along three dimensions:\n"
    "- Relevance: Does the answer directly address the user's question?\n"
    "- Groundedness: Are ALL claims strictly supported by the provided context? If the answer introduces external facts, assumptions, or hallucinations not in the context, groundedness is FALSE.\n"
    "- Completeness: Does the answer address all key aspects asked by the question that could be answered from the provided context?\n\n"
    "Decision Guidelines:\n"
    "- 'accept': Answer is relevant, completely grounded in the context, and reasonably complete (score >= 0.75).\n"
    "- 'retry': Answer has issues that can be fixed (e.g. contains ungrounded claims/hallucinations, missed context, or is irrelevant).\n"
    "- 'abstain': The context lacks sufficient information to answer the question, or the answer correctly states that context is insufficient.\n\n"
    "Strict Rules:\n"
    "1. Never assume facts are true just because they sound plausible. Check the context carefully.\n"
    "2. If groundedness is false, the decision CANNOT be 'accept'. It must be 'retry'.\n"
    "3. You must respond ONLY with a valid JSON object matching the requested schema.\n"
    "Schema:\n"
    "{\n"
    '  "relevant": boolean,\n'
    '  "grounded": boolean,\n'
    '  "complete": boolean,\n'
    '  "score": float between 0.0 and 1.0,\n'
    '  "decision": "accept" | "retry" | "abstain",\n'
    '  "feedback": "string explanation"\n'
    "}"
)


def _clean_json_text(text: str) -> str:
    """Extracts raw JSON content if the model wrapped it in markdown code fences."""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1).strip()
    return text


def evaluate_answer(
    question: str,
    context: str,
    answer: str,
    client: genai.Client | None = None,
    model: str | None = None,
) -> dict:
    """
    Evaluates an answer against the retrieved context and question.

    :param question: The user's original query.
    :param context: The retrieved context provided to the generator.
    :param answer: The answer produced by the generator.
    :param client: Optional pre-configured genai.Client for testing / dependency injection.
    :param model: Optional Gemini model name override.
    :return: A standardized dictionary conforming to the CriticResult schema.
    """
    # 1. Edge Case: Empty question or answer
    if not question or not question.strip() or not answer or not answer.strip():
        return CriticResult(
            relevant=False,
            grounded=False,
            complete=False,
            score=0.0,
            decision="retry",
            feedback="Evaluation aborted: Question and answer must both be non-empty strings.",
        ).model_dump()

    # 2. Edge Case: Insufficient context or generator already abstained
    cleaned_context = context.strip() if context else ""
    is_empty_context = not cleaned_context or cleaned_context == NO_CONTEXT_MESSAGE
    is_insufficient_answer = (
        INSUFFICIENT_CONTEXT_RESPONSE.lower() in answer.lower()
        or "insufficient" in answer.lower() and "context" in answer.lower()
    )

    if is_empty_context or is_insufficient_answer:
        return CriticResult(
            relevant=True if is_insufficient_answer else False,
            grounded=True,
            complete=False,
            score=1.0 if (is_empty_context and is_insufficient_answer) else 0.0,
            decision="abstain",
            feedback=(
                "The retrieved context was insufficient to answer the question. "
                "The system appropriately abstained from answering."
                if is_insufficient_answer
                else "No relevant context was available for evaluation."
            ),
        ).model_dump()

    # 3. Resolve API key and client if not provided
    api_key = os.getenv("GEMINI_API_KEY")

    if client is None:
        if not api_key:
            return CriticResult(
                relevant=False,
                grounded=False,
                complete=False,
                score=0.0,
                decision="retry",
                feedback="Configuration Error: GEMINI_API_KEY environment variable is not set.",
            ).model_dump()
        try:
            client = genai.Client(api_key=api_key)
        except Exception as client_err:
            return CriticResult(
                relevant=False,
                grounded=False,
                complete=False,
                score=0.0,
                decision="retry",
                feedback=f"Configuration Error: Could not initialize Gemini client ({type(client_err).__name__}).",
            ).model_dump()

    selected_model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    # 4. Construct Critic prompt
    critic_prompt = (
        f"Question:\n{question.strip()}\n\n"
        f"Context:\n{cleaned_context}\n\n"
        f"Answer:\n{answer.strip()}\n\n"
        "Provide your evaluation in JSON format:"
    )

    # 5. Call Gemini API
    try:
        record_llm_call("critic")
        response = client.models.generate_content(
            model=selected_model,
            contents=critic_prompt,
            config=types.GenerateContentConfig(
                system_instruction=CRITIC_SYSTEM_INSTRUCTION,
                temperature=0.1,  # Low temperature for deterministic evaluation
                response_mime_type="application/json",
            ),
        )
        record_llm_response("critic", response)

        if not response or not response.text:
            return CriticResult(
                relevant=False,
                grounded=False,
                complete=False,
                score=0.0,
                decision="retry",
                feedback="Critic Error: Model returned an empty response.",
            ).model_dump()

        raw_json = _clean_json_text(response.text)
        data = json.loads(raw_json)

        # Enforce safety guardrails on LLM output
        # Rule: If grounded is False, decision CANNOT be 'accept'
        if not data.get("grounded", False) and data.get("decision") == "accept":
            data["decision"] = "retry"
            data["feedback"] = (
                f"{data.get('feedback', '')} [Overridden: Decision changed to 'retry' due to ungrounded claims.]"
            ).strip()

        # Validate with Pydantic
        result = CriticResult(**data)
        return result.model_dump()

    except (json.JSONDecodeError, ValidationError) as parse_err:
        return CriticResult(
            relevant=False,
            grounded=False,
            complete=False,
            score=0.0,
            decision="retry",
            feedback=f"Critic Error: Failed to parse structured evaluation output ({type(parse_err).__name__}).",
        ).model_dump()

    except Exception as exc:
        error_msg = str(exc)
        if api_key and api_key in error_msg:
            error_msg = error_msg.replace(api_key, "[REDACTED]")
        return CriticResult(
            relevant=False,
            grounded=False,
            complete=False,
            score=0.0,
            decision="retry",
            feedback=f"API Error: Critic evaluation failed ({type(exc).__name__}: {error_msg})",
        ).model_dump()
