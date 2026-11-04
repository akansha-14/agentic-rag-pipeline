"""
agent/decision_maker.py
-----------------------
Interprets the Critic's structured evaluation to decide the next action
in the agentic loop: ACCEPT, RETRY, or ABSTAIN.
"""

from enum import Enum


class Decision(str, Enum):
    ACCEPT = "ACCEPT"
    RETRY = "RETRY"
    ABSTAIN = "ABSTAIN"


def decide_next_action(
    critic_result: dict,
    attempt: int,
    max_attempts: int = 3,
    chunks_retrieved: int = 1,
) -> Decision:
    """
    Evaluates whether the system should accept the answer, retry with query refinement,
    or abstain from answering.

    Decision Rules:
    1. Groundedness is paramount: Never accept an answer containing unsupported claims (grounded=False).
    2. ACCEPT: Only when grounded=True, relevant=True, and Critic decision is 'accept'.
    3. ABSTAIN: If zero chunks were retrieved (chunks_retrieved == 0),
                OR if context was inherently empty,
                OR when max attempts are reached without finding an acceptable answer.
    4. RETRY: When the answer needs improvement (missing info, partial context, hallucinations)
              AND remaining attempts are available (attempt < max_attempts).

    :param critic_result: Structured evaluation dictionary from Critic component.
    :param attempt: Current 1-based attempt index (1, 2, 3, ...).
    :param max_attempts: Maximum total attempts allowed (default: 3).
    :param chunks_retrieved: Number of chunks retrieved in the current attempt.
    :return: Decision enum member (ACCEPT, RETRY, or ABSTAIN).
    """
    raw_decision = (critic_result.get("decision") or "").lower().strip()
    is_grounded = bool(critic_result.get("grounded", False))
    is_relevant = bool(critic_result.get("relevant", False))
    feedback = (critic_result.get("feedback") or "").lower()

    # Rule 1: Zero chunks retrieved or inherently empty context -> Immediate Abstain
    if chunks_retrieved == 0 or "no relevant context was available" in feedback:
        return Decision.ABSTAIN

    # Rule 2: Strict Acceptance Condition
    if raw_decision == "accept" and is_grounded and is_relevant:
        return Decision.ACCEPT

    # Rule 3: Retry if attempts remain
    if attempt < max_attempts:
        return Decision.RETRY

    # Rule 4: Retries exhausted without an acceptable answer -> Abstain
    return Decision.ABSTAIN
