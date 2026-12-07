"""
agent/agent_loop.py
-------------------
Main orchestration component for Milestone 7: Agentic Retrieval Loop.
Orchestrates:
Query -> Retrieval -> Context Prep -> Generation -> Critic Evaluation -> Decision Maker
If RETRY -> Refines query and repeats (up to max_attempts = 3).
Maintains best candidate answer tracking and structured execution trace.
"""

from context_builder import build_context
from generator import generate_answer, INSUFFICIENT_CONTEXT_RESPONSE
from critic import evaluate_answer
from agent.decision_maker import decide_next_action, Decision
from agent.query_refiner import refine_query
from retriever import VectorRetriever


def _is_better_candidate(new_candidate: dict, current_best: dict | None) -> bool:
    """
    Compares two candidate answers to determine if the new candidate is superior.

    Ranking Criteria:
    1. Groundedness takes absolute precedence over raw score. An ungrounded answer
       can NEVER displace a grounded answer.
    2. Between two grounded candidates, the one with the higher Critic quality score wins.
    3. Completeness and relevance break ties.
    """
    if current_best is None:
        return True

    new_critic = new_candidate.get("critic_evaluation", {})
    best_critic = current_best.get("critic_evaluation", {})

    new_grounded = bool(new_critic.get("grounded", False))
    best_grounded = bool(best_critic.get("grounded", False))

    # Priority 1: Grounded candidate always defeats ungrounded candidate
    if new_grounded and not best_grounded:
        return True
    if not new_grounded and best_grounded:
        return False

    # Priority 2: Critic score comparison
    new_score = float(new_critic.get("score", 0.0))
    best_score = float(best_critic.get("score", 0.0))

    if new_score > best_score:
        return True
    elif new_score < best_score:
        return False

    # Priority 3: Completeness tie-breaker
    new_complete = bool(new_critic.get("complete", False))
    best_complete = bool(best_critic.get("complete", False))

    if new_complete and not best_complete:
        return True

    return False


def run_agent_loop(
    retriever: VectorRetriever,
    query: str,
    top_k: int = 2,
    max_attempts: int = 3,
    client=None,
    model: str | None = None,
) -> dict:
    """
    Executes the full agentic RAG loop with query refinement, answer evaluation,
    decision making, best candidate tracking, and structured execution tracing.

    :param retriever: VectorRetriever instance for chunk search.
    :param query: The initial user question.
    :param top_k: Number of chunks to retrieve per search.
    :param max_attempts: Maximum total iterations allowed (default: 3).
    :param client: Optional pre-configured genai.Client (for testing/dependency injection).
    :param model: Optional Gemini model override.
    :return: Dictionary containing the final answer, decision, best candidate, and execution trace.
    """
    current_query = query.strip() if query else ""
    execution_trace = []
    best_candidate = None
    final_decision = Decision.ABSTAIN

    # Defensive guard for empty query
    if not current_query:
        return {
            "question": query,
            "final_answer": "Error: A non-empty question must be provided.",
            "decision": Decision.ABSTAIN.value,
            "total_attempts": 0,
            "best_candidate": None,
            "execution_trace": [],
        }

    for attempt in range(1, max_attempts + 1):
        # 1. Retrieve chunks using the current query
        retrieved_chunks = retriever.retrieve(
            current_query,
            top_k=top_k,
            score_threshold=0.0,
        )

        # 2. Context Preparation
        context = build_context(retrieved_chunks)

        # 3. Generate Answer
        answer = generate_answer(
            question=query,
            context=context,
            client=client,
            model=model,
        )

        # 4. Critic Evaluation
        critic_result = evaluate_answer(
            question=query,
            context=context,
            answer=answer,
            client=client,
            model=model,
        )

        # 5. Decision Making
        decision = decide_next_action(
            critic_result=critic_result,
            attempt=attempt,
            max_attempts=max_attempts,
            chunks_retrieved=len(retrieved_chunks),
        )

        # Package attempt record
        candidate_record = {
            "attempt": attempt,
            "retrieval_query": current_query,
            "chunks_retrieved": len(retrieved_chunks),
            "retrieved_chunks": retrieved_chunks,
            "context": context,
            "generated_answer": answer,
            "critic_evaluation": critic_result,
            "decision": decision.value,
            "refined_query": None,
        }

        # Track best answer so far
        if _is_better_candidate(candidate_record, best_candidate):
            best_candidate = candidate_record

        # Check for successful acceptance
        if decision == Decision.ACCEPT:
            final_decision = Decision.ACCEPT
            execution_trace.append(candidate_record)
            break

        # Check for abstention (insufficient context or non-recoverable)
        if decision == Decision.ABSTAIN:
            final_decision = Decision.ABSTAIN
            execution_trace.append(candidate_record)
            break

        # If RETRY and attempts remain, refine the search query
        if decision == Decision.RETRY and attempt < max_attempts:
            refined = refine_query(
                original_query=query,
                previous_query=current_query,
                retrieved_context=context,
                generated_answer=answer,
                critic_feedback=critic_result.get("feedback", ""),
                client=client,
                model=model,
            )
            candidate_record["refined_query"] = refined
            execution_trace.append(candidate_record)
            current_query = refined
        else:
            # Reached max attempts on a retry decision -> Abstain
            final_decision = Decision.ABSTAIN
            execution_trace.append(candidate_record)
            break

    # Determine final returned answer:
    # 1. If final_decision is ACCEPT, return the accepted answer.
    # 2. If final_decision is ABSTAIN but a previous candidate was ACCEPT, return that best candidate.
    # 3. Otherwise, return the abstention response and ABSTAIN decision.
    if final_decision == Decision.ACCEPT:
        final_answer = execution_trace[-1]["generated_answer"]
    elif best_candidate and best_candidate.get("decision") == Decision.ACCEPT.value:
        final_answer = best_candidate["generated_answer"]
        final_decision = Decision.ACCEPT
    else:
        final_answer = INSUFFICIENT_CONTEXT_RESPONSE
        final_decision = Decision.ABSTAIN

    return {
        "question": query,
        "final_answer": final_answer,
        "decision": final_decision.value,
        "total_attempts": len(execution_trace),
        "best_candidate": best_candidate,
        "execution_trace": execution_trace,
    }
