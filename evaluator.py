"""
evaluator.py
------------
Module responsible for Milestone 8: Evaluation & Benchmarking.
Provides structured end-to-end evaluation for both:
- Traditional (Single-Pass) RAG: Retrieve -> Context -> Generate -> Critic
- Agentic RAG: Multi-attempt Retrieve -> Context -> Generate -> Critic -> Refine Loop

Supports:
- 40-question multi-category benchmark dataset (benchmark_dataset.py)
- Document-level AND chunk-level Hit Rate, Precision@K, MRR, and Chunk Recall
- Per-attempt retrieval tracking & query refinement recovery analysis
- Deterministic key-fact recall against human-reviewed reference answers
- Separate tracking of Critic scores vs. answer-quality metrics
- Per-role LLM API call counts (Generator, Critic, Refiner) and Gemini token usage
- Shared Gemini client reuse (excluding client initialization from per-query latency)
- Mean, P50, and P95 latency percentiles + category-wise breakdown
"""

import argparse
import json
import re
import time
from benchmark_dataset import BENCHMARK_DATASET
from context_builder import build_context
from generator import generate_answer, INSUFFICIENT_CONTEXT_RESPONSE
from critic import evaluate_answer
from retriever import VectorRetriever, calculate_precision_at_k, calculate_reciprocal_rank
from agent.agent_loop import run_agent_loop
from telemetry import track_usage, create_shared_client, compute_percentile

DEFAULT_BENCHMARK_CASES = BENCHMARK_DATASET


def _normalize_text(text: str) -> str:
    """Normalizes whitespace and punctuation spacing for deterministic fact matching."""
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def calculate_key_fact_recall(answer: str, key_facts: list[str]) -> float:
    """
    Computes deterministic key-fact recall against human-reviewed key facts.
    Returns 0.0 when key_facts is empty, answer is empty, or answer is an abstention/error.
    """
    if not key_facts or not answer or not answer.strip():
        return 0.0

    normalized_answer = _normalize_text(answer)
    if (
        INSUFFICIENT_CONTEXT_RESPONSE.lower() in normalized_answer
        or normalized_answer.startswith("api error:")
        or normalized_answer.startswith("error:")
    ):
        return 0.0

    matched = 0
    for fact in key_facts:
        norm_fact = _normalize_text(fact)
        if norm_fact and norm_fact in normalized_answer:
            matched += 1

    return matched / len(key_facts)


def _calculate_multi_target_mrr(retrieved_items: list[str], expected_items: list[str]) -> float:
    """Calculates Reciprocal Rank of the earliest retrieved item matching any expected item."""
    if not retrieved_items or not expected_items:
        return 0.0
    expected_set = set(expected_items)
    for rank, item in enumerate(retrieved_items, start=1):
        if item in expected_set:
            return 1.0 / rank
    return 0.0


def _extract_expected_sources(case: dict) -> list[str]:
    """Supports both 'expected_sources' (list) and legacy 'expected_source' (str|None)."""
    if "expected_sources" in case and case["expected_sources"] is not None:
        return list(case["expected_sources"])
    single = case.get("expected_source")
    return [single] if single else []


def _extract_best_critic(result: dict) -> dict:
    """Safely extracts the critic evaluation dictionary from an agent loop result."""
    trace = result.get("execution_trace") or []
    if trace:
        return trace[-1].get("critic_evaluation") or {}
    best = result.get("best_candidate") or {}
    return best.get("critic_evaluation") or {}


def _extract_agent_retrieved_chunks(result: dict) -> list[dict]:
    """Extracts retrieved chunk dicts from the best (if accepted) or final agent attempt."""
    if result.get("decision") == "ACCEPT" and result.get("best_candidate"):
        return result["best_candidate"].get("retrieved_chunks") or []
    trace = result.get("execution_trace") or []
    if not trace:
        return []
    return trace[-1].get("retrieved_chunks") or []


def _extract_attempt_history(result: dict) -> list[dict]:
    """Records per-attempt retrieval queries, chunk IDs, sources, and scores separately."""
    trace = result.get("execution_trace") or []
    history = []
    for step in trace:
        chunks = step.get("retrieved_chunks") or []
        scores = [float(c.get("score", 0.0)) for c in chunks]
        history.append({
            "attempt": step.get("attempt"),
            "query": step.get("retrieval_query", ""),
            "chunk_ids": [c.get("chunk_id", "") for c in chunks if c.get("chunk_id")],
            "sources": [c.get("source_document", "") for c in chunks if c.get("source_document")],
            "chunk_scores": scores,
            "top_score": max(scores) if scores else 0.0,
            "decision": step.get("decision"),
            "refined_query": step.get("refined_query"),
        })
    return history


def _extract_refined_queries(result: dict) -> list[str]:
    """Collects all refined queries generated during the agent loop."""
    trace = result.get("execution_trace") or []
    return [step["refined_query"] for step in trace if step.get("refined_query")]


def run_traditional_rag(
    retriever: VectorRetriever,
    query: str,
    top_k: int = 2,
    client=None,
    model: str | None = None,
) -> dict:
    """
    Runs a single-pass Traditional RAG pipeline and evaluates the result with the Critic.

    :return: Standardized evaluation record compatible with evaluate_pipeline().
    """
    start_time = time.perf_counter()

    with track_usage() as tracker:
        retrieved_chunks = retriever.retrieve(query, top_k=top_k, score_threshold=0.0)
        retrieved_sources = [c["source_document"] for c in retrieved_chunks if c.get("source_document")]
        retrieved_chunk_ids = [c["chunk_id"] for c in retrieved_chunks if c.get("chunk_id")]
        chunk_scores = [float(c.get("score", 0.0)) for c in retrieved_chunks]
        context = build_context(retrieved_chunks)
        answer = generate_answer(question=query, context=context, client=client, model=model)
        critic_eval = evaluate_answer(
            question=query,
            context=context,
            answer=answer,
            client=client,
            model=model,
        )

    usage = tracker.summary()
    elapsed_ms = max(0.0, (time.perf_counter() - start_time) * 1000.0 - usage.get("rate_limit_wait_ms", 0.0))
    raw_decision = (critic_eval.get("decision") or "abstain").upper()

    return {
        "query": query,
        "answer": answer,
        "decision": raw_decision,
        "attempts": 1,
        "refined_queries": [],
        "retrieved_sources": retrieved_sources,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "attempt_history": [
            {
                "attempt": 1,
                "query": query,
                "chunk_ids": retrieved_chunk_ids,
                "sources": retrieved_sources,
                "chunk_scores": chunk_scores,
                "top_score": max(chunk_scores) if chunk_scores else 0.0,
                "decision": raw_decision,
                "refined_query": None,
            }
        ],
        "critic_evaluation": critic_eval,
        "usage": usage,
        "latency_ms": elapsed_ms,
    }


def run_agentic_rag(
    retriever: VectorRetriever,
    query: str,
    top_k: int = 2,
    max_attempts: int = 3,
    client=None,
    model: str | None = None,
) -> dict:
    """
    Runs the Milestone 7 Agentic RAG loop and normalizes the output for benchmarking.

    :return: Standardized evaluation record compatible with evaluate_pipeline().
    """
    start_time = time.perf_counter()

    with track_usage() as tracker:
        agent_result = run_agent_loop(
            retriever=retriever,
            query=query,
            top_k=top_k,
            max_attempts=max_attempts,
            client=client,
            model=model,
        )

    usage = tracker.summary()
    elapsed_ms = max(0.0, (time.perf_counter() - start_time) * 1000.0 - usage.get("rate_limit_wait_ms", 0.0))

    if agent_result.get("decision") == "ACCEPT" and agent_result.get("best_candidate"):
        critic_eval = agent_result["best_candidate"].get("critic_evaluation") or _extract_best_critic(agent_result)
    else:
        critic_eval = _extract_best_critic(agent_result)

    final_chunks = _extract_agent_retrieved_chunks(agent_result)
    retrieved_sources = [c.get("source_document", "") for c in final_chunks if c.get("source_document")]
    retrieved_chunk_ids = [c.get("chunk_id", "") for c in final_chunks if c.get("chunk_id")]

    return {
        "query": query,
        "answer": agent_result.get("final_answer", ""),
        "decision": (agent_result.get("decision") or "ABSTAIN").upper(),
        "attempts": int(agent_result.get("total_attempts", 0)),
        "refined_queries": _extract_refined_queries(agent_result),
        "retrieved_sources": retrieved_sources,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "attempt_history": _extract_attempt_history(agent_result),
        "critic_evaluation": critic_eval,
        "usage": usage,
        "latency_ms": elapsed_ms,
    }


def _compute_subset_metrics(case_results: list[dict]) -> dict:
    """Computes aggregate retrieval, quality, telemetry, and latency metrics over a list of case results."""
    total = len(case_results)
    if total == 0:
        return {
            "total_cases": 0,
            "answerable_cases": 0,
            "unanswerable_cases": 0,
            "retrieval_hit_rate": 0.0,
            "avg_precision_at_k": 0.0,
            "mrr": 0.0,
            "chunk_hit_rate": 0.0,
            "chunk_precision_at_k": 0.0,
            "chunk_mrr": 0.0,
            "chunk_recall": 0.0,
            "grounded_rate": 0.0,
            "relevance_rate": 0.0,
            "acceptance_rate": 0.0,
            "abstention_accuracy": 0.0,
            "avg_key_fact_recall": 0.0,
            "avg_critic_score": 0.0,
            "avg_attempts": 0.0,
            "retry_rate": 0.0,
            "refinement_recovery_rate": 0.0,
            "refinement_chunk_improvement_rate": 0.0,
            "refinement_chunk_mrr_delta": 0.0,
            "refinement_score_delta": 0.0,
            "avg_generator_calls": 0.0,
            "avg_critic_calls": 0.0,
            "avg_refiner_calls": 0.0,
            "avg_llm_calls": 0.0,
            "total_llm_calls": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "avg_tokens_per_query": 0.0,
            "api_error_count": 0,
            "avg_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }

    answerable_cases = [c for c in case_results if c["answerable"]]
    unanswerable_cases = [c for c in case_results if not c["answerable"]]

    # Retrieval metrics (answerable cases with expected targets)
    doc_eval_cases = [c for c in answerable_cases if c["expected_sources"]]
    chunk_eval_cases = [c for c in answerable_cases if c["expected_chunks"]]

    retrieval_hit_rate = (
        sum(c["doc_hit"] for c in doc_eval_cases) / len(doc_eval_cases) if doc_eval_cases else 0.0
    )
    avg_precision_at_k = (
        sum(c["precision_at_k"] for c in doc_eval_cases) / len(doc_eval_cases) if doc_eval_cases else 0.0
    )
    mrr = sum(c["reciprocal_rank"] for c in doc_eval_cases) / len(doc_eval_cases) if doc_eval_cases else 0.0

    chunk_hit_rate = (
        sum(c["chunk_hit"] for c in chunk_eval_cases) / len(chunk_eval_cases) if chunk_eval_cases else 0.0
    )
    chunk_precision_at_k = (
        sum(c["chunk_precision_at_k"] for c in chunk_eval_cases) / len(chunk_eval_cases)
        if chunk_eval_cases
        else 0.0
    )
    chunk_mrr = sum(c["chunk_mrr"] for c in chunk_eval_cases) / len(chunk_eval_cases) if chunk_eval_cases else 0.0
    chunk_recall = (
        sum(c["chunk_recall"] for c in chunk_eval_cases) / len(chunk_eval_cases) if chunk_eval_cases else 0.0
    )

    # Quality & abstention metrics
    grounded_rate = sum(1.0 for c in case_results if c["grounded"]) / total
    relevance_rate = sum(1.0 for c in case_results if c["relevant"]) / total
    acceptance_rate = (
        sum(1.0 for c in answerable_cases if c["decision"] == "ACCEPT") / len(answerable_cases)
        if answerable_cases
        else 0.0
    )
    abstention_accuracy = (
        sum(1.0 for c in unanswerable_cases if c["decision"] == "ABSTAIN") / len(unanswerable_cases)
        if unanswerable_cases
        else 0.0
    )

    key_fact_cases = [c for c in answerable_cases if c["has_key_facts"]]
    avg_key_fact_recall = (
        sum(c["key_fact_recall"] for c in key_fact_cases) / len(key_fact_cases) if key_fact_cases else 0.0
    )
    avg_critic_score = sum(c["critic_score"] for c in case_results) / total

    # Agentic retry & refinement metrics
    retried_cases = [c for c in case_results if c["attempts"] > 1]
    retried_answerable = [c for c in answerable_cases if c["attempts"] > 1]
    retry_rate = len(retried_cases) / total
    refinement_recovery_rate = (
        sum(1.0 for c in retried_answerable if c["decision"] == "ACCEPT") / len(retried_answerable)
        if retried_answerable
        else 0.0
    )

    retried_with_chunk_gt = [c for c in retried_answerable if c["expected_chunks"]]
    refinement_chunk_improvement_rate = (
        sum(1.0 for c in retried_with_chunk_gt if c["refinement_chunk_improved"]) / len(retried_with_chunk_gt)
        if retried_with_chunk_gt
        else 0.0
    )
    refinement_chunk_mrr_delta = (
        sum(c["refinement_chunk_mrr_delta"] for c in retried_with_chunk_gt) / len(retried_with_chunk_gt)
        if retried_with_chunk_gt
        else 0.0
    )
    refinement_score_delta = (
        sum(c["refinement_score_delta"] for c in retried_cases) / len(retried_cases) if retried_cases else 0.0
    )

    # Telemetry & latency metrics
    gen_calls = sum(c["usage"]["generator_calls"] for c in case_results)
    crit_calls = sum(c["usage"]["critic_calls"] for c in case_results)
    ref_calls = sum(c["usage"]["refiner_calls"] for c in case_results)
    tot_calls = sum(c["usage"]["total_calls"] for c in case_results)
    prompt_tokens = sum(c["usage"]["prompt_tokens"] for c in case_results)
    completion_tokens = sum(c["usage"]["completion_tokens"] for c in case_results)
    tot_tokens = sum(c["usage"]["total_tokens"] for c in case_results)

    latencies = [c["latency_ms"] for c in case_results]

    return {
        "total_cases": total,
        "answerable_cases": len(answerable_cases),
        "unanswerable_cases": len(unanswerable_cases),
        "retrieval_hit_rate": retrieval_hit_rate,
        "avg_precision_at_k": avg_precision_at_k,
        "mrr": mrr,
        "chunk_hit_rate": chunk_hit_rate,
        "chunk_precision_at_k": chunk_precision_at_k,
        "chunk_mrr": chunk_mrr,
        "chunk_recall": chunk_recall,
        "grounded_rate": grounded_rate,
        "relevance_rate": relevance_rate,
        "acceptance_rate": acceptance_rate,
        "abstention_accuracy": abstention_accuracy,
        "avg_key_fact_recall": avg_key_fact_recall,
        "avg_critic_score": avg_critic_score,
        "avg_attempts": sum(c["attempts"] for c in case_results) / total,
        "retry_rate": retry_rate,
        "refinement_recovery_rate": refinement_recovery_rate,
        "refinement_chunk_improvement_rate": refinement_chunk_improvement_rate,
        "refinement_chunk_mrr_delta": refinement_chunk_mrr_delta,
        "refinement_score_delta": refinement_score_delta,
        "avg_generator_calls": gen_calls / total,
        "avg_critic_calls": crit_calls / total,
        "avg_refiner_calls": ref_calls / total,
        "avg_llm_calls": tot_calls / total,
        "total_llm_calls": tot_calls,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_tokens": tot_tokens,
        "avg_tokens_per_query": tot_tokens / total,
        "api_error_count": sum(1 for c in case_results if c.get("api_error")),
        "avg_latency_ms": sum(latencies) / total,
        "p50_latency_ms": compute_percentile(latencies, 50.0),
        "p95_latency_ms": compute_percentile(latencies, 95.0),
    }


def evaluate_pipeline(
    pipeline_name: str,
    runner_fn,
    retriever: VectorRetriever,
    benchmark_cases: list[dict],
    top_k: int = 2,
    client=None,
    model: str | None = None,
) -> dict:
    """
    Evaluates a RAG pipeline runner across a list of benchmark test cases.

    :param pipeline_name: Display name (e.g., 'Traditional RAG' or 'Agentic RAG').
    :param runner_fn: Callable matching (retriever, query, top_k=..., client=..., model=...) -> dict.
    :param retriever: Indexed VectorRetriever instance.
    :param benchmark_cases: List of benchmark case dicts.
    :param top_k: Number of chunks to retrieve per query.
    :param client: Optional injected genai.Client for testing or client reuse.
    :param model: Optional Gemini model name override.
    :return: Dictionary containing aggregate metrics, category breakdown, and per-case results.
    """
    if not benchmark_cases:
        return {
            "pipeline_name": pipeline_name,
            "metrics": _compute_subset_metrics([]),
            "by_category": {},
            "case_results": [],
        }

    case_results = []

    for case in benchmark_cases:
        query = case.get("query", "")
        category = case.get("category", "uncategorized")
        expected_sources = _extract_expected_sources(case)
        expected_chunks = list(case.get("expected_chunks") or [])
        key_facts = list(case.get("key_facts") or [])
        is_answerable = bool(case.get("answerable", bool(expected_sources or expected_chunks)))

        run_output = runner_fn(
            retriever,
            query,
            top_k=top_k,
            client=client,
            model=model,
        )

        retrieved_sources = run_output.get("retrieved_sources") or []
        retrieved_chunk_ids = run_output.get("retrieved_chunk_ids") or []
        attempt_history = run_output.get("attempt_history") or []
        critic_eval = run_output.get("critic_evaluation") or {}
        decision = (run_output.get("decision") or "ABSTAIN").upper()
        answer = run_output.get("answer", "")

        usage = run_output.get("usage") or {
            "generator_calls": 0,
            "critic_calls": 0,
            "refiner_calls": 0,
            "total_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        # Document-level retrieval metrics
        if is_answerable and expected_sources:
            doc_hit = 1.0 if any(src in expected_sources for src in retrieved_sources) else 0.0
            p_at_k = calculate_precision_at_k(retrieved_sources, expected_sources, k=top_k)
            rr = _calculate_multi_target_mrr(retrieved_sources, expected_sources)
        else:
            doc_hit = 0.0
            p_at_k = 0.0
            rr = 0.0

        # Chunk-level retrieval metrics
        if is_answerable and expected_chunks:
            chunk_hit = 1.0 if any(cid in expected_chunks for cid in retrieved_chunk_ids) else 0.0
            chunk_p_at_k = calculate_precision_at_k(retrieved_chunk_ids, expected_chunks, k=top_k)
            chunk_mrr = _calculate_multi_target_mrr(retrieved_chunk_ids, expected_chunks)
            chunk_recall = len(set(retrieved_chunk_ids) & set(expected_chunks)) / len(set(expected_chunks))
        else:
            chunk_hit = 0.0
            chunk_p_at_k = 0.0
            chunk_mrr = 0.0
            chunk_recall = 0.0

        # Refinement retrieval comparison (Attempt 1 vs. Final/Best Attempt)
        refinement_chunk_improved = False
        refinement_chunk_mrr_delta = 0.0
        refinement_score_delta = 0.0

        if len(attempt_history) > 1:
            first_attempt = attempt_history[0]
            first_chunks = first_attempt.get("chunk_ids") or []
            first_top_score = float(first_attempt.get("top_score", 0.0))

            final_top_score = (
                max((float(s) for s in (attempt_history[-1].get("chunk_scores") or [])), default=0.0)
            )
            refinement_score_delta = final_top_score - first_top_score

            if expected_chunks:
                first_chunk_mrr = _calculate_multi_target_mrr(first_chunks, expected_chunks)
                first_chunk_recall = len(set(first_chunks) & set(expected_chunks)) / len(set(expected_chunks))
                refinement_chunk_mrr_delta = chunk_mrr - first_chunk_mrr
                # Only count as real retrieval improvement if chunk rank or recall genuinely improved
                refinement_chunk_improved = (chunk_mrr > first_chunk_mrr) or (chunk_recall > first_chunk_recall)

        # Deterministic answer quality (independent of Critic)
        key_fact_recall = calculate_key_fact_recall(answer, key_facts) if (is_answerable and key_facts) else 0.0
        critic_feedback = str(critic_eval.get("feedback", ""))
        has_api_error = answer.startswith("API Error:") or critic_feedback.startswith("API Error:")

        case_results.append({
            "id": case.get("id", query[:30]),
            "category": category,
            "query": query,
            "answerable": is_answerable,
            "expected_sources": expected_sources,
            "expected_chunks": expected_chunks,
            "retrieved_sources": retrieved_sources,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "attempt_history": attempt_history,
            "doc_hit": doc_hit,
            "precision_at_k": p_at_k,
            "reciprocal_rank": rr,
            "chunk_hit": chunk_hit,
            "chunk_precision_at_k": chunk_p_at_k,
            "chunk_mrr": chunk_mrr,
            "chunk_recall": chunk_recall,
            "refinement_chunk_improved": refinement_chunk_improved,
            "refinement_chunk_mrr_delta": refinement_chunk_mrr_delta,
            "refinement_score_delta": refinement_score_delta,
            "decision": decision,
            "attempts": int(run_output.get("attempts", 1)),
            "refined_queries": run_output.get("refined_queries", []),
            "has_key_facts": bool(key_facts),
            "key_fact_recall": key_fact_recall,
            "critic_score": float(critic_eval.get("score", 0.0)),
            "grounded": bool(critic_eval.get("grounded", False)),
            "relevant": bool(critic_eval.get("relevant", False)),
            "api_error": has_api_error,
            "answer": answer,
            "usage": usage,
            "latency_ms": float(run_output.get("latency_ms", 0.0)),
        })

    # Category-wise breakdown
    by_category: dict[str, dict] = {}
    categories_seen = []
    for c in case_results:
        if c["category"] not in categories_seen:
            categories_seen.append(c["category"])

    for cat in categories_seen:
        cat_cases = [c for c in case_results if c["category"] == cat]
        by_category[cat] = _compute_subset_metrics(cat_cases)

    return {
        "pipeline_name": pipeline_name,
        "metrics": _compute_subset_metrics(case_results),
        "by_category": by_category,
        "case_results": case_results,
    }


def compare_pipelines(
    retriever: VectorRetriever,
    benchmark_cases: list[dict] | None = None,
    top_k: int = 2,
    max_attempts: int = 3,
    client=None,
    model: str | None = None,
    max_rpm: int = 14,
) -> dict:
    """
    Runs both Traditional (Single-Pass) RAG and Agentic RAG on the same benchmark
    dataset, reusing a single Gemini client outside per-query latency timing.
    """
    cases = DEFAULT_BENCHMARK_CASES if benchmark_cases is None else benchmark_cases

    # Reuse one shared Gemini client outside per-query timing when not injected
    shared_client = client if client is not None else create_shared_client(max_rpm=max_rpm)

    traditional_report = evaluate_pipeline(
        pipeline_name="Traditional RAG (Single-Pass)",
        runner_fn=run_traditional_rag,
        retriever=retriever,
        benchmark_cases=cases,
        top_k=top_k,
        client=shared_client,
        model=model,
    )

    def _agentic_runner(ret, q, top_k=2, client=None, model=None):
        return run_agentic_rag(
            ret,
            q,
            top_k=top_k,
            max_attempts=max_attempts,
            client=client,
            model=model,
        )

    agentic_report = evaluate_pipeline(
        pipeline_name=f"Agentic RAG (Max {max_attempts} Attempts)",
        runner_fn=_agentic_runner,
        retriever=retriever,
        benchmark_cases=cases,
        top_k=top_k,
        client=shared_client,
        model=model,
    )

    trad_m = traditional_report["metrics"]
    agent_m = agentic_report["metrics"]

    deltas = {
        "acceptance_rate_delta": agent_m["acceptance_rate"] - trad_m["acceptance_rate"],
        "grounded_rate_delta": agent_m["grounded_rate"] - trad_m["grounded_rate"],
        "avg_key_fact_recall_delta": agent_m["avg_key_fact_recall"] - trad_m["avg_key_fact_recall"],
        "avg_critic_score_delta": agent_m["avg_critic_score"] - trad_m["avg_critic_score"],
        "retrieval_hit_rate_delta": agent_m["retrieval_hit_rate"] - trad_m["retrieval_hit_rate"],
        "mrr_delta": agent_m["mrr"] - trad_m["mrr"],
        "chunk_hit_rate_delta": agent_m["chunk_hit_rate"] - trad_m["chunk_hit_rate"],
        "chunk_mrr_delta": agent_m["chunk_mrr"] - trad_m["chunk_mrr"],
        "chunk_recall_delta": agent_m["chunk_recall"] - trad_m["chunk_recall"],
        "abstention_accuracy_delta": agent_m["abstention_accuracy"] - trad_m["abstention_accuracy"],
        "p50_latency_ms_delta": agent_m["p50_latency_ms"] - trad_m["p50_latency_ms"],
        "p95_latency_ms_delta": agent_m["p95_latency_ms"] - trad_m["p95_latency_ms"],
    }

    return {
        "traditional": traditional_report,
        "agentic": agentic_report,
        "deltas": deltas,
    }


def format_comparison_report(comparison: dict) -> str:
    """Formats a detailed side-by-side comparison table between Traditional and Agentic RAG."""
    trad = comparison["traditional"]["metrics"]
    agent = comparison["agentic"]["metrics"]
    deltas = comparison["deltas"]

    lines = [
        "=" * 82,
        "MILESTONE 8: TRADITIONAL RAG vs. AGENTIC RAG BENCHMARK COMPARISON",
        "=" * 82,
        f"Cases Evaluated: {trad['total_cases']} "
        f"({trad['answerable_cases']} answerable, {trad['unanswerable_cases']} unanswerable)",
        "-" * 82,
        f"{'Metric':<34} | {'Traditional':>12} | {'Agentic':>12} | {'Delta':>12}",
        "-" * 82,
        f"{'Doc Retrieval Hit Rate':<34} | {trad['retrieval_hit_rate']:>11.1%} | {agent['retrieval_hit_rate']:>11.1%} | {deltas['retrieval_hit_rate_delta']:>+11.1%}",
        f"{'Doc MRR':<34} | {trad['mrr']:>12.4f} | {agent['mrr']:>12.4f} | {deltas['mrr_delta']:>+12.4f}",
        f"{'Chunk Hit Rate':<34} | {trad['chunk_hit_rate']:>11.1%} | {agent['chunk_hit_rate']:>11.1%} | {deltas['chunk_hit_rate_delta']:>+11.1%}",
        f"{'Chunk Precision@K':<34} | {trad['chunk_precision_at_k']:>12.4f} | {agent['chunk_precision_at_k']:>12.4f} | {agent['chunk_precision_at_k'] - trad['chunk_precision_at_k']:>+12.4f}",
        f"{'Chunk MRR':<34} | {trad['chunk_mrr']:>12.4f} | {agent['chunk_mrr']:>12.4f} | {deltas['chunk_mrr_delta']:>+12.4f}",
        f"{'Chunk Recall':<34} | {trad['chunk_recall']:>11.1%} | {agent['chunk_recall']:>11.1%} | {deltas['chunk_recall_delta']:>+11.1%}",
        "-" * 82,
        f"{'Key-Fact Recall (Reference)':<34} | {trad['avg_key_fact_recall']:>11.1%} | {agent['avg_key_fact_recall']:>11.1%} | {deltas['avg_key_fact_recall_delta']:>+11.1%}",
        f"{'Acceptance Rate (Answerable)':<34} | {trad['acceptance_rate']:>11.1%} | {agent['acceptance_rate']:>11.1%} | {deltas['acceptance_rate_delta']:>+11.1%}",
        f"{'Abstention Accuracy (Unanswerable)':<34} | {trad['abstention_accuracy']:>11.1%} | {agent['abstention_accuracy']:>11.1%} | {deltas['abstention_accuracy_delta']:>+11.1%}",
        f"{'Grounded Rate (Critic)':<34} | {trad['grounded_rate']:>11.1%} | {agent['grounded_rate']:>11.1%} | {deltas['grounded_rate_delta']:>+11.1%}",
        f"{'Average Critic Score (Separate)':<34} | {trad['avg_critic_score']:>12.2f} | {agent['avg_critic_score']:>12.2f} | {deltas['avg_critic_score_delta']:>+12.2f}",
        "-" * 82,
        f"{'Average Attempts / Query':<34} | {trad['avg_attempts']:>12.2f} | {agent['avg_attempts']:>12.2f} | {agent['avg_attempts'] - trad['avg_attempts']:>+12.2f}",
        f"{'Retry Rate':<34} | {trad['retry_rate']:>11.1%} | {agent['retry_rate']:>11.1%} | {agent['retry_rate'] - trad['retry_rate']:>+11.1%}",
        f"{'Refinement Recovery Rate':<34} | {'N/A':>12} | {agent['refinement_recovery_rate']:>11.1%} | {'':>12}",
        f"{'Refinement Chunk Improvement':<34} | {'N/A':>12} | {agent['refinement_chunk_improvement_rate']:>11.1%} | {'':>12}",
        f"{'Refinement Chunk MRR Delta':<34} | {'N/A':>12} | {agent['refinement_chunk_mrr_delta']:>+12.4f} | {'':>12}",
        "-" * 82,
        f"{'Avg Generator Calls / Query':<34} | {trad['avg_generator_calls']:>12.2f} | {agent['avg_generator_calls']:>12.2f} | {agent['avg_generator_calls'] - trad['avg_generator_calls']:>+12.2f}",
        f"{'Avg Critic Calls / Query':<34} | {trad['avg_critic_calls']:>12.2f} | {agent['avg_critic_calls']:>12.2f} | {agent['avg_critic_calls'] - trad['avg_critic_calls']:>+12.2f}",
        f"{'Avg Refiner Calls / Query':<34} | {trad['avg_refiner_calls']:>12.2f} | {agent['avg_refiner_calls']:>12.2f} | {agent['avg_refiner_calls'] - trad['avg_refiner_calls']:>+12.2f}",
        f"{'Total LLM Calls':<34} | {trad['total_llm_calls']:>12d} | {agent['total_llm_calls']:>12d} | {agent['total_llm_calls'] - trad['total_llm_calls']:>+12d}",
        f"{'Total Tokens (Prompt / Comp)':<34} | {trad['total_tokens']:>12d} | {agent['total_tokens']:>12d} | {agent['total_tokens'] - trad['total_tokens']:>+12d}",
        f"{'Avg Tokens / Query':<34} | {trad['avg_tokens_per_query']:>12.1f} | {agent['avg_tokens_per_query']:>12.1f} | {agent['avg_tokens_per_query'] - trad['avg_tokens_per_query']:>+12.1f}",
        f"{'API Error Cases':<34} | {trad['api_error_count']:>12d} | {agent['api_error_count']:>12d} | {agent['api_error_count'] - trad['api_error_count']:>+12d}",
        "-" * 82,
        f"{'Mean Latency (ms)':<34} | {trad['avg_latency_ms']:>12.1f} | {agent['avg_latency_ms']:>12.1f} | {agent['avg_latency_ms'] - trad['avg_latency_ms']:>+12.1f}",
        f"{'P50 Latency (ms)':<34} | {trad['p50_latency_ms']:>12.1f} | {agent['p50_latency_ms']:>12.1f} | {deltas['p50_latency_ms_delta']:>+12.1f}",
        f"{'P95 Latency (ms)':<34} | {trad['p95_latency_ms']:>12.1f} | {agent['p95_latency_ms']:>12.1f} | {deltas['p95_latency_ms_delta']:>+12.1f}",
        "=" * 82,
    ]

    # Category breakdown table
    trad_cats = comparison["traditional"].get("by_category") or {}
    agent_cats = comparison["agentic"].get("by_category") or {}
    if agent_cats:
        lines.append("")
        lines.append("CATEGORY-WISE BREAKDOWN (Traditional vs. Agentic)")
        lines.append("-" * 82)
        lines.append(
            f"{'Category':<16} | {'N':>3} | {'Trad Acc/Abst':>13} | {'Agent Acc/Abst':>14} | "
            f"{'Trad FactRec':>12} | {'Agent FactRec':>13}"
        )
        lines.append("-" * 82)
        for cat, ag_m in agent_cats.items():
            tr_m = trad_cats.get(cat, {})
            if ag_m["answerable_cases"] > 0:
                tr_main = tr_m.get("acceptance_rate", 0.0)
                ag_main = ag_m["acceptance_rate"]
                tr_fact = f"{tr_m.get('avg_key_fact_recall', 0.0):>11.1%}"
                ag_fact = f"{ag_m['avg_key_fact_recall']:>12.1%}"
            else:
                tr_main = tr_m.get("abstention_accuracy", 0.0)
                ag_main = ag_m["abstention_accuracy"]
                tr_fact = f"{'N/A':>12}"
                ag_fact = f"{'N/A':>13}"

            lines.append(
                f"{cat:<16} | {ag_m['total_cases']:>3} | {tr_main:>12.1%} | {ag_main:>13.1%} | "
                f"{tr_fact} | {ag_fact}"
            )
        lines.append("=" * 82)

    return "\n".join(lines)


def _build_default_retriever() -> VectorRetriever:
    """Builds and indexes the VectorRetriever from the documents/ directory."""
    from main import load_documents, chunk_text
    from vector_utils import build_vocabulary, text_to_vector

    documents = load_documents()
    all_chunks = []
    for doc_name, content in documents.items():
        for index, chunk in enumerate(chunk_text(content)):
            all_chunks.append({
                "chunk_id": f"{doc_name}_chunk_{index + 1}",
                "source_document": doc_name,
                "text": chunk,
            })

    vocabulary = build_vocabulary([c["text"] for c in all_chunks])
    for chunk in all_chunks:
        chunk["embedding"] = text_to_vector(chunk["text"], vocabulary)

    retriever = VectorRetriever(vocabulary=vocabulary)
    retriever.index_chunks(all_chunks)
    return retriever


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Milestone 8 RAG Benchmark Comparison.")
    parser.add_argument("--top-k", type=int, default=2, help="Top-K chunks per retrieval call.")
    parser.add_argument("--max-attempts", type=int, default=3, help="Max attempts for Agentic RAG.")
    parser.add_argument("--rpm", type=int, default=14, help="Max requests per minute for rate pacing (0 = disabled).")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of benchmark cases (0 = all).")
    parser.add_argument("--output-json", type=str, default="", help="Optional path to save full JSON results.")
    args = parser.parse_args()

    retriever = _build_default_retriever()
    cases = BENCHMARK_DATASET[:args.limit] if args.limit > 0 else BENCHMARK_DATASET
    comparison = compare_pipelines(
        retriever=retriever,
        benchmark_cases=cases,
        top_k=args.top_k,
        max_attempts=args.max_attempts,
        max_rpm=args.rpm,
    )
    print(format_comparison_report(comparison))

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2)
        print(f"\nSaved full benchmark results to {args.output_json}")
