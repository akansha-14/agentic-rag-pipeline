"""
evaluator.py
------------
Module responsible for Milestone 8: Evaluation & Benchmarking.
Provides structured end-to-end evaluation for both:
- Traditional (Single-Pass) RAG: Retrieve -> Context -> Generate -> Critic
- Agentic RAG: Multi-attempt Retrieve -> Context -> Generate -> Critic -> Refine Loop

Computes retrieval metrics (Hit Rate, Precision@K, MRR) and generation/agentic
metrics (Grounded Rate, Acceptance Rate, Abstention Accuracy, Average Critic Score,
Average Attempts, and Latency), plus a side-by-side comparison report.
"""

import time
from context_builder import build_context
from generator import generate_answer
from critic import evaluate_answer
from retriever import VectorRetriever, calculate_precision_at_k, calculate_reciprocal_rank
from agent.agent_loop import run_agent_loop


DEFAULT_BENCHMARK_CASES = [
    {
        "id": "case_1_retrieval_types",
        "query": "What is the difference between keyword retrieval and semantic retrieval?",
        "expected_source": "semantic_and_keyword_retrieval.txt",
        "answerable": True,
    },
    {
        "id": "case_2_vector_metrics",
        "query": "Which vector similarity metrics measure how closely related two embeddings are?",
        "expected_source": "embeddings_and_vector_similarity.txt",
        "answerable": True,
    },
    {
        "id": "case_3_eval_metrics",
        "query": "What do Precision@K, Recall@K, and Mean Reciprocal Rank measure?",
        "expected_source": "retrieval_evaluation_metrics.txt",
        "answerable": True,
    },
    {
        "id": "case_4_out_of_domain",
        "query": "xylophone quantum dinosaur pterodactyl",
        "expected_source": None,
        "answerable": False,
    },
]


def _extract_best_critic(result: dict) -> dict:
    """Safely extracts the critic evaluation dictionary from an agent loop result."""
    trace = result.get("execution_trace") or []
    if trace:
        return trace[-1].get("critic_evaluation") or {}
    best = result.get("best_candidate") or {}
    return best.get("critic_evaluation") or {}


def _extract_agent_retrieved_sources(result: dict) -> list[str]:
    """Extracts retrieved source documents from the final or best agent attempt."""
    trace = result.get("execution_trace") or []
    if not trace:
        return []
    last_chunks = trace[-1].get("retrieved_chunks") or []
    return [c.get("source_document", "") for c in last_chunks if c.get("source_document")]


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

    retrieved_chunks = retriever.retrieve(query, top_k=top_k, score_threshold=0.0)
    retrieved_sources = [c["source_document"] for c in retrieved_chunks if c.get("source_document")]
    context = build_context(retrieved_chunks)
    answer = generate_answer(question=query, context=context, client=client, model=model)
    critic_eval = evaluate_answer(
        question=query,
        context=context,
        answer=answer,
        client=client,
        model=model,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    raw_decision = (critic_eval.get("decision") or "abstain").upper()

    return {
        "query": query,
        "answer": answer,
        "decision": raw_decision,
        "attempts": 1,
        "refined_queries": [],
        "retrieved_sources": retrieved_sources,
        "critic_evaluation": critic_eval,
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

    agent_result = run_agent_loop(
        retriever=retriever,
        query=query,
        top_k=top_k,
        max_attempts=max_attempts,
        client=client,
        model=model,
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    # If accepted, prefer the best/final critic evaluation
    if agent_result.get("decision") == "ACCEPT" and agent_result.get("best_candidate"):
        critic_eval = agent_result["best_candidate"].get("critic_evaluation") or _extract_best_critic(agent_result)
        best_chunks = agent_result["best_candidate"].get("retrieved_chunks") or []
        retrieved_sources = [c.get("source_document", "") for c in best_chunks if c.get("source_document")]
    else:
        critic_eval = _extract_best_critic(agent_result)
        retrieved_sources = _extract_agent_retrieved_sources(agent_result)

    return {
        "query": query,
        "answer": agent_result.get("final_answer", ""),
        "decision": (agent_result.get("decision") or "ABSTAIN").upper(),
        "attempts": int(agent_result.get("total_attempts", 0)),
        "refined_queries": _extract_refined_queries(agent_result),
        "retrieved_sources": retrieved_sources,
        "critic_evaluation": critic_eval,
        "latency_ms": elapsed_ms,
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
    :param benchmark_cases: List of benchmark case dicts with 'query', 'expected_source', 'answerable'.
    :param top_k: Number of chunks to retrieve per query.
    :param client: Optional injected genai.Client for testing.
    :param model: Optional Gemini model name override.
    :return: Dictionary containing aggregate metrics and per-case results.
    """
    if not benchmark_cases:
        return {
            "pipeline_name": pipeline_name,
            "metrics": {
                "total_cases": 0,
                "answerable_cases": 0,
                "unanswerable_cases": 0,
                "retrieval_hit_rate": 0.0,
                "avg_precision_at_k": 0.0,
                "mrr": 0.0,
                "grounded_rate": 0.0,
                "relevance_rate": 0.0,
                "acceptance_rate": 0.0,
                "abstention_accuracy": 0.0,
                "avg_critic_score": 0.0,
                "avg_attempts": 0.0,
                "avg_latency_ms": 0.0,
            },
            "case_results": [],
        }

    case_results = []
    answerable_hits = []
    precision_scores = []
    reciprocal_ranks = []
    acceptance_outcomes = []
    abstention_outcomes = []
    grounded_flags = []
    relevant_flags = []
    critic_scores = []
    attempt_counts = []
    latencies = []

    for case in benchmark_cases:
        query = case.get("query", "")
        expected_source = case.get("expected_source")
        is_answerable = bool(case.get("answerable", expected_source is not None))

        run_output = runner_fn(
            retriever,
            query,
            top_k=top_k,
            client=client,
            model=model,
        )

        retrieved_sources = run_output.get("retrieved_sources") or []
        critic_eval = run_output.get("critic_evaluation") or {}
        decision = (run_output.get("decision") or "ABSTAIN").upper()

        grounded_flags.append(1.0 if critic_eval.get("grounded") else 0.0)
        relevant_flags.append(1.0 if critic_eval.get("relevant") else 0.0)
        critic_scores.append(float(critic_eval.get("score", 0.0)))
        attempt_counts.append(int(run_output.get("attempts", 1)))
        latencies.append(float(run_output.get("latency_ms", 0.0)))

        if is_answerable and expected_source:
            hit = 1.0 if expected_source in retrieved_sources else 0.0
            p_at_k = calculate_precision_at_k(retrieved_sources, [expected_source], k=top_k)
            rr = calculate_reciprocal_rank(retrieved_sources, expected_source)

            answerable_hits.append(hit)
            precision_scores.append(p_at_k)
            reciprocal_ranks.append(rr)
            acceptance_outcomes.append(1.0 if decision == "ACCEPT" else 0.0)
        else:
            p_at_k = 0.0
            rr = 0.0
            abstention_outcomes.append(1.0 if decision == "ABSTAIN" else 0.0)

        case_results.append({
            "id": case.get("id", query[:30]),
            "query": query,
            "answerable": is_answerable,
            "expected_source": expected_source,
            "retrieved_sources": retrieved_sources,
            "precision_at_k": p_at_k,
            "reciprocal_rank": rr,
            "decision": decision,
            "attempts": run_output.get("attempts", 1),
            "refined_queries": run_output.get("refined_queries", []),
            "critic_score": float(critic_eval.get("score", 0.0)),
            "grounded": bool(critic_eval.get("grounded", False)),
            "relevant": bool(critic_eval.get("relevant", False)),
            "answer": run_output.get("answer", ""),
            "latency_ms": float(run_output.get("latency_ms", 0.0)),
        })

    total = len(case_results)
    metrics = {
        "total_cases": total,
        "answerable_cases": len(answerable_hits),
        "unanswerable_cases": len(abstention_outcomes),
        "retrieval_hit_rate": sum(answerable_hits) / len(answerable_hits) if answerable_hits else 0.0,
        "avg_precision_at_k": sum(precision_scores) / len(precision_scores) if precision_scores else 0.0,
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "grounded_rate": sum(grounded_flags) / total,
        "relevance_rate": sum(relevant_flags) / total,
        "acceptance_rate": sum(acceptance_outcomes) / len(acceptance_outcomes) if acceptance_outcomes else 0.0,
        "abstention_accuracy": sum(abstention_outcomes) / len(abstention_outcomes) if abstention_outcomes else 0.0,
        "avg_critic_score": sum(critic_scores) / total,
        "avg_attempts": sum(attempt_counts) / total,
        "avg_latency_ms": sum(latencies) / total,
    }

    return {
        "pipeline_name": pipeline_name,
        "metrics": metrics,
        "case_results": case_results,
    }


def compare_pipelines(
    retriever: VectorRetriever,
    benchmark_cases: list[dict] | None = None,
    top_k: int = 2,
    max_attempts: int = 3,
    client=None,
    model: str | None = None,
) -> dict:
    """
    Runs both Traditional (Single-Pass) RAG and Agentic RAG on the same benchmark
    dataset and computes metric deltas between them.
    """
    cases = DEFAULT_BENCHMARK_CASES if benchmark_cases is None else benchmark_cases

    traditional_report = evaluate_pipeline(
        pipeline_name="Traditional RAG (Single-Pass)",
        runner_fn=run_traditional_rag,
        retriever=retriever,
        benchmark_cases=cases,
        top_k=top_k,
        client=client,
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
        client=client,
        model=model,
    )

    trad_m = traditional_report["metrics"]
    agent_m = agentic_report["metrics"]

    deltas = {
        "acceptance_rate_delta": agent_m["acceptance_rate"] - trad_m["acceptance_rate"],
        "grounded_rate_delta": agent_m["grounded_rate"] - trad_m["grounded_rate"],
        "avg_critic_score_delta": agent_m["avg_critic_score"] - trad_m["avg_critic_score"],
        "retrieval_hit_rate_delta": agent_m["retrieval_hit_rate"] - trad_m["retrieval_hit_rate"],
        "mrr_delta": agent_m["mrr"] - trad_m["mrr"],
        "abstention_accuracy_delta": agent_m["abstention_accuracy"] - trad_m["abstention_accuracy"],
    }

    return {
        "traditional": traditional_report,
        "agentic": agentic_report,
        "deltas": deltas,
    }


def format_comparison_report(comparison: dict) -> str:
    """Formats a side-by-side comparison table between Traditional and Agentic RAG."""
    trad = comparison["traditional"]["metrics"]
    agent = comparison["agentic"]["metrics"]
    deltas = comparison["deltas"]

    lines = [
        "=" * 78,
        "MILESTONE 8: TRADITIONAL RAG vs. AGENTIC RAG BENCHMARK COMPARISON",
        "=" * 78,
        f"Cases Evaluated: {trad['total_cases']} "
        f"({trad['answerable_cases']} answerable, {trad['unanswerable_cases']} unanswerable)",
        "-" * 78,
        f"{'Metric':<30} | {'Traditional':>12} | {'Agentic':>12} | {'Delta':>12}",
        "-" * 78,
        f"{'Retrieval Hit Rate':<30} | {trad['retrieval_hit_rate']:>11.1%} | {agent['retrieval_hit_rate']:>11.1%} | {deltas['retrieval_hit_rate_delta']:>+11.1%}",
        f"{'Mean Reciprocal Rank (MRR)':<30} | {trad['mrr']:>12.4f} | {agent['mrr']:>12.4f} | {deltas['mrr_delta']:>+12.4f}",
        f"{'Grounded Rate':<30} | {trad['grounded_rate']:>11.1%} | {agent['grounded_rate']:>11.1%} | {deltas['grounded_rate_delta']:>+11.1%}",
        f"{'Acceptance Rate (Answerable)':<30} | {trad['acceptance_rate']:>11.1%} | {agent['acceptance_rate']:>11.1%} | {deltas['acceptance_rate_delta']:>+11.1%}",
        f"{'Abstention Accuracy (OOD)':<30} | {trad['abstention_accuracy']:>11.1%} | {agent['abstention_accuracy']:>11.1%} | {deltas['abstention_accuracy_delta']:>+11.1%}",
        f"{'Average Critic Score':<30} | {trad['avg_critic_score']:>12.2f} | {agent['avg_critic_score']:>12.2f} | {deltas['avg_critic_score_delta']:>+12.2f}",
        f"{'Average Attempts / Query':<30} | {trad['avg_attempts']:>12.2f} | {agent['avg_attempts']:>12.2f} | {agent['avg_attempts'] - trad['avg_attempts']:>+12.2f}",
        f"{'Average Latency (ms)':<30} | {trad['avg_latency_ms']:>12.1f} | {agent['avg_latency_ms']:>12.1f} | {agent['avg_latency_ms'] - trad['avg_latency_ms']:>+12.1f}",
        "=" * 78,
    ]
    return "\n".join(lines)
