import time
from dataclasses import dataclass, field


@dataclass
class RetrievalMetrics:
    config_name: str
    question: str
    correct_passage_id: str

    retrieved_passage_ids: list[str] = field(default_factory=list)

    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    mrr: float = 0.0

    retrieval_time_ms: float = 0.0
    rerank_time_ms: float = 0.0
    total_time_ms: float = 0.0

    failure_mode: str = "none"  # none | retrieval_miss | rank_too_low | reranker_flip


def compute_metrics(
    config_name: str,
    question: str,
    correct_passage_id: str,
    pipeline_output: dict,
) -> RetrievalMetrics:
    results = pipeline_output["results"]
    retrieved_ids = [r["passage_id"] for r in results]

    metrics = RetrievalMetrics(
        config_name=config_name,
        question=question,
        correct_passage_id=correct_passage_id,
        retrieved_passage_ids=retrieved_ids,
        retrieval_time_ms=pipeline_output["retrieval_time_ms"],
        rerank_time_ms=pipeline_output["rerank_time_ms"],
        total_time_ms=pipeline_output["total_time_ms"],
    )

    # Recall@k
    metrics.recall_at_1 = 1.0 if correct_passage_id in retrieved_ids[:1] else 0.0
    metrics.recall_at_3 = 1.0 if correct_passage_id in retrieved_ids[:3] else 0.0
    metrics.recall_at_5 = 1.0 if correct_passage_id in retrieved_ids[:5] else 0.0

    # MRR — reciprocal rank of first correct result
    for rank, pid in enumerate(retrieved_ids, start=1):
        if pid == correct_passage_id:
            metrics.mrr = 1.0 / rank
            break

    # Failure mode classification
    if metrics.recall_at_5 == 0.0:
        metrics.failure_mode = "retrieval_miss"
    elif metrics.recall_at_1 == 0.0 and metrics.recall_at_3 == 1.0:
        metrics.failure_mode = "rank_too_low"
    elif metrics.recall_at_1 == 0.0 and metrics.recall_at_5 == 1.0:
        metrics.failure_mode = "rank_too_low"
    else:
        metrics.failure_mode = "none"

    # Detect reranker flip — correct was in top-3 before reranking but dropped after
    if pipeline_output.get("pre_rerank_results"):
        pre_ids = [r["passage_id"] for r in pipeline_output["pre_rerank_results"][:3]]
        post_ids = retrieved_ids[:3]
        if correct_passage_id in pre_ids and correct_passage_id not in post_ids:
            metrics.failure_mode = "reranker_flip"

    return metrics


def aggregate_metrics(all_metrics: list[RetrievalMetrics]) -> dict:
    if not all_metrics:
        return {}

    n = len(all_metrics)

    failure_counts = {}
    for m in all_metrics:
        failure_counts[m.failure_mode] = failure_counts.get(m.failure_mode, 0) + 1

    return {
        "total_queries": n,
        "recall_at_1": round(sum(m.recall_at_1 for m in all_metrics) / n, 4),
        "recall_at_3": round(sum(m.recall_at_3 for m in all_metrics) / n, 4),
        "recall_at_5": round(sum(m.recall_at_5 for m in all_metrics) / n, 4),
        "mrr": round(sum(m.mrr for m in all_metrics) / n, 4),
        "avg_retrieval_ms": round(sum(m.retrieval_time_ms for m in all_metrics) / n, 2),
        "avg_rerank_ms": round(sum(m.rerank_time_ms for m in all_metrics) / n, 2),
        "avg_total_ms": round(sum(m.total_time_ms for m in all_metrics) / n, 2),
        "failure_modes": failure_counts,
    }