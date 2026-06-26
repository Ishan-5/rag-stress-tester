from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever


def _normalize_scores(results: list[dict]) -> list[dict]:
    """Min-max normalize scores to [0, 1]."""
    if not results:
        return results
    scores = [r["score"] for r in results]
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        return results
    for r in results:
        r["score"] = (r["score"] - min_s) / (max_s - min_s)
    return results


class HybridRetriever:
    def __init__(self, dense: DenseRetriever, sparse: SparseRetriever, alpha: float = 0.5):
        """
        alpha controls the blend:
        alpha=1.0 → pure dense
        alpha=0.0 → pure sparse
        alpha=0.5 → equal blend (default)
        """
        self.dense = dense
        self.sparse = sparse
        self.alpha = alpha

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        dense_results = self.dense.retrieve(query, top_k=top_k * 2)
        sparse_results = self.sparse.retrieve(query, top_k=top_k * 2)

        # Normalize scores independently
        dense_results = _normalize_scores(dense_results)
        sparse_results = _normalize_scores(sparse_results)

        # Merge by chunk_id
        scores: dict[str, dict] = {}

        for r in dense_results:
            cid = r["chunk_id"]
            scores[cid] = {**r, "score": self.alpha * r["score"], "retrieval_method": "hybrid"}

        for r in sparse_results:
            cid = r["chunk_id"]
            if cid in scores:
                scores[cid]["score"] += (1 - self.alpha) * r["score"]
            else:
                scores[cid] = {**r, "score": (1 - self.alpha) * r["score"], "retrieval_method": "hybrid"}

        # Sort and return top_k
        merged = sorted(scores.values(), key=lambda x: x["score"], reverse=True)
        return merged[:top_k]