import torch
from sentence_transformers import CrossEncoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        print(f"[Reranker] Loading {model_name}...")
        self.model = CrossEncoder(model_name, device=DEVICE)
        print(f"[Reranker] Ready on {DEVICE}.")

    def rerank(self, query: str, results: list[dict], top_k: int = 5) -> list[dict]:
        """
        Takes retrieved results, scores each (query, chunk) pair,
        returns reranked top_k results with reranker scores.
        """
        if not results:
            return results

        pairs = [(query, r["text"]) for r in results]
        scores = self.model.predict(pairs)

        for i, r in enumerate(results):
            r["reranker_score"] = float(scores[i])
            r["original_rank"] = i  # track where it was before reranking

        reranked = sorted(results, key=lambda x: x["reranker_score"], reverse=True)

        # Flag rank changes — this is data for failure analysis later
        for new_rank, r in enumerate(reranked):
            r["rank_change"] = r["original_rank"] - new_rank  # positive = moved up

        return reranked[:top_k]