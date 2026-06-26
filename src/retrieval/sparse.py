import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi
from src.chunking.fixed import Chunk


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class SparseRetriever:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.bm25 = None

    def index(self, chunks: list[Chunk]) -> None:
        """Build BM25 index from chunks."""
        print(f"[Sparse] Indexing {len(chunks)} chunks...")
        self.chunks = chunks
        tokenized = [_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        print(f"[Sparse] Indexing complete.")

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve top_k chunks using BM25."""
        if self.bm25 is None:
            raise RuntimeError("BM25 index not built. Call index() first.")

        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Get top_k indices sorted by score
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        retrieved = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            retrieved.append({
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "passage_id": chunk.passage_id,
                "chunk_index": chunk.chunk_index,
                "score": float(scores[idx]),
                "retrieval_method": "sparse"
            })

        return retrieved

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"chunks": self.chunks, "bm25": self.bm25}, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.bm25 = data["bm25"]