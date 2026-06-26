import time
import sys
sys.path.append(".")

from src.chunking import get_chunker
from src.embeddings.encoder import Encoder
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.reranking.cross_encoder import Reranker
from src.pipeline.config import PipelineConfig


class PipelineRunner:
    def __init__(self, config: PipelineConfig, passages: dict[str, str]):
        """
        passages: dict of {passage_id: text}
        """
        self.config = config
        self.passages = passages
        self.chunks = []
        self.dense = None
        self.sparse = None
        self.retriever = None
        self.reranker = None
        self._built = False

    def build(self) -> None:
        """Chunk all passages and build indexes."""
        print(f"\n[Runner] Building pipeline: {self.config.name}")

        # 1. Chunk
        chunker = get_chunker(self.config.chunker)
        for pid, text in self.passages.items():
            chunks = chunker(
                pid, text,
                chunk_size=self.config.chunk_size,
                overlap=self.config.chunk_overlap
            ) if self.config.chunker in ["fixed", "fixed_overlap"] else chunker(pid, text)
            self.chunks.extend(chunks)

        print(f"[Runner] Total chunks: {len(self.chunks)}")

        # 2. Build retrievers
        encoder = Encoder(self.config.embedding_model)
        collection_name = f"rag_{self.config.name}"

        self.dense = DenseRetriever(encoder, collection_name=collection_name)
        self.dense.reset()
        self.dense.index(self.chunks, show_progress=False)

        self.sparse = SparseRetriever()
        self.sparse.index(self.chunks)

        # 3. Select retriever
        if self.config.retrieval_method == "dense":
            self.retriever = self.dense
        elif self.config.retrieval_method == "sparse":
            self.retriever = self.sparse
        elif self.config.retrieval_method == "hybrid":
            self.retriever = HybridRetriever(self.dense, self.sparse, alpha=self.config.hybrid_alpha)

        # 4. Reranker
        if self.config.use_reranker:
            self.reranker = Reranker()

        self._built = True
        print(f"[Runner] Pipeline ready.")

    def query(self, question: str) -> dict:
        """Run a single query through the pipeline. Returns timing + results."""
        if not self._built:
            raise RuntimeError("Call build() before query()")

        # Retrieval
        t0 = time.perf_counter()
        results = self.retriever.retrieve(question, top_k=self.config.top_k)
        retrieval_time = time.perf_counter() - t0

        # Reranking
        rerank_time = 0.0
        if self.reranker:
            t1 = time.perf_counter()
            results = self.reranker.rerank(question, results, top_k=self.config.top_k)
            rerank_time = time.perf_counter() - t1

        return {
            "question": question,
            "results": results,
            "retrieval_time_ms": round(retrieval_time * 1000, 2),
            "rerank_time_ms": round(rerank_time * 1000, 2),
            "total_time_ms": round((retrieval_time + rerank_time) * 1000, 2),
            "config": self.config.name,
        }