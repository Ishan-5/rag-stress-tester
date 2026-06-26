from dataclasses import dataclass, field


@dataclass
class PipelineConfig:
    # Unique name for this config — used in results logging
    name: str

    # Chunking
    chunker: str = "recursive"           # fixed | fixed_overlap | recursive | semantic
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Embedding
    embedding_model: str = "minilm"      # minilm | bge | gte

    # Retrieval
    retrieval_method: str = "hybrid"     # dense | sparse | hybrid
    hybrid_alpha: float = 0.5            # only used when retrieval_method=hybrid
    top_k: int = 5

    # Reranking
    use_reranker: bool = False

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "chunker": self.chunker,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model,
            "retrieval_method": self.retrieval_method,
            "hybrid_alpha": self.hybrid_alpha,
            "top_k": self.top_k,
            "use_reranker": self.use_reranker,
        }


# Predefined configs for experiments
EXPERIMENT_CONFIGS = [
    PipelineConfig(name="fixed_minilm_dense",        chunker="fixed",        embedding_model="minilm", retrieval_method="dense",  use_reranker=False),
    PipelineConfig(name="fixed_minilm_sparse",       chunker="fixed",        embedding_model="minilm", retrieval_method="sparse", use_reranker=False),
    PipelineConfig(name="fixed_minilm_hybrid",       chunker="fixed",        embedding_model="minilm", retrieval_method="hybrid", use_reranker=False),
    PipelineConfig(name="fixed_minilm_hybrid_rr",    chunker="fixed",        embedding_model="minilm", retrieval_method="hybrid", use_reranker=True),

    PipelineConfig(name="overlap_bge_dense",         chunker="fixed_overlap", embedding_model="bge",   retrieval_method="dense",  use_reranker=False),
    PipelineConfig(name="overlap_bge_hybrid",        chunker="fixed_overlap", embedding_model="bge",   retrieval_method="hybrid", use_reranker=False),
    PipelineConfig(name="overlap_bge_hybrid_rr",     chunker="fixed_overlap", embedding_model="bge",   retrieval_method="hybrid", use_reranker=True),

    PipelineConfig(name="recursive_gte_dense",       chunker="recursive",    embedding_model="gte",    retrieval_method="dense",  use_reranker=False),
    PipelineConfig(name="recursive_gte_hybrid",      chunker="recursive",    embedding_model="gte",    retrieval_method="hybrid", use_reranker=False),
    PipelineConfig(name="recursive_gte_hybrid_rr",   chunker="recursive",    embedding_model="gte",    retrieval_method="hybrid", use_reranker=True),

    PipelineConfig(name="semantic_minilm_dense",     chunker="semantic",     embedding_model="minilm", retrieval_method="dense",  use_reranker=False),
    PipelineConfig(name="semantic_bge_hybrid",       chunker="semantic",     embedding_model="bge",    retrieval_method="hybrid", use_reranker=False),
    PipelineConfig(name="semantic_bge_hybrid_rr",    chunker="semantic",     embedding_model="bge",    retrieval_method="hybrid", use_reranker=True),
]