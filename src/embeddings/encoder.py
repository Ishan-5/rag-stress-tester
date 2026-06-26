import torch
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass

# Check if GPU available
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[Encoder] Using device: {DEVICE}")

AVAILABLE_MODELS = {
    "minilm": "all-MiniLM-L6-v2",
    "bge": "BAAI/bge-base-en-v1.5",
    "gte": "thenlper/gte-base",
}


@dataclass
class EmbeddingResult:
    model_name: str
    embeddings: list
    texts: list


class Encoder:
    def __init__(self, model_name: str = "minilm"):
        if model_name not in AVAILABLE_MODELS:
            raise ValueError(f"Unknown model: {model_name}. Choose from {list(AVAILABLE_MODELS.keys())}")

        self.model_name = model_name
        self.model_path = AVAILABLE_MODELS[model_name]
        print(f"[Encoder] Loading {self.model_path}...")
        self.model = SentenceTransformer(self.model_path, device=DEVICE)
        print(f"[Encoder] Ready.")

    def encode(self, texts: list[str], batch_size: int = 64, show_progress: bool = False) -> list:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # important for cosine similarity
        )
        return embeddings.tolist()

    def encode_query(self, query: str) -> list:
        """Single query encoding — BGE needs a prefix for queries."""
        if self.model_name == "bge":
            query = f"Represent this sentence for searching relevant passages: {query}"
        return self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).tolist()