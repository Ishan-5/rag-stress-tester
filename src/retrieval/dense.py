import chromadb
from chromadb.config import Settings
from pathlib import Path
from src.chunking.fixed import Chunk
from src.embeddings.encoder import Encoder


class DenseRetriever:
    def __init__(self, encoder: Encoder, collection_name: str, persist_dir: str = "results/chroma"):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        self.encoder = encoder
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def index(self, chunks: list[Chunk], batch_size: int = 100, show_progress: bool = True) -> None:
        """Embed and store chunks in ChromaDB."""
        if show_progress:
            print(f"[Dense] Indexing {len(chunks)} chunks into '{self.collection_name}'...")

        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.text for c in batch]
            ids = [c.chunk_id for c in batch]
            metadatas = [{"passage_id": c.passage_id, "chunk_index": c.chunk_index} for c in batch]

            embeddings = self.encoder.encode(texts)

            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )

            if show_progress:
                print(f"  Indexed {min(i + batch_size, len(chunks))}/{len(chunks)}")

        if show_progress:
            print(f"[Dense] Indexing complete.")

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve top_k chunks for a query."""
        query_embedding = self.encoder.encode_query(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved = []
        for j in range(len(results["ids"][0])):
            retrieved.append({
                "chunk_id": results["ids"][0][j],
                "text": results["documents"][0][j],
                "passage_id": results["metadatas"][0][j]["passage_id"],
                "chunk_index": results["metadatas"][0][j]["chunk_index"],
                "score": 1 - results["distances"][0][j],  # convert distance to similarity
                "retrieval_method": "dense"
            })

        return retrieved

    def reset(self) -> None:
        """Delete and recreate collection — use when re-indexing."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"[Dense] Collection '{self.collection_name}' reset.")