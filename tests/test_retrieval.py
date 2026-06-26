import sys
sys.path.append(".")

from src.chunking import get_chunker
from src.embeddings.encoder import Encoder
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import SparseRetriever
from src.retrieval.hybrid import HybridRetriever

# Sample passages
PASSAGES = {
    "p001": "The Norman Conquest of England in 1066 was led by William the Conqueror. The Battle of Hastings defeated King Harold II. Norman French became the court language.",
    "p002": "The Python programming language was created by Guido van Rossum. It emphasizes code readability and simplicity. Python supports multiple programming paradigms.",
    "p003": "Photosynthesis is the process by which plants convert sunlight into glucose. Chlorophyll absorbs light energy. Oxygen is released as a byproduct.",
}

QUERY = "Who led the Norman Conquest?"
CORRECT_PASSAGE_ID = "p001"


def run_test():
    # 1. Chunk passages
    chunker = get_chunker("recursive")
    all_chunks = []
    for pid, text in PASSAGES.items():
        chunks = chunker(pid, text)
        all_chunks.extend(chunks)
    print(f"Total chunks: {len(all_chunks)}")

    # 2. Dense retrieval
    encoder = Encoder("minilm")
    dense = DenseRetriever(encoder, collection_name="test_collection")
    dense.reset()
    dense.index(all_chunks)

    dense_results = dense.retrieve(QUERY, top_k=3)
    print(f"\n[Dense] Top results for: '{QUERY}'")
    for r in dense_results:
        print(f"  passage_id={r['passage_id']} score={r['score']:.4f} | {r['text'][:60]}...")

    # 3. Sparse retrieval
    sparse = SparseRetriever()
    sparse.index(all_chunks)

    sparse_results = sparse.retrieve(QUERY, top_k=3)
    print(f"\n[Sparse] Top results for: '{QUERY}'")
    for r in sparse_results:
        print(f"  passage_id={r['passage_id']} score={r['score']:.4f} | {r['text'][:60]}...")

    # 4. Hybrid retrieval
    hybrid = HybridRetriever(dense, sparse, alpha=0.5)
    hybrid_results = hybrid.retrieve(QUERY, top_k=3)
    print(f"\n[Hybrid] Top results for: '{QUERY}'")
    for r in hybrid_results:
        print(f"  passage_id={r['passage_id']} score={r['score']:.4f} | {r['text'][:60]}...")

    # 5. Check correctness
    print(f"\n[Check] Correct passage: {CORRECT_PASSAGE_ID}")
    for method, results in [("Dense", dense_results), ("Sparse", sparse_results), ("Hybrid", hybrid_results)]:
        top1 = results[0]["passage_id"] if results else None
        print(f"  {method} top-1 correct: {top1 == CORRECT_PASSAGE_ID}")


if __name__ == "__main__":
    run_test()