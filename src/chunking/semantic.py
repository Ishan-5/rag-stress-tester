import nltk
import numpy as np
from sentence_transformers import SentenceTransformer
from .fixed import Chunk

# Download punkt tokenizer once
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Load a lightweight model for similarity — same model you'll use for embeddings
_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def semantic_chunk(
    passage_id: str,
    text: str,
    similarity_threshold: float = 0.5,
    max_chunk_size: int = 512
) -> list[Chunk]:
    """
    Splits text at sentence boundaries where semantic similarity
    between adjacent sentences drops below threshold.
    Groups semantically similar consecutive sentences into one chunk.
    """
    sentences = nltk.sent_tokenize(text)

    if len(sentences) <= 1:
        return [Chunk(
            chunk_id=f"{passage_id}_chunk_0",
            passage_id=passage_id,
            text=text.strip(),
            start_char=0,
            end_char=len(text),
            chunk_index=0
        )]

    model = _get_model()
    embeddings = model.encode(sentences, show_progress_bar=False)

    # Compute cosine similarity between adjacent sentences
    similarities = []
    for i in range(len(embeddings) - 1):
        a = embeddings[i]
        b = embeddings[i + 1]
        sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        similarities.append(sim)

    # Split where similarity drops below threshold
    groups = []
    current_group = [sentences[0]]

    for i, sim in enumerate(similarities):
        next_sentence = sentences[i + 1]
        candidate = " ".join(current_group + [next_sentence])

        if sim >= similarity_threshold and len(candidate) <= max_chunk_size:
            current_group.append(next_sentence)
        else:
            groups.append(" ".join(current_group))
            current_group = [next_sentence]

    if current_group:
        groups.append(" ".join(current_group))

    # Build Chunk objects
    chunks = []
    search_start = 0
    for i, group_text in enumerate(groups):
        start = text.find(group_text, search_start)
        if start == -1:
            start = search_start
        end = start + len(group_text)
        chunks.append(Chunk(
            chunk_id=f"{passage_id}_chunk_{i}",
            passage_id=passage_id,
            text=group_text.strip(),
            start_char=start,
            end_char=end,
            chunk_index=i
        ))
        search_start = end

    return chunks