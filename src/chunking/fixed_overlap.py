from .fixed import Chunk, fixed_chunk


def fixed_overlap_chunk(passage_id: str, text: str, chunk_size: int = 512, overlap: int = 50) -> list[Chunk]:
    """
    Fixed size chunking with overlap.
    Reuses fixed_chunk with overlap parameter set.
    """
    return fixed_chunk(passage_id, text, chunk_size=chunk_size, overlap=overlap)