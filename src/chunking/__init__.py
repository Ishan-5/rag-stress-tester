from .fixed import fixed_chunk, Chunk
from .fixed_overlap import fixed_overlap_chunk
from .recursive import recursive_chunk
from .semantic import semantic_chunk

CHUNKERS = {
    "fixed": fixed_chunk,
    "fixed_overlap": fixed_overlap_chunk,
    "recursive": recursive_chunk,
    "semantic": semantic_chunk,
}


def get_chunker(name: str):
    if name not in CHUNKERS:
        raise ValueError(f"Unknown chunker: {name}. Choose from {list(CHUNKERS.keys())}")
    return CHUNKERS[name]