from .fixed import Chunk

SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]


def recursive_chunk(passage_id: str, text: str, chunk_size: int = 512, overlap: int = 50) -> list[Chunk]:
    """
    Tries to split on paragraph breaks first, then sentences,
    then words, then characters — whichever keeps chunks under chunk_size.
    """
    raw_chunks = _split_recursive(text, chunk_size, overlap, SEPARATORS)

    return [
        Chunk(
            chunk_id=f"{passage_id}_chunk_{i}",
            passage_id=passage_id,
            text=chunk.strip(),
            start_char=text.find(chunk.strip()),
            end_char=text.find(chunk.strip()) + len(chunk.strip()),
            chunk_index=i
        )
        for i, chunk in enumerate(raw_chunks)
        if chunk.strip()
    ]


def _split_recursive(text: str, chunk_size: int, overlap: int, separators: list[str]) -> list[str]:
    if not separators:
        return _split_by_size(text, chunk_size, overlap)

    separator = separators[0]
    remaining_separators = separators[1:]

    splits = text.split(separator) if separator else list(text)

    chunks = []
    current = ""

    for split in splits:
        candidate = current + (separator if current else "") + split

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                # carry overlap forward
                overlap_text = current[-overlap:] if overlap else ""
                current = overlap_text + (separator if overlap_text else "") + split
            else:
                # single split is already too big, recurse with next separator
                sub_chunks = _split_recursive(split, chunk_size, overlap, remaining_separators)
                chunks.extend(sub_chunks)
                current = ""

    if current:
        chunks.append(current)

    return chunks


def _split_by_size(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks