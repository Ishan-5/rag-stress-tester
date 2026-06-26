from dataclasses import dataclass


@dataclass
class Chunk:
    chunk_id: str
    passage_id: str
    text: str
    start_char: int
    end_char: int
    chunk_index: int


def fixed_chunk(passage_id: str, text: str, chunk_size: int = 512, overlap: int = 0) -> list[Chunk]:
    """
    Splits text into fixed character-length chunks with optional overlap.
    No overlap by default.
    """
    chunks = []
    start = 0
    index = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(Chunk(
                chunk_id=f"{passage_id}_chunk_{index}",
                passage_id=passage_id,
                text=chunk_text,
                start_char=start,
                end_char=end,
                chunk_index=index
            ))
            index += 1

        # Move forward by chunk_size minus overlap
        start += chunk_size - overlap

    return chunks