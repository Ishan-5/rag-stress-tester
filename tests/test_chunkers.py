import sys
sys.path.append("src")

from chunking import get_chunker

SAMPLE_TEXT = """
The Norman Conquest of England in 1066 was a pivotal event in medieval history.
William the Conqueror led his forces across the English Channel from Normandy.
The Battle of Hastings resulted in the defeat of King Harold II.
Following the conquest, Norman French became the language of the English court.
This had a profound effect on the development of the English language.
Many French words entered English vocabulary during this period.
The feudal system was introduced and the Domesday Book was commissioned.
Architecture changed dramatically with the construction of Norman castles and cathedrals.
The conquest linked England more closely with continental Europe.
It fundamentally altered the course of English and British history.
""".strip()

PASSAGE_ID = "test_passage_001"


def test_all_chunkers():
    for name in ["fixed", "fixed_overlap", "recursive", "semantic"]:
        chunker = get_chunker(name)
        chunks = chunker(PASSAGE_ID, SAMPLE_TEXT)

        print(f"\n{'='*50}")
        print(f"Chunker: {name}")
        print(f"Number of chunks: {len(chunks)}")
        for c in chunks:
            print(f"  [{c.chunk_index}] ({len(c.text)} chars): {c.text[:80]}...")


if __name__ == "__main__":
    test_all_chunkers()