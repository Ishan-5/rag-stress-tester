import json
import hashlib
import urllib.request
from pathlib import Path

SQUAD_TRAIN_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"
SQUAD_DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def download_squad():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in [("train-v2.0.json", SQUAD_TRAIN_URL), ("dev-v2.0.json", SQUAD_DEV_URL)]:
        path = RAW_DIR / name
        if not path.exists():
            print(f"Downloading {name}...")
            urllib.request.urlretrieve(url, path)
            print(f"Saved to {path}")
        else:
            print(f"{name} already exists, skipping.")


def _context_id(context: str) -> str:
    """Generate a stable ID from the context text itself."""
    return "ctx_" + hashlib.md5(context.encode()).hexdigest()[:12]


def parse_squad(json_path: Path, max_articles: int = 50) -> list[dict]:
    """
    Returns a flat list of dicts:
    {
        "passage_id": stable hash of context text,
        "context": str,
        "question": str,
        "answer": str,
        "answer_start": int
    }

    passage_id is now derived from context content, not question ID.
    All QA pairs sharing the same context will have the same passage_id.
    """
    with open(json_path) as f:
        raw = json.load(f)

    records = []
    for article in raw["data"][:max_articles]:
        for para in article["paragraphs"]:
            context = para["context"]
            pid = _context_id(context)  # stable, context-based ID

            for qa in para["qas"]:
                if qa["is_impossible"]:
                    continue
                answer = qa["answers"][0]["text"]
                answer_start = qa["answers"][0]["answer_start"]
                records.append({
                    "passage_id": pid,
                    "context": context,
                    "question": qa["question"],
                    "answer": answer,
                    "answer_start": answer_start,
                })

    return records


if __name__ == "__main__":
    download_squad()
    records = parse_squad(RAW_DIR / "dev-v2.0.json", max_articles=50)
    print(f"Loaded {len(records)} QA pairs")
    print(f"Unique passages: {len(set(r['passage_id'] for r in records))}")
    print(f"\nSample record:")
    print(f"  passage_id: {records[0]['passage_id']}")
    print(f"  question: {records[0]['question']}")
    print(f"  answer: {records[0]['answer']}")