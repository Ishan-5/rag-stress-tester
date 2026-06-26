import pandas as pd
from pathlib import Path
from loader import download_squad, parse_squad

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def build_dataset(max_articles: int = 50):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    records = parse_squad(RAW_DIR / "dev-v2.0.json", max_articles=max_articles)
    df = pd.DataFrame(records)

    # Drop duplicates on context+question
    df = df.drop_duplicates(subset=["context", "question"])

    # Save
    df.to_csv(PROCESSED_DIR / "qa_pairs.csv", index=False)

    # Save unique passages separately
    passages = df[["passage_id", "context"]].drop_duplicates(subset=["context"])
    passages.to_csv(PROCESSED_DIR / "passages.csv", index=False)

    print(f"Saved {len(df)} QA pairs")
    print(f"Saved {len(passages)} unique passages")
    return df


if __name__ == "__main__":
    build_dataset()