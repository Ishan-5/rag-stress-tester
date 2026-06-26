import pandas as pd

qa_df = pd.read_csv("data/processed/qa_pairs.csv")
passages_df = pd.read_csv("data/processed/passages.csv")

print("QA columns:", qa_df.columns.tolist())
print("Passages columns:", passages_df.columns.tolist())
print("\nPassage length stats:")
passages_df["length"] = passages_df.iloc[:, 1].str.len()
print(passages_df["length"].describe())
print(f"\nAvg chunks per passage at 512 chars: {passages_df['length'].mean() / 512:.1f}")