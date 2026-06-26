"""
What this does:
Runs all 13 pipeline configs defined in config.py against 500 SQuAD queries each.
Saves a comparison CSV to results/reports/comparison_report.csv.

Why 500 queries: enough for statistically meaningful results without taking hours.
Why all 13 configs: we want to isolate the effect of each variable —
chunking, embedding model, retrieval method, and reranking — independently.
"""
import sys
sys.path.append(".")

import pandas as pd
from src.pipeline.config import EXPERIMENT_CONFIGS
from src.evaluation.experiment import run_all_experiments

# Load data
passages_df = pd.read_csv("data/processed/passages.csv")
qa_df = pd.read_csv("data/processed/qa_pairs.csv")

passages = dict(zip(passages_df["passage_id"], passages_df["context"]))
qa_pairs = qa_df[["passage_id", "question", "answer"]].to_dict("records")

print(f"Passages: {len(passages)}")
print(f"Total QA pairs: {len(qa_pairs)}")
print(f"Configs to run: {len(EXPERIMENT_CONFIGS)}")
print(f"Queries per config: 500")
print(f"Estimated time: 20-35 minutes\n")

df = run_all_experiments(
    configs=EXPERIMENT_CONFIGS,
    passages=passages,
    qa_pairs=qa_pairs,
    use_judge=False,
    max_queries=500,
)

# Print final leaderboard
print("\n" + "="*70)
print("FINAL LEADERBOARD")
print("="*70)
cols = ["config", "recall_at_1", "recall_at_3", "recall_at_5", "mrr", "avg_total_ms"]
print(df[cols].to_string(index=False))