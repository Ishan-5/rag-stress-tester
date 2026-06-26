import sys
sys.path.append(".")

import pandas as pd
from src.pipeline.config import PipelineConfig
from src.evaluation.experiment import run_experiment

# Load data
passages_df = pd.read_csv("data/processed/passages.csv")
qa_df = pd.read_csv("data/processed/qa_pairs.csv")

passages = dict(zip(passages_df["passage_id"], passages_df["context"]))
qa_pairs = qa_df[["passage_id", "question", "answer"]].to_dict("records")

print(f"Passages: {len(passages)}")
print(f"QA pairs: {len(qa_pairs)}")

# Test 2 configs — one simple, one with reranker
configs = [
    PipelineConfig(
        name="baseline_fixed_minilm_dense",
        chunker="fixed",
        embedding_model="minilm",
        retrieval_method="dense",
        use_reranker=False,
    ),
    PipelineConfig(
        name="improved_recursive_bge_hybrid_rr",
        chunker="recursive",
        embedding_model="bge",
        retrieval_method="hybrid",
        use_reranker=True,
    ),
]

results = []
for config in configs:
    result = run_experiment(
        config=config,
        passages=passages,
        qa_pairs=qa_pairs,
        use_judge=False,   # set True once you confirm metrics are working
        max_queries=200,   # start small, full run later
    )
    results.append(result)

# Print side by side comparison
print("\n" + "="*60)
print("COMPARISON SUMMARY")
print("="*60)
for r in results:
    print(f"\n{r['config']}")
    print(f"  Recall@1: {r['recall_at_1']}  Recall@3: {r['recall_at_3']}  Recall@5: {r['recall_at_5']}")
    print(f"  MRR: {r['mrr']}")
    print(f"  Avg latency: {r['avg_total_ms']}ms")
    print(f"  Failure modes: {r['failure_modes']}")