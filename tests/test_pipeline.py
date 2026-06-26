import sys
sys.path.append(".")

import pandas as pd
from src.pipeline.config import PipelineConfig
from src.pipeline.runner import PipelineRunner

# Load real passages from SQuAD
df = pd.read_csv("data/processed/passages.csv").head(20)
passages = dict(zip(df["passage_id"], df["context"]))

# Test one config end to end
config = PipelineConfig(
    name="test_recursive_minilm_hybrid_rr",
    chunker="recursive",
    embedding_model="minilm",
    retrieval_method="hybrid",
    use_reranker=True
)

runner = PipelineRunner(config, passages)
runner.build()

# Run a query
result = runner.query("When was the Norman Conquest?")

print(f"\nQuery: {result['question']}")
print(f"Config: {result['config']}")
print(f"Retrieval time: {result['retrieval_time_ms']}ms")
print(f"Rerank time:    {result['rerank_time_ms']}ms")
print(f"Total time:     {result['total_time_ms']}ms")
print(f"\nTop 3 results:")
for i, r in enumerate(result["results"][:3]):
    print(f"\n  [{i+1}] passage_id={r['passage_id']}")
    print(f"       score={r.get('reranker_score', r['score']):.4f}")
    print(f"       text={r['text'][:100]}...")