import sys
sys.path.append(".")

import pandas as pd
from src.chunking import get_chunker
from src.embeddings.encoder import Encoder
from src.retrieval.dense import DenseRetriever

# Load data
qa_df = pd.read_csv("data/processed/qa_pairs.csv")
passages_df = pd.read_csv("data/processed/passages.csv")
passages = dict(zip(passages_df["passage_id"], passages_df["context"]))

# Take 5 failed examples and inspect manually
chunker = get_chunker("fixed")
encoder = Encoder("minilm")
dense = DenseRetriever(encoder, collection_name="debug_collection")
dense.reset()

all_chunks = []
for pid, text in passages.items():
    chunks = chunker(pid, text)
    all_chunks.extend(chunks)

dense.index(all_chunks, show_progress=False)

# Pick 10 QA pairs and check what's happening
sample = qa_df.head(20).to_dict("records")

correct = 0
wrong = 0

for qa in sample:
    question = qa["question"]
    correct_pid = qa["passage_id"]
    answer = qa["answer"]

    results = dense.retrieve(question, top_k=5)
    retrieved_pids = [r["passage_id"] for r in results]

    hit = correct_pid in retrieved_pids

    if not hit:
        wrong += 1
        print(f"\nMISS:")
        print(f"  Q: {question}")
        print(f"  Answer: {answer}")
        print(f"  Correct pid: {correct_pid}")
        print(f"  Retrieved pids: {retrieved_pids}")
        print(f"  Top result text: {results[0]['text'][:120]}")
    else:
        correct += 1

print(f"\nCorrect: {correct}/20")
print(f"Wrong: {wrong}/20")