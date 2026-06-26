# 🔬 RAG Pipeline Stress-Test Framework

A systematic framework for evaluating and comparing RAG (Retrieval-Augmented Generation) pipeline configurations — measuring not just accuracy, but **where and why pipelines fail**.

Most RAG projects ask: *"Can I build a chatbot?"*  
This project asks: *"Which retrieval design choices actually matter, and by how much?"*

![Dashboard](img/dashboard.png)

---

## 📊 Results Summary

Evaluated **13 pipeline configurations** across **500 SQuAD v2.0 queries** each.

![Leaderboard](img/final_leaderboard.png)

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | Latency |
|---|---|---|---|---|---|
| semantic_bge_hybrid | 0.782 | 0.922 | **0.944** | 0.851 | 73ms |
| semantic_bge_hybrid_rr | **0.886** | 0.936 | 0.942 | **0.910** | 134ms |
| recursive_gte_hybrid_rr | 0.878 | 0.934 | 0.938 | 0.906 | 185ms |
| overlap_bge_hybrid_rr | 0.880 | 0.930 | 0.934 | 0.905 | 132ms |
| fixed_minilm_hybrid | 0.720 | 0.888 | 0.918 | 0.804 | **18ms** |
| fixed_minilm_sparse | 0.596 | 0.726 | 0.774 | 0.664 | 5ms |

---

## 🔑 Key Findings

**Finding 1 — Reranking fixes ranking, not retrieval**

Cross-encoder reranking consistently improves Recall@1 by +10–15% across every config, but barely changes Recall@5. The correct chunk was already being retrieved — reranking just moves it to position 1. This means if your retrieval is fundamentally missing relevant chunks, adding a reranker won't save you.

```
fixed_minilm_hybrid     Recall@1: 0.720  →  fixed_minilm_hybrid_rr   0.868  (+14.8%)
overlap_bge_hybrid      Recall@1: 0.754  →  overlap_bge_hybrid_rr    0.880  (+12.6%)
semantic_bge_hybrid     Recall@1: 0.782  →  semantic_bge_hybrid_rr   0.886  (+10.4%)
```

**Finding 2 — BM25 alone underperforms, but makes everything better**

Sparse retrieval (BM25) is the weakest method in isolation (Recall@5: 0.774), yet hybrid retrieval consistently outperforms either dense or sparse alone. BM25 captures exact keyword matches that dense retrieval misses on short factual queries.

```
fixed_minilm_sparse:   Recall@5 = 0.774   (worst single method)
fixed_minilm_dense:    Recall@5 = 0.872
fixed_minilm_hybrid:   Recall@5 = 0.918   (beats both individually)
```

**Finding 3 — Semantic chunking produces more chunks and better Recall@5**

```
fixed/overlap/recursive:  ~2,764–2,863 chunks
semantic chunker:          4,798 chunks  (+73%)
semantic_bge_hybrid:       Recall@5 = 0.944  (highest overall)
```

Semantic chunking creates smaller, topically coherent chunks — nearly 2x the count at 512-char fixed size. The answer is less likely to be split across a chunk boundary, which directly improves retrieval.

**Finding 4 — The efficiency sweet spot**

97% of peak Recall@5 at 14% of peak latency:

```
fixed_minilm_hybrid:      Recall@5 = 0.918,  latency = 18.5ms   ← fast
semantic_bge_hybrid_rr:   Recall@5 = 0.942,  latency = 133.9ms  ← accurate
```

For latency-sensitive applications, `fixed_minilm_hybrid` is the practical choice. For maximum accuracy, `semantic_bge_hybrid_rr` is the best config overall.

---

## 📈 Visualizations

**Recall@k across all configs**

![Recall Comparison](img/recall.png)

**Latency vs Accuracy tradeoff** — top-left is best

![Latency vs Accuracy](img/Latency%20vs%20Accuracy.png)

**Failure mode breakdown** — what type of failure each config produces

![Failure Mode Analysis](img/faliuremode.png)

**Variable isolation** — effect of each design choice independently

![Variable Isolation](img/variable.png)

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Pipeline Layer                     │
│   4 chunkers × 3 embeddings × 3 retrievers × ±RR   │
│               = 13 test configurations               │
└─────────────────────┬───────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────┐
│                 Evaluation Engine                    │
│   Recall@1/3/5 · MRR · Latency · Failure Classifier │
└─────────────────────┬───────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────┐
│                   Dashboard                          │
│   Leaderboard · Tradeoff Chart · Failure Breakdown  │
└─────────────────────────────────────────────────────┘
```

### Variables tested

| Dimension | Options |
|---|---|
| Chunking | Fixed (512), Fixed+Overlap (512/50), Recursive, Semantic |
| Embedding model | `all-MiniLM-L6-v2`, `BAAI/bge-base-en-v1.5`, `thenlper/gte-base` |
| Retrieval method | Dense (ChromaDB), Sparse (BM25), Hybrid (score fusion) |
| Reranking | Without, With (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |

### Failure modes classified

| Mode | Meaning |
|---|---|
| `none` | Correct chunk retrieved and ranked at position 1 ✅ |
| `retrieval_miss` | Correct chunk not in top-5 at all ❌ |
| `rank_too_low` | Correct chunk in top-5 but not position 1 ⚠️ |
| `reranker_flip` | Reranker pushed correct chunk down from pre-rerank position 🔄 |

---

## 🛠️ Stack

| Component | Tool |
|---|---|
| Vector DB | ChromaDB |
| Sparse retrieval | rank-bm25 |
| Embeddings | sentence-transformers (local GPU) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM judge | Groq (llama-3.3-70b-versatile) |
| Dashboard | Streamlit + Plotly |
| Dataset | SQuAD v2.0 |

---

## 🚀 Setup

```bash
git clone https://github.com/Ishan-5/rag-stress-tester
cd rag-stress-tester

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

Add your Groq API key to `.env`:

```
GROQ_API_KEY=your_key_here
```

---

## ▶️ Running experiments

**Step 1 — Download and process SQuAD**

```bash
python src/data/loader.py
python src/data/preprocessor.py
```

**Step 2 — Run all 13 configs**

```bash
python tests/run_all_experiments.py
```

Takes ~25–35 minutes. Results saved to `results/reports/comparison_report.csv`.

**Step 3 — Launch dashboard**

```bash
streamlit run src/dashboard/app.py
```

Opens at `http://localhost:8501`.

---

## 📁 Project Structure

```
rag-stress-tester/
├── src/
│   ├── chunking/          # 4 chunking strategies
│   ├── embeddings/        # Encoder wrapper (MiniLM, BGE, GTE)
│   ├── retrieval/         # Dense, Sparse, Hybrid retrievers
│   ├── reranking/         # Cross-encoder reranker
│   ├── pipeline/          # Config dataclass + pipeline runner
│   ├── evaluation/        # Metrics, LLM judge, experiment runner
│   └── dashboard/         # Streamlit app
├── data/
│   ├── raw/               # SQuAD JSON files
│   └── processed/         # QA pairs + passages CSVs
├── results/
│   ├── logs/              # Per-query JSON results per config
│   └── reports/           # Aggregated comparison CSV
├── tests/                 # Test scripts for each module
└── img/                   # Dashboard screenshots
```

---

## 📋 Evaluation Metrics

**Recall@k** — Did the correct passage appear in the top-k results?
Higher is better. K=1 is strictest (must be first result).

**MRR (Mean Reciprocal Rank)** — Average of 1/rank across queries.
MRR = 1.0 means correct chunk was always ranked first.
MRR = 0.5 means correct chunk was on average at position 2.

**Latency** — Retrieval time and rerank time measured separately per query.
Reported as average across 500 queries.

---

## 💡 What makes this different from a standard RAG project

Standard RAG project: *connect PDF → LangChain → OpenAI → answer*

This framework:
- Treats retrieval as an engineering problem with measurable variables
- Isolates the effect of each design choice independently
- Classifies failure modes, not just accuracy scores
- Produces a latency vs accuracy tradeoff curve for production decisions
- Generates findings you can defend in an interview, not just demo

---

*Built by [Ishan](https://github.com/Ishan-5) · [LinkedIn](https://linkedin.com/in/devansh584)*