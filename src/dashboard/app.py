"""
What this does:
Streamlit dashboard that reads the comparison_report.csv and results/logs/
and renders interactive charts for the leaderboard, metric comparisons,
latency vs accuracy tradeoffs, and failure mode breakdowns.

Why Streamlit: fastest way to build a data dashboard in pure Python.
No frontend knowledge needed. Each st.* call renders a UI element.
"""
import sys
sys.path.append(".")

import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Stress-Test Dashboard",
    page_icon="🔬",
    layout="wide"
)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_report():
    path = Path("results/reports/comparison_report.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    # Parse failure_modes column from string dict to actual counts
    return df

@st.cache_data
def load_per_query_logs():
    logs_dir = Path("results/logs")
    all_records = []
    for log_file in logs_dir.glob("*.json"):
        with open(log_file) as f:
            records = json.load(f)
            for r in records:
                r["config"] = log_file.stem
            all_records.extend(records)
    return pd.DataFrame(all_records) if all_records else pd.DataFrame()


df = load_report()
per_query_df = load_per_query_logs()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🔬 RAG Pipeline Stress-Test Framework")
st.markdown("""
Systematic evaluation of **13 RAG pipeline configurations** across:
- 4 chunking strategies: Fixed, Fixed+Overlap, Recursive, Semantic
- 3 embedding models: MiniLM, BGE-base, GTE-base
- 3 retrieval methods: Dense, Sparse (BM25), Hybrid
- With and without cross-encoder reranking

**Dataset:** SQuAD v2.0 | **Queries per config:** 500
""")

if df is None:
    st.error("No results found. Run `python tests/run_all_experiments.py` first.")
    st.stop()

st.divider()

# ── Section 1: Leaderboard ────────────────────────────────────────────────────
st.header("📊 Pipeline Leaderboard")

col1, col2 = st.columns([2, 1])

with col1:
    metric_choice = st.selectbox(
        "Sort by metric:",
        ["recall_at_5", "recall_at_1", "recall_at_3", "mrr", "avg_total_ms"],
        index=0
    )
    ascending = metric_choice == "avg_total_ms"
    df_sorted = df.sort_values(metric_choice, ascending=ascending).reset_index(drop=True)

    fig_leaderboard = px.bar(
        df_sorted,
        x=metric_choice,
        y="config",
        orientation="h",
        color=metric_choice,
        color_continuous_scale="Teal",
        title=f"Configs ranked by {metric_choice}",
        height=500,
    )
    fig_leaderboard.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_leaderboard, use_container_width=True)

with col2:
    st.subheader("Top 5 configs")
    top5 = df_sorted.nlargest(5, "recall_at_5")[["config", "recall_at_5", "mrr", "avg_total_ms"]]
    st.dataframe(top5, use_container_width=True, hide_index=True)

    st.subheader("Key finding")
    best = df_sorted.iloc[0]
    worst = df_sorted.iloc[-1]
    improvement = round((best["recall_at_5"] - worst["recall_at_5"]) / worst["recall_at_5"] * 100, 1)
    st.metric("Best Recall@5", f"{best['recall_at_5']:.3f}", f"+{improvement}% vs worst")
    st.metric("Best MRR", f"{df['mrr'].max():.3f}")
    st.metric("Fastest config", f"{df['avg_total_ms'].min():.1f}ms")

st.divider()

# ── Section 2: Metric comparison ──────────────────────────────────────────────
st.header("📈 Recall@k Comparison")

fig_recall = go.Figure()
for metric, color in [("recall_at_1", "#ef553b"), ("recall_at_3", "#00cc96"), ("recall_at_5", "#636efa")]:
    fig_recall.add_trace(go.Bar(
        name=metric,
        x=df["config"],
        y=df[metric],
        marker_color=color,
    ))

fig_recall.update_layout(
    barmode="group",
    title="Recall@1, Recall@3, Recall@5 per config",
    xaxis_tickangle=-45,
    height=450,
    yaxis=dict(range=[0.5, 1.0]),
)
st.plotly_chart(fig_recall, use_container_width=True)

st.divider()

# ── Section 3: Latency vs Accuracy tradeoff ───────────────────────────────────
st.header("⚡ Latency vs Accuracy Tradeoff")

fig_scatter = px.scatter(
    df,
    x="avg_total_ms",
    y="recall_at_5",
    text="config",
    color="mrr",
    size="recall_at_1",
    color_continuous_scale="Viridis",
    title="Latency (ms) vs Recall@5 — bubble size = Recall@1",
    labels={"avg_total_ms": "Avg Latency (ms)", "recall_at_5": "Recall@5"},
    height=500,
)
fig_scatter.update_traces(textposition="top center", textfont_size=9)
fig_scatter.update_layout(xaxis=dict(range=[0, df["avg_total_ms"].max() * 1.2]))
st.plotly_chart(fig_scatter, use_container_width=True)

st.markdown("""
**Reading this chart:** Top-left = best (high accuracy, low latency). 
Bottom-right = worst (low accuracy, high latency).
Bubble size represents Recall@1 — how often the correct chunk is the very first result.
""")

st.divider()

# ── Section 4: Failure mode breakdown ─────────────────────────────────────────
st.header("🔍 Failure Mode Analysis")

if not per_query_df.empty and "failure_mode" in per_query_df.columns:
    selected_configs = st.multiselect(
        "Select configs to compare:",
        options=per_query_df["config"].unique().tolist(),
        default=per_query_df["config"].unique().tolist()[:4]
    )

    filtered = per_query_df[per_query_df["config"].isin(selected_configs)]
    failure_counts = filtered.groupby(["config", "failure_mode"]).size().reset_index(name="count")

    fig_failures = px.bar(
        failure_counts,
        x="config",
        y="count",
        color="failure_mode",
        barmode="stack",
        title="Failure mode breakdown per config",
        color_discrete_map={
            "none": "#00cc96",
            "retrieval_miss": "#ef553b",
            "rank_too_low": "#ffa15a",
            "reranker_flip": "#ab63fa",
        },
        height=400,
    )
    fig_failures.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_failures, use_container_width=True)

    st.markdown("""
    - **none** — correct chunk retrieved and ranked in top-1 ✅
    - **retrieval_miss** — correct chunk not in top-5 at all ❌
    - **rank_too_low** — correct chunk in top-5 but not top-1 ⚠️
    - **reranker_flip** — reranker pushed correct chunk down 🔄
    """)
else:
    st.info("Per-query logs not found or failure_mode column missing.")

st.divider()

# ── Section 5: Variable isolation ─────────────────────────────────────────────
st.header("🧪 Variable Isolation")
st.markdown("Impact of each variable in isolation, holding others constant.")

col1, col2 = st.columns(2)

with col1:
    # Effect of retrieval method (fixed chunker, minilm embeddings)
    retrieval_df = df[df["config"].isin([
        "fixed_minilm_dense",
        "fixed_minilm_sparse",
        "fixed_minilm_hybrid",
    ])].copy()
    retrieval_df["retrieval_method"] = ["Dense", "Sparse (BM25)", "Hybrid"]

    fig_ret = px.bar(
        retrieval_df,
        x="retrieval_method",
        y="recall_at_5",
        color="retrieval_method",
        title="Effect of retrieval method<br>(fixed chunker, MiniLM)",
        height=350,
    )
    st.plotly_chart(fig_ret, use_container_width=True)

with col2:
    # Effect of reranking
    rerank_df = df[df["config"].isin([
        "fixed_minilm_hybrid",
        "fixed_minilm_hybrid_rr",
        "overlap_bge_hybrid",
        "overlap_bge_hybrid_rr",
        "semantic_bge_hybrid",
        "semantic_bge_hybrid_rr",
    ])].copy()
    rerank_df["has_reranker"] = rerank_df["config"].str.endswith("_rr")

    fig_rr = px.strip(
        rerank_df,
        x="has_reranker",
        y="recall_at_1",
        color="has_reranker",
        title="Effect of reranking on Recall@1",
        labels={"has_reranker": "Reranker enabled", "recall_at_1": "Recall@1"},
        height=350,
    )
    st.plotly_chart(fig_rr, use_container_width=True)

st.divider()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
---
**RAG Stress-Test Framework** | Built with ChromaDB, sentence-transformers, BM25, Groq, Streamlit  
GitHub: [your-repo-link] | Dataset: SQuAD v2.0
""")