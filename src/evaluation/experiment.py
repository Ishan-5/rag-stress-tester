import sys
sys.path.append(".")

import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from dataclasses import asdict

from src.pipeline.config import PipelineConfig
from src.pipeline.runner import PipelineRunner
from src.evaluation.metrics import compute_metrics, aggregate_metrics
from src.evaluation.judge import judge_retrieval

RESULTS_DIR = Path("results/logs")
REPORTS_DIR = Path("results/reports")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def run_experiment(
    config: PipelineConfig,
    passages: dict[str, str],
    qa_pairs: list[dict],
    use_judge: bool = False,
    judge_sample_size: int = 50,
    max_queries: int = 500,
) -> dict:
    """
    Runs a full evaluation of one pipeline config against qa_pairs.

    qa_pairs: list of {passage_id, question, answer, ...}
    Returns aggregated metrics dict.
    """

    print(f"\n{'='*60}")
    print(f"Running experiment: {config.name}")
    print(f"Queries: {min(max_queries, len(qa_pairs))}")
    print(f"{'='*60}")

    # Build pipeline
    runner = PipelineRunner(config, passages)
    runner.build()

    # Run queries
    all_metrics = []
    judge_results = []
    qa_sample = qa_pairs[:max_queries]

    for i, qa in enumerate(tqdm(qa_sample, desc=config.name)):
        question = qa["question"]
        correct_pid = qa["passage_id"]
        answer = qa["answer"]

        output = runner.query(question)
        metrics = compute_metrics(
            config_name=config.name,
            question=question,
            correct_passage_id=correct_pid,
            pipeline_output=output,
        )
        all_metrics.append(metrics)

        # LLM judge on a sample
        if use_judge and i < judge_sample_size:
            judgment = judge_retrieval(
                question=question,
                reference_answer=answer,
                retrieved_chunks=output["results"],
            )
            judge_results.append({
                "question": question,
                "answer": answer,
                "config": config.name,
                **judgment
            })

    # Aggregate
    agg = aggregate_metrics(all_metrics)
    agg["config"] = config.name

    if judge_results:
        supported = sum(1 for j in judge_results if j.get("answer_supported"))
        agg["judge_answer_support_rate"] = round(supported / len(judge_results), 4)
        agg["judge_sample_size"] = len(judge_results)

    # Save raw per-query results
    raw_path = RESULTS_DIR / f"{config.name}.json"
    with open(raw_path, "w") as f:
        json.dump([asdict(m) for m in all_metrics], f, indent=2)

    print(f"\nResults for {config.name}:")
    print(f"  Recall@1:  {agg['recall_at_1']}")
    print(f"  Recall@3:  {agg['recall_at_3']}")
    print(f"  Recall@5:  {agg['recall_at_5']}")
    print(f"  MRR:       {agg['mrr']}")
    print(f"  Avg total: {agg['avg_total_ms']}ms")
    print(f"  Failures:  {agg['failure_modes']}")

    return agg


def run_all_experiments(
    configs: list[PipelineConfig],
    passages: dict[str, str],
    qa_pairs: list[dict],
    use_judge: bool = False,
    max_queries: int = 500,
) -> pd.DataFrame:
    """Run multiple configs and save comparison report."""
    all_results = []

    for config in configs:
        result = run_experiment(
            config=config,
            passages=passages,
            qa_pairs=qa_pairs,
            use_judge=use_judge,
            max_queries=max_queries,
        )
        all_results.append(result)

    df = pd.DataFrame(all_results)
    df = df.sort_values("recall_at_5", ascending=False)

    report_path = REPORTS_DIR / "comparison_report.csv"
    df.to_csv(report_path, index=False)
    print(f"\nComparison report saved to {report_path}")

    return df