"""
Pushes evaluation results to Langfuse:
  - one trace per test question (input=question, output=answer)
  - retrieved contexts + target-app agent trace attached as trace metadata
  - each RAGAS metric logged as a Langfuse "score" on that trace
  - a summary/aggregate score set logged on a parent "eval-run" trace

This is what makes the RAGAS numbers show up in the Langfuse UI, filterable
by tag/date/model, instead of living only in a local dataframe.
"""
import uuid
from datetime import datetime
from typing import List

import pandas as pd
from langfuse import Langfuse


def push_results_to_langfuse(
    rows: List[dict],
    per_row_scores_df: pd.DataFrame,
    langfuse_client: Langfuse,
    metric_names: List[str],
    trace_name_prefix: str = "ragas-eval",
    tags: List[str] = None,
) -> str:
    """Creates one Langfuse trace per row with its RAGAS scores attached.
    Returns the run_id used to group this batch (also added as a tag)."""
    tags = tags or []
    run_id = f"run-{datetime.utcnow().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    run_tags = tags + [run_id]

    for i, row in enumerate(rows):
        trace = langfuse_client.trace(
            name=f"{trace_name_prefix}-{i}",
            input={"question": row["question"]},
            output={"answer": row["answer"]},
            metadata={
                "contexts": row["contexts"],
                "ground_truth": row.get("ground_truth"),
                "source": row.get("source"),
                "latency_seconds": row.get("latency_seconds"),
                "agent_trace": row.get("agent_trace"),
            },
            tags=run_tags,
        )

        score_row = per_row_scores_df.iloc[i]
        for metric in metric_names:
            if metric in score_row and pd.notna(score_row[metric]):
                trace.score(
                    name=metric,
                    value=float(score_row[metric]),
                    comment=f"RAGAS {metric} (LLM-judge via OpenRouter)",
                )

    # Aggregate/summary trace so you get one row per eval run in Langfuse too
    summary_trace = langfuse_client.trace(
        name=f"{trace_name_prefix}-summary",
        input={"num_questions": len(rows)},
        output={"run_id": run_id},
        tags=run_tags,
    )
    for metric in metric_names:
        if metric in per_row_scores_df.columns:
            avg = float(per_row_scores_df[metric].mean(skipna=True))
            summary_trace.score(name=f"avg_{metric}", value=avg)

    langfuse_client.flush()
    print(f"[langfuse_reporter] Pushed {len(rows)} traces + summary to Langfuse (run_id={run_id})")
    return run_id
