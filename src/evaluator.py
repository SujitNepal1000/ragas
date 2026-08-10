"""
Runs the end-to-end evaluation:
  for each test question ->
      1. call the target app (your RAG/multi-agent system)
      2. collect (answer, contexts, latency, agent_trace)
      3. score with RAGAS (faithfulness, answer_relevancy, context_precision,
         context_recall, answer_correctness, ...)
  -> returns per-item results + aggregate scores, ready to push to Langfuse.
"""
from typing import List

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
)
from tqdm import tqdm

from .app_client import AppClient

_METRIC_REGISTRY = {
    "faithfulness": faithfulness,
    "answer_relevancy": answer_relevancy,
    "context_precision": context_precision,
    "context_recall": context_recall,
    "answer_correctness": answer_correctness,
}


def run_app_over_testset(app_client: AppClient, testset: List[dict]) -> List[dict]:
    """Calls the target app once per test question. Returns enriched rows."""
    results = []
    for item in tqdm(testset, desc="Querying target app"):
        question = item["question"]
        try:
            answer, contexts, agent_trace, latency = app_client.ask(question)
        except Exception as e:
            print(f"[evaluator] ERROR calling app for question '{question[:60]}...': {e}")
            answer, contexts, agent_trace, latency = "", [], None, 0.0

        results.append({
            **item,
            "answer": answer,
            "contexts": contexts,
            "agent_trace": agent_trace,
            "latency_seconds": latency,
        })
    return results


def score_with_ragas(
    rows: List[dict],
    metric_names: List[str],
    ragas_llm,
    ragas_embeddings,
):
    """Runs RAGAS over the collected rows. Returns (per_row_scores_df, result_obj)."""
    metrics = [_METRIC_REGISTRY[name] for name in metric_names if name in _METRIC_REGISTRY]
    unknown = set(metric_names) - set(_METRIC_REGISTRY)
    if unknown:
        print(f"[evaluator] WARNING: ignoring unknown metric name(s): {unknown}")

    ragas_input = Dataset.from_list([
        {
            "question": r["question"],
            "answer": r["answer"],
            "contexts": r["contexts"] if r["contexts"] else [" "],  # ragas needs non-empty
            "ground_truth": r.get("ground_truth", ""),
        }
        for r in rows
    ])

    result = evaluate(
        dataset=ragas_input,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        raise_exceptions=False,
    )

    per_row_df = result.to_pandas()
    return per_row_df, result
