"""
Langfuse-native custom evaluator integration.
Provides classes and functions matching the Langfuse SDK/UI evaluator signature:
def evaluate(ctx: EvaluationContext) -> EvaluationResult:
"""
from dataclasses import dataclass, field
from typing import List, Any, Optional

# --- Local Mock/Definition of Langfuse UI/SDK Evaluation Types ---
# This allows local run_experiment pipelines to execute these evaluations
# and also makes the code copy-pasteable into the Langfuse Code Evaluators UI.

@dataclass
class Observation:
    input: Any
    output: Any
    metadata: dict = field(default_factory=dict)

@dataclass
class EvaluationContext:
    observation: Observation

@dataclass
class Score:
    name: str
    value: Any
    data_type: str = "NUMERIC"  # BOOLEAN, NUMERIC, CATEGORICAL, TEXT
    comment: Optional[str] = None

@dataclass
class EvaluationResult:
    scores: List[Score] = field(default_factory=list)


# --- Evaluator Functions ---

def evaluate_exact_match(ctx: EvaluationContext) -> EvaluationResult:
    """Evaluates if output exactly matches input."""
    input_val = ctx.observation.input
    output_val = ctx.observation.output
    matches = input_val is not None and output_val == input_val

    return EvaluationResult(
        scores=[
            Score(
                name="Exact match",
                value=matches,
                data_type="BOOLEAN",
                comment="Output exactly matches the input." if matches else "Output does not match the input."
            )
        ]
    )


def evaluate_ragas_metrics(ctx: EvaluationContext, metric_names: List[str], ragas_llm=None, ragas_embeddings=None) -> EvaluationResult:
    """
    Evaluates an observation using RAGAS.
    Expects metadata to contain 'contexts' and optionally 'ground_truth'.
    """
    question = ctx.observation.input
    if isinstance(question, dict) and "question" in question:
        question = question["question"]
    elif not isinstance(question, str):
        question = str(question)

    answer = ctx.observation.output
    if isinstance(answer, dict) and "answer" in answer:
        answer = answer["answer"]
    elif not isinstance(answer, str):
        answer = str(answer)

    metadata = ctx.observation.metadata or {}
    contexts = metadata.get("contexts", [])
    ground_truth = metadata.get("ground_truth", "")

    # Ragas needs non-empty contexts
    if not contexts:
        contexts = [" "]

    # Import evaluator dynamically to avoid circular dependencies and load RAGAS only when needed
    from .evaluator import score_with_ragas
    from .ragas_judge import build_ragas_judge
    import os
    from .config_loader import load_config

    # Build ragas judge if not provided
    if ragas_llm is None or ragas_embeddings is None:
        cfg = load_config()
        ragas_llm, ragas_embeddings = build_ragas_judge(
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
            judge_model=os.environ.get("OPENROUTER_JUDGE_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
            base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            local_embedding_model=cfg.get("local_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        )

    row = {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": ground_truth
    }

    try:
        per_row_df, _ = score_with_ragas(
            rows=[row],
            metric_names=metric_names,
            ragas_llm=ragas_llm,
            ragas_embeddings=ragas_embeddings
        )

        scores = []
        if not per_row_df.empty:
            score_row = per_row_df.iloc[0]
            for metric in metric_names:
                if metric in score_row and not score_row.isna()[metric]:
                    scores.append(
                        Score(
                            name=metric,
                            value=float(score_row[metric]),
                            data_type="NUMERIC",
                            comment=f"Evaluated locally via RAGAS {metric}"
                        )
                    )
        return EvaluationResult(scores=scores)
    except Exception as e:
        print(f"[langfuse_evaluators] Error scoring with RAGAS: {e}")
        return EvaluationResult(scores=[])
