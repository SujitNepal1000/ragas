"""
CLI entrypoint.

Usage:
    # 1) Generate a test set from your knowledge base (mixed file types)
    python main.py generate-testset --kb ./sample_data --out testset.json --num 20

    # 2) Run the eval: call your app for each question, score with RAGAS,
    #    push results + scores to Langfuse
    python main.py run-eval --testset testset.json

    # or run eval using Langfuse custom SDK experiment mode
    python main.py run-experiment --testset testset.json

    # or do both in one go
    python main.py all --kb ./sample_data --num 20
"""
import argparse
import os
import uuid
from datetime import datetime

from langfuse import Langfuse

from src.config_loader import load_config, require_env
from src.kb_loader import load_knowledge_base
from src.testset_generator import generate_testset, save_testset, load_testset
from src.app_client import AppClient
from src.ragas_judge import build_ragas_judge
from src.evaluator import run_app_over_testset, score_with_ragas
from src.langfuse_reporter import push_results_to_langfuse


def cmd_generate_testset(args, cfg):
    require_env("OPENROUTER_API_KEY")
    chunks = load_knowledge_base(
        args.kb,
        chunk_size=cfg["testset"]["chunk_size"],
        overlap=cfg["testset"]["chunk_overlap"],
    )
    testset = generate_testset(
        chunks=chunks,
        num_questions=args.num or cfg["testset"]["num_questions"],
        question_types=cfg["testset"]["question_types"],
        api_key=os.environ["OPENROUTER_API_KEY"],
        model=os.environ.get("OPENROUTER_JUDGE_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
        base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    )
    save_testset(testset, args.out)
    return testset


def cmd_run_eval(args, cfg, testset=None):
    require_env(
        "OPENROUTER_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
        "TARGET_APP_BASE_URL",
    )
    if testset is None:
        testset = load_testset(args.testset)

    # 1. Call the target app for every question
    app_client = AppClient(cfg["target_app"])
    rows = run_app_over_testset(app_client, testset)

    # 2. Score with RAGAS (OpenRouter judge + local embeddings)
    ragas_llm, ragas_embeddings = build_ragas_judge(
        openrouter_api_key=os.environ["OPENROUTER_API_KEY"],
        judge_model=os.environ.get("OPENROUTER_JUDGE_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
        base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        local_embedding_model=cfg.get("local_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    per_row_df, result = score_with_ragas(
        rows=rows,
        metric_names=cfg["ragas_metrics"],
        ragas_llm=ragas_llm,
        ragas_embeddings=ragas_embeddings,
    )

    print("\n=== Aggregate RAGAS scores ===")
    print(result)

    per_row_df.to_csv("eval_results.csv", index=False)
    print("[main] Saved per-question scores -> eval_results.csv")

    # 3. Push everything to Langfuse (traces + scores)
    langfuse_client = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
    )
    push_results_to_langfuse(
        rows=rows,
        per_row_scores_df=per_row_df,
        langfuse_client=langfuse_client,
        metric_names=cfg["ragas_metrics"],
        trace_name_prefix=cfg["langfuse"]["trace_name_prefix"],
        tags=cfg["langfuse"]["tags"],
    )


def cmd_run_experiment(args, cfg):
    require_env(
        "OPENROUTER_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
        "TARGET_APP_BASE_URL",
    )
    testset = load_testset(args.testset)
    
    # 1. Initialize AppClient
    app_client = AppClient(cfg["target_app"])

    # 2. Build RAGAS LLM & Embeddings Judge
    ragas_llm, ragas_embeddings = build_ragas_judge(
        openrouter_api_key=os.environ["OPENROUTER_API_KEY"],
        judge_model=os.environ.get("OPENROUTER_JUDGE_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
        base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        local_embedding_model=cfg.get("local_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
    )

    # 3. Define the experiment task function
    def experiment_task(input_data):
        try:
            answer, contexts, agent_trace, latency = app_client.ask(input_data)
            return {
                "answer": answer,
                "contexts": contexts,
                "agent_trace": agent_trace,
                "latency_seconds": latency
            }
        except Exception as e:
            print(f"[experiment_task] ERROR: {e}")
            return {"answer": "", "contexts": [], "agent_trace": None, "latency_seconds": 0.0}

    # 4. Prepare experiment evaluators mapping to the EvaluationContext / EvaluationResult signature
    from src.langfuse_evaluators import evaluate_ragas_metrics, EvaluationContext, Observation

    def ragas_evaluator(run_input, run_output):
        obs = Observation(
            input=run_input,
            output=run_output.get("answer", ""),
            metadata={
                "contexts": run_output.get("contexts", []),
                "ground_truth": next(
                    (
                        item.get("ground_truth") or item.get("reference", "")
                        for item in testset
                        if (item.get("question") or item.get("user_input")) == run_input
                    ),
                    ""
                )
            }
        )
        ctx = EvaluationContext(observation=obs)
        res = evaluate_ragas_metrics(ctx, cfg["ragas_metrics"], ragas_llm, ragas_embeddings)
        return [
            {
                "name": score.name,
                "value": score.value,
                "comment": score.comment
            } for score in res.scores
        ]

    # 5. Initialize Langfuse Client and run experiment
    langfuse_client = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        host=os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com"),
    )

    data = [
        {
            "input": item.get("question") or item.get("user_input", ""),
            "expected_output": item.get("ground_truth") or item.get("reference", "")
        }
        for item in testset
    ]

    print(f"\n[run-experiment] Running experiment with {len(data)} test items...")
    
    run_id = f"run-exp-{datetime.utcnow().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    
    for i, item in enumerate(data):
        question = item["input"]
        trace_id = langfuse_client.create_trace_id()
        
        output = experiment_task(question)
        
        eval_scores = ragas_evaluator(question, output)
        for s in eval_scores:
            langfuse_client.create_score(
                trace_id=trace_id,
                name=s["name"],
                value=s["value"],
                comment=s["comment"]
            )
            print(f" -> Question {i+1}: {s['name']} = {s['value']:.4f}")
            
    langfuse_client.flush()
    print(f"[run-experiment] Finished experiment execution. Traces tagged with: {run_id}")


def main():
    parser = argparse.ArgumentParser(description="Langfuse + RAGAS evaluation harness")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--env", default=".env")
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("generate-testset", help="Build a test set from your knowledge base")
    p1.add_argument("--kb", required=True, help="Path to knowledge base file or directory")
    p1.add_argument("--out", default="testset.json")
    p1.add_argument("--num", type=int, default=None)

    p2 = sub.add_parser("run-eval", help="Call your app + score with RAGAS + push to Langfuse")
    p2.add_argument("--testset", default="testset.json")

    p3 = sub.add_parser("all", help="generate-testset then run-eval in one go")
    p3.add_argument("--kb", required=True)
    p3.add_argument("--out", default="testset.json")
    p3.add_argument("--num", type=int, default=None)

    p4 = sub.add_parser("run-experiment", help="Run eval as a Langfuse SDK experiment")
    p4.add_argument("--testset", default="testset.json")

    args = parser.parse_args()
    cfg = load_config(args.config, args.env)

    if args.command == "generate-testset":
        cmd_generate_testset(args, cfg)
    elif args.command == "run-eval":
        cmd_run_eval(args, cfg)
    elif args.command == "run-experiment":
        cmd_run_experiment(args, cfg)
    elif args.command == "all":
        testset = cmd_generate_testset(args, cfg)
        args.testset = args.out
        cmd_run_eval(args, cfg, testset=testset)


if __name__ == "__main__":
    main()
