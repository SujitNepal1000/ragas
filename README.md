# Langfuse + RAGAS Evaluation Harness

A standalone harness for **testing** a RAG / multi-agent application you did
not build here — it calls your app over HTTP, scores its answers with
[RAGAS](https://github.com/explodinggecko/ragas) metrics using a free
[OpenRouter](https://openrouter.ai) model as the LLM-judge, and pushes every
result as a trace + score set into **Langfuse Cloud**.

```
your KB files ──▶ generate-testset ──▶ testset.json
                                            │
                                            ▼
                                  run-eval (calls YOUR app)
                                            │
                        ┌───────────────────┼───────────────────┐
                        ▼                   ▼                   ▼
                 RAGAS scoring       eval_results.csv     Langfuse traces
               (OpenRouter judge)                          + scores (UI)
```

## What's in the box

```
langfuse-ragas-eval/
├── main.py                  # CLI entrypoint (with standard eval and run-experiment)
├── config.yaml               # <-- edit this to match YOUR app's API
├── .env.example               # <-- copy to .env and fill in secrets
├── requirements.txt
├── sample_data/sample_kb.txt  # tiny example KB so you can smoke-test the flow
└── src/
    ├── config_loader.py       # loads .env + config.yaml, expands ${VARS}
    ├── kb_loader.py            # mixed-format KB loader (pdf/docx/txt/md/csv) + chunker
    ├── testset_generator.py    # builds Q/A test set from KB via OpenRouter
    ├── app_client.py            # generic adapter that calls YOUR app
    ├── ragas_judge.py            # OpenRouter judge LLM + local embeddings for RAGAS
    ├── evaluator.py               # runs app over testset, scores with RAGAS
    ├── langfuse_reporter.py        # pushes traces + scores to Langfuse
    └── langfuse_evaluators.py      # SDK custom evaluators (EvaluationContext pattern)
```

Nothing here builds a RAG pipeline or agents — `app_client.py` is a thin,
config-driven adapter that calls your existing app's API. Everything about
*how to reach your app* lives in `config.yaml`, not in code.

---

## Step-by-step setup

### 1. Install dependencies
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get your keys
- **OpenRouter** (free judge model): https://openrouter.ai/keys — then pick
  any active `:free` model from https://openrouter.ai/models?max_price=0
  (e.g. `meta-llama/llama-3.1-8b-instruct:free` or `nvidia/nemotron-3-super-120b-a12b:free`).
- **Langfuse Cloud**: create/open a project at https://cloud.langfuse.com →
  Settings → API Keys → copy the public + secret key.
- **Your target app's** API key/token (whatever it already uses).

### 3. Configure secrets
```bash
cp .env.example .env
# edit .env and fill in OPENROUTER_API_KEY, LANGFUSE_PUBLIC_KEY,
# LANGFUSE_SECRET_KEY, LANGFUSE_HOST, TARGET_APP_BASE_URL, TARGET_APP_API_KEY
```
> [!IMPORTANT]
> If your Langfuse project is in the US region, set `LANGFUSE_HOST=https://us.cloud.langfuse.com`. If in EU region, set `LANGFUSE_HOST=https://eu.cloud.langfuse.com`.

### 4. Point the harness at your app's real API
Open `config.yaml` → `target_app:` and edit:
- `url` — your app's query endpoint
- `headers` — auth header shape
- `request_body` — whatever JSON body your app expects (keep `"{query}"` where
  the test question should go)
- `response_mapping.answer_path` — dot-path to the final answer in your app's
  JSON response
- `response_mapping.contexts_path` — dot-path to the list of retrieved
  chunks/sources (use `[]` to walk into a list, e.g. `sources[].content`)
- `response_mapping.agent_trace_path` — optional, if your app exposes
  intermediate agent/tool steps you want attached to the Langfuse trace as
  metadata (not scored, just for debugging)

This mapping step is the only "integration work" required — no code changes.

### 5. Add your knowledge base
Drop your files (any mix of `.pdf`, `.docx`, `.txt`, `.md`, `.csv`) into a
folder, e.g. `./my_kb/`. This is the same content your RAG app was built on —
used here to generate realistic test questions with known ground truth.

### 6. Generate a test set
```bash
python main.py generate-testset --kb ./my_kb --out testset.json --num 20
```
This chunks your KB, and for each sampled chunk asks the OpenRouter judge
model to write one factual / multi-hop / reasoning question plus its
ground-truth answer (grounded only in that chunk). Review `testset.json`
before running a full eval — swap in your own hand-written questions here too
if you prefer.

### 7. Run the evaluation

You can run standard evaluation:
```bash
python main.py run-eval --testset testset.json
```

Or run evaluation matching the **Langfuse SDK custom evaluator** pattern (using the new `EvaluationContext` signature):
```bash
python main.py run-experiment --testset testset.json
```

### 8. Review results in Langfuse
Open your project at https://cloud.langfuse.com → **Traces**, filter by tag
`ragas-eval` (or your custom `trace_name_prefix`/`tags` from `config.yaml`).
Each trace shows the question/answer/contexts and its RAGAS scores.

---

## SDK Custom Evaluators (`src/langfuse_evaluators.py`)

This integration provides the `EvaluationContext`, `EvaluationResult`, and `Score` structures to run evaluations natively:
- Code copy-pasteable directly as custom code evaluators inside the Langfuse Cloud console UI.
- Local custom evaluator hooks execution inside experiments.
