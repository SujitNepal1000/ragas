<<<<<<< HEAD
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
├── main.py                  # CLI entrypoint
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
    └── langfuse_reporter.py        # pushes traces + scores to Langfuse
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
  any `:free` model from https://openrouter.ai/models?max_price=0
  (e.g. `meta-llama/llama-3.1-8b-instruct:free`).
- **Langfuse Cloud**: create/open a project at https://cloud.langfuse.com →
  Settings → API Keys → copy the public + secret key.
- **Your target app's** API key/token (whatever it already uses).

### 3. Configure secrets
```bash
cp .env.example .env
# edit .env and fill in OPENROUTER_API_KEY, LANGFUSE_PUBLIC_KEY,
# LANGFUSE_SECRET_KEY, TARGET_APP_BASE_URL, TARGET_APP_API_KEY
```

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
```bash
python main.py run-eval --testset testset.json
```
For each question this:
1. Calls your app (`app_client.py`) and captures its answer + retrieved contexts
2. Scores the pair with RAGAS: `faithfulness`, `answer_relevancy`,
   `context_precision`, `context_recall`, `answer_correctness` (edit the list
   in `config.yaml` → `ragas_metrics`)
3. Writes `eval_results.csv` (per-question scores) locally
4. Creates one Langfuse trace per question (input/output/contexts/latency)
   and attaches each RAGAS metric as a Langfuse **score**, plus a summary
   trace with the averages

Or do steps 6+7 in one command:
```bash
python main.py all --kb ./my_kb --num 20
```

### 8. Review results in Langfuse
Open your project at https://cloud.langfuse.com → **Traces**, filter by tag
`ragas-eval` (or your custom `trace_name_prefix`/`tags` from `config.yaml`).
Each trace shows the question/answer/contexts and its RAGAS scores; use
Langfuse's **Scores** dashboard to trend metrics over multiple eval runs
(each run gets a unique `run-<timestamp>-<id>` tag for grouping).

---

## Metric reference (what each RAGAS score means)

| Metric | Needs ground truth? | What it measures |
|---|---|---|
| `faithfulness` | No | Is the answer factually grounded in the retrieved contexts (no hallucination)? |
| `answer_relevancy` | No | Does the answer actually address the question asked? |
| `context_precision` | No | Are the retrieved chunks relevant / not noisy? |
| `context_recall` | Yes | Did retrieval surface everything needed to answer correctly? |
| `answer_correctness` | Yes | How factually correct is the answer vs. the ground truth? |

Remove `context_recall` / `answer_correctness` from `config.yaml` if you don't
want to generate/maintain ground-truth answers.

## Notes on the multi-agent side
Since the app under test is a black box here, this harness treats it as
"question in → final answer + contexts out." If your app already sends its
own agent-level spans to the **same Langfuse project**, you can extend
`langfuse_reporter.py` to attach RAGAS scores to those existing traces
instead of creating new ones (via `langfuse_client.trace(id=<existing_trace_id>)`)
— useful once you want per-agent-step evaluation rather than end-to-end only.

## Smoke test (no real app needed)
Want to confirm the harness itself works before wiring up your real app?
Point `config.yaml`'s `target_app.url` at any local echo/mock server that
returns `{"answer": "...", "sources": [{"content": "..."}]}`, run
`python main.py generate-testset --kb ./sample_data --num 4`, then
`python main.py run-eval`.

## Troubleshooting
- **RAGAS metric errors / NaNs** — usually the judge model rate-limited or
  returned unparseable output; free OpenRouter models can be flaky under
  load. Re-run, or switch `OPENROUTER_JUDGE_MODEL` to another `:free` model.
- **Embeddings download slow on first run** — `sentence-transformers`
  downloads the local embedding model (~80MB) once and caches it.
- **`context_recall`/`answer_correctness` look off** — check that your
  generated `ground_truth` values are actually correct; low-quality
  ground truth produces low-quality scores regardless of your app's real
  accuracy.
=======
# ragas
this is a test for ragas integration with langfuse
>>>>>>> 85e373574a14904fad183dc711341a0dc46c98d7
