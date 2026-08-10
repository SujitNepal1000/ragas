"""
Generates a synthetic test set (question, ground_truth, reference_contexts)
from your knowledge base chunks, using an OpenRouter free-tier model.

This intentionally avoids RAGAS's built-in TestsetGenerator (which assumes
an OpenAI-shaped pipeline and is heavier to configure) in favor of a small,
transparent, easily-editable prompt loop that works with any OpenRouter model.
"""
import json
import os
import random
from typing import List

from langchain_openai import ChatOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from .kb_loader import Chunk

_PROMPT_TEMPLATE = """You are creating an evaluation question for a RAG system test set.

Given the CONTEXT below, write ONE {qtype} question that can be answered
using ONLY the information in the context, plus its ground-truth answer.

Question types:
- factual: a direct question with a clear, short answer stated in the context
- multi_hop: requires connecting two or more facts in the context
- reasoning: requires a brief inference beyond a direct lookup, still grounded in the context

CONTEXT:
\"\"\"
{context}
\"\"\"

Respond ONLY with valid JSON, no markdown fences, in this exact shape:
{{"question": "...", "ground_truth": "..."}}
"""


def _make_llm(api_key: str, model: str, base_url: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.7,
        default_headers={
            "HTTP-Referer": "https://langfuse-ragas-eval.local",
            "X-Title": "langfuse-ragas-eval",
        },
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=20))
def _generate_one(llm: ChatOpenAI, chunk: Chunk, qtype: str) -> dict:
    prompt = _PROMPT_TEMPLATE.format(context=chunk.content, qtype=qtype)
    resp = llm.invoke(prompt)
    text = resp.content.strip()
    # strip accidental code fences
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    data = json.loads(text)
    return {
        "question": data["question"].strip(),
        "ground_truth": data["ground_truth"].strip(),
        "reference_contexts": [chunk.content],
        "source": chunk.source,
    }


def generate_testset(
    chunks: List[Chunk],
    num_questions: int,
    question_types: List[str],
    api_key: str,
    model: str,
    base_url: str,
    seed: int = 42,
) -> List[dict]:
    """Randomly samples chunks (without repeats until exhausted) and asks the
    judge model to produce one Q/A pair per chunk. Returns a list of dicts:
    {question, ground_truth, reference_contexts, source}
    """
    random.seed(seed)
    llm = _make_llm(api_key, model, base_url)

    pool = chunks.copy()
    random.shuffle(pool)
    if len(pool) < num_questions:
        # allow re-sampling with replacement if KB is small
        pool = (pool * (num_questions // len(pool) + 1))[:num_questions]
    else:
        pool = pool[:num_questions]

    testset = []
    for i, chunk in enumerate(pool):
        qtype = question_types[i % len(question_types)]
        try:
            item = _generate_one(llm, chunk, qtype)
            testset.append(item)
            print(f"[testset_generator] ({i+1}/{len(pool)}) [{qtype}] {item['question']}")
        except Exception as e:
            print(f"[testset_generator] WARNING: skipped chunk {chunk.chunk_id}: {e}")

    return testset


def save_testset(testset: List[dict], path: str = "testset.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(testset, f, indent=2, ensure_ascii=False)
    print(f"[testset_generator] Saved {len(testset)} questions -> {path}")


def load_testset(path: str = "testset.json") -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
