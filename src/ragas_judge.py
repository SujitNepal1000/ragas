"""
Wires up the "LLM-as-judge" used by RAGAS metrics:
  - Judge LLM  -> OpenRouter (free-tier model), OpenAI-compatible endpoint
  - Embeddings -> local sentence-transformers model (free, no API key needed;
                  OpenRouter does not currently serve an embeddings endpoint)
"""
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


def build_ragas_judge(
    openrouter_api_key: str,
    judge_model: str,
    base_url: str,
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
):
    chat_llm = ChatOpenAI(
        model=judge_model,
        api_key=openrouter_api_key,
        base_url=base_url,
        temperature=0.0,
        default_headers={
            "HTTP-Referer": "https://langfuse-ragas-eval.local",
            "X-Title": "langfuse-ragas-eval",
        },
    )
    ragas_llm = LangchainLLMWrapper(chat_llm)

    hf_embeddings = HuggingFaceEmbeddings(model_name=local_embedding_model)
    ragas_embeddings = LangchainEmbeddingsWrapper(hf_embeddings)

    return ragas_llm, ragas_embeddings
