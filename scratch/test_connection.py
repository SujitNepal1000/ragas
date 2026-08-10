import os
from dotenv import load_dotenv
import requests
from langfuse import Langfuse

def test_connections():
    load_dotenv(".env")
    print("Loaded environment variables from .env")
    
    # 1. Test OpenRouter Connection
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    judge_model = os.environ.get("OPENROUTER_JUDGE_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")
    base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    
    print(f"\n--- Testing OpenRouter Connection ---")
    print(f"Base URL: {base_url}")
    print(f"Model: {judge_model}")
    print(f"API Key (first 10 chars): {openrouter_key[:10] if openrouter_key else 'None'}...")
    
    try:
        headers = {
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://langfuse-ragas-eval.local",
            "X-Title": "langfuse-ragas-eval-test",
        }
        body = {
            "model": judge_model,
            "messages": [{"role": "user", "content": "Hello. Respond with one word: Success."}],
            "max_tokens": 5
        }
        resp = requests.post(f"{base_url}/chat/completions", headers=headers, json=body, timeout=15)
        if resp.status_code == 200:
            result = resp.json()
            completion = result["choices"][0]["message"]["content"].strip()
            print(f"OpenRouter connection successful! Response: {completion}")
        else:
            print(f"OpenRouter connection failed with status code {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"OpenRouter test encountered an error: {e}")
        
    # 2. Test Langfuse Connection
    lf_public = os.environ.get("LANGFUSE_PUBLIC_KEY")
    lf_secret = os.environ.get("LANGFUSE_SECRET_KEY")
    lf_host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com")
    
    print(f"\n--- Testing Langfuse Connection ---")
    print(f"Host: {lf_host}")
    print(f"Public Key (first 10 chars): {lf_public[:10] if lf_public else 'None'}...")
    print(f"Secret Key (first 10 chars): {lf_secret[:10] if lf_secret else 'None'}...")
    
    try:
        langfuse_client = Langfuse(
            public_key=lf_public,
            secret_key=lf_secret,
            host=lf_host
        )
        auth_ok = langfuse_client.auth_check()
        if auth_ok:
            print("Langfuse credentials are valid and successfully authenticated!")
        else:
            print("Langfuse credentials verification failed.")
    except Exception as e:
        print(f"Langfuse test encountered an error: {e}")

if __name__ == "__main__":
    test_connections()
