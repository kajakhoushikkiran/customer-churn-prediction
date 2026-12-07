
import os
import time
import requests
import part_d.mock_llm as mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Call the configured chat API and return assistant text on HTTP 200."""
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        url = os.getenv("LLM_URL")
        api_key = os.getenv("LLM_API_KEY")

        if not url or not api_key:
            raise RuntimeError("Live mode requires LLM_URL and LLM_API_KEY.")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    else:
        url = mock_llm.URL
        headers = {
            "Authorization": "Bearer mock-offline-token",
            "Content-Type": "application/json"
        }

    retries = 0

    while True:
        if live_mode:
            response = requests.post(
                url, headers=headers, json=payload, timeout=30
            )
        else:
            response = mock_llm.post(
                url, headers=headers, json=payload
            )

        if response.status_code == 429 and retries < MAX_RETRIES:
            time.sleep(BASE_DELAY * (2 ** retries))
            retries += 1
            continue

        if response.status_code != 200:
            raise RuntimeError(
                f"HTTP {response.status_code}: {response.text}"
            )

        try:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                f"Invalid response format: {error}"
            ) from error
