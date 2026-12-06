import os
import sys
import time
import requests

sys.path.append(".")
import mock_llm

MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
BASE_DELAY = 0.05
MAX_RETRIES = 3

stats = {"rate_limited": 0, "last_finish_reason": None}


class LLMError(Exception):
    """Raised when the chat API returns an error we should not retry."""
    pass


def reset_stats():
    """Set the rate-limit counter back to zero before a new run."""
    stats["rate_limited"] = 0
    stats["last_finish_reason"] = None


def call_llm(messages, temperature=0.0, max_tokens=300, url=None):
    """Send a list of chat messages to the model and return the reply text.

    By default the offline mock_llm is used. If the environment variable
    LLM_MODE is set to "live", the same request goes to the real endpoint with
    requests.post, and the key is read from the environment variable
    OPENROUTER_API_KEY. Retries only on 429 (at most 3 times, waiting
    BASE_DELAY * 2**n seconds before retry n). 400, 401 and 404 raise LLMError
    straight away. If the reply was cut short (finish_reason "length") a note is printed.
    """
    if os.environ.get("LLM_MODE") == "live":
        post = requests.post
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if url is None:
            url = LIVE_URL
    else:
        post = mock_llm.post
        key = "mock-key"
        if url is None:
            url = mock_llm.URL

    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}

    for n in range(MAX_RETRIES + 1):
        resp = post(url, headers=headers, json=payload, timeout=30)

        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            stats["last_finish_reason"] = choice["finish_reason"]
            if choice["finish_reason"] == "length":
                print("note: reply was cut off because max_tokens =", max_tokens)
            return choice["message"]["content"]

        if resp.status_code == 429:
            stats["rate_limited"] += 1
            if n == MAX_RETRIES:
                break
            time.sleep(BASE_DELAY * 2 ** n)
            continue

        if resp.status_code in (400, 401, 404):
            raise LLMError("request failed with status " + str(resp.status_code) + ": " + resp.text)

        raise LLMError("unexpected status " + str(resp.status_code))

    raise LLMError("still rate limited after 3 retries")
