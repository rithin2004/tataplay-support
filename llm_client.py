"""Chat API client. Uses mock_llm by default; set LLM_MODE=live and LLM_API_KEY for a real endpoint."""
import os
import time

import requests

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

stats = {"posts": 0, "rate_limited": 0, "last_finish_reason": None}


def reset_stats():
    """Reset the request counters."""
    stats["posts"] = 0
    stats["rate_limited"] = 0
    stats["last_finish_reason"] = None


def build_headers(api_key):
    """Request headers."""
    return {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"}


def build_payload(messages, temperature, max_tokens):
    """Request body."""
    return {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}


def send_request(headers, payload):
    """Send one request to the mock, or to the real endpoint in live mode."""
    stats["posts"] = stats["posts"] + 1
    if os.environ.get("LLM_MODE") == "live":
        return requests.post(mock_llm.URL, headers=headers, json=payload, timeout=60)
    return mock_llm.post(mock_llm.URL, headers=headers, json=payload)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return the reply text.

    429 is retried up to 3 times, waiting BASE_DELAY * 2**n seconds. 400, 401 and 404 raise at once.
    A reply cut off by the token limit (finish_reason "length") is noted.
    """
    if os.environ.get("LLM_MODE") == "live":
        api_key = os.environ.get("LLM_API_KEY")
        if not api_key:
            raise ValueError("LLM_MODE=live needs the key in the environment variable LLM_API_KEY")
    else:
        api_key = "demo-key"
    headers = build_headers(api_key)
    payload = build_payload(messages, temperature, max_tokens)

    retries_used = 0
    while True:
        response = send_request(headers, payload)
        status = response.status_code
        if status == 200:
            choice = response.json()["choices"][0]
            stats["last_finish_reason"] = choice["finish_reason"]
            if choice["finish_reason"] == "length":
                print("reply cut off: finish_reason = length")
            return choice["message"]["content"]
        if status == 429:
            stats["rate_limited"] = stats["rate_limited"] + 1
            if retries_used >= MAX_RETRIES:
                raise ValueError("the chat API stayed rate limited (429) after " + str(MAX_RETRIES) + " retries")
            time.sleep(BASE_DELAY * 2 ** retries_used)
            retries_used = retries_used + 1
            continue
        if status == 400 or status == 401 or status == 404:
            message = response.json()["error"]["message"]
            raise ValueError("the chat API refused the request with status " + str(status) + ": " + message)
        raise ValueError("the chat API answered with the unexpected status " + str(status))
