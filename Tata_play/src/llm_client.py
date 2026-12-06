"""
llm_client.py -- Part D Task 1: Reliable Chat-Completion API Client.

What this module does:
1. Provides call_llm(messages, temperature=0.0, max_tokens=300), which wraps
   chat-completion HTTP POST requests in a safe, reusable client.
2. Uses the supplied offline mock_llm.py by default (no API key or internet needed),
   and can switch to a live OpenRouter-compatible endpoint purely via the
   LLM_MODE=live and OPENROUTER_API_KEY environment variables.
3. Implements exponential-backoff retries ONLY for HTTP 429 (rate limit),
   up to 3 retries with BASE_DELAY = 0.05s (0.05s, 0.10s, 0.20s).
4. Raises clear errors immediately (no retries) on HTTP 400, 401, and 404.
5. Detects and records truncated outputs when finish_reason == "length".
"""

import os
import time
import warnings
import requests

import mock_llm



DEFAULT_MODEL = "openai/gpt-4o-mini"


BASE_DELAY = 0.05


MAX_RETRIES = 3


CLIENT_STATS = {
    "total_http_calls": 0,
    "rate_limits_recovered": 0,
    "length_truncated_calls": 0,
    "last_finish_reason": None,
}


def reset_stats():
    """
    Reset the client statistics counters back to zero.

    Why this exists:
    Just like mock_llm.reset() restarts the mock call counter before each
    independent experiment, reset_stats() lets each Part D task report its own
    exact count of recovered 429 errors and total HTTP requests.
    """
    CLIENT_STATS["total_http_calls"] = 0
    CLIENT_STATS["rate_limits_recovered"] = 0
    CLIENT_STATS["length_truncated_calls"] = 0
    CLIENT_STATS["last_finish_reason"] = None


def get_stats():
    """
    Return a copy of the current LLM client statistics dictionary.

    Output:
        dict: Keys total_http_calls, rate_limits_recovered,
              length_truncated_calls, last_finish_reason.
    """
    return dict(CLIENT_STATS)


def call_llm(
    messages,
    temperature=0.0,
    max_tokens=300,
    url_override=None,
    headers_override=None,
):
    """
    Send a chat-completion request to mock_llm (default) or a live endpoint.

    Input:
        messages (list[dict]): Conversation turns, each with keys 'role' and 'content'.
        temperature (float): Sampling temperature (0.0 = deterministic).
        max_tokens (int): Maximum tokens allowed in the assistant's reply.
        url_override (str | None): Optional endpoint override (used in error demos).
        headers_override (dict | None): Optional headers override (used in error demos).

    Output:
        str: The assistant's generated text content when HTTP 200 is returned.

    Raises:
        RuntimeError: On non-retryable HTTP errors (400, 401, 404), missing live
                      API key, or if HTTP 429 persists after MAX_RETRIES retries.
    """
  
    mode = os.getenv("LLM_MODE", "mock").strip().lower()

    if mode == "live":
     
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "LLM_MODE=live is set, but OPENROUTER_API_KEY is missing from the environment."
            )
        target_url = url_override or os.getenv("LLM_BASE_URL", mock_llm.URL)
        post_fn = requests.post
    else:
     
        api_key = os.getenv("OPENROUTER_API_KEY", "mock-offline-token")
        target_url = url_override or mock_llm.URL
        post_fn = mock_llm.post

    
    headers = (
        dict(headers_override)
        if headers_override is not None
        else {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
    )

  
    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    rate_limited_this_call = 0

   
    for attempt in range(MAX_RETRIES + 1):
        CLIENT_STATS["total_http_calls"] += 1
        resp = post_fn(target_url, headers=headers, json=payload, timeout=30)

        if resp.status_code == 200:
            body = resp.json()
            choice = body["choices"][0]
            finish_reason = choice.get("finish_reason")
            CLIENT_STATS["last_finish_reason"] = finish_reason

       
            if rate_limited_this_call > 0:
                CLIENT_STATS["rate_limits_recovered"] += rate_limited_this_call

            if finish_reason == "length":
                CLIENT_STATS["length_truncated_calls"] += 1
                warnings.warn(
                    "LLM reply truncated because max_tokens limit was reached (finish_reason='length').",
                    RuntimeWarning,
                )

            return choice["message"]["content"]

        if resp.status_code == 429:
     
            if attempt < MAX_RETRIES:
                rate_limited_this_call += 1
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"LLM API rate limit (HTTP 429) persisted after {MAX_RETRIES} retries."
            )

      
        if resp.status_code in (400, 401, 404):
            raise RuntimeError(f"LLM API error HTTP {resp.status_code}: {resp.text}")

        raise RuntimeError(f"Unexpected LLM API HTTP {resp.status_code}: {resp.text}")


def run_client_demonstrations():
    """
    Run the four required Part D Task 1 client demonstrations against mock_llm.

    Demonstrations:
        (a) Missing Authorization header -> 401; wrong URL -> 404.
        (b) max_tokens=3 -> finish_reason="length".
        (c) Stateless behavior: isolated question vs multi-turn memory in messages.
        (d) 30 sequential calls trigger 3 rate limits (429) recovered in 33 HTTP calls.

    Output:
        dict: Observed responses, status codes, finish reasons, and call counts.
    """

    mock_llm.reset()
    reset_stats()
    sample_msgs = [{"role": "user", "content": "Hello"}]

    err_401 = ""
    try:
        call_llm(sample_msgs, headers_override={"Content-Type": "application/json"})
    except RuntimeError as exc:
        err_401 = str(exc)

    err_404 = ""
    try:
        call_llm(sample_msgs, url_override="https://openrouter.ai/api/v1/wrong-url")
    except RuntimeError as exc:
        err_404 = str(exc)

  
    mock_llm.reset()
    reset_stats()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trunc_text = call_llm(
            [{"role": "user", "content": "Explain what you can do."}],
            max_tokens=3,
        )
    trunc_finish_reason = CLIENT_STATS["last_finish_reason"]
    trunc_warned = len(caught) > 0


    mock_llm.reset()
    reset_stats()
    no_history_reply = call_llm([{"role": "user", "content": "What is my name?"}])
    with_history_reply = call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Nice to meet you, Asha!"},
            {"role": "user", "content": "What is my name?"},
        ]
    )


    mock_llm.reset()
    reset_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i + 1}"}])
    loop_stats = get_stats()

    return {
        "error_401": err_401,
        "error_404": err_404,
        "truncation": {
            "text": trunc_text,
            "finish_reason": trunc_finish_reason,
            "warned": trunc_warned,
        },
        "stateless_check": {
            "without_history": no_history_reply,
            "with_history": with_history_reply,
        },
        "rate_limit_loop_30_calls": loop_stats,
    }
