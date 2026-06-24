import os
import time
import json
import urllib.request
import urllib.error


# Paste your OpenRouter key here (starts with "sk-or-..."). Leave it as ""
# to fall back to the OPENROUTER_API_KEY environment variable instead.
API_KEY = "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"


ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

# Primary model plus a few fallbacks. Small models first — they respond much
# faster than the big 70B/80B ones. The free pool gets rate-limited a lot, so
# if one returns 429 we retry briefly and then move to the next. Put your
# preferred model first with DOCCHAT_MODEL.
MODELS = [
    os.environ.get("DOCCHAT_MODEL", "meta-llama/llama-3.2-3b-instruct:free"),
    "openai/gpt-oss-20b:free",
    "google/gemma-4-31b-it:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "meta-llama/llama-3.3-70b-instruct:free",
]


class LLMError(Exception):
    pass


# Filled in after each call with the real token counts reported by OpenRouter,
# e.g. {"prompt_tokens": 120, "completion_tokens": 18, "total_tokens": 138}.
last_usage = {}


def ask(messages, temperature=0.3, max_retries=2):
    key = API_KEY or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise LLMError("Set your key in llm.py (API_KEY) or via OPENROUTER_API_KEY")

    models = list(dict.fromkeys(MODELS))  # de-dupe, keep order
    last_err = None

    for model in models:
        for attempt in range(max_retries + 1):
            try:
                data = _post(model, key, messages, temperature)
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                body = e.read().decode()
                last_err = "%s on %s: %s" % (e.code, model, body)
                # Rate limited upstream -> wait and retry the same model.
                if e.code == 429 and attempt < max_retries:
                    time.sleep(_retry_after(body))
                    continue
                break  # anything else: give up on this model, try the next

    raise LLMError("all models failed; last error: " + str(last_err))


def stream(messages, on_token, temperature=0.3, max_retries=2):
    """Same as ask(), but calls on_token(text) for each chunk as it arrives
    and returns the full answer at the end. Feels much faster since output
    starts immediately instead of waiting for the whole reply."""
    key = API_KEY or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise LLMError("Set your key in llm.py (API_KEY) or via OPENROUTER_API_KEY")

    models = list(dict.fromkeys(MODELS))
    last_err = None

    for model in models:
        for attempt in range(max_retries + 1):
            try:
                return _stream_post(model, key, messages, temperature, on_token)
            except urllib.error.HTTPError as e:
                body = e.read().decode()
                last_err = "%s on %s: %s" % (e.code, model, body)
                if e.code == 429 and attempt < max_retries:
                    time.sleep(_retry_after(body))
                    continue
                break

    raise LLMError("all models failed; last error: " + str(last_err))


def _post(model, key, messages, temperature):
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }).encode()

    req = urllib.request.Request(
        ENDPOINT,
        data=payload,
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    global last_usage
    last_usage = data.get("usage", {})
    return data


def _stream_post(model, key, messages, temperature, on_token):
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
        "usage": {"include": True},  # ask OpenRouter to report token counts
    }).encode()

    req = urllib.request.Request(
        ENDPOINT,
        data=payload,
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
        },
    )

    global last_usage
    last_usage = {}
    full = []
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if chunk.get("usage"):
                last_usage = chunk["usage"]
            try:
                delta = chunk["choices"][0]["delta"].get("content")
            except (KeyError, IndexError):
                delta = None
            if delta:
                full.append(delta)
                on_token(delta)
    return "".join(full)


def _retry_after(body, default=5):
    try:
        meta = json.loads(body)["error"]["metadata"]
        secs = int(float(meta.get("retry_after_seconds", default)))
        return min(secs + 1, 30)
    except Exception:
        return default
