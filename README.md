# docchat

A tiny chatbot that answers questions about a text document, with a context
window that never overflows the model's 4000-token limit.

## Files

- `context.py` — `fit_context()`, the message-packing logic.
- `docs.py` — load/chunk a document and pick relevant pieces.
- `llm.py` — thin OpenRouter client (free models).
- `chat.py` — the interactive loop.
- `test_context.py` — tests for the packing rules.

## Setup

Needs Python 3.8+. No third-party packages.

Grab a free key at https://openrouter.ai/keys and set it:

    setx OPENROUTER_API_KEY "sk-or-..."     # Windows, new shell after this

## Run

    python chat.py mydoc.txt

Pick a different free model if you like:

    set DOCCHAT_MODEL=mistralai/mistral-7b-instruct:free

## Tests

    python test_context.py
