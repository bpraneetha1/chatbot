def fit_context(system_prompt_tokens, messages, max_tokens):
    """Pick the most recent messages that fit in the budget.

    The newest message (last in the list) is always kept. We then walk
    backwards adding older messages until we'd blow the budget.

    The returned history has to begin with a user turn, otherwise the model
    gets confused about who's talking. So if we end up with an assistant/tool
    message at the front we trim those off.
    """
    if not messages:
        return []

    budget = max_tokens - system_prompt_tokens
    newest = messages[-1]

    if newest["tokens"] > budget:
        # Nothing we can do, the latest question alone is too big.
        return [newest]

    picked = [newest]
    used = newest["tokens"]

    for msg in reversed(messages[:-1]):
        if used + msg["tokens"] > budget:
            break
        picked.append(msg)
        used += msg["tokens"]

    picked.reverse()

    # Drop leading assistant/tool turns, but never drop the newest message.
    while len(picked) > 1 and picked[0]["role"] != "user":
        picked.pop(0)

    return picked


def total_tokens(system_prompt_tokens, messages):
    return system_prompt_tokens + sum(m["tokens"] for m in messages)
