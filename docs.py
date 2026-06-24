import re


def estimate_tokens(text):
    # Rough but good enough: roughly 4 characters per token for English text.
    # Avoids pulling in tiktoken just to count.
    return max(1, len(text) // 4)


def load(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def chunk(text, target_tokens=400):
    """Split a document into paragraph-ish chunks of about target_tokens each."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks = []
    buf = []
    buf_tokens = 0
    for p in paras:
        t = estimate_tokens(p)
        if buf and buf_tokens + t > target_tokens:
            chunks.append("\n\n".join(buf))
            buf, buf_tokens = [], 0
        buf.append(p)
        buf_tokens += t

    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def find_relevant(chunks, question, top_n=3):
    """Cheap keyword overlap ranking. No embeddings, no extra deps."""
    words = set(re.findall(r"\w+", question.lower()))

    scored = []
    for c in chunks:
        cwords = re.findall(r"\w+", c.lower())
        hits = sum(1 for w in cwords if w in words)
        scored.append((hits, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for score, c in scored[:top_n] if score > 0] or chunks[:top_n]
