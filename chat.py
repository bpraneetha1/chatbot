import sys

from context import fit_context, total_tokens
from docs import load, chunk, find_relevant, estimate_tokens
from llm import stream, last_usage, LLMError
import llm


# Windows consoles default to cp1252 and choke on characters the model
# sometimes returns (curly quotes, narrow spaces, etc). Force UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


MAX_TOKENS = 4000
SYSTEM = (
    "You answer questions using only the document excerpts provided. "
    "If the answer isn't in them, say you don't know."
)
SYSTEM_TOKENS = estimate_tokens(SYSTEM)


def build_system_prompt(context_chunks):
    joined = "\n\n---\n\n".join(context_chunks)
    return SYSTEM + "\n\nDocument:\n" + joined


def main(doc_path):
    text = load(doc_path)
    chunks = chunk(text)
    print("Loaded %s (%d chunks). Ask away, Ctrl-C to quit.\n" % (doc_path, len(chunks)))

    history = []
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue

        history.append({"role": "user", "content": q, "tokens": estimate_tokens(q)})

        relevant = find_relevant(chunks, q)
        system = build_system_prompt(relevant)
        sys_tokens = estimate_tokens(system)

        kept = fit_context(sys_tokens, history, MAX_TOKENS)

        wire = [{"role": "system", "content": system}]
        wire += [{"role": m["role"], "content": m["content"]} for m in kept]

        try:
            sys.stdout.write("\nbot> ")
            sys.stdout.flush()
            answer = stream(wire, lambda t: (sys.stdout.write(t), sys.stdout.flush()))
            u = llm.last_usage
            if u:
                print("\n[tokens] prompt=%s completion=%s total=%s\n" % (
                    u.get("prompt_tokens", "?"),
                    u.get("completion_tokens", "?"),
                    u.get("total_tokens", "?"),
                ))
            else:
                print("\n")
        except LLMError as e:
            print("!! " + str(e) + "\n")
            history.pop()  # don't keep a turn we couldn't answer
            continue

        history.append({
            "role": "assistant",
            "content": answer,
            "tokens": estimate_tokens(answer),
        })


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python chat.py <document.txt>")
        sys.exit(1)
    main(sys.argv[1])
