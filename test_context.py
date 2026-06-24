from context import fit_context


def roles(msgs):
    return [m["role"] for m in msgs]


def test_basic_example():
    messages = [
        {"role": "user", "content": "...", "tokens": 500},
        {"role": "assistant", "content": "...", "tokens": 800},
        {"role": "tool", "content": "...", "tokens": 1200},
        {"role": "assistant", "content": "...", "tokens": 600},
        {"role": "user", "content": "...", "tokens": 300},
    ]
    out = fit_context(200, messages, 4000)
    assert out[-1]["tokens"] == 300          # newest always in
    assert out[0]["role"] == "user"          # starts on a user turn
    used = 200 + sum(m["tokens"] for m in out)
    assert used <= 4000


def test_drops_leading_non_user():
    messages = [
        {"role": "user", "content": "a", "tokens": 100},
        {"role": "assistant", "content": "b", "tokens": 100},
        {"role": "tool", "content": "c", "tokens": 100},
        {"role": "assistant", "content": "d", "tokens": 100},
        {"role": "user", "content": "e", "tokens": 100},
    ]
    out = fit_context(0, messages, 320)  # room for ~3 messages
    assert roles(out)[0] == "user"


def test_newest_always_included():
    messages = [{"role": "user", "content": "huge", "tokens": 9999}]
    out = fit_context(200, messages, 4000)
    assert len(out) == 1
    assert out[0]["tokens"] == 9999


def test_empty():
    assert fit_context(200, [], 4000) == []


def test_all_fit():
    messages = [
        {"role": "user", "content": "1", "tokens": 50},
        {"role": "assistant", "content": "2", "tokens": 50},
        {"role": "user", "content": "3", "tokens": 50},
    ]
    out = fit_context(100, messages, 4000)
    assert len(out) == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all passed")
