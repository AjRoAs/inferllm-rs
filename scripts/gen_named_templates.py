"""Writes tests/data/named_templates.json: what llama.cpp makes of some conversations with each of the
templates that it knows by a name. Needs llama-cpp-python.

    python scripts/gen_named_templates.py
"""

import ctypes
import json
import pathlib

import llama_cpp

S, U, A, T = "system", "user", "assistant", "tool"
CONVERSATIONS = [
    [(U, "hi")],
    [(S, " Be brief.\n"), (U, " What's 1+1? "), (A, " It's 2.\n"), (U, "Sure?")],
    [(U, "a"), (A, "b"), (U, "c"), (A, "d\n")],
    [(S, "one"), (S, "two"), (U, "a"), (U, "b"), (A, "c"), (S, "three"), (T, " 42 "), (U, "é 😀")],
    [(S, "alone")],
    [(A, "first"), (S, "late"), (A, "second"), (U, "")],
    [("function", "x"), (U, "y"), ("assistant_tool_call", "z")],
]


def render(name, messages, answer):
    chat = (llama_cpp.llama_chat_message * len(messages))()
    for one, (role, content) in zip(chat, messages):
        one.role, one.content = role.encode(), content.encode()
    out = ctypes.create_string_buffer(1 << 16)
    size = llama_cpp.llama_chat_apply_template(name.encode(), chat, len(messages), answer, out, len(out))
    assert 0 <= size <= len(out), name
    return out.raw[:size].decode()


apply = llama_cpp.llama_cpp._lib.llama_chat_builtin_templates
apply.argtypes, apply.restype = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t], ctypes.c_int32
names = (ctypes.c_char_p * 200)()
names = [name.decode() for name in names[: apply(names, 200)]]
out = {
    "conversations": [[{"role": r, "content": c} for r, c in messages] for messages in CONVERSATIONS],
    "templates": {n: [[render(n, m, a) for a in (False, True)] for m in CONVERSATIONS] for n in sorted(names)},
}
path = pathlib.Path(__file__).parent.parent / "tests/data/named_templates.json"
path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
print(len(names), "templates")
