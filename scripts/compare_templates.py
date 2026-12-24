"""Chat templates of real models: `inferllm-rs template` against transformers' `apply_chat_template`.

Usage: python scripts/compare_templates.py INFERLLM TEMPLATE.jinja|MODEL.gguf [...] [-v]

llama.cpp keeps a collection in models/templates. Every template renders several conversations,
with and without tools, system message, reasoning and generation prompt. A template that refuses
a conversation must be refused by both. Exits with 1 when any text differs.
Needs transformers, jinja2 and, for GGUF files, gguf.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from transformers.utils import chat_template_utils as hf

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "The weather of a city <now>.\nIn a line of its own.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "Name of the city"},
            "units": {"type": "string", "enum": ["c", "f"], "default": "c"},
            "days": {"type": ["integer", "null"], "minimum": 1},
            "where": {"type": "array", "items": {"type": "number"}}},
            "required": ["city"]}}},
    {"type": "function", "function": {"name": "ping", "description": "Nothing", "parameters": {"type": "object", "properties": {}}}},
]


def message(role, content, **more):
    return {"role": role, "content": content, **more}


def call(arguments, id="call00001"):
    return {"id": id, "type": "function", "function": {"name": "get_weather", "arguments": arguments}}


USER = message("user", "  What is 2 + 2? Say it in ñ & <b>.\n")
PLAIN = [USER, message("assistant", "It is 4."), message("user", "And 3 + 3?")]
SYSTEM = [message("system", "Be brief.")]
THOUGHT = [USER, message("assistant", "<think>\nTwo and two.\n</think>\n\nIt is 4."), message("user", "Sure?")]
CALLS = [message("user", "Weather in Lima?"),
         message("assistant", "", tool_calls=[call({"city": "Lima", "days": 2, "where": [1.5, -2]})]),
         message("tool", '{"t": 21.5, "sky": "clear"}', name="get_weather", tool_call_id="call00001"),
         message("assistant", "21.5 degrees."), message("user", "Thanks. In Oslo?")]
CASES = {
    "user": (SYSTEM[:0] + [USER], {}, True),
    "turns": (PLAIN, {}, True),
    "system": (SYSTEM + PLAIN, {}, True),
    "no prompt": (SYSTEM + PLAIN[:2], {}, False),
    "thought": (THOUGHT, {}, True),
    "no thinking": (PLAIN, {"enable_thinking": False}, True),
    "reasoning": ([USER, message("assistant", "It is 4.", reasoning_content="Two and two."), message("user", "Sure?")], {"enable_thinking": True}, True),
    "tools": (SYSTEM + PLAIN, {"tools": TOOLS}, True),
    "calls": (CALLS, {"tools": TOOLS}, True),
    "two calls": (CALLS[:1] + [message("assistant", None, tool_calls=[call({"city": "Lima"}), call({"city": "Oslo"}, "call00002")])]
                  + CALLS[2:3] + [message("tool", "rain", name="get_weather", tool_call_id="call00002")], {"tools": TOOLS}, True),
    "parts": ([message("user", [{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}])], {}, True),
    "wrong order": ([message("assistant", "Hi."), message("assistant", "Hi.")], {}, True),
}

ap = argparse.ArgumentParser()
ap.add_argument("forja", type=Path)
ap.add_argument("templates", nargs="+", type=Path)
ap.add_argument("-v", action="store_true")
args = ap.parse_args()


def source(path):
    """The template and the special tokens that both sides get."""
    if path.suffix != ".gguf":
        return path.read_text(), {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>"}, ["--template", str(path)]
    from gguf import GGUFReader
    r = GGUFReader(path)
    get = lambda k: r.fields[k].contents() if k in r.fields else None
    tokens = get("tokenizer.ggml.tokens")
    names = dict(bos="bos", eos="eos", unknown="unk", padding="pad")
    ids = {f"{short}_token": get(f"tokenizer.ggml.{long}_token_id") for long, short in names.items()}
    return get("tokenizer.chat_template"), {k: tokens[i] for k, i in ids.items() if i is not None}, ["-m", str(path)]


counts = {"same": 0, "both refuse": 0, "DIFF": 0}
with tempfile.TemporaryDirectory() as d:
    file = Path(d) / "messages.json"
    for path in args.templates:
        template, tokens, flags = source(path)
        shown = []
        for name, (messages, extra, prompt) in CASES.items():
            variables = {**(tokens if flags[0] == "--template" else {}), **extra}
            file.write_text(json.dumps(messages))
            # transformers takes the tools apart from the other variables.
            more = {k: v for k, v in {**tokens, **extra}.items() if k != "tools"}
            try:
                want = hf.render_jinja_template([hf._normalize_chat_messages(messages)], tools=extra.get("tools"), chat_template=template, add_generation_prompt=prompt, **more)[0][0]
            except Exception as e:
                want = e
            r = subprocess.run([str(args.forja), "template", *flags, "--messages", str(file), "--vars", json.dumps(variables),
                                *([] if prompt else ["--no-generation-prompt"])], capture_output=True)
            got = r.stdout.decode() if r.returncode == 0 else RuntimeError(r.stderr.decode().strip()[-300:])
            if isinstance(want, Exception) and isinstance(got, Exception):
                kind = "both refuse"
            else:
                kind = "same" if got == want else "DIFF"
            counts[kind] += 1
            if kind == "DIFF" or args.v:
                shown.append(f"  {kind}: {name}")
            if kind == "DIFF":
                if isinstance(got, Exception) or isinstance(want, Exception):
                    shown.append(f"    want {want!r:.300}\n    got  {got!r:.300}")
                else:
                    i = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                    shown.append(f"    at {i}: want {want[max(0, i - 40):i + 60]!r}\n    {' ' * len(f'at {i}:')} got  {got[max(0, i - 40):i + 60]!r}")
            elif args.v and kind == "both refuse":
                shown.append(f"    want {want!r:.200}\n    got  {got!r:.200}")
        if shown:
            print(path.name, *shown, sep="\n")
print(len(args.templates), "templates:", ", ".join(f"{n} {k}" for k, n in counts.items()))
sys.exit(counts["DIFF"] > 0)
