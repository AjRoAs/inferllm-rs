"""Writes tests/data/tool_calls.json: what the official chat template of each family writes for an answer that thinks,
says something and calls two tools, which is what its models write.

    python scripts/gen_tool_calls.py LLAMA_CPP/models/templates   (needs jinja2)
"""

import json
import re
import sys
from pathlib import Path

from jinja2.sandbox import SandboxedEnvironment

NAMES = ["deepseek-ai-DeepSeek-R1-Distill-Qwen-32B", "deepseek-ai-DeepSeek-V3.1", "deepseek-ai-DeepSeek-V3.2", "moonshotai-Kimi-K2",
         "Kimi-K2-Thinking", "MiniMax-M2", "mistralai-Ministral-3-14B-Reasoning-2512", "Mistral-Small-3.2-24B-Instruct-2506",
         "google-gemma-4-31B-it", "Qwen3.5-4B", "Qwen3-Coder", "GLM-4.6", "GLM-4.7-Flash", "Qwen-Qwen3-0.6B",
         "meta-llama-Llama-3.1-8B-Instruct", "mistralai-Mistral-Nemo-Instruct-2407", "openai-gpt-oss-120b",
         "Cohere2MoE", "CohereForAI-c4ai-command-r7b-12-2024-tool_use",
         "LFM2.5-8B-A1B"]
# What the model writes last, which ends the text.
ENDS = ["<|im_end|>", "<EOS>", "<｜end▁of▁sentence｜>", "[e~[", "<|tool_response>", "<|eot_id|>", "<|user|>", "<|call|>",
        "<|END_OF_TURN_TOKEN|>"]
TOOLS = [
    {"name": "weather", "description": "d", "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "c"}, "days": {"type": "integer", "description": "n"},
        "code": {"type": "string", "description": "s"}, "tags": {"type": "array", "items": {"type": "string"}, "description": "t"},
        "more": {"type": "object", "description": "o"}}, "required": ["city"]}},
    {"name": "now", "description": "e", "parameters": {"type": "object", "properties": {}}},
]
# A text that looks like a number, another with signs of the formats, and values inside others.
GIVEN = {"city": "A Coruña \"x\"\n</b> {y}", "days": 3, "code": "0042", "tags": ["a", "{b}"], "more": {"deep": [1.5, True, None, {}]}}


def environment():
    env = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def fail(why):
        raise ValueError(why)

    env.filters["tojson"] = tojson
    env.filters["from_json"] = json.loads
    env.globals.update(raise_exception=fail, strftime_now=lambda _: "2026-01-01")
    return env


def answer(name, template, calls, said):
    """Where the prompt ends, and what the model writes."""
    numbered = [{"type": "function", "id": f"functions.{f}:{i}" if "Kimi" in name else f"abcdefgh{i}",
                 "function": {"name": f, "arguments": a}} for i, (f, a) in enumerate(calls)]
    message = {"role": "assistant", "content": said, "reasoning_content": "Pienso.", "reasoning": "Pienso.", "tool_calls": numbered}
    if re.search("gpt-oss|LFM", name):
        message["thinking"] = "Pienso."
    if "Ministral" in name:
        message["content"] = [{"type": "thinking", "thinking": "Pienso."}] + ([{"type": "text", "text": said}] if said else [])
    given = {"tools": [{"type": "function", "function": t} for t in TOOLS], "bos_token": "<BOS>", "eos_token": "<EOS>",
             "enable_thinking": True, "thinking": True}
    user = [{"role": "user", "content": "hola"}]
    prompt = template.render(messages=user, add_generation_prompt=True, **given)
    whole = template.render(messages=user + [message], add_generation_prompt=False, **given)
    if not whole.startswith(prompt):
        # These take the thinking out of the past, and with it how the prompt ends.
        prompt = re.sub(r"<think>\n$", "", prompt)
        assert whole.startswith(prompt), name
    text = whole[len(prompt):]
    return prompt[-30:], text[:min([text.index(end) for end in ENDS if end in text] + [len(text)])]


out = []
for name in NAMES:
    source = (Path(sys.argv[1]) / f"{name}.jinja").read_text(encoding="utf-8")
    # A tag of transformers, to train, that writes nothing.
    template = environment().from_string(re.sub(r"(end)?generation -%", "set _ = 0 -%", source))
    calls = [("weather", GIVEN), ("now", {})]
    # It can only call one.
    for some in (calls[:1], calls) if "Llama-3.1" not in name and "gpt-oss" not in name else (calls[:1],):
        # That of gpt-oss refuses a call with both a thought and a text, and those of Cohere drop the text.
        for said in ("", "Voy.") if not re.search("gpt-oss|Cohere", name) else ("",):
            tail, text = answer(name, template, some, said)
            out.append({"name": name, "tail": tail, "text": text, "thinks": "Pienso." in text, "says": said if said in text else "",
                        "calls": [[f, a] for f, a in some]})
path = Path(__file__).parent.parent / "tests/data/tool_calls.json"
lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in [{"tools": TOOLS}] + out)
path.write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")
print(len(out), "cases")
