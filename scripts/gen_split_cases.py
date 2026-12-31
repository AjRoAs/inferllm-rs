"""Prints the pre-tokenizer test cases of crates/inferllm-core/src/tokenizer.rs: each text split by llama.cpp's regexes
for each `tokenizer.ggml.pre`, run by the `regex` module (which has \\p{L} and look-ahead).

Usage: python scripts/gen_split_cases.py   (needs regex)
"""

import json

import regex

QWEN2 = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
LLAMA3 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

TEXTS = [
    "Hello world's end, I'M here; they'LL see",
    "1234567 numbers 3.14159 and 2026-12-22",
    "  leading spaces\n\n  and   inner   gaps  ",
    "tabs\tand\r\nwindows\r\n\r\nlines \n",
    "¿Qué tal? ¡Ñandú! café naïve",
    "日本語のテキスト、句読点。",
    "emoji 🦀🔥 mixed!!! ... ---",
    "a\n\n\nb \t\n c",
    "x'y 'tis 'Re 'vE",
    "Ⅻ ½ ٣ numbers",
    "   ",
    "trailing space ",
]

TEKKEN = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"

# Case changes, letters without case next to upper case, combining marks and slashes.
CASES = [
    "camelCase HTTPServer parseJSONFast ABC aB Ab",
    "AB日C 日AB ʰAB ABʰ ǅx",
    "e\u0301te\u0301 \u0301A \u0301\u0301b A\u0301B",
    "https://a.b/c//d\n/e //\r\n/",
]

for name, pattern in (("Qwen2", QWEN2), ("Llama3", LLAMA3), ("Tekken", TEKKEN)):
    for t in TEXTS + (CASES if name == "Tekken" else []):
        words = regex.findall(pattern, t)
        assert "".join(words) == t
        print(f"(Split::{name}, {json.dumps(t, ensure_ascii=False)}, &{json.dumps(words, ensure_ascii=False)}),")

QWEN35 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
# Each one cuts what the ones before left.
HUNYUAN = [
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
]
MORE = [
    "e\u0301te\u0301 \u0301A \u0301\u0301b 5\u0301 !\u0301",
    "日本語のテキスト、abc漢字123kana カナ  5  x",
    "(hola) .config --flag ¡Eh! #1a \u200b\u200b x\u200b\u200b5\x01",
    "a  12345 b   \n 6\n\n7 …«sí»",
]


def isolate(pattern, texts):
    """What the pattern matches and what is between matches, apart."""
    out = []
    for t in texts:
        at = 0
        for m in regex.finditer(pattern, t):
            out += [t[at : m.start()], m.group()]
            at = m.end()
        out.append(t[at:])
    return [t for t in out if t]


for t in TEXTS + MORE:
    print(f"(Split::Qwen35, {json.dumps(t, ensure_ascii=False)}, &{json.dumps(isolate(QWEN35, [t]), ensure_ascii=False)}),")
for t in TEXTS + MORE:
    # A match of the first two stays as it is: the third one cannot cut it.
    cut = [t]
    for pattern in HUNYUAN[:2]:
        cut = isolate(pattern, cut)
    fixed = lambda w: any(regex.fullmatch(p, w) for p in HUNYUAN[:2])
    words = [w for part in cut for w in ([part] if fixed(part) else isolate(HUNYUAN[2], [part]))]
    print(f"(Split::Hunyuan, {json.dumps(t, ensure_ascii=False)}, &{json.dumps(words, ensure_ascii=False)}),")

GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
for t in TEXTS + MORE:
    words = [w for part in isolate(r"\p{N}", [t]) for w in isolate(GPT2, [part])]
    print(f"(Split::Smollm, {json.dumps(t, ensure_ascii=False)}, &{json.dumps(words, ensure_ascii=False)}),")
