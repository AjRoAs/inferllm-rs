"""Prints the pre-tokenizer test cases of crates/inferllm-base/src/tokenizer.rs: each text split by llama.cpp's regexes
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

for name, pattern in (("qwen2", QWEN2), ("llama3", LLAMA3), ("tekken", TEKKEN)):
    for t in TEXTS + (CASES if name == "tekken" else []):
        words = regex.findall(pattern, t)
        assert "".join(words) == t
        print(f"(\"{name}\", {json.dumps(t, ensure_ascii=False)}, &{json.dumps(words, ensure_ascii=False)}),")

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
    "カ・カ゛",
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
    print(f"(\"qwen35\", {json.dumps(t, ensure_ascii=False)}, &{json.dumps(isolate(QWEN35, [t]), ensure_ascii=False)}),")
for t in TEXTS + MORE:
    words = [t]
    for pattern in HUNYUAN:
        words = isolate(pattern, words)
    print(f"(\"hunyuan-dense\", {json.dumps(t, ensure_ascii=False)}, &{json.dumps(words, ensure_ascii=False)}),")

GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
CJK = r"[一-龥ࠀ-一가-퟿]+"
DEFAULT = [r"[\p{P}$+<=>^~|]+", GPT2, r"\p{N}+", r"[0-9][0-9][0-9]"]
CONTRACTIONS = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
GPT_4O = TEKKEN.replace("]+|[^", "]+" + CONTRACTIONS + "[^", 1).replace("]*|\\p{N}", "]*" + CONTRACTIONS + "\\p{N}{1,3}")
STEPS = {
    "default": DEFAULT,
    # Its `tokenizer.json`, which has a sign more than llama.cpp, and cuts the digits once they are bytes: only those of ASCII.
    "falcon": [r"[\p{P}$+<=>^~|`]+", GPT2, r"[0-9]+", r"[0-9][0-9][0-9]"],
    "falcon-h1": [r"[\p{P}$+<=>^`|~]+", TEKKEN],
    "gpt-4o": [GPT_4O],
    "bloom": [r" ?[^(\s|.,!?…。，、।۔،)]+"],
    "gpt-2": [GPT2],
    "smollm": [r"\p{N}", GPT2],
    "falcon3": [r"[\p{P}$+<=>^`|~]+", GPT2],
    "seed-coder": [r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+"],
    "ufakzeka": [r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"],
    "minicpm5": [r"\p{N}{1,3}", LLAMA3],
    "viking": [r" ?[^\s(|.,!?…。，、।۔،)]+", r"\p{N}"],
    "deepseek-coder": [r"[\r\n]", r"\s?\p{L}+", r"\s?\p{P}+", CJK, r"\p{N}"],
    # The letters of DeepSeek LLM are a list, of which these texts only have these.
    "deepseek-llm": [r"[\r\n]", r"\s?[A-Za-zÀ-ÖØ-öø-ƺ]+", r"\s?[!-/:-~！-／：-～‘-‟　-。]+", r"\s+$", CJK, r"\p{N}"],
}
# Digits in threes, contractions and words with both cases.
DIGITS = ["123456 1234 ½123 12½ `x` $5 a=b", "I'LLbe It'Sx don't HTTP're 'RE x's/y"]
for name, steps in STEPS.items():
    for t in TEXTS + MORE + (DIGITS + CASES if name in ("default", "falcon", "falcon-h1", "gpt-4o") else []):
        words = [t]
        for pattern in steps:
            words = isolate(pattern, words)
        print(f"(\"{name}\", {json.dumps(t, ensure_ascii=False)}, &{json.dumps(words, ensure_ascii=False)}),")
