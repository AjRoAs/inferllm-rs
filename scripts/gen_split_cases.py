"""Prints the pre-tokenizer test cases of src/tokenizer.rs: each text split by llama.cpp's regexes
for `qwen2` and `llama3`, run by the `regex` module (which has \\p{L} and look-ahead).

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

for name, pattern in (("Qwen2", QWEN2), ("Llama3", LLAMA3)):
    for t in TEXTS:
        words = regex.findall(pattern, t)
        assert "".join(words) == t
        print(f"(Split::{name}, {json.dumps(t, ensure_ascii=False)}, &{json.dumps(words, ensure_ascii=False)}),")
