"""Writes tests/data/regex.json: regular expressions, and texts that Python's `re` takes whole or not. And
tests/data/triggers.json, with where it finds some of them.

    python scripts/gen_regex_fixtures.py
"""

import json
import random
import re
from pathlib import Path

LETTERS = "ab1ñ \n-€"
WRITTEN = [
    r"\w+@\w+\.com\n",
    r"^\d{4}-(0[1-9]|1[0-2])-([0-2]\d|3[01])$",
    r"((25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(25[0-5]|2[0-4]\d|[01]?\d\d?)",
    r"(?P<n>a|b)?[a-z]+(?:abc)*",
    r"^a|b$",
    r"(^(a|b)$)",
    r"\x41\u00f1\t[\]\\^-]",
    r"",
    r"a||b",
    r"}]-/",
    r"[^\W\d]{,3}",
]
TRIES = ["aa@b.com\n", "a@b.com", "2024-02-30", "2024-13-01", "10.0.255.1", "10.0.256.1", "abc", "b", "A\u00f1\t]", "A\u00f1\t^",
         "}]-/", "_ab", "_ab1"]


def expression(rng, depth):
    """A random one."""
    def atom():
        kind = rng.randrange(9 if depth else 6)
        if kind < 3:
            return re.escape(rng.choice(LETTERS)) if rng.random() < 0.9 else "."
        if kind < 5:
            inside = [rng.choice(["a", "b", "1", "ñ", r"\-", "a-b", "0-9", "é-ú", r"\d", r"\s", r"\w", r"\W", r"\S", r"\D"]) for _ in range(rng.randint(1, 3))]
            return "[" + rng.choice(["", "", "^"]) + "".join(inside) + "]"
        if kind == 5:
            return rng.choice([r"\d", r"\w", r"\s", r"\D", r"\W", r"\S"])
        return rng.choice(["(", "(?:"]) + expression(rng, depth - 1) + ")"

    def piece():
        times = rng.choice(["", "", "", "", "*", "+", "?", "*?", "+?", "{2}", "{1,3}", "{,2}", "{2,}", "{0}", "{0,2}?"])
        return atom() + times

    return "|".join("".join(piece() for _ in range(rng.randint(0, 4))) for _ in range(rng.choice([1, 1, 2, 3])))


def unclear(parsed):
    """It repeats what can be nothing and has groups: each engine says something else of what those have at the end."""
    for op, value in parsed:
        if str(op) in ("MAX_REPEAT", "MIN_REPEAT") and value[1] > 1 and value[2].getwidth()[0] == 0 and "SUBPATTERN" in str(value[2]):
            return True
        inside = value if isinstance(value, tuple) else ()
        inside = [x for one in inside for x in (one if isinstance(one, list) else [one]) if isinstance(x, re._parser.SubPattern)]
        if any(map(unclear, inside)):
            return True
    return False


def triggers(rng, texts):
    """Where a search finds each expression in each start of each text: its first group with something, or all of it.
    `grammar_triggers` of llama.cpp."""
    written = [r"<tool_call>", r"\{\s*\"name\"", r"(?:^|\n)\s*(\{)", r"[\s\S]*?(<fun\w+>)", r"(<a>|<b>)[^<]*$", r"a+?(b)?", r"^(?:(a)|b)+$",
               r"(a|ab)(c|bcd)(d*)", r"(?P<n>x*)(y)", r"$", r"^", r"(a*)(b*)c?", r"(ab|a)(bc)?", r"b$|a"]
    more = ["hola <tool_call>{", 'x {"name"', '{ \n"name": 1', "a\n  {b", "ya <fun1> <fun2>", "-<a>x<b>y", "aabcdd", "xxy", "ñ<a>€<b>"]
    out = []
    random_ones = [source for source in (expression(rng, 2) for _ in range(300)) if not unclear(re._parser.parse(source))]
    for source in written + random_ones[:150]:
        for whole in (False, True):
            # `$` is only the end, and Python also takes it before the last line break.
            pattern = re.compile(("^(?:" + source + ")$" if whole else source).replace("$", r"\Z"), re.ASCII)
            if pattern.groups > 16:
                continue
            tried = []
            for text in (more if source in written else []) + rng.sample(texts, 6):
                found = []
                for end in range(len(text) + 1):
                    m = pattern.search(text[:end])
                    start = m and next((m.start(i) for i in range(1, pattern.groups + 1) if m.group(i)), m.start())
                    found.append(None if m is None else len(text[:start].encode()))
                tried.append([text, found])
            out.append({"regex": source, "whole": whole, "texts": tried})
    return out


def main():
    rng = random.Random(7)
    texts = [""] + [c for c in LETTERS] + ["".join(rng.choice(LETTERS) for _ in range(rng.randint(2, 6))) for _ in range(400)]
    cases, seen = [], set()
    for source in WRITTEN + [expression(rng, 2) for _ in range(500)]:
        if source in seen:
            continue
        seen.add(source)
        pattern = re.compile(source, re.ASCII)
        try:
            tried = TRIES + texts
            found = [bool(pattern.fullmatch(t)) for t in tried]
        except re.error:
            continue
        yes, no = [t for t, f in zip(tried, found) if f], [t for t, f in zip(tried, found) if not f]
        cases.append({"regex": source, "yes": rng.sample(yes, min(8, len(yes))), "no": rng.sample(no, min(8, len(no)))})
    lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in cases)
    path = Path(__file__).parent.parent / "tests" / "data" / "regex.json"
    path.write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")
    lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in triggers(random.Random(8), texts))
    path.with_name("triggers.json").write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")


main()
