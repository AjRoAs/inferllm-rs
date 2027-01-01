"""Writes crates/inferllm-core/assets/nfc.txt, what crates/inferllm-core/src/nfc.rs needs of the Unicode Character
Database, taken from Python's `unicodedata`.

Usage: python scripts/gen_nfc.py
"""

import pathlib
import unicodedata as u

lines = [f"# Unicode {u.unidata_version}, written by scripts/gen_nfc.py. Character, canonical decomposition, `!` if it is not composed again.",
         "# Data (c) Unicode, Inc., under https://www.unicode.org/license.txt"]
chars = [chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000]
for c in chars:
    parts = u.decomposition(c)
    # Hangul is computed.
    if parts and "<" not in parts and not "가" <= c <= "힣":
        lines.append(f"{ord(c):X} {parts}" + ("" if u.normalize("NFC", c) == c else " !"))
lines.append("# Character, `~`, what it also becomes in NFKC.")
for c in chars:
    if u.normalize("NFKD", c) != u.normalize("NFD", c):
        lines.append(f"{ord(c):X} ~ " + " ".join(f"{ord(d):X}" for d in u.normalize("NFKD", c)))
lines.append("# First and last character, combining class.")
marks = [(ord(c), u.combining(c)) for c in chars if u.combining(c)]
start = 0
for i in range(1, len(marks) + 1):
    if i == len(marks) or marks[i] != (marks[i - 1][0] + 1, marks[i - 1][1]):
        lines.append(f"{marks[start][0]:X}-{marks[i - 1][0]:X} {marks[start][1]}")
        start = i
path = pathlib.Path(__file__).parent.parent / "crates/inferllm-core/assets/nfc.txt"
path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
