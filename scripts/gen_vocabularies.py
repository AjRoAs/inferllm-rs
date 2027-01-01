"""Writes tests/data/vocabularies.json: a small `tokenizer.json` of WordPiece, one of Unigram and one of BPE over words,
and the ids that the `tokenizers` library gives to several texts; and a small vocabulary of RWKV, with the ids of the longest token
that fits each time, as its original (`rwkv_vocab_v20230424.txt` and its 10 lines of Python) looks for them.

Usage: python scripts/gen_vocabularies.py   (needs tokenizers)
"""

import json
import random
from pathlib import Path

from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, processors, trainers

CORPUS = """The quick brown fox jumps over the lazy dog, and the other foxes were jumping too.
El ñandú corrió velozmente; ¿quién lo diría? ¡Qué café más rico! Él comió 12 piñas.
Les élèves français étaient à l'école. Über die Brücke führt ein schöner Weg.
日本語のテキスト、漢字とかな。中文也可以，没有空格。 한국어 문장도 있습니다.
Привет, мир! हिन्दी में लिखा हुआ पाठ। שלום עולם 2026-12-22 3.14159 a@b.com
emoji 🦀🔥 and symbols + = < > $ ^ ` | ~ unaffable running runner unhappily""".split("\n")
TEXTS = CORPUS + [
    "", " ", "   two   spaces  ", "\t tabs\nand\r\nlines \n", "HELLO Élève ÑANDÚ İstanbul ΣΑΣ ß ẞ",
    "e\u0301te\u0301 a\u0323\u0302 \u0301x", "\ufb01ne ½ ① ﾊﾝｶｸ Ａｂ", "x\u0000y\u0001z\u007f\u0085w\ufffdv", "a\u200bb\u200dc\ufeffd\u2028e\u00a0f\u3000g",
    "漢字kanji漢字 𠀀𪜀𫝀𫠠丽豈", "[CLS] hola [SEP] [MASK]dog </s> <unk> <extra>the<extra>", "#a ##ing a##b ▁fox fox▁ ▁ ▁▁",
    "a" * 100, "a" * 101, "the" * 40, "👩‍👩‍👧 ❤️ 🇪🇸 ก็ ํา", "don't can't 'quoted' \"double\" …«sí» — –", "가각힣 \u1100\u1161\u11a8",
]
rng = random.Random(1)
letters = [c for line in TEXTS for c in line] + list("  \n\u0301\u0327")
TEXTS += ["".join(rng.choices(letters, k=rng.randrange(1, 40))) for _ in range(120)]


def cases(t):
    return [[x, t.encode(x, add_special_tokens=False).ids, t.encode(x).ids] for x in TEXTS]


def around(t, first, last):
    single = " ".join(filter(None, [first, "$A", last]))
    special = [(x, t.token_to_id(x)) for x in (first, last) if x]
    t.post_processor = processors.TemplateProcessing(single=single, special_tokens=special)


out = {}
for name, lowercase in [("wordpiece", True), ("wordpiece-cased", False)]:
    t = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    t.normalizer = normalizers.BertNormalizer(lowercase=lowercase)
    t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    t.train_from_iterator(CORPUS, trainers.WordPieceTrainer(vocab_size=330, special_tokens=special, show_progress=False))
    around(t, "[CLS]", "[SEP]")
    out[name] = {"tokenizer": json.loads(t.to_str()), "cases": cases(t)}

t = Tokenizer(models.Unigram())
t.normalizer = normalizers.Sequence([normalizers.Replace(Regex(" {2,}"), " ")])
t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Metaspace()])
special = ["<pad>", "</s>", "<unk>"]
t.train_from_iterator(CORPUS, trainers.UnigramTrainer(
    vocab_size=300, special_tokens=special, unk_token="<unk>", show_progress=False))
t.add_tokens(["<extra>"])
around(t, None, "</s>")
# SentencePiece takes spaces of any kind for letters, unless its map of characters says otherwise, and the
# library does not: nothing else here differs.
plain = [x for x in TEXTS if not any(c.isspace() and c != " " or c in "\x85▁" for c in x)]
out["unigram"] = {"tokenizer": json.loads(t.to_str()), "cases": [c for c in cases(t) if c[0] in plain]}

tokens = [b"<s>"] + [bytes([i]) for i in range(256)]
seen = set(tokens)
for line in CORPUS:
    data = line.encode()
    for _ in range(25):
        start = rng.randrange(len(data))
        token = data[start:start + rng.randrange(2, 9)]
        if token not in seen:
            seen.add(token)
            tokens.append(token)
ids = {token: i for i, token in enumerate(tokens) if i}


def longest(text):
    data, out = text.encode(), []
    while data:
        n = next(n for n in range(min(len(data), 8), 0, -1) if data[:n] in ids)
        out.append(ids[data[:n]])
        data = data[n:]
    return out


t = Tokenizer(models.BPE(unk_token="<unk>"))
t.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()])
t.pre_tokenizer = pre_tokenizers.Whitespace()
t.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=400, special_tokens=["<s>", "<pad>", "</s>", "<unk>"], show_progress=False))
around(t, "<s>", "</s>")
out["words"] = {"tokenizer": json.loads(t.to_str()), "cases": cases(t)}

texts = ["<s>"] + [repr(token)[2:-1] for token in tokens[1:]]
out["rwkv"] = {"tokens": texts, "cases": [[x, longest(x), longest(x)] for x in TEXTS]}

path = Path(__file__).parent.parent / "tests/data/vocabularies.json"
path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
print({name: len(one["cases"]) for name, one in out.items()}, path.stat().st_size, "bytes")
