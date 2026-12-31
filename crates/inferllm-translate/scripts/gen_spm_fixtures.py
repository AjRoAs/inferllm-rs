"""Casos de prueba del crate `spm`, con la biblioteca SentencePiece de Google como oráculo.

    python scripts/gen_spm_fixtures.py CORPUS.txt [MODELO.spm...]

Entrena con CORPUS (una frase por línea) modelos diminutos de los dos algoritmos y escribe en
crates/spm/tests/data, en la raíz del repositorio, cada modelo y un .tsv: texto, identificadores, piezas y texto decodificado, en JSON.
Con MODELO escribe solo los casos, en el directorio actual, para `examples/check`.
"""

import json
import pathlib
import random
import sys

import sentencepiece as spm

TEXTS = [
    "", " ", "   ", "Hola", " Hola  mundo ", "¿Qué tal, señor? ¡Bien!", "The quick brown fox.",
    "Precio: 1.234,56 € (IVA 21 %)", "https://example.com/a?b=c&d=e#f", "ana@example.org",
    "ﬁn ﬂor ½ ² ™ ® … “comillas” «latinas»", "e\u0301 n\u0303 ü Å Å", "日本語のテキスト 中文",
    "emoji 😀👍🏽 fin", "a\tb\nc\r\nd", "\u00a0duro\u2009fino\u3000ancho\u200bcero", "▁ya▁tiene▁barras",
    "<unk> </s> <s> <pad> <0x41>", "[UNO][DOS] x[UNO]y [UNO", "AAAAAAAAAAAAAAAA", "ｆｕｌｌ ｗｉｄｔｈ", "\u00ad\ufeffraro\u0000nulo",
    "x" * 300, "ß ẞ ı İ ǆ", "한국어 텍스트", "עברית עִבְרִית", "العربية", "ไทย", "\u0344 ´ ¨ ¯ ˙ ¸", "¨a", "´ ´",
]


def corpus(path):
    lines = [line.strip() for line in open(path, encoding="utf-8")]
    rng = random.Random(1)
    mixed = []
    for _ in range(150):
        words = " ".join(rng.sample(lines, 2)).split()
        rng.shuffle(words)
        mixed.append("".join(w + rng.choice([" ", "  ", "", "\u00a0"]) for w in words[:20]))
    alphabet = "aeñ ▁.,1€\u0301\u00a0😀ﬁ½中¨"
    noise = ["".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 25))) for _ in range(200)]
    return lines[:100] + mixed + noise


def cases(model, texts, out):
    p = spm.SentencePieceProcessor(model_file=str(model))
    rng = random.Random(2)
    with open(out, "w", encoding="utf-8") as f:
        for t in texts:
            ids = p.encode(t)
            some = [rng.randrange(p.get_piece_size()) for _ in range(rng.randrange(1, 9))]
            row = [t, ids, p.encode(t, out_type=str), p.decode(ids), some, p.decode(some)]
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(out)


if len(sys.argv) > 2:
    for m in sys.argv[2:]:
        m = pathlib.Path(m)
        texts = TEXTS + corpus(sys.argv[1])
        cases(m, texts, f"{m.parent.name}-{m.stem}.jsonl")
    sys.exit()

data = pathlib.Path(__file__).parents[2] / "spm/tests/data"
data.mkdir(parents=True, exist_ok=True)
lines = corpus(sys.argv[1])[:250]
base = dict(input=None, hard_vocab_limit=False, minloglevel=2, num_threads=1)
for name, options in {
    "unigram": dict(model_type="unigram", vocab_size=600, user_defined_symbols=["[UNO]", "[DOS]"]),
    "bpe": dict(model_type="bpe", vocab_size=600, user_defined_symbols=["[UNO]", "[DOS]"]),
    # Como LLaMA 2: octetos para lo desconocido, sin normalizar ni recortar espacios.
    "bpe-bytes": dict(
        model_type="bpe", vocab_size=800, byte_fallback=True, normalization_rule_name="identity",
        remove_extra_whitespaces=False,
    ),
    "unigram-bare": dict(model_type="unigram", vocab_size=500, add_dummy_prefix=False, byte_fallback=True),
}.items():
    options = {**base, **options}
    options.pop("input")
    with open(data / f"{name}.model", "wb") as f:
        spm.SentencePieceTrainer.train(sentence_iterator=iter(lines), model_writer=f, **options)
    cases(data / f"{name}.model", TEXTS + corpus(sys.argv[1])[60:280], data / f"{name}.jsonl")
