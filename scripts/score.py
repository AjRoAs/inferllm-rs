"""BLEU y chrF de traducciones, una por línea o en el .jsonl de reference.py.

    python scripts/score.py REFERENCIA_HUMANA.txt SALIDA...

Con más de una salida dice también cuántas líneas son iguales a las de la primera.
"""

import json
import sys

import sacrebleu


def read(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    return [json.loads(line)["text"] for line in lines] if path.endswith(".jsonl") else lines


human = read(sys.argv[1])
first = None
for path in sys.argv[2:]:
    out = read(path)
    first = first or out
    refs = [human[: len(out)]]
    bleu, chrf = sacrebleu.corpus_bleu(out, refs), sacrebleu.corpus_chrf(out, refs)
    same = sum(a == b for a, b in zip(out, first))
    print(f"{path}: {len(out)} líneas, BLEU {bleu.score:.2f}, chrF {chrf.score:.2f}, iguales a la primera {same}")
