"""COMET-22 de traducciones: mide el sentido, donde BLEU y chrF miden las palabras en común.

    python scripts/comet_score.py DIR_COMET ORIGEN.txt REFERENCIA_HUMANA.txt SALIDA... [--device cuda]

DIR_COMET es Unbabel/wmt22-comet-da (Apache-2.0). Necesita su propio entorno, con unbabel-comet.
Su punto de control es un pickle: se lee con `weights_only`, que no ejecuta nada.
"""

import argparse
import json

import torch
import yaml
from comet.models import RegressionMetric

p = argparse.ArgumentParser()
p.add_argument("comet")
p.add_argument("source")
p.add_argument("human")
p.add_argument("outputs", nargs="+")
p.add_argument("--device", default="cpu")
p.add_argument("--batch", type=int, default=32)
a = p.parse_args()


def read(path):
    lines = open(path, encoding="utf-8").read().splitlines()
    return [json.loads(line)["text"] for line in lines] if path.endswith(".jsonl") else lines


options = yaml.safe_load(open(f"{a.comet}/hparams.yaml"))
options.pop("class_identifier", None)
# Los pesos del codificador vienen en el punto de control: solo hace falta su configuración.
options["load_pretrained_weights"] = False
model = RegressionMetric(**options)
state = torch.load(f"{a.comet}/checkpoints/model.ckpt", map_location="cpu", weights_only=True, mmap=True)
missing = model.load_state_dict(state["state_dict"], strict=False)
assert not [k for k in missing.missing_keys if "position_ids" not in k], missing
half = torch.float16 if a.device.startswith("cuda") else torch.float32
model = model.eval().to(a.device)

source, human = read(a.source), read(a.human)
for path in a.outputs:
    out = read(path)
    rows = [dict(src=s, mt=m, ref=r) for s, m, r in zip(source, out, human)]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["src"]))
    scores = [0.0] * len(rows)
    for at in range(0, len(order), a.batch):
        ids = order[at : at + a.batch]
        batch = model.prepare_sample([rows[i] for i in ids], stage="predict")
        batch = batch[0] if isinstance(batch, (tuple, list)) else batch
        batch = {k: v.to(a.device) for k, v in batch.items()}
        with torch.no_grad(), torch.autocast(a.device.split(":")[0], half, enabled=half == torch.float16):
            for i, v in zip(ids, model(**batch)["score"].float().tolist()):
                scores[i] = v
    print(f"{path}: {len(out)} líneas, COMET-22 {100 * sum(scores) / len(scores):.2f}", flush=True)
