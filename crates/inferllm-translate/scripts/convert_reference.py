"""Copia un modelo OPUS-MT con los pesos en safetensors, para que transformers pueda abrirlo.

    python scripts/convert_reference.py MODELO DESTINO

Solo hace falta para las referencias: translate-rs lee el pytorch_model.bin original. Los de
opus-mt-es-en y opus-mt-en-es están en el formato anterior a PyTorch 1.6, que torch.load ya no abre
con weights_only=True. Aquí el pickle se lee con una lista cerrada de nombres: no ejecuta código.
"""

import collections
import pathlib
import pickle
import shutil
import struct
import sys

import torch
from safetensors.torch import save_file

STORAGES = {"FloatStorage": torch.float32, "HalfStorage": torch.float16, "LongStorage": torch.int64}


def rebuild(storage, offset, size, stride, requires_grad, hooks, metadata=None):
    return storage, offset, size, stride


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return rebuild
        if module == "torch" and name in STORAGES:
            return STORAGES[name]
        raise pickle.UnpicklingError(f"{module}.{name} no está permitido")

    def persistent_load(self, pid):
        kind, dtype, key, _location, count, _view = pid
        assert kind == "storage" and isinstance(dtype, torch.dtype)
        return key, dtype, count


def legacy(path):
    with open(path, "rb") as f:
        assert Restricted(f).load() == 0x1950A86A20F9469CFC6C
        assert Restricted(f).load() == 1001
        Restricted(f).load()
        names = Restricted(f).load()
        keys = Restricted(f).load()
        types = {s[0]: s[1] for s, *_ in names.values()}
        data = {}
        for key in keys:
            (count,) = struct.unpack("<q", f.read(8))
            raw = bytearray(f.read(count * types[key].itemsize))
            data[key] = torch.frombuffer(raw, dtype=types[key])
    return {n: torch.as_strided(data[s[0]], size, stride, offset) for n, (s, offset, size, stride) in names.items()}


source, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
weights = source / "pytorch_model.bin"
if weights.open("rb").read(2) == b"PK":
    state = torch.load(weights, weights_only=True, map_location="cpu")
else:
    state = legacy(weights)
save_file({n: t.clone().contiguous() for n, t in state.items()}, target / "model.safetensors", {"format": "pt"})
for f in ["config.json", "generation_config.json", "vocab.json", "source.spm", "target.spm"]:
    shutil.copy(source / f, target / f)
for n, t in state.items():
    if "layers." not in n or "layers.0." in n:
        print(n, tuple(t.shape), t.dtype)
