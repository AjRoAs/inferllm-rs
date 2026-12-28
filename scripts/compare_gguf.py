"""Compares two GGUF importance matrices, or the tensors of two GGUF models byte by byte and what
their metadata say.

Usage: compare_gguf.py imatrix A B | compare_gguf.py model A B

`model` exits with 1 if a tensor, a token, its type or its score differs. It lists the other keys that
differ or that only one has.
"""
import sys

import numpy as np
from gguf import GGUFReader

kind, a, b = sys.argv[1:]
readers = [GGUFReader(p) for p in (a, b)]
a, b = ({t.name: t for t in r.tensors} for r in readers)
print(len(a), "and", len(b), "tensors; only in one:", sorted(set(a) ^ set(b))[:6])
if kind == "imatrix":
    worst = []
    for n in a.keys() & b.keys():
        x, y = np.asarray(a[n].data, np.float64).ravel(), np.asarray(b[n].data, np.float64).ravel()
        if n.endswith(".in_sum"):
            continue
        assert x.shape == y.shape, n
        worst.append((np.abs(x - y).max() / np.abs(y).max(), np.median(np.abs(x - y) / (np.abs(y) + 1e-30)), n))
    worst.sort(reverse=True)
    print("largest differences (relative to the largest, median):", [(f"{p:.1e}", f"{m:.1e}", n) for p, m, n in worst[:4]])
else:
    same, other, types = 0, [], {}
    for n in a.keys() & b.keys():
        ta, tb = a[n].tensor_type.name, b[n].tensor_type.name
        if ta != tb:
            types.setdefault((ta, tb), []).append(n)
        elif list(a[n].shape) == list(b[n].shape) and a[n].data.tobytes() == b[n].data.tobytes():
            same += 1
        else:
            x, y = np.frombuffer(a[n].data.tobytes(), np.uint8), np.frombuffer(b[n].data.tobytes(), np.uint8)
            other.append((n, ta, int((x != y).sum()) if len(x) == len(y) else "other size", len(x)))
    print("identical:", same, "different:", other[:5], len(other), "of other type:", {k: v[:3] for k, v in types.items()})
    ka, kb = ({k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")} for r in readers)
    vocabulary = 0
    for k in ("tokens", "token_type", "scores", "merges"):
        k = f"tokenizer.ggml.{k}"
        x, y = ka.pop(k, None), kb.pop(k, None)
        if x is None and y is None:
            continue
        if x is None or y is None:
            print(f"{k}: only in", "the second" if x is None else "the first")
            vocabulary += 1
            continue
        apart = [i for i, (p, q) in enumerate(zip(x, y)) if p != q]
        print(f"{k}: {len(x)} and {len(y)}, different {len(apart)}", [(i, x[i], y[i]) for i in apart[:5]])
        vocabulary += len(x) != len(y) or bool(apart)
    for k in sorted(ka.keys() | kb.keys()):
        x, y = ka.get(k), kb.get(k)
        if x != y and not k.startswith("general."):
            print(f"  {k}: {str(x)[:80]!r} and {str(y)[:80]!r}")
    sys.exit(bool(other or types or vocabulary or set(a) ^ set(b)))
