"""Compares two GGUF importance matrices, or the tensors of two GGUF models byte by byte.

Usage: compare_gguf.py imatrix A B | compare_gguf.py model A B
"""
import sys

import numpy as np
from gguf import GGUFReader

kind, a, b = sys.argv[1:]
a, b = ({t.name: t for t in GGUFReader(p).tensors} for p in (a, b))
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
        elif a[n].data.tobytes() == b[n].data.tobytes():
            same += 1
        else:
            x, y = np.frombuffer(a[n].data.tobytes(), np.uint8), np.frombuffer(b[n].data.tobytes(), np.uint8)
            other.append((n, ta, int((x != y).sum()), len(x)))
    print("identical:", same, "different:", other[:5], len(other), "of other type:", {k: v[:3] for k, v in types.items()})
