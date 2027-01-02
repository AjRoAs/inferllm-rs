"""Compiles src/dory/kernels.c of inferllm-model for CUDA, after a change in it: writes assets/dory.ptx there.

    python scripts/build_ptx.py FOLDER_OF_NVRTC_12 [../forja-rs]

The first line has a hash of the source, that a test of src/dory/kernels.rs checks. NVRTC 12 still builds for
all the GPUs that forja runs on, and later ones do not.
"""

import ctypes
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "crates/inferllm-model"


def fnv(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = (h ^ b) * 0x100000001B3 % 2**64
    return h


def main():
    folder = Path(sys.argv[1]).resolve()
    forja = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT.parent / "forja-rs"
    prelude = (forja / "src/backend/native/kernels.c").read_bytes().split(b"// ---- end of the prelude")[0]
    own = (MODEL / "src/dory/kernels.c").read_bytes()
    if os.name == "nt":
        # The library looks for its other one there.
        os.environ["PATH"] = f"{folder};{os.environ['PATH']}"
    names = ["nvrtc64_120_0.dll", "libnvrtc.so.12"]
    rtc = ctypes.CDLL(str(next(folder / n for n in names if (folder / n).exists())))
    program = ctypes.c_void_p()
    source = prelude + b"\n" + own + b"\n"
    assert rtc.nvrtcCreateProgram(ctypes.byref(program), source, b"dory", 0, None, None) == 0
    options = [b"-DGROUP=256", b"-DSIDE=16", b"--gpu-architecture=compute_50"]
    failed = rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
    size = ctypes.c_size_t()
    rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
    log = ctypes.create_string_buffer(size.value + 1)
    rtc.nvrtcGetProgramLog(program, log)
    print(log.value.decode())
    if failed:
        sys.exit(1)
    assert rtc.nvrtcGetPTXSize(program, ctypes.byref(size)) == 0
    ptx = ctypes.create_string_buffer(size.value)
    assert rtc.nvrtcGetPTX(program, ptx) == 0
    (MODEL / "assets/dory.ptx").write_bytes(b"// kernels.c %016x\n" % fnv(own) + ptx.value)


main()
