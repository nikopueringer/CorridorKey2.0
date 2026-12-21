#!/usr/bin/env python3
"""The fork's outputs for exactly the input tensors trainer_side.py saved (its ref .npz).

CK2: the fork's loader (upstream's CorridorKeyV3 + corridorkey_respill heads), model.forward under bf16 autocast; the
widened stage-2 logits (alpha, A, N, G) are taken from the heads. GreenFormer: corridorkey_respill.greenformer, fp32.
Runs in the fork's venv, or in the trainer's (same torch as the reference) with --stub_moge.

  venv/bin/python tests/parity/fork_side.py --arch ck2 --weights weights/ck2-2048.safetensors \
      --ref ref.npz --out fork.npz
"""
import argparse
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402


def stub_moge_extras():
    """The trainer's venv lacks utils3d / scipy, which MoGe imports at module level but CorridorKey never calls
    (the trainer's src/ck2/model.py does the same); stand-ins for the import only."""
    stubs = {}
    if importlib.util.find_spec("utils3d") is None:
        stubs["utils3d"] = types.ModuleType("utils3d")
    if importlib.util.find_spec("scipy") is None:
        sp, sig = types.ModuleType("scipy"), types.ModuleType("scipy.signal")
        sp.__path__, sp.signal = [], sig
        sig.fftconvolve = None    # imported by MoGe, never called by CorridorKey
        stubs.update({"scipy": sp, "scipy.signal": sig})
    sys.modules.update(stubs)
    sys.path.append(str(ROOT / "third_party" / "MoGe"))
    import moge.model.v2  # noqa: F401  (imported for its side effect: cached in sys.modules)
    for name in stubs:
        sys.modules.pop(name, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("ck2", "gf"), required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stub_moge", action="store_true")
    ap.add_argument("--mem_fraction", type=float, default=0.28)
    ap.add_argument("--matmul_precision", default=None, help="torch.set_float32_matmul_precision (the trainer's "
                    "evaluator sets 'high')")
    ap.add_argument("--strict_fp32", action="store_true", help="no TF32 anywhere (matmul or cuDNN)")
    ap.add_argument("--deterministic", action="store_true", help="cuDNN's deterministic algorithms (infer.py's default)")
    a = ap.parse_args()
    torch.backends.cudnn.deterministic = a.deterministic
    if a.matmul_precision:
        torch.set_float32_matmul_precision(a.matmul_precision)
    if a.strict_fp32:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    torch.set_grad_enabled(False)
    r = np.load(a.ref)
    cu = lambda k: torch.from_numpy(r[k]).cuda()  # noqa: E731
    if a.arch == "ck2":
        if a.stub_moge:
            stub_moge_extras()
        from corridorkey.runtime import RuntimePaths, load_model
        model = load_model(RuntimePaths.from_package(ROOT, a.weights), device="cuda").cuda().eval()
        heads = model.stage2.respill_heads
        heads.capture = True
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(cu("rgb")[None], cu("hint")[None], cu("rgb_cradio")[None], cu("rgb_moge")[None],
                      hint_quality=cu("quality")[None])
        L = heads.last[0].float().cpu().numpy()
        np.savez(a.out, alpha=o["alpha"][0].float().cpu().numpy(), A=L[:, 1:4], N=L[:, 4:7], G=L[:, 7:10],
                 torch_version=np.array(torch.__version__))
    else:
        from corridorkey_respill.greenformer import load_greenformer
        model = load_greenformer(a.weights, device="cuda")
        o = model(cu("x"))
        f = lambda t: t.float().cpu().numpy()  # noqa: E731
        np.savez(a.out, alpha=f(o["alpha"]), A=f(o["a"]), N=f(o["n"]), G=f(o["g"]),
                 torch_version=np.array(torch.__version__))
    print(f"wrote {a.out} (torch {torch.__version__})")


if __name__ == "__main__":
    main()
