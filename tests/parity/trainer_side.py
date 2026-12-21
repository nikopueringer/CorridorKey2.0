#!/usr/bin/env python3
"""Reference outputs from the TRAINER's own code (run with the trainer's venv, from the trainer's folder; it only
reads there: PYTHONDONTWRITEBYTECODE=1).

CK2: src.ck2.model.load_ck2 (analytic heads, refiner), model.forward under bf16 autocast, the hint at quality Q on
every frame (as scripts/eval_despill_compare.py predicts), auto light. The network input tensors are built here with
the trainer's model_inputs and saved, so the fork gets exactly the same tensors.
GreenFormer: scripts/eval_despill_compare.py load_model (GreenFormerRespillAnalytic, analytic2), fp32, input =
dataset-style 2.2 RGB (ImageNet-normalised) + the key.

  cd ../CorridorKeyTrainer && PYTHONDONTWRITEBYTECODE=1 venv/bin/python <fork>/tests/parity/trainer_side.py \
      --arch ck2 --ckpt checkpoints_.../ema_best_model.pth --inputs /tmp/parity/2048/inputs.npz --out ref.npz
"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import numpy as np  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("ck2", "gf"), required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quality", type=float, default=0.5)
    ap.add_argument("--mem_fraction", type=float, default=0.28)
    ap.add_argument("--strict_fp32", action="store_true", help="no TF32 anywhere (matmul or cuDNN)")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    torch.set_grad_enabled(False)
    d = np.load(a.inputs)
    lin = torch.from_numpy(d["lin"]).cuda()
    key = torch.from_numpy(d["key"]).cuda()
    T = lin.shape[0]
    x22 = lin.clamp(min=0.0).pow(1 / 2.2).clamp(0.0, 1.0)            # the datasets' encoding of linear light
    if a.arch == "ck2":
        from src.ck2.model import CK2Assets, load_ck2, model_inputs
        from src.ck2.light import set_light
        from src.despill_cond import AUTO_COND
        model, _ = load_ck2(a.ckpt, CK2Assets.default(), device="cuda", gradient_checkpoint=False)
        model.eval()
        x = model_inputs(x22[None])
        hint = key[None].clone()
        q = torch.full((1, T), a.quality, device="cuda")
        set_light(model, torch.tensor(AUTO_COND, device="cuda")[None, None].expand(1, T, -1))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x["rgb"], hint, x["rgb_cradio"], x["rgb_moge"], hint_quality=q)
        f = lambda t: t[0].float().cpu().numpy()  # noqa: E731
        np.savez(a.out, alpha=f(o["alpha"]), A=f(o["fg"]), N=f(o["fg_nospill"]), G=f(o["fg_grey"]),
                 rgb=f(x["rgb"]), rgb_cradio=f(x["rgb_cradio"]), rgb_moge=f(x["rgb_moge"]), hint=f(hint),
                 quality=q[0].cpu().numpy(), encoding=np.array("ck2"))
    else:
        import eval_despill_compare as E
        if a.strict_fp32:   # the evaluator sets 'high' (TF32 matmuls) at import
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
        kind, model, ra, cond = E.load_model(a.ckpt, torch.device("cuda"))
        assert kind == "gf" and model.auto_head, "expected a GreenFormer analytic2 respill model"
        xin = torch.cat([(x22 - E.IMNET_MEAN.cuda()) / E.IMNET_STD.cuda(), key], 1)
        o = model(xin)                                                    # fp32, cond None = auto
        f = lambda t: t.float().cpu().numpy()  # noqa: E731
        np.savez(a.out, alpha=f(o["alpha"]), A=f(o["fg"]), N=f(o["fg_nospill"]), G=f(o["fg_grey"]),
                 x=f(xin), encoding=np.array("gf"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
