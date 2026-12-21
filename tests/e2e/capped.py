#!/usr/bin/env python3
"""Run infer.py (or another script) with this process capped to a share of the GPU's memory, and report the peak.

  venv/bin/python tests/e2e/capped.py 0.28 infer.py --input ... --output_dir ...
Prints 'PEAK_GB <allocated> <reserved>' at exit.
"""
import atexit
import runpy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _peak():
    if torch.cuda.is_available():
        print(f"PEAK_GB {torch.cuda.max_memory_allocated() / 2**30:.2f} {torch.cuda.max_memory_reserved() / 2**30:.2f}")


if __name__ == "__main__":
    fraction, script = float(sys.argv[1]), sys.argv[2]
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)
    atexit.register(_peak)
    sys.argv = [script] + sys.argv[3:]
    runpy.run_path(str(ROOT / script) if not Path(script).is_absolute() else script, run_name="__main__")
