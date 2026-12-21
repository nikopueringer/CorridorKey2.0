#!/bin/bash
# The fork's whole pipeline (infer.py: readers, stage-1 windows, RVM prepass, stage 2, renderers, EXR writers)
# against the trainer's reference forward pass, on the same S x S frames (tests/parity/make_inputs.py: linear float
# EXR frames + the key as a hint sequence). One window of 4 frames, the key at the trainer's quality 0.5 on every
# frame, no carry; float EXR outputs incl. the N / G parts. Run after tests/parity (the reference .npz files).
#   bash tests/parity/runtime_check.sh <parity dir>
set -u
F=$(cd "$(dirname "$0")/../.." && pwd)
P=${1:?parity dir}
J=$P/runtime.jsonl; rm -f "$J"
run() {  # name model size ref [gf]
  local name=$1 model=$2 size=$3 ref=$4 gf=${5:-}
  local out=$P/runtime_$name; rm -rf "$out"
  local extra=(--fit square --hint_quality 0.5 --no_carry_hint --hann_chunk 4 --hann_stride 2)
  [ -n "$gf" ] && extra=()
  (cd "$F" && nice -n 5 venv/bin/python tests/e2e/capped.py 0.28 infer.py --model "$model" \
     --input "$P/$size/frames" --frame_dir_linear --output_dir "$out" --hint video --hint_video "$P/$size/hint" \
     "${extra[@]}" --outputs alpha fg --save_parts --output_format exr --exr_dtype float) > "$out.log" 2>&1 \
     || { echo "FAIL $name (see $out.log)"; return; }
  (cd "$F" && venv/bin/python tests/parity/compare.py "$ref" "$out" ${gf:+--gf} --label "$name pipeline" --json "$J")
}
run ck2-2048 ck2-2048 2048 "$P/ck2-2048.ref.npz"
run ck2-1024 ck2-1024 1024 "$P/ck2-1024.ref.npz"
run gf-2048 gf-2048 2048 "$P/gf-2048.ref_strict.npz" gf
run gf-1024 gf-1024 1024 "$P/gf-1024.ref_strict.npz" gf
