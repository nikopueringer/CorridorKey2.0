#!/bin/bash
# The stock CorridorKey 2 weights through the fork vs unmodified upstream (a checkout of 485f5e9 with its own vfms /
# weights links), same venv (torch 2.9.1), same clip and settings, EXR outputs: every file must be identical.
# Two runs: no hint, and a first-frame hint; outputs alpha fg cutout checker. Upstream insists on an ffmpeg binary
# even for EXR output; /bin/false satisfies its check (it is never called with EXR output).
# One stage-1 window covers the whole 10-frame clip: from its second window on, upstream is not deterministic (three
# runs of unmodified upstream with 8 / 4 windows differ from each other by 0.25-0.47/255 on the second window's
# frames, 2026-12-17), so byte-identical files can only be expected from a single window.
#   bash tests/stock_vs_upstream.sh <upstream checkout> <e2e data dir> <out dir>
set -u
F=$(cd "$(dirname "$0")/.." && pwd)
U=${1:?upstream checkout}; D=${2:?e2e data}; O=${3:?out dir}
mkdir -p "$O"
for d in vfms/cradio/C-RADIOv4-SO400M vfms/moge/model.pt vfms/rvm/pretrain_rvm_small16_256_204031069.npz \
         weights/corridorkey_v2.safetensors weights/foundation_stats.safetensors; do
  [ -e "$U/$d" ] || ln -s "$(readlink -f "$F/$d")" "$U/$d"
done
common=(--input "$D/clip" --hann_chunk 10 --hann_stride 5 --output_format exr --outputs alpha fg cutout checker)
status=0
for mode in none first; do
  hint=(); [ $mode = first ] && hint=(--hint_first_frame "$D/first.png")
  rm -rf "$O/upstream_$mode" "$O/fork_$mode"
  (cd "$U" && nice -n 5 "$F/venv/bin/python" "$F/tests/e2e/capped.py" 0.28 "$U/infer.py" "${common[@]}" "${hint[@]}" \
     --output_dir "$O/upstream_$mode" --ffmpeg_bin /bin/false) > "$O/upstream_$mode.log" 2>&1 || { echo "upstream $mode failed"; status=1; }
  (cd "$F" && nice -n 5 venv/bin/python tests/e2e/capped.py 0.28 infer.py --model stock "${common[@]}" "${hint[@]}" \
     --output_dir "$O/fork_$mode") > "$O/fork_$mode.log" 2>&1 || { echo "fork $mode failed"; status=1; }
  n=$(cd "$O/upstream_$mode" && find . -name '*.exr' | wc -l)
  if diff -rq "$O/upstream_$mode" "$O/fork_$mode" -x '*settings.txt' > "$O/diff_$mode.txt"; then
    echo "stock $mode: identical ($n EXR files)"
  else
    echo "stock $mode: DIFFERENT, see $O/diff_$mode.txt"; status=1
  fi
done
exit $status
