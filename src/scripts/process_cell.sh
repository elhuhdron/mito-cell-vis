#!/usr/bin/env bash
# Final per-cell procedure (user, 2026-11-27): skeleton -> segments -> cleanup -> IPL boxes -> mito inference ->
# watershed -> stats / merge / dataset -> meshes, renders, HTML viewers. See docs/plan.md, "Final per-cell procedure".
#
# Usage: src/scripts/process_cell.sh <cell> [steps...]
#   <cell>   NML stem in outputs/annotations/ (one tree per NML), e.g. GC5521
#   steps    any of: segments cleanup boxes infer assemble render cleanup_tmp (default: all but cleanup_tmp)
#            cleanup_tmp deletes <run>/work/pred and <run>/work/inst; run it only after the results are checked.
# Each step is a separate job under the 30-min limit (timeout 1790 s). The mito run directory
# /data/outputs/<date>-mcv-mito-<cell> is created by `infer` and recorded in outputs/<cell>/mito/run_dir.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."
CELL=$1; shift
STEPS=${*:-segments cleanup boxes infer assemble render}
NML=outputs/annotations/$CELL.nml
OUT=outputs/$CELL
PY="timeout 1790 $HOME/venvs/mito-cell-vis/bin/python -W ignore"
CNEDL_ENV="PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$HOME/gits/organelles/src/scripts:$HOME/gits/organelles/src/organelles:$HOME/gits/pvw-scripts/label-tools/objects"
MODELS=/data/outputs/2026-11-23-cnedl-mito-v11/se2_round
quiet() { grep -v -i "outdated\|image readers\|ImageSource\|register_slice\|webknossos\[" || true; }
run_dir() { cat "$OUT/mito/run_dir.txt"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

[[ -f $NML ]] || { echo "no $NML"; exit 1; }
echo "== $CELL: $STEPS"

if has segments; then  # node ids (+ snapping of id-0 nodes) -> segments, meshes, first renders
  $PY src/scripts/cell_segments.py "$NML" --out "$OUT" 2>&1 | quiet
fi
if has cleanup; then   # block-face check, soma fill, soma mask, renders (tag nodeonly)
  $PY src/scripts/cell_cleanup.py "$OUT" --tag nodeonly 2>&1 | quiet
fi
if has boxes; then     # region = cell (+1 um) & IPL (+2 um); one box per 1024^3 shard
  $PY src/scripts/mito_boxes.py "$OUT" --layers IPL 2>&1 | quiet
fi
if has infer; then     # 4 models x boxes on all MIG slices; watershed per box as predictions arrive (24 procs)
  # projected inference time (19 s per job + windows / 190 it/s, largest first on 32 slices) must fit the limit
  "$HOME/venvs/mito-cell-vis/bin/python" - "$OUT/mito/boxes_IPL.json" <<'EOF'
import heapq, json, sys
import numpy as np
b = json.load(open(sys.argv[1]))
t = [19 + np.prod(np.array(s) / [48, 48, 12] + 2) / 190 for _, s in b.values()] * 4
h = [0.0] * 32
for x in sorted(t, reverse=True):
    heapq.heapreplace(h, h[0] + x)
v = sum(np.prod(s) for _, s in b.values())
print(f"{len(b)} boxes, {v / 1e9:.2f} G voxels; projected inference {max(h) / 60:.1f} min on 32 slices")
sys.exit(0 if max(h) < 1500 else 3)
EOF
  DATE=$(date +%F)
  D=$("$HOME/venvs/mito-cell-vis/bin/python" -c "from mito_cell_vis.paths import new_output_dir; print(new_output_dir('$DATE', 'mito-$CELL'))")
  mkdir -p "$D/work"
  echo "$D" > "$OUT/mito/run_dir.txt"
  cp "$OUT/mito/boxes_IPL.zip" "$OUT/mito/boxes_IPL.json" "$OUT/mito/region_IPL.npz" "$D/work/"
  BOXES=$("$HOME/venvs/mito-cell-vis/bin/python" -c "
import json, numpy as np; b = json.load(open('$D/work/boxes_IPL.json'))
print(' '.join(sorted(b, key=lambda k: -np.prod(b[k][1]))))")
  ( cd "$D/work" && env $CNEDL_ENV timeout 1790 "$HOME/venvs/cnedl/bin/python" \
      "$HOME/gits/organelles/src/cnedl_runs/predict_boxes.py" --annotation "$D/work/boxes_IPL.zip" --boxes $BOXES \
      --runs $MODELS/se2_s1 $MODELS/se2_s2 $MODELS/se2_s3 $MODELS/se2_s4 --out "$D/work/pred" --timeout 1700 \
      > "$D/work/predict.log" 2>&1 ) &
  PRED=$!
  sleep 20
  env $CNEDL_ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 timeout 1790 \
    "$HOME/venvs/cnedl/bin/python" -W ignore src/scripts/mito_instances.py --pred "$D/work/pred" \
    --boxes-json "$D/work/boxes_IPL.json" --region "$D/work/region_IPL.npz" --out "$D/work/inst" --watch --workers 24 \
    > "$D/work/inst.log" 2>&1
  wait $PRED
  echo "inference: $(grep -c 'rc 0' "$D/work/predict.log") ok, $(grep -c FAILED "$D/work/predict.log" || true) failed"
  tail -n 1 "$D/work/inst.log"
fi
if has assemble; then  # stats (32 procs) -> merge (IPL >= 10 %, soma mitos omitted, in-cell rule) -> dataset
  D=$(run_dir)
  $PY src/scripts/mito_assemble.py stats --work "$D/work" --cell-dir "$OUT" --fill-tag nodeonly --workers 32 2>&1 | quiet | tail -n 1
  $PY src/scripts/mito_assemble.py merge --work "$D/work" --out "$D" 2>&1 | quiet
  $PY src/scripts/mito_assemble.py write --work "$D/work" --out "$D" --cell "$CELL" --workers 32 2>&1 | quiet | tail -n 2
fi
if has render; then    # mito meshes + renders, HTML viewers (cell surface; cell + mitos)
  D=$(run_dir)
  $PY src/scripts/mito_meshes.py "$OUT" --out-dir "$D" --cell "$CELL" 2>&1 | quiet
  $PY src/scripts/cell_web_viewer.py "$OUT" --nml "$NML" 2>&1 | quiet
  $PY src/scripts/cell_web_viewer.py "$OUT" --nml "$NML" --mitos "$OUT/mito/mitos_$CELL.vtp" --objects "$D/objects.csv" \
    --mito-reduction 0.85 --out "$OUT/${CELL}_cell_mitos.html" 2>&1 | quiet
fi
if has cleanup_tmp; then
  D=$(run_dir)
  for p in "$D/work/pred" "$D/work/inst"; do
    r=$(realpath "$p")
    [[ $r == /data/outputs/*-mcv-mito-$CELL/work/* ]] || { echo "refusing to delete $r"; exit 1; }
    rm -r "$r" && echo "deleted $r"
  done
fi
