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
#
# Variant MITO_REGION=all (user, 2026-11-27): mitos are not restricted to the IPL (region = cell + 1 um in all
# layers, no IPL keep rule); soma mitos are still omitted. Steps boxes..render then use outputs/<cell>/mito_all_layers/,
# run directory /data/outputs/<date>-mcv-mito-<cell>-all-layers, dataset <cell>_mito_all_layers (+ _view) and page
# outputs/<cell>/<cell>_cell_mitos_all_layers.html. segments and cleanup are shared with the IPL variant.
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
run_dir() { cat "$MD/run_dir.txt"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }
case ${MITO_REGION:-IPL} in
  IPL) TAG=IPL; MD=$OUT/mito; SFX=""; BOXARGS="--layers IPL"; LAYER_FRAC=0.10; LABEL="IPL" ;;
  all) TAG=all; MD=$OUT/mito_all_layers; SFX=_all_layers; BOXARGS="--no-layer-restrict --mito-dir $MD"
       LAYER_FRAC=0; LABEL="all layers" ;;
  *) echo "MITO_REGION must be IPL or all"; exit 1 ;;
esac
DSET=${CELL}_mito$SFX

[[ -f $NML ]] || { echo "no $NML"; exit 1; }
echo "== $CELL ($TAG): $STEPS"

if has segments; then  # node ids (+ snapping of id-0 nodes) -> segments, meshes, first renders
  # outputs/<cell>/exclude_segments.txt: segment ids removed after the user's check (one per line, # comments)
  EXCL=""
  [[ -f $OUT/exclude_segments.txt ]] && EXCL=$(sed 's/#.*//' "$OUT/exclude_segments.txt" | tr -s ' \n' ' ')
  $PY src/scripts/cell_segments.py "$NML" --out "$OUT" ${EXCL:+--exclude $EXCL} 2>&1 | quiet
fi
if has cleanup; then   # block-face check, soma fill, soma mask, renders (tag nodeonly)
  $PY src/scripts/cell_cleanup.py "$OUT" --tag nodeonly 2>&1 | quiet
fi
if has boxes; then     # region = cell (+1 um) & IPL (+2 um) [all: cell (+1 um)]; one box per 1024^3 shard
  $PY src/scripts/mito_boxes.py "$OUT" $BOXARGS 2>&1 | quiet
fi
if has infer; then     # 4 models x boxes on all MIG slices; watershed per box as predictions arrive (24 procs)
  # Boxes are split into batches projected at <= 15 min of inference each (19 s per job + windows / 190 it/s,
  # largest first on 32 slices); each batch (inference + watershed) is one job under the 30-min limit.
  DATE=$(date +%F)
  D=$("$HOME/venvs/mito-cell-vis/bin/python" -c "from mito_cell_vis.paths import new_output_dir; print(new_output_dir('$DATE', 'mito-$CELL${SFX//_/-}'))")
  mkdir -p "$D/work/pred"
  echo "$D" > "$MD/run_dir.txt"
  cp "$MD/boxes_$TAG.zip" "$MD/boxes_$TAG.json" "$MD/region_$TAG.npz" "$D/work/"
  "$HOME/venvs/mito-cell-vis/bin/python" - "$D/work/boxes_$TAG.json" "$D/work/batches.txt" <<'EOF2'
import heapq, json, sys
import numpy as np
b = json.load(open(sys.argv[1]))
cost = {n: 19 + np.prod(np.array(s) / [48, 48, 12] + 2) / 190 for n, (_, s) in b.items()}
def makespan(names):
    h = [0.0] * 32
    for x in sorted([cost[n] for n in names] * 4, reverse=True):
        heapq.heapreplace(h, h[0] + x)
    return max(h)
order = sorted(b, key=lambda n: -cost[n])
k = 1
while True:
    batches = [order[i::k] for i in range(k)]  # round robin over size-sorted boxes: similar batches
    if max(makespan(x) for x in batches) <= 900:
        break
    k += 1
v = sum(np.prod(s) for _, s in b.values())
print(f"{len(b)} boxes, {v / 1e9:.2f} G voxels; {k} batch(es), projected inference "
      + ", ".join(f"{makespan(x) / 60:.1f}" for x in batches) + " min on 32 slices")
open(sys.argv[2], "w").write("\n".join(" ".join(x) for x in batches) + "\n")
EOF2
  mapfile -t BATCHES < "$D/work/batches.txt"
  n=0
  for BOXES in "${BATCHES[@]}"; do
    n=$((n + 1)); P="$D/work/pred/batch$n"
    ( cd "$D/work" && env $CNEDL_ENV timeout 1790 "$HOME/venvs/cnedl/bin/python" \
        "$HOME/gits/organelles/src/cnedl_runs/predict_boxes.py" --annotation "$D/work/boxes_$TAG.zip" --boxes $BOXES \
        --runs $MODELS/se2_s1 $MODELS/se2_s2 $MODELS/se2_s3 $MODELS/se2_s4 --out "$P" --timeout 1700 \
        > "$D/work/predict_batch$n.log" 2>&1 < /dev/null ) &
    PRED=$!
    sleep 20
    env $CNEDL_ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 timeout 1790 \
      "$HOME/venvs/cnedl/bin/python" -W ignore src/scripts/mito_instances.py --pred "$P" \
      --boxes-json "$D/work/boxes_$TAG.json" --region "$D/work/region_$TAG.npz" --out "$D/work/inst" --box $BOXES \
      --watch --workers 24 > "$D/work/inst_batch$n.log" 2>&1
    wait $PRED
    echo "batch $n: inference $(grep -c 'rc 0' "$D/work/predict_batch$n.log") ok," \
         "$(grep -c FAILED "$D/work/predict_batch$n.log" || true) failed; $(tail -n 1 "$D/work/inst_batch$n.log")"
  done
fi
if has assemble; then  # stats (32 procs) -> merge (IPL >= 10 % [all: no layer rule], soma mitos omitted, in-cell rule) -> dataset
  D=$(run_dir)
  $PY src/scripts/mito_assemble.py stats --tag $TAG --work "$D/work" --cell-dir "$OUT" --fill-tag nodeonly --workers 32 2>&1 | quiet | tail -n 1
  $PY src/scripts/mito_assemble.py merge --tag $TAG --work "$D/work" --out "$D" --layer-frac $LAYER_FRAC 2>&1 | quiet
  $PY src/scripts/mito_assemble.py write --tag $TAG --work "$D/work" --out "$D" --cell "$CELL" --dataset "$DSET" --workers 32 2>&1 | quiet | tail -n 2
fi
if has render; then    # mito meshes + renders, HTML viewers (cell surface; cell + mitos)
  D=$(run_dir)
  $PY src/scripts/mito_meshes.py "$OUT" --out-dir "$D" --cell "$CELL" --dataset "$DSET" --mito-dir "$MD" 2>&1 | quiet
  [[ $TAG == IPL ]] && $PY src/scripts/cell_web_viewer.py "$OUT" --nml "$NML" 2>&1 | quiet  # surface page: same for both
  $PY src/scripts/cell_web_viewer.py "$OUT" --nml "$NML" --mitos "$MD/mitos_$CELL.vtp" --objects "$D/objects.csv" \
    --mito-reduction 0.85 --mito-label "$LABEL" --out "$OUT/${CELL}_cell_mitos$SFX.html" 2>&1 | quiet
fi
if has cleanup_tmp; then
  D=$(run_dir)
  for p in "$D/work/pred" "$D/work/inst"; do
    r=$(realpath "$p")
    [[ $r == /data/outputs/*-mcv-mito-$CELL${SFX//_/-}/work/* ]] || { echo "refusing to delete $r"; exit 1; }
    rm -r "$r" && echo "deleted $r"
  done
fi
