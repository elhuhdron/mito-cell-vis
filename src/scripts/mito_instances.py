"""Per-cell mito export, step 3: ensemble mean -> mask to the cell region -> geodesic watershed, per box.

Runs in the cne-dl venv (label-tools), importing organelles' instance_methods.segment unchanged:

  PYTHONDONTWRITEBYTECODE=1 \\
  PYTHONPATH=$HOME/gits/organelles/src/scripts:$HOME/gits/organelles/src/organelles:$HOME/gits/pvw-scripts/label-tools/objects \\
  ~/venvs/cnedl/bin/python src/scripts/mito_instances.py --pred <dir with se2_s*/<box>.npy> --boxes-json <boxes.json> \\
      --region outputs/GC5521/mito/region_IPL.npz --out <dir> [--box <name> ...] [--watch --workers 24]

--watch: run alongside predict_boxes.py. Each box is processed (in a pool of --workers processes) as soon as all
its model predictions exist; stops when every box is done, or when predict_record.json appears in --pred (the
inference is finished) and nothing else can start.

(PYTHONDONTWRITEBYTECODE keeps __pycache__ out of the organelles checkout.)

Per box, written to <out>/:
  <box>_mean.npy    mean sigmoid of the models, float16, **x y z**
  <box>_labels.npy  instances, uint32, **x y z** (unlike organelles' labels_*/ files, which are z y x),
                    0 = background, ids 1..n per box; pieces < --piece-min-size voxels dropped
  <box>.json        timing and counts
Settings: v11 se2 geodesic watershed from organelles docs/mito_model.md (floor 0.54, peak 0.6, min_distance 3,3,1,
spacing 128 nm, geo_dist 2048 nm, geo_factor 1.2). The final size threshold (50 voxels) is applied after the
merge across box faces, as in organelles' ipl_export.py.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

WS_CONFIG = {"floor": 0.54, "peak": 0.6, "min_distance": [3, 3, 1], "spacing": 128.0, "geo_dist": 2048.0,
             "geo_factor": 1.2}


def check_out(p: Path) -> Path:
    r = Path(p).resolve()
    if str(r).startswith("/data/inputs"):
        raise SystemExit(f"refusing to write under /data/inputs: {r}")
    return Path(p)


def region_mask(npz, offset, size) -> np.ndarray:
    """Region mask (bool, x y z, mag 1) for a mag-1 box from region_<layers>.npz (grid aligned)."""
    g, o0, reg = npz["grid_mag"], npz["offset"], npz["region"]
    o = np.asarray(offset) - o0
    if np.any(o % g) or np.any(np.asarray(size) % g):
        raise ValueError("box not aligned to the region grid")
    a, b = o // g, (o + np.asarray(size)) // g
    m = reg[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
    return m.repeat(g[0], 0).repeat(g[1], 1).repeat(g[2], 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--boxes-json", type=Path, required=True)
    ap.add_argument("--region", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--box", nargs="*")
    ap.add_argument("--models", nargs="+", default=["se2_s1", "se2_s2", "se2_s3", "se2_s4"])
    ap.add_argument("--piece-min-size", type=int, default=10)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    out = check_out(a.out)
    out.mkdir(parents=True, exist_ok=True)
    boxes = json.loads(a.boxes_json.read_text())
    names = a.box or list(boxes)
    todo = [n for n in names if not (out / f"{n}.json").exists()]
    if not a.watch and a.workers <= 1:
        for name in todo:
            process(name, boxes[name], a)
        return
    from concurrent.futures import ProcessPoolExecutor

    t0, futs = time.time(), {}
    ready = lambda n: all((a.pred / m / f"{n}.npy").exists() for m in a.models)
    with ProcessPoolExecutor(a.workers) as ex:
        while True:
            for n in [n for n in todo if n not in futs and (ready(n) or not a.watch)]:
                futs[n] = ex.submit(process, n, boxes[n], a)
            pending = [n for n in todo if n not in futs]
            if not pending or (a.watch and (a.pred / "predict_record.json").exists()
                               and not [n for n in pending if ready(n)]):
                break
            time.sleep(5)
        failed = []
        for n, f in futs.items():
            try:
                f.result()
            except Exception as e:  # report and go on with the other boxes
                failed.append(n)
                print(f"{n}: FAILED {e!r}", flush=True)
    missing = [n for n in todo if n not in futs]
    print(json.dumps({"done": len(futs) - len(failed), "failed": failed, "no_prediction": missing,
                      "seconds": round(time.time() - t0)}), flush=True)


def process(name, box, a):
    from instance_methods import segment  # organelles/src/scripts (on PYTHONPATH)

    out = a.out
    npz = np.load(a.region)
    offset, size = box
    t = {"box": name, "offset": offset, "size": size}
    t0 = time.time()
    p = np.zeros(size, np.float32)
    for m in a.models:
        p += np.load(a.pred / m / f"{name}.npy").astype(np.float32).squeeze()
    p /= len(a.models)
    if p.shape != tuple(size):
        raise ValueError(f"{name}: prediction shape {p.shape} != box size {size}")
    t["t_mean"] = time.time() - t0
    mask = region_mask(npz, offset, size)
    p[~mask] = 0
    t["region_frac"] = float(mask.mean())
    np.save(check_out(out / f"{name}_mean.npy"), p.astype(np.float16))
    t1 = time.time()
    lab = np.asarray(segment("lt_ws_geo", WS_CONFIG, p, a.piece_min_size))
    t["t_ws"] = time.time() - t1
    ids = np.unique(lab[lab > 0])
    seq = np.zeros(int(lab.max()) + 1, np.uint32)
    seq[ids] = np.arange(1, ids.size + 1, dtype=np.uint32)
    np.save(check_out(out / f"{name}_labels.npy"), seq[lab])
    t.update(n_objects=int(ids.size), t_total=time.time() - t0, voxels=int(np.prod(size)),
             max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    (check_out(out / f"{name}.json")).write_text(json.dumps(t, indent=1))
    print(json.dumps(t), flush=True)


if __name__ == "__main__":
    main()
