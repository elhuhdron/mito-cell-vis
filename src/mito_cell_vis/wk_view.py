"""Viewing copies of WebKnossos datasets: the self-contained dataset plus the full EM linked through GPFS.

The EM `color` layer entry is taken from the retina-layers viewing copy (the precedent, CLAUDE.md), whose mag paths
point to the EM dataset on GPFS. Optional attachments (e.g. the segmentation's meshfile) are linked by absolute GPFS
paths. GPFS paths are written into metadata only, never accessed from the sandbox.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from mito_cell_vis import paths

VIEW_PRECEDENT = Path("/data/outputs/2026-11-24-retina-layers-volume/Retina_macaque_MEA_REIMAGE-ufine-layers")


def em_color_layer() -> dict:
    """datasource entry of the EM `color` layer with absolute GPFS mag paths (from the precedent viewing copy)."""
    prec = json.loads((VIEW_PRECEDENT / "datasource-properties.json").read_text())
    color = next(l for l in prec["dataLayers"] if l["name"] == "color")
    if not all(str(m["path"]).startswith(str(paths.GPFS_EM_DATASET)) for m in color["mags"]):
        raise ValueError("precedent color layer does not point to the GPFS EM dataset")
    return color


def make_view_copy(dpath: Path, vpath: Path, attachments: dict[str, dict] | None = None) -> Path:
    """Copy dataset ``dpath`` to ``vpath`` (new) and prepend the GPFS-linked EM `color` layer.

    ``attachments``: {layer name: attachments dict} merged into those layers' entries, e.g.
    ``{"cell": {"meshes": [{"name": "meshfile", "path": "/gpfs/...", "dataFormat": "zarr3"}]}}``.
    """
    vpath = paths.check_output_path(vpath, must_not_exist=True)
    shutil.copytree(dpath, vpath, symlinks=False)
    props = json.loads((vpath / "datasource-properties.json").read_text())
    for layer in props["dataLayers"]:
        for kind, items in (attachments or {}).get(layer["name"], {}).items():
            for it in items:
                if not str(it["path"]).startswith("/gpfs/"):
                    raise ValueError(f"attachment path should be an absolute GPFS path: {it['path']}")
            layer.setdefault("attachments", {}).setdefault(kind, []).extend(items)
    props["dataLayers"] = [em_color_layer()] + props["dataLayers"]
    props["id"] = {"name": vpath.name, "team": ""}
    (vpath / "datasource-properties.json").write_text(json.dumps(props, indent=2))
    return vpath
