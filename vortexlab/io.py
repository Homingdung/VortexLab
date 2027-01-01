"""HDF5 checkpointing, VTK ImageData (.vti) export for ParaView/PyVista, and CSV logging."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py
import numpy as np
import pyvista as pv

from .spectral import SpectralGrid3D, to_numpy


def save_checkpoint_h5(
    path: Path | str,
    t: float,
    step: int,
    fields: Dict[str, Any],
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Save simulation state (spectral or physical fields) cleanly to HDF5."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["t"] = float(t)
        f.attrs["step"] = int(step)
        if meta:
            f.attrs["meta_json"] = json.dumps(meta)
        for name, arr in fields.items():
            if arr is not None:
                f.create_dataset(name, data=to_numpy(arr))


def load_checkpoint_h5(path: Path | str) -> Tuple[float, int, Dict[str, np.ndarray], Dict[str, Any]]:
    """Load simulation state from HDF5 checkpoint."""
    with h5py.File(path, "r") as f:
        t = float(f.attrs["t"])
        step = int(f.attrs["step"])
        meta = json.loads(f.attrs["meta_json"]) if "meta_json" in f.attrs else {}
        fields = {k: f[k][:] for k in f.keys()}
    return t, step, fields, meta


def save_snapshot_vti(
    path: Path | str,
    grid: SpectralGrid3D,
    point_fields: Dict[str, Any],
    downscale: int = 1,
) -> None:
    """Export 3D structured fields to ParaView-compatible VTK ImageData (.vti).

    point_fields values can be scalar (Nx, Ny, Nz) or vector (3, Nx, Ny, Nz).
    Stored in float32 to keep disk usage manageable for multi-hundred-frame animations.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = max(1, int(downscale))
    nx, ny, nz = grid.nx // s, grid.ny // s, grid.nz // s
    img = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=(grid.dx * s, grid.dy * s, grid.dz * s),
        origin=(0.0, 0.0, 0.0),
    )
    for name, arr in point_fields.items():
        if arr is None:
            continue
        np_arr = to_numpy(arr)
        if np_arr.ndim == 3:
            sub = np_arr[::s, ::s, ::s].astype(np.float32, copy=False)
            img.point_data[name] = sub.ravel(order="F")
        elif np_arr.ndim == 4 and np_arr.shape[0] == 3:
            sub = np_arr[:, ::s, ::s, ::s].astype(np.float32, copy=False)
            # PyVista expects (N_points, 3) in Fortran point ordering
            vec = np.stack([sub[0].ravel(order="F"), sub[1].ravel(order="F"), sub[2].ravel(order="F")], axis=-1)
            img.point_data[name] = vec
        else:
            raise ValueError(f"Unsupported field shape for '{name}': {np_arr.shape}")
    img.save(str(path), binary=True)


class DiagnosticsLogger:
    """Append-only CSV + JSON summary logger for physical diagnostics."""

    def __init__(self, csv_path: Path | str):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: List[Dict[str, float]] = []
        self._header_written = False

    def log(self, record: Dict[str, float]) -> None:
        self.rows.append(record)
        mode = "a" if self._header_written else "w"
        with open(self.csv_path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(record.keys()))
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow(record)
