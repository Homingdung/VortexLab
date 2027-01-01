"""CLI runner for VortexLab PDE simulations: python -m vortexlab.run --case 02 --preset preview."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import yaml

from .diagnostics import mhd_diagnostics, ns_diagnostics
from .initial_conditions import (
    closed_filament_tube,
    double_harris_sheet_ic,
    flux_tubes_reconnection_ic,
    hopf_link_curves,
    leapfrogging_vortex_rings_ic,
    trefoil_curve,
)
from .io import DiagnosticsLogger, save_checkpoint_h5, save_snapshot_vti
from .mhd import ResistiveMHD3D
from .navier_stokes import NavierStokes3D
from .spectral import SpectralGrid3D, to_numpy

CASE_CONFIG_MAP = {
    "02": "configs/02_leapfrogging.yaml",
    "04": "configs/04_trefoil.yaml",
    "05": "configs/05_hopf_link.yaml",
    "06a": "configs/06a_harris.yaml",
    "06b": "configs/06b_flux_tubes.yaml",
}


def run_case(case_id: str, preset: str = "preview", root: Path = Path(".")) -> Path:
    cfg_path = root / CASE_CONFIG_MAP[case_id]
    cfg = yaml.safe_load(cfg_path.read_text())
    p = cfg["presets"][preset]

    out_dir = root / "outputs" / f"case_{case_id}_{preset}"
    vti_dir = out_dir / "vti"
    vti_dir.mkdir(parents=True, exist_ok=True)

    shape = tuple(p["shape"])
    lengths = tuple(float(L) for L in cfg["domain"]["lengths"])
    dtype = p.get("dtype", "float64")
    grid = SpectralGrid3D(shape=shape, lengths=lengths, backend="auto", dtype=dtype)
    print(
        f"[VortexLab] Case {case_id} ({preset}) | grid={shape} | L={lengths} | "
        f"dtype={dtype} | est VRAM={grid.memory_estimate_gb(14):.2f} GiB",
        flush=True,
    )

    t_end = float(p["t_end"])
    n_frames = int(p["n_frames"])
    save_dt = t_end / max(n_frames - 1, 1)
    downscale = int(p.get("vti_downscale", 1))
    cfl = float(cfg["numerics"].get("cfl", 0.45))
    dt_max = float(p.get("dt_max", 0.02))

    logger = DiagnosticsLogger(out_dir / "diagnostics.csv")
    manifest_frames = []
    max_tracker: Dict[str, float] = {}
    peak_val = -1.0
    peak_idx = 0

    is_mhd = case_id in ("06a", "06b")
    t0_wall = time.perf_counter()

    if not is_mhd:
        nu = float(cfg["physics"]["nu"])
        kappa = float(cfg["physics"].get("kappa", nu))
        solver = NavierStokes3D(grid, nu=nu, cfl=cfl, kappa=kappa)

        if case_id == "02":
            omega_hat, phi_hat = leapfrogging_vortex_rings_ic(
                grid,
                R=float(cfg["ic"]["R"]),
                a=float(cfg["ic"]["a"]),
                Gamma=float(cfg["ic"]["Gamma"]),
                separation=float(cfg["ic"]["separation"]),
                x_start=float(cfg["ic"]["x_start"]),
            )
        elif case_id == "04":
            center = tuple(0.5 * L for L in lengths)
            c = trefoil_curve(
                n_pts=int(cfg["ic"].get("n_pts", 512)),
                scale=float(cfg["ic"]["scale"]),
                center=center,
            )
            omega_hat = closed_filament_tube(
                grid, [c], [float(cfg["ic"]["Gamma"])], core_radius=float(cfg["ic"]["a"])
            )
            phi_hat = None
        elif case_id == "05":
            center = tuple(0.5 * L for L in lengths)
            c1, c2, lk, dmin = hopf_link_curves(
                n_pts=int(cfg["ic"].get("n_pts", 512)),
                radius=float(cfg["ic"]["R"]),
                center=center,
            )
            print(f"  [Hopf IC] Gauss Lk={lk:+.4f}, min_dist={dmin:.4f}, a={cfg['ic']['a']}", flush=True)
            omega_hat = closed_filament_tube(
                grid,
                [c1, c2],
                [float(cfg["ic"]["Gamma1"]), float(cfg["ic"]["Gamma2"])],
                core_radius=float(cfg["ic"]["a"]),
            )
            phi_hat = None
        else:
            raise ValueError(f"Unsupported NS case: {case_id}")

        def dump_ns(frame_i: int, t_cur: float):
            nonlocal peak_val, peak_idx
            d = ns_diagnostics(grid, omega_hat, nu, t_cur)
            logger.log(d)
            u_hat = grid.biot_savart_hat(omega_hat)
            u = grid.irfftn_vec(u_hat)
            omega = grid.irfftn_vec(omega_hat)
            xp = grid.xp
            w_mag = xp.sqrt(omega[0]**2 + omega[1]**2 + omega[2]**2)
            u_mag = xp.sqrt(u[0]**2 + u[1]**2 + u[2]**2)
            hel = u[0] * omega[0] + u[1] * omega[1] + u[2] * omega[2]
            phi_real = grid.irfftn(phi_hat) if phi_hat is not None else None

            wm = float(xp.max(w_mag))
            um = float(xp.max(u_mag))
            hm = float(xp.max(xp.abs(hel)))
            max_tracker["omega_mag"] = max(max_tracker.get("omega_mag", 0.0), wm)
            max_tracker["u_mag"] = max(max_tracker.get("u_mag", 0.0), um)
            max_tracker["hel_abs"] = max(max_tracker.get("hel_abs", 0.0), hm)

            metric = d["Z"] if case_id in ("04", "05") else wm
            if frame_i > 0 and metric > peak_val:
                peak_val = metric
                peak_idx = frame_i

            fname = f"frame_{frame_i:04d}.vti"
            save_snapshot_vti(
                vti_dir / fname,
                grid,
                {
                    "omega": omega,
                    "omega_mag": w_mag,
                    "u": u,
                    "u_mag": u_mag,
                    "helicity": hel,
                    "phi": phi_real,
                },
                downscale=downscale,
            )
            manifest_frames.append({
                "file": fname,
                "t": round(t_cur, 5),
                "diag_text": f"E={d['E']:.3f}  Z={d['Z']:.2f}  H={d['H']:.3f}",
            })
            return d

        t = 0.0
        step = 0
        next_save = 0.0
        frame_i = 0
        d0 = dump_ns(frame_i, t)
        print(f"  frame {frame_i:3d} (t={t:6.3f}) | E={d0['E']:.4f} Z={d0['Z']:.3f} H={d0['H']:.4f} wmax={d0['omega_max']:.2f} cut={d0['spec_cutoff_ratio']:.1e}", flush=True)
        frame_i += 1
        next_save += save_dt

        while t < t_end - 1e-12 and frame_i < n_frames:
            dt = solver.compute_dt(omega_hat, dt_max=dt_max)
            if t + dt >= next_save:
                dt = max(next_save - t, 1e-9)
                do_save = True
            else:
                do_save = False
            omega_hat, phi_hat = solver.step(omega_hat, dt, phi_hat)
            t += dt
            step += 1
            if do_save:
                d = dump_ns(frame_i, t)
                if frame_i % max(1, n_frames // 10) == 0 or frame_i == n_frames - 1:
                    print(
                        f"  frame {frame_i:3d}/{n_frames-1} (t={t:6.3f}, step={step}) | "
                        f"E={d['E']:.4f} Z={d['Z']:.3f} H={d['H']:.4f} wmax={d['omega_max']:.2f} "
                        f"cut={d['spec_cutoff_ratio']:.1e} | {time.perf_counter()-t0_wall:.1f}s",
                        flush=True,
                    )
                frame_i += 1
                next_save = frame_i * save_dt

        save_checkpoint_h5(
            out_dir / "checkpoint_final.h5",
            t=t,
            step=step,
            fields={"omega_hat": omega_hat, "phi_hat": phi_hat},
            meta={"case": case_id, "preset": preset, "shape": shape, "lengths": lengths},
        )
        fixed_ranges = {
            "omega_mag": [0.0, 0.85 * max_tracker["omega_mag"]],
            "u_mag": [0.0, 0.90 * max_tracker["u_mag"]],
            "helicity": [-0.55 * max_tracker["hel_abs"], 0.55 * max_tracker["hel_abs"]],
        }

    else:
        nu = float(cfg["physics"]["nu"])
        eta = float(cfg["physics"]["eta"])
        solver = ResistiveMHD3D(grid, nu=nu, eta=eta, cfl=cfl)

        if case_id == "06a":
            u_hat, B_hat = double_harris_sheet_ic(
                grid,
                B0=float(cfg["ic"]["B0"]),
                sheet_width=float(cfg["ic"]["sheet_width"]),
                psi_pert=float(cfg["ic"]["psi_pert"]),
                guide_field=float(cfg["ic"].get("guide_field", 0.0)),
            )
        elif case_id == "06b":
            u_hat, B_hat, lk, dmin = flux_tubes_reconnection_ic(
                grid,
                radius=float(cfg["ic"]["R"]),
                core_radius=float(cfg["ic"]["a"]),
                flux=float(cfg["ic"]["flux"]),
                stagnation_amp=float(cfg["ic"].get("stagnation_amp", 0.2)),
            )
            print(f"  [MHD Flux Tubes IC] Gauss Lk={lk:+.4f}, min_dist={dmin:.4f}", flush=True)
        else:
            raise ValueError(f"Unsupported MHD case: {case_id}")

        def dump_mhd(frame_i: int, t_cur: float):
            nonlocal peak_val, peak_idx
            d = mhd_diagnostics(grid, u_hat, B_hat, nu, eta, t_cur)
            logger.log(d)
            j_hat = grid.curl_hat(B_hat)
            u = grid.irfftn_vec(u_hat)
            B = grid.irfftn_vec(B_hat)
            j = grid.irfftn_vec(j_hat)
            xp = grid.xp
            u_mag = xp.sqrt(u[0]**2 + u[1]**2 + u[2]**2)
            B_mag = xp.sqrt(B[0]**2 + B[1]**2 + B[2]**2)
            J_mag = xp.sqrt(j[0]**2 + j[1]**2 + j[2]**2)

            max_tracker["B_mag"] = max(max_tracker.get("B_mag", 0.0), float(xp.max(B_mag)))
            max_tracker["J_mag"] = max(max_tracker.get("J_mag", 0.0), float(xp.max(J_mag)))
            max_tracker["u_mag"] = max(max_tracker.get("u_mag", 0.0), float(xp.max(u_mag)))

            if frame_i > 0 and d["Jmax"] > peak_val:
                peak_val = d["Jmax"]
                peak_idx = frame_i

            fname = f"frame_{frame_i:04d}.vti"
            save_snapshot_vti(
                vti_dir / fname,
                grid,
                {
                    "B": B,
                    "B_mag": B_mag,
                    "J": j,
                    "J_mag": J_mag,
                    "u": u,
                    "u_mag": u_mag,
                },
                downscale=downscale,
            )
            manifest_frames.append({
                "file": fname,
                "t": round(t_cur, 5),
                "diag_text": f"Ek={d['Ek']:.3f}  Em={d['Em']:.3f}  Jmax={d['Jmax']:.2f}",
            })
            return d

        t = 0.0
        step = 0
        next_save = 0.0
        frame_i = 0
        d0 = dump_mhd(frame_i, t)
        print(f"  frame {frame_i:3d} (t={t:6.3f}) | Ek={d0['Ek']:.4f} Em={d0['Em']:.4f} Hm={d0['Hm']:.4f} Jmax={d0['Jmax']:.2f}", flush=True)
        frame_i += 1
        next_save += save_dt

        while t < t_end - 1e-12 and frame_i < n_frames:
            dt = solver.compute_dt(u_hat, B_hat, dt_max=dt_max)
            if t + dt >= next_save:
                dt = max(next_save - t, 1e-9)
                do_save = True
            else:
                do_save = False
            u_hat, B_hat = solver.step(u_hat, B_hat, dt)
            t += dt
            step += 1
            if do_save:
                d = dump_mhd(frame_i, t)
                if frame_i % max(1, n_frames // 10) == 0 or frame_i == n_frames - 1:
                    print(
                        f"  frame {frame_i:3d}/{n_frames-1} (t={t:6.3f}, step={step}) | "
                        f"Ek={d['Ek']:.4f} Em={d['Em']:.4f} Hm={d['Hm']:.4f} Jmax={d['Jmax']:.2f} "
                        f"cut={d['spec_cutoff_ratio']:.1e} | {time.perf_counter()-t0_wall:.1f}s",
                        flush=True,
                    )
                frame_i += 1
                next_save = frame_i * save_dt

        save_checkpoint_h5(
            out_dir / "checkpoint_final.h5",
            t=t,
            step=step,
            fields={"u_hat": u_hat, "B_hat": B_hat},
            meta={"case": case_id, "preset": preset, "shape": shape, "lengths": lengths},
        )
        fixed_ranges = {
            "B_mag": [0.0, 0.90 * max_tracker["B_mag"]],
            "J_mag": [0.0, 0.90 * max_tracker["J_mag"]],
            "u_mag": [0.0, max(0.90 * max_tracker["u_mag"], 1e-3)],
        }

    wall_s = round(time.perf_counter() - t0_wall, 2)
    manifest = {
        "case": case_id,
        "preset": preset,
        "shape": list(shape),
        "lengths": list(lengths),
        "wall_s": wall_s,
        "peak_frame_idx": peak_idx,
        "fixed_ranges": fixed_ranges,
        "frames": manifest_frames,
    }
    (vti_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[VortexLab] Finished case {case_id} ({preset}) in {wall_s}s -> {out_dir}", flush=True)
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Run a VortexLab PDE simulation.")
    parser.add_argument("--case", required=True, choices=list(CASE_CONFIG_MAP.keys()))
    parser.add_argument("--preset", default="preview", choices=["preview", "production"])
    args = parser.parse_args()
    run_case(args.case, args.preset)


if __name__ == "__main__":
    main()
