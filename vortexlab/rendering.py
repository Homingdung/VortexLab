"""Off-screen PyVista/VTK 3D scientific visualization pipeline for VortexLab.

Completely decoupled from PDE solvers: reads ParaView-compatible .vti snapshots
and exports 1920x1080 60fps H.264 MP4 videos + 3840x2160 4K still thumbnails.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import pyvista as pv

pv.OFF_SCREEN = True


STYLE_PRESETS = {
    "scientific": {
        "bg": "#5E6478",          # Classical ParaView slate blue-grey
        "box_color": "#FFFFFF",
        "box_opacity": 0.85,
        "box_width": 1.4,
        "text_color": "#FFFFFF",
        "show_axes": True,
        "show_scalar_bar": True,
        "ambient": 0.25,
        "diffuse": 0.75,
        "specular": 0.25,
    },
    "cinematic": {
        "bg": "#0A0F1D",          # Deep dark navy
        "box_color": "#64748B",
        "box_opacity": 0.35,
        "box_width": 1.0,
        "text_color": "#E2E8F0",
        "show_axes": False,
        "show_scalar_bar": False,
        "ambient": 0.22,
        "diffuse": 0.80,
        "specular": 0.45,
    },
}


def _setup_plotter(
    style: str,
    window_size: Tuple[int, int],
) -> pv.Plotter:
    cfg = STYLE_PRESETS[style]
    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background(cfg["bg"])
    try:
        pl.enable_depth_peeling(10)
    except Exception:
        pass
    try:
        pl.enable_anti_aliasing("msaa")
    except Exception:
        pass
    return pl


def _compute_camera(
    bounds: Tuple[float, float, float, float, float, float],
    case_id: str,
    frame_frac: float,
) -> List[Tuple[float, float, float]]:
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    cx, cy, cz = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
    lx, ly, lz = xmax - xmin, ymax - ymin, zmax - zmin
    diag = math.sqrt(lx * lx + ly * ly + lz * lz)

    if case_id == "02":
        # Elongated box 3/4 oblique view matching ParaView vortex-ring reference
        az = math.radians(-58.0 + 16.0 * frame_frac)
        el = math.radians(17.0)
        dist = 1.32 * diag
        pos = (
            cx + dist * math.cos(el) * math.cos(az),
            cy + dist * math.cos(el) * math.sin(az),
            cz + dist * math.sin(el),
        )
        return [pos, (cx, cy, cz), (0.0, 0.0, 1.0)]

    if case_id in ("04", "05", "06b"):
        # Slow, smooth controlled camera orbit around the 3D topological structure
        az0 = -45.0 if case_id != "05" else -35.0
        az = math.radians(az0 + 55.0 * frame_frac)
        el = math.radians(22.0)
        dist = 1.38 * diag
        pos = (
            cx + dist * math.cos(el) * math.cos(az),
            cy + dist * math.cos(el) * math.sin(az),
            cz + dist * math.sin(el),
        )
        return [pos, (cx, cy, cz), (0.0, 0.0, 1.0)]

    # Default / 06a (2.5D current sheet oblique view)
    az = math.radians(-50.0 + 20.0 * frame_frac)
    el = math.radians(28.0)
    dist = 1.45 * diag
    pos = (
        cx + dist * math.cos(el) * math.cos(az),
        cy + dist * math.cos(el) * math.sin(az),
        cz + dist * math.sin(el),
    )
    return [pos, (cx, cy, cz), (0.0, 0.0, 1.0)]


def render_frame_from_vti(
    vti_path: Path,
    case_id: str,
    style: str,
    t_val: float,
    frame_frac: float,
    fixed_ranges: Dict[str, Tuple[float, float]],
    window_size: Tuple[int, int] = (1920, 1080),
    diag_text: Optional[str] = None,
) -> np.ndarray:
    """Render a single 3D scientific frame from a .vti snapshot."""
    cfg = STYLE_PRESETS[style]
    grid = pv.read(str(vti_path))
    bounds = grid.bounds
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    cx, cy, cz = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
    lx, ly, lz = xmax - xmin, ymax - ymin, zmax - zmin

    pl = _setup_plotter(style, window_size)

    # 1. Clean thin bounding box
    pl.add_mesh(
        grid.outline(),
        color=cfg["box_color"],
        opacity=cfg["box_opacity"],
        line_width=cfg["box_width"],
    )

    sbar_args = dict(
        color=cfg["text_color"],
        vertical=True,
        title_font_size=18,
        label_font_size=15,
        n_labels=5,
        fmt="%.2g",
        width=0.055,
        height=0.34,
        position_x=0.90,
        position_y=0.08,
    )

    # 2. Case-specific physical structures
    if case_id == "02":
        w_min, w_max = fixed_ranges["omega_mag"]
        u_min, u_max = fixed_ranges["u_mag"]

        # Outer semi-transparent & inner denser vorticity isosurfaces
        iso_outer = grid.contour([0.22 * w_max], scalars="omega_mag")
        iso_inner = grid.contour([0.52 * w_max], scalars="omega_mag")

        # Physically advected passive scalar phi distinguishes trailing (+1) vs leading (-1) ring
        has_phi = "phi" in grid.point_data
        if iso_outer.n_points > 0:
            if style == "cinematic" and has_phi:
                pl.add_mesh(
                    iso_outer,
                    scalars="phi",
                    cmap="coolwarm",
                    clim=(-0.85, 0.85),
                    opacity=0.38,
                    smooth_shading=True,
                    ambient=cfg["ambient"],
                    diffuse=cfg["diffuse"],
                    specular=cfg["specular"],
                    show_scalar_bar=False,
                )
            else:
                pl.add_mesh(
                    iso_outer,
                    scalars="omega_mag",
                    cmap="turbo",
                    clim=(0.0, w_max),
                    opacity=0.40,
                    smooth_shading=True,
                    ambient=cfg["ambient"],
                    diffuse=cfg["diffuse"],
                    specular=cfg["specular"],
                    show_scalar_bar=cfg["show_scalar_bar"],
                    scalar_bar_args={**sbar_args, "title": "|ω|"},
                )

        if iso_inner.n_points > 0:
            pl.add_mesh(
                iso_inner,
                scalars="phi" if (style == "cinematic" and has_phi) else "omega_mag",
                cmap="coolwarm" if (style == "cinematic" and has_phi) else "turbo",
                clim=(-0.85, 0.85) if (style == "cinematic" and has_phi) else (0.0, w_max),
                opacity=0.82,
                smooth_shading=True,
                ambient=cfg["ambient"],
                diffuse=cfg["diffuse"],
                specular=cfg["specular"],
                show_scalar_bar=False,
            )

        # Fine, smooth velocity streamlines seeded on the central symmetry plane z = cz
        if "u" in grid.point_data:
            seeds = pv.Plane(
                center=(cx, cy, cz),
                direction=(0, 0, 1),
                i_size=0.88 * lx,
                j_size=0.72 * ly,
                i_resolution=14,
                j_resolution=10,
            )
            try:
                sl = grid.streamlines_from_source(
                    seeds,
                    vectors="u",
                    integration_direction="both",
                    max_length=1.15 * lx,
                    initial_step_length=0.05,
                    max_step_length=0.15,
                )
                if sl.n_points > 0:
                    pl.add_mesh(
                        sl,
                        scalars="u_mag",
                        cmap="coolwarm",
                        clim=(u_min, u_max),
                        line_width=1.6,
                        opacity=0.76,
                        show_scalar_bar=cfg["show_scalar_bar"],
                        scalar_bar_args={
                            **sbar_args,
                            "title": "|u|",
                            "position_x": 0.03,
                            "position_y": 0.56,
                        },
                    )
            except Exception:
                pass

            # Sparse scientifically meaningful velocity glyphs inside central jet
            sub = grid.extract_subset(
                (0, grid.dimensions[0] - 1, 0, grid.dimensions[1] - 1, 0, grid.dimensions[2] - 1),
                rate=(5, 5, 5),
            )
            jet = sub.threshold(0.55 * u_max, scalars="u_mag")
            if jet.n_points > 0:
                if jet.n_points > 75:
                    idx = np.linspace(0, jet.n_points - 1, 75, dtype=int)
                    jet = jet.extract_points(idx)
                glyphs = jet.glyph(orient="u", scale="u_mag", factor=0.11 * (ly / max(u_max, 1e-6)))
                if glyphs.n_points > 0:
                    pl.add_mesh(
                        glyphs,
                        scalars="u_mag",
                        cmap="coolwarm",
                        clim=(u_min, u_max),
                        opacity=0.78,
                        smooth_shading=True,
                        show_scalar_bar=False,
                    )

    elif case_id in ("04", "05"):
        w_min, w_max = fixed_ranges["omega_mag"]
        h_lim = fixed_ranges.get("helicity", (-1.0, 1.0))

        iso_outer = grid.contour([0.20 * w_max], scalars="omega_mag")
        iso_inner = grid.contour([0.50 * w_max], scalars="omega_mag")

        has_hel = "helicity" in grid.point_data
        col_field = "helicity" if (case_id == "04" and has_hel) else "omega_mag"
        col_cmap = "coolwarm" if col_field == "helicity" else "turbo"
        col_clim = h_lim if col_field == "helicity" else (0.0, w_max)
        col_title = "u·ω" if col_field == "helicity" else "|ω|"

        if iso_outer.n_points > 0:
            pl.add_mesh(
                iso_outer,
                scalars=col_field,
                cmap=col_cmap,
                clim=col_clim,
                opacity=0.38,
                smooth_shading=True,
                ambient=cfg["ambient"],
                diffuse=cfg["diffuse"],
                specular=cfg["specular"],
                show_scalar_bar=cfg["show_scalar_bar"],
                scalar_bar_args={**sbar_args, "title": col_title},
            )
        if iso_inner.n_points > 0:
            pl.add_mesh(
                iso_inner,
                scalars=col_field,
                cmap=col_cmap,
                clim=col_clim,
                opacity=0.85,
                smooth_shading=True,
                ambient=cfg["ambient"],
                diffuse=cfg["diffuse"],
                specular=cfg["specular"],
                show_scalar_bar=False,
            )

        # Vortex lines integrating the physical vorticity field omega
        if "omega" in grid.point_data:
            core_pts = grid.threshold(0.55 * w_max, scalars="omega_mag")
            if core_pts.n_points > 0:
                n_seeds = min(48, core_pts.n_points)
                rng = np.random.default_rng(42)  # Reproducible seed selection
                sel = rng.choice(core_pts.n_points, size=n_seeds, replace=False)
                seed_poly = pv.PolyData(core_pts.points[sel])
                try:
                    vlines = grid.streamlines_from_source(
                        seed_poly,
                        vectors="omega",
                        integration_direction="both",
                        max_length=1.4 * lx,
                        initial_step_length=0.04,
                    )
                    if vlines.n_points > 0:
                        pl.add_mesh(
                            vlines,
                            scalars="omega_mag",
                            cmap="plasma" if style == "cinematic" else "turbo",
                            clim=(0.0, w_max),
                            line_width=1.6,
                            opacity=0.85,
                            show_scalar_bar=False,
                        )
                except Exception:
                    pass

        # Surrounding fluid velocity streamlines
        if "u" in grid.point_data:
            seeds_u = pv.Sphere(radius=0.36 * lx, center=(cx, cy, cz), theta_resolution=10, phi_resolution=8)
            try:
                ulines = grid.streamlines_from_source(
                    seeds_u,
                    vectors="u",
                    integration_direction="both",
                    max_length=1.0 * lx,
                    initial_step_length=0.06,
                )
                if ulines.n_points > 0:
                    pl.add_mesh(
                        ulines,
                        scalars="u_mag",
                        cmap="coolwarm",
                        clim=fixed_ranges["u_mag"],
                        line_width=1.1,
                        opacity=0.42,
                        show_scalar_bar=False,
                    )
            except Exception:
                pass

    elif case_id in ("06a", "06b"):
        b_min, b_max = fixed_ranges["B_mag"]
        j_min, j_max = fixed_ranges["J_mag"]
        u_min, u_max = fixed_ranges["u_mag"]

        # Translucent magnetic flux tubes (|B|)
        iso_B = grid.contour([0.38 * b_max], scalars="B_mag")
        if iso_B.n_points > 0:
            pl.add_mesh(
                iso_B,
                scalars="B_mag",
                cmap="winter" if style == "cinematic" else "viridis",
                clim=(0.0, b_max),
                opacity=0.28,
                smooth_shading=True,
                show_scalar_bar=cfg["show_scalar_bar"],
                scalar_bar_args={**sbar_args, "title": "|B|", "position_x": 0.03, "position_y": 0.56},
            )

        # Bright orange/yellow current-density sheets (|J| = |curl B|)
        iso_J = grid.contour([0.48 * j_max], scalars="J_mag")
        if iso_J.n_points > 0:
            pl.add_mesh(
                iso_J,
                scalars="J_mag",
                cmap="hot",
                clim=(0.2 * j_max, j_max),
                opacity=0.82,
                smooth_shading=True,
                show_scalar_bar=cfg["show_scalar_bar"],
                scalar_bar_args={**sbar_args, "title": "|J|"},
            )

        # Magnetic field lines (integrating B)
        if "B" in grid.point_data:
            b_pts = grid.threshold(0.42 * b_max, scalars="B_mag")
            if b_pts.n_points > 0:
                rng = np.random.default_rng(7)
                sel = rng.choice(b_pts.n_points, size=min(64, b_pts.n_points), replace=False)
                try:
                    blines = grid.streamlines_from_source(
                        pv.PolyData(b_pts.points[sel]),
                        vectors="B",
                        integration_direction="both",
                        max_length=1.6 * lx,
                        initial_step_length=0.04,
                    )
                    if blines.n_points > 0:
                        pl.add_mesh(
                            blines,
                            scalars="B_mag",
                            cmap="cool" if style == "cinematic" else "turbo",
                            clim=(0.0, b_max),
                            line_width=1.6,
                            opacity=0.85,
                            show_scalar_bar=False,
                        )
                except Exception:
                    pass

        # Reconnection outflow velocity streamlines
        if "u" in grid.point_data and u_max > 1e-4:
            u_pts = grid.threshold(0.35 * u_max, scalars="u_mag")
            if u_pts.n_points > 0:
                rng = np.random.default_rng(11)
                sel = rng.choice(u_pts.n_points, size=min(36, u_pts.n_points), replace=False)
                try:
                    ulines = grid.streamlines_from_source(
                        pv.PolyData(u_pts.points[sel]),
                        vectors="u",
                        integration_direction="both",
                        max_length=0.9 * lx,
                        initial_step_length=0.05,
                    )
                    if ulines.n_points > 0:
                        pl.add_mesh(
                            ulines,
                            color="#E2E8F0",
                            line_width=1.1,
                            opacity=0.45,
                            show_scalar_bar=False,
                        )
                except Exception:
                    pass

    # 3. Axes triad & clean timestamp
    if cfg["show_axes"]:
        pl.add_axes(line_width=3, color=cfg["text_color"])

    label = f"t = {t_val:6.2f}"
    if style == "scientific" and diag_text:
        label = f"{label}   |   {diag_text}"
    pl.add_text(
        label,
        position="upper_left",
        font_size=13 if style == "scientific" else 11,
        color=cfg["text_color"],
        font="courier",
    )

    pl.camera_position = _compute_camera(bounds, case_id, frame_frac)
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def render_series_to_video(
    vti_dir: Path,
    out_mp4: Path,
    case_id: str,
    style: str = "scientific",
    fps: int = 30,
    window_size: Tuple[int, int] = (1920, 1080),
    thumb_4k_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Render all .vti snapshots in `vti_dir` into an H.264 MP4 + optional 4K still."""
    manifest_path = vti_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["frames"]
    fixed_ranges = {k: tuple(v) for k, v in manifest["fixed_ranges"].items()}

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=16,
        ffmpeg_params=["-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )

    n = len(entries)
    for i, entry in enumerate(entries):
        vti_path = vti_dir / entry["file"]
        frac = i / max(n - 1, 1)
        img = render_frame_from_vti(
            vti_path=vti_path,
            case_id=case_id,
            style=style,
            t_val=entry["t"],
            frame_frac=frac,
            fixed_ranges=fixed_ranges,
            window_size=window_size,
            diag_text=entry.get("diag_text"),
        )
        writer.append_data(img)

    writer.close()

    # Optional 4K still thumbnail at peak interaction frame (~60% through simulation)
    if thumb_4k_path is not None and n > 0:
        peak_idx = int(manifest.get("peak_frame_idx", int(0.6 * (n - 1))))
        peak_entry = entries[min(peak_idx, n - 1)]
        img4k = render_frame_from_vti(
            vti_path=vti_dir / peak_entry["file"],
            case_id=case_id,
            style=style,
            t_val=peak_entry["t"],
            frame_frac=peak_idx / max(n - 1, 1),
            fixed_ranges=fixed_ranges,
            window_size=(3840, 2160),
            diag_text=peak_entry.get("diag_text"),
        )
        thumb_4k_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(str(thumb_4k_path), img4k)

    return {"mp4": str(out_mp4), "n_frames": n, "fps": fps, "style": style}
