"""Physically authentic initial conditions for VortexLab benchmarks and Experiments 02-06."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np

from .diagnostics import gauss_linking_integral, min_curve_distance
from .spectral import SpectralGrid3D, to_numpy


# ---------------------------------------------------------------------------
# 1. Analytical benchmarks (for Phase 2 automated validation)
# ---------------------------------------------------------------------------


def taylor_green_vortex(grid: SpectralGrid3D, u0: float = 1.0):
    """3D Taylor-Green vortex on [0, 2*pi]^3 (returns omega_hat)."""
    xp = grid.xp
    x = grid.x1d[:, None, None]
    y = grid.y1d[None, :, None]
    z = grid.z1d[None, None, :]

    kx = 2.0 * np.pi / grid.lx
    ky = 2.0 * np.pi / grid.ly
    kz = 2.0 * np.pi / grid.lz

    u = xp.empty((3,) + grid.shape, dtype=grid.real_dtype)
    u[0] = u0 * xp.sin(kx * x) * xp.cos(ky * y) * xp.cos(kz * z)
    u[1] = -u0 * xp.cos(kx * x) * xp.sin(ky * y) * xp.cos(kz * z)
    u[2] = 0.0

    u_hat = grid.leray_project_hat(grid.rfftn_vec(u), zero_mean=True)
    return grid.curl_hat(u_hat)


def analytical_decaying_mode(grid: SpectralGrid3D, mode: Tuple[int, int, int] = (1, 1, 0)):
    """Single divergence-free Fourier vorticity mode for exact viscous decay test."""
    xp = grid.xp
    mx, my, mz = mode
    kx = mx * 2.0 * np.pi / grid.lx
    ky = my * 2.0 * np.pi / grid.ly
    kz = mz * 2.0 * np.pi / grid.lz
    x = grid.x1d[:, None, None]
    y = grid.y1d[None, :, None]
    z = grid.z1d[None, None, :]

    # u = (0, 0, sin(kx*x + ky*y)) is divergence-free when kz=0
    phase = kx * x + ky * y + kz * z
    u = xp.zeros((3,) + grid.shape, dtype=grid.real_dtype)
    u[2] = xp.sin(phase)
    u_hat = grid.leray_project_hat(grid.rfftn_vec(u), zero_mean=True)
    omega_hat = grid.curl_hat(u_hat)
    k2_val = kx**2 + ky**2 + kz**2
    return omega_hat, k2_val


def alfven_wave_ic(grid: SpectralGrid3D, B0: float = 1.0, amp: float = 0.1, kz_mode: int = 1):
    """Exact 3D circularly/linearly polarized Alfven wave propagating along +z.

    Background B = (0, 0, B0), perturbation:
        u_x(z, 0) =  amp * cos(k * z)
        b_x(z, 0) = -amp * cos(k * z)
    Exact solution for nu = eta:
        u_x(z, t) =  amp * exp(-nu * k^2 * t) * cos(k * (z - B0 * t))
        b_x(z, t) = -amp * exp(-nu * k^2 * t) * cos(k * (z - B0 * t))
    """
    xp = grid.xp
    kz = kz_mode * 2.0 * np.pi / grid.lz
    z = grid.z1d[None, None, :]

    u = xp.zeros((3,) + grid.shape, dtype=grid.real_dtype)
    B = xp.zeros((3,) + grid.shape, dtype=grid.real_dtype)
    u[0] = amp * xp.cos(kz * z)
    B[0] = -amp * xp.cos(kz * z)
    B[2] = B0

    u_hat = grid.rfftn_vec(u)
    B_hat = grid.rfftn_vec(B)
    return u_hat, B_hat, kz


# ---------------------------------------------------------------------------
# 2. Experiment 02 — Coaxial Leapfrogging Vortex Rings
# ---------------------------------------------------------------------------


def gaussian_vortex_ring_x(
    grid: SpectralGrid3D,
    x0: float,
    y0: float,
    z0: float,
    R: float,
    a: float,
    Gamma: float,
):
    """Construct a smooth Gaussian vortex ring aligned with the x-axis.

    Uses periodic minimum-image distance and smooth regularization near r = 0
    (w_theta -> 0 exponentially as r -> 0 when R >> a, plus soft denominator sqrt(r^2 + eps^2)).
    Returns (omega_real (3, Nx, Ny, Nz), core_envelope (Nx, Ny, Nz)).
    """
    xp = grid.xp
    dx_raw = grid.x1d[:, None, None] - x0
    dy_raw = grid.y1d[None, :, None] - y0
    dz_raw = grid.z1d[None, None, :] - z0

    # Minimum-image periodic distances
    dx = dx_raw - grid.lx * xp.round(dx_raw / grid.lx)
    dy = dy_raw - grid.ly * xp.round(dy_raw / grid.ly)
    dz = dz_raw - grid.lz * xp.round(dz_raw / grid.lz)

    r2 = dy**2 + dz**2
    r = xp.sqrt(r2)
    r_safe = xp.sqrt(r2 + (1e-6 * a) ** 2)

    # Smooth cutoff near r = 0 so (0, -z/r, y/r) is C^infinity everywhere
    axis_taper = 1.0 - xp.exp(-r2 / (0.15 * a) ** 2)
    env = xp.exp(-((dx**2 + (r - R) ** 2) / (a**2)))
    omega_theta = (Gamma / (np.pi * a**2)) * env * axis_taper

    omega = xp.zeros((3,) + grid.shape, dtype=grid.real_dtype)
    omega[1] = -omega_theta * (dz / r_safe)
    omega[2] = omega_theta * (dy / r_safe)
    return omega, env


def leapfrogging_vortex_rings_ic(
    grid: SpectralGrid3D,
    R: float = 1.0,
    a: float = 0.20,
    Gamma: float = 2.0,
    separation: float = 1.0,
    x_start: Optional[float] = None,
):
    """Two coaxial, co-rotating Gaussian vortex rings along the x-axis + passive tracer phi.

    Trailing ring at x1 = x_start (tracer +1), leading ring at x2 = x_start + separation (tracer -1).
    Returns (omega_hat, phi_hat).
    """
    y0 = 0.5 * grid.ly
    z0 = 0.5 * grid.lz
    x1 = (0.20 * grid.lx) if x_start is None else float(x_start)
    x2 = x1 + float(separation)

    w1, env1 = gaussian_vortex_ring_x(grid, x1, y0, z0, R, a, Gamma)
    w2, env2 = gaussian_vortex_ring_x(grid, x2, y0, z0, R, a, Gamma)

    omega = w1 + w2
    # Physically advected passive scalar: +1 inside trailing ring, -1 inside leading ring
    phi = env1 - env2

    omega_hat = grid.leray_project_hat(grid.dealias(grid.rfftn_vec(omega)), zero_mean=True)
    phi_hat = grid.dealias(grid.rfftn(phi))
    return omega_hat, phi_hat


# ---------------------------------------------------------------------------
# 3. General Closed-Filament Vortex / Magnetic Tube Initializer (Exp 04, 05, 06B)
# ---------------------------------------------------------------------------


def closed_filament_tube(
    grid: SpectralGrid3D,
    curves: List[np.ndarray],
    circulations: List[float],
    core_radius: float,
    chunk_size: int = 32,
):
    """Construct a smooth divergence-free vector field via regularized closed-filament quadrature:

        F(x) = sum_m Gamma_m * oint G_a(x - X_m(s)) X'_m(s) ds

    where G_a(r) = (2*pi*a^2)^(-3/2) * exp(-|r|^2 / (2*a^2)) using periodic minimum-image
    distance, followed by exact Fourier solenoidal (Leray) projection & dealiasing.

    Evaluated in chunks on GPU for high speed and low peak VRAM.
    Each curve in `curves` has shape (M, 3) sampled uniformly on s in [0, 2*pi).
    Returns (F_hat, F_real_projected).
    """
    xp = grid.xp
    a = float(core_radius)
    norm_const = 1.0 / ((2.0 * np.pi * a * a) ** 1.5)
    inv_2a2 = 1.0 / (2.0 * a * a)

    # Pre-allocate real field
    F = xp.zeros((3,) + grid.shape, dtype=grid.real_dtype)

    x = grid.x1d[:, None, None]
    y = grid.y1d[None, :, None]
    z = grid.z1d[None, None, :]

    for curve, Gamma in zip(curves, circulations):
        curve = np.asarray(curve, dtype=np.float64)
        # Midpoint segments & tangent vectors dX = X_{k+1} - X_k (periodic closed loop)
        nxt = np.roll(curve, -1, axis=0)
        mid = 0.5 * (curve + nxt)
        dX = nxt - curve
        M = len(curve)

        # Accumulate in small batches over filament segments to keep GPU memory tiny
        for i0 in range(0, M, chunk_size):
            i1 = min(i0 + chunk_size, M)
            for k in range(i0, i1):
                mx, my, mz = float(mid[k, 0]), float(mid[k, 1]), float(mid[k, 2])
                tx, ty, tz = float(dX[k, 0]), float(dX[k, 1]), float(dX[k, 2])

                dx = x - mx
                dx = dx - grid.lx * xp.round(dx / grid.lx)
                dy = y - my
                dy = dy - grid.ly * xp.round(dy / grid.ly)
                dz = z - mz
                dz = dz - grid.lz * xp.round(dz / grid.lz)

                # Separable 1D Gaussians! O(Nx + Ny + Nz) exp calls instead of Nx*Ny*Nz!
                gx = xp.exp(-(dx * dx) * inv_2a2)
                gy = xp.exp(-(dy * dy) * inv_2a2)
                gz = xp.exp(-(dz * dz) * inv_2a2)
                w = (Gamma * norm_const) * (gx * gy * gz)

                F[0] += w * tx
                F[1] += w * ty
                F[2] += w * tz

    F_hat = grid.leray_project_hat(grid.dealias(grid.rfftn_vec(F)), zero_mean=True)
    return F_hat


def trefoil_curve(n_pts: int = 512, scale: float = 0.55, center: Tuple[float, float, float] = (np.pi, np.pi, np.pi)) -> np.ndarray:
    """Standard (2, 3) trefoil knot centerline centered in the periodic domain."""
    s = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    x = (2.0 + np.cos(3.0 * s)) * np.cos(2.0 * s)
    y = (2.0 + np.cos(3.0 * s)) * np.sin(2.0 * s)
    z = np.sin(3.0 * s)
    pts = np.stack([x, y, z], axis=-1) * scale
    pts += np.asarray(center, dtype=np.float64)[None, :]
    return pts


def hopf_link_curves(
    n_pts: int = 512,
    radius: float = 1.0,
    center: Tuple[float, float, float] = (np.pi, np.pi, np.pi),
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Two linked circular rings with Gauss linking number Lk = +1 (or -1).

    C1(s) = R * (cos(s), sin(s), 0)
    C2(t) = R * (1 + cos(t), 0, sin(t))
    Shifted so the centroid of the pair lies at `center`.
    Returns (c1, c2, linking_number, min_dist).
    """
    s = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    c1 = np.stack([np.cos(s), np.sin(s), np.zeros_like(s)], axis=-1) * radius
    c2 = np.stack([1.0 + np.cos(s), np.zeros_like(s), np.sin(s)], axis=-1) * radius

    # Shift pair centroid (0.5*R, 0, 0) to domain center
    shift = np.asarray(center, dtype=np.float64) - np.array([0.5 * radius, 0.0, 0.0])
    c1 = c1 + shift[None, :]
    c2 = c2 + shift[None, :]

    lk = gauss_linking_integral(c1, c2)
    dmin = min_curve_distance(c1, c2)
    return c1, c2, lk, dmin


# ---------------------------------------------------------------------------
# 4. Experiment 06A & 06B — Resistive MHD Magnetic Reconnection
# ---------------------------------------------------------------------------


def double_harris_sheet_ic(
    grid: SpectralGrid3D,
    B0: float = 1.0,
    sheet_width: float = 0.20,
    psi_pert: float = 0.05,
    guide_field: float = 0.0,
):
    """Periodic Double Harris Current Sheet constructed from flux function psi(x, y).

    Equilibrium:
        Bx(y) = B0 * (tanh((y - y1)/delta) - tanh((y - y2)/delta) - 1)
    with y1 = 0.25*Ly, y2 = 0.75*Ly (smoothly periodic across y = 0 and y = Ly).
    Divergence-free tearing perturbation from psi_1(x, y) = psi_pert * cos(2*pi*x/Lx) * sin(2*pi*y/Ly):
        dBx = d(psi_1)/dy,  dBy = -d(psi_1)/dx.
    Returns (u_hat, B_hat).
    """
    xp = grid.xp
    x = grid.x1d[:, None, None]
    y = grid.y1d[None, :, None]
    z = grid.z1d[None, None, :]

    y1 = 0.25 * grid.ly
    y2 = 0.75 * grid.ly
    delta = float(sheet_width)

    # Periodic double tanh profile
    Bx_eq = B0 * (xp.tanh((y - y1) / delta) - xp.tanh((y - y2) / delta) - 1.0)

    # Construct perturbation cleanly from vector potential A_z = psi_1 so div(B) = 0 identically
    kx = 2.0 * np.pi / grid.lx
    ky = 2.0 * np.pi / grid.ly
    psi1 = psi_pert * xp.cos(kx * x) * xp.sin(ky * y) * xp.ones_like(z)

    A_pert = xp.zeros((3,) + grid.shape, dtype=grid.real_dtype)
    A_pert[2] = psi1
    B_pert_hat = grid.curl_hat(grid.rfftn_vec(A_pert))

    B_eq = xp.zeros((3,) + grid.shape, dtype=grid.real_dtype)
    B_eq[0] = Bx_eq * xp.ones_like(x) * xp.ones_like(z)
    B_eq[2] = guide_field

    B_hat = grid.leray_project_hat(grid.dealias(grid.rfftn_vec(B_eq) + B_pert_hat), zero_mean=False)
    u_hat = xp.zeros_like(B_hat)
    return u_hat, B_hat


def flux_tubes_reconnection_ic(
    grid: SpectralGrid3D,
    radius: float = 1.0,
    core_radius: float = 0.22,
    flux: float = 2.5,
    twist_fraction: float = 0.0,
    stagnation_amp: float = 0.25,
):
    """Experiment 06B: Interacting 3D Hopf-linked magnetic flux rings with Lorentz-driven reconnection.

    Uses the regularized closed-filament representation to construct two linked magnetic flux
    rings (Lk = +1, exact zero-mean periodic div(B) = 0, nonzero magnetic helicity Hm != 0),
    optionally nudged gently by a divergence-free converging stagnation flow to accelerate
    initial contact while preserving full coupled MHD physics.
    Returns (u_hat, B_hat, lk, dmin).
    """
    center = (0.5 * grid.lx, 0.5 * grid.ly, 0.5 * grid.lz)
    c1, c2, lk, dmin = hopf_link_curves(n_pts=512, radius=radius, center=center)
    B_hat = closed_filament_tube(grid, [c1, c2], [flux, flux], core_radius=core_radius)

    xp = grid.xp
    if stagnation_amp > 0.0:
        # Gentle periodic divergence-free Taylor-Green-like converging flow
        x = grid.x1d[:, None, None] - 0.5 * grid.lx
        y = grid.y1d[None, :, None] - 0.5 * grid.ly
        z = grid.z1d[None, None, :] - 0.5 * grid.lz
        kx = 2.0 * np.pi / grid.lx
        ky = 2.0 * np.pi / grid.ly
        kz = 2.0 * np.pi / grid.lz
        u = xp.zeros((3,) + grid.shape, dtype=grid.real_dtype)
        u[0] = -stagnation_amp * xp.sin(kx * x) * xp.cos(ky * y) * xp.cos(kz * z)
        u[1] = 0.5 * stagnation_amp * xp.cos(kx * x) * xp.sin(ky * y) * xp.cos(kz * z)
        u[2] = 0.5 * stagnation_amp * xp.cos(kx * x) * xp.cos(ky * y) * xp.sin(kz * z)
        u_hat = grid.leray_project_hat(grid.dealias(grid.rfftn_vec(u)), zero_mean=True)
    else:
        u_hat = xp.zeros_like(B_hat)

    return u_hat, B_hat, lk, dmin
