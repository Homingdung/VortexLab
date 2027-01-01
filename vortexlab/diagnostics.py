"""Physical, topological, and spectral diagnostics for 3D Navier-Stokes and MHD."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .spectral import SpectralGrid3D, to_numpy


def isotropic_spectrum(grid: SpectralGrid3D, vec_hat) -> Tuple[np.ndarray, np.ndarray]:
    """Compute isotropic shell-summed 3D energy spectrum E(k) from Fourier vector field.

    Satisfies sum(E_k) * dk ~= 0.5 * (1/V) * int |v|^2 dx  (or total 0.5 * int |v|^2 dx / V).
    We return shell-integrated spectral energy density E(k) such that sum(E_k) = (1/2) * mean(|v|^2).
    """
    xp = grid.xp
    # Account for rfftn Hermitian symmetry along z: kz=0 and kz=Nyquist have weight 1, interior have weight 2
    w = xp.full(grid.rfft_shape, 2.0, dtype=grid.real_dtype)
    w[:, :, 0] = 1.0
    if grid.nz % 2 == 0:
        w[:, :, -1] = 1.0

    norm_factor = 0.5 / ((grid.nx * grid.ny * grid.nz) ** 2)
    e_mode = norm_factor * w * (
        xp.abs(vec_hat[0]) ** 2 + xp.abs(vec_hat[1]) ** 2 + xp.abs(vec_hat[2]) ** 2
    )
    k_mag = xp.sqrt(grid.k2)
    dk = float(2.0 * np.pi / max(grid.lx, grid.ly, grid.lz))
    shell_idx = xp.floor(k_mag / dk + 0.5).astype(xp.int32)
    n_shells = int(xp.max(shell_idx)) + 1

    e_shells = xp.bincount(shell_idx.ravel(), weights=e_mode.ravel(), minlength=n_shells)
    k_vals = np.arange(n_shells, dtype=np.float64) * dk
    return k_vals, to_numpy(e_shells).astype(np.float64)


def ns_diagnostics(grid: SpectralGrid3D, omega_hat, nu: float, t: float) -> Dict[str, float]:
    """Compute exact global invariants and dissipation rates for 3D Navier-Stokes."""
    xp = grid.xp
    u_hat = grid.biot_savart_hat(omega_hat)
    curl_w_hat = grid.curl_hat(omega_hat)

    u = grid.irfftn_vec(u_hat)
    omega = grid.irfftn_vec(omega_hat)
    curl_w = grid.irfftn_vec(curl_w_hat)

    dV = grid.dV
    E = 0.5 * float(xp.sum(u[0]**2 + u[1]**2 + u[2]**2)) * dV
    Z = 0.5 * float(xp.sum(omega[0]**2 + omega[1]**2 + omega[2]**2)) * dV
    H = float(xp.sum(u[0]*omega[0] + u[1]*omega[1] + u[2]*omega[2])) * dV

    # Exact theoretical dissipation rates:
    # dE/dt = -2 * nu * Z
    # dH/dt = -2 * nu * int(omega . curl(omega) dx)
    dE_dt_theory = -2.0 * nu * Z
    dH_dt_theory = -2.0 * nu * float(xp.sum(omega[0]*curl_w[0] + omega[1]*curl_w[1] + omega[2]*curl_w[2])) * dV

    w_mag = xp.sqrt(omega[0]**2 + omega[1]**2 + omega[2]**2)
    u_mag = xp.sqrt(u[0]**2 + u[1]**2 + u[2]**2)
    omega_max = float(xp.max(w_mag))
    u_max = float(xp.max(u_mag))

    div_u = grid.irfftn(grid.div_hat(u_hat))
    div_w = grid.irfftn(grid.div_hat(omega_hat))
    div_u_l2 = float(xp.sqrt(xp.mean(div_u**2)))
    div_w_l2 = float(xp.sqrt(xp.mean(div_w**2)))

    k_vals, E_k = isotropic_spectrum(grid, u_hat)
    valid = (k_vals > 0) & (k_vals <= grid.k_max)
    e_peak = float(np.max(E_k[valid])) if np.any(valid) else 1.0
    e_cut = float(E_k[valid][-1]) if np.any(valid) else 0.0
    spec_cutoff_ratio = e_cut / max(e_peak, 1e-30)

    return {
        "t": float(t),
        "E": E,
        "Z": Z,
        "H": H,
        "dE_dt_theory": dE_dt_theory,
        "dH_dt_theory": dH_dt_theory,
        "omega_max": omega_max,
        "u_max": u_max,
        "div_u_l2": div_u_l2,
        "div_omega_l2": div_w_l2,
        "spec_cutoff_ratio": spec_cutoff_ratio,
    }


def mhd_diagnostics(
    grid: SpectralGrid3D, u_hat, B_hat, nu: float, eta: float, t: float
) -> Dict[str, float]:
    """Compute exact global invariants, helicities, and balances for 3D resistive MHD."""
    xp = grid.xp
    omega_hat = grid.curl_hat(u_hat)
    j_hat = grid.curl_hat(B_hat)
    A_hat = grid.vector_potential_coulomb_hat(B_hat)

    u = grid.irfftn_vec(u_hat)
    B = grid.irfftn_vec(B_hat)
    omega = grid.irfftn_vec(omega_hat)
    j = grid.irfftn_vec(j_hat)
    A = grid.irfftn_vec(A_hat)

    dV = grid.dV
    Ek = 0.5 * float(xp.sum(u[0]**2 + u[1]**2 + u[2]**2)) * dV
    Em = 0.5 * float(xp.sum(B[0]**2 + B[1]**2 + B[2]**2)) * dV
    Etot = Ek + Em

    # Note: Magnetic helicity Hm = int A.B dx is strictly gauge-invariant when mean(B) = 0
    B_mean = [float(xp.mean(B[i])) for i in range(3)]
    B_mean_norm = float(np.linalg.norm(B_mean))
    Hm = float(xp.sum(A[0]*B[0] + A[1]*B[1] + A[2]*B[2])) * dV
    Hc = float(xp.sum(u[0]*B[0] + u[1]*B[1] + u[2]*B[2])) * dV

    eps_k = nu * float(xp.sum(omega[0]**2 + omega[1]**2 + omega[2]**2)) * dV
    eps_m = eta * float(xp.sum(j[0]**2 + j[1]**2 + j[2]**2)) * dV
    dEtot_dt_theory = -(eps_k + eps_m)
    dHm_dt_theory = -2.0 * eta * float(xp.sum(j[0]*B[0] + j[1]*B[1] + j[2]*B[2])) * dV

    j_mag = xp.sqrt(j[0]**2 + j[1]**2 + j[2]**2)
    B_mag = xp.sqrt(B[0]**2 + B[1]**2 + B[2]**2)
    Jmax = float(xp.max(j_mag))
    Bmax = float(xp.max(B_mag))

    div_u = grid.irfftn(grid.div_hat(u_hat))
    div_B = grid.irfftn(grid.div_hat(B_hat))
    div_u_l2 = float(xp.sqrt(xp.mean(div_u**2)))
    div_B_l2 = float(xp.sqrt(xp.mean(div_B**2)))

    k_vals, Em_k = isotropic_spectrum(grid, B_hat)
    valid = (k_vals > 0) & (k_vals <= grid.k_max)
    e_peak = float(np.max(Em_k[valid])) if np.any(valid) else 1.0
    e_cut = float(Em_k[valid][-1]) if np.any(valid) else 0.0
    spec_cutoff_ratio = e_cut / max(e_peak, 1e-30)

    return {
        "t": float(t),
        "Ek": Ek,
        "Em": Em,
        "Etot": Etot,
        "Hm": Hm,
        "Hc": Hc,
        "B_mean_norm": B_mean_norm,
        "eps_k": eps_k,
        "eps_m": eps_m,
        "dEtot_dt_theory": dEtot_dt_theory,
        "dHm_dt_theory": dHm_dt_theory,
        "Jmax": Jmax,
        "Bmax": Bmax,
        "div_u_l2": div_u_l2,
        "div_B_l2": div_B_l2,
        "spec_cutoff_ratio": spec_cutoff_ratio,
    }


def gauss_linking_integral(c1: np.ndarray, c2: np.ndarray) -> float:
    """Compute Gauss linking number Lk(C1, C2) for two closed discrete curves (N1, 3), (N2, 3)."""
    dr1 = np.roll(c1, -1, axis=0) - c1
    dr2 = np.roll(c2, -1, axis=0) - c2
    r1 = 0.5 * (c1 + np.roll(c1, -1, axis=0))
    r2 = 0.5 * (c2 + np.roll(c2, -1, axis=0))

    # Vectorized O(N1*N2) evaluation
    diff = r1[:, None, :] - r2[None, :, :]  # (N1, N2, 3)
    dist3 = np.linalg.norm(diff, axis=-1) ** 3
    cross = np.cross(dr1[:, None, :], dr2[None, :, :])
    num = np.sum(cross * diff, axis=-1)
    return float(np.sum(num / np.maximum(dist3, 1e-18)) / (4.0 * np.pi))


def min_curve_distance(c1: np.ndarray, c2: np.ndarray) -> float:
    """Minimum Euclidean distance between two discrete 3D curves."""
    diff = c1[:, None, :] - c2[None, :, :]
    return float(np.min(np.linalg.norm(diff, axis=-1)))
