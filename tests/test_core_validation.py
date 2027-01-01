"""Phase 2 automated numerical validation suite for VortexLab."""

from __future__ import annotations

import numpy as np
import pytest

from vortexlab.diagnostics import gauss_linking_integral, mhd_diagnostics, ns_diagnostics
from vortexlab.initial_conditions import (
    alfven_wave_ic,
    analytical_decaying_mode,
    closed_filament_tube,
    double_harris_sheet_ic,
    hopf_link_curves,
    leapfrogging_vortex_rings_ic,
    taylor_green_vortex,
)
from vortexlab.io import load_checkpoint_h5, save_checkpoint_h5
from vortexlab.mhd import ResistiveMHD3D
from vortexlab.navier_stokes import NavierStokes3D
from vortexlab.spectral import SpectralGrid3D, to_numpy


@pytest.fixture(scope="module")
def grid32():
    return SpectralGrid3D((32, 32, 32), (2 * np.pi, 2 * np.pi, 2 * np.pi), backend="auto", dtype="float64")


@pytest.fixture(scope="module")
def grid64():
    return SpectralGrid3D((64, 64, 64), (2 * np.pi, 2 * np.pi, 2 * np.pi), backend="auto", dtype="float64")


def test_fourier_differentiation_and_vector_identities(grid32):
    """Verify spectral grad, curl, div, div(curl(v)) == 0, and Leray projection."""
    g = grid32
    xp = g.xp
    x = g.x1d[:, None, None]
    y = g.y1d[None, :, None]
    z = g.z1d[None, None, :]

    # Analytical scalar f = sin(2x) cos(3y) sin(z)
    f = xp.sin(2 * x) * xp.cos(3 * y) * xp.sin(z)
    grad_f = g.irfftn_vec(g.grad_hat(g.rfftn(f)))
    df_dx_exact = 2 * xp.cos(2 * x) * xp.cos(3 * y) * xp.sin(z)
    err = float(xp.max(xp.abs(grad_f[0] - df_dx_exact)))
    assert err < 1e-13, f"Fourier differentiation error too large: {err}"

    # Vector field -> div(curl(v)) == 0
    v = xp.stack([
        xp.sin(x) * xp.cos(2 * y) * xp.sin(z),
        xp.cos(2 * x) * xp.sin(y) * xp.cos(z),
        xp.sin(x + y) * xp.cos(2 * z),
    ], axis=0)
    v_hat = g.rfftn_vec(v)
    curl_v_hat = g.curl_hat(v_hat)
    div_curl = g.irfftn(g.div_hat(curl_v_hat))
    assert float(xp.max(xp.abs(div_curl))) < 1e-13

    # Leray projection enforces div == 0 and is idempotent (relative machine precision)
    p_hat = g.leray_project_hat(v_hat)
    div_p = g.irfftn(g.div_hat(p_hat))
    assert float(xp.max(xp.abs(div_p))) < 1e-13
    p2_hat = g.leray_project_hat(p_hat)
    rel_idem = float(xp.max(xp.abs(p2_hat - p_hat))) / float(xp.max(xp.abs(p_hat)))
    assert rel_idem < 1e-14


def test_biot_savart_reconstruction(grid32):
    """Verify Biot-Savart: curl(u) == omega and div(u) == 0."""
    g = grid32
    xp = g.xp
    omega_hat = taylor_green_vortex(g)
    u_hat = g.biot_savart_hat(omega_hat)
    omega_rec_hat = g.curl_hat(u_hat)
    div_u = g.irfftn(g.div_hat(u_hat))

    err_w = float(xp.max(xp.abs(g.irfftn_vec(omega_rec_hat - omega_hat))))
    assert err_w < 1e-13
    assert float(xp.max(xp.abs(div_u))) < 1e-13


def test_analytical_viscous_decay_if_rk4(grid32):
    """IF-RK4 must match analytical viscous decay exp(-nu * k^2 * t) to machine precision."""
    g = grid32
    xp = g.xp
    nu = 0.05
    omega0_hat, k2 = analytical_decaying_mode(g, mode=(2, 1, 0))
    solver = NavierStokes3D(g, nu=nu, integrator="if_rk4")

    omega_hat = omega0_hat.copy()
    dt = 0.05
    n_steps = 20
    for _ in range(n_steps):
        omega_hat, _ = solver.step(omega_hat, dt)
    T = dt * n_steps

    exact_hat = omega0_hat * np.exp(-nu * k2 * T)
    err = float(xp.max(xp.abs(g.irfftn_vec(omega_hat - exact_hat))))
    assert err < 1e-12, f"Viscous decay error: {err}"


def test_taylor_green_energy_and_helicity_balance(grid64):
    """Validate 3D Taylor-Green energy dissipation dE/dt = -2*nu*Z and div-free preservation."""
    g = grid64
    nu = 0.01
    omega_hat = taylor_green_vortex(g)
    solver = NavierStokes3D(g, nu=nu, integrator="if_rk4")

    dt = 0.01
    d0 = ns_diagnostics(g, omega_hat, nu, 0.0)
    t = 0.0
    diags = [d0]
    for _ in range(25):
        omega_hat, _ = solver.step(omega_hat, dt)
        t += dt
        diags.append(ns_diagnostics(g, omega_hat, nu, t))

    # Check exact energy balance over interval [0.1, 0.2] using trapezoidal rule
    d_a, d_b = diags[10], diags[20]
    dE_num = (d_b["E"] - d_a["E"]) / (d_b["t"] - d_a["t"])
    dE_thy = np.mean([d["dE_dt_theory"] for d in diags[10:21]])
    rel_err = abs(dE_num - dE_thy) / abs(dE_thy)
    assert rel_err < 2e-3, f"Energy dissipation balance rel_err={rel_err:.3e}"
    assert d_b["div_u_l2"] < 1e-13
    assert d_b["div_omega_l2"] < 1e-13


def test_helicity_balance_helical_flow(grid32):
    """Validate dH/dt = -2*nu*int(omega . curl(omega)) on a nonzero-helicity flow (Hopf link)."""
    g = grid32
    nu = 0.02
    c1, c2, lk, dmin = hopf_link_curves(n_pts=256, radius=1.0, center=(np.pi, np.pi, np.pi))
    assert abs(abs(lk) - 1.0) < 1e-3, f"Expected |Lk|=1, got {lk}"
    assert dmin > 0.9

    omega_hat = closed_filament_tube(g, [c1, c2], [1.0, 1.0], core_radius=0.35)
    solver = NavierStokes3D(g, nu=nu, integrator="if_rk4")

    dt = 0.005
    diags = [ns_diagnostics(g, omega_hat, nu, 0.0)]
    t = 0.0
    for _ in range(10):
        omega_hat, _ = solver.step(omega_hat, dt)
        t += dt
        diags.append(ns_diagnostics(g, omega_hat, nu, t))

    assert abs(diags[0]["H"]) > 0.5, "Initial Hopf link must have significant helicity"
    dH_num = (diags[-1]["H"] - diags[0]["H"]) / (diags[-1]["t"] - diags[0]["t"])
    dH_thy = np.mean([0.5 * (diags[i]["dH_dt_theory"] + diags[i + 1]["dH_dt_theory"]) for i in range(10)])
    rel_err = abs(dH_num - dH_thy) / max(abs(dH_thy), 1e-12)
    assert rel_err < 1e-2, f"Helicity balance rel_err={rel_err:.3e}"


def test_mhd_alfven_wave_and_invariants(grid32):
    """Validate 3D resistive MHD against exact analytical Alfven wave + energy/helicity balances."""
    g = grid32
    xp = g.xp
    B0, amp, kz_mode = 1.5, 0.1, 2
    nu = eta = 0.01
    u_hat, B_hat, kz = alfven_wave_ic(g, B0=B0, amp=amp, kz_mode=kz_mode)
    solver = ResistiveMHD3D(g, nu=nu, eta=eta)

    dt = 0.005
    n_steps = 40
    t = 0.0
    for _ in range(n_steps):
        u_hat, B_hat = solver.step(u_hat, B_hat, dt)
        t += dt

    u = g.irfftn_vec(u_hat)
    B = g.irfftn_vec(B_hat)
    z = g.z1d[None, None, :]
    decay = np.exp(-nu * (kz**2) * t)
    u_exact = amp * decay * xp.cos(kz * (z - B0 * t))
    b_exact = -amp * decay * xp.cos(kz * (z - B0 * t))

    err_u = float(xp.max(xp.abs(u[0] - u_exact)))
    err_b = float(xp.max(xp.abs(B[0] - b_exact)))
    assert err_u < 1e-8, f"Alfven wave u error: {err_u}"
    assert err_b < 1e-8, f"Alfven wave B error: {err_b}"

    d = mhd_diagnostics(g, u_hat, B_hat, nu, eta, t)
    assert d["div_u_l2"] < 1e-13
    assert d["div_B_l2"] < 1e-13


def test_mhd_energy_and_magnetic_helicity_balance(grid32):
    """Verify coupled MHD dEtot/dt and dHm/dt on a zero-mean 3D helical magnetic field."""
    g = grid32
    nu = eta = 0.02
    c1, c2, lk, _ = hopf_link_curves(n_pts=256, radius=1.0, center=(np.pi, np.pi, np.pi))
    B_hat = closed_filament_tube(g, [c1, c2], [1.5, 1.5], core_radius=0.38)
    u_hat = g.xp.zeros_like(B_hat)

    solver = ResistiveMHD3D(g, nu=nu, eta=eta)
    dt = 0.005
    diags = [mhd_diagnostics(g, u_hat, B_hat, nu, eta, 0.0)]
    t = 0.0
    for _ in range(10):
        u_hat, B_hat = solver.step(u_hat, B_hat, dt)
        t += dt
        diags.append(mhd_diagnostics(g, u_hat, B_hat, nu, eta, t))

    # Lorentz force j x B must generate kinetic energy from rest!
    assert diags[-1]["Ek"] > 1e-4, "Lorentz force feedback failed to accelerate fluid"
    assert abs(diags[0]["Hm"]) > 0.5

    dE_num = (diags[-1]["Etot"] - diags[0]["Etot"]) / (diags[-1]["t"] - diags[0]["t"])
    dE_thy = np.mean([0.5 * (diags[i]["dEtot_dt_theory"] + diags[i + 1]["dEtot_dt_theory"]) for i in range(10)])
    assert abs(dE_num - dE_thy) / abs(dE_thy) < 2e-2

    dH_num = (diags[-1]["Hm"] - diags[0]["Hm"]) / (diags[-1]["t"] - diags[0]["t"])
    dH_thy = np.mean([0.5 * (diags[i]["dHm_dt_theory"] + diags[i + 1]["dHm_dt_theory"]) for i in range(10)])
    assert abs(dH_num - dH_thy) / abs(dH_thy) < 2e-2


def test_timestep_fourth_order_convergence(grid32):
    """Confirm 4th-order temporal convergence of IF-RK4 on 3D Taylor-Green."""
    g = grid32
    nu = 0.02
    omega0_hat = taylor_green_vortex(g)
    solver = NavierStokes3D(g, nu=nu, integrator="if_rk4")
    T = 0.2

    def run(n_steps):
        w = omega0_hat.copy()
        dt = T / n_steps
        for _ in range(n_steps):
            w, _ = solver.step(w, dt)
        return to_numpy(g.irfftn_vec(w))

    w_ref = run(80)
    err_10 = np.max(np.abs(run(10) - w_ref))
    err_20 = np.max(np.abs(run(20) - w_ref))
    order = np.log2(err_10 / max(err_20, 1e-16))
    assert order > 3.7, f"Expected ~4th order temporal convergence, got {order:.2f}"


def test_checkpoint_restart_consistency(tmp_path, grid32):
    """Verify HDF5 checkpoint + restart produces bit-exact continuation."""
    g = grid32
    nu = 0.01
    omega0_hat, phi0_hat = leapfrogging_vortex_rings_ic(g, R=1.0, a=0.35, Gamma=1.0, separation=1.0)
    solver = NavierStokes3D(g, nu=nu)
    dt = 0.01

    # Continuous 6 steps
    w_cont, p_cont = omega0_hat.copy(), phi0_hat.copy()
    for _ in range(6):
        w_cont, p_cont = solver.step(w_cont, dt, p_cont)

    # Split: 3 steps -> save -> load -> 3 steps
    w_sp, p_sp = omega0_hat.copy(), phi0_hat.copy()
    for _ in range(3):
        w_sp, p_sp = solver.step(w_sp, dt, p_sp)
    ckpt = tmp_path / "ckpt.h5"
    save_checkpoint_h5(ckpt, t=3 * dt, step=3, fields={"omega_hat": w_sp, "phi_hat": p_sp})

    t_l, step_l, fields_l, _ = load_checkpoint_h5(ckpt)
    assert step_l == 3 and abs(t_l - 3 * dt) < 1e-15
    w_res = g.xp.asarray(fields_l["omega_hat"])
    p_res = g.xp.asarray(fields_l["phi_hat"])
    for _ in range(3):
        w_res, p_res = solver.step(w_res, dt, p_res)

    assert float(g.xp.max(g.xp.abs(w_res - w_cont))) == 0.0
    assert float(g.xp.max(g.xp.abs(p_res - p_cont))) == 0.0
