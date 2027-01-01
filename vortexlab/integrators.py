"""Time integrators (Integrating-Factor RK4 and Classical RK4) for pseudo-spectral PDEs."""

from __future__ import annotations

from typing import Callable, Tuple


def if_rk4_step(
    y_hat,
    dt: float,
    rhs_nl: Callable,
    linear_rate,
    xp,
):
    """Fourth-order Integrating-Factor Runge-Kutta (IF-RK4) step.

    Solves: dy_hat/dt = N(y_hat) - L * y_hat
    where L = linear_rate >= 0 (e.g. nu * |k|^2) is diagonal in Fourier space.

    Exact for linear viscous/resistive decay; 4th-order accurate for nonlinear terms.
    """
    e_half = xp.exp(-0.5 * dt * linear_rate)
    e_full = e_half * e_half

    k1 = rhs_nl(y_hat)
    y2 = e_half * (y_hat + 0.5 * dt * k1)

    k2 = rhs_nl(y2)
    y3 = e_half * y_hat + 0.5 * dt * k2

    k3 = rhs_nl(y3)
    y4 = e_full * y_hat + dt * e_half * k3

    k4 = rhs_nl(y4)

    return e_full * y_hat + (dt / 6.0) * (
        e_full * k1 + 2.0 * e_half * (k2 + k3) + k4
    )


def if_rk4_step_coupled(
    y1_hat,
    y2_hat,
    dt: float,
    rhs_nl: Callable,
    lin1,
    lin2,
    xp,
) -> Tuple:
    """Coupled IF-RK4 step for 2-field systems (e.g. MHD (u_hat, B_hat) or NS + passive scalar)."""
    e1_h = xp.exp(-0.5 * dt * lin1)
    e1_f = e1_h * e1_h
    e2_h = xp.exp(-0.5 * dt * lin2)
    e2_f = e2_h * e2_h

    k1_1, k1_2 = rhs_nl(y1_hat, y2_hat)
    s2_1 = e1_h * (y1_hat + 0.5 * dt * k1_1)
    s2_2 = e2_h * (y2_hat + 0.5 * dt * k1_2)

    k2_1, k2_2 = rhs_nl(s2_1, s2_2)
    s3_1 = e1_h * y1_hat + 0.5 * dt * k2_1
    s3_2 = e2_h * y2_hat + 0.5 * dt * k2_2

    k3_1, k3_2 = rhs_nl(s3_1, s3_2)
    s4_1 = e1_f * y1_hat + dt * e1_h * k3_1
    s4_2 = e2_f * y2_hat + dt * e2_h * k3_2

    k4_1, k4_2 = rhs_nl(s4_1, s4_2)

    out1 = e1_f * y1_hat + (dt / 6.0) * (e1_f * k1_1 + 2.0 * e1_h * (k2_1 + k3_1) + k4_1)
    out2 = e2_f * y2_hat + (dt / 6.0) * (e2_f * k1_2 + 2.0 * e2_h * (k2_2 + k3_2) + k4_2)
    return out1, out2


def classical_rk4_step(y_hat, dt: float, rhs: Callable):
    """Classical explicit RK4 step (used for validation & convergence comparisons)."""
    k1 = rhs(y_hat)
    k2 = rhs(y_hat + 0.5 * dt * k1)
    k3 = rhs(y_hat + 0.5 * dt * k2)
    k4 = rhs(y_hat + dt * k3)
    return y_hat + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
