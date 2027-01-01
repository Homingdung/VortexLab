"""3D fully coupled incompressible resistive MHD pseudo-spectral solver (Alfven units)."""

from __future__ import annotations

from typing import Tuple

from .integrators import if_rk4_step_coupled
from .spectral import SpectralGrid3D


class ResistiveMHD3D:
    """Solves fully coupled incompressible resistive MHD in nondimensional Alfven units:

        du/dt = P(u x omega + j x B) + nu Laplacian(u)
        dB/dt = curl(u x B) + eta Laplacian(B)
        omega = curl(u),  j = curl(B),  div(u) = 0,  div(B) = 0

    where P is the Fourier-space Leray projection eliminating grad(P_modified).
    """

    def __init__(
        self,
        grid: SpectralGrid3D,
        nu: float,
        eta: float,
        cfl: float = 0.4,
    ):
        self.grid = grid
        self.nu = float(nu)
        self.eta = float(eta)
        self.cfl = float(cfl)
        self.lin_u = (self.nu * grid.k2).astype(grid.real_dtype)
        self.lin_B = (self.eta * grid.k2).astype(grid.real_dtype)

    def rhs_nonlinear(self, u_hat, B_hat) -> Tuple:
        """Compute dealiased Leray-projected momentum RHS and induction RHS."""
        g = self.grid
        omega_hat = g.curl_hat(u_hat)
        j_hat = g.curl_hat(B_hat)

        u = g.irfftn_vec(u_hat)
        omega = g.irfftn_vec(omega_hat)
        B = g.irfftn_vec(B_hat)
        j = g.irfftn_vec(j_hat)

        # Momentum nonlinear term: P(u x omega + j x B)
        force = g.cross_real(u, omega) + g.cross_real(j, B)
        force_hat = g.dealias(g.rfftn_vec(force))
        du_hat = g.leray_project_hat(force_hat, zero_mean=True)

        # Induction nonlinear term: curl(u x B)
        uxB = g.cross_real(u, B)
        uxB_hat = g.dealias(g.rfftn_vec(uxB))
        dB_hat = g.curl_hat(uxB_hat)
        return du_hat, dB_hat

    def compute_dt(self, u_hat, B_hat, dt_max: float = 0.05) -> float:
        """MHD adaptive CFL accounting for both bulk advection |u| and Alfven speed |B|."""
        g = self.grid
        xp = g.xp
        u = g.irfftn_vec(u_hat)
        B = g.irfftn_vec(B_hat)
        cx = float(xp.max(xp.abs(u[0]) + xp.abs(B[0])))
        cy = float(xp.max(xp.abs(u[1]) + xp.abs(B[1])))
        cz = float(xp.max(xp.abs(u[2]) + xp.abs(B[2])))
        rate = cx / g.dx + cy / g.dy + cz / g.dz
        return float(min(self.cfl / max(rate, 1e-12), dt_max))

    def step(self, u_hat, B_hat, dt: float) -> Tuple:
        """Advance (u_hat, B_hat) by one IF-RK4 timestep."""
        g = self.grid
        u_next, B_next = if_rk4_step_coupled(
            u_hat,
            B_hat,
            dt,
            self.rhs_nonlinear,
            self.lin_u,
            self.lin_B,
            g.xp,
        )
        # Preserve mean B (zero_mean=False) while cleaning any roundoff divergence
        u_next = g.leray_project_hat(g.dealias(u_next), zero_mean=False)
        B_next = g.leray_project_hat(g.dealias(B_next), zero_mean=False)
        return u_next, B_next
