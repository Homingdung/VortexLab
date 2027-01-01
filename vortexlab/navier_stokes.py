"""3D incompressible Navier-Stokes pseudo-spectral vorticity solver."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .integrators import classical_rk4_step, if_rk4_step, if_rk4_step_coupled
from .spectral import SpectralGrid3D, to_numpy


class NavierStokes3D:
    """Solves d(omega)/dt = curl(u x omega) + nu Laplacian(omega) on a triply periodic 3D grid.

    Velocity is recovered via Fourier-space Biot-Savart inversion:
        u_hat(k) = i k x omega_hat(k) / |k|^2   (k != 0),   u_hat(0) = 0.
    Optional passive scalar phi (e.g. for physically advected vortex-ring labeling):
        d(phi)/dt = -div(u * phi) + kappa Laplacian(phi).
    """

    def __init__(
        self,
        grid: SpectralGrid3D,
        nu: float,
        cfl: float = 0.5,
        integrator: str = "if_rk4",
        kappa: Optional[float] = None,
    ):
        self.grid = grid
        self.nu = float(nu)
        self.cfl = float(cfl)
        self.integrator = integrator
        self.kappa = float(kappa) if kappa is not None else float(nu)
        self.lin_omega = (self.nu * grid.k2).astype(grid.real_dtype)
        self.lin_phi = (self.kappa * grid.k2).astype(grid.real_dtype)

    def velocity_hat(self, omega_hat):
        return self.grid.biot_savart_hat(omega_hat)

    def rhs_nonlinear(self, omega_hat):
        """Compute dealiased curl(u x omega) in Fourier space."""
        g = self.grid
        u_hat = g.biot_savart_hat(omega_hat)
        u = g.irfftn_vec(u_hat)
        omega = g.irfftn_vec(omega_hat)
        uxw = g.cross_real(u, omega)
        uxw_hat = g.dealias(g.rfftn_vec(uxw))
        return g.curl_hat(uxw_hat)

    def rhs_full(self, omega_hat):
        return self.rhs_nonlinear(omega_hat) - self.lin_omega * omega_hat

    def rhs_nonlinear_with_scalar(self, omega_hat, phi_hat):
        """Coupled nonlinear RHS for vorticity + passive scalar tracer."""
        g = self.grid
        u_hat = g.biot_savart_hat(omega_hat)
        u = g.irfftn_vec(u_hat)
        omega = g.irfftn_vec(omega_hat)
        phi = g.irfftn(phi_hat)

        uxw_hat = g.dealias(g.rfftn_vec(g.cross_real(u, omega)))
        domega_hat = g.curl_hat(uxw_hat)

        # Conservative advection -div(u * phi) = -i k . FFT(u * phi)
        uphi = g.xp.empty_like(u)
        uphi[0] = u[0] * phi
        uphi[1] = u[1] * phi
        uphi[2] = u[2] * phi
        uphi_hat = g.dealias(g.rfftn_vec(uphi))
        dphi_hat = -g.div_hat(uphi_hat)
        return domega_hat, dphi_hat

    def compute_dt(self, omega_hat, dt_max: float = 0.05) -> float:
        """Adaptive CFL timestep (plus viscous check if using explicit classical RK4)."""
        g = self.grid
        xp = g.xp
        u = g.irfftn_vec(g.biot_savart_hat(omega_hat))
        umax_x = float(xp.max(xp.abs(u[0])))
        umax_y = float(xp.max(xp.abs(u[1])))
        umax_z = float(xp.max(xp.abs(u[2])))
        rate = umax_x / g.dx + umax_y / g.dy + umax_z / g.dz
        dt_adv = self.cfl / max(rate, 1e-12)
        dt = min(dt_adv, dt_max)
        if self.integrator == "rk4" and self.nu > 0.0:
            k2_max = float(xp.max(g.k2))
            dt_visc = 1.5 / max(self.nu * k2_max, 1e-12)
            dt = min(dt, dt_visc)
        return float(dt)

    def step(
        self,
        omega_hat,
        dt: float,
        phi_hat=None,
    ) -> Tuple:
        """Advance vorticity (and optional passive scalar) by one timestep dt."""
        g = self.grid
        if phi_hat is None:
            if self.integrator == "if_rk4":
                omega_next = if_rk4_step(omega_hat, dt, self.rhs_nonlinear, self.lin_omega, g.xp)
            elif self.integrator == "rk4":
                omega_next = classical_rk4_step(omega_hat, dt, self.rhs_full)
            else:
                raise ValueError(f"Unknown integrator: {self.integrator}")
            # Enforce exact zero divergence and 2/3 dealiasing guard
            omega_next = g.leray_project_hat(g.dealias(omega_next), zero_mean=True)
            return omega_next, None
        else:
            if self.integrator != "if_rk4":
                raise ValueError("Scalar coupling currently uses if_rk4.")
            omega_next, phi_next = if_rk4_step_coupled(
                omega_hat,
                phi_hat,
                dt,
                self.rhs_nonlinear_with_scalar,
                self.lin_omega,
                self.lin_phi,
                g.xp,
            )
            omega_next = g.leray_project_hat(g.dealias(omega_next), zero_mean=True)
            phi_next = g.dealias(phi_next)
            return omega_next, phi_next
