"""GPU/CPU 3D Fourier pseudo-spectral operators on triply periodic Cartesian domains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False


def get_backend(backend: str = "auto"):
    """Return array module (cupy or numpy)."""
    if backend == "gpu" or (backend == "auto" and HAS_CUPY):
        if not HAS_CUPY:
            raise RuntimeError("CuPy requested but not installed.")
        return cp
    if backend == "cpu" or backend == "auto":
        return np
    raise ValueError(f"Unknown backend: {backend}")


def to_numpy(arr) -> np.ndarray:
    """Convert CuPy or NumPy array cleanly to host NumPy ndarray."""
    if HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)


@dataclass
class SpectralGrid3D:
    """Triply periodic 3D Cartesian domain with rfftn/irfftn spectral operators."""

    shape: Tuple[int, int, int]
    lengths: Tuple[float, float, float]
    backend: str = "auto"
    dtype: str = "float64"

    def __post_init__(self):
        self.xp = get_backend(self.backend)
        self.is_gpu = (self.xp is cp)
        self.nx, self.ny, self.nz = self.shape
        self.lx, self.ly, self.lz = [float(L) for L in self.lengths]
        self.dx = self.lx / self.nx
        self.dy = self.ly / self.ny
        self.dz = self.lz / self.nz
        self.dV = self.dx * self.dy * self.dz
        self.volume = self.lx * self.ly * self.lz

        if self.dtype == "float64":
            self.real_dtype = self.xp.float64
            self.complex_dtype = self.xp.complex128
        elif self.dtype == "float32":
            self.real_dtype = self.xp.float32
            self.complex_dtype = self.xp.complex64
        else:
            raise ValueError(f"Unsupported dtype: {self.dtype}")

        xp = self.xp
        # Physical coordinates (1D vectors; broadcast on demand to save memory)
        self.x1d = xp.linspace(0.0, self.lx, self.nx, endpoint=False, dtype=self.real_dtype)
        self.y1d = xp.linspace(0.0, self.ly, self.ny, endpoint=False, dtype=self.real_dtype)
        self.z1d = xp.linspace(0.0, self.lz, self.nz, endpoint=False, dtype=self.real_dtype)

        # Wavenumbers for rfftn along last axis (z)
        kx1d = (2.0 * np.pi * xp.fft.fftfreq(self.nx, d=self.dx)).astype(self.real_dtype)
        ky1d = (2.0 * np.pi * xp.fft.fftfreq(self.ny, d=self.dy)).astype(self.real_dtype)
        kz1d = (2.0 * np.pi * xp.fft.rfftfreq(self.nz, d=self.dz)).astype(self.real_dtype)

        self.kx1d = kx1d
        self.ky1d = ky1d
        self.kz1d = kz1d

        self.kx = kx1d[:, None, None]
        self.ky = ky1d[None, :, None]
        self.kz = kz1d[None, None, :]

        self.k2 = self.kx**2 + self.ky**2 + self.kz**2
        self.inv_k2 = xp.where(self.k2 > 0, 1.0 / xp.where(self.k2 > 0, self.k2, 1.0), 0.0).astype(self.real_dtype)
        self.rfft_shape = (self.nx, self.ny, self.nz // 2 + 1)

        # Consistent 2/3-rule dealiasing mask (exact cubic cutoff per axis)
        kx_cut = (2.0 / 3.0) * (np.pi / self.dx)
        ky_cut = (2.0 / 3.0) * (np.pi / self.dy)
        kz_cut = (2.0 / 3.0) * (np.pi / self.dz)
        mx = xp.abs(self.kx) <= kx_cut
        my = xp.abs(self.ky) <= ky_cut
        mz = xp.abs(self.kz) <= kz_cut
        self.dealias_mask = (mx & my & mz)

        # Maximum resolved wavenumber (after 2/3 dealiasing)
        self.k_max = float(min(kx_cut, ky_cut, kz_cut))

    # --- FFT wrappers ---
    def rfftn(self, f):
        return self.xp.fft.rfftn(f, axes=(0, 1, 2)).astype(self.complex_dtype, copy=False)

    def irfftn(self, f_hat):
        return self.xp.fft.irfftn(f_hat, s=self.shape, axes=(0, 1, 2)).astype(self.real_dtype, copy=False)

    def rfftn_vec(self, v):
        """Transform a (3, Nx, Ny, Nz) real vector field to (3, Nx, Ny, Nz//2+1)."""
        return self.xp.fft.rfftn(v, axes=(1, 2, 3)).astype(self.complex_dtype, copy=False)

    def irfftn_vec(self, v_hat):
        """Inverse transform a (3, Nx, Ny, Nz//2+1) complex vector field to real."""
        return self.xp.fft.irfftn(v_hat, s=self.shape, axes=(1, 2, 3)).astype(self.real_dtype, copy=False)

    def dealias(self, f_hat):
        return f_hat * self.dealias_mask

    # --- Differential operators in Fourier space ---
    def curl_hat(self, v_hat):
        """Spectral curl: i k x v_hat for v_hat of shape (3, Nx, Ny, Nz//2+1)."""
        xp = self.xp
        out = xp.empty_like(v_hat)
        out[0] = 1j * (self.ky * v_hat[2] - self.kz * v_hat[1])
        out[1] = 1j * (self.kz * v_hat[0] - self.kx * v_hat[2])
        out[2] = 1j * (self.kx * v_hat[1] - self.ky * v_hat[0])
        return out

    def div_hat(self, v_hat):
        """Spectral divergence: i k . v_hat."""
        return 1j * (self.kx * v_hat[0] + self.ky * v_hat[1] + self.kz * v_hat[2])

    def grad_hat(self, s_hat):
        """Spectral gradient: i k s_hat."""
        xp = self.xp
        out = xp.empty((3,) + self.rfft_shape, dtype=self.complex_dtype)
        out[0] = 1j * self.kx * s_hat
        out[1] = 1j * self.ky * s_hat
        out[2] = 1j * self.kz * s_hat
        return out

    def biot_savart_hat(self, omega_hat):
        """Recover divergence-free velocity u_hat = i k x omega_hat / |k|^2, zero mode = 0."""
        u_hat = self.curl_hat(omega_hat) * self.inv_k2
        u_hat[:, 0, 0, 0] = 0.0
        return u_hat

    def vector_potential_coulomb_hat(self, B_hat):
        """Recover Coulomb-gauge vector potential A_hat = i k x B_hat / |k|^2 (zero mean)."""
        A_hat = self.curl_hat(B_hat) * self.inv_k2
        A_hat[:, 0, 0, 0] = 0.0
        return A_hat

    def leray_project_hat(self, v_hat, zero_mean: bool = False):
        """Project vector field onto divergence-free subspace: v_hat - k (k . v_hat) / |k|^2."""
        k_dot_v = self.kx * v_hat[0] + self.ky * v_hat[1] + self.kz * v_hat[2]
        factor = k_dot_v * self.inv_k2
        out = self.xp.empty_like(v_hat)
        out[0] = v_hat[0] - self.kx * factor
        out[1] = v_hat[1] - self.ky * factor
        out[2] = v_hat[2] - self.kz * factor
        if zero_mean:
            out[:, 0, 0, 0] = 0.0
        return out

    def cross_real(self, a, b):
        """Pointwise 3D cross product of (3, Nx, Ny, Nz) arrays."""
        xp = self.xp
        out = xp.empty_like(a)
        out[0] = a[1] * b[2] - a[2] * b[1]
        out[1] = a[2] * b[0] - a[0] * b[2]
        out[2] = a[0] * b[1] - a[1] * b[0]
        return out

    def memory_estimate_gb(self, n_fields: int = 12) -> float:
        """Rough GPU memory estimate in GiB for n_fields real 3D arrays."""
        bpe = 8 if self.dtype == "float64" else 4
        return (n_fields * self.nx * self.ny * self.nz * bpe) / (1024**3)
