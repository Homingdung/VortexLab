<div align="center">

# VortexLab

**GPU-Accelerated 3D Fourier Pseudo-Spectral Navier–Stokes & Resistive MHD Simulation Suite**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA / CuPy](https://img.shields.io/badge/GPU-CuPy%20%2F%20cuFFT-76B900?logo=nvidia&logoColor=white)](https://cupy.dev/)
[![Visualization](https://img.shields.io/badge/Render-PyVista%20%2F%20VTK%20%2F%20ParaView-005A9C)](https://pyvista.org/)
[![Tests](https://img.shields.io/badge/Validation-9%2F9%20Passed-2EA043)](docs/VALIDATION_REPORT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*Structure-preserving numerical experiments in three-dimensional vortex dynamics, topological fluid mechanics, and magnetic reconnection.*

</div>

---

## Visual Showcase

All visualizations are rendered directly from genuine 3D PDE solutions in two presets — **Scientific** (classical ParaView slate `#5E6478` with axes, bounding box, and colorbars) and **Cinematic** (dark navy `#0A0F1D`, minimal HUD) — operating on the exact same `.vti` simulation datasets.

| **Exp 02 — Leapfrogging Vortex Rings** (`256×128×128`, 3D NS) | **Exp 04 — Trefoil Vortex Knot** (`128³`, 3D NS) |
| :---: | :---: |
| ![Leapfrogging Vortex Rings](docs/assets/02_leapfrogging_scientific.png) | ![Trefoil Vortex Knot](docs/assets/04_trefoil_cinematic.png) |
| **Exp 05 — Hopf-Linked Vortex Rings** (`128³`, 3D NS) | **Exp 06B — 3D Magnetic Flux Tube Reconnection** (`128³`, 3D MHD) |
| ![Hopf-Linked Vortex Rings](docs/assets/05_hopf_scientific.png) | ![3D Magnetic Reconnection](docs/assets/06b_reconnection_cinematic.png) |

> [!IMPORTANT]
> **Scientific Integrity Guarantee**: Every vortex isosurface, streamline, vortex line, current sheet, and magnetic field line in VortexLab emerges strictly from genuine numerical solutions of the governing 3D PDEs. No prescribed vortex trajectories, geometric morphing, synthetic turbulence, time reversal, or generative AI frames are used.

---

## Governing Equations & Exact Balances

### 1. 3D Incompressible Navier–Stokes (Vorticity Formulation)

On a triply periodic domain $\Omega = [0, L_x) \times [0, L_y) \times [0, L_z)$:

$$\frac{\partial \boldsymbol{\omega}}{\partial t} = \nabla \times (\mathbf{u} \times \boldsymbol{\omega}) + \nu \Delta \boldsymbol{\omega}, \qquad \boldsymbol{\omega} = \nabla \times \mathbf{u}, \qquad \nabla \cdot \mathbf{u} = 0$$

Velocity is recovered spectrally from vorticity via Fourier-space Biot–Savart inversion:

$$\hat{\mathbf{u}}(\mathbf{k}) = \frac{i\,\mathbf{k} \times \hat{\boldsymbol{\omega}}(\mathbf{k})}{|\mathbf{k}|^2} \quad (\mathbf{k} \neq \mathbf{0}), \qquad \hat{\mathbf{u}}(\mathbf{0}) = \mathbf{0}$$

Continuous invariants monitored at every diagnostic output:

$$E = \frac{1}{2}\int_\Omega |\mathbf{u}|^2\,d\mathbf{x}, \quad \frac{dE}{dt} = -2\nu Z, \qquad H = \int_\Omega \mathbf{u}\cdot\boldsymbol{\omega}\,d\mathbf{x}, \quad \frac{dH}{dt} = -2\nu \int_\Omega \boldsymbol{\omega}\cdot(\nabla\times\boldsymbol{\omega})\,d\mathbf{x}$$

where $Z = \frac{1}{2}\int_\Omega |\boldsymbol{\omega}|^2\,d\mathbf{x}$ is the enstrophy. For Experiment 02, an additional conservative passive scalar $\phi$ ($\partial_t \phi + \mathbf{u}\cdot\nabla\phi = \kappa\Delta\phi$) is co-evolved to track individual vortex rings physically without prescribed labels.

### 2. 3D Incompressible Resistive MHD (Alfvén Units)

Fully coupled incompressible resistive MHD with Lorentz force feedback:

$$\frac{\partial \mathbf{u}}{\partial t} = \mathcal{P}\!\left(\mathbf{u} \times \boldsymbol{\omega} + \mathbf{j} \times \mathbf{B}\right) + \nu \Delta \mathbf{u}, \qquad \frac{\partial \mathbf{B}}{\partial t} = \nabla \times (\mathbf{u} \times \mathbf{B}) + \eta \Delta \mathbf{B}$$

with $\boldsymbol{\omega} = \nabla \times \mathbf{u}$, $\mathbf{j} = \nabla \times \mathbf{B}$, $\nabla\cdot\mathbf{u} = \nabla\cdot\mathbf{B} = 0$, and the Fourier-space Leray projection operator:

$$\widehat{\mathcal{P}\mathbf{f}}(\mathbf{k}) = \hat{\mathbf{f}}(\mathbf{k}) - \frac{\mathbf{k}\cdot\hat{\mathbf{f}}(\mathbf{k})}{|\mathbf{k}|^2}\,\mathbf{k} \quad (\mathbf{k} \neq \mathbf{0})$$

Monitored total energy $E_{\text{tot}} = E_k + E_m = \frac{1}{2}\int_\Omega (|\mathbf{u}|^2 + |\mathbf{B}|^2)\,d\mathbf{x}$, cross-helicity $H_c = \int_\Omega \mathbf{u}\cdot\mathbf{B}\,d\mathbf{x}$, and Coulomb-gauge magnetic helicity $H_m = \int_\Omega \mathbf{A}\cdot\mathbf{B}\,d\mathbf{x}$ (with $\hat{\mathbf{A}}(\mathbf{k}) = i\,\mathbf{k}\times\hat{\mathbf{B}}(\mathbf{k})/|\mathbf{k}|^2$ for zero-mean periodic $\mathbf{B}$):

$$\frac{dE_{\text{tot}}}{dt} = -\nu \int_\Omega |\boldsymbol{\omega}|^2\,d\mathbf{x} - \eta \int_\Omega |\mathbf{j}|^2\,d\mathbf{x}, \qquad \frac{dH_m}{dt} = -2\eta \int_\Omega \mathbf{j}\cdot\mathbf{B}\,d\mathbf{x}$$

---

## Numerical Methodology

| Component | Implementation Details |
| :--- | :--- |
| **Spatial Discretization** | 3D Fourier pseudo-spectral method on triply periodic Cartesian grids (`vortexlab/spectral.py`) using real-to-complex FFTs (`rfftn`/`irfftn`) via `CuPy` / `cuFFT` on GPU with automatic `NumPy` CPU fallback. Supports non-cubic domains (e.g. $L = [16, 8, 8]$). |
| **Dealiasing** | Consistent **2/3-rule cubic spectral truncation** ($\lvert k_i \rvert \le \tfrac{2}{3} k_{i,\max}$) applied to all nonlinear quadratic products ($\mathbf{u}\times\boldsymbol{\omega}$, $\mathbf{j}\times\mathbf{B}$, $\mathbf{u}\times\mathbf{B}$, $\mathbf{u}\phi$) to eliminate aliasing instability. |
| **Divergence-Free Enforcement** | Exact spectral Leray projection and spectral curl ($\nabla\cdot(\nabla\times\cdot)\equiv 0$ in Fourier space) preserve $\|\nabla\cdot\mathbf{u}\|_2, \|\nabla\cdot\boldsymbol{\omega}\|_2, \|\nabla\cdot\mathbf{B}\|_2 \sim 10^{-16}$ in `float64`. |
| **Time Integration** | **4th-order Integrating-Factor Runge–Kutta (IF-RK4)** (`vortexlab/integrators.py`), integrating stiff linear diffusion operators $\exp(-\nu|\mathbf{k}|^2\Delta t)$ and $\exp(-\eta|\mathbf{k}|^2\Delta t)$ analytically in Fourier space. Eliminates diffusive CFL stiffness while preserving 4th-order temporal accuracy. |
| **Adaptive Time Stepping** | Dynamic CFL controller: $\Delta t = \text{CFL}\cdot \frac{\min(\Delta x, \Delta y, \Delta z)}{\max_{\mathbf{x}} |\mathbf{u}|}$ for NS, and $\Delta t = \text{CFL}\cdot \frac{\min(\Delta x, \Delta y, \Delta z)}{\max_{\mathbf{x}} (|\mathbf{u}| + |\mathbf{B}|)}$ for MHD (accounting for Alfvén wave propagation). |
| **Initial Conditions** | **Coaxial rings**: Gaussian azimuthal vorticity cores with smooth axis taper ($r \to 0$) and passive scalar tracer.<br>**Knotted / linked tubes**: Regularized closed-filament Gaussian quadrature $\boldsymbol{\omega}(\mathbf{x}) = \Gamma \oint G_a(\mathbf{x}-\mathbf{X}(s))\mathbf{X}'(s)\,ds$ with periodic image summation, spectral solenoidal projection, and numerical Gauss linking integral verification.<br>**Double Harris sheet**: Exact periodic magnetic flux function $\psi(x,y)$ ensuring $\nabla\cdot\mathbf{B}=0$. |
| **I/O & Visualization** | Fully decoupled solver and renderer: bit-exact HDF5 checkpoints (`h5py`), ParaView-compatible binary VTK ImageData (`.vti`), and headless EGL PyVista/VTK rendering with depth peeling, MSAA, translucent nested isosurfaces, instantaneous streamlines/vortex lines/magnetic field lines, and FFmpeg H.264 (`yuv420p`) export. |

---

## Experiments & Quantitative Results

All simulations below were executed in **`float64`** on a single **NVIDIA RTX A5000 (24 GB VRAM)**.

| Case | Experiment | Grid | Steps / Time | Key Physical & Invariant Diagnostics | Max $\|\nabla\cdot\|_2$ | Max Cutoff $E(k_{\max})/E_{\text{peak}}$ |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **02** | **Leapfrogging Vortex Rings** (`production`) | `256×128×128` ($L=[16,8,8]$) | 2,664 steps / 446.6 s | 2+ complete pass-through cycles verified by passive scalar ($\Delta x_{2-1}: +1.14 \to -0.58 \to +0.23 \to -0.06$ before viscous merger); $Re_\Gamma = 4000$, $Z_{\max}=625.0$ | `4.7e-17` | `3.1e-04` |
| **04** | **Trefoil Vortex Knot** (`preview`) | `128³` ($L=[2\pi]^3$) | 1,490 steps / 287.9 s | Self-induced stretching & reconnection surge: $Z: 132.4 \to 313.1$, $\|\omega\|_\infty: 9.8 \to 48.5$, $H: -31.33 \to -23.34$ | `6.2e-17` | `7.4e-05` |
| **05** | **Hopf-Linked Vortex Rings** (`preview`) | `128³` ($L=[2\pi]^3$) | 1,285 steps / 280.3 s | Numerical Gauss $\mathrm{Lk} = -1.0000$; $H(0) = -17.885$ vs. theoretical $2\Gamma_1\Gamma_2\mathrm{Lk} = -18.000$ (**99.36%**); $Z: 94.3 \to 218.6$ | `5.3e-17` | `7.4e-05` |
| **06A** | **Double Harris Sheet** (`preview`, 2.5D MHD) | `128×64×16` | 632 steps / 12.95 s | Tearing instability & magnetic island benchmark: $E_k: 0 \to 0.137$, $E_m: 55.09 \to 48.23$, $J_{\max}=4.3$ | `3.8e-18` | `7.4e-07` |
| **06B** | **3D Flux Tube Reconnection** (`preview`, 3D MHD) | `128³` ($L=[2\pi]^3$) | 4,266 steps / 669.4 s | Lorentz tension-driven outflow burst ($E_k: 0.93 \to 27.82$, **30×**; $E_m: 68.56 \to 15.61$; $J_{\max}: 25.1 \to 229.3$); selective decay ($H_m: -15.44 \to -11.16$) | `1.4e-16` | `9.3e-03`* |

> \* **Resolution transparency for Exp 06B (`128³`)**: During the sharpest current-sheet spike ($t \approx 0.55$, $J_{\max}=229.3$), the high-$k$ spectral cutoff ratio transiently reached `9.3e-03` before relaxing to `2.8e-05` by $t = 5.5$. A `256³` production configuration is provided in `configs/06b_flux_tubes.yaml` for higher-Lundquist-number convergence studies.

<details>
<summary><b>View Diagnostic Plots (Energy, Enstrophy, Helicity & Spectral Convergence)</b></summary>

| Exp 02 Production (`256×128×128`) | Exp 04 Trefoil Knot (`128³`) |
| :---: | :---: |
| ![Exp 02 Diagnostics](docs/assets/02_production_diagnostics.png) | ![Exp 04 Diagnostics](docs/assets/04_preview_diagnostics.png) |
| **Exp 05 Hopf Link (`128³`)** | **Exp 06B 3D MHD Reconnection (`128³`)** |
| ![Exp 05 Diagnostics](docs/assets/05_preview_diagnostics.png) | ![Exp 06B Diagnostics](docs/assets/06b_preview_diagnostics.png) |

</details>

<details>
<summary><b>View Scientific vs. Cinematic Rendering Comparison (Identical PDE Data)</b></summary>

| Scientific Preset (ParaView `#5E6478`) | Cinematic Preset (Dark Navy `#0A0F1D`) |
| :---: | :---: |
| ![02 Scientific](docs/assets/02_leapfrogging_scientific.png) | ![02 Cinematic](docs/assets/02_leapfrogging_cinematic.png) |
| ![06B Scientific](docs/assets/06b_reconnection_scientific.png) | ![06B Cinematic](docs/assets/06b_reconnection_cinematic.png) |

</details>

---

## Automated Numerical Validation

Run `pytest -v` to execute all **9 automated tests** (`tests/test_core_validation.py`, completing in **1.66 s** on RTX A5000):

1. Fourier spectral differentiation (`max err < 1e-13`) and vector identity $\nabla\cdot(\nabla\times\mathbf{v}) = 0$ (`< 1e-13`).
2. Leray projection idempotency $\mathcal{P}^2 = \mathcal{P}$ (`< 1e-14` relative error).
3. Spectral Biot–Savart velocity reconstruction (`< 1e-13`).
4. Analytical viscous decay of 3D Fourier eigenmodes under IF-RK4 (`< 1e-12`).
5. Temporal convergence verification of IF-RK4 (measured order $> 3.7$).
6. 3D Taylor–Green vortex energy dissipation balance $dE/dt = -2\nu Z$.
7. Hopf-link Gauss linking integral ($\lvert\mathrm{Lk}\rvert = 1.0000$) and kinetic helicity viscous balance $dH/dt = -2\nu\int \boldsymbol{\omega}\cdot(\nabla\times\boldsymbol{\omega})\,d\mathbf{x}$.
8. 3D resistive MHD analytical Alfvén wave propagation (`< 1e-8`), Lorentz force feedback, total energy balance, and magnetic helicity balance.
9. Bit-exact HDF5 checkpoint and restart consistency (`max_diff == 0.0`).

---

## Project Structure

```text
VortexLab/
├── configs/
│   ├── 02_leapfrogging.yaml        # Coaxial Gaussian vortex rings + passive tracer
│   ├── 04_trefoil.yaml             # (2,3) Trefoil vortex knot
│   ├── 05_hopf_link.yaml           # Hopf-linked vortex rings (Lk = -1)
│   ├── 06a_harris.yaml             # 2.5D periodic double Harris current sheet
│   └── 06b_flux_tubes.yaml         # 3D Hopf-linked magnetic flux rings
├── vortexlab/
│   ├── spectral.py                 # 3D cuFFT/NumPy grid, 2/3 dealiasing, curl/div/Leray/Biot-Savart
│   ├── integrators.py              # 4th-order Integrating-Factor RK4 & classical RK4
│   ├── navier_stokes.py            # 3D vorticity NS solver + conservative passive scalar
│   ├── mhd.py                      # Fully coupled incompressible resistive MHD solver
│   ├── initial_conditions.py       # Analytical benchmarks, rings, closed-filament quadrature, Harris sheet
│   ├── diagnostics.py              # Energy, enstrophy, helicity, spectra, Gauss linking integral
│   ├── io.py                       # HDF5 checkpoints, ParaView .vti export, CSV diagnostics
│   ├── rendering.py                # Off-screen PyVista/VTK EGL pipeline (scientific & cinematic)
│   ├── run.py                      # Simulation CLI
│   └── render.py                   # Decoupled rendering CLI
├── tests/
│   └── test_core_validation.py     # 9 automated PDE & invariant verification tests
├── scripts/
│   └── generate_diagnostics_and_convergence.py
└── docs/
    ├── MATHEMATICS_AND_REFERENCES.md
    ├── VALIDATION_REPORT.md
    └── assets/                     # 4K stills and diagnostic figures
```

---

## Installation & Reproduction

### 1. Environment Setup (Isolated Python 3.11, No System CUDA Changes)

```bash
git clone https://github.com/Homingdung/VortexLab.git
cd VortexLab

uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install "cupy-cuda12x[ctk]" numpy scipy pyvista vtk h5py pyyaml pytest imageio imageio-ffmpeg matplotlib
```

*(CPU-only environments can omit `cupy-cuda12x[ctk]`; VortexLab falls back to `NumPy` automatically.)*

### 2. Run Automated Validation

```bash
PYTHONPATH=. pytest -v
```

### 3. Run Simulations & Render Videos

```bash
# Run PDE solvers (preview or production)
PYTHONPATH=. python -m vortexlab.run --case 02 --preset production
PYTHONPATH=. python -m vortexlab.run --case 04 --preset preview
PYTHONPATH=. python -m vortexlab.run --case 05 --preset preview
PYTHONPATH=. python -m vortexlab.run --case 06a --preset preview
PYTHONPATH=. python -m vortexlab.run --case 06b --preset preview

# Offline rendering (repeatable without re-running the PDE solver)
PYTHONPATH=. python -m vortexlab.render --case 02 --preset production --style scientific
PYTHONPATH=. python -m vortexlab.render --case 02 --preset production --style cinematic
PYTHONPATH=. python -m vortexlab.render --case 04 --preset preview --style scientific
PYTHONPATH=. python -m vortexlab.render --case 05 --preset preview --style scientific
PYTHONPATH=. python -m vortexlab.render --case 06b --preset preview --style cinematic

# Regenerate diagnostic plots and validation report
PYTHONPATH=. python scripts/generate_diagnostics_and_convergence.py
```

---

## Documentation & References

- [Mathematical Formulations, Invariants & Literature References](docs/MATHEMATICS_AND_REFERENCES.md)
- [Automated Validation & Grid-Refinement Report](docs/VALIDATION_REPORT.md)

Key references guiding the initial conditions and physical regimes include Yamada & Matsui (*Phys. Fluids*, 1978), Lim (*Phys. Fluids*, 1997), Cheng et al. (*Phys. Fluids*, 2015), Kleckner & Irvine (*Nature Physics*, 2013), Scheeler et al. (*PNAS*, 2014), Kerr (*J. Fluid Mech.*, 2018), Kida & Takaoka (*Phys. Fluids*, 1987), Birn et al. (*JGR*, 2001), Linton et al. (*ApJ*, 2001), and Del Sordo et al. (*Phys. Rev. E*, 2010).

---

## License

Released under the [MIT License](LICENSE).
