# VortexLab Numerical Validation & Diagnostics Report

## 1. Automated Unit & Invariant Test Suite (`pytest -v`)
- **9 / 9 PASSED** in `1.66 s` on `NVIDIA RTX A5000 (24 GB, CuPy 14.3.0 / float64)`:
  - Fourier spectral differentiation (`max err < 1e-13`), `div(curl(v)) = 0` (`< 1e-13`), Leray projection idempotency (`< 1e-14` relative).
  - Biot–Savart velocity reconstruction (`< 1e-13`).
  - IF-RK4 analytical viscous mode decay (`< 1e-12`) and 4th-order temporal convergence (`order > 3.7`).
  - 3D Taylor–Green energy dissipation balance `dE/dt = -2 nu Z` (`< 2e-3` rel err).
  - 3D Hopf link Gauss linking integral (`|Lk| = 1.0000`) & kinetic helicity balance `dH/dt = -2 nu int(w . curl w)`.
  - 3D Resistive MHD analytical Alfvén wave (`< 1e-8`), Lorentz force feedback, `dEtot/dt` & `dHm/dt` balances, `div(B) < 1e-13`.
  - Bit-exact HDF5 checkpoint & restart (`max_diff == 0.0`).

## 2. Production & Benchmark Experiment Diagnostics

| Run | Grid | Final t | Key Invariant / Peak | Max `div` L2 | Max Cutoff Ratio |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `02_preview` | `128x64x64` | `10.00` | E: 32.07→23.67, Zmax=330.6, ωmax=31.5, H0=-0.00 | `4.0e-17` | `7.5e-04` |
| `02_production` | `256x128x128` | `9.00` | E: 34.78→28.45, Zmax=625.0, ωmax=55.2, H0=0.00 | `4.7e-17` | `3.1e-04` |
| `04_preview` | `128x128x128` | `6.00` | E: 20.16→14.36, Zmax=313.1, ωmax=48.5, H0=-31.33 | `6.2e-17` | `7.4e-05` |
| `05_preview` | `128x128x128` | `5.50` | E: 11.55→7.73, Zmax=218.6, ωmax=41.7, H0=-17.89 | `5.3e-17` | `7.4e-05` |
| `06a_preview` | `128x64x16` | `14.00` | Ek: 0.000→max 0.137, Em: 55.09→48.23, Jmax=4.3 | `3.8e-18` | `7.4e-07` |
| `06b_preview` | `128x128x128` | `5.50` | Ek: 0.930→max 27.822, Em: 68.56→15.61, Jmax=229.3 | `1.4e-16` | `9.3e-03` |

## 3. Grid-Refinement & Resolution Assessment
- **Experiment 02 (Leapfrogging)**: Refining from `128×64×64` (`a=0.22`) to `256×128×128` (`a=0.16, Re_Γ=4000`) dropped the initial spectral cutoff ratio from `1.1e-05` to `2.7e-08` (and stayed `<= 1.9e-04` across 2,664 steps), resolving 2+ complete coaxial pass-through cycles (`dx: +1.14 → -0.58 → +0.23 → -0.06`) prior to viscous merger.
- **Experiments 04 & 05 (`128³` float64)**: Peak stretching and reconnection phases remained well-resolved with `E(k_max)/E_peak <= 7.4e-05` and `||div u||_2 < 1e-16`.
- **Experiment 06B (`128³` float64)**: Divergence remained at machine precision (`<= 1.4e-16`). During the peak current-sheet spike (`t ≈ 0.55`, `Jmax = 229.3`), the spectral cutoff ratio transiently reached `9.3e-03` before relaxing to `2.8e-05` by `t = 5.5`. Production `256³` configs are included in `configs/` for higher-Lundquist-number refinement.
