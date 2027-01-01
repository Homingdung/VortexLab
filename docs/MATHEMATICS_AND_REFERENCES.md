# Mathematical Formulations, Invariants, and Literature References

## 1. Governing PDEs & Exact Continuous Balances

### 1.1 3D Incompressible Navier–Stokes
$$\frac{\partial \boldsymbol{\omega}}{\partial t} = \nabla \times (\mathbf{u} \times \boldsymbol{\omega}) + \nu \Delta \boldsymbol{\omega}, \qquad \hat{\mathbf{u}}(\mathbf{k}) = \frac{i\mathbf{k} \times \hat{\boldsymbol{\omega}}(\mathbf{k})}{|\mathbf{k}|^2}\; (\mathbf{k} \neq \mathbf{0})$$

- **Kinetic Energy**: $E = \frac{1}{2}\int |\mathbf{u}|^2\,dx$, exact dissipation rate $\frac{dE}{dt} = -2\nu Z$, where $Z = \frac{1}{2}\int |\boldsymbol{\omega}|^2\,dx$.
- **Kinetic Helicity**: $H = \int \mathbf{u}\cdot\boldsymbol{\omega}\,dx$, exact viscous balance $\frac{dH}{dt} = -2\nu \int \boldsymbol{\omega}\cdot(\nabla\times\boldsymbol{\omega})\,dx$.

### 1.2 3D Incompressible Resistive MHD (Alfvén Units)
$$\frac{\partial \mathbf{u}}{\partial t} = \mathcal{P}(\mathbf{u}\times\boldsymbol{\omega} + \mathbf{j}\times\mathbf{B}) + \nu \Delta \mathbf{u}, \qquad \frac{\partial \mathbf{B}}{\partial t} = \nabla\times(\mathbf{u}\times\mathbf{B}) + \eta \Delta \mathbf{B}$$

- **Total Energy**: $E_{\text{tot}} = E_k + E_m = \frac{1}{2}\int(|\mathbf{u}|^2 + |\mathbf{B}|^2)\,dx$, exact balance:
  $$\frac{dE_{\text{tot}}}{dt} = -\nu \int |\boldsymbol{\omega}|^2\,dx - \eta \int |\mathbf{j}|^2\,dx$$
- **Magnetic Helicity** (for zero-mean periodic $\mathbf{B}$, Coulomb gauge $\hat{\mathbf{A}}(\mathbf{k}) = i\mathbf{k}\times\hat{\mathbf{B}}(\mathbf{k})/|\mathbf{k}|^2$):
  $$H_m = \int \mathbf{A}\cdot\mathbf{B}\,dx, \qquad \frac{dH_m}{dt} = -2\eta \int \mathbf{j}\cdot\mathbf{B}\,dx$$
  *Gauge remark*: When a uniform mean guide field $\mathbf{B}_0 \neq \mathbf{0}$ is present (e.g. Experiment 06A with $B_{z,0} = 0.2$), $\int \mathbf{A}\cdot\mathbf{B}\,dx$ is no longer strictly gauge-invariant on the periodic torus $\mathbb{T}^3$ without relative helicity; we explicitly monitor $\|\langle\mathbf{B}\rangle\|_2$ and report $H_m$ strictly for zero-mean 3D fields (Experiment 06B).

---

## 2. Published Literature vs. Exploratory Parameter Choices

### Experiment 02 — Coaxial Leapfrogging Vortex Rings
- **Published References**:
  - H. Yamada & T. Matsui (1978), *Preliminary study of mutual slip-through of a pair of vortices*, Phys. Fluids 21, 292–294.
  - T. T. Lim (1997), *A note on the leapfrogging between two coaxial vortex rings at low Reynolds numbers*, Phys. Fluids 9, 239–241.
  - M. Cheng, J. Lou & T. T. Lim (2015), *Leapfrogging of multiple coaxial viscous vortex rings*, Phys. Fluids 27, 083602.
- **Parameter Distinction**:
  - *Published regime*: $Re_\Gamma = \Gamma/\nu \in [10^3, 5\times 10^3]$, slenderness $a/R \approx 0.15\text{–}0.20$, initial axial separation $d/R \approx 0.8\text{–}1.3$.
  - *Exploratory choice in `02_leapfrogging.yaml`*: $R=1.0, a=0.16, \Gamma=4.0, \nu=0.001$ ($Re_\Gamma=4000$), $d=1.15$ on $L=[16,8,8]$ (`256×128×128`), plus a physically advected passive scalar $\phi$ ($\kappa=\nu$) to label the two rings without prescribed trajectories.

### Experiment 04 — Trefoil Vortex Knot
- **Published References**:
  - D. Kleckner & W. T. M. Irvine (2013), *Creation and dynamics of knotted vortices*, Nature Physics 9, 253–258.
  - M. W. Scheeler et al. (2014), *Helicity conservation by flow across scales in reconnecting vortex links and knots*, PNAS 111, 15350–15355.
  - R. M. Kerr (2018), *Trefoil knot timescales for reconnection and helicity*, Fluid Dyn. Res. 50 / J. Fluid Mech. 839, R2.
- **Parameter Distinction**:
  - *Published regime*: Slender $(2,3)$ trefoil centerline with Gaussian/algebraic core, $Re_\Gamma = \Gamma/\nu \sim 10^3\text{–}1.2\times 10^4$.
  - *Exploratory choice in `04_trefoil.yaml`*: Regularized closed-filament quadrature ($512$ segments), `scale=0.58`, $a=0.22$, $\Gamma=3.0$, $\nu=0.002$ ($Re_\Gamma=1500$) on $[0, 2\pi]^3$.

### Experiment 05 — Hopf-Linked Vortex Rings
- **Published References**:
  - S. Kida & M. Takaoka (1987), *Bridging in vortex reconnection*, Phys. Fluids 30, 2911–2924.
  - M. W. Scheeler et al. (2014), PNAS 111, 15350.
  - J. Yao & F. Hussain (2021), *Polarized vortex reconnection*, J. Fluid Mech.
- **Parameter Distinction**:
  - *Published theory*: Thin untwisted linked tubes satisfy $H_{\text{mutual}} = 2\Gamma_1\Gamma_2\,\text{Lk}(C_1, C_2)$.
  - *Exploratory choice in `05_hopf_link.yaml`*: $R=1.05$, $a=0.22$, $\Gamma_1=\Gamma_2=3.0$, $\nu=0.002$, verified numerically with $\text{Lk} = -1.0000$ and $H(0) = -17.885$ vs $-18.000$ theoretical (99.36% match).

### Experiment 06A & 06B — Resistive MHD Magnetic Reconnection
- **Published References**:
  - J. Birn et al. (2001), *Geospace Environmental Modeling (GEM) Magnetic Reconnection Challenge*, JGR 106, 3715–3719.
  - M. G. Linton, R. B. Dahlburg & S. K. Antiochos (2001), *Reconnection of twisted flux tubes as a function of contact angle*, ApJ 553, 905–921.
  - F. Del Sordo, S. Candelaresi & A. Brandenburg (2010), *Magnetic-field decay of three interlocked flux rings with zero linking number*, Phys. Rev. E 81, 036401.
- **Parameter Distinction**:
  - *06A*: Periodic double Harris current sheet constructed from $\psi(x,y)$ with $B_0=1.0$, $\delta=0.24$, $\nu=\eta=0.003$ ($Pm=1$), $B_{z,0}=0.2$.
  - *06B*: Zero-mean 3D Hopf-linked magnetic flux rings (`Lk = -1`, $R=1.05, a=0.24, \Phi=2.8$, $\nu=\eta=0.0025$) gently nudged by a divergence-free stagnation flow (`amp=0.20`), yielding genuine Lorentz-driven outflows, current sheets, $E_m \to E_k$ conversion, and verified $H_m$ balance.
