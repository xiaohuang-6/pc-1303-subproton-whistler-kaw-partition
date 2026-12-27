# PC-1303: Analytical Energy-Partition, Vlasov–Maxwell Dispersion, and Statistical Identifiability Bounds for Subdominant Whistler Turbulence in Subproton Solar-Wind Fluctuations

**Problem:** Physics Commons `PC-1303` (`PC-001303`) — *Existence and energy fraction of subdominant whistler turbulence in subproton solar-wind fluctuations*  
**Claim status:** **`partial result`** (analytical dispersion/polarization/energy-partition theorems, 80-dps certified constants, independent C++17 full magnetized Vlasov–Maxwell dispersion solver, exact reanalysis of the vector-extracted `arXiv:1305.2950v1` Fig. 2 histogram, synthetic forward-modeling mixture and calibration-error Monte Carlo, Tong et al. 2019 coherent-packet bounds, and primary-source audit). **We do not analyze unbinned interval-by-interval spacecraft waveform/particle time series** (ARTEMIS/Cluster/MMS/PSP/Wind) and therefore do not claim to break the residual observational degeneracy between symmetric normalization/sampling scatter and a small ($\lesssim 5\text{–}15\%$) broadband whistler component.

---

## 1. Conventions and Regime

We use Gaussian CGS plasma units (identical expressions hold in SI with $\mu_0 = 4\pi/c^2$ and $k_B = 1$) for a quasi-neutral proton–electron plasma ($n_{0i} = n_{0e} = n_0$, mass ratio $\mu \equiv m_p/m_e = 1836.15267343$):

- Alfvén speed $v_A \equiv B_0/\sqrt{4\pi n_0 m_p}$, ion-acoustic speed $v_s \equiv \sqrt{T_e/m_p}$, species most-probable thermal speed $w_s \equiv \sqrt{2T_s/m_s}$.
- Species plasma beta $\beta_s \equiv 8\pi n_0 T_s / B_0^2$ ($s \in \{i, e\}$), temperature ratio $\tau \equiv T_i/T_e = \beta_i/\beta_e$, and **total compressibility parameter**
  $$\alpha \equiv \frac{\beta_i + \beta_e}{2} = \frac{v_s^2}{v_A^2}\left(1 + \frac{T_i}{T_e}\right), \qquad c_K \equiv \frac{\alpha}{1 + \alpha} \in (0, 1).$$
- Inertial lengths $d_s \equiv c/\omega_{ps}$, ion gyroradius convention matching Chen et al. (2013) (`arXiv:1305.2950v1`, p. 2) and Boldyrev et al. (2015) (`arXiv:1507.00416v1`, Sec. 2): $\rho_i = \sqrt{T_i/m_p}/\Omega_i = \sqrt{\beta_i/2}\,d_i$, so the magnetized Bessel FLR parameter is $b_i = k_\perp^2 \rho_i^2 = \frac{1}{2} K_\perp^2 \beta_i$ (with dimensionless wavenumbers $K_\perp \equiv k_\perp d_i$, $K_z \equiv k_\| d_i$, $K = \sqrt{K_\perp^2 + K_z^2}$, and frequency $W \equiv \omega/\Omega_i$). Note that $x \equiv k_\| d_i / \sqrt{\beta_i} = (K_\perp K_z) / (K_\perp \sqrt{\beta_i}) = \omega_0 / (k_\perp w_i)$ uses $w_i = \sqrt{2T_i/m_p} = \sqrt{\beta_i}\,v_A$.
- Subproton band of `PC-1303`: $5 \le k_\perp \rho_i \le 14$, ambient 1 AU beta span from Chen et al. (2013) (`arXiv:1305.2950v1`, p. 2): $0.29 \le \beta_i \le 3.7$, $0.40 \le \beta_e \le 5.5$, Fig. 1 benchmark $\beta_i = 1.96$ ($k_\perp \rho_i = 7.1$, $\delta B/B_0 = 0.026$).

The Chen et al. (2013) normalized variables (`arXiv:1305.2950v1`, PDF Eqs. (1)–(2)) and perpendicular-field estimator (PDF Eq. (3)) are:
$$\delta\tilde{n} = \sqrt{\alpha(1+\alpha)}\,\frac{\delta n}{n_0}, \qquad \delta\tilde{\mathbf{b}} = \frac{\delta\mathbf{B}}{B_0}, \qquad \widehat{\delta\tilde{b}}_\perp^2 = \delta\tilde{b}^2 - c_K\,\delta\tilde{n}^2.$$
The observed kinetic Alfvén ratio is $R_{\mathrm{obs}} \equiv \delta\tilde{n}^2 / \widehat{\delta\tilde{b}}_\perp^2$.

---

## 2. Theorem 1 — Exact Subproton KAW Energy Partition and Finite-$k_\perp\rho_i$ Deviations

**Statement.** In the collisionless subproton regime $1/\rho_i \ll k_\perp \ll 1/\rho_e$, $k_\perp \gg k_\|$, $m_e/m_p \ll \beta_e, \beta_i \sim \mathcal{O}(1)$ with Boltzmann ions ($\omega \ll k_\perp w_i$), isothermal electrons ($\omega \ll k_\| w_e$), and perpendicular pressure balance $\delta b_\| / B_0 = -\alpha (\delta n / n_0)$:

1. **(Normalization and subtraction identity.)** Linear KAW eigenmodes satisfy $\delta\tilde{n}_K^2 = \delta\tilde{b}_{\perp,K}^2$ identically for all $(k_\perp, k_\|)$, and
   $$c_K = \frac{\delta\tilde{b}_{\|,K}^2}{\delta\tilde{n}_K^2} = \frac{\alpha}{1+\alpha},$$
   so $\delta\tilde{b}_K^2 - c_K \delta\tilde{n}_K^2 = \delta\tilde{b}_{\perp,K}^2$ exactly (reproducing Chen et al. 2013 PDF Eqs. (1)–(3) and Boldyrev & Perez 2013 `arXiv:1305.0582v1` PDF Eq. (9)).
2. **(Exact quadratic energy invariant.)** In units of $B_0^2/(8\pi)$, the sum of parallel magnetic energy and total (ion + electron) isothermal thermal free energy $\Delta F = \frac{1}{2n_0}(T_i + T_e)\delta n^2$ equals $\delta\tilde{n}_K^2$ identically:
   $$\delta\tilde{b}_{\|,K}^2 + \alpha\left(\frac{\delta n_K}{n_0}\right)^2 = \alpha^2\left(\frac{\delta n_K}{n_0}\right)^2 + \alpha\left(\frac{\delta n_K}{n_0}\right)^2 = \alpha(1+\alpha)\left(\frac{\delta n_K}{n_0}\right)^2 = \delta\tilde{n}_K^2.$$
   Consequently, the total linear KAW fluctuation energy is
   $$E_K = \frac{B_0^2}{8\pi}\left(\delta\tilde{b}_{\perp,K}^2 + \delta\tilde{n}_K^2\right) = \frac{B_0^2}{8\pi}(1 + r_K)\,\delta\tilde{b}_{\perp,K}^2,$$
   where $r_K \equiv \delta\tilde{n}_K^2 / \delta\tilde{b}_{\perp,K}^2$ ($r_K = 1$ in the asymptotic linear limit, $r_K \approx 0.786$ in strong KAW turbulence simulations; Chen et al. 2013 Table I). This matches the conserved two-field Hamiltonian $E = \int (|\nabla_\perp\psi|^2 + n^2)\,d^3x$ of Boldyrev & Perez (2013) (`arXiv:1305.0582v1`, PDF Eq. (13)).
3. **(Finite-$k_\perp\rho_i$ FLR / electron-inertia departure.)** In the exact gyrokinetic Boltzmann-ion response $\delta n_i/n_0 = -(e\phi/T_i)(1 - \Gamma_0(b_i))$ with $\Gamma_0(b_i) = I_0(b_i)e^{-b_i}$, the effective parameter shifts to $\alpha_{\mathrm{FLR}} = (v_s^2/v_A^2)\bigl(1 + \tau/(1 - \Gamma_0(b_i))\bigr)$, giving the ratio $\alpha/\alpha_{\mathrm{FLR}} = \frac{(1+\tau)(1-\Gamma_0)}{1-\Gamma_0+\tau}$. Full magnetized Vlasov–Maxwell numerical solutions across $5 \le k_\perp\rho_i \le 14$ (Section 6.1) additionally include electron Landau damping and finite $k_\perp d_e$, shifting linear $r_K$ across **$0.946$–$1.219$** (and $c_{K,\mathrm{eff}} = \delta B_z^2/\delta B_\perp^2$ slightly below $c_K$ at low/moderate $\beta$ as $k_\perp d_e$ approaches $0.33$).

*Proof.* Symbolic verification residuals for (1) and (2) are identically `0` in `generate_certificates.py` and `verify.py` (`thm1_energy_residual = 0`, `thm1_cK_residual = 0`). $\square$

---

## 3. Theorem 2 — Oblique Whistler Compressibility, Damping Factor-of-2 Correction, and High-$\beta$ Density Enhancement

**Statement.** Consider the fast-magnetosonic/whistler (FM/W) branch in the subproton band $\Omega_i \ll \omega \ll |\Omega_e|$, $k d_e \ll 1$, $k_\| d_i \gg 1$ with wavevector $\mathbf{k} = k(\sin\theta, 0, \cos\theta)$:

1. **(Exact cold Hall-MHD magnetic compressibility.)** From the EMHD eigenproblem $i\mathbf{k}\times\delta\mathbf{B} = k\,\delta\mathbf{B}$ (right-handed, $\mathbf{k}\cdot\delta\mathbf{B} = 0$), the eigenmode $\delta\mathbf{B} \propto (-i\cos\theta,\, 1,\, i\sin\theta)$ satisfies:
   $$c_W(\theta) \equiv \frac{\delta B_{\|,W}^2}{\delta B_{\perp,W}^2} = \frac{\sin^2\theta}{1 + \cos^2\theta} \in [0, 1], \qquad \frac{\delta B_{\|,W}^2}{\delta B_W^2} = \frac{\sin^2\theta}{2}.$$
   In particular, $c_W(0^\circ) = 0$ (quasi-parallel) and $c_W(\theta) \to 1$ only in the quasi-perpendicular limit $\theta \to 90^\circ$ ($k_\perp \gg k_\|$). Thus the unqualified statement $\delta B_z^2/\delta B_\perp^2 = 1$ in Chen & Boldyrev (2017) (`arXiv:1705.08558v1`, PDF Eq. (B18)) is strictly valid only for $k_\perp \gg k_z$; exact error across $\theta \in [0^\circ, 88.5^\circ]$ in the independent C++17 solver is $\le 2.2\times 10^{-16}$.
2. **(Exact factor-of-2 correction to the unmagnetized-ion damping formula.)** For an oblique whistler ($k_\perp \gg k_\|$, $k d_e \ll 1$) coupled to unmagnetized Maxwellian ions ($\chi_{iL} = \frac{2\omega_{pi}^2}{k^2 w_i^2}[1 + x Z(x)]$, $x = \omega_0/(k w_i) = k_\| d_i / \sqrt{\beta_i}$, $\mathrm{Im}\,Z(x) = \sqrt{\pi}e^{-x^2}$) and massless isothermal electrons ($\epsilon_{zz}^{(e)} = 2\omega_{pe}^2/(k_\|^2 w_e^2) \gg k^2 c^2/\omega^2$), the leading dispersion determinant satisfies
   $$\det D \propto \left[K^2 K_z^2 - W^2 - i\frac{2W^2}{\beta_i}\sqrt{\pi}\,x e^{-x^2}\right] = 0.$$
   Writing $W = W_0 + i\gamma$ yields $W^2 \approx W_0^2 + 2iW_0\gamma$, so the **linear amplitude damping rate** is
   $$\frac{\gamma}{\omega_0} = -\sqrt{\pi}\,\beta_i^{-1}\,x e^{-x^2} \qquad (x \gg 1,\; k_\perp \gg k_\|),$$
   which is **half** the formula $\gamma/\omega_0 = -2\sqrt{\pi}\beta_i^{-1} x e^{-x^2}$ printed in Chen et al. (2013) (`arXiv:1305.2950v1`, p. 2, col. 1); the printed prefactor $-2$ corresponds to the **power** damping rate $2\gamma/\omega_0$. At $x = 2, \beta_i = 1$, 80-dps Arb gives $-\sqrt{\pi}(2)e^{-4} = -0.064927249\ldots$ versus printed $-0.129854498\ldots$. Full numerical unmagnetized-ion roots in C++17 (Section 6.2) yield ratio-to-half-printed $= 0.9919$ at $(K_\perp, K_z, \beta_i, \beta_e) = (100, 4, 1, 0.01)$ and $1.0358$ at $(100, 5, 1, 1)$ (converging to $1.000$ as $x \to \infty$, $\beta_e \to 0$).
3. **(Normalized density-to-magnetic ratio $r_W$ is much larger than the raw estimate.)** Chen et al. (2013) (`arXiv:1305.2950v1`, p. 2) quote $(\delta n/n_0)^2/(\delta B/B_0)^2 \sim \frac{1}{2}(k_\| d_i)^{-4} \lesssim 0.03125$ at $x=2, \beta_i=1$. Multiplying by the normalization factor $\alpha(1+\alpha)$ and $(1+c_W)$ gives the **normalized kinetic Alfvén ratio** $r_W \equiv \delta\tilde{n}_W^2/\delta\tilde{b}_{\perp,W}^2$:
   - Even with the naive raw formula $\frac{1}{2}(k_\| d_i)^{-4}$ and $c_W = 1$: at $\beta_i = \beta_e = 1$ ($\alpha = 1$), $r_W^{\mathrm{naive}} = 2 \times 1 \times 2 \times 0.03125 = \mathbf{0.125}$ (4$\times$ larger than $0.031$); at $\beta_i = 3.7, \beta_e = 5.5$ ($\alpha = 4.6$, $k_\| d_i = 2\sqrt{3.7} = 3.847$), $r_W^{\mathrm{naive}} = \mathbf{0.1176}$.
   - With the **exact** unmagnetized-ion dispersion shift ($W/(KK_z) = 1.07\text{–}1.20$) and polarization, $r_W$ reaches **$0.240$** at $(K_\perp, K_z, \beta_i, \beta_e) = (10, 2, 1, 1)$ ($\gamma/\omega = -0.0144$) and **$0.401$** at $(10, 3.85, 3.7, 5.5)$ ($\gamma/\omega = -0.0156$).
   - With **full magnetized Vlasov–Maxwell** (including strong electron Landau/transit-time damping; Section 6.3), oblique whistlers at $K = 7.1, \theta = 70^\circ, \beta_i = \beta_e = 1.96$ have $r_W = \mathbf{0.570}$ ($\gamma/\omega = -0.155$), and at $\beta_i = 3.7, \beta_e = 5.5, \theta = 60^\circ$ reach $r_W = \mathbf{0.707}$ ($\gamma/\omega = -0.208$). Thus oblique whistlers near the weakly/moderately damped edge at $\beta \gtrsim 1$ are **not** universally separated from KAWs by an order of magnitude in $r$.

*Proof.* Symbolic verification residuals for (1) and (2) are `0` (`thm2_divB_residual = 0`, `thm2_cW_exact = sin^2(th)/(cos^2(th)+1)`, `thm2_unmag_ion_gamma_over_omega = -gi_s/bi_s`). $\square$

---

## 4. Theorem 3 — Exact Bias and Energy-Fraction Inversion of the Chen et al. (2013) Eq. (3) Estimator

**Statement.** Consider a stationary incoherent superposition of KAW fluctuations (with $\delta\tilde{n}_K^2 = r_K \delta\tilde{b}_{\perp,K}^2$, $\delta\tilde{b}_{\|,K}^2 = c_K \delta\tilde{n}_K^2$) and whistler fluctuations (with $\delta\tilde{n}_W^2 = r_W \delta\tilde{b}_{\perp,W}^2$, $\delta\tilde{b}_{\|,W}^2 = c_W \delta\tilde{b}_{\perp,W}^2$, electron kinetic factor $k^2 d_e^2$ so $E_W = \frac{B_0^2}{8\pi}[(1+c_W)(1+k^2 d_e^2) + r_W/(1+\alpha)]\delta\tilde{b}_{\perp,W}^2$). Because $\omega_W \gg k_\perp w_i \gg \omega_K$, cross-terms vanish in stationary averages. Let $f_\perp \equiv \delta\tilde{b}_{\perp,W}^2/(\delta\tilde{b}_{\perp,K}^2 + \delta\tilde{b}_{\perp,W}^2)$, $f_{B,W} \equiv \delta\tilde{b}_W^2/(\delta\tilde{b}_K^2 + \delta\tilde{b}_W^2)$, and $f_{E,W} \equiv E_W/(E_K + E_W)$.

Applying the Chen et al. (2013) Eq. (3) subtraction $\widehat{\delta\tilde{b}}_\perp^2 = \delta\tilde{b}^2 - c_K(\delta\tilde{n}_K^2 + \delta\tilde{n}_W^2)$ cancels **only** the KAW parallel magnetic energy $c_K \delta\tilde{n}_K^2$, yielding:

1. **(General exact forward map.)**
   $$R_{\mathrm{obs}}(f_\perp) = \frac{r_K(1 - f_\perp) + r_W f_\perp}{(1 - f_\perp) + (1 + c_W - c_K r_W) f_\perp}.$$
   Notice the estimator suffers an unphysical negative denominator when $c_K r_W > 1 + c_W$ (or under upward finite-sample/calibration fluctuations of $c_K \delta\tilde{n}^2$ above $\delta\tilde{b}^2$).
2. **(Exact obliquity-invariance corollary for $f_{B,W}$ at $r_W = 0$.)** Substituting $f_{B,W}$ into (1) and setting $r_W = 0$ cancels $c_W$ identically:
   $$R_{\mathrm{obs}}(f_{B,W})\big|_{r_W=0} = \frac{r_K(1 - f_{B,W})}{1 + c_K r_K f_{B,W}} \iff f_{B,W} = \frac{r_K - R_{\mathrm{obs}}}{r_K(1 + c_K R_{\mathrm{obs}})}.$$
3. **(Exact beta- and obliquity-invariance corollary for $f_{E,W}$ at $r_W = 0, k d_e \to 0$.)** Because $E_K = \frac{B_0^2}{8\pi}(1+r_K)\delta\tilde{b}_{\perp,K}^2$ and $E_W = \frac{B_0^2}{8\pi}(1+c_W)\delta\tilde{b}_{\perp,W}^2$, both $c_W$ **and** $c_K$ (hence $\alpha$ and $\beta$) cancel identically:
   $$R_{\mathrm{obs}}(f_{E,W})\big|_{r_W=0,\,kd_e=0} = \frac{r_K(1 - f_{E,W})}{1 + r_K f_{E,W}} \iff f_{E,W} = \frac{r_K - R_{\mathrm{obs}}}{r_K(1 + R_{\mathrm{obs}})}.$$
   In particular, for $r_K = 1$, $f_{E,W} = (1 - R_{\mathrm{obs}})/(1 + R_{\mathrm{obs}})$.
4. **(Conservative monotonicity.)** For fixed $R_{\mathrm{obs}} < r_K$ and $f_{E,W} \in (0, 1)$, $\partial R_{\mathrm{obs}} / \partial r_W > 0$ (verified symbolically at $r_W=0$: sample value $> 0$ and strictly increasing profile upper bounds across $r_W \in \{0, 0.086, 0.25, 0.40\}$). Therefore setting $r_W = 0$ yields the **tightest (most optimistic)** upper bound on $f_{E,W}$; realistic finite-$r_W$ oblique whistlers strictly **relax** the upper bound.

**Direct inversion of Chen et al. (2013) Table I ($r_W = 0, k d_e = 0$, 80-dps Arb):**

| Baseline $r_K$ | $R_{\mathrm{obs}}$ | Implied $f_{E,W}$ | Implied $f_{B,W}$ ($\alpha=1$) | Implied $f_{B,W}$ ($\alpha=1.96$) | Implied $f_{B,W}$ ($\alpha=4.6$) |
|---|---:|---:|---:|---:|---:|
| Sim. $0.786$ | $0.75$ (SW geom. mean) | $0.0262$ ($2.6\%$) | $0.0333$ | — | — |
| Sim. $0.786$ | $0.58$ ($-1\sigma$ SEM) | $0.1659$ ($16.6\%$) | $0.2032$ | $0.1894$ | $0.1775$ |
| Lin. $1.000$ | $0.75$ (SW geom. mean) | $0.1429$ ($14.3\%$) | — | — | — |
| Lin. $1.000$ | $0.58$ ($-1\sigma$ SEM) | $0.2658$ ($26.6\%$) | — | — | — |

---

## 5. Theorem 4 — Normalization-Error Elasticities, Exact CRLB, Weak-Whistler Regime, and Doppler Band Overlap

1. **(Exact logarithmic Jacobian elasticities.)** Writing $\alpha = 4\pi n_0 T_s / B_0^2$ ($T_s \equiv T_i + T_e$) and EFI potential-to-density calibration gain $\kappa_n$, the pre-subtraction ratio $R_0 \equiv \delta\tilde{n}^2/\delta\tilde{b}^2$ satisfies
   $$\frac{\partial \ln R_0}{\partial \ln B_0} = -\frac{2\alpha}{1+\alpha} = -2c_K, \qquad \frac{\partial \ln R_0}{\partial \ln n_0} = -\frac{1}{1+\alpha} = -(1-c_K),$$
   $$\frac{\partial \ln R_0}{\partial \ln T_s} = \frac{1+2\alpha}{1+\alpha} = 1+c_K, \qquad \frac{\partial \ln R_0}{\partial \ln \kappa_n} = 2.$$
   Note that the explicit $B_0^{-2}$ in $\alpha$ and $B_0^{-2}$ in $\delta\tilde{b}^2$ cancel, leaving only $-2c_K \in [-1.64, -0.51]$ across Chen et al.'s beta range ($\alpha \in [0.345, 4.6]$). With the Eq. (3) subtraction $R = R_0/(1 - c_K R_0)$, exact chain differentiation gives
   $$\frac{\partial \ln R}{\partial \ln x} = (1 + c_K R)\frac{\partial \ln R_0}{\partial \ln x} + c_K R\frac{\partial \ln c_K}{\partial \ln x}, \qquad \forall x \in \{B_0, n_0, T_s, \kappa_n\}$$
   (verified symbolically to residual `0` for all four variables).
2. **(Exact Cramér–Rao Lower Bound and sample size.)** For $N$ independent intervals of $\ln R_{\mathrm{obs}} \sim \mathcal{N}(\ln R(f_{E,W}), \sigma_{\ln R}^2)$ at $r_W = 0, k d_e = 0$,
   $$\frac{d\ln R_{\mathrm{obs}}}{df_{E,W}} = -\frac{1 + r_K}{(1 - f_{E,W})(1 + r_K f_{E,W})} \implies \sigma_{\mathrm{CRLB}}(f_{E,W})\big|_{f_{E,W}\to 0} = \frac{\sigma_{\ln R}}{(1 + r_K)\sqrt{N}}.$$
   With $N = 17$, $r_K = 0.786$, and $\sigma_{\ln R} = \ln(10)\times 0.4710 = 1.0846$ (censored null MLE):
   $$\sigma_{\mathrm{CRLB}}(f_{E,W})\big|_{f\to 0} = 0.1473 \quad (0.1315\text{ at }r_K=1), \qquad \mathrm{MDE}_{95\%,\text{1-sided}} = 24.2\%.$$
   Required sample sizes to detect subdominant broadband whistler turbulence at $\alpha = 0.05$ (one-sided):

   | Target $f_{E,W}$ | $N$ (95% MDE, obs. SD) | $N$ (80% power, obs. SD) | $N$ (80% power, baseline cal. SD) |
   |---:|---:|---:|---:|
   | $5\%$ | $395$ | $902$ | $477$ |
   | $10\%$ | $98$ | $222$ | $118$ |
   | $15\%$ | $43$ | $97$ | $52$ |
   | $20\%$ | $24$ | $54$ | $29$ |

3. **(Critical-balance weak-whistler bound; 80-dps Arb.)** At Chen et al. (2013) Fig. 1 parameters ($k_\perp\rho_i = 7.1, \beta_i = 1.96, \delta B/B_0 = 0.026$): strong KAW critical balance gives $k_\|\rho_i = 0.1846$ (printed $0.18$) and $\theta_K = 88.511^\circ$ (printed $88.5^\circ$); the whistler existence condition $k_\|/k_\perp > \sqrt{2\beta_i}/(k_\perp\rho_i) = 0.2789$ gives $\theta_{\max} = \mathbf{74.418^\circ}$ (printed rounded to $75^\circ$). The nonlinearity parameter at $\theta_{\max}$ is $\chi_W = (\delta B/B_0)\cot\theta_{\max} = \mathbf{0.0932} \ll 1$, confirming that subproton whistler turbulence at these amplitudes must lie in the weak regime.
4. **(Doppler-shift band overlap between Chen+2013 and Tong+2019; 80-dps Arb.)** For canonical 1 AU solar wind ($B_0 = 5\,\mathrm{nT}, n_0 = 5\,\mathrm{cm}^{-3}, v_{sw} = 400\,\mathrm{km\,s}^{-1}, \beta_i = 1.96$): $f_{ce} = 139.96\,\mathrm{Hz}$, $d_e = 2.377\,\mathrm{km}$, $d_i = 101.84\,\mathrm{km}$, $\rho_i = 100.81\,\mathrm{km}$, $v_A = 48.77\,\mathrm{km\,s}^{-1}$.
   - KAW at $k\rho_i = 5\text{–}14$ maps via Taylor hypothesis to $f_{sc} = 3.16\text{–}8.84\,\mathrm{Hz}$ (matching Chen et al. 2013's $2.5\text{–}7.5\,\mathrm{Hz}$ band).
   - A quasi-parallel whistler at $k d_i = 5\text{–}14$ has plasma-frame frequency $f_{pl} = 1.88\text{–}13.50\,\mathrm{Hz}$ and maximum Doppler shift $\pm 3.13\text{–}8.75\,\mathrm{Hz}$. Thus **sunward-propagating** quasi-parallel whistlers downshift into $f_{sc} \le 4.75\,\mathrm{Hz}$ — directly inside Chen et al.'s $2.5\text{–}7.5\,\mathrm{Hz}$ band and **below** Tong et al. (2019)'s excluded $8\,\mathrm{Hz}$ channel and $16\,\mathrm{Hz}$ cutoff!
   - An oblique whistler at $k_\perp\rho_i = 7.1, \theta = 70^\circ$ has $f_{pl} = 1.47\,\mathrm{Hz}$ and max Doppler shift $\pm 4.48\,\mathrm{Hz}$, sitting squarely inside $2.5\text{–}7.5\,\mathrm{Hz}$.

---

## 6. Independent C++17 Full Magnetized Vlasov–Maxwell Dispersion Results

Our zero-dependency C++17 solver (`cpp/vm_dispersion.cpp`) implements Weideman (1994) $N=40$ Faddeeva $w(z)$ (with exact reflection for $\mathrm{Im}(z) < 0$ and Laplace continued fraction for $|z| > 12$), Miller backward recurrence for $\Gamma_n(b) = I_n(b)e^{-b}$, and row-scaled central-difference complex Newton root-finding. Every calculation was compiled (`-O2 -std=c++17 -Wall -Wextra`, zero warnings) and executed on Slurm CPU (`data/cpp_vm_results.json`), then cross-checked against independent 40-dps `mpmath`:

- **Faddeeva check at $z = 1.7 + 0.35i$:** relative error **`4.044e-14`** (`w = 0.1325785932 + 0.3489438611i`).
- **Stix tensor identities:** ion $\mathbf{k}\cdot\mathbf{M}_i\cdot\mathbf{k}$ err $= 1.12\times 10^{-16}$, $(\mathbf{k}\cdot\mathbf{M}_i)_y$ err $= 3.86\times 10^{-15}$; electron $\mathbf{k}\cdot\mathbf{M}_e\cdot\mathbf{k}$ err $= 5.82\times 10^{-16}$, $(\mathbf{k}\cdot\mathbf{M}_e)_y$ err $= 5.90\times 10^{-16}$.
- **Sentinel KAW root** ($k_\perp\rho_i = 7.1, K_z = 0.01, \beta_i = \beta_e = 1.96$): $W = 0.059374734889 - 0.010911049056i$, relative diff vs 40-dps `mpmath` **`9.047e-14`**.
- **Sentinel oblique whistler VM root** ($K = 10, \theta = 60^\circ, \beta_i = \beta_e = 1.0$): $W = 50.6652604881 - 7.1879715795i$, relative diff vs 40-dps `mpmath` **`2.269e-14`**.

### 6.1 Full Magnetized Vlasov–Maxwell KAW Sweep (`20/20` converged)

Representative points at $K_z = 0.01$ (all 20 points have `rel_res` $\le 5.8\times 10^{-17}$, `qn_err` $\le 2.0\times 10^{-6}$, `harm_diff` $\le 5.6\times 10^{-7}$, and $\cos(\delta n, \delta B_z) \in [-0.996, -0.865]$):

| $(\beta_i, \beta_e)$ | $k_\perp\rho_i$ | $\gamma/\omega_r$ | $r_K = \delta\tilde{n}^2/\delta\tilde{b}_\perp^2$ | $c_{K,\mathrm{eff}}$ (asym. $c_K$) | $\cos(\delta n, \delta B_z)$ |
|---|---:|---:|---:|---:|---:|
| $(0.29, 0.40)$ | $5.0$ | $-0.1762$ | $0.9890$ | $0.2604$ ($0.2565$) | $-0.996$ |
| $(0.29, 0.40)$ | $14.0$ | $-0.4528$ | $1.2194$ | $0.2300$ ($0.2565$) | $-0.980$ |
| $(1.00, 1.00)$ | $5.0$ | $-0.1284$ | $0.9492$ | $0.5007$ ($0.5000$) | $-0.995$ |
| $(1.00, 1.00)$ | $14.0$ | $-0.3440$ | $1.0472$ | $0.4284$ ($0.5000$) | $-0.959$ |
| $(1.96, 1.96)$ | $5.0$ | $-0.1295$ | $0.9457$ | $0.6609$ ($0.6622$) | $-0.993$ |
| $(1.96, 1.96)$ | $7.1$ | $-0.1838$ | $0.9627$ | $0.6502$ ($0.6622$) | $-0.985$ |
| $(1.96, 1.96)$ | $14.0$ | $-0.3576$ | $1.0163$ | $0.5887$ ($0.6622$) | $-0.938$ |
| $(3.70, 5.50)$ | $7.1$ | $-0.2384$ | $0.9665$ | $0.8100$ ($0.8214$) | $-0.972$ |
| $(3.70, 5.50)$ | $14.0$ | $-0.4939$ | $0.9834$ | $0.7582$ ($0.8214$) | $-0.865$ |

### 6.2 Unmagnetized-Ion Whistler Benchmark (`11/11` converged)

Representative points (confirming factor-of-2 damping correction and finite-$\beta$ $r_W$ enhancement; all 11 points have `cos` $\ge +0.973$, `qn_err` $\le 1.1\times 10^{-12}$):

| $(K_\perp, K_z, \beta_i, \beta_e)$ | $x_r$ | $W/(KK_z)$ | $\gamma/\omega_r$ | Ratio to $-\sqrt{\pi}\beta_i^{-1} x e^{-x^2}$ | $(\delta n/n_0)^2/(\delta B/B_0)^2$ (vs $\frac{1}{2}K_z^{-4}$) | $r_W$ | $c_W$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| $(100, 4.0, 1.0, 0.01)$ | $4.136$ | $1.0340$ | $-2.707\times 10^{-7}$ | **$0.9919$** | $2.15\times 10^{-3}$ ($1.95\times 10^{-3}$) | $0.0034$ | $1.065$ |
| $(100, 5.0, 1.0, 1.00)$ | $5.108$ | $1.0215$ | $-4.385\times 10^{-11}$ | **$1.0358$** | $8.83\times 10^{-4}$ ($8.00\times 10^{-4}$) | $0.0036$ | $1.038$ |
| $(10, 2.0, 1.0, 1.00)$ | $2.403$ | $1.2016$ | $-1.442\times 10^{-2}$ | $1.0905$ | $5.24\times 10^{-2}$ ($3.13\times 10^{-2}$) | **$0.2399$** | $1.289$ |
| $(10, 3.85, 3.7, 5.50)$ | $2.148$ | $1.0730$ | $-1.556\times 10^{-2}$ | $1.5236$ | $8.38\times 10^{-3}$ ($2.28\times 10^{-3}$) | **$0.4012$** | $0.858$ |

### 6.3 Full Magnetized Vlasov–Maxwell Whistler Sweep (`27/27` converged)

Representative points (all 27 points have `rel_res` $\le 4.8\times 10^{-15}$, `qn_err` $\le 9.4\times 10^{-5}$, `harm_diff` $\le 2.5\times 10^{-8}$, and $\cos(\delta n, \delta B_z) \in [+0.869, +0.997]$ — strictly positive correlation, opposite to KAW):

| $(K, \theta^\circ, \beta_i, \beta_e)$ | $W/(KK_z)$ | $\gamma/\omega_r$ | $(\delta n/n_0)^2/(\delta B/B_0)^2$ | $r_W$ | $c_W$ (Hall) | $\cos(\delta n, \delta B_z)$ |
|---|---:|---:|---:|---:|---:|---:|
| $(7.1, 10^\circ, 1.0, 1.0)$ | $0.9801$ | $-0.0041$ | $7.66\times 10^{-6}$ | $1.55\times 10^{-5}$ | $0.015$ ($0.015$) | $+0.990$ |
| $(7.1, 30^\circ, 1.0, 1.0)$ | $0.9945$ | $-0.0340$ | $1.05\times 10^{-4}$ | $2.39\times 10^{-4}$ | $0.143$ ($0.143$) | $+0.989$ |
| $(7.1, 60^\circ, 1.0, 1.0)$ | $1.0499$ | $-0.0993$ | $3.01\times 10^{-3}$ | $9.72\times 10^{-3}$ | $0.616$ ($0.600$) | $+0.986$ |
| $(7.1, 70^\circ, 1.0, 1.0)$ | $1.1345$ | $-0.1032$ | $2.13\times 10^{-2}$ | **$0.0811$** | $0.904$ ($0.791$) | $+0.985$ |
| $(10.0, 74.4^\circ, 1.0, 1.0)$ | $1.0982$ | $-0.1563$ | $1.25\times 10^{-2}$ | **$0.0479$** | $0.915$ ($0.865$) | $+0.964$ |
| $(7.1, 60^\circ, 1.96, 1.96)$ | $1.0665$ | $-0.1341$ | $4.73\times 10^{-3}$ | $0.0445$ | $0.622$ ($0.600$) | $+0.955$ |
| $(7.1, 70^\circ, 1.96, 1.96)$ | $1.2229$ | $-0.1550$ | $4.93\times 10^{-2}$ | **$0.5699$** | $0.992$ ($0.791$) | $+0.994$ |
| $(7.1, 60^\circ, 3.7, 5.5)$ | $1.1363$ | $-0.2076$ | $1.66\times 10^{-2}$ | **$0.7069$** | $0.651$ ($0.600$) | $+0.905$ |
| $(7.1, 60^\circ, 0.29, 0.40)$ | $1.0417$ | $-0.0621$ | $2.49\times 10^{-3}$ | $1.87\times 10^{-3}$ | $0.614$ ($0.600$) | $+0.996$ |

**Physical takeaway.** Electron Landau/transit-time damping strongly suppresses oblique whistlers relative to quasi-parallel whistlers ($\gamma/\omega$ grows from $-0.004$ at $10^\circ$ to $-0.10\text{–}-0.23$ at $60^\circ\text{–}75^\circ$). Furthermore, where oblique whistlers approach the KAW frequency regime ($\theta \sim 60^\circ\text{–}70^\circ$, $\beta \gtrsim 1.96$), ion compressibility pushes $r_W$ to $0.57\text{–}0.71$ (comparable to the simulation KAW baseline $0.786$), softening the single-ratio diagnostic.

---

## 7. Exact Statistical Reanalysis of Chen et al. (2013) Fig. 2 (`comparison.eps`)

### 7.1 Vector EPS Extraction and Table I Verification

Exact MATLAB Level-2 PostScript vector commands (`c8`/`MP` bars and `PD` markers) in `arXiv:1305.2950v1/comparison.eps` were parsed (`data/chen2013_fig2_eps_extracted.json`; max edge quantization error $1.01\times 10^{-3}$ dex for panel (a) and $4.0\times 10^{-5}$ dex for panel (b)). **Disclosure:** unbinned interval-by-interval values are not recoverable from the EPS, and panels (c, d) are unpaired with panels (a, b).

- **Panel (a) ($N = 17$ solar wind intervals, 11 bins spanning $\log_{10} R \in [-1.5, 1.0]$):** counts `[0, 1, 0, 1, 4, 3, 2, 3, 1, 2, 0]` (sum $= 17$). Reconstructed geometric mean **`0.7419 (+0.2333 / -0.1775)`** vs. Table I **`0.75 (+0.22 / -0.17)`**; $\mathrm{sd}_{\log_{10}} = 0.4895$, sample skewness $= -0.1093$, excess kurtosis $= -0.1648$, Shapiro–Wilk $p = 0.6632$.
- **Panel (b) ($N = 56$ strong-KAW simulation snapshots, 11 bins spanning $[-0.15, -0.05]$):** counts `[0, 6, 4, 6, 11, 9, 10, 6, 4, 0, 0]` (sum $= 56$). Reconstructed geometric mean **`0.78694 (+0.00447 / -0.00445)`** vs. Table I **`0.786 (+0.004 / -0.004)`**; $\mathrm{sd}_{\log_{10}} = 0.01842$.
- **Spread ratio:** $\mathrm{sd}_{\log_{10},\mathrm{SW}}/\mathrm{sd}_{\log_{10},\mathrm{sim}} = \mathbf{26.57}$ (matching printed `"26 times larger"`; the linear-space SD ratio is `42.39`).
- **Panel (c) ($N = 17$ spectral-index pairs):** Pearson $r = \mathbf{0.4630\;(+0.3089 / -0.4857)}$ vs. Table I $0.46\;(+0.31 / -0.49)$; two-sided $p = \mathbf{0.0613}$ (95% Fisher-$z$ CI barely includes $0$).
- **Panel (d) ($N = 56$ simulation spectral-index pairs):** Pearson $r = \mathbf{0.5211\;(+0.1684 / -0.2219)}$ vs. Table I $0.52\;(+0.17 / -0.22)$; two-sided $p = 3.83\times 10^{-5}$.

### 7.2 Bin-Integrated Multinomial Profile-Likelihood Bounds on $f_{E,W}$ and $f_{B,W}$

We fit the exact censored multinomial log-likelihood (merging tails beyond the outer bin edges so $\sum p_j = 1$ identically; no bin-center approximation) for $H_0: f_{E,W} = 0$ vs. $H_1: f_{E,W} > 0$, profiling over $\sigma_{\log_{10}}$:

| Scenario | $r_K$ | $r_W$ | $c_K$ | $c_W$ | $f_{E,W}^{\mathrm{MLE}}$ | **90% UB $f_{E,W}$** | **95% UB $f_{E,W}$** | 95% UB $f_{B,W}$ | $2\Delta\mathrm{NLL}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Quasi-parallel / cold vs. sim. | $0.786$ | $0.000$ | $0.500$ | $1.00$ | $0.0320$ | $0.2190$ | **$0.2724$** | $0.3243$ | $0.0474$ |
| Ideal cold vs. linear KAW | $1.000$ | $0.000$ | $0.500$ | $1.00$ | $0.1480$ | $0.3126$ | **$0.3596$** | $0.4281$ | $1.2225$ |
| Finite-$r_W$ VM ($\beta=1$) | $0.786$ | $0.086$ | $0.500$ | $0.61$ | $0.0380$ | $0.2581$ | **$0.3200$** | $0.3582$ | $0.0474$ |
| High-$\beta$ oblique ($r_W=0.25$) | $0.786$ | $0.250$ | $0.821$ | $1.00$ | $0.0470$ | $0.3143$ | **$0.3894$** | $0.3913$ | $0.0474$ |
| High-$\beta$ unmag ($r_W=0.40$) | $0.786$ | $0.400$ | $0.821$ | $0.86$ | $0.0610$ | $0.4137$ | **$0.5145$** | $0.5255$ | $0.0474$ |

**Hypothesis test for broadband whistler existence ($H_0: f_{E,W} = 0$, simulation baseline $\mu_K = \log_{10} 0.786$):**
- Analytic one-sided Wilks ($\frac{1}{2}\chi_1^2$): $p = 0.4138$.
- Fast parametric bootstrap ($B = 10{,}000$ multinomial draws): $p = 0.4171$.
- **Exact censored parametric bootstrap ($B = 2{,}000$):** **$p = 0.4143$**.
- Against the linear KAW baseline ($\mu_K = 0$): $2\Delta\mathrm{NLL} = 1.2225$, one-sided Wilks $p = 0.1344$.

**Conclusion:** The published 17-interval histogram shows **no statistically significant detection** of a broadband whistler component ($p \approx 0.41$ vs. the strong-KAW simulation baseline), yet its large spread restricts the 95% one-sided upper bound only to **$f_{E,W} \le 27.2\%$** (quasi-parallel/cold whistler) and **$32.0\%\text{–}51.5\%$** (finite-$r_W$ oblique whistler) — substantially weaker than the informal phrase "not generally more than a few per cent."

### 7.3 Low-Ratio Tail Attribution and Intermittent-Packet Mixture

Symmetric pure-KAW null ($\mu_K = \log_{10} 0.786$, $\sigma_{\log_{10}} = 0.4710$, deviance $G = 6.839$):

| Tail region | Observed count (of 17) | Expected under symmetric pure-KAW null |
|---|---:|---:|
| Low: $R < 0.2565$ | $2$ | $2.57$ |
| Low: $R < 0.1520$ | $1$ | $1.10$ |
| High: $R > 2.0806$ | $3$ | $3.14$ |
| High: $R > 3.5112$ | $2$ | $1.42$ |

Because whistlers can only depress $R_{\mathrm{obs}}$ (never raise it to $R \in [3.51, 5.93]$), the 3 high-ratio intervals imply a symmetric variance mechanism that already explains essentially all observed low-ratio intervals without requiring a broadband whistler tail. On the two-population intermittent-packet grid $(1-p_{\mathrm{pkt}}) K + p_{\mathrm{pkt}}(K + W_{f_{\mathrm{pkt}}})$, the best point $(p_{\mathrm{pkt}}=0.10, f_{\mathrm{pkt}}=0.30, \sigma=0.464)$ improves $2\Delta\mathrm{NLL}$ by only $\approx 0.05$ relative to $p_{\mathrm{pkt}} = 0$, whereas high-duty-cycle strong packets ($p_{\mathrm{pkt}} = 0.50, f_{\mathrm{pkt}} = 0.80$) are rejected with $2\Delta\mathrm{NLL} = -9.90$.

### 7.4 Nonlinear Moment-Calibration Error Propagation MC ($M = 50{,}000$ trials)

Propagating multiplicative log-normal uncertainties in $(B_0, n_0, T_i, T_e, \kappa_n)$ nonlinearly through Chen et al. (2013) Eqs. (1)–(3) at $\beta_i = \beta_e = 1.0$, $r_K = 0.786$:

| Error budget | $(\sigma_{B_0}, \sigma_{n_0}, \sigma_{T_i}, \sigma_{T_e}, \sigma_{\kappa_n})$ | $\mathrm{sd}_{\log_{10} R}$ | Fraction of obs. variance | Mean $\log_{10} R$ (bias vs $-0.105$) | Unphysical $\widehat{\delta\tilde{b}}_\perp^2 \le 0$ |
|---|---|---:|---:|---:|---:|
| Optimistic | $(0.10, 0.15, 0.15, 0.15, 0.10)$ | $0.1977$ | $16.3\%$ | $-0.0776$ | $0.02\%$ |
| Baseline | $(0.10, 0.20, 0.20, 0.20, 0.20)$ | $0.3424$ | **$48.9\%$** | $-0.0520$ | $0.94\%$ |
| Conservative | $(0.15, 0.30, 0.30, 0.30, 0.25)$ | $0.4456$ | **$82.8\%$** | $-0.0331$ | $4.85\%$ |

Note the **upward Jensen/clipping bias** ($+0.027$ to $+0.072$ dex) induced by the nonlinear subtraction $\delta\tilde{b}^2 - c_K \delta\tilde{n}^2$ when $\delta\tilde{n}^2$ fluctuates upward!

### 7.5 Intermittent Coherent Whistler Packet Bound from Tong et al. (2019)

Tong et al. (2019) (`arXiv:1905.08958v1`, Secs. 2–4) identify $13{,}700 / 801{,}527 = \mathbf{1.709\%}$ of 8-s spectra above $16\,\mathrm{Hz}$ with intense ($P_B > 3P_g$) quasi-parallel whistler packets, typically $B_w/B_0 < 0.02$. Comparing against Chen et al. (2013) Fig. 1's turbulent amplitude $\delta B_K/B_0 = 0.026$ at $k_\perp\rho_i = 7.1, \beta_i = 1.96$:

| Packet $B_w/B_0$ | Conditional $f_{E,W}$ (if overlapping band) | Conditional $R_{\mathrm{obs}}$ | Ensemble-avg. $f_{E,W}$ ($1.71\%$ duty) |
|---:|---:|---:|---:|
| $0.005$ | $3.05\%$ | $0.744$ | $0.052\%$ |
| $0.010$ | $11.18\%$ | $0.642$ | $0.191\%$ |
| $0.015$ | $22.08\%$ | $0.522$ | $0.377\%$ |
| $0.020$ | **$33.50\%$** | **$0.414$** | **$0.573\%$** |

Hence instability-driven coherent packets contribute **$< 0.6\%$ on ensemble average** (if occurrence below $16\,\mathrm{Hz}$ is comparable to above $16\,\mathrm{Hz}$), yet during an active storm window (e.g., Tong et al. 2019 Fig. 1, ~2 h duration) an overlapping packet can depress a single 13-min interval to $R_{\mathrm{obs}} \approx 0.41\text{–}0.64$, directly mimicking low-ratio intervals.

---

## 8. Primary-Source Audit Summary

All cited primary sources were opened directly (arXiv `.tex` + PDF printed equation numbers visually checked; `1902.03448` checked across both `v1` and `v2`). Findings are strictly separated into `checked_by_calculation` vs. `manual_reading_only` in `data/certificates.json` (`primary_source_audit`), with zero hardcoded boolean verification flags:

- **`checked_by_calculation` (9 items):**
  1. `arXiv:1305.2950v1` p. 2 Eqs. (1)–(2) & p. 3 Eq. (3) (reproduced symbolically; exact energy invariant proved).
  2. `arXiv:1305.2950v1` p. 2 col. 1 damping rate $\gamma/\omega_0 = -2\sqrt{\pi}\beta_i^{-1} x e^{-x^2}$ (factor of 2 above amplitude damping rate $-\sqrt{\pi}\beta_i^{-1} x e^{-x^2}$; matches power damping rate $2\gamma/\omega_0$).
  3. `arXiv:1305.2950v1` p. 2 col. 1 density ratio $\lesssim 0.03$ (unnormalized ratio $0.03125$ at $x=2, \beta_i=1$; normalized $r_W$ is $0.125$ naive and $0.24\text{–}0.71$ in exact unmagnetized/VM solutions).
  4. `arXiv:1305.2950v1` p. 3 Fig. 2 (`comparison.eps`) & Table I (exact vector extraction matches Table I and identifies `26.57` as $\log_{10}$ SD ratio; panel (c) $p = 0.0613$).
  5. `arXiv:1305.2950v1` p. 3 col. 2 critical-balance angle ($\theta_{\max} = 74.418^\circ$ vs. rounded $75^\circ$; $\theta_K = 88.511^\circ$; $k_\|\rho_i = 0.1846$).
  6. `arXiv:1905.08958v1` p. 3 Sec. 2 vs. p. 4 Fig. 1 caption (internal $\sqrt{2}$ discrepancy in free-streaming heat flux $q_0$: $(2T_e/m_e)^{1/2}$ vs. $(T_e/m_e)^{1/2}$).
  7. `arXiv:1905.08958v1` p. 5 Eq. (3), p. 13 Eq. (6), p. 14 Eqs. (7)–(8), Sec. 3 occurrence $13{,}700/801{,}527 = 1.709\%$ (verified symbolically/numerically).
  8. `arXiv:1705.08558v1` p. 9 Appendix B Eq. (B18) ($\delta B_z^2/\delta B_\perp^2 = 1$ holds only for $k_\perp \gg k_z$; exact formula is $\sin^2\theta/(1+\cos^2\theta)$).
  9. `arXiv:1902.03448v1 & v2` Sec. 4.3.4 (p. 75) and Sec. 4.3.5 (p. 77) (`beta_p < 2*kappa` / `beta_p > 2*kappa` typo; exact parallel crossing from Eq. (171) is $\beta_p = 2/\kappa$).
- **`manual_reading_only` (5 items):** `arXiv:1905.08958v1` Fig. 12/14 captions referencing `"Figure 12a"` (single-panel plot); QLT prose `"a few times larger"` vs. unit factor in Eq. (8); `arXiv:1902.03448v1 & v2` p. 78 Eq. (178) $\omega_e^2$ vs. $\omega_{pe}^2$ notation mismatch; `arXiv:1305.0582v1` pp. 4–5 Eqs. (9), (11)–(15) origin check; `arXiv:1507.00416v1` Sec. 2 thermal-velocity convention check. (Note also Tong et al. 2019 Fig. 5 title timestamp `15:35:53` vs. caption/text `15:35:33 UT`.)

---

## 9. Scope Limits and What Remains Open

1. **No raw unbinned spacecraft intervals analyzed.** All statistical bounds use the published 11-bin vector histogram in Chen et al. (2013) Fig. 2(a) ($N=17$) and published aggregate statistics of Tong et al. (2019). Unbinned interval-by-interval measurements of $(n_e, \mathbf{B}, T_i, T_e, T_{\perp}/T_\|, \alpha$-particles) with $N \gtrsim 100\text{–}400$ independent intervals (and full spectral matrix / multi-spacecraft $k$-filtering) are required to detect or rule out a $5\text{–}10\%$ broadband whistler component.
2. **Temperature anisotropies and $\alpha$-particle drifts** are omitted from the baseline Eq. (1)–(3) estimator (Section 5); they add interval-dependent systematic variance beyond our isotropic log-normal calibration budgets.
3. **Strong nonlinear turbulence effects** (e.g., coherent current sheets, intermittency, non-Gaussianity, and nonlinear shift of $r_K$ from $1.0$ to $0.786$) can alter both $\mu_K$ and $\sigma_{\log_{10}}$; we bracket this sensitivity by reporting bounds relative to both $r_K = 0.786$ and $r_K = 1.0$.
4. **Tong et al. (2019) frequency floor ($16\,\mathrm{Hz}$):** our packet duty-cycle bound assumes comparable occurrence of coherent packets in $2.5\text{–}16\,\mathrm{Hz}$ (including Doppler-downshifted sunward packets) and does not capture electrostatic oblique whistlers invisible in SCM spectra.
