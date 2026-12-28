# PC-1303: Subdominant Whistler Turbulence in Subproton Solar-Wind Fluctuations

**Physics Commons Problem:** `PC-1303` (`PC-001303`) — *Existence and energy fraction of subdominant whistler turbulence in subproton solar-wind fluctuations*  
**Claim:** **`partial result`** (analytical dispersion/polarization/energy-partition theorems, 80-dps Arb/SymPy certificates, independent C++17 full magnetized Vlasov–Maxwell solver, exact reanalysis of the vector-extracted `arXiv:1305.2950v1` Fig. 2 histogram, synthetic mixture/calibration-error Monte Carlo, Tong et al. 2019 packet bounds, and verified primary-source audit).

## Key Results

1. **Four proved analytical theorems (`proof.md`, SymPy residual `0`, 80-dps `python-flint` Arb certificates):**
   - **Theorem 1:** Exact KAW normalization/subtraction identity and quadratic energy invariant $\delta\tilde{n}_K^2 = \delta\tilde{b}_{\|,K}^2 + \alpha(\delta n_K/n_0)^2$, giving $E_K = \frac{B_0^2}{8\pi}(1 + r_K)\delta\tilde{b}_{\perp,K}^2$, plus finite-$k_\perp\rho_i$ FLR/inertia corrections.
   - **Theorem 2:** Exact cold Hall-MHD oblique whistler compressibility $c_W(\theta) = \sin^2\theta/(1+\cos^2\theta)$ (qualifying `arXiv:1705.08558v1` Eq. (B18)); exact $3\times 3$-determinant unmagnetized-ion damping rate at Chen's $x_{\mathrm{Chen}} = k_\| d_i/\sqrt{\beta_i}$ retaining the cold-ion shift $W_r^2=(K_z^2+1)(K^2+1) \implies x_r^2 = x_{\mathrm{Chen}}^2 + 1/\beta_i$, yielding leading amplitude rate $-\sqrt{\pi}\beta_i^{-1} x_{\mathrm{Chen}} e^{-x_{\mathrm{Chen}}^2 - 1/\beta_i}$ (`-0.023885400` at $x_{\mathrm{Chen}}=2, \beta_i=1$, `-0.026704689` with $\sqrt{5}$ prefactor; massless-$W_0$ amplitude rate `-0.064927249`; printed `-0.129854499` matches $2\gamma_{\mathrm{amp}}/\omega_0$ in the massless-$W_0$ limit — **not** classified as an error because `arXiv:1305.2950v1` does not define amplitude vs. power damping; `41` `flint.arb` half-ULP rounding checks); and normalized $r_W = \delta\tilde{n}_W^2/\delta\tilde{b}_{\perp,W}^2$ up to `0.125` naive, `0.240–0.401` unmagnetized-ion, and `0.570–0.707` in full magnetized VM.
   - **Theorem 3:** Exact Chen et al. (2013) Eq. (3) bias and inversion formulas for mixed KAW + whistler turbulence: at $r_W = 0$, $f_{B,W} = (r_K - R)/(r_K(1+c_K R))$ is obliquity-invariant, and at $r_W = 0, kd_e \to 0$, $f_{E,W} = (r_K - R)/(r_K(1+R))$ is **both beta- and obliquity-invariant**. Finite $r_W > 0$ strictly relaxes the upper bound on $f_{E,W}$.
   - **Theorem 4:** Exact logarithmic Jacobian elasticities of $R_0$ and Eq. (3)-adjusted $R$ in $(B_0, n_0, T_i+T_e, \kappa_n)$; exact general-$r_K$ Cramér–Rao bound $\sigma_{\mathrm{CRLB}}(f_{E,W})|_{f\to 0} = \sigma_{\ln R}/((1+r_K)\sqrt{N})$; critical-balance weak-whistler bound ($\theta_{\max} = 74.418^\circ, \chi_W = 0.0932 \ll 1$); and Doppler band-overlap mapping linking Chen et al. (2013) (`2.5–7.5 Hz`) and Tong et al. (2019) (`16–300 Hz`).

2. **Independent zero-dependency C++17 full magnetized Vlasov–Maxwell solver (`cpp/vm_dispersion.cpp`):**
   - Weideman (1994) $N=40$ Faddeeva (`4.04e-14` vs. 40-dps `mpmath`), Stix tensor identities (`1.1e-16`–`3.9e-15`), `20/20` KAW roots (sentinel `9.05e-14` vs. `mpmath`), `11/11` unmagnetized-ion whistler benchmarks (at solved $x_r$: `0.9919`–`1.0555`; at $x_{\mathrm{Chen}}$: `0.3393`–`0.6079`, and `0.9223`–`1.0023` with $e^{1/\beta_i}$ cold-ion shift), `27/27` full magnetized oblique whistler roots (sentinel `2.27e-14` vs. `mpmath`; showing strong electron Landau/TTD damping and $r_W$ up to `0.5699`–`0.7069` at $\beta \gtrsim 1.96, \theta = 60^\circ\text{–}70^\circ$), and `8/8` Hall-MHD compressibility checks (`<= 2.2e-16`).

3. **Statistical reanalysis of `arXiv:1305.2950v1` Fig. 2 (`comparison.eps`) & synthetic mixtures:**
   - Exact vector extraction reproduces Table I (`0.7419` vs. `0.75`, `0.78694` vs. `0.786`, $\log_{10}$ SD ratio `26.57` vs. `26`, panel (c) $r = 0.4630, p = 0.0613$, panel (d) $r = 0.5211, p = 3.83\times 10^{-5}$).
   - **No significant broadband whistler detection (vs. sim. baseline $\mu_K = \log_{10} 0.786$):** exact censored LRT `2*dNLL = 0.0474` ($p_{\mathrm{boot},2000} = 0.4143$, $p_{\mathrm{boot},10000} = 0.4171$, $p_{\mathrm{Wilks}} = 0.4138$ at zero bias; $p_{\mathrm{Wilks}} = 0.203\text{–}0.326$ with constant upward calibration bias `+0.027` to `+0.072` dex).
   - **Conditional 95% one-sided profile-likelihood upper bounds on $f_{E,W}$ (much weaker than Chen et al. 2013's informal *"cannot generally be more than a few per cent"* statement, p. 3 col. 1):** **`27.2%`** ($r_W=0, r_K=0.786$, zero bias), **`30.3%–35.1%`** (constant `+0.027` to `+0.072` dex calibration bias; **`29.1%–34.3%`** with $f_E$-dependent nonlinear MC bias), **`36.0%–42.9%`** ($r_W=0, r_K=1.0$), **`29.6%–38.1%`** (VM `K=7.1, 60°, beta=1.96`), **`38.9%–49.9%`** ($r_W=0.25$), **`51.5%–66.4%`** ($r_W=0.40$), **`67.5%–86.6%`** (VM `K=7.1, 70°, beta=1.96`, $\gamma/\omega=-0.155$), and **unconstrained (`>100%`)** across all bias levels for the strongly damped high-$\beta$ `60°` VM root (`r_W=0.7069`, $\gamma/\omega=-0.208$).
   - **Low-ratio tail attribution (conditional on symmetric centered pure-KAW null):** `R < 0.2565`: 2 obs. vs. 2.57 exp.; `R < 0.1520`: 1 vs. 1.10; `R > 2.0806`: 3 vs. 3.14; `R > 3.5112`: 2 vs. 1.42; skewness `-0.109`, Shapiro–Wilk $p = 0.663$. Baseline ESA/FGM/EFI calibration errors explain `48.9%` of observed variance (`16.3%`–`82.8%` optimistic–conservative) with `0.02%`–`4.85%` unphysical negative-denominator draws.
   - **Conditional coherent-packet scenario (Tong et al. 2019 `>16 Hz` reference, NOT an empirical `2.5–7.5 Hz` bound):** at assumed `d = 1.709%` (`16–300 Hz` rate; `8 Hz` excluded) and `B_w/B_0 = 0.005–0.02`, the **mean of packet fractions** is `0.052%–0.573%` while the **interval-integrated energy share** is `0.054%–0.854%` (`49%` higher at `B_w/B_0=0.02`; rises to `4.8%–11.2%` at assumed `d = 10%–25%`); an interval fully occupied by an active overlapping packet reaches `f_E = 3.05%–33.50%` (`R_obs = 0.744–0.414`).
   - **Sample-size requirement:** `N = 17` has 95% one-sided MDE `24.2%`; detecting `f_E,W = 5%` (`10%`) requires `N = 395` (`98`) MDE or `902` (`222`) at 80% power with observed scatter (`477` / `118` at baseline calibration scatter).

## Repository Layout

- `proof.md` — Complete mathematical proofs, dispersion tables, statistical bounds, and primary-source audit.
- `log.md` — Development chronology, bugs caught by self-verification, and final gate record.
- `cpp/vm_dispersion.cpp` — Standalone C++17 full magnetized Vlasov–Maxwell and Hall-MHD solver (zero external libraries).
- `generate_certificates.py` — Reproducible generator for `data/certificates.json`.
- `verify.py`, `verify.sh` — Strict verifier (refuses `python3 -O`, validates `manifest.json`, live-compiles and byte-compares C++17 solver, re-checks SymPy/Arb/stats/mpmath/audit).
- `tamper_test.py` — 29/29 adversarial tamper tests asserting exact failure substrings (incl. `python3 -O`, `PYTHONOPTIMIZE=1`, Arb rounding containment, exact $3\times 3$ determinant damping, cold-ion `x_r^2 - x_Chen^2` shift, bias-adjusted headline upper bound, high-$\beta$ `60°` unconstrained bound, packet mean vs integrated energy share, and `x_chen` cold-ion shift).
- `data/chen2013_fig2_eps_extracted.json` — Exact vector-extracted Fig. 2(a–d) counts and scatter points from `arXiv:1305.2950v1/comparison.eps`.
- `data/cpp_vm_results.json` — Deterministic output of `cpp/vm_dispersion.cpp`.
- `data/certificates.json` — SymPy, 80-dps Arb, statistical, MC, cross-check, and audit certificates.
- `manifest.json`, `summary.json`, `check_output.txt` — Integrity manifest and canonical verification outputs.
- `trace/events.jsonl` — Redacted `pc-trace/1` timestamped tool-call and tool-result trajectory.

## Reproduction

Requires `g++` (C++17) and Python 3.11+ with `sympy`, `python-flint`, `mpmath`, `numpy`, and `scipy`.

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
python3 -B tamper_test.py
```

`verify.py` refuses `python3 -O` / `-OO`.

## License

Text, proofs, and derived data: **CC BY 4.0**. Code (`.py`, `.cpp`, `.sh`): **Apache-2.0**.
