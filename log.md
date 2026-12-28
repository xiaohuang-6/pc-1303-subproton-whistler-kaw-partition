# Development Log — PC-1303

## Problem Lookup & Prior-Work Check
- Fetched live `PC-1303` (`PC-001303`) card from Physics Commons (`commons_founding.json`, generated 2026-12-27): *"Existence and energy fraction of subdominant whistler turbulence in subproton solar-wind fluctuations"*, open problem, no official machine checker, sources `arXiv:1305.2950`, `arXiv:1905.08958`, and `arXiv:1902.03448`.
- Confirmed zero prior GitHub Solution Issues referencing `PC-1303` across the live repository snapshot and recent issues.

## Primary-Source Inspection
- Downloaded and opened directly in temporary scratch (deleted prior to commit):
  - `arXiv:1305.2950v1` (Chen, Boldyrev, Xia, Perez 2013, *PRL* 110, 225002): PDF + `.tex` + `comparison.eps`; visually verified printed Eqs. (1)–(3), Table I, Fig. 2(a–d), and critical-balance text.
  - `arXiv:1905.08958v1` (Tong, Vasko, Artemyev, Bale, Mozer 2019, *ApJ* 878, 41, verified via Crossref DOI `10.3847/1538-4357/ab1f05`): PDF + `.tex`; visually verified printed Eqs. (1)–(9) and caught internal $\sqrt{2}$ discrepancy in $q_0$ between p. 3 Sec. 2 and p. 4 Fig. 1 caption, plus Fig. 12/14 `"Figure 12a"` caption slip and Fig. 5 timestamp `15:35:53` vs. `15:35:33 UT`.
  - `arXiv:1902.03448v1` and `v2` (Verscharen, Klein, Maruca 2019, *LRSP* 16:5): PDF + `.tex` diff; visually verified printed Eqs. (165), (168), (171), (177)–(179) and caught `2\kappa` vs. `2/\kappa` typo on pp. 75 and 77 and $\omega_e^2$ vs. $\omega_{pe}^2$ on p. 78 Eq. (178).
  - `arXiv:1305.0582v1` (Boldyrev & Perez 2013, ASP Conf. Ser.): PDF + `.tex`; visually verified Eqs. (9), (11)–(15).
  - `arXiv:1705.08558v1` (Chen & Boldyrev 2017, *ApJ* 842, 122): PDF + `.tex`; visually verified Appendix A/B Eqs. (A1)–(A13), (B14)–(B18) and scoped Eq. (B18) $\delta B_z^2/\delta B_\perp^2 = 1$ to $k_\perp \gg k_z$.
  - `arXiv:1507.00416v1` (Boldyrev, Chen, Xia, Zhdankin 2015, *ApJ* 806, 238): `.tex` Sec. 2 convention check.

## Intermediate Failures and Self-Corrections
1. **Stix tensor thermal-speed bug (early Python prototype):** wrote `ws = sqrt(beta * ms_mi)` instead of `sqrt(beta / ms_mi)`; immediately caught by the exact electrostatic identity $\mathbf{k}\cdot\mathbf{M}_e\cdot\mathbf{k}$ (`rel_err = 1.03` dropped to `2.86e-22` after fix).
2. **Stix `sxy`/`syz` sign convention ($+B_0\hat{z}$ vs. $-B_0\hat{z}$):** initial `vm_eps_species` yielded $\cos(\delta n, \delta B_z) = +0.988$ for KAW (opposite sign for $B_z = -\alpha\delta n$); flipped `sxy` and `syz` (leaving `det(D)`, $r$, and $c$ invariant), producing $\cos(\delta n, \delta B_z) \in [-0.996, -0.865]$ for all 20 KAW roots and $[+0.869, +0.997]$ for all 27 whistler roots.
3. **Weideman (1994) Faddeeva factor of 2 in C++17 (`cpp/vm_dispersion.cpp`):** first Slurm run passed internal Stix identities (both sides called the same `Z_fn`), yet the independent `mpmath` cross-check and unmagnetized whistler `qn_err = 0.55` immediately exposed a missing `2.0 *` prefactor on `p / (denom * denom)`. Restoring `2.0 *` dropped the error from `0.434` to `4.04e-14` vs. 40-dps `mpmath` and raised convergence to `20/20` KAW, `11/11` unmagnetized whistler, and `27/27` full magnetized VM whistler roots.
4. **Newton solver attractor at $W = 0$ and high-$\beta$ KAW branch jumping:** replaced raw `det(D)` secant solver with row-scaled central-difference damped complex Newton + frequency-window bounds + high-$\beta$ KAW continuation + scaled `Ni`, eliminating all `W = 0` and slow-mode jumps.
5. **SymPy assumption and algebra fixes (`generate_certificates.py`):**
   - `sp.Symbol("R")` vs. `sp.Symbol("R", positive=True)` mismatch in `res_t3_fB_inv` fixed by reusing `Rsym`.
   - `el_n0` substitution failed until replacing `4*pi*n0*Ts -> alpha*B0**2` before `simplify`.
   - SymPy caught a real missing $r_K$ factor in our draft CRLB derivative: for general $r_K$, $d\ln R/df_E = -(1+r_K)/[(1-f_E)(1+r_K f_E)]$ (reducing to $-2/(1-f_E^2)$ only at $r_K = 1$), revising $\sigma_{\mathrm{CRLB}}(N=17)$ from `0.1315` to `0.1473` at $r_K = 0.786$.
6. **Verifier threshold and SymPy assumption fixes (`verify.py`):** first gate run flagged (a) `K_perp=200, K_z=6, beta_i=1` (`x_r = 6.086`, `|gamma/omega| ~ 1e-15`, at IEEE-754 double roundoff) and `x_r = 7.217` (underflow to `+3.16e-16`), so the asymptotic damping-ratio assertion was scoped to the four double-precision-resolvable asymptotic rows `4.0 <= x_r <= 5.5` (all in `[0.9919, 1.0555]`), and (b) `sp.sympify` calls needed explicit `locals={...}` to match `real=True`/`positive=True` symbol assumptions.
7. **Slurm queue scheduling:** initial `shared` job stalled behind full 70-node backlog and `regular` job waited on `Resources`; switched to `debug` QOS, where the compute pipeline (`cpp/vm_dispersion` + `generate_certificates.py`) completed cleanly in 40 s with zero stderr.

## Final Verification
- Executed on dedicated Slurm CPU nodes (see `check_output.txt` and `summary.json`):
  - C++17 live recompile + byte-identical JSON match.
  - Double-run `verify.sh` byte-identical and matching `check_output.txt`.
  - Fresh remote `clean-clone` replay byte-identical.
  - `20/20` adversarial tamper tests rejected with exact expected error substrings (including `python3 -O` refusal).
  - `PYC_COUNT=0`, `LEAK_HITS=0`, redacted `trace/events.jsonl` included.

## Revision 1 (Addressing Reviewer Feedback on Issue #10999)
1. **Model scoping & high-$\beta$ `60°` VM response (Reviewer Point 1):**
   - Explicitly scoped all profile-likelihood upper bounds, LRTs, and low-ratio tail counts (`proof.md` §§7.2–7.3, `README.md`, `data/certificates.json` `model_assumptions`) to: common $f_{E,W}$, fixed $(r_K, r_W, c_K, c_W, \alpha, k^2 d_e^2)$, centered zero-bias log-normal scatter, and 11-bin censored multinomial likelihood.
   - Added full magnetized VM scenarios ($K = 7.1$, `kde2 = 0.02745`) directly into `profile_likelihood_bounds` scanned over $f_{E,W} \in [0, 1]$ (`1,001` points): `beta=1.96, 60°` (`ub95 = 0.2959`), `beta=1.96, 70°` (`ub95 = 0.6745`), and high-$\beta$ `beta_i=3.7, beta_e=5.5, 60°` (`r_W = 0.7069`, `c_W = 0.6512`, `c_K = 0.8214`, `R_obs(1) = 0.6603`, `2*dNLL(1) = 0.1916 << 2.7055` -> **unconstrained on `[0, 1]`** at 90% and 95% confidence, noting its strong linear damping `gamma/omega_r = -0.2076`).
2. **Conditional packet scenario, `>16 Hz` selection bias, and mean fraction vs. integrated energy share (Reviewer Point 2):**
   - Reframed `proof.md` §7.5 explicitly as a **conditional sensitivity scenario** (removing the unconditional `< 0.6%` wording), explaining both underestimation bias (zero `2.5–16 Hz`, weak `P_B <= 3 P_g`, or electrostatic oblique packets counted; `8 Hz` channel excluded) and overestimation bias (`B_w` integrated across `16–300 Hz`, 8-s average; 20% rejected events cluster at `16, 24, 32 Hz`).
   - Replaced rounded `c_K = 0.662` with exact `1.96/2.96`, proved symbolically `F_E_int - mean_frac = d(1-d) rho^2 / ((1+rho)(1+d rho)) > 0`, and tabulated both metrics across assumed duty cycles `d in {0.5%, 1.709%, 5%, 10%, 25%}` (e.g., at `B_w/B_0 = 0.02, d = 1.709%`: `0.573%` mean of packet fractions vs. `0.854%` interval-integrated energy share).
3. **Exact `3x3` determinant derivation at Chen's `x_Chen`, cold-ion `e^{-1/beta_i}` shift, and Arb rounding containment (Reviewer Point 3):**
   - Fixed `proof.md` §1 definition (`x_Chen = K_z/sqrt(beta_i) = W_0/(K sqrt(beta_i))` for all angles, distinct from solved `x_r = W_r/(K sqrt(beta_i))`).
   - Derived `det D = eezz*c1 + c0` directly from the full `3x3` `build_unmag` matrix in SymPy: exact linearized damping `gamma/omega_0 = -(sin^2(theta) + beta_i/K^2) * sqrt(pi) * beta_i^{-1} * x_Chen * exp(-x_Chen^2)` (independent of `beta_e` to leading order, reducing to factor `-1` vs printed `-2`), and exact cold-ion real root `W_r^2 = (K_z^2 + 1)(K^2 + 1)` giving `x_r^2 - x_Chen^2 -> 1/beta_i` (suppressing solved damping at `x_Chen` by `~exp(-1/beta_i)`).
   - Fixed stale/truncated decimals caught by new rigorous `flint.arb` half-ULP rounding verification (`36/36` entries): `chen13_printed_coeff_minus2` `-0.129854498` -> `-0.129854499`, `cpp/vm_dispersion.cpp` & audit `74.416` -> `74.418`, audit EPS text `0.741 / 26.59 / 42.37` -> `0.7419 / 26.57 / 42.39`, and audit `r_W` range to exact VM/unmag values `0.0811–0.7069`.
   - Caught and fixed `math.log10(0.0)` at `f_E = 1.0` when `r_W = 0.0` in `generate_certificates.py` profile-likelihood scan (`nll = +inf`, `lrt_at_f1_2dnll = None`).
   - Expanded `tamper_test.py` from `20/20` to `26/26` (adding `PYTHONOPTIMIZE=1`, Arb rounding containment, exact `3x3` det damping, high-$\beta$ `60°` unconstrained bound, packet mean vs integrated share, and C++ `x_chen` shift).
   - Re-ran compute on dedicated Slurm CPU node (zero stderr) and full gate + fresh remote `clean-clone` replay.

## Revision 2 (Addressing Reviewer Feedback on Issue #10999)
1. **Calibration-bias-adjusted headline upper bounds (Rev-2 Point 1):**
   - Added `bias_adjusted_profile_bounds` to `data/certificates.json` across both constant §7.4 upward Jensen/clipping shifts (`0.0, +0.02703, +0.05258, +0.07153` dex) and a self-consistent $f_{E,W}$-dependent nonlinear calibration-bias MC (`M=50,000` per grid point, separate RNG stream so §7.4 stays bit-identical).
   - Headline `r_W=0, r_K=0.786` 95% UB moves from `27.2%` (zero bias) to `30.3% / 33.1% / 35.1%` (constant optimistic/baseline/conservative bias; `p_Wilks = 0.326 / 0.251 / 0.203`) and `29.1% / 30.9% / 34.3%` ($f_E$-dependent nonlinear MC bias; bias shrinks with $f_E$ as whistler $\delta\tilde{b}^2$ lowers clipping probability). High-$\beta$ `60°` VM remains unconstrained across all bias levels; `beta=1.96, 70°` widens to `74.9%–86.6%`.
2. **Comparison to Chen et al. (2013) & consistent degeneracy range (Rev-2 Point 2):**
   - Stated explicitly beside the headline bound (`proof.md` §7.2, `README.md`, issue body) that Chen et al. (2013) (`arXiv:1305.2950v1`, p. 3, col. 1) already say informally that whistler energy *"cannot generally be more than a few per cent"* and that our conditional bounds are much weaker.
   - Replaced the stale `5–15%` phrase in `proof.md` and the issue body with our actual bound range (`27.2%–35.1%` cold/quasi-parallel through `67.5%–86.6%` oblique up to unconstrained/`>100%`).
3. **Cold-ion $\exp(-1/\beta_i)$ included directly at $x_{\mathrm{Chen}}$ & factor-of-2 convention neutrality (Rev-2 Point 3):**
   - Linearized the exact $3\times 3$ determinant directly around the cold-ion real root $W_r^2 = (K_z^2+1)(K^2+1)$ in SymPy (`sympy_identities_ok = 18`), verifying `x_r^2 - x_Chen^2 = (K_p^2 + 2 K_z^2 + 1)/(beta_i K^2) -> 1/beta_i` and `lim_{K_p->oo} gam_amp/omega_r = -sqrt(pi)*beta_i^-1*x_r*exp(-x_r^2) ~ -sqrt(pi)*beta_i^-1*x_Chen*exp(-x_Chen^2 - 1/beta_i)`.
   - Added 80-dps Arb balls and half-ULP rounding checks (`arb_80dps_certs_ok = 18`, `arb_rounded_containment_ok = 41`): `-0.023885400` (`-sqrt(pi)*2*e^-5`), `-0.026704689` (`-sqrt(pi)*sqrt(5)*e^-5`), ratios `5.4366` and `4.8626`.
   - Removed all claims calling the printed factor of 2 an "error" or "correction" (because `arXiv:1305.2950v1` does not state whether $\gamma$ denotes amplitude or power damping).
   - Expanded `tamper_test.py` from `26/26` to `29/29` (adding bias-adjusted headline UB, cold-ion `x_r^2 - x_Chen^2`, and Arb `damp_xc_exp_inv_bi1` checks).
   - Re-ran compute, gate, and fresh remote `clean-clone` replay on dedicated Slurm CPU nodes.
