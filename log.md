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
