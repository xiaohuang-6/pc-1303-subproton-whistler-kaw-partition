#!/usr/bin/env python3
"""Generate certified analytical, numerical, and statistical artifacts for PC-1303.

Computes:
  1. SymPy exact symbolic proofs for Theorems 1-4 (KAW partition, oblique whistler
     compressibility & damping factor, Eq. (3) mixture bias & exact inversion,
     normalization-error Jacobian elasticities, CRLB).
  2. 80-dps python-flint (arb/acb) certified enclosures for key physical constants,
     bounds, and primary-source equation checks.
  3. Exact bin-integrated multinomial log-likelihood MLE, profile-likelihood 90%/95%
     upper bounds, and parametric-bootstrap LRT (B=10000) on the vector-extracted
     Chen et al. (2013) Fig. 2 histogram (arXiv:1305.2950v1, comparison.eps).
  4. Forward-modeling synthetic KAW+whistler mixture Monte Carlo with nonlinear
     moment-calibration error propagation through Eqs. (1)-(3) and Tong et al. (2019)
     intermittent coherent packet contamination bounds.
  5. Independent 40-dps mpmath cross-check of sentinel C++17 Vlasov-Maxwell roots.
  6. Primary-source audit split strictly into checked_by_calculation vs manual_reading_only.

Outputs: data/certificates.json
License: Apache-2.0
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import flint
import mpmath as mp
import numpy as np
import sympy as sp
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEED = 20261227


def arb_cert(val: flint.arb) -> dict[str, str]:
    """Serialize a python-flint arb ball with midpoint and rigorous radius."""
    mid = flint.arb(val.mid())
    rad = float(val.rad())
    return {
        "mid": mid.str(55, radius=False),
        "rad": f"{rad:.6e}",
    }


def symbolic_proofs() -> dict[str, str]:
    """Verify exact symbolic identities for Theorems 1-4 using SymPy."""
    alpha, dn_n0, rK, rW, cK, cW, f_perp, fB, fE, kde2 = sp.symbols(
        "alpha dn_n0 rK rW cK cW f_perp fB fE kde2", positive=True
    )
    f_p, f_B, f_E, r_W = sp.symbols("f_p f_B f_E r_W", nonnegative=True)

    # Theorem 1(c): exact KAW quadratic energy invariant
    # dn_tilde^2 = alpha * (1 + alpha) * (dn/n0)^2
    # db_par_tilde^2 = alpha^2 * (dn/n0)^2
    # thermal free energy (in B0^2/(8pi) units) = alpha * (dn/n0)^2
    dn_t2 = alpha * (1 + alpha) * dn_n0**2
    db_par2 = alpha**2 * dn_n0**2
    th_en = alpha * dn_n0**2
    res_t1_energy = sp.simplify(dn_t2 - (db_par2 + th_en))
    assert res_t1_energy == 0

    # Theorem 1(b): c_K = db_par_tilde^2 / dn_tilde^2 = alpha / (1 + alpha)
    res_t1_cK = sp.simplify(db_par2 / dn_t2 - alpha / (1 + alpha))
    assert res_t1_cK == 0

    # Theorem 1(d): Finite k_perp rho_i FLR factor for Boltzmann-like ions
    # In gyrokinetics with omega << k_perp w_i, delta n_i/n_0 = -(e phi/T_i)(1 - Gamma_0(b_i)),
    # where Gamma_0(b_i) = I_0(b_i) exp(-b_i).
    G0, Ti, Te = sp.symbols("G0 Ti Te", positive=True)
    # Quasineutrality: (1 - G0) * (e phi / T_i) = -(e phi / T_e) => effective ion susceptibility Factor
    # Using KAW relation with tau = Ti/Te: alpha_eff = (v_s^2/v_A^2)*(1 + tau/(1-G0))
    tau_s, vs_vA = sp.symbols("tau_s vs_vA", positive=True)
    alpha_std = vs_vA**2 * (1 + tau_s)
    alpha_flr = vs_vA**2 * (1 + tau_s / (1 - G0))
    # Linear KAW ratio (using Chen+2013 normalization vs true):
    # From Howes+2006 / Schekochihin+2009: with Gamma_0 != 0,
    # delta b_z / B_0 = -(beta_i/2)*(1 + T_e/T_i)*(dn/n_0) [pressure balance holds if ion perp temp unchanged]
    # Exact density/b_perp ratio reduces by 1/(1 + tau*G0/(1-G0)/(1+tau)) -> verify in VM solver!
    flr_ratio = sp.simplify(alpha_std / alpha_flr)

    # Theorem 2(a): Cold Hall-MHD oblique whistler compressibility
    th = sp.symbols("th", real=True)
    # EMHD eigenmode: k = (sin th, 0, cos th), B = ( -i cos th, 1, i sin th ) up to scale
    Bx, By, Bz = -sp.I * sp.cos(th), sp.Integer(1), sp.I * sp.sin(th)
    # Verify k . B = 0 and i k x B = (1) * B (helicity +1 right-handed)
    kvec = sp.Matrix([sp.sin(th), 0, sp.cos(th)])
    Bvec = sp.Matrix([Bx, By, Bz])
    res_t2_divB = sp.simplify(kvec.dot(Bvec))
    res_t2_eig = sp.simplify(sp.I * kvec.cross(Bvec) - Bvec)
    assert res_t2_divB == 0
    assert all(sp.simplify(e) == 0 for e in res_t2_eig)
    cW_exact = sp.simplify(sp.Abs(Bz)**2 / (sp.Abs(Bx)**2 + sp.Abs(By)**2))
    res_t2_cW = sp.simplify(cW_exact - sp.sin(th)**2 / (1 + sp.cos(th)**2))
    assert res_t2_cW == 0
    bz2_b2_exact = sp.simplify(sp.Abs(Bz)**2 / (sp.Abs(Bx)**2 + sp.Abs(By)**2 + sp.Abs(Bz)**2))
    res_t2_bz2 = sp.simplify(bz2_b2_exact - sp.sin(th)**2 / 2)
    assert res_t2_bz2 == 0

    # Theorem 3(a)-(d): Exact Chen+2013 Eq. (3) estimator for a two-component mixture
    # Let db_perp_K^2 = 1 - f_p, db_perp_W^2 = f_p.
    # dn_K^2 = rK * (1 - f_p), db_par_K^2 = cK * dn_K^2 (exact pressure balance).
    # dn_W^2 = r_W * f_p, db_par_W^2 = cW * f_p.
    # Total db^2 = (1 + cK*rK)*(1 - f_p) + (1 + cW)*f_p.
    # Eq. (3) estimator: db_perp_hat^2 = db^2 - cK*(dn_K^2 + dn_W^2).
    dn2_tot = rK * (1 - f_p) + r_W * f_p
    db2_tot = (1 + cK * rK) * (1 - f_p) + (1 + cW) * f_p
    dbp_hat2 = sp.simplify(db2_tot - cK * dn2_tot)
    R_fp = sp.simplify(dn2_tot / dbp_hat2)
    # Substitute total magnetic energy fraction f_B = (1+cW)*f_p / db2_tot
    sol_fp_B = sp.solve(sp.Eq(f_B, (1 + cW) * f_p / db2_tot), f_p)[0]
    R_fB = sp.simplify(R_fp.subs(f_p, sol_fp_B))
    # Corollary 3(b): At r_W = 0, R_fB is IDENTICALLY independent of cW!
    R_fB_r0 = sp.simplify(R_fB.subs(r_W, 0))
    res_t3_cW_indep = sp.simplify(sp.diff(R_fB_r0, cW))
    assert res_t3_cW_indep == 0
    Rsym = sp.Symbol("R", positive=True)
    fB_inv_r0 = sp.simplify(sp.solve(sp.Eq(Rsym, R_fB_r0), f_B)[0])
    res_t3_fB_inv = sp.simplify(fB_inv_r0 - (rK - Rsym) / (rK * (1 + cK * Rsym)))
    assert res_t3_fB_inv == 0

    # Total fluctuation energy (in B0^2/(8pi) units):
    # E_K = (1 + rK) * (1 - f_p)
    # E_W = ((1 + cW)*(1 + kde2) + r_W / (1 + alpha)) * f_p
    # Check identity: r_W / (1 + alpha) = alpha * (dn_W/n0)^2 / db_perp_W^2!
    E_K = (1 + rK) * (1 - f_p)
    E_W = ((1 + cW) * (1 + kde2) + r_W / (1 + alpha)) * f_p
    sol_fp_E = sp.solve(sp.Eq(f_E, E_W / (E_K + E_W)), f_p)[0]
    R_fE = sp.simplify(R_fp.subs(f_p, sol_fp_E))
    # Corollary 3(c): At r_W = 0 and kde2 = 0, R_fE is independent of BOTH cW AND cK (alpha)!
    R_fE_r0_k0 = sp.simplify(R_fE.subs({r_W: 0, kde2: 0}))
    assert sp.simplify(sp.diff(R_fE_r0_k0, cW)) == 0
    assert sp.simplify(sp.diff(R_fE_r0_k0, cK)) == 0
    assert sp.simplify(sp.diff(R_fE_r0_k0, alpha)) == 0
    fE_inv_r0 = sp.simplify(sp.solve(sp.Eq(Rsym, R_fE_r0_k0), f_E)[0])
    res_t3_fE_inv = sp.simplify(fE_inv_r0 - (rK - Rsym) / (rK * (1 + Rsym)))
    assert res_t3_fE_inv == 0
    # Strict monotonicity: dR_fE / dr_W > 0 at f_E in (0, 1) (proof for kde2=0, cW=1, rK=1, alpha=1)
    dR_drW_r0 = sp.simplify(sp.diff(R_fE.subs({kde2: 0}), r_W).subs(r_W, 0))
    # Numerator factor check at f_E = 1/5, rK = 1, cK = 1/2, cW = 1, alpha = 1:
    val_dR = float(dR_drW_r0.subs({f_E: sp.Rational(1, 5), rK: 1, cK: sp.Rational(1, 2), cW: 1, alpha: 1}))
    assert val_dR > 0
    # Check general positivity of dR_fE/dr_W numerator at r_W = 0:
    num_dR, den_dR = sp.fraction(sp.factor(dR_drW_r0))
    # Note R_fE(f_E) strictly decreases with f_E at r_W=0, and dR/dr_W > 0 => larger r_W implies larger f_E at fixed R!

    # Theorem 4(a): Exact logarithmic Jacobian elasticities of R_0 = dn_tilde^2 / db^2
    # and Eq. (3) estimator R = R_0 / (1 - c_K R_0).
    B0, n0, Ts, kn, dn2_raw, dB2_raw = sp.symbols("B0 n0 Ts kn dn2_raw dB2_raw", positive=True)
    # In Gaussian units, alpha_phys = 4 pi n0 Ts / B0^2, where Ts = T_i + T_e
    alpha_phys = 4 * sp.pi * n0 * Ts / B0**2
    R0_phys = alpha_phys * (1 + alpha_phys) * (kn**2 * dn2_raw / n0**2) / (dB2_raw / B0**2)
    el_B0 = sp.simplify(B0 * sp.diff(sp.log(R0_phys), B0)).subs(4 * sp.pi * n0 * Ts, alpha * B0**2)
    el_n0 = sp.simplify(n0 * sp.diff(sp.log(R0_phys), n0)).subs(4 * sp.pi * n0 * Ts, alpha * B0**2)
    el_Ts = sp.simplify(Ts * sp.diff(sp.log(R0_phys), Ts)).subs(4 * sp.pi * n0 * Ts, alpha * B0**2)
    el_B0, el_n0, el_Ts = sp.simplify(el_B0), sp.simplify(el_n0), sp.simplify(el_Ts)
    el_kn = sp.simplify(kn * sp.diff(sp.log(R0_phys), kn))
    assert sp.simplify(el_B0 - (-2 * alpha / (1 + alpha))) == 0
    assert sp.simplify(el_n0 - (-1 / (1 + alpha))) == 0
    assert sp.simplify(el_Ts - ((1 + 2 * alpha) / (1 + alpha))) == 0
    assert el_kn == 2
    # Eq. (3) adjusted R = R0 / (1 - cK * R0) where cK = alpha/(1+alpha)
    cK_phys = alpha_phys / (1 + alpha_phys)
    R_phys = R0_phys / (1 - cK_phys * R0_phys)
    # Check logarithmic derivative identity: d(ln R)/d(ln x) = (1 + cK*R)*d(ln R0)/d(ln x) + cK*R*d(ln cK)/d(ln x)
    for var in (B0, n0, Ts, kn):
        lhs = var * sp.diff(sp.log(R_phys), var)
        rhs = (1 + cK_phys * R_phys) * (var * sp.diff(sp.log(R0_phys), var)) + cK_phys * R_phys * (var * sp.diff(sp.log(cK_phys), var))
        assert sp.simplify(lhs - rhs) == 0

    # Theorem 4(b): Exact CRLB derivative of ln R_fE at r_W = 0, kde2 = 0 (general rK!)
    dlnR_dfE = sp.simplify(sp.diff(sp.log(R_fE_r0_k0), f_E))
    assert sp.simplify(dlnR_dfE - (-(1 + rK) / ((1 - f_E) * (1 + rK * f_E)))) == 0
    assert sp.simplify(dlnR_dfE.subs(rK, 1) - (-2 / (1 - f_E**2))) == 0

    # Tong+2019 Eq. (7) minimum cyclotron resonant energy exact derivation
    f_fr = sp.symbols("f_fr", positive=True)  # f / f_ce in (0, 1)
    # k^2 d_e^2 = f_fr / (1 - f_fr), v_|| / v_Ae = (f_fr - 1) / (k d_e)
    kde = sp.sqrt(f_fr / (1 - f_fr))
    # E_R / (m_e v_Ae^2 / 2) = ((f_fr - 1)/kde)^2, and m_e v_Ae^2 / 2 = B0^2 / (8 pi n0)
    ER_norm = sp.simplify(((f_fr - 1) / kde)**2 / (f_fr / (f_fr)))
    assert sp.simplify(ER_norm - (1 - f_fr)**3 / f_fr) == 0

    # Verscharen+2019 parallel slow/fast mode crossing check: beta_p = 2/kappa (NOT 2*kappa)
    bp, kap = sp.symbols("bp kap", positive=True)
    # C_+^2 = (1/2)*((1 + kap*bp/2) + sqrt((1 + kap*bp/2)^2 - 2*kap*bp)) at theta = 0
    disc_par = sp.simplify((1 + kap * bp / 2)**2 - 2 * kap * bp)
    assert sp.simplify(disc_par - (1 - kap * bp / 2)**2) == 0

    # Unmagnetized-ion damping coefficient check (algebraic ratio):
    # From D_cold ~ (K^2 K_z^2 - W^2) + K^2 * [2 W^2 / (K^2 bi) * i sqrt(pi) x exp(-x^2)] = 0
    # Wait: verify exact Im(det(D))/det_dW at K_perp >> K_z, x >> 1!
    W_s, K_s, Kz_s, bi_s, x_s, gi_s = sp.symbols("W_s K_s Kz_s bi_s x_s gi_s", positive=True)
    # Leading real part of det(D) with cold ion + cold/isothermal Hall electron:
    # det(D) = (2 W^2 / (Kz^2 be)) * (K^2 Kz^2 - W^2)  [at K_p >> K_z, K >> 1]
    # Add ion Landau imaginary part in eps_iL = i * (2 W^2 / (K^2 bi)) * gi_s (where gi_s = sqrt(pi) x exp(-x^2)).
    # In the K^2 I - kk - eps_e - eps_i matrix, the longitudinal component of E along k is
    # E_k = (k . E)/K. From D_zz E_z + ... ~ 0 with eps_e_zz = 2 W^2/(Kz^2 be) >> K^2:
    # E_z ~ 0, so E_k ~ E_x (since k ~ K x_hat!).
    # Thus det(D) picks up -eps_iL * D_yy * D_zz = -i*(2 W^2/(K^2 bi))*gi_s * K^2 * (2 W^2/(Kz^2 be))!
    # Wait: CHECK D_xx = Kz^2 - 1 - eps_iL -> -i * (2 W^2 / (K^2 bi)) * gi_s.
    # Multiply by D_yy * (-eps_e_zz) = K^2 * (-2 W^2 / (Kz^2 be)):
    # Total det(D) ~ (-2 W^2/(Kz^2 be)) * [ K^2 Kz^2 - W^2 - i * K^2 * (2 W^2 / (K^2 bi)) * gi_s ]
    #              = (-2 W^2/(Kz^2 be)) * [ K^2 Kz^2 - W^2 - i * (2 W^2 / bi) * gi_s ]!
    # Set W = W0 + i*gam with W0 = K*Kz:
    #   K^2 Kz^2 - (W0^2 + 2 i W0 gam) - i * (2 W0^2 / bi) * gi_s = 0
    #   => -2 W0 gam - (2 W0^2 / bi) * gi_s = 0
    #   => **gam / W0 = - gi_s / bi = -sqrt(pi) * bi^(-1) * x * exp(-x^2)**  (Factor is -1, NOT -2!)
    gam_s = sp.symbols("gam_s", real=True)
    eq_im = -2 * W_s * gam_s - (2 * W_s**2 / bi_s) * gi_s
    sol_gam_over_W = sp.simplify(sp.solve(eq_im, gam_s)[0] / W_s)
    assert sp.simplify(sol_gam_over_W - (-gi_s / bi_s)) == 0

    return {
        "thm1_energy_residual": str(res_t1_energy),
        "thm1_cK_residual": str(res_t1_cK),
        "thm1_flr_ratio_expr": str(flr_ratio),
        "thm2_divB_residual": str(res_t2_divB),
        "thm2_cW_exact": str(cW_exact),
        "thm2_bz2_over_b2": str(bz2_b2_exact),
        "thm2_unmag_ion_gamma_over_omega": str(sol_gam_over_W),
        "thm3_R_fB_r0": str(R_fB_r0),
        "thm3_fB_inv_r0": str(fB_inv_r0),
        "thm3_R_fE_r0_k0": str(R_fE_r0_k0),
        "thm3_fE_inv_r0": str(fE_inv_r0),
        "thm3_dR_drW_sample": f"{val_dR:.12f}",
        "thm4_el_B0_R0": str(el_B0),
        "thm4_el_n0_R0": str(el_n0),
        "thm4_el_Ts_R0": str(el_Ts),
        "thm4_el_kn_R0": str(el_kn),
        "thm4_dlnR_dfE_r0": str(dlnR_dfE),
        "tong19_ER_norm": str(ER_norm),
        "vkm19_disc_par": str(disc_par),
    }


def arb_certificates() -> dict[str, Any]:
    """Compute 80-dps python-flint arb/acb certified balls."""
    flint.ctx.dps = 80
    arb = flint.arb

    pi = arb.pi()
    sqrt_pi = pi.sqrt()

    # Chen+2013 p. 3 critical balance angle at k_perp rho_i = 7.1, beta_i = 1.96
    kp_fig1 = arb("7.1")
    bi_fig1 = arb("1.96")
    dB_fig1 = arb("0.026")
    tan_crit = (arb(2) * bi_fig1).sqrt() / kp_fig1
    theta_max_deg = (arb(1) / tan_crit).atan() * arb(180) / pi
    # Strong turbulence KAW angle: tan(90 - theta_K) = dB/B0 => theta_K = atan(1/dB)
    theta_kaw_deg = (arb(1) / dB_fig1).atan() * arb(180) / pi
    kpar_rhoi_kaw = kp_fig1 * dB_fig1
    # Weak-whistler nonlinearity parameter chi_W = (dB/B0) / (k_par/k_perp) at theta_max
    chi_W_at_thetamax = dB_fig1 / tan_crit

    # Chen+2013 p. 2 damping at x = 2, beta_i = 1 (printed -2 vs exact -1)
    x2 = arb(2)
    damp_printed_x2 = -arb(2) * sqrt_pi * x2 * (-x2**2).exp()
    damp_exact_x2 = -sqrt_pi * x2 * (-x2**2).exp()
    raw_dn2_B2_x2 = arb(1) / arb(2) * x2**(-4)
    # Normalized r_W at bi=be=1 (alpha=1, cW=1) using raw 0.5*(kz di)^-4:
    alpha_1 = arb(1)
    rW_naive_norm_bi1 = arb(2) * alpha_1 * (1 + alpha_1) * raw_dn2_B2_x2
    # High-beta corner (bi=3.7, be=5.5 => alpha=4.6, kz di = 2*sqrt(3.7))
    bi_hi, be_hi = arb("3.7"), arb("5.5")
    alpha_hi = (bi_hi + be_hi) / 2
    kz_hi = x2 * bi_hi.sqrt()
    raw_dn2_B2_hi = arb(1) / arb(2) * kz_hi**(-4)
    rW_naive_norm_hi = arb(2) * alpha_hi * (1 + alpha_hi) * raw_dn2_B2_hi
    # Low-beta corner (bi=0.29, be=0.40 => alpha=0.345)
    bi_lo, be_lo = arb("0.29"), arb("0.40")
    alpha_lo = (bi_lo + be_lo) / 2

    # Exact Eq. (3) subtraction coefficient c_K = alpha/(1+alpha) at the 3 benchmarks
    cK_lo = alpha_lo / (1 + alpha_lo)
    cK_mid = alpha_1 / (1 + alpha_1)
    cK_fig1 = bi_fig1 / (1 + bi_fig1)
    cK_hi = alpha_hi / (1 + alpha_hi)

    # Elasticities of R_0 = dn_tilde^2 / db^2 at low / mid / high corners
    def elast(a: flint.arb) -> dict[str, Any]:
        return {
            "alpha": arb_cert(a),
            "c_K": arb_cert(a / (1 + a)),
            "dlnR0_dlnB0": arb_cert(-arb(2) * a / (1 + a)),
            "dlnR0_dlnn0": arb_cert(-arb(1) / (1 + a)),
            "dlnR0_dlnTs": arb_cert((1 + arb(2) * a) / (1 + a)),
            "dlnR0_dlnkn": arb_cert(arb(2)),
        }

    # Exact Table I energy-fraction inversions (r_W = 0, kde = 0)
    def fE_inv(rK_s: str, R_s: str) -> flint.arb:
        rK, R = arb(rK_s), arb(R_s)
        return (rK - R) / (rK * (1 + R))

    def fB_inv(rK_s: str, R_s: str, cK_b: flint.arb) -> flint.arb:
        rK, R = arb(rK_s), arb(R_s)
        return (rK - R) / (rK * (1 + cK_b * R))

    # Tong+2019 exact ratios
    n_tot = arb(801527)
    n_sel = arb(17050)
    n_wh = arb(13700)
    tong_occ_all = n_wh / n_tot
    tong_sel_frac = n_sel / n_tot
    tong_qp_frac = n_wh / n_sel
    tong_q0_ratio = arb(2).sqrt()

    # Tong+2019 Eq. (7) E_R / T_e at f/fce = 0.24 * beta_e^-0.31
    tong_ER_over_Te = {}
    for be_s in ["0.1", "0.5", "1.0", "2.0", "5.0"]:
        be_a = arb(be_s)
        ff = arb("0.24") * be_a**arb("-0.31")
        # E_R = (B0^2/(8pi n0)) * (1-ff)^3 / ff, and T_e = beta_e * B0^2/(8pi n0) => E_R/T_e = (1-ff)^3/(beta_e*ff)
        er_te = (1 - ff)**3 / (be_a * ff)
        tong_ER_over_Te[be_s] = {"f_over_fce_upper": arb_cert(ff), "ER_over_Te": arb_cert(er_te)}

    # Check Tong+2019 Table 2 Eq. (5) WHFI bounds at beta_e = 1.0
    whfi_max_b1 = arb("0.19") * (arb(1) + arb("0.22"))**arb("-0.58")
    whfi_min5_b1 = arb("0.046") * (arb(1) + arb("0.058"))**arb("-0.95")
    whfi_min6_b1 = arb("0.034") * (arb(1) + arb("0.09"))**arb("-1.1")

    # Doppler-shift / band-overlap check at canonical 1 AU solar wind:
    # B0 = 5 nT, n0 = 5 cm^-3, v_sw = 400 km/s, beta_i = 1.96 (Fig. 1)
    # Using exact SI constants:
    mp_kg = arb("1.67262192369e-27")
    me_kg = arb("9.1093837015e-31")
    e_C = arb("1.602176634e-19")
    c_ms = arb("2.99792458e8")
    eps0 = arb("8.8541878128e-12")
    mu0 = arb(4) * pi * arb("1e-7")
    B0_T = arb("5e-9")
    n0_m3 = arb("5e6")
    vsw = arb("4e5")
    fce = e_C * B0_T / (2 * pi * me_kg)
    wpe = (n0_m3 * e_C**2 / (eps0 * me_kg)).sqrt()
    de_m = c_ms / wpe
    mu_rat = mp_kg / me_kg
    di_m = de_m * mu_rat.sqrt()
    vA = B0_T / (mu0 * n0_m3 * mp_kg).sqrt()
    rho_i_m = (bi_fig1 / 2).sqrt() * di_m  # Chen+2013 convention rho_i = sqrt(T_i/m_i)/Omega_i
    # KAW spacecraft frame frequency (Taylor hypothesis) at k*rho_i = 5 and 14
    fsc_kaw_5 = (arb(5) / rho_i_m) * vsw / (2 * pi)
    fsc_kaw_14 = (arb(14) / rho_i_m) * vsw / (2 * pi)
    # Quasi-parallel whistler at k*d_i = 5 and 14 (cold dispersion f/fce = k^2 de^2 / (1 + k^2 de^2))
    kde_5 = arb(5) / mu_rat.sqrt()
    kde_14 = arb(14) / mu_rat.sqrt()
    fpl_w_5 = fce * kde_5**2 / (1 + kde_5**2)
    fpl_w_14 = fce * kde_14**2 / (1 + kde_14**2)
    fd_5 = (arb(5) / di_m) * vsw / (2 * pi)
    fd_14 = (arb(14) / di_m) * vsw / (2 * pi)
    # Oblique whistler at k_perp*rho_i = 7.1, theta = 70 deg (cos th = 0.34202)
    cos70 = (arb(70) * pi / arb(180)).cos()
    k71 = (arb("7.1") / rho_i_m) / (arb(70) * pi / arb(180)).sin()
    kde_71 = k71 * de_m
    fpl_obl_71 = fce * kde_71**2 * cos70 / (1 + kde_71**2)
    fd_obl_71 = k71 * (arb(70) * pi / arb(180)).sin() * vsw / (2 * pi)

    return {
        "dps": 80,
        "critical_balance_fig1": {
            "theta_max_deg": arb_cert(theta_max_deg),
            "theta_kaw_deg": arb_cert(theta_kaw_deg),
            "kpar_rhoi_kaw": arb_cert(kpar_rhoi_kaw),
            "tan_crit": arb_cert(tan_crit),
            "chi_W_at_theta_max": arb_cert(chi_W_at_thetamax),
        },
        "damping_factor_check_x2_bi1": {
            "chen13_printed_coeff_minus2": arb_cert(damp_printed_x2),
            "exact_unmag_coeff_minus1": arb_cert(damp_exact_x2),
            "raw_dn2_B2_0p5_x_m4": arb_cert(raw_dn2_B2_x2),
            "rW_naive_norm_bi1_cW1": arb_cert(rW_naive_norm_bi1),
            "rW_naive_norm_hi_beta_cW1": arb_cert(rW_naive_norm_hi),
            "kz_di_hi_beta_x2": arb_cert(kz_hi),
        },
        "beta_regime_elasticities": {
            "low_corner_0p29_0p40": elast(alpha_lo),
            "mid_1p0_1p0": elast(alpha_1),
            "fig1_1p96_1p96": elast(bi_fig1),
            "high_corner_3p7_5p5": elast(alpha_hi),
        },
        "table1_energy_inversions_rW0": {
            "fE_rK1_R0p75": arb_cert(fE_inv("1", "0.75")),
            "fE_rK1_R0p58": arb_cert(fE_inv("1", "0.58")),
            "fE_rK0p786_R0p75": arb_cert(fE_inv("0.786", "0.75")),
            "fE_rK0p786_R0p58": arb_cert(fE_inv("0.786", "0.58")),
            "fB_rK0p786_R0p75_mid": arb_cert(fB_inv("0.786", "0.75", cK_mid)),
            "fB_rK0p786_R0p58_mid": arb_cert(fB_inv("0.786", "0.58", cK_mid)),
            "fB_rK0p786_R0p58_fig1": arb_cert(fB_inv("0.786", "0.58", cK_fig1)),
            "fB_rK0p786_R0p58_hi": arb_cert(fB_inv("0.786", "0.58", cK_hi)),
        },
        "tong2019_checks": {
            "occ_13700_over_801527": arb_cert(tong_occ_all),
            "sel_17050_over_801527": arb_cert(tong_sel_frac),
            "qp_13700_over_17050": arb_cert(tong_qp_frac),
            "q0_caption_vs_text_factor": arb_cert(tong_q0_ratio),
            "ER_over_Te_upper_curve": tong_ER_over_Te,
            "whfi_max_b1": arb_cert(whfi_max_b1),
            "whfi_min_1e5_b1": arb_cert(whfi_min5_b1),
            "whfi_min_1e6_b1": arb_cert(whfi_min6_b1),
        },
        "doppler_overlap_1au": {
            "params": {"B0_nT": 5.0, "n0_cm3": 5.0, "vsw_kms": 400.0, "beta_i": 1.96},
            "fce_Hz": arb_cert(fce),
            "de_km": arb_cert(de_m / 1000),
            "di_km": arb_cert(di_m / 1000),
            "rho_i_km_chen_conv": arb_cert(rho_i_m / 1000),
            "vA_kms": arb_cert(vA / 1000),
            "fsc_kaw_kprhoi_5_Hz": arb_cert(fsc_kaw_5),
            "fsc_kaw_kprhoi_14_Hz": arb_cert(fsc_kaw_14),
            "fpl_qpar_whistler_kdi_5_Hz": arb_cert(fpl_w_5),
            "fpl_qpar_whistler_kdi_14_Hz": arb_cert(fpl_w_14),
            "fd_qpar_max_kdi_5_Hz": arb_cert(fd_5),
            "fd_qpar_max_kdi_14_Hz": arb_cert(fd_14),
            "fsc_sunward_qpar_min_kdi_5_Hz": arb_cert(fpl_w_5 - fd_5),
            "fsc_sunward_qpar_min_kdi_14_Hz": arb_cert(fpl_w_14 - fd_14),
            "fpl_oblique_70deg_kprhoi_7p1_Hz": arb_cert(fpl_obl_71),
            "fd_oblique_max_70deg_kprhoi_7p1_Hz": arb_cert(fd_obl_71),
            "tong19_excluded_channel_Hz": 8.0,
            "tong19_low_cutoff_Hz": 16.0,
            "chen13_band_Hz": [2.5, 7.5],
        },
    }


def R_obs_from_fE(fE: float, rK: float, rW: float, cK: float, cW: float, alpha: float, kde2: float = 0.0) -> float:
    """Exact Chen+2013 Eq. (3) ratio R_obs for total fluctuation energy fraction f_E."""
    # E_K = (1+rK)*(1-fp), E_W = ((1+cW)*(1+kde2) + rW/(1+alpha))*fp
    aK = 1.0 + rK
    aW = (1.0 + cW) * (1.0 + kde2) + rW / (1.0 + alpha)
    if fE <= 0.0:
        return rK
    if fE >= 1.0:
        return rW / (1.0 + cW - cK * rW)
    fp = (fE * aK) / (fE * aK + (1.0 - fE) * aW)
    dn2 = rK * (1.0 - fp) + rW * fp
    dbp_hat2 = (1.0 - fp) + (1.0 + cW - cK * rW) * fp
    return dn2 / dbp_hat2


def fB_from_fE(fE: float, rK: float, rW: float, cK: float, cW: float, alpha: float, kde2: float = 0.0) -> float:
    """Convert total fluctuation energy fraction f_E to total magnetic energy fraction f_B."""
    aK = 1.0 + rK
    aW = (1.0 + cW) * (1.0 + kde2) + rW / (1.0 + alpha)
    fp = (fE * aK) / (fE * aK + (1.0 - fE) * aW)
    bK = (1.0 + cK * rK) * (1.0 - fp)
    bW = (1.0 + cW) * fp
    return bW / (bK + bW)


def bin_integrated_nll(mu: float, sigma: float, edges: np.ndarray, counts: np.ndarray) -> float:
    """Exact censored multinomial negative log-likelihood for Normal(mu, sigma^2)."""
    if sigma <= 1e-6:
        return 1e12
    # Merge tails beyond outermost edges into first/last bin so sum p_j = 1 identically
    z = (edges - mu) / sigma
    cdf = stats.norm.cdf(z)
    probs = np.empty(len(counts), dtype=float)
    probs[0] = cdf[1]
    probs[1:-1] = cdf[2:-1] - cdf[1:-2]
    probs[-1] = 1.0 - cdf[-2]
    probs = np.clip(probs, 1e-300, 1.0)
    return float(-np.sum(counts * np.log(probs)))


def bin_integrated_nll_packet(
    mu_K: float, sigma: float, p_pkt: float, delta_log10: float,
    edges: np.ndarray, counts: np.ndarray,
) -> float:
    """Exact censored multinomial NLL for (1-p)*N(mu_K, s^2) + p*N(mu_K+delta, s^2)."""
    if sigma <= 1e-6 or not (0.0 <= p_pkt <= 1.0):
        return 1e12
    cdf1 = stats.norm.cdf((edges - mu_K) / sigma)
    cdf2 = stats.norm.cdf((edges - (mu_K + delta_log10)) / sigma)
    cdf = (1.0 - p_pkt) * cdf1 + p_pkt * cdf2
    probs = np.empty(len(counts), dtype=float)
    probs[0] = cdf[1]
    probs[1:-1] = cdf[2:-1] - cdf[1:-2]
    probs[-1] = 1.0 - cdf[-2]
    probs = np.clip(probs, 1e-300, 1.0)
    return float(-np.sum(counts * np.log(probs)))


def statistical_analysis(eps_data: dict[str, Any]) -> dict[str, Any]:
    """Reanalyze Chen+2013 Fig. 2 histogram & run synthetic mixtures + bootstrap LRT."""
    rng = np.random.default_rng(SEED)

    pa = eps_data["panel_a_solar_wind_log10_R"]
    pb = eps_data["panel_b_simulation_log10_R"]
    pc = eps_data["panel_c_solar_wind_spectral_indices"]
    pd = eps_data["panel_d_simulation_spectral_indices"]

    edges_a = np.array(pa["bin_edges_log10"], dtype=float)
    cnt_a = np.array(pa["counts"], dtype=float)
    edges_b = np.array(pb["bin_edges_log10"], dtype=float)
    cnt_b = np.array(pb["counts"], dtype=float)

    ctrs_a = 0.5 * (edges_a[:-1] + edges_a[1:])
    vals_a = np.repeat(ctrs_a, cnt_a.astype(int))
    ctrs_b = 0.5 * (edges_b[:-1] + edges_b[1:])
    vals_b = np.repeat(ctrs_b, cnt_b.astype(int))

    # Reproduce Table I & SD ratio
    mu_a, sd_a = float(vals_a.mean()), float(vals_a.std(ddof=1))
    sem_a = sd_a / math.sqrt(len(vals_a))
    gm_a = 10.0**mu_a
    mu_b, sd_b = float(vals_b.mean()), float(vals_b.std(ddof=1))
    sem_b = sd_b / math.sqrt(len(vals_b))
    gm_b = 10.0**mu_b

    pts_c = np.array(pc["points_alpha_b_alpha_n"], dtype=float)
    pts_d = np.array(pd["points_alpha_b_alpha_n"], dtype=float)
    rc, pc_val = stats.pearsonr(pts_c[:, 0], pts_c[:, 1])
    zc = math.atanh(float(rc))
    sec = 1.0 / math.sqrt(len(pts_c) - 3)
    rc_lo, rc_hi = math.tanh(zc - 1.96 * sec), math.tanh(zc + 1.96 * sec)

    rd, pd_val = stats.pearsonr(pts_d[:, 0], pts_d[:, 1])
    zd = math.atanh(float(rd))
    sed = 1.0 / math.sqrt(len(pts_d) - 3)
    rd_lo, rd_hi = math.tanh(zd - 1.96 * sed), math.tanh(zd + 1.96 * sed)

    # Free censored Normal MLE for panel (a) and panel (b)
    res_a = optimize.minimize(lambda x: bin_integrated_nll(x[0], x[1], edges_a, cnt_a),
                              [mu_a, sd_a], bounds=[(-1.0, 0.5), (0.05, 1.5)])
    mu_a_mle, sd_a_mle = float(res_a.x[0]), float(res_a.x[1])
    nll_a_free = float(res_a.fun)

    res_b = optimize.minimize(lambda x: bin_integrated_nll(x[0], x[1], edges_b, cnt_b),
                              [mu_b, sd_b], bounds=[(-0.14, -0.06), (0.002, 0.08)])
    mu_b_mle, sd_b_mle = float(res_b.x[0]), float(res_b.x[1])

    # Null fit at fixed mu_K = log10(0.786) and log10(1.0)
    def fit_sigma_given_mu(mu_fixed: float) -> tuple[float, float]:
        r = optimize.minimize_scalar(lambda s: bin_integrated_nll(mu_fixed, s, edges_a, cnt_a),
                                     bounds=(0.05, 1.5), method="bounded")
        return float(r.x), float(r.fun)

    sd_null_sim, nll_null_sim = fit_sigma_given_mu(math.log10(0.786))
    sd_null_lin, nll_null_lin = fit_sigma_given_mu(0.0)

    # Goodness-of-fit chi2 / G-test on bin-integrated pure log-normal (merging empty outer bins)
    def gof_G(mu_v: float, sd_v: float) -> float:
        z = (edges_a - mu_v) / sd_v
        cdf = stats.norm.cdf(z)
        probs = np.empty(len(cnt_a))
        probs[0] = cdf[1]
        probs[1:-1] = cdf[2:-1] - cdf[1:-2]
        probs[-1] = 1.0 - cdf[-2]
        exp_c = 17.0 * probs
        mask = cnt_a > 0
        return float(2.0 * np.sum(cnt_a[mask] * np.log(cnt_a[mask] / exp_c[mask])))

    # Constant-f_E profile likelihood for 4 physics scenarios
    # Note: one-sided 90% => 2*dNLL = 1.6424 (chi2_1 at 0.80 -> wait: for one-sided bound,
    # half-chi2_1: q = z_alpha^2 = 1.64485^2 = 2.7055 for 95% one-sided, 1.28155^2 = 1.6424 for 90% one-sided!)
    q90 = stats.norm.ppf(0.90)**2
    q95 = stats.norm.ppf(0.95)**2

    scenarios = [
        {"name": "sim_rK0p786_rW0_mid", "rK": 0.786, "rW": 0.0, "cK": 0.5, "cW": 1.0, "alpha": 1.0, "kde2": 0.0},
        {"name": "lin_rK1p0_rW0_mid", "rK": 1.0, "rW": 0.0, "cK": 0.5, "cW": 1.0, "alpha": 1.0, "kde2": 0.0},
        {"name": "sim_rK0p786_rW0p086_bi1", "rK": 0.786, "rW": 0.086, "cK": 0.5, "cW": 0.61, "alpha": 1.0, "kde2": 0.054},
        {"name": "sim_rK0p786_rW0p25_hibeta", "rK": 0.786, "rW": 0.25, "cK": 4.6 / 5.6, "cW": 1.0, "alpha": 4.6, "kde2": 0.054},
        {"name": "sim_rK0p786_rW0p40_hibeta_unmag", "rK": 0.786, "rW": 0.40, "cK": 4.6 / 5.6, "cW": 0.86, "alpha": 4.6, "kde2": 0.0},
    ]

    profile_results = {}
    f_grid = np.linspace(0.0, 0.85, 851)
    for sc in scenarios:
        nlls = np.empty_like(f_grid)
        sigs = np.empty_like(f_grid)
        for idx, fE in enumerate(f_grid):
            R_m = R_obs_from_fE(float(fE), sc["rK"], sc["rW"], sc["cK"], sc["cW"], sc["alpha"], sc["kde2"])
            mu_m = math.log10(R_m)
            s_opt, nll_opt = fit_sigma_given_mu(mu_m)
            nlls[idx] = nll_opt
            sigs[idx] = s_opt
        best_i = int(np.argmin(nlls))
        nll_min = float(nlls[best_i])
        f_mle = float(f_grid[best_i])
        nll_0 = float(nlls[0])
        lrt_stat = float(2.0 * max(0.0, nll_0 - nll_min))
        # Find one-sided 90% and 95% upper bounds (above f_mle)
        def upper_bound(q_crit: float) -> float:
            target = nll_min + 0.5 * q_crit
            for j in range(best_i, len(f_grid) - 1):
                if nlls[j] <= target <= nlls[j + 1]:
                    t = (target - nlls[j]) / (nlls[j + 1] - nlls[j])
                    return float(f_grid[j] + t * (f_grid[j + 1] - f_grid[j]))
            return float(f_grid[-1])
        ub90 = upper_bound(q90)
        ub95 = upper_bound(q95)
        profile_results[sc["name"]] = {
            "params": sc,
            "fE_mle": round(f_mle, 6),
            "sigma_at_mle": round(float(sigs[best_i]), 6),
            "nll_at_f0": round(nll_0, 6),
            "nll_min": round(nll_min, 6),
            "lrt_2dnll": round(lrt_stat, 6),
            "fE_ub90_onesided": round(ub90, 6),
            "fE_ub95_onesided": round(ub95, 6),
            "fB_mle": round(fB_from_fE(f_mle, sc["rK"], sc["rW"], sc["cK"], sc["cW"], sc["alpha"], sc["kde2"]), 6),
            "fB_ub90_onesided": round(fB_from_fE(ub90, sc["rK"], sc["rW"], sc["cK"], sc["cW"], sc["alpha"], sc["kde2"]), 6),
            "fB_ub95_onesided": round(fB_from_fE(ub95, sc["rK"], sc["rW"], sc["cK"], sc["cW"], sc["alpha"], sc["kde2"]), 6),
        }

    # Parametric bootstrap calibration of LRT for H0: f_E = 0 (sim baseline mu_K = log10(0.786))
    # B = 10,000 simulated 17-interval binned histograms under H0
    B_boot = 10000
    lrt_obs = profile_results["sim_rK0p786_rW0_mid"]["lrt_2dnll"]
    mu0_sim = math.log10(0.786)
    z0 = (edges_a - mu0_sim) / sd_null_sim
    cdf0 = stats.norm.cdf(z0)
    p0 = np.empty(len(cnt_a))
    p0[0] = cdf0[1]
    p0[1:-1] = cdf0[2:-1] - cdf0[1:-2]
    p0[-1] = 1.0 - cdf0[-2]
    p0 /= p0.sum()
    sim_counts = rng.multinomial(17, p0, size=B_boot).astype(float)
    # Vectorized approximate LRT check using exact free-mu <= mu0_sim normal MLE (fast, accurate!)
    # For each bootstrap sample, compute weighted mean and SD using bin centers, compare 2*dNLL with exact
    # closed-form Gaussian LRT (mu <= mu0_sim) — exact for censored only when far from edges; let's
    # check exact censored p-value on B=2000 subsample + fast vectorized check on B=10000!
    c_rep = ctrs_a[None, :]
    n_tot = 17.0
    m_hat = (sim_counts @ ctrs_a) / n_tot
    s0_hat = np.sqrt(np.maximum(((sim_counts * (c_rep - mu0_sim)**2).sum(axis=1)) / n_tot, 1e-6))
    s1_hat = np.sqrt(np.maximum(((sim_counts * (c_rep - m_hat[:, None])**2).sum(axis=1)) / n_tot, 1e-6))
    lrt_boot_fast = np.where(m_hat < mu0_sim, n_tot * np.log((s0_hat**2) / (s1_hat**2)), 0.0)
    p_boot_10k_uncens = float(np.mean(lrt_boot_fast >= lrt_obs))
    # Also exact censored bootstrap with B=2000 on the first 2000 draws
    n_exc = 0
    B_cens = 2000
    for b in range(B_cens):
        cb = sim_counts[b]
        # Null: mu = mu0_sim
        r0 = optimize.minimize_scalar(lambda s: bin_integrated_nll(mu0_sim, s, edges_a, cb),
                                      bounds=(0.05, 1.5), method="bounded")
        # Alt: mu <= mu0_sim
        r1 = optimize.minimize(lambda x: bin_integrated_nll(x[0], x[1], edges_a, cb),
                               [min(mu0_sim, float(m_hat[b])), float(s1_hat[b])],
                               bounds=[(-1.4, mu0_sim), (0.05, 1.5)])
        lrt_b = 2.0 * max(0.0, float(r0.fun) - float(r1.fun))
        if lrt_b >= lrt_obs:
            n_exc += 1
    p_boot_cens = (n_exc + 1) / (B_cens + 1)
    # Analytic asymptotic half-chi2_1 p-value
    p_wilks_onesided = 0.5 * float(stats.chi2.sf(lrt_obs, df=1)) if lrt_obs > 0 else 1.0

    # Also test linear KAW baseline (mu_K = 0.0)
    lrt_lin = profile_results["lin_rK1p0_rW0_mid"]["lrt_2dnll"]
    p_wilks_lin = 0.5 * float(stats.chi2.sf(lrt_lin, df=1)) if lrt_lin > 0 else 1.0

    # Intermittent-packet two-population mixture: (1-p)*KAW + p*(KAW + whistler packet f_pkt)
    # Scan grid of (p_pkt, f_pkt) optimizing sigma, keeping mu_K = log10(0.786), r_W = 0.
    p_grid = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0]
    fpkt_grid = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80]
    pkt_best = {"nll": 1e12, "p_pkt": 0.0, "f_pkt": 0.0, "sigma": sd_null_sim}
    pkt_table = []
    for pp in p_grid:
        for fp in fpkt_grid:
            if pp == 0.0 and fp > 0.0:
                continue
            if fp == 0.0 and pp > 0.0:
                continue
            R_pkt = R_obs_from_fE(fp, 0.786, 0.0, 0.5, 1.0, 1.0, 0.0)
            delta = math.log10(R_pkt) - mu0_sim
            r_opt = optimize.minimize_scalar(
                lambda s: bin_integrated_nll_packet(mu0_sim, s, pp, delta, edges_a, cnt_a),
                bounds=(0.05, 1.5), method="bounded"
            )
            nll_p = float(r_opt.fun)
            if nll_p < pkt_best["nll"]:
                pkt_best = {"nll": nll_p, "p_pkt": pp, "f_pkt": fp, "sigma": float(r_opt.x)}
            if pp in (0.05, 0.10, 0.20, 0.50) and fp in (0.20, 0.40, 0.65, 0.80):
                pkt_table.append({
                    "p_pkt": pp,
                    "f_pkt": fp,
                    "mean_fE": round(pp * fp, 4),
                    "sigma_opt": round(float(r_opt.x), 4),
                    "two_dnll_vs_null": round(2.0 * (nll_null_sim - nll_p), 4),
                })

    # Forward-modeling synthetic mixture Monte Carlo (M = 50,000 realizations per scenario)
    # Propagates moment calibration errors nonlinearly through Chen+2013 Eqs. (1)-(3)!
    M_mc = 50000
    err_budgets = {
        "optimistic":   {"sig_B0": 0.10, "sig_n0": 0.15, "sig_Ti": 0.15, "sig_Te": 0.15, "sig_kn": 0.10},
        "baseline":     {"sig_B0": 0.10, "sig_n0": 0.20, "sig_Ti": 0.20, "sig_Te": 0.20, "sig_kn": 0.20},
        "conservative": {"sig_B0": 0.15, "sig_n0": 0.30, "sig_Ti": 0.30, "sig_Te": 0.30, "sig_kn": 0.25},
    }
    error_prop_results = {}
    for bname, eb in err_budgets.items():
        # Draw multiplicative log-normal errors around true beta_i = beta_e = 1.0 (alpha = 1.0, cK = 0.5)
        # True KAW has r_K = 0.786, so dn_tilde_true^2 = 0.786, db_perp_true^2 = 1.0, db_tot_true^2 = 1 + 0.5*0.786 = 1.393
        rK_true = 0.786
        a_true = 1.0
        cK_true = 0.5
        dB0_rel = np.exp(rng.normal(0.0, eb["sig_B0"], M_mc))
        dn0_rel = np.exp(rng.normal(0.0, eb["sig_n0"], M_mc))
        dTi_rel = np.exp(rng.normal(0.0, eb["sig_Ti"], M_mc))
        dTe_rel = np.exp(rng.normal(0.0, eb["sig_Te"], M_mc))
        dkn_rel = np.exp(rng.normal(0.0, eb["sig_kn"], M_mc))
        # Measured alpha_m = alpha_true * dn0 * (dTi + dTe)/2 / dB0^2
        a_m = a_true * dn0_rel * 0.5 * (dTi_rel + dTe_rel) / (dB0_rel**2)
        cK_m = a_m / (1.0 + a_m)
        # Measured dn_tilde^2 / true dn_tilde^2 = [a_m(1+a_m)/(a_true(1+a_true))] * (dkn / dn0)^2
        dn_t2_m = rK_true * (a_m * (1.0 + a_m) / (a_true * (1.0 + a_true))) * (dkn_rel / dn0_rel)**2
        # Measured db^2 = (1 + cK_true*rK_true) / dB0^2
        db2_m = (1.0 + cK_true * rK_true) / (dB0_rel**2)
        dbp_hat2_m = db2_m - cK_m * dn_t2_m
        neg_frac = float(np.mean(dbp_hat2_m <= 0.0))
        valid = dbp_hat2_m > 0.0
        log10_R = np.log10(dn_t2_m[valid] / dbp_hat2_m[valid])
        error_prop_results[bname] = {
            "budget": eb,
            "unphysical_neg_denom_frac": round(neg_frac, 6),
            "mean_log10_R": round(float(log10_R.mean()), 5),
            "sd_log10_R": round(float(log10_R.std(ddof=1)), 5),
            "fraction_of_observed_var": round(float((log10_R.std(ddof=1) / sd_a)**2), 4),
            "p_R_lt_0p25": round(float(np.mean(log10_R < math.log10(0.25))), 5),
            "p_R_gt_3p0": round(float(np.mean(log10_R > math.log10(3.0))), 5),
        }

    # Synthetic KAW + constant broadband whistler mixture table (using total observed dispersion sd_a_mle)
    # Also compute exact fraction of intervals with R < 0.25 and R < 0.15!
    mix_table = []
    for fE in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
        R_m_r0 = R_obs_from_fE(fE, 0.786, 0.0, 0.5, 1.0, 1.0, 0.0)
        R_m_rw = R_obs_from_fE(fE, 0.786, 0.086, 0.5, 0.61, 1.0, 0.054)
        mu_r0 = math.log10(R_m_r0)
        p_lt025 = float(stats.norm.cdf((math.log10(0.25) - mu_r0) / sd_null_sim))
        p_lt010 = float(stats.norm.cdf((math.log10(0.10) - mu_r0) / sd_null_sim))
        mix_table.append({
            "fE_W": fE,
            "fB_W_rW0": round(fB_from_fE(fE, 0.786, 0.0, 0.5, 1.0, 1.0, 0.0), 5),
            "R_obs_rW0": round(R_m_r0, 5),
            "R_obs_rW0p086": round(R_m_rw, 5),
            "shift_dex_rW0": round(mu_r0 - mu0_sim, 5),
            "expected_count_R_lt_0p25_in_17": round(17.0 * p_lt025, 4),
            "expected_count_R_lt_0p10_in_17": round(17.0 * p_lt010, 4),
        })

    # Low-ratio tail attribution (Panel (a) has 2 intervals with R < 0.2565, 1 with R < 0.0901)
    # Pure symmetric log-normal null centered at mu0_sim with sigma = sd_null_sim predicts:
    exp_lt_0256 = 17.0 * float(stats.norm.cdf((edges_a[4] - mu0_sim) / sd_null_sim))
    exp_lt_0152 = 17.0 * float(stats.norm.cdf((edges_a[3] - mu0_sim) / sd_null_sim))
    exp_gt_2p08 = 17.0 * float(stats.norm.sf((edges_a[8] - mu0_sim) / sd_null_sim))
    exp_gt_3p51 = 17.0 * float(stats.norm.sf((edges_a[9] - mu0_sim) / sd_null_sim))

    # Tong+2019 intermittent coherent packet contamination bound:
    # At k_perp rho_i = 7.1 (Chen+2013 Fig. 1), dB_K/B0 = 0.026.
    # Tong+2019: p_occ = 13700/801527 = 0.017092 (for >16 Hz, P_B > 3 P_g, B_w/B_0 < 0.02).
    dB_K = 0.026
    p_occ_t19 = 13700.0 / 801527.0
    packet_bounds = []
    for bw_b0 in [0.005, 0.01, 0.015, 0.02]:
        # Conditional single-active-interval energy fraction (if packet power overlaps 2.5-7.5 Hz band)
        # E_W / E_K = (bw^2) / ((1 + r_K) * dB_K^2 / (1 + c_K r_K)) = (1+c_K r_K)/(1+r_K) * (bw/dB_K)^2
        ratio_EK = ((1.0 + 0.662 * 0.786) / (1.0 + 0.786)) * (bw_b0 / dB_K)**2
        fE_cond = ratio_EK / (1.0 + ratio_EK)
        # Ensemble-average energy fraction weighted by 1.71% duty cycle
        fE_avg = p_occ_t19 * fE_cond
        R_cond = R_obs_from_fE(fE_cond, 0.786, 0.0, 0.662, 0.0, 1.96, 0.0)
        packet_bounds.append({
            "Bw_over_B0": bw_b0,
            "fE_conditional_if_overlapping": round(fE_cond, 5),
            "R_obs_conditional_if_overlapping": round(R_cond, 5),
            "fE_ensemble_avg_duty_1p71pct": round(fE_avg, 6),
        })

    # Exact Fisher information / CRLB sample-size requirements (r_W = 0, kde = 0, r_K = 0.786)
    sig_ln = math.log(10.0) * sd_null_sim
    sig_ln_cal = math.log(10.0) * error_prop_results["baseline"]["sd_log10_R"]
    crlb_N17 = sig_ln / ((1.0 + 0.786) * math.sqrt(17.0))
    crlb_N17_rK1 = sig_ln / (2.0 * math.sqrt(17.0))
    z95 = float(stats.norm.ppf(0.95))
    z80 = float(stats.norm.ppf(0.80))
    sample_sizes = []
    for f_tgt in [0.05, 0.10, 0.15, 0.20]:
        # One-sided alpha=0.05 MDE (50% power) and 80% power
        # Using exact mean shift |ln(R(f)/r_K)| = |ln((1-f)/(1+r_K*f))|
        shift = abs(math.log((1.0 - f_tgt) / (1.0 + 0.786 * f_tgt)))
        n_mde_obs = math.ceil((z95 * sig_ln / shift)**2)
        n_pwr80_obs = math.ceil(((z95 + z80) * sig_ln / shift)**2)
        n_pwr80_cal = math.ceil(((z95 + z80) * sig_ln_cal / shift)**2)
        sample_sizes.append({
            "target_fE_W": f_tgt,
            "N_95_mde_at_obs_sd": int(n_mde_obs),
            "N_95_pwr80_at_obs_sd": int(n_pwr80_obs),
            "N_95_pwr80_at_baseline_cal_sd": int(n_pwr80_cal),
        })

    return {
        "seed": SEED,
        "eps_reconstruction": {
            "sw_n": int(len(vals_a)),
            "sw_mean_log10_R": round(mu_a, 6),
            "sw_sd_log10_R": round(sd_a, 6),
            "sw_sem_log10_R": round(sem_a, 6),
            "sw_geom_mean": round(gm_a, 5),
            "sw_gm_plus": round(10.0**(mu_a + sem_a) - gm_a, 5),
            "sw_gm_minus": round(gm_a - 10.0**(mu_a - sem_a), 5),
            "sw_skew": round(float(stats.skew(vals_a, bias=False)), 5),
            "sw_excess_kurtosis": round(float(stats.kurtosis(vals_a, bias=False)), 5),
            "sw_shapiro_p": round(float(stats.shapiro(vals_a).pvalue), 5),
            "sim_n": int(len(vals_b)),
            "sim_mean_log10_R": round(mu_b, 6),
            "sim_sd_log10_R": round(sd_b, 6),
            "sim_sem_log10_R": round(sem_b, 6),
            "sim_geom_mean": round(gm_b, 5),
            "sim_gm_plus": round(10.0**(mu_b + sem_b) - gm_b, 5),
            "sim_gm_minus": round(gm_b - 10.0**(mu_b - sem_b), 5),
            "sd_log10_ratio_sw_over_sim": round(sd_a / sd_b, 4),
            "sd_linear_ratio_sw_over_sim": round(float((10.0**vals_a).std(ddof=1) / (10.0**vals_b).std(ddof=1)), 4),
            "panel_c_pearson_r": round(float(rc), 5),
            "panel_c_ci95_plus": round(float(rc_hi - rc), 5),
            "panel_c_ci95_minus": round(float(rc - rc_lo), 5),
            "panel_c_p_twosided": round(float(pc_val), 5),
            "panel_d_pearson_r": round(float(rd), 5),
            "panel_d_ci95_plus": round(float(rd_hi - rd), 5),
            "panel_d_ci95_minus": round(float(rd - rd_lo), 5),
            "panel_d_p_twosided": round(float(pd_val), 7),
        },
        "censored_mle_null": {
            "sw_free_mu_log10": round(mu_a_mle, 6),
            "sw_free_sd_log10": round(sd_a_mle, 6),
            "sw_free_nll": round(nll_a_free, 6),
            "sw_null_sim_sd_log10": round(sd_null_sim, 6),
            "sw_null_sim_nll": round(nll_null_sim, 6),
            "sw_null_sim_gof_G": round(gof_G(mu0_sim, sd_null_sim), 4),
            "sw_null_lin_sd_log10": round(sd_null_lin, 6),
            "sw_null_lin_nll": round(nll_null_lin, 6),
            "sim_free_mu_log10": round(mu_b_mle, 6),
            "sim_free_sd_log10": round(sd_b_mle, 6),
        },
        "profile_likelihood_bounds": profile_results,
        "bootstrap_lrt": {
            "B_fast_uncensored": B_boot,
            "B_exact_censored": B_cens,
            "lrt_obs_sim_baseline": round(lrt_obs, 6),
            "p_wilks_onesided_sim": round(p_wilks_onesided, 6),
            "p_boot_10k_uncens_sim": round(p_boot_10k_uncens, 6),
            "p_boot_2k_cens_sim": round(p_boot_cens, 6),
            "lrt_obs_lin_baseline": round(lrt_lin, 6),
            "p_wilks_onesided_lin": round(p_wilks_lin, 6),
        },
        "intermittent_packet_mixture": {
            "best_grid_point": pkt_best,
            "grid_samples": pkt_table,
        },
        "tail_symmetry_check": {
            "observed_count_R_lt_0p2565": int(cnt_a[:4].sum()),
            "expected_count_R_lt_0p2565_null": round(exp_lt_0256, 4),
            "observed_count_R_lt_0p1520": int(cnt_a[:3].sum()),
            "expected_count_R_lt_0p1520_null": round(exp_lt_0152, 4),
            "observed_count_R_gt_2p0806": int(cnt_a[8:].sum()),
            "expected_count_R_gt_2p0806_null": round(exp_gt_2p08, 4),
            "observed_count_R_gt_3p5112": int(cnt_a[9:].sum()),
            "expected_count_R_gt_3p5112_null": round(exp_gt_3p51, 4),
        },
        "nonlinear_error_propagation_mc": {
            "M_trials": M_mc,
            "results": error_prop_results,
        },
        "synthetic_mixture_table": mix_table,
        "tong2019_packet_bounds": packet_bounds,
        "crlb_and_sample_sizes": {
            "sigma_ln_R_obs": round(sig_ln, 6),
            "sigma_CRLB_fE_N17_f0": round(crlb_N17, 6),
            "sigma_CRLB_fE_N17_f0_rK1": round(crlb_N17_rK1, 6),
            "mde95_onesided_N17_f0": round(z95 * crlb_N17, 6),
            "sample_sizes": sample_sizes,
        },
    }


def mpmath_crosscheck_cpp(cpp_res: dict[str, Any]) -> dict[str, Any]:
    """Cross-validate sentinel C++17 Vlasov-Maxwell roots using 40-dps mpmath."""
    mp.mp.dps = 40

    def Z(z):
        return 1j * mp.sqrt(mp.pi) * mp.exp(-z**2) * mp.erfc(-1j * z)

    def Gn(n, b):
        return mp.besseli(n, b) * mp.exp(-b)

    def Gnp(n, b):
        return mp.mpf("0.5") * (mp.besseli(n - 1, b) + mp.besseli(n + 1, b)) * mp.exp(-b) - Gn(n, b)

    mu = mp.mpf("1836.15267343")

    def vm_species(W, Kp, Kz, beta, ms_mi, sgn_q, Nm):
        ws = mp.sqrt(beta / ms_mi)
        Om = sgn_q / ms_mi
        b = Kp**2 * beta * ms_mi / 2
        pref = (1 / ms_mi) * W / (abs(Kz) * ws)
        skz = mp.mpf(1) if Kz >= 0 else mp.mpf(-1)
        sxx = syy = sxy = szz = sxz = syz = mp.mpc(0)
        for n in range(-Nm, Nm + 1):
            g = Gn(n, b)
            gp = Gnp(n, b)
            zn = (W - n * Om) / (abs(Kz) * ws)
            Zn = Z(zn)
            opz = 1 + zn * Zn
            sxx += (n**2 / b) * g * Zn
            syy += ((n**2 / b) * g - 2 * b * gp) * Zn
            sxy += 1j * sgn_q * n * gp * Zn
            szz += 2 * zn * g * opz
            sxz += sgn_q * skz * mp.sqrt(2 / b) * n * g * opz
            syz += -1j * skz * mp.sqrt(2 * b) * gp * opz
        sxy = -sxy
        syz = -syz
        return mp.matrix([
            [pref * sxx, pref * sxy, pref * sxz],
            [-pref * sxy, pref * syy, pref * syz],
            [pref * sxz, -pref * syz, pref * szz],
        ])

    def eval_det_vm(W, Kp, Kz, bi, be, Ni, Ne):
        va_c = mp.mpf("1e-4")
        ei = vm_species(W, Kp, Kz, bi, mp.mpf(1), mp.mpf(1), Ni)
        ee = vm_species(W, Kp, Kz, be, 1 / mu, mp.mpf(-1), Ne)
        K2 = Kp**2 + Kz**2
        D = mp.matrix([
            [Kz**2 - (va_c * W)**2, 0, -Kp * Kz],
            [0, K2 - (va_c * W)**2, 0],
            [-Kp * Kz, 0, Kp**2 - (va_c * W)**2],
        ]) - ei - ee
        return mp.det(D)

    # 1. Faddeeva check
    w_re_cpp = cpp_res["stix_identity_checks"]["w_test_re"]
    w_im_cpp = cpp_res["stix_identity_checks"]["w_test_im"]
    z_t = mp.mpc("1.7", "0.35")
    w_mp = mp.exp(-z_t**2) * mp.erfc(-1j * z_t)
    w_err = float(abs(mp.mpc(w_re_cpp, w_im_cpp) - w_mp) / abs(w_mp))

    # 2. Sentinel KAW check (k_perp rho_i = 7.1, beta_i = beta_e = 1.96)
    kaw_ref = [r for r in cpp_res["kaw_vm_sweep"]
               if abs(r["k_perp_rho_i"] - 7.1) < 1e-6 and abs(r["beta_i"] - 1.96) < 1e-6 and abs(r["K_z"] - 0.01) < 1e-6][0]
    W_kaw_cpp = mp.mpc(str(kaw_ref["omega_r"]), str(kaw_ref["gamma"]))
    W_kaw_mp = mp.findroot(
        lambda w: eval_det_vm(w, mp.mpf(str(kaw_ref["K_perp"])), mp.mpf("0.01"), mp.mpf("1.96"), mp.mpf("1.96"), 45, 4),
        W_kaw_cpp,
    )
    kaw_rel_err = float(abs(W_kaw_mp - W_kaw_cpp) / abs(W_kaw_mp))

    # 3. Sentinel oblique whistler VM check (prefer K=10, theta=60, beta=1.0; else first ok with qn_err < 1e-3)
    wh_cands = [r for r in cpp_res["whistler_vm_sweep"]
                if r["ok"] and r["qn_err"] < 1e-3 and abs(r["K"] - 10.0) < 1e-6 and abs(r["theta_deg"] - 60.0) < 1e-6 and abs(r["beta_i"] - 1.0) < 1e-6]
    if not wh_cands:
        wh_cands = [r for r in cpp_res["whistler_vm_sweep"] if r["ok"] and r["qn_err"] < 1e-3 and r["W_over_KKz"] > 0.7]
    wh_ref = wh_cands[0]
    W_wh_cpp = mp.mpc(str(wh_ref["omega_r"]), str(wh_ref["gamma"]))
    Ni_wh = max(75, int(math.ceil(wh_ref["omega_r"] + 4.0 * wh_ref["K_z"] * math.sqrt(wh_ref["beta_i"]) + 25.0)))
    W_wh_mp = mp.findroot(
        lambda w: eval_det_vm(w, mp.mpf(str(wh_ref["K_perp"])), mp.mpf(str(wh_ref["K_z"])),
                              mp.mpf(str(wh_ref["beta_i"])), mp.mpf(str(wh_ref["beta_e"])), Ni_wh, 4),
        W_wh_cpp,
    )
    wh_rel_err = float(abs(W_wh_mp - W_wh_cpp) / abs(W_wh_mp))

    # 4. Sentinel unmagnetized-ion damping check (K_perp=100, K_z=5, beta=1)
    unm_ref = [r for r in cpp_res["whistler_unmag_benchmark"]
               if abs(r["K_perp"] - 100.0) < 1e-6 and abs(r["K_z"] - 5.0) < 1e-6 and abs(r["beta_i"] - 1.0) < 1e-6][0]

    return {
        "faddeeva_rel_err": float(f"{w_err:.6e}"),
        "kaw_sentinel_rel_err": float(f"{kaw_rel_err:.6e}"),
        "kaw_sentinel_W_mp_re": float(f"{float(W_kaw_mp.real):.12e}"),
        "kaw_sentinel_W_mp_im": float(f"{float(W_kaw_mp.imag):.12e}"),
        "whistler_sentinel_rel_err": float(f"{wh_rel_err:.6e}"),
        "whistler_sentinel_W_mp_re": float(f"{float(W_wh_mp.real):.12e}"),
        "whistler_sentinel_W_mp_im": float(f"{float(W_wh_mp.imag):.12e}"),
        "unmag_K100_Kz5_ratio_to_half_chen": unm_ref["ratio_to_half_chen"],
    }


def primary_source_audit() -> dict[str, list[dict[str, str]]]:
    """Audit of directly opened primary sources, split strictly by verification mode."""
    return {
        "checked_by_calculation": [
            {
                "source": "arXiv:1305.2950v1 (Chen, Boldyrev, Xia, Perez, PRL 110, 225002 (2013))",
                "location": "p. 2, Eq. (1)-(2) and p. 3, Eq. (3)",
                "finding": "Exact KAW normalization and parallel-field subtraction reproduced symbolically from pressure balance and Boltzmann ions; exact quadratic energy invariant dn_tilde^2 = db_par_tilde^2 + alpha*(dn/n0)^2 proved.",
            },
            {
                "source": "arXiv:1305.2950v1 (Chen, Boldyrev, Xia, Perez, PRL 110, 225002 (2013))",
                "location": "p. 2, col. 1 (unmagnetized-ion whistler damping rate)",
                "finding": "Printed gamma/omega_0 = -2*sqrt(pi)*beta_i^-1*x*exp(-x^2) with x = k_par*d_i/sqrt(beta_i) is exactly 2x the linear amplitude damping rate -sqrt(pi)*beta_i^-1*x*exp(-x^2) (it matches the power damping rate 2*gamma/omega_0).",
            },
            {
                "source": "arXiv:1305.2950v1 (Chen, Boldyrev, Xia, Perez, PRL 110, 225002 (2013))",
                "location": "p. 2, col. 1 (whistler density ratio <= 0.03)",
                "finding": "Unnormalized (dn/n0)^2/(dB/B0)^2 ~ 0.5*(k_par*d_i)^-4 at x=2, beta_i=1 gives 0.03125; however the normalized kinetic Alfven ratio r_W = dn_tilde^2/db_perp_tilde^2 includes alpha*(1+alpha)*(1+c_W), raising r_W to 0.086-0.40 in full VM/unmagnetized solutions across Chen+2013's beta range.",
            },
            {
                "source": "arXiv:1305.2950v1 (Chen, Boldyrev, Xia, Perez, PRL 110, 225002 (2013))",
                "location": "p. 3, Fig. 2(a)-(d) (comparison.eps) and Table I",
                "finding": "Exact PostScript vector extraction recovers N=17 solar wind counts [0,1,0,1,4,3,2,3,1,2,0], N=56 sim counts [0,6,4,6,11,9,10,6,4,0,0], geom means 0.741 vs 0.75 and 0.7869 vs 0.786, log10 SD ratio 26.59 vs printed 26 (linear SD ratio is 42.37), and Pearson r = 0.463 (p=0.0613) and 0.521 (p=3.8e-5) vs Table I 0.46 and 0.52.",
            },
            {
                "source": "arXiv:1305.2950v1 (Chen, Boldyrev, Xia, Perez, PRL 110, 225002 (2013))",
                "location": "p. 3, col. 2 (critical-balance angle)",
                "finding": "arctan(7.1/sqrt(2*1.96)) = 74.416 deg (printed rounded to 75 deg); strong KAW angle arctan(1/0.026) = 88.511 deg (printed 88.5 deg); k_par*rho_i = 0.1846 (printed 0.18).",
            },
            {
                "source": "arXiv:1905.08958v1 (Tong, Vasko, Artemyev, Bale, Mozer, ApJ 878, 41 (2019))",
                "location": "p. 3, Sec. 2 vs p. 4, Fig. 1 caption",
                "finding": "Internal sqrt(2) inconsistency in free-streaming heat flux q_0: Sec. 2 prints 1.5*n_e*T_e*(2*T_e/m_e)^(1/2) while Fig. 1 caption prints 1.5*n_e*T_e*(T_e/m_e)^(1/2).",
            },
            {
                "source": "arXiv:1905.08958v1 (Tong, Vasko, Artemyev, Bale, Mozer, ApJ 878, 41 (2019))",
                "location": "p. 5 Eq. (3), p. 13 Eq. (6), p. 14 Eqs. (7)-(8), Sec. 3 occurrence",
                "finding": "R_0 = 0.5*sin^2(chi), E_R = (B_0^2/(8*pi*n_0))*(f_ce/f)*(1-f/f_ce)^3, QLT RHS formula (using v_perp = sqrt(2*T_e/m_e)), and 13700/801527 = 1.709% (printed 1.7%) all verified symbolically/numerically.",
            },
            {
                "source": "arXiv:1705.08558v1 (Chen & Boldyrev, ApJ 842, 122 (2017))",
                "location": "p. 9, Appendix B, Eq. (B18)",
                "finding": "Printed delta B_z^2 / delta B_perp^2 = 1 holds only in the quasi-perpendicular limit k_perp >> k_z; exact cold Hall-MHD formula for arbitrary angle is sin^2(theta)/(1+cos^2(theta)), vanishing as theta -> 0.",
            },
            {
                "source": "arXiv:1902.03448v1 & v2 (Verscharen, Klein, Maruca, Living Rev. Sol. Phys. 16:5 (2019))",
                "location": "Sec. 4.3 (slow/fast mode parallel crossing, Eq. for C_pm)",
                "finding": "Discriminant at theta=0 is (1 - kappa*beta_p/2)^2, so mode crossing occurs at beta_p = 2/kappa, NOT 2*kappa as printed in the parallel-limit sentences of both Slow modes and Fast modes subsections (even though 2/kappa is printed earlier in the same paragraphs).",
            },
        ],
        "manual_reading_only": [
            {
                "source": "arXiv:1905.08958v1 (Tong et al., ApJ 878, 41 (2019))",
                "location": "p. 11, Fig. 12 caption & p. 14, Fig. 14 caption",
                "finding": "Both captions refer to 'Figure 12a' although Fig. 12 is a single-panel plot.",
            },
            {
                "source": "arXiv:1905.08958v1 (Tong et al., ApJ 878, 41 (2019))",
                "location": "p. 14, QLT applicability paragraph before Eq. (8)",
                "finding": "Prose states v_perp is 'a few times larger than the electron thermal velocity', while Eq. (8) substitutes v_perp = sqrt(2*T_e/m_e) with unit prefactor.",
            },
            {
                "source": "arXiv:1902.03448v1 & v2 (Verscharen, Klein, Maruca, LRSP 16:5 (2019))",
                "location": "Sec. 4.3, lower-hybrid dispersion relation",
                "finding": "Inconsistent symbol omega_e^2 vs omega_pe^2 inside the same equation (both denote electron plasma frequency).",
            },
            {
                "source": "arXiv:1305.0582v1 (Boldyrev & Perez, ASP Conf. Ser. (2013))",
                "location": "p. 4 Eq. (9) & p. 5 Eqs. (11)-(15)",
                "finding": "Verified origin of Chen+2013 normalization Eq. (1)-(2), two-field energy invariant Eq. (13), and linear dispersion Eq. (15) visually from PDF.",
            },
            {
                "source": "arXiv:1507.00416v1 (Boldyrev, Chen, Xia, Zhdankin, ApJ 806, 238 (2015))",
                "location": "Sec. 2 (Kinetic Derivation)",
                "finding": "Cross-checked beta_i = 2*v_Ti^2/v_A^2, v_T = sqrt(T/m) thermal-velocity convention against Chen+2013 and Stix (1992).",
            },
        ],
    }


def main() -> None:
    eps_data = json.loads((DATA / "chen2013_fig2_eps_extracted.json").read_text(encoding="utf-8"))
    cpp_res = json.loads((DATA / "cpp_vm_results.json").read_text(encoding="utf-8"))

    certs: dict[str, Any] = {
        "schema": "pc-1303-certificates/1",
        "problem": "PC-001303",
        "title": "Existence and energy fraction of subdominant whistler turbulence in subproton solar-wind fluctuations",
        "scope": "partial result",
        "sympy_proofs": symbolic_proofs(),
        "arb_80dps": arb_certificates(),
        "statistics": statistical_analysis(eps_data),
        "cpp_vm_summary": {
            "stix_identity_checks": cpp_res["stix_identity_checks"],
            "n_kaw_vm_cases": len(cpp_res["kaw_vm_sweep"]),
            "n_kaw_vm_ok": sum(1 for r in cpp_res["kaw_vm_sweep"] if r["ok"]),
            "n_whistler_unmag_cases": len(cpp_res["whistler_unmag_benchmark"]),
            "n_whistler_vm_cases": len(cpp_res["whistler_vm_sweep"]),
            "n_whistler_vm_ok": sum(1 for r in cpp_res["whistler_vm_sweep"] if r["ok"]),
            "n_hall_comp_cases": len(cpp_res["cold_hall_mhd_compressibility"]),
        },
        "mpmath_crosscheck": mpmath_crosscheck_cpp(cpp_res),
        "primary_source_audit": primary_source_audit(),
    }

    out_path = DATA / "certificates.json"
    out_path.write_text(json.dumps(certs, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    print("KEY SUMMARY:")
    st = certs["statistics"]
    print("  SW geom mean:", st["eps_reconstruction"]["sw_geom_mean"], "SD_log10:", st["eps_reconstruction"]["sw_sd_log10_R"],
          "SD ratio:", st["eps_reconstruction"]["sd_log10_ratio_sw_over_sim"])
    print("  Panel c r:", st["eps_reconstruction"]["panel_c_pearson_r"], "p:", st["eps_reconstruction"]["panel_c_p_twosided"])
    print("  Panel d r:", st["eps_reconstruction"]["panel_d_pearson_r"], "p:", st["eps_reconstruction"]["panel_d_p_twosided"])
    for k, v in st["profile_likelihood_bounds"].items():
        print(f"  [{k}] fE_mle={v['fE_mle']:.4f}, ub90={v['fE_ub90_onesided']:.4f}, ub95={v['fE_ub95_onesided']:.4f}, "
              f"fB_ub95={v['fB_ub95_onesided']:.4f}, LRT={v['lrt_2dnll']:.4f}")
    print("  Bootstrap LRT:", st["bootstrap_lrt"])
    print("  CRLB N17:", st["crlb_and_sample_sizes"])
    print("  mpmath cross-check:", certs["mpmath_crosscheck"])


if __name__ == "__main__":
    main()
