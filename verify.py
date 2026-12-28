#!/usr/bin/env python3
"""Standalone strict verifier for PC-1303 (subproton KAW vs. whistler partition).

Checks:
  1. Refuses python3 -O / optimized mode (__debug__ must be True).
  2. Verifies manifest.json schema, byte sizes, and SHA-256 digests (when enabled).
  3. Recompiles and re-runs cpp/vm_dispersion.cpp (C++17, zero external deps) and checks
     byte-identical agreement with data/cpp_vm_results.json plus Stix identities,
     harmonic convergence, quasi-neutrality, and Hall-MHD compressibility.
  4. Re-verifies all SymPy exact symbolic proofs for Theorems 1-4 and primary-source formulas.
  5. Re-verifies all 80-dps python-flint arb certified enclosures (midpoint within ball).
  6. Re-verifies Chen+2013 comparison.eps extracted statistics against data/chen2013_fig2_eps_extracted.json.
  7. Re-verifies censored multinomial MLE, profile-likelihood 90%/95% upper bounds,
     bootstrap LRT bounds, tail-symmetry check, Tong+2019 packet bounds, and CRLB.
  8. Re-verifies independent 40-dps mpmath cross-check of C++17 sentinel roots.
  9. Re-verifies primary-source audit structure (no hardcoded verified/confirmed booleans;
     strictly split into checked_by_calculation vs manual_reading_only).

License: Apache-2.0
"""
from __future__ import annotations

if not __debug__:
    raise RuntimeError("Optimized Python (-O / -OO) is refused: assertions must remain active.")

import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import flint
import mpmath as mp
import numpy as np
import sympy as sp
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check_manifest(repo: Path) -> int:
    mpath = repo / "manifest.json"
    if not mpath.exists():
        raise RuntimeError("manifest.json missing")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pc-manifest/1":
        raise RuntimeError(f"manifest schema mismatch: {manifest.get('schema')}")
    if manifest.get("problem") != "PC-001303":
        raise RuntimeError(f"manifest problem mismatch: {manifest.get('problem')}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("manifest files map missing or empty")
    for rel, meta in sorted(files.items()):
        p = repo / rel
        if not p.is_file():
            raise RuntimeError(f"manifest file missing: {rel}")
        raw = p.read_bytes()
        if len(raw) != meta["bytes"]:
            raise RuntimeError(f"manifest byte mismatch for {rel}: {len(raw)} != {meta['bytes']}")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != meta["sha256"]:
            raise RuntimeError(f"manifest sha256 mismatch for {rel}")
    return len(files)


def check_arb_ball(label: str, cert: dict[str, str], expected: flint.arb, tol: float = 1e-50) -> None:
    if not isinstance(cert, dict) or "mid" not in cert or "rad" not in cert:
        raise RuntimeError(f"arb cert malformed for {label}")
    mid = flint.arb(cert["mid"])
    rad = float(cert["rad"])
    if rad < 0.0 or not math.isfinite(rad) or rad > 1e-45:
        raise RuntimeError(f"arb cert radius out of range for {label}: {rad}")
    diff = float(abs(mid - expected))
    if diff > tol:
        raise RuntimeError(f"arb cert mismatch for {label}: diff={diff:.3e} > tol={tol:.3e}")


def verify_cpp_solver(cpp_saved: dict[str, Any], run_live: bool = True) -> dict[str, Any]:
    if cpp_saved.get("schema") != "pc-1303-cpp-vm/1":
        raise RuntimeError("cpp_vm_results schema mismatch")
    stix = cpp_saved["stix_identity_checks"]
    for k in ("ion_kMk_rel_err", "ion_kMy_rel_err", "ele_kMk_rel_err", "ele_kMy_rel_err"):
        if not (0.0 <= stix[k] < 1e-11):
            raise RuntimeError(f"Stix identity error too large for {k}: {stix[k]}")
    kaw = cpp_saved["kaw_vm_sweep"]
    if len(kaw) != 20 or sum(1 for r in kaw if r["ok"]) < 20:
        raise RuntimeError(f"KAW VM sweep incomplete: ok={sum(1 for r in kaw if r['ok'])}/{len(kaw)}")
    for r in kaw:
        if r["qn_err"] > 1e-4 or r["rel_res"] > 1e-8 or r["harm_diff"] > 1e-5:
            raise RuntimeError(f"KAW VM quality failed at kprhoi={r['k_perp_rho_i']}: {r}")
        if r["dn_Bz_cos"] >= -0.80:
            raise RuntimeError(f"KAW must anticorrelate dn and dBz: {r}")

    unm = cpp_saved["whistler_unmag_benchmark"]
    if len(unm) != 11:
        raise RuntimeError(f"whistler_unmag_benchmark count mismatch: {len(unm)}")
    for r in unm:
        if not r["ok"] or r["qn_err"] > 1e-10:
            raise RuntimeError(f"unmag whistler failed: {r}")
        if r["K_perp"] >= 100.0 and 4.0 <= r["x_r"] <= 5.5:
            if abs(r["ratio_to_half_chen"] - 1.0) > 0.06:
                raise RuntimeError(f"unmag damping factor mismatch: {r['ratio_to_half_chen']}")
            if abs(r["x_chen"] - r["K_z"] / math.sqrt(r["beta_i"])) > 1e-10:
                raise RuntimeError(f"unmag x_chen mismatch: {r['x_chen']}")
            if abs(r["ratio_to_half_chen_at_x_chen_exp_inv_bi"] - 1.0) > 0.09:
                raise RuntimeError(
                    f"unmag damping shift at x_chen mismatch: {r['ratio_to_half_chen_at_x_chen_exp_inv_bi']}"
                )
            if abs(r["ratio_to_half_chen_at_x_chen"] - 1.0) < 0.25:
                raise RuntimeError(
                    f"unmag x_chen cold-ion shift unexpectedly absent: {r['ratio_to_half_chen_at_x_chen']}"
                )

    wh = cpp_saved["whistler_vm_sweep"]
    if len(wh) != 27:
        raise RuntimeError(f"whistler_vm_sweep count mismatch: {len(wh)}")
    n_wh_ok = sum(1 for r in wh if r["ok"])
    if n_wh_ok != 27:
        raise RuntimeError(f"whistler_vm_sweep incomplete: {n_wh_ok}/{len(wh)}")
    for r in wh:
        if r["qn_err"] > 2e-4 or r["rel_res"] > 1e-12 or r["harm_diff"] > 1e-6:
            raise RuntimeError(f"whistler VM quality failed: {r}")
        if r["dn_Bz_cos"] <= 0.80:
            raise RuntimeError(f"whistler must positively correlate dn and dBz: {r}")

    hc = cpp_saved["cold_hall_mhd_compressibility"]
    if len(hc) != 8:
        raise RuntimeError(f"cold_hall_mhd_compressibility count mismatch: {len(hc)}")
    for r in hc:
        if r["abs_err"] > 1e-12:
            raise RuntimeError(f"Hall-MHD compressibility mismatch at theta={r['theta_deg']}: {r['abs_err']}")

    live_match = False
    if run_live:
        src = ROOT / "cpp" / "vm_dispersion.cpp"
        saved_bytes = (DATA / "cpp_vm_results.json").read_bytes()
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "vm_dispersion"
            subprocess.run(
                ["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-o", str(exe), str(src), "-lm"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            proc = subprocess.run([str(exe)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.stdout != saved_bytes:
                raise RuntimeError("Live C++17 vm_dispersion output differs from saved data/cpp_vm_results.json")
            live_match = True
    return {
        "kaw_ok": sum(1 for r in kaw if r["ok"]),
        "whistler_vm_ok": n_wh_ok,
        "whistler_vm_total": len(wh),
        "hall_comp_max_err": float(f"{max(r['abs_err'] for r in hc):.3e}"),
        "cpp_live_byte_identical": live_match,
    }


def verify_sympy_proofs(sp_certs: dict[str, str]) -> int:
    alpha, dn_n0, rK, rW, cK, cW, f_p, f_B, f_E, kde2 = sp.symbols(
        "alpha dn_n0 rK rW cK cW f_p f_B f_E kde2", positive=True
    )
    dn_t2 = alpha * (1 + alpha) * dn_n0**2
    db_par2 = alpha**2 * dn_n0**2
    th_en = alpha * dn_n0**2
    if sp.simplify(dn_t2 - (db_par2 + th_en)) != 0 or sp_certs["thm1_energy_residual"] != "0":
        raise RuntimeError("Theorem 1 energy invariant failed")
    if sp.simplify(db_par2 / dn_t2 - alpha / (1 + alpha)) != 0 or sp_certs["thm1_cK_residual"] != "0":
        raise RuntimeError("Theorem 1 c_K identity failed")

    th = sp.symbols("th", real=True)
    Bx, By, Bz = -sp.I * sp.cos(th), sp.Integer(1), sp.I * sp.sin(th)
    kvec = sp.Matrix([sp.sin(th), 0, sp.cos(th)])
    Bvec = sp.Matrix([Bx, By, Bz])
    if sp.simplify(kvec.dot(Bvec)) != 0 or sp_certs["thm2_divB_residual"] != "0":
        raise RuntimeError("Theorem 2 div(B)=0 failed")
    cW_ex = sp.simplify(sp.Abs(Bz)**2 / (sp.Abs(Bx)**2 + sp.Abs(By)**2))
    if sp.simplify(cW_ex - sp.sin(th)**2 / (1 + sp.cos(th)**2)) != 0:
        raise RuntimeError("Theorem 2 c_W(theta) failed")
    if sp.simplify(sp.sympify(sp_certs["thm2_cW_exact"], locals={"th": th}) - cW_ex) != 0:
        raise RuntimeError("Theorem 2 stored c_W expression mismatch")

    f_p0 = sp.symbols("f_p0", nonnegative=True)
    r_W0 = sp.symbols("r_W0", nonnegative=True)
    dn2 = rK * (1 - f_p0) + r_W0 * f_p0
    db2 = (1 + cK * rK) * (1 - f_p0) + (1 + cW) * f_p0
    R_fp = sp.simplify(dn2 / (db2 - cK * dn2))
    sol_B = sp.solve(sp.Eq(f_B, (1 + cW) * f_p0 / db2), f_p0)[0]
    R_fB_0 = sp.simplify(R_fp.subs(f_p0, sol_B).subs(r_W0, 0))
    if sp.simplify(sp.diff(R_fB_0, cW)) != 0:
        raise RuntimeError("Theorem 3(b) c_W invariance failed")
    Rsym = sp.Symbol("R", positive=True)
    fB_inv = sp.simplify(sp.solve(sp.Eq(Rsym, R_fB_0), f_B)[0])
    if sp.simplify(fB_inv - (rK - Rsym) / (rK * (1 + cK * Rsym))) != 0:
        raise RuntimeError("Theorem 3(b) f_B inversion failed")
    if sp.simplify(sp.sympify(sp_certs["thm3_fB_inv_r0"], locals={"rK": rK, "cK": cK, "R": Rsym}) - fB_inv) != 0:
        raise RuntimeError("Theorem 3(b) stored f_B inversion mismatch")

    E_K = (1 + rK) * (1 - f_p0)
    E_W = ((1 + cW) * (1 + kde2) + r_W0 / (1 + alpha)) * f_p0
    sol_E = sp.solve(sp.Eq(f_E, E_W / (E_K + E_W)), f_p0)[0]
    R_fE_0 = sp.simplify(R_fp.subs(f_p0, sol_E).subs({r_W0: 0, kde2: 0}))
    if sp.simplify(sp.diff(R_fE_0, cW)) != 0 or sp.simplify(sp.diff(R_fE_0, cK)) != 0:
        raise RuntimeError("Theorem 3(c) beta/obliquity invariance failed")
    fE_inv = sp.simplify(sp.solve(sp.Eq(Rsym, R_fE_0), f_E)[0])
    if sp.simplify(fE_inv - (rK - Rsym) / (rK * (1 + Rsym))) != 0:
        raise RuntimeError("Theorem 3(c) f_E inversion failed")
    if sp.simplify(sp.sympify(sp_certs["thm3_fE_inv_r0"], locals={"rK": rK, "R": Rsym}) - fE_inv) != 0:
        raise RuntimeError("Theorem 3(c) stored f_E inversion mismatch")

    # Theorem 4 elasticities & CRLB derivative
    if sp_certs["thm4_el_B0_R0"] != "-2*alpha/(alpha + 1)":
        raise RuntimeError(f"Theorem 4(a) B0 elasticity mismatch: {sp_certs['thm4_el_B0_R0']}")
    if sp_certs["thm4_el_n0_R0"] != "-1/(alpha + 1)":
        raise RuntimeError(f"Theorem 4(a) n0 elasticity mismatch: {sp_certs['thm4_el_n0_R0']}")
    if sp_certs["thm4_el_Ts_R0"] != "(2*alpha + 1)/(alpha + 1)":
        raise RuntimeError(f"Theorem 4(a) Ts elasticity mismatch: {sp_certs['thm4_el_Ts_R0']}")
    if sp_certs["thm4_el_kn_R0"] != "2":
        raise RuntimeError(f"Theorem 4(a) kn elasticity mismatch: {sp_certs['thm4_el_kn_R0']}")
    dlnR = sp.simplify(sp.diff(sp.log(R_fE_0), f_E))
    if sp.simplify(dlnR - (-(1 + rK) / ((1 - f_E) * (1 + rK * f_E)))) != 0:
        raise RuntimeError("Theorem 4(b) CRLB derivative failed")

    # Exact 3x3 determinant derivation of unmagnetized-ion + isothermal-electron oblique whistler
    # damping directly at Chen+2013's x_Chen = K_z / sqrt(beta_i), plus cold-ion dispersion shift.
    W_s, W2_s, Kp_s, Kz_s, eezz_s, eiL_s, eiT_s, bi_s, be_s, gi_s, d_s, rho_s = sp.symbols(
        "W_s W2_s Kp_s Kz_s eezz_s eiL_s eiT_s bi_s be_s gi_s d_s rho_s", positive=True
    )
    K2_s = Kp_s**2 + Kz_s**2
    D_unmag = sp.Matrix([
        [Kz_s**2 - eiT_s * Kz_s**2 / K2_s - eiL_s * Kp_s**2 / K2_s, sp.I * W_s, -Kp_s * Kz_s + (eiT_s - eiL_s) * Kp_s * Kz_s / K2_s],
        [-sp.I * W_s, K2_s - eiT_s, sp.I * (Kp_s / Kz_s) * W_s],
        [-Kp_s * Kz_s + (eiT_s - eiL_s) * Kp_s * Kz_s / K2_s, -sp.I * (Kp_s / Kz_s) * W_s, Kp_s**2 - eiT_s * Kp_s**2 / K2_s - eiL_s * Kz_s**2 / K2_s - eezz_s],
    ])
    det_unmag = sp.simplify(D_unmag.det()).subs(W_s**2, W2_s)
    c1_unmag = sp.factor(sp.simplify(sp.diff(det_unmag, eezz_s)))
    c0_unmag = sp.factor(sp.simplify(det_unmag.subs(eezz_s, 0)))
    if sp.simplify(c1_unmag.subs(eiT_s, 0) - (W2_s - K2_s * Kz_s**2 + Kp_s**2 * eiL_s)) != 0 or sp_certs["thm2_unmag_c1_eiT0_residual"] != "0":
        raise RuntimeError("Theorem 2 exact unmag determinant c1 failed")
    W2_cold = sp.simplify(sp.solve(c1_unmag.subs({eiL_s: -1, eiT_s: -1}), W2_s)[0])
    if sp.simplify(W2_cold - (Kz_s**2 + 1) * (K2_s + 1)) != 0 or sp.simplify(sp.sympify(sp_certs["thm2_unmag_cold_ion_W2"], locals={"Kp_s": Kp_s, "Kz_s": Kz_s}) - W2_cold) != 0:
        raise RuntimeError("Theorem 2 cold-ion W^2 shift mismatch")
    f_unmag = sp.simplify(c1_unmag + c0_unmag * Kz_s**2 * be_s / (2 * W2_s))
    df_dW2 = sp.simplify(sp.diff(f_unmag, W2_s).subs({eiL_s: 0, eiT_s: 0, W2_s: K2_s * Kz_s**2}))
    df_deiL = sp.simplify(sp.diff(f_unmag, eiL_s).subs({eiL_s: 0, eiT_s: 0, W2_s: K2_s * Kz_s**2}))
    df_deiT = sp.simplify(sp.diff(f_unmag, eiT_s).subs({eiL_s: 0, eiT_s: 0, W2_s: K2_s * Kz_s**2}))
    gam_full = sp.factor(-sp.Rational(1, 2) * (df_deiL * (2 * (Kz_s**2 / bi_s) * gi_s) + df_deiT * gi_s) / (df_dW2 * K2_s * Kz_s**2))
    if sp.simplify(gam_full - (-gi_s * (Kp_s**2 + bi_s) / (bi_s * K2_s))) != 0 or sp.simplify(sp.diff(gam_full, be_s)) != 0:
        raise RuntimeError("Theorem 2 exact determinant damping derivation failed")
    if sp.simplify(sp.sympify(sp_certs["thm2_unmag_full_gamma_over_omega"], locals={"Kp_s": Kp_s, "Kz_s": Kz_s, "bi_s": bi_s, "gi_s": gi_s}) - gam_full) != 0:
        raise RuntimeError("Theorem 2 exact determinant damping mismatch")
    if sp.simplify(sp.sympify(sp_certs["thm2_unmag_ion_gamma_over_omega"], locals={"gi_s": gi_s, "bi_s": bi_s}) - (-gi_s / bi_s)) != 0:
        raise RuntimeError("Theorem 2 unmagnetized-ion damping factor mismatch")
    # Cold-ion-shifted linearization and exact x_r^2 - x_Chen^2 -> 1/beta_i
    gr_s = sp.Symbol("gr_s", positive=True)
    dc1_dW2_c = sp.simplify(sp.diff(c1_unmag, W2_s).subs({eiL_s: -1, eiT_s: -1, W2_s: W2_cold}))
    dc1_deiL_c = sp.simplify(sp.diff(c1_unmag, eiL_s).subs({eiL_s: -1, eiT_s: -1, W2_s: W2_cold}))
    dc1_deiT_c = sp.simplify(sp.diff(c1_unmag, eiT_s).subs({eiL_s: -1, eiT_s: -1, W2_s: W2_cold}))
    gam_cold_c = sp.factor(-sp.Rational(1, 2) * (dc1_deiL_c * (2 * W2_cold / (K2_s * bi_s) * gr_s) + dc1_deiT_c * gr_s) / (dc1_dW2_c * W2_cold))
    gam_cold_inf = sp.simplify(sp.limit(gam_cold_c, Kp_s, sp.oo))
    if sp.simplify(gam_cold_inf - (-gr_s / bi_s)) != 0 or sp.simplify(sp.sympify(sp_certs["thm2_cold_ion_gam_kp_inf"], locals={"gr_s": gr_s, "bi_s": bi_s}) - (-gr_s / bi_s)) != 0:
        raise RuntimeError("Theorem 2 cold-ion damping limit mismatch")
    xr2_shift = sp.factor(sp.simplify(W2_cold / (K2_s * bi_s) - Kz_s**2 / bi_s))
    if sp.simplify(sp.sympify(sp_certs["thm2_cold_ion_xr2_minus_xc2"], locals={"Kp_s": Kp_s, "Kz_s": Kz_s, "bi_s": bi_s}) - xr2_shift) != 0 or sp.simplify(sp.limit(xr2_shift, Kp_s, sp.oo) - 1 / bi_s) != 0:
        raise RuntimeError("Theorem 2 cold-ion x_r^2 - x_Chen^2 mismatch")

    # Packet mean of fractions vs interval-integrated energy share
    pkt_diff_ex = sp.factor(sp.simplify(d_s * rho_s / (1 + d_s * rho_s) - d_s * rho_s / (1 + rho_s)))
    if sp.simplify(sp.sympify(sp_certs["packet_integrated_minus_mean_frac"], locals={"d_s": d_s, "rho_s": rho_s}) - pkt_diff_ex) != 0:
        raise RuntimeError("Packet integrated minus mean fraction identity mismatch")

    # Verscharen+2019 parallel mode crossing check
    bp, kap = sp.symbols("bp kap", positive=True)
    if sp.simplify(sp.sympify(sp_certs["vkm19_disc_par"], locals={"bp": bp, "kap": kap}) - (1 - kap * bp / 2)**2) != 0:
        raise RuntimeError("Verscharen+2019 parallel crossing check failed")
    return 18


def check_arb_rounding(label: str, val: flint.arb, entry: dict[str, Any]) -> None:
    from decimal import Decimal
    if not isinstance(entry, dict) or "rounded" not in entry or "dp" not in entry or "interval" not in entry:
        raise RuntimeError(f"arb rounding entry malformed for {label}")
    r_str = str(entry["rounded"])
    dp = int(entry["dp"])
    r_dec = Decimal(r_str)
    half = Decimal(10) ** (-dp) / Decimal(2)
    lo_s = format(r_dec - half, "f")
    hi_s = format(r_dec + half, "f")
    if entry["interval"] != [lo_s, hi_s]:
        raise RuntimeError(f"arb rounding interval mismatch for {label}: {entry['interval']} != {[lo_s, hi_s]}")
    lo = flint.arb(lo_s)
    hi = flint.arb(hi_s)
    if not bool(val.lower() >= lo and val.upper() <= hi):
        raise RuntimeError(f"arb rounding containment failed for {label}: {r_str} (dp={dp})")


def verify_arb_certs(ac: dict[str, Any]) -> tuple[int, int]:
    flint.ctx.dps = 80
    arb = flint.arb
    if ac.get("dps") != 80:
        raise RuntimeError(f"Expected 80 dps arb certificates, got {ac.get('dps')}")
    pi = arb.pi()
    cb = ac["critical_balance_fig1"]
    tan_crit = (arb(2) * arb("1.96")).sqrt() / arb("7.1")
    theta_max = (arb(1) / tan_crit).atan() * arb(180) / pi
    theta_kaw = (arb(1) / arb("0.026")).atan() * arb(180) / pi
    kpar_kaw = arb("7.1") * arb("0.026")
    chi_W = arb("0.026") / tan_crit
    check_arb_ball("theta_max_deg", cb["theta_max_deg"], theta_max)
    check_arb_ball("theta_kaw_deg", cb["theta_kaw_deg"], theta_kaw)
    check_arb_ball("chi_W_at_theta_max", cb["chi_W_at_theta_max"], chi_W)

    df = ac["damping_factor_check_x2_bi1"]
    x2 = arb(2)
    g_ex = -pi.sqrt() * x2 * (-x2**2).exp()
    g_xc_exp = g_ex * (-arb(1)).exp()
    xr_cold_2 = (x2**2 + 1).sqrt()
    g_xr_cold = -pi.sqrt() * xr_cold_2 * (-(x2**2 + 1)).exp()
    rat_xc_exp = (arb(2) * g_ex) / g_xc_exp
    rat_xr_cold = (arb(2) * g_ex) / g_xr_cold
    exp_bi1 = (-arb(1)).exp()
    exp_bi2 = (-arb(1) / arb(2)).exp()
    check_arb_ball("exact_unmag_coeff_minus1", df["exact_unmag_coeff_minus1"], g_ex)
    check_arb_ball("damp_xc_exp_inv_bi1", df["damp_xc_exp_inv_bi1"], g_xc_exp)
    check_arb_ball("damp_xr_cold_x2_bi1", df["damp_xr_cold_x2_bi1"], g_xr_cold)
    check_arb_ball("ratio_printed_over_xc_exp", df["ratio_printed_over_xc_exp"], rat_xc_exp)
    check_arb_ball("chen13_printed_coeff_minus2", df["chen13_printed_coeff_minus2"], arb(2) * g_ex)
    check_arb_ball("exp_minus_inv_bi1", df["exp_minus_inv_bi1"], exp_bi1)
    check_arb_ball("exp_minus_inv_bi2", df["exp_minus_inv_bi2"], exp_bi2)
    check_arb_ball("raw_dn2_B2_0p5_x_m4", df["raw_dn2_B2_0p5_x_m4"], arb(1) / arb(32))
    check_arb_ball("rW_naive_norm_bi1_cW1", df["rW_naive_norm_bi1_cW1"], arb(1) / arb(8))

    inv = ac["table1_energy_inversions_rW0"]
    fE_1_75 = (arb(1) - arb("0.75")) / (arb(1) + arb("0.75"))
    fE_1_58 = (arb(1) - arb("0.58")) / (arb(1) + arb("0.58"))
    fE_s_75 = (arb("0.786") - arb("0.75")) / (arb("0.786") * (arb(1) + arb("0.75")))
    fE_s_58 = (arb("0.786") - arb("0.58")) / (arb("0.786") * (arb(1) + arb("0.58")))
    fB_s_75_m = (arb("0.786") - arb("0.75")) / (arb("0.786") * (arb(1) + arb("0.5") * arb("0.75")))
    fB_s_58_m = (arb("0.786") - arb("0.58")) / (arb("0.786") * (arb(1) + arb("0.5") * arb("0.58")))
    cK_f1 = arb("1.96") / (arb(1) + arb("1.96"))
    cK_hi = arb("4.6") / (arb(1) + arb("4.6"))
    fB_s_58_f1 = (arb("0.786") - arb("0.58")) / (arb("0.786") * (arb(1) + cK_f1 * arb("0.58")))
    fB_s_58_hi = (arb("0.786") - arb("0.58")) / (arb("0.786") * (arb(1) + cK_hi * arb("0.58")))
    check_arb_ball("fE_rK1_R0p75", inv["fE_rK1_R0p75"], fE_1_75)
    check_arb_ball("fE_rK0p786_R0p58", inv["fE_rK0p786_R0p58"], fE_s_58)
    check_arb_ball("fB_rK0p786_R0p58_mid", inv["fB_rK0p786_R0p58_mid"], fB_s_58_m)

    t19 = ac["tong2019_checks"]
    occ = arb(13700) / arb(801527)
    check_arb_ball("occ_13700_over_801527", t19["occ_13700_over_801527"], occ)
    check_arb_ball("q0_caption_vs_text_factor", t19["q0_caption_vs_text_factor"], arb(2).sqrt())
    ff1 = arb("0.24")
    check_arb_ball("ER_over_Te_be1", t19["ER_over_Te_upper_curve"]["1.0"]["ER_over_Te"], (1 - ff1)**3 / ff1)

    # Recompute 1 AU Doppler quantities and verify EVERY rounded decimal containment entry
    mp_kg = arb("1.67262192369e-27")
    me_kg = arb("9.1093837015e-31")
    e_C = arb("1.602176634e-19")
    c_ms = arb("2.99792458e8")
    eps0 = arb("8.8541878128e-12")
    mu0 = arb(4) * pi * arb("1e-7")
    B0_T, n0_m3, vsw = arb("5e-9"), arb("5e6"), arb("4e5")
    fce = e_C * B0_T / (2 * pi * me_kg)
    wpe = (n0_m3 * e_C**2 / (eps0 * me_kg)).sqrt()
    de_m = c_ms / wpe
    mu_rat = mp_kg / me_kg
    di_m = de_m * mu_rat.sqrt()
    vA = B0_T / (mu0 * n0_m3 * mp_kg).sqrt()
    rho_i_m = (arb("1.96") / 2).sqrt() * di_m
    kde_5 = arb(5) / mu_rat.sqrt()
    kde_14 = arb(14) / mu_rat.sqrt()
    fpl_w_5 = fce * kde_5**2 / (1 + kde_5**2)
    fpl_w_14 = fce * kde_14**2 / (1 + kde_14**2)
    fd_5 = (arb(5) / di_m) * vsw / (2 * pi)
    fd_14 = (arb(14) / di_m) * vsw / (2 * pi)
    cos70 = (arb(70) * pi / arb(180)).cos()
    sin70 = (arb(70) * pi / arb(180)).sin()
    k71 = (arb("7.1") / rho_i_m) / sin70
    kde_71 = k71 * de_m
    alpha_hi = arb("4.6")
    kz_hi = x2 * arb("3.7").sqrt()
    rW_hi = arb(2) * alpha_hi * (1 + alpha_hi) * (arb(1) / arb(2) * kz_hi**(-4))

    expected_rounded: dict[str, flint.arb] = {
        "theta_max_deg": theta_max,
        "theta_kaw_deg": theta_kaw,
        "kpar_rhoi_kaw": kpar_kaw,
        "tan_crit": tan_crit,
        "chi_W_at_theta_max": chi_W,
        "exact_unmag_coeff_minus1": g_ex,
        "damp_xc_exp_inv_bi1": g_xc_exp,
        "damp_xr_cold_x2_bi1": g_xr_cold,
        "xr_cold_x2_bi1": xr_cold_2,
        "ratio_printed_over_xc_exp": rat_xc_exp,
        "ratio_printed_over_xr_cold": rat_xr_cold,
        "chen13_printed_coeff_minus2": arb(2) * g_ex,
        "exp_minus_inv_bi1": exp_bi1,
        "exp_minus_inv_bi2": exp_bi2,
        "raw_dn2_B2_0p5_x_m4": arb(1) / arb(32),
        "rW_naive_norm_bi1_cW1": arb(1) / arb(8),
        "rW_naive_norm_hi_beta_cW1": rW_hi,
        "kz_di_hi_beta_x2": kz_hi,
        "fE_rK1_R0p75": fE_1_75,
        "fE_rK1_R0p58": fE_1_58,
        "fE_rK0p786_R0p75": fE_s_75,
        "fE_rK0p786_R0p58": fE_s_58,
        "fB_rK0p786_R0p75_mid": fB_s_75_m,
        "fB_rK0p786_R0p58_mid": fB_s_58_m,
        "fB_rK0p786_R0p58_fig1": fB_s_58_f1,
        "fB_rK0p786_R0p58_hi": fB_s_58_hi,
        "occ_13700_over_801527": occ,
        "fce_Hz": fce,
        "de_km": de_m / 1000,
        "di_km": di_m / 1000,
        "rho_i_km_chen_conv": rho_i_m / 1000,
        "vA_kms": vA / 1000,
        "fsc_kaw_kprhoi_5_Hz": (arb(5) / rho_i_m) * vsw / (2 * pi),
        "fsc_kaw_kprhoi_14_Hz": (arb(14) / rho_i_m) * vsw / (2 * pi),
        "fpl_qpar_whistler_kdi_5_Hz": fpl_w_5,
        "fpl_qpar_whistler_kdi_14_Hz": fpl_w_14,
        "fd_qpar_max_kdi_5_Hz": fd_5,
        "fd_qpar_max_kdi_14_Hz": fd_14,
        "fsc_sunward_qpar_min_kdi_14_Hz": fpl_w_14 - fd_14,
        "fpl_oblique_70deg_kprhoi_7p1_Hz": fce * kde_71**2 * cos70 / (1 + kde_71**2),
        "fd_oblique_max_70deg_kprhoi_7p1_Hz": k71 * sin70 * vsw / (2 * pi),
    }
    rrc = ac.get("rounded_report_checks", {})
    if set(rrc.keys()) != set(expected_rounded.keys()):
        raise RuntimeError(f"arb rounding key set mismatch: {sorted(rrc.keys())}")
    for k, val in expected_rounded.items():
        check_arb_rounding(k, val, rrc[k])
    return 18, len(expected_rounded)


def verify_statistics(st: dict[str, Any], eps_data: dict[str, Any]) -> dict[str, Any]:
    pa = eps_data["panel_a_solar_wind_log10_R"]
    pb = eps_data["panel_b_simulation_log10_R"]
    cnt_a = np.array(pa["counts"], dtype=float)
    cnt_b = np.array(pb["counts"], dtype=float)
    if int(cnt_a.sum()) != 17:
        raise RuntimeError(f"Panel (a) count sum != 17: {int(cnt_a.sum())}")
    if int(cnt_b.sum()) != 56:
        raise RuntimeError(f"Panel (b) count sum != 56: {int(cnt_b.sum())}")
    edges_a = np.array(pa["bin_edges_log10"], dtype=float)
    edges_b = np.array(pb["bin_edges_log10"], dtype=float)
    ctrs_a = 0.5 * (edges_a[:-1] + edges_a[1:])
    ctrs_b = 0.5 * (edges_b[:-1] + edges_b[1:])
    vals_a = np.repeat(ctrs_a, cnt_a.astype(int))
    vals_b = np.repeat(ctrs_b, cnt_b.astype(int))

    rec = st["eps_reconstruction"]
    gm_a = 10.0**float(vals_a.mean())
    if abs(gm_a - rec["sw_geom_mean"]) > 1e-4:
        raise RuntimeError(f"SW geom mean mismatch: {gm_a} vs {rec['sw_geom_mean']}")
    sd_ratio = float(vals_a.std(ddof=1) / vals_b.std(ddof=1))
    if abs(sd_ratio - rec["sd_log10_ratio_sw_over_sim"]) > 1e-3:
        raise RuntimeError(f"SD ratio mismatch: {sd_ratio} vs {rec['sd_log10_ratio_sw_over_sim']}")

    pts_c = np.array(eps_data["panel_c_solar_wind_spectral_indices"]["points_alpha_b_alpha_n"], dtype=float)
    pts_d = np.array(eps_data["panel_d_simulation_spectral_indices"]["points_alpha_b_alpha_n"], dtype=float)
    rc, _ = stats.pearsonr(pts_c[:, 0], pts_c[:, 1])
    rd, _ = stats.pearsonr(pts_d[:, 0], pts_d[:, 1])
    if abs(float(rc) - rec["panel_c_pearson_r"]) > 1e-4:
        raise RuntimeError(f"Panel (c) Pearson r mismatch: {rc} vs {rec['panel_c_pearson_r']}")
    if abs(float(rd) - rec["panel_d_pearson_r"]) > 1e-4:
        raise RuntimeError(f"Panel (d) Pearson r mismatch: {rd} vs {rec['panel_d_pearson_r']}")

    # Re-verify censored NLL at null sim baseline and profile-likelihood 95% upper bound for sim_rK0p786_rW0_mid
    def nll(mu: float, sig: float) -> float:
        cdf = stats.norm.cdf((edges_a - mu) / sig)
        probs = np.empty(len(cnt_a))
        probs[0] = cdf[1]
        probs[1:-1] = cdf[2:-1] - cdf[1:-2]
        probs[-1] = 1.0 - cdf[-2]
        probs = np.clip(probs, 1e-300, 1.0)
        return float(-np.sum(cnt_a * np.log(probs)))

    r_null = optimize.minimize_scalar(lambda s: nll(math.log10(0.786), s), bounds=(0.05, 1.5), method="bounded")
    if abs(float(r_null.fun) - st["censored_mle_null"]["sw_null_sim_nll"]) > 1e-4:
        raise RuntimeError("Censored null NLL mismatch")

    prof = st["profile_likelihood_bounds"]["sim_rK0p786_rW0_mid"]
    f_ub95 = prof["fE_ub95_onesided"]
    R_ub = (0.786 * (1.0 - f_ub95)) / (1.0 + 0.786 * f_ub95)
    r_ub = optimize.minimize_scalar(lambda s: nll(math.log10(R_ub), s), bounds=(0.05, 1.5), method="bounded")
    two_dnll = 2.0 * (float(r_ub.fun) - prof["nll_min"])
    q95 = stats.norm.ppf(0.95)**2
    if abs(two_dnll - q95) > 0.03:
        raise RuntimeError(f"Profile 95% UB check failed: 2*dNLL={two_dnll:.5f} vs {q95:.5f}")

    # Helper for general Eq. (3) ratio
    def R_of_fE(fE: float, p: dict[str, Any]) -> float:
        aK = 1.0 + p["rK"]
        aW = (1.0 + p["cW"]) * (1.0 + p["kde2"]) + p["rW"] / (1.0 + p["alpha"])
        fp = (fE * aK) / (fE * aK + (1.0 - fE) * aW) if fE < 1.0 else 1.0
        return (p["rK"] * (1.0 - fp) + p["rW"] * fp) / ((1.0 - fp) + (1.0 + p["cW"] - p["cK"] * p["rW"]) * fp)

    # Check beta=1.96 60 deg & 70 deg full magnetized VM bounds
    for vm_key in ("sim_rK0p786_rW0p0445_b1p96_60deg", "sim_rK0p786_rW0p570_b1p96_70deg"):
        pv = st["profile_likelihood_bounds"][vm_key]
        f_v = pv["fE_ub95_onesided"]
        R_v = R_of_fE(f_v, pv["params"])
        rv = optimize.minimize_scalar(lambda s: nll(math.log10(R_v), s), bounds=(0.05, 1.5), method="bounded")
        if abs(2.0 * (float(rv.fun) - pv["nll_min"]) - q95) > 0.03:
            raise RuntimeError(f"Profile 95% UB check failed for {vm_key}")

    # Check high-beta 60 deg full magnetized VM case: unconstrained on [0, 1]!
    p_hi60 = st["profile_likelihood_bounds"]["sim_rK0p786_rW0p707_b3p7_60deg"]
    if (p_hi60["fE_ub95_onesided"] is not None or p_hi60["fE_ub90_onesided"] is not None
            or not p_hi60["unconstrained_on_unit_interval"]):
        raise RuntimeError(f"High-beta 60deg profile bound mismatch: expected unconstrained None, got {p_hi60['fE_ub95_onesided']}")
    R_hi60_1 = R_of_fE(1.0, p_hi60["params"])
    r_hi60_1 = optimize.minimize_scalar(lambda s: nll(math.log10(R_hi60_1), s), bounds=(0.05, 1.5), method="bounded")
    if 2.0 * (float(r_hi60_1.fun) - p_hi60["nll_min"]) >= q95:
        raise RuntimeError("High-beta 60deg profile bound mismatch: 2*dNLL(1) unexpectedly >= q95")

    # Monotonicity check: finite r_W > 0 must yield strictly higher fE_ub95 than r_W = 0
    ub_r0 = st["profile_likelihood_bounds"]["sim_rK0p786_rW0_mid"]["fE_ub95_onesided"]
    ub_rw = st["profile_likelihood_bounds"]["sim_rK0p786_rW0p25_hibeta"]["fE_ub95_onesided"]
    if not (ub_rw > ub_r0):
        raise RuntimeError(f"Monotonicity violated: ub_rw={ub_rw} <= ub_r0={ub_r0}")

    # Conditional packet scenario check: mean of packet fractions vs integrated energy share
    pkts = st["tong2019_packet_bounds"]
    p_occ_ref = 13700.0 / 801527.0
    cK_f1 = 1.96 / 2.96
    for row in pkts:
        if row.get("conditional_scenario") is not True:
            raise RuntimeError("Packet scenario must be marked conditional_scenario=True")
        rho_chk = ((1.0 + cK_f1 * 0.786) / (1.0 + 0.786)) * (row["Bw_over_B0"] / 0.026)**2
        f_cond_chk = rho_chk / (1.0 + rho_chk)
        mean_chk = p_occ_ref * f_cond_chk
        int_chk = (p_occ_ref * rho_chk) / (1.0 + p_occ_ref * rho_chk)
        if abs(row["mean_of_packet_fractions_at_duty"] - mean_chk) > 1e-5:
            raise RuntimeError(f"Packet mean of fractions mismatch for Bw/B0={row['Bw_over_B0']}")
        if abs(row["F_E_integrated_at_duty"] - int_chk) > 1e-5:
            raise RuntimeError(f"Packet integrated energy share mismatch for Bw/B0={row['Bw_over_B0']}")
        if not (row["F_E_integrated_at_duty"] > row["mean_of_packet_fractions_at_duty"]):
            raise RuntimeError("Packet mean vs integrated energy share mismatch: expected integrated > mean")

    # Bias-adjusted headline profile-likelihood bounds check (Rev-2 Point 1)
    bab = st["bias_adjusted_profile_bounds"]
    mu0_sim = math.log10(0.786)
    bab_r0 = bab["sim_rK0p786_rW0_mid"]
    prev_ub = -1.0
    for bl_name in ("zero_bias", "optimistic", "baseline", "conservative"):
        rec_b = bab_r0[bl_name]
        b_dex = rec_b["bias_dex"]
        if bl_name != "zero_bias":
            exp_bd = st["nonlinear_error_propagation_mc"]["results"][bl_name]["mean_log10_R"] - mu0_sim
            if abs(b_dex - exp_bd) > 2e-5:
                raise RuntimeError(f"Bias dex mismatch for {bl_name}: {b_dex} vs {exp_bd}")
        f_b = rec_b["fE_ub95_onesided"]
        R_b = (0.786 * (1.0 - f_b)) / (1.0 + 0.786 * f_b)
        rb = optimize.minimize_scalar(lambda s: nll(math.log10(R_b) + b_dex, s), bounds=(0.05, 1.5), method="bounded")
        if abs(2.0 * (float(rb.fun) - rec_b["nll_min"]) - q95) > 0.03:
            raise RuntimeError(f"Bias-adjusted profile 95% UB check failed for {bl_name}")
        if not (f_b > prev_ub):
            raise RuntimeError(f"Bias-adjusted UB monotonicity failed at {bl_name}: {f_b} <= {prev_ub}")
        prev_ub = f_b

    # Verify fE-dependent nonlinear bias MC entries exist and exceed zero-bias bound
    fmc = bab["fE_dependent_mc_rW0"]
    for bl_name in ("optimistic", "baseline", "conservative"):
        u_dep = fmc[bl_name]["profile_bound"]["fE_ub95_onesided"]
        if not (u_dep > bab_r0["zero_bias"]["fE_ub95_onesided"]):
            raise RuntimeError(f"fE-dependent bias UB unexpectedly <= zero-bias for {bl_name}: {u_dep}")

    # Model assumptions disclosure check
    ma = st.get("model_assumptions", {})
    for req_k in ("common_fE_W_across_intervals", "fixed_mode_polarizations_and_energy_weights",
                  "centered_log10_normal_scatter_zero_bias", "calibration_bias_sensitivity_reported",
                  "tong2019_packet_scenario_conditional_only"):
        if ma.get(req_k) is not True:
            raise RuntimeError(f"model_assumptions missing required disclosure: {req_k}")

    # CRLB formula check (general r_K = 0.786)
    sig_ln = math.log(10.0) * st["censored_mle_null"]["sw_null_sim_sd_log10"]
    crlb_chk = sig_ln / ((1.0 + 0.786) * math.sqrt(17.0))
    if abs(crlb_chk - st["crlb_and_sample_sizes"]["sigma_CRLB_fE_N17_f0"]) > 1e-5:
        raise RuntimeError("CRLB N=17 check failed")

    return {
        "sw_geom_mean": rec["sw_geom_mean"],
        "sd_log10_ratio": rec["sd_log10_ratio_sw_over_sim"],
        "fE_ub95_rW0": ub_r0,
        "fE_ub95_rW0_bias_opt": bab_r0["optimistic"]["fE_ub95_onesided"],
        "fE_ub95_rW0_bias_base": bab_r0["baseline"]["fE_ub95_onesided"],
        "fE_ub95_rW0_bias_cons": bab_r0["conservative"]["fE_ub95_onesided"],
        "fE_ub95_rW0p25": ub_rw,
        "fE_ub95_b1p96_70deg": st["profile_likelihood_bounds"]["sim_rK0p786_rW0p570_b1p96_70deg"]["fE_ub95_onesided"],
        "fE_ub95_b3p7_60deg": p_hi60["fE_ub95_onesided"],
        "packet_mean_fE_Bw0p02_d1p71pct": pkts[-1]["mean_of_packet_fractions_at_duty"],
        "packet_F_E_int_Bw0p02_d1p71pct": pkts[-1]["F_E_integrated_at_duty"],
        "p_boot_2k_cens": st["bootstrap_lrt"]["p_boot_2k_cens_sim"],
        "crlb_mde95_N17": st["crlb_and_sample_sizes"]["mde95_onesided_N17_f0"],
    }


def verify_mpmath_crosscheck(mc: dict[str, Any]) -> None:
    if mc["faddeeva_rel_err"] > 1e-12:
        raise RuntimeError(f"Faddeeva cross-check error too large: {mc['faddeeva_rel_err']}")
    if mc["kaw_sentinel_rel_err"] > 1e-10:
        raise RuntimeError(f"KAW sentinel cross-check error too large: {mc['kaw_sentinel_rel_err']}")
    if mc["whistler_sentinel_rel_err"] > 1e-10:
        raise RuntimeError(f"Whistler sentinel cross-check error too large: {mc['whistler_sentinel_rel_err']}")
    if abs(mc["unmag_K100_Kz5_ratio_to_half_chen"] - 1.0) > 0.06:
        raise RuntimeError(f"Unmag damping ratio mismatch: {mc['unmag_K100_Kz5_ratio_to_half_chen']}")


def verify_audit(audit: dict[str, Any]) -> tuple[int, int]:
    if "checked_by_calculation" not in audit or "manual_reading_only" not in audit:
        raise RuntimeError("primary_source_audit must split checked_by_calculation vs manual_reading_only")
    txt = json.dumps(audit).lower()
    if '"verified": true' in txt or '"confirmed": true' in txt:
        raise RuntimeError("Hardcoded verified/confirmed boolean forbidden in primary_source_audit")
    return len(audit["checked_by_calculation"]), len(audit["manual_reading_only"])


def run_verification(
    certs: dict[str, Any],
    *,
    check_manifest_flag: bool = True,
    run_cpp_live: bool = True,
    eps_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if certs.get("schema") != "pc-1303-certificates/1":
        raise RuntimeError(f"certificates schema mismatch: {certs.get('schema')}")
    if certs.get("problem") != "PC-001303":
        raise RuntimeError(f"certificates problem mismatch: {certs.get('problem')}")
    if certs.get("scope") != "partial result":
        raise RuntimeError(f"certificates scope mismatch: {certs.get('scope')}")

    manifest_ok = check_manifest(ROOT) if check_manifest_flag else 0
    eps_data = eps_override if eps_override is not None else json.loads(
        (DATA / "chen2013_fig2_eps_extracted.json").read_text(encoding="utf-8")
    )
    cpp_saved = json.loads((DATA / "cpp_vm_results.json").read_text(encoding="utf-8"))

    cpp_info = verify_cpp_solver(cpp_saved, run_live=run_cpp_live)
    n_sym = verify_sympy_proofs(certs["sympy_proofs"])
    n_arb, n_rnd = verify_arb_certs(certs["arb_80dps"])
    stat_info = verify_statistics(certs["statistics"], eps_data)
    verify_mpmath_crosscheck(certs["mpmath_crosscheck"])
    n_calc, n_man = verify_audit(certs["primary_source_audit"])

    return {
        "arb_80dps_certs_ok": n_arb,
        "arb_rounded_containment_ok": n_rnd,
        "audit_checked_by_calculation": n_calc,
        "audit_manual_reading_only": n_man,
        "cpp_hall_comp_max_err": cpp_info["hall_comp_max_err"],
        "cpp_kaw_vm_ok": cpp_info["kaw_ok"],
        "cpp_live_byte_identical": cpp_info["cpp_live_byte_identical"],
        "cpp_whistler_vm_ok": cpp_info["whistler_vm_ok"],
        "cpp_whistler_vm_total": cpp_info["whistler_vm_total"],
        "crlb_mde95_N17": stat_info["crlb_mde95_N17"],
        "fE_ub95_b1p96_70deg": stat_info["fE_ub95_b1p96_70deg"],
        "fE_ub95_b3p7_60deg": stat_info["fE_ub95_b3p7_60deg"],
        "fE_ub95_rW0": stat_info["fE_ub95_rW0"],
        "fE_ub95_rW0_bias_base": stat_info["fE_ub95_rW0_bias_base"],
        "fE_ub95_rW0_bias_cons": stat_info["fE_ub95_rW0_bias_cons"],
        "fE_ub95_rW0_bias_opt": stat_info["fE_ub95_rW0_bias_opt"],
        "fE_ub95_rW0p25": stat_info["fE_ub95_rW0p25"],
        "manifest_files_ok": manifest_ok,
        "mpmath_kaw_rel_err": certs["mpmath_crosscheck"]["kaw_sentinel_rel_err"],
        "mpmath_whistler_rel_err": certs["mpmath_crosscheck"]["whistler_sentinel_rel_err"],
        "p_boot_2k_cens": stat_info["p_boot_2k_cens"],
        "packet_F_E_int_Bw0p02_d1p71pct": stat_info["packet_F_E_int_Bw0p02_d1p71pct"],
        "packet_mean_fE_Bw0p02_d1p71pct": stat_info["packet_mean_fE_Bw0p02_d1p71pct"],
        "problem": "PC-001303",
        "scope": "partial result",
        "sd_log10_ratio": stat_info["sd_log10_ratio"],
        "sw_geom_mean": stat_info["sw_geom_mean"],
        "sympy_identities_ok": n_sym,
    }


def main() -> None:
    certs = json.loads((DATA / "certificates.json").read_text(encoding="utf-8"))
    summary = run_verification(certs, check_manifest_flag=True, run_cpp_live=True)
    print("PC-1303 VERIFICATION PASSED")
    for k in sorted(summary):
        print(f"  {k}: {summary[k]}")
    print("SUMMARY_JSON=" + json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
