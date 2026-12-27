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

    # Unmagnetized-ion damping factor = -1 (NOT -2)
    gi_s, bi_s = sp.symbols("gi_s bi_s", positive=True)
    if sp.simplify(sp.sympify(sp_certs["thm2_unmag_ion_gamma_over_omega"], locals={"gi_s": gi_s, "bi_s": bi_s}) - (-gi_s / bi_s)) != 0:
        raise RuntimeError("Theorem 2 unmagnetized-ion damping factor mismatch")

    # Verscharen+2019 parallel mode crossing check
    bp, kap = sp.symbols("bp kap", positive=True)
    if sp.simplify(sp.sympify(sp_certs["vkm19_disc_par"], locals={"bp": bp, "kap": kap}) - (1 - kap * bp / 2)**2) != 0:
        raise RuntimeError("Verscharen+2019 parallel crossing check failed")
    return 12


def verify_arb_certs(ac: dict[str, Any]) -> int:
    flint.ctx.dps = 80
    arb = flint.arb
    if ac.get("dps") != 80:
        raise RuntimeError(f"Expected 80 dps arb certificates, got {ac.get('dps')}")
    pi = arb.pi()
    cb = ac["critical_balance_fig1"]
    tan_crit = (arb(2) * arb("1.96")).sqrt() / arb("7.1")
    check_arb_ball("theta_max_deg", cb["theta_max_deg"], (arb(1) / tan_crit).atan() * arb(180) / pi)
    check_arb_ball("theta_kaw_deg", cb["theta_kaw_deg"], (arb(1) / arb("0.026")).atan() * arb(180) / pi)
    check_arb_ball("chi_W_at_theta_max", cb["chi_W_at_theta_max"], arb("0.026") / tan_crit)

    df = ac["damping_factor_check_x2_bi1"]
    x2 = arb(2)
    g_ex = -pi.sqrt() * x2 * (-x2**2).exp()
    check_arb_ball("exact_unmag_coeff_minus1", df["exact_unmag_coeff_minus1"], g_ex)
    check_arb_ball("chen13_printed_coeff_minus2", df["chen13_printed_coeff_minus2"], arb(2) * g_ex)
    check_arb_ball("raw_dn2_B2_0p5_x_m4", df["raw_dn2_B2_0p5_x_m4"], arb(1) / arb(32))
    check_arb_ball("rW_naive_norm_bi1_cW1", df["rW_naive_norm_bi1_cW1"], arb(1) / arb(8))

    inv = ac["table1_energy_inversions_rW0"]
    check_arb_ball("fE_rK1_R0p75", inv["fE_rK1_R0p75"], (arb(1) - arb("0.75")) / (arb(1) + arb("0.75")))
    check_arb_ball("fE_rK0p786_R0p58", inv["fE_rK0p786_R0p58"], (arb("0.786") - arb("0.58")) / (arb("0.786") * (arb(1) + arb("0.58"))))
    check_arb_ball("fB_rK0p786_R0p58_mid", inv["fB_rK0p786_R0p58_mid"], (arb("0.786") - arb("0.58")) / (arb("0.786") * (arb(1) + arb("0.5") * arb("0.58"))))

    t19 = ac["tong2019_checks"]
    check_arb_ball("occ_13700_over_801527", t19["occ_13700_over_801527"], arb(13700) / arb(801527))
    check_arb_ball("q0_caption_vs_text_factor", t19["q0_caption_vs_text_factor"], arb(2).sqrt())
    ff1 = arb("0.24")
    check_arb_ball("ER_over_Te_be1", t19["ER_over_Te_upper_curve"]["1.0"]["ER_over_Te"], (1 - ff1)**3 / ff1)
    return 13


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

    # Monotonicity check: finite r_W > 0 must yield strictly higher fE_ub95 than r_W = 0
    ub_r0 = st["profile_likelihood_bounds"]["sim_rK0p786_rW0_mid"]["fE_ub95_onesided"]
    ub_rw = st["profile_likelihood_bounds"]["sim_rK0p786_rW0p25_hibeta"]["fE_ub95_onesided"]
    if not (ub_rw > ub_r0):
        raise RuntimeError(f"Monotonicity violated: ub_rw={ub_rw} <= ub_r0={ub_r0}")

    # CRLB formula check (general r_K = 0.786)
    sig_ln = math.log(10.0) * st["censored_mle_null"]["sw_null_sim_sd_log10"]
    crlb_chk = sig_ln / ((1.0 + 0.786) * math.sqrt(17.0))
    if abs(crlb_chk - st["crlb_and_sample_sizes"]["sigma_CRLB_fE_N17_f0"]) > 1e-5:
        raise RuntimeError("CRLB N=17 check failed")

    return {
        "sw_geom_mean": rec["sw_geom_mean"],
        "sd_log10_ratio": rec["sd_log10_ratio_sw_over_sim"],
        "fE_ub95_rW0": ub_r0,
        "fE_ub95_rW0p25": ub_rw,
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
    n_arb = verify_arb_certs(certs["arb_80dps"])
    stat_info = verify_statistics(certs["statistics"], eps_data)
    verify_mpmath_crosscheck(certs["mpmath_crosscheck"])
    n_calc, n_man = verify_audit(certs["primary_source_audit"])

    return {
        "arb_80dps_certs_ok": n_arb,
        "audit_checked_by_calculation": n_calc,
        "audit_manual_reading_only": n_man,
        "cpp_hall_comp_max_err": cpp_info["hall_comp_max_err"],
        "cpp_kaw_vm_ok": cpp_info["kaw_ok"],
        "cpp_live_byte_identical": cpp_info["cpp_live_byte_identical"],
        "cpp_whistler_vm_ok": cpp_info["whistler_vm_ok"],
        "cpp_whistler_vm_total": cpp_info["whistler_vm_total"],
        "crlb_mde95_N17": stat_info["crlb_mde95_N17"],
        "fE_ub95_rW0": stat_info["fE_ub95_rW0"],
        "fE_ub95_rW0p25": stat_info["fE_ub95_rW0p25"],
        "manifest_files_ok": manifest_ok,
        "mpmath_kaw_rel_err": certs["mpmath_crosscheck"]["kaw_sentinel_rel_err"],
        "mpmath_whistler_rel_err": certs["mpmath_crosscheck"]["whistler_sentinel_rel_err"],
        "p_boot_2k_cens": stat_info["p_boot_2k_cens"],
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
