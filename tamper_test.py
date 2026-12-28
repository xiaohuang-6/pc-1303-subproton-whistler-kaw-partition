#!/usr/bin/env python3
"""29/29 adversarial tamper suite for PC-1303 verifier and manifest.

Each test mutates a single certificate, physical assumption, EPS bin count,
audit field, rounded Arb value, conditional-packet invariant, or manifest digest
(or invokes python3 -O / PYTHONOPTIMIZE=1) and asserts BOTH failure
AND an exact expected error substring.

License: Apache-2.0
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verify as V  # noqa: E402


def expect_err(label: str, fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        msg = str(exc)
        if substr not in msg:
            raise AssertionError(f"[{label}] wrong error: {msg!r} (expected {substr!r})")
        print(f"PASS TAMPER {label}: rejected with {msg!r}")
        return
    raise AssertionError(f"[{label}] unexpectedly PASSED!")


def main() -> None:
    certs = json.loads((ROOT / "data" / "certificates.json").read_text(encoding="utf-8"))
    eps_data = json.loads((ROOT / "data" / "chen2013_fig2_eps_extracted.json").read_text(encoding="utf-8"))

    # 1. Problem ID mismatch
    def t01():
        c = copy.deepcopy(certs)
        c["problem"] = "PC-999999"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("01_problem_id", t01, "certificates problem mismatch")

    # 2. Schema mismatch
    def t02():
        c = copy.deepcopy(certs)
        c["schema"] = "pc-0000-wrong/0"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("02_schema", t02, "certificates schema mismatch")

    # 3. Scope overclaim ("full solution" instead of "partial result")
    def t03():
        c = copy.deepcopy(certs)
        c["scope"] = "full solution"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("03_scope_overclaim", t03, "certificates scope mismatch")

    # 4. Theorem 1 energy residual tampered
    def t04():
        c = copy.deepcopy(certs)
        c["sympy_proofs"]["thm1_energy_residual"] = "1"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("04_thm1_energy", t04, "Theorem 1 energy invariant failed")

    # 5. Theorem 1 c_K identity tampered
    def t05():
        c = copy.deepcopy(certs)
        c["sympy_proofs"]["thm1_cK_residual"] = "alpha"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("05_thm1_cK", t05, "Theorem 1 c_K identity failed")

    # 6. Theorem 2 compressibility tampered to CB17 unqualified value 1
    def t06():
        c = copy.deepcopy(certs)
        c["sympy_proofs"]["thm2_cW_exact"] = "1"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("06_thm2_cW_cb17_overclaim", t06, "Theorem 2 stored c_W expression mismatch")

    # 7. Theorem 2 damping factor tampered to printed -2 instead of exact -1
    def t07():
        c = copy.deepcopy(certs)
        c["sympy_proofs"]["thm2_unmag_ion_gamma_over_omega"] = "-2*gi_s/bi_s"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("07_thm2_damping_factor2", t07, "Theorem 2 unmagnetized-ion damping factor mismatch")

    # 8. Theorem 3 f_B inversion tampered
    def t08():
        c = copy.deepcopy(certs)
        c["sympy_proofs"]["thm3_fB_inv_r0"] = "(rK - R)/rK"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("08_thm3_fB_inv", t08, "Theorem 3(b) stored f_B inversion mismatch")

    # 9. Theorem 3 f_E inversion tampered
    def t09():
        c = copy.deepcopy(certs)
        c["sympy_proofs"]["thm3_fE_inv_r0"] = "(rK - R)/(1 + R)"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("09_thm3_fE_inv", t09, "Theorem 3(c) stored f_E inversion mismatch")

    # 10. Theorem 4 B0 elasticity tampered
    def t10():
        c = copy.deepcopy(certs)
        c["sympy_proofs"]["thm4_el_B0_R0"] = "-4"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("10_thm4_B0_elast", t10, "Theorem 4(a) B0 elasticity mismatch")

    # 11. Arb 80-dps critical-balance angle perturbed
    def t11():
        c = copy.deepcopy(certs)
        c["arb_80dps"]["critical_balance_fig1"]["theta_max_deg"]["mid"] = "75.0"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("11_arb_theta_max", t11, "arb cert mismatch for theta_max_deg")

    # 12. Arb precision downgraded below 80 dps
    def t12():
        c = copy.deepcopy(certs)
        c["arb_80dps"]["dps"] = 53
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("12_arb_dps", t12, "Expected 80 dps arb certificates")

    # 13. Arb ball radius inflated
    def t13():
        c = copy.deepcopy(certs)
        c["arb_80dps"]["tong2019_checks"]["q0_caption_vs_text_factor"]["rad"] = "1e-10"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("13_arb_rad", t13, "arb cert radius out of range")

    # 14. EPS panel (a) count mutated (sum != 17)
    def t14():
        e = copy.deepcopy(eps_data)
        e["panel_a_solar_wind_log10_R"]["counts"][4] += 1
        V.run_verification(certs, check_manifest_flag=False, run_cpp_live=False, eps_override=e)
    expect_err("14_eps_count_sum", t14, "Panel (a) count sum != 17")

    # 15. Reconstructed SW geom mean perturbed
    def t15():
        c = copy.deepcopy(certs)
        c["statistics"]["eps_reconstruction"]["sw_geom_mean"] = 0.85
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("15_sw_geom_mean", t15, "SW geom mean mismatch")

    # 16. Profile 95% upper bound tampered too tight (violating dNLL = z_0.95^2/2)
    def t16():
        c = copy.deepcopy(certs)
        c["statistics"]["profile_likelihood_bounds"]["sim_rK0p786_rW0_mid"]["fE_ub95_onesided"] = 0.05
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("16_profile_ub95_too_tight", t16, "Profile 95% UB check failed")

    # 17. Monotonicity violation (finite r_W UB <= r_W=0 UB)
    def t17():
        c = copy.deepcopy(certs)
        c["statistics"]["profile_likelihood_bounds"]["sim_rK0p786_rW0p25_hibeta"]["fE_ub95_onesided"] = 0.10
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("17_monotonicity_rW", t17, "Monotonicity violated")

    # 18. Hardcoded verified=True injected into primary_source_audit
    def t18():
        c = copy.deepcopy(certs)
        c["primary_source_audit"]["checked_by_calculation"][0]["verified"] = True
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("18_hardcoded_verified", t18, "Hardcoded verified/confirmed boolean forbidden")

    # 19. Manifest digest tampered in temporary copy
    def t19():
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            (tr / "a.txt").write_text("hello\n", encoding="utf-8")
            (tr / "manifest.json").write_text(
                json.dumps({
                    "schema": "pc-manifest/1",
                    "problem": "PC-001303",
                    "files": {"a.txt": {"bytes": 6, "sha256": "0" * 64}},
                }),
                encoding="utf-8",
            )
            V.check_manifest(tr)
    expect_err("19_manifest_sha256", t19, "manifest sha256 mismatch")

    # 20. python3 -O refusal
    def t20():
        proc = subprocess.run(
            [sys.executable, "-B", "-O", str(ROOT / "verify.py")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
    expect_err("20_python_O_refused", t20, "Optimized Python (-O / -OO) is refused")

    # 21. PYTHONOPTIMIZE=1 refusal
    def t21():
        import os
        env = dict(os.environ)
        env["PYTHONOPTIMIZE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "verify.py")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
    expect_err("21_pythonoptimize_refused", t21, "Optimized Python (-O / -OO) is refused")

    # 22. Arb rounding containment tampered (old truncated -0.129854498 vs rounded -0.129854499)
    def t22():
        c = copy.deepcopy(certs)
        c["arb_80dps"]["rounded_report_checks"]["chen13_printed_coeff_minus2"] = {
            "rounded": "-0.129854498",
            "dp": 9,
            "interval": ["-0.1298544985", "-0.1298544975"],
        }
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("22_arb_rounding_containment", t22, "arb rounding containment failed")

    # 23. Exact 3x3 unmagnetized-ion determinant damping formula tampered
    def t23():
        c = copy.deepcopy(certs)
        c["sympy_proofs"]["thm2_unmag_full_gamma_over_omega"] = "-2*gi_s/bi_s"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("23_unmag_exact_det_damping", t23, "Theorem 2 exact determinant damping mismatch")

    # 24. High-beta 60deg profile bound tampered to claim a finite UB < 1
    def t24():
        c = copy.deepcopy(certs)
        c["statistics"]["profile_likelihood_bounds"]["sim_rK0p786_rW0p707_b3p7_60deg"]["fE_ub95_onesided"] = 0.50
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("24_high_beta_60deg_unconstrained", t24, "High-beta 60deg profile bound mismatch")

    # 25. Packet integrated energy share conflated with mean of packet fractions
    def t25():
        c = copy.deepcopy(certs)
        row = c["statistics"]["tong2019_packet_bounds"][-1]
        row["F_E_integrated_at_duty"] = row["mean_of_packet_fractions_at_duty"]
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("25_packet_mean_vs_integrated", t25, "Packet integrated energy share mismatch")

    # 26. C++17 unmagnetized-ion benchmark x_chen cold-ion shift tampered
    def t26():
        cpp_saved = json.loads((ROOT / "data" / "cpp_vm_results.json").read_text(encoding="utf-8"))
        cpp_bad = copy.deepcopy(cpp_saved)
        for r in cpp_bad["whistler_unmag_benchmark"]:
            if r["K_perp"] >= 100.0 and 4.0 <= r["x_r"] <= 5.5:
                r["ratio_to_half_chen_at_x_chen_exp_inv_bi"] = 1.5
                break
        V.verify_cpp_solver(cpp_bad, run_live=False)
    expect_err("26_cpp_x_chen_shift", t26, "unmag damping shift at x_chen mismatch")

    # 27. Bias-adjusted headline 95% UB tampered too tight
    def t27():
        c = copy.deepcopy(certs)
        c["statistics"]["bias_adjusted_profile_bounds"]["sim_rK0p786_rW0_mid"]["conservative"]["fE_ub95_onesided"] = 0.272
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("27_bias_adjusted_ub95", t27, "Bias-adjusted profile 95% UB check failed")

    # 28. Cold-ion x_r^2 - x_Chen^2 symbolic shift tampered
    def t28():
        c = copy.deepcopy(certs)
        c["sympy_proofs"]["thm2_cold_ion_xr2_minus_xc2"] = "0"
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("28_cold_ion_xr2_shift", t28, "Theorem 2 cold-ion x_r^2 - x_Chen^2 mismatch")

    # 29. Arb rounding containment tampered to omit exp(-1/beta_i) at x_Chen
    def t29():
        c = copy.deepcopy(certs)
        c["arb_80dps"]["rounded_report_checks"]["damp_xc_exp_inv_bi1"] = {
            "rounded": "-0.064927249",
            "dp": 9,
            "interval": ["-0.0649272495", "-0.0649272485"],
        }
        V.run_verification(c, check_manifest_flag=False, run_cpp_live=False)
    expect_err("29_arb_damp_xc_exp", t29, "arb rounding containment failed")

    print("TAMPER_TESTS_REJECTED=29/29")


if __name__ == "__main__":
    main()
