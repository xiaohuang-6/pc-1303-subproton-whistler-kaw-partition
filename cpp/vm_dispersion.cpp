// Independent C++17 Full Magnetized Vlasov-Maxwell and Hall-MHD/EMHD
// Linear Dispersion Solver for PC-1303 (subproton KAW vs. oblique whistler).
//
// No external libraries required (standard C++17 + libm only).
// Implements:
//   1. Complex Faddeeva function w(z) = exp(-z^2) erfc(-i z) via Weideman (1994)
//      N=40 rational expansion in Im(z) >= 0 with exact reflection w(-z) = 2 exp(-z^2) - w(z)
//      for Im(z) < 0, plus Z(z) = i sqrt(pi) w(z).
//   2. Scaled modified Bessel functions Gamma_n(b) = I_n(b) exp(-b) via Miller
//      backward recurrence normalized by Gamma_0(b) + 2 sum_{k>=1} Gamma_k(b) = 1.
//   3. Exact Stix (1992) Ch. 10 isotropic-Maxwellian dielectric tensor identity
//      checks: k . M_s . k and (k . M_s)_y.
//   4. Full magnetized Vlasov-Maxwell KAW and oblique whistler dispersion roots,
//      eigenpolarizations, normalized density-to-magnetic ratios r = dn_tilde^2 / db_perp_tilde^2,
//      magnetic compressibilities c = db_z^2 / db_perp^2, and damping rates gamma / omega_r.
//   5. Unmagnetized-ion + isothermal-electron oblique whistler benchmark checking
//      amplitude damping against -sqrt(pi) beta_i^{-1} x_r exp(-x_r^2) at solved x_r
//      and against -sqrt(pi) beta_i^{-1} x_Chen exp(-x_Chen^2 - 1/beta_i) at Chen's x_Chen
//      (the printed -2 prefactor in Chen+2013 matches 2*gamma_amp/omega_0 in the massless-W_0 limit;
//      Chen+2013 does not specify whether gamma denotes amplitude or power damping).
//   6. Cold Hall-MHD oblique whistler compressibility c_W(theta) = sin^2(theta)/(1+cos^2(theta)).
//
// Output: deterministic JSON written to stdout (%.12e formatting for cross-host determinism).
// License: Apache-2.0.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using cd = std::complex<double>;
constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double SQRT_PI = 1.772453850905516027298167483341145183;
constexpr double MU_P_E = 1836.15267343;  // CODATA 2022 m_p / m_e

// Weideman (1994), SIAM J. Numer. Anal. 31, 1497-1518, N=40 rational expansion.
// Accurate to ~1e-14 in Im(z) >= 0; reflection used for Im(z) < 0.
struct FaddeevaWeideman {
    static constexpr int N = 40;
    double L;
    double a[N];  // Clenshaw/Horner coefficients for Z = (L + i z)/(L - i z)

    FaddeevaWeideman() {
        L = std::sqrt(static_cast<double>(N) / std::sqrt(2.0));
        // Compute Fourier-like coefficients on [-M, M] with M = 2*N:
        constexpr int M = 2 * N;
        constexpr int M2 = 2 * M;
        std::vector<double> f(M2, 0.0);
        for (int k = -M + 1; k < M; ++k) {
            double theta = static_cast<double>(k) * PI / static_cast<double>(M);
            double t = L * std::tan(0.5 * theta);
            double val = std::exp(-t * t) * (L * L + t * t);
            int idx = (k >= 0) ? k : (M2 + k);
            f[idx] = val;
        }
        // Real cosine DFT for a_n (n = 0..N-1), matching Weideman's fftshift convention:
        // a_n = (1/M2) sum_{j=0}^{M2-1} f_j cos(2 pi j (n+1) / M2) ? Actually:
        // Weideman Eq. (24): p(z) = sum_{n=0}^{N-1} a_n Z^n, where
        // f(t)*(L^2 + t^2) = sum_{k=-inf}^{inf} c_k e^{i k theta}, and
        // c_k = (1/M2) sum_{m} f_m e^{-i k (2 pi m / M2)}.
        // Then a_n = c_{N - 1 - n} (matching Weideman's MATLAB code: a = flipud(fft(f)/M2)).
        // Since f is even real, c_k is real and even! Let's compute c_k directly for k=1..N
        // Wait: Weideman's exact formula: f(t)*(L^2+t^2) = sum_{m=-(N-1)}^{N-1} c_m exp(i m theta)
        // with Z = (L + i z)/(L - i z) = exp(i theta) for z = t real, and the expansion of
        // w(z) = 1/(sqrt(pi)*(L - i z)) + (2/(L - i z)^2) * sum_{n=0}^{N-1} a_{n} Z^n,
        // where a_n = c_{n+1} (the POSITIVE harmonics m = 1..N, wait: check z = 0 => Z = 1, w(0) = 1!).
        // Even cleaner: compute exact Weideman MATLAB lines:
        //   M = 2*N; M2 = 2*M; k = [-M+1:1:M-1]'; theta = k*pi/M; t = L*tan(theta/2);
        //   f = [0; exp(-t.^2).*(L^2+t.^2)];  % length M2, index 0 corresponds to k = -M (t=inf -> 0)
        //   a = real(fft(fftshift(f)))/M2;
        //   a = flipud(a(2:N+1));  % a_0 = c_N, a_1 = c_{N-1}, ..., a_{N-1} = c_1
        //   Z = (L + i*z)./(L - i*z);
        //   p = polyval(a, Z);
        //   w = p./(L - i*z).^2 + 1./(sqrt(pi)*(L - i*z));
        // Note: fftshift(f) places k=0 at index 0, k=1..M-1 at 1..M-1, k=-M at M, k=-(M-1)..-1 at M+1..M2-1!
        // That matches our f[idx] EXACTLY!
        for (int n = 0; n < N; ++n) {
            int freq = N - n;  // a[0] = c_N, ..., a[N-1] = c_1
            double sum = 0.0;
            for (int j = 0; j < M2; ++j) {
                double ang = 2.0 * PI * static_cast<double>((static_cast<long long>(j) * freq) % M2)
                             / static_cast<double>(M2);
                sum += f[j] * std::cos(ang);
            }
            a[n] = sum / static_cast<double>(M2);
        }
    }

    cd w_uhp(const cd& z) const {
        // For very large |z| in Im(z) >= 0, use Laplace continued fraction to avoid
        // any cancellation in exp(-z^2) and rational denominator (accurate to < 1e-15).
        if (std::abs(z) > 12.0) {
            // w(z) = (i / sqrt(pi)) * [1 / (z - (1/2) / (z - 1 / (z - (3/2) / ...)))]
            // Evaluate backward with K=24 terms:
            cd cf(0.0, 0.0);
            for (int k = 28; k >= 1; --k) {
                cf = (0.5 * static_cast<double>(k)) / (z - cf);
            }
            return (cd(0.0, 1.0) / SQRT_PI) / (z - cf);
        }
        cd iz = cd(0.0, 1.0) * z;
        cd denom = L - iz;
        cd Z = (L + iz) / denom;
        // Horner evaluation of p(Z) = sum_{n=0}^{N-1} a[n] * Z^{N-1-n}
        cd p(a[0], 0.0);
        for (int n = 1; n < N; ++n) {
            p = p * Z + a[n];
        }
        return 2.0 * p / (denom * denom) + 1.0 / (SQRT_PI * denom);
    }

    cd w(const cd& z) const {
        if (z.imag() >= 0.0) {
            return w_uhp(z);
        }
        // Reflection for Im(z) < 0: w(z) = 2 exp(-z^2) - w(-z)
        cd mz = -z;
        cd ex = std::exp(-z * z);
        return 2.0 * ex - w_uhp(mz);
    }

    cd Z_fn(const cd& z) const {
        return cd(0.0, SQRT_PI) * w(z);
    }
};

static const FaddeevaWeideman FADDEEVA;

// Scaled modified Bessel functions Gamma_k(b) = I_k(b) exp(-b) for k = 0..nmax.
// Uses Miller backward recurrence + exact normalization Gamma_0 + 2 sum_{k>=1} Gamma_k = 1.
std::vector<double> compute_gamma_table(int nmax, double b) {
    std::vector<double> g(nmax + 1, 0.0);
    if (b == 0.0) {
        g[0] = 1.0;
        return g;
    }
    // For b very small and nmax large, compute accurately with enough guard terms.
    int mstart = std::max(nmax, static_cast<int>(std::ceil(b))) +
                 static_cast<int>(std::ceil(4.5 * std::sqrt(std::max(b, 1.0)))) + 55;
    // Actually use simple dynamic vector, rescaling when values grow huge.
    std::vector<double> tmp(std::max(mstart, nmax) + 2, 0.0);
    double inv_b = 1.0 / b;
    tmp[mstart] = 1.0;
    tmp[mstart + 1] = 0.0;
    for (int k = mstart; k >= 1; --k) {
        tmp[k - 1] = 2.0 * static_cast<double>(k) * inv_b * tmp[k] + tmp[k + 1];
        if (tmp[k - 1] > 1e150) {
            double sc = 1e-150;
            for (int j = k - 1; j <= mstart + 1; ++j) {
                tmp[j] *= sc;
            }
        }
    }
    double norm = tmp[0];
    for (int k = 1; k <= mstart; ++k) {
        norm += 2.0 * tmp[k];
    }
    for (int k = 0; k <= nmax; ++k) {
        g[k] = tmp[k] / norm;
    }
    return g;
}

struct Mat3 {
    cd m[3][3];
    Mat3() {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                m[i][j] = cd(0.0, 0.0);
    }
    cd det() const {
        return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
             - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
             + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    }
    Mat3 operator-(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] - o.m[i][j];
        return r;
    }
};

// Exact Stix (1992) Ch. 10 Eq. (53) contribution of isotropic Maxwellian species s
// to (omega^2 / c^2) * (epsilon_s - I) * d_i^2.
// Normalized units: d_i = 1, Omega_i = 1, v_A = 1.
Mat3 vm_eps_species(const cd& W, double Kp, double Kz, double beta,
                    double ms_mi, double sgn_q, int Nmax) {
    double ws = std::sqrt(beta / ms_mi);
    double Om = sgn_q / ms_mi;
    double b = 0.5 * Kp * Kp * beta * ms_mi;
    double absKz = std::abs(Kz);
    double skz = (Kz >= 0.0) ? 1.0 : -1.0;
    cd pref = (1.0 / ms_mi) * W / (absKz * ws);

    std::vector<double> gam = compute_gamma_table(Nmax + 1, b);
    auto Gn = [&](int n) -> double {
        int an = std::abs(n);
        return gam[an];
    };
    auto Gnp = [&](int n) -> double {
        int an = std::abs(n);
        double gm = (an == 0) ? gam[1] : gam[an - 1];
        double gp = gam[an + 1];
        return 0.5 * (gm + gp) - gam[an];
    };

    cd sxx(0.0), syy(0.0), sxy(0.0), szz(0.0), sxz(0.0), syz(0.0);
    double sqrt_2_over_b = (b > 0.0) ? std::sqrt(2.0 / b) : 0.0;
    double sqrt_2b = std::sqrt(2.0 * b);

    for (int n = -Nmax; n <= Nmax; ++n) {
        double g = Gn(n);
        double gp = Gnp(n);
        cd zn = (W - static_cast<double>(n) * Om) / (absKz * ws);
        cd Zn = FADDEEVA.Z_fn(zn);
        cd opz = 1.0 + zn * Zn;
        if (b > 0.0) {
            double n2b = static_cast<double>(n * n) / b;
            sxx += n2b * g * Zn;
            syy += (n2b * g - 2.0 * b * gp) * Zn;
            sxz += sgn_q * skz * sqrt_2_over_b * static_cast<double>(n) * g * opz;
        } else {
            if (std::abs(n) == 1) {
                sxx += 0.5 * Zn;
                syy += 0.5 * Zn;
            }
            // Limit b -> 0 of sqrt(2/b) * n * G_n: for n = +-1, G_1 ~ b/2, so sqrt(2/b)*b/2 = sqrt(b/2) -> 0.
        }
        sxy += cd(0.0, 1.0) * sgn_q * static_cast<double>(n) * gp * Zn;
        szz += 2.0 * zn * g * opz;
        syz += cd(0.0, -1.0) * skz * sqrt_2b * gp * opz;
    }

    // Exact Stix (1992) Ch. 10 Eq. (53) for B0 = +B0 z_hat:
    //   eps_xy = +i * sgn(q_s) * n * G'_n * Z   (Wait: check Hall limit w << |Om_e|, Om_i << w:
    //   ion -> 0, electron gives -i W, matching E + v_e x z_hat = 0 => B_z = -alpha dn for KAW!)
    sxy = -sxy;
    syz = -syz;
    Mat3 M;
    M.m[0][0] = pref * sxx;  M.m[0][1] = pref * sxy;   M.m[0][2] = pref * sxz;
    M.m[1][0] = -pref * sxy; M.m[1][1] = pref * syy;   M.m[1][2] = pref * syz;
    M.m[2][0] = pref * sxz;  M.m[2][1] = -pref * syz;  M.m[2][2] = pref * szz;
    return M;
}

// Compute dispersion matrix D = K^2 I - kk - (va_c*W)^2 I - ei - ee.
struct DispEval {
    Mat3 D, ei, ee;
};

DispEval build_vm(const cd& W, double Kp, double Kz, double bi, double be,
                  int Ni, int Ne, double va_c = 1e-4) {
    DispEval ev;
    ev.ei = vm_eps_species(W, Kp, Kz, bi, 1.0, 1.0, Ni);
    ev.ee = vm_eps_species(W, Kp, Kz, be, 1.0 / MU_P_E, -1.0, Ne);
    double K2 = Kp * Kp + Kz * Kz;
    cd dc = (va_c * W) * (va_c * W);
    Mat3 Kmat;
    Kmat.m[0][0] = Kz * Kz - dc; Kmat.m[0][2] = -Kp * Kz;
    Kmat.m[1][1] = K2 - dc;
    Kmat.m[2][0] = -Kp * Kz;     Kmat.m[2][2] = Kp * Kp - dc;
    ev.D = (Kmat - ev.ei) - ev.ee;
    return ev;
}

// Unmagnetized-ion + isothermal-electron (massless Hall) dispersion matrix.
struct UnmagEval {
    Mat3 D, ei, ee;
};

UnmagEval build_unmag(const cd& W, double Kp, double Kz, double bi, double be) {
    double K = std::sqrt(Kp * Kp + Kz * Kz);
    double K2 = K * K;
    cd x = W / (K * std::sqrt(bi));
    cd Zv = FADDEEVA.Z_fn(x);
    cd eps_iL = 2.0 * W * W / (K2 * bi) * (1.0 + x * Zv);
    cd eps_iT = W / (K * std::sqrt(bi)) * Zv;

    UnmagEval ev;
    double kk[3][3] = {
        {Kp * Kp / K2, 0.0, Kp * Kz / K2},
        {0.0, 0.0, 0.0},
        {Kp * Kz / K2, 0.0, Kz * Kz / K2}
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double dij = (i == j) ? 1.0 : 0.0;
            ev.ei.m[i][j] = eps_iT * (dij - kk[i][j]) + eps_iL * kk[i][j];
        }
    }
    ev.ee.m[0][1] = cd(0.0, -1.0) * W;
    ev.ee.m[1][0] = cd(0.0, 1.0) * W;
    ev.ee.m[1][2] = cd(0.0, -1.0) * (Kp / Kz) * W;
    ev.ee.m[2][1] = cd(0.0, 1.0) * (Kp / Kz) * W;
    ev.ee.m[2][2] = 2.0 * W * W / (Kz * Kz * be);

    Mat3 Kmat;
    Kmat.m[0][0] = Kz * Kz; Kmat.m[0][2] = -Kp * Kz;
    Kmat.m[1][1] = K2;
    Kmat.m[2][0] = -Kp * Kz; Kmat.m[2][2] = Kp * Kp;
    ev.D = (Kmat - ev.ei) - ev.ee;
    return ev;
}

// Compute best null vector E of a nearly singular 3x3 complex matrix via maximum-norm
// cross product of pairs of rows.
void null_vector_3x3(const Mat3& D, cd E[3], double& rel_res) {
    int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    double best_norm = -1.0;
    for (int p = 0; p < 3; ++p) {
        int r0 = pairs[p][0], r1 = pairs[p][1];
        cd c[3] = {
            D.m[r0][1] * D.m[r1][2] - D.m[r0][2] * D.m[r1][1],
            D.m[r0][2] * D.m[r1][0] - D.m[r0][0] * D.m[r1][2],
            D.m[r0][0] * D.m[r1][1] - D.m[r0][1] * D.m[r1][0]
        };
        double nrm = std::sqrt(std::norm(c[0]) + std::norm(c[1]) + std::norm(c[2]));
        if (nrm > best_norm) {
            best_norm = nrm;
            for (int k = 0; k < 3; ++k) E[k] = c[k] / (nrm > 0.0 ? nrm : 1.0);
        }
    }
    double maxD = 0.0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            maxD = std::max(maxD, std::abs(D.m[i][j]));
    double res = 0.0;
    for (int i = 0; i < 3; ++i) {
        cd s(0.0);
        for (int j = 0; j < 3; ++j) s += D.m[i][j] * E[j];
        res += std::norm(s);
    }
    rel_res = std::sqrt(res) / (maxD > 0.0 ? maxD : 1.0);
}

// Central-difference damped complex Newton solver on scaled det(D(W)) = 0.
template <typename MatFunc>
bool solve_root_mat(MatFunc&& make_D, cd W0, cd& W_out,
                    double min_re = 0.0, double max_re = 1e9, int max_iter = 200) {
    auto eval = [&](const cd& w) -> cd {
        Mat3 D = make_D(w);
        double mx = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                mx = std::max(mx, std::abs(D.m[i][j]));
        if (mx == 0.0 || !std::isfinite(mx)) return cd(1e30, 0.0);
        // Scale rows by max row norm for optimal conditioning
        double rs[3];
        for (int i = 0; i < 3; ++i) {
            rs[i] = std::max({std::abs(D.m[i][0]), std::abs(D.m[i][1]), std::abs(D.m[i][2])});
            if (rs[i] == 0.0) return cd(0.0, 0.0);
            for (int j = 0; j < 3; ++j) D.m[i][j] /= rs[i];
        }
        return D.det();
    };
    cd W = W0;
    cd fW = eval(W);
    for (int it = 0; it < max_iter; ++it) {
        if (std::abs(fW) < 1e-14) {
            W_out = W;
            return std::isfinite(std::abs(W));
        }
        double scale = std::max(1e-3, std::abs(W));
        cd h = cd(1e-6 * scale, 0.0);
        cd df = (eval(W + h) - eval(W - h)) / (2.0 * h);
        if (std::abs(df) == 0.0 || !std::isfinite(std::abs(df))) return false;
        cd step = fW / df;
        double max_step = 0.25 * scale;
        if (std::abs(step) > max_step) step *= (max_step / std::abs(step));
        double lam = 1.0;
        bool accepted = false;
        cd W_new = W, f_new = fW;
        while (lam >= 1.0 / 1024.0) {
            W_new = W - lam * step;
            if (W_new.real() >= min_re && W_new.real() <= max_re && std::isfinite(std::abs(W_new))) {
                f_new = eval(W_new);
                if (std::isfinite(std::abs(f_new)) && std::abs(f_new) < 1.01 * std::abs(fW)) {
                    accepted = true;
                    break;
                }
            }
            lam *= 0.5;
        }
        if (!accepted) {
            W_out = W;
            return std::abs(fW) < 1e-8;
        }
        W = W_new;
        fW = f_new;
        if (std::abs(lam * step) < 1e-12 * scale) {
            W_out = W;
            return std::isfinite(std::abs(W)) && std::abs(fW) < 1e-8;
        }
    }
    W_out = W;
    return std::isfinite(std::abs(W)) && std::abs(fW) < 1e-8;
}

struct ModeMetrics {
    bool ok = false;
    cd W{0.0, 0.0};
    double rel_res = 0.0;
    double qn_err = 0.0;
    double dn2_over_B2 = 0.0;
    double r_norm = 0.0;
    double c_comp = 0.0;   // |Bz|^2 / (|Bx|^2 + |By|^2)
    double Bz2_over_B2 = 0.0;
    double E2_over_B2 = 0.0;
    double dn_Bz_cos = 0.0;  // cos phase between delta n and delta B_z (>0 fast/whistler, <0 KAW/slow)
};

ModeMetrics extract_metrics(const Mat3& D, const Mat3& ei, const Mat3& ee,
                            const cd& W, double Kp, double Kz, double bi, double be) {
    ModeMetrics mm;
    mm.W = W;
    cd E[3];
    null_vector_3x3(D, E, mm.rel_res);
    cd Bx = -Kz * E[1] / W;
    cd By = (Kz * E[0] - Kp * E[2]) / W;
    cd Bz = Kp * E[1] / W;
    double Bp2 = std::norm(Bx) + std::norm(By);
    double Bz2 = std::norm(Bz);
    double B2 = Bp2 + Bz2;
    double E2 = std::norm(E[0]) + std::norm(E[1]) + std::norm(E[2]);
    cd eiE[3] = {0.0, 0.0, 0.0}, eeE[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            eiE[i] += ei.m[i][j] * E[j];
            eeE[i] += ee.m[i][j] * E[j];
        }
    }
    cd dni = cd(0.0, -1.0) * (Kp * eiE[0] + Kz * eiE[2]) / (W * W);
    cd dne = cd(0.0, 1.0) * (Kp * eeE[0] + Kz * eeE[2]) / (W * W);
    mm.qn_err = std::abs(dne) > 0.0 ? std::abs(dni / dne - 1.0) : 1.0;
    mm.dn2_over_B2 = std::norm(dne) / B2;
    double alpha = 0.5 * (bi + be);
    mm.r_norm = alpha * (1.0 + alpha) * std::norm(dne) / Bp2;
    mm.c_comp = Bz2 / Bp2;
    mm.Bz2_over_B2 = Bz2 / B2;
    mm.E2_over_B2 = E2 / B2;
    double denom = std::abs(dne) * std::abs(Bz);
    mm.dn_Bz_cos = (denom > 0.0) ? (dne * std::conj(Bz)).real() / denom : 0.0;
    mm.ok = (mm.rel_res < 1e-8 && mm.W.real() > 0.0);
    return mm;
}

std::string fmt(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.12e", v);
    return std::string(buf);
}

// Compute full magnetized VM mode with harmonic convergence check (Ni vs Ni+15).
ModeMetrics solve_vm_mode(double Kp, double Kz, double bi, double be, cd Wg, int Ni, int Ne,
                          double* harmonic_diff = nullptr, double min_re = 0.0, double max_re = 1e9) {
    cd W1, W2;
    bool ok1 = solve_root_mat([&](const cd& w) { return build_vm(w, Kp, Kz, bi, be, Ni, Ne).D; },
                              Wg, W1, min_re, max_re);
    if (!ok1) return ModeMetrics{};
    DispEval ev1 = build_vm(W1, Kp, Kz, bi, be, Ni, Ne);
    ModeMetrics mm = extract_metrics(ev1.D, ev1.ei, ev1.ee, W1, Kp, Kz, bi, be);
    if (harmonic_diff) {
        bool ok2 = solve_root_mat([&](const cd& w) { return build_vm(w, Kp, Kz, bi, be, Ni + 15, Ne + 2).D; },
                                  W1, W2, min_re, max_re);
        *harmonic_diff = ok2 ? std::abs(W2 - W1) / std::abs(W1) : 1.0;
    }
    return mm;
}

}  // namespace

int main() {
    std::cout << "{\n";
    std::cout << "  \"schema\": \"pc-1303-cpp-vm/1\",\n";
    std::cout << "  \"mu_p_e\": " << fmt(MU_P_E) << ",\n";

    // 1. Exact Stix electrostatic & y-component identity checks + Faddeeva sanity
    {
        cd z_test(1.7, 0.35);
        cd w_ref = FADDEEVA.w(z_test);
        cd W(0.37, -0.05);
        double Kp = 3.1, Kz = 0.2;
        double kv[3] = {Kp, 0.0, Kz};

        auto check_species = [&](double beta, double ms_mi, double sgn_q, int Nm,
                                 double& err_kmk, double& err_kmy) {
            Mat3 M = vm_eps_species(W, Kp, Kz, beta, ms_mi, sgn_q, Nm);
            cd lhs(0.0), ky(0.0);
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) lhs += kv[i] * M.m[i][j] * kv[j];
                ky += kv[i] * M.m[i][1];
            }
            double ws = std::sqrt(beta / ms_mi);
            double Om = sgn_q / ms_mi;
            double b = 0.5 * Kp * Kp * beta * ms_mi;
            std::vector<double> gam = compute_gamma_table(Nm + 1, b);
            cd s1(0.0), s2(0.0);
            for (int n = -Nm; n <= Nm; ++n) {
                int an = std::abs(n);
                double g = gam[an];
                double gp = 0.5 * (((an == 0) ? gam[1] : gam[an - 1]) + gam[an + 1]) - g;
                cd zn = (W - static_cast<double>(n) * Om) / (std::abs(Kz) * ws);
                cd Zn = FADDEEVA.Z_fn(zn);
                s1 += g * (W / (std::abs(Kz) * ws)) * Zn;
                s2 += gp * Zn;
            }
            cd rhs = (2.0 * W * W / beta) * (1.0 + s1);
            cd ky_rhs = (1.0 / ms_mi) * (W / (std::abs(Kz) * ws)) * cd(0.0, -1.0) * Kp * (W / std::abs(Om)) * s2;
            err_kmk = std::abs(lhs - rhs) / std::abs(rhs);
            err_kmy = std::abs(ky - ky_rhs) / std::abs(ky_rhs);
        };
        double ei_kmk = 0, ei_kmy = 0, ee_kmk = 0, ee_kmy = 0;
        check_species(1.96, 1.0, 1.0, 40, ei_kmk, ei_kmy);
        check_species(1.96, 1.0 / MU_P_E, -1.0, 6, ee_kmk, ee_kmy);
        std::cout << "  \"stix_identity_checks\": {\n";
        std::cout << "    \"w_test_re\": " << fmt(w_ref.real()) << ", \"w_test_im\": " << fmt(w_ref.imag()) << ",\n";
        std::cout << "    \"ion_kMk_rel_err\": " << fmt(ei_kmk) << ", \"ion_kMy_rel_err\": " << fmt(ei_kmy) << ",\n";
        std::cout << "    \"ele_kMk_rel_err\": " << fmt(ee_kmk) << ", \"ele_kMy_rel_err\": " << fmt(ee_kmy) << "\n";
        std::cout << "  },\n";
    }

    // 2. Full magnetized Vlasov-Maxwell KAW sweep across Chen+2013 band (5 <= k_perp rho_i <= 14)
    //    Convention: rho_i = sqrt(T_i/m_i)/Omega_i = sqrt(beta_i/2) * d_i (matching Chen+2013 Eq. (1)-(3)
    //    and Boldyrev+2013/Howes+2006 where b_i = k_perp^2 rho_i^2 = (1/2) K_p^2 beta_i).
    std::cout << "  \"kaw_vm_sweep\": [\n";
    {
        struct Case { double kprhoi; double Kz; double bi; double be; };
        std::vector<Case> cases = {
            // Exact Chen+2013 Fig. 1 beta (beta_i = beta_e = 1.96)
            {5.0,  0.01, 1.96, 1.96},
            {7.1,  0.01, 1.96, 1.96},
            {10.0, 0.01, 1.96, 1.96},
            {14.0, 0.01, 1.96, 1.96},
            // Mid beta (beta_i = beta_e = 1.0)
            {5.0,  0.01, 1.0,  1.0},
            {7.1,  0.01, 1.0,  1.0},
            {10.0, 0.01, 1.0,  1.0},
            {14.0, 0.01, 1.0,  1.0},
            // Chen+2013 low-beta corner (beta_i=0.29, beta_e=0.40)
            {5.0,  0.01, 0.29, 0.40},
            {7.1,  0.01, 0.29, 0.40},
            {10.0, 0.01, 0.29, 0.40},
            {14.0, 0.01, 0.29, 0.40},
            // Chen+2013 high-beta corner (beta_i=3.7, beta_e=5.5)
            {5.0,  0.01, 3.7,  5.5},
            {7.1,  0.01, 3.7,  5.5},
            {10.0, 0.01, 3.7,  5.5},
            {14.0, 0.01, 3.7,  5.5},
            // T_i/T_e = 2 (hot ions) and T_i/T_e = 0.5 (hot electrons)
            {7.1,  0.01, 1.0,  0.5},
            {7.1,  0.01, 1.0,  2.0},
            // Finite k_z check (approaching Omega_i at k_perp rho_i = 7.1, beta_i = 1.96)
            {7.1,  0.05, 1.96, 1.96},
            {7.1,  0.10, 1.96, 1.96}
        };
        for (size_t idx = 0; idx < cases.size(); ++idx) {
            const auto& c = cases[idx];
            double Kp = c.kprhoi / std::sqrt(0.5 * c.bi);
            double alpha = 0.5 * (c.bi + c.be);
            double cK_asym = alpha / (1.0 + alpha);
            // Asymptotic subproton KAW guess: W = Kz * Kp * sqrt(alpha / (1 + alpha))
            double w_g = c.Kz * Kp * std::sqrt(alpha / (1.0 + alpha));
            // Slightly damp initial guess for electron Landau damping; scale Ni to resolve FLR b_i = k_p^2 rho_i^2
            int Ni_use = std::max(45, static_cast<int>(std::ceil(4.0 * c.kprhoi + 15.0)));
            cd Wg(0.95 * w_g, -0.15 * w_g);
            // For high-beta large k_perp rho_i, continue from k_perp rho_i = 5 -> target so we stay on KAW branch
            if (c.bi > 2.5 && c.kprhoi > 8.0) {
                double Kp0 = 7.1 / std::sqrt(0.5 * c.bi);
                double w0 = c.Kz * Kp0 * std::sqrt(alpha / (1.0 + alpha));
                ModeMetrics m0 = solve_vm_mode(Kp0, c.Kz, c.bi, c.be, cd(0.95 * w0, -0.20 * w0), 45, 4);
                int nsteps = 12;
                cd wc = m0.W;
                for (int s = 1; s <= nsteps; ++s) {
                    double kcur = 7.1 + (c.kprhoi - 7.1) * s / nsteps;
                    double Kpc = kcur / std::sqrt(0.5 * c.bi);
                    double wc_est = c.Kz * Kpc * std::sqrt(alpha / (1.0 + alpha));
                    ModeMetrics mc = solve_vm_mode(Kpc, c.Kz, c.bi, c.be,
                                                   cd(wc.real() * (kcur / (kcur - (c.kprhoi - 7.1) / nsteps)), wc.imag() * 1.15),
                                                   std::max(45, static_cast<int>(std::ceil(4.0 * kcur + 15.0))), 4,
                                                   nullptr, 0.4 * wc_est, 1.8 * wc_est);
                    if (mc.ok) wc = mc.W;
                }
                Wg = wc;
            }
            double hdiff = 0.0;
            ModeMetrics mm = solve_vm_mode(Kp, c.Kz, c.bi, c.be, Wg, Ni_use, 4, &hdiff, 0.4 * w_g, 1.8 * w_g);
            // Also evaluate Chen+2013 Eq. (3) estimator on the TRUE KAW mode!
            double r_est = mm.r_norm / (1.0 + mm.c_comp - cK_asym * mm.r_norm);
            std::cout << "    {\"k_perp_rho_i\": " << fmt(c.kprhoi)
                      << ", \"K_perp\": " << fmt(Kp)
                      << ", \"K_z\": " << fmt(c.Kz)
                      << ", \"beta_i\": " << fmt(c.bi)
                      << ", \"beta_e\": " << fmt(c.be)
                      << ", \"ok\": " << (mm.ok ? "true" : "false")
                      << ", \"omega_r\": " << fmt(mm.W.real())
                      << ", \"gamma\": " << fmt(mm.W.imag())
                      << ", \"gamma_over_omega\": " << fmt(mm.W.imag() / mm.W.real())
                      << ", \"rel_res\": " << fmt(mm.rel_res)
                      << ", \"qn_err\": " << fmt(mm.qn_err)
                      << ", \"harm_diff\": " << fmt(hdiff)
                      << ", \"dn2_over_B2\": " << fmt(mm.dn2_over_B2)
                      << ", \"r_K_norm\": " << fmt(mm.r_norm)
                      << ", \"r_K_eq3_est\": " << fmt(r_est)
                      << ", \"c_K_eff\": " << fmt(mm.c_comp)
                      << ", \"c_K_asym\": " << fmt(cK_asym)
                      << ", \"dn_Bz_cos\": " << fmt(mm.dn_Bz_cos)
                      << "}" << (idx + 1 < cases.size() ? "," : "") << "\n";
        }
    }
    std::cout << "  ],\n";

    // 3. Unmagnetized-ion + isothermal-electron oblique whistler benchmark:
    //    Compares amplitude damping gamma_amp/omega_r against -sqrt(pi) beta_i^-1 x_r exp(-x_r^2) at solved x_r
    //    and against -sqrt(pi) beta_i^-1 x_Chen exp(-x_Chen^2 - 1/beta_i) at Chen+2013's x_Chen = K_z/sqrt(beta_i)
    //    (printed -2 prefactor equals 2*gamma_amp/omega_0 in the massless-W_0 limit; power vs amplitude convention
    //    is not stated explicitly in Chen+2013), AND computes true r_W vs raw 0.5 (k_z d_i)^-4!
    std::cout << "  \"whistler_unmag_benchmark\": [\n";
    {
        struct WCase { double Kp; double Kz; double bi; double be; };
        std::vector<WCase> cases = {
            {100.0, 4.0,  1.0, 0.01},
            {100.0, 4.0,  1.0, 1.0},
            {100.0, 5.0,  1.0, 1.0},
            {100.0, 5.0,  0.5, 0.5},
            {100.0, 6.0,  2.0, 2.0},
            {200.0, 6.0,  1.0, 0.01},
            {10.0,  2.0,  1.0, 1.0},
            {10.0,  3.0,  1.0, 1.0},
            {10.0,  3.85, 3.7, 5.5},
            {20.0,  2.0,  1.0, 1.0},
            {20.0,  3.0,  1.0, 1.0}
        };
        for (size_t idx = 0; idx < cases.size(); ++idx) {
            const auto& c = cases[idx];
            double K = std::sqrt(c.Kp * c.Kp + c.Kz * c.Kz);
            cd Wg(1.02 * K * c.Kz, -0.005 * K * c.Kz);
            cd W;
            bool ok = solve_root_mat([&](const cd& w) { return build_unmag(w, c.Kp, c.Kz, c.bi, c.be).D; },
                                     Wg, W, 0.5 * K * c.Kz, 2.0 * K * c.Kz);
            UnmagEval ev = build_unmag(W, c.Kp, c.Kz, c.bi, c.be);
            ModeMetrics mm = extract_metrics(ev.D, ev.ei, ev.ee, W, c.Kp, c.Kz, c.bi, c.be);
            double x_r = W.real() / (K * std::sqrt(c.bi));
            double x_chen = c.Kz / std::sqrt(c.bi);
            double g_chen = -2.0 * SQRT_PI / c.bi * x_r * std::exp(-x_r * x_r);
            double g_exact_asym = 0.5 * g_chen;
            double g_exact_x_chen = -SQRT_PI / c.bi * x_chen * std::exp(-x_chen * x_chen);
            double g_exact_x_chen_shifted = g_exact_x_chen * std::exp(-1.0 / c.bi);
            double g_over_w = W.imag() / W.real();
            double alpha = 0.5 * (c.bi + c.be);
            double cK_asym = alpha / (1.0 + alpha);
            double r_eq3_est = mm.r_norm / (1.0 + mm.c_comp - cK_asym * mm.r_norm);
            std::cout << "    {\"K_perp\": " << fmt(c.Kp)
                      << ", \"K_z\": " << fmt(c.Kz)
                      << ", \"beta_i\": " << fmt(c.bi)
                      << ", \"beta_e\": " << fmt(c.be)
                      << ", \"ok\": " << (ok && mm.ok ? "true" : "false")
                      << ", \"x_r\": " << fmt(x_r)
                      << ", \"x_chen\": " << fmt(x_chen)
                      << ", \"W_over_KKz\": " << fmt(W.real() / (K * c.Kz))
                      << ", \"gamma_over_omega\": " << fmt(g_over_w)
                      << ", \"chen_gamma_over_omega\": " << fmt(g_chen)
                      << ", \"ratio_to_half_chen\": " << fmt(g_over_w / g_exact_asym)
                      << ", \"ratio_to_half_chen_at_x_chen\": " << fmt(g_over_w / g_exact_x_chen)
                      << ", \"ratio_to_half_chen_at_x_chen_exp_inv_bi\": " << fmt(g_over_w / g_exact_x_chen_shifted)
                      << ", \"dn2_over_B2\": " << fmt(mm.dn2_over_B2)
                      << ", \"chen_0p5_Kz_m4\": " << fmt(0.5 * std::pow(c.Kz, -4.0))
                      << ", \"r_W_norm\": " << fmt(mm.r_norm)
                      << ", \"r_W_eq3_est\": " << fmt(r_eq3_est)
                      << ", \"c_W\": " << fmt(mm.c_comp)
                      << ", \"qn_err\": " << fmt(mm.qn_err)
                      << ", \"dn_Bz_cos\": " << fmt(mm.dn_Bz_cos)
                      << "}" << (idx + 1 < cases.size() ? "," : "") << "\n";
        }
    }
    std::cout << "  ],\n";

    // 4. Full magnetized Vlasov-Maxwell oblique-to-quasiparallel whistler sweep
    //    Includes exact electron Landau + transit-time damping AND finite k_d_e + ion cyclotron harmonics!
    std::cout << "  \"whistler_vm_sweep\": [\n";
    {
        struct VCase { double K; double theta_deg; double bi; double be; int Ni; };
        std::vector<VCase> cases = {
            // beta_i = beta_e = 1.0, K = k*d_i = 7.1 and 10.0 across angle theta
            {7.1,  10.0, 1.0, 1.0, 65},
            {7.1,  30.0, 1.0, 1.0, 65},
            {7.1,  45.0, 1.0, 1.0, 60},
            {7.1,  60.0, 1.0, 1.0, 50},
            {7.1,  70.0, 1.0, 1.0, 45},
            {10.0, 10.0, 1.0, 1.0, 120},
            {10.0, 30.0, 1.0, 1.0, 110},
            {10.0, 45.0, 1.0, 1.0, 95},
            {10.0, 60.0, 1.0, 1.0, 75},
            {10.0, 70.0, 1.0, 1.0, 55},
            {10.0, 74.4, 1.0, 1.0, 50},
            // High-beta end of Chen+2013: beta_i = 3.7, beta_e = 5.5
            {7.1,  15.0, 3.7, 5.5, 75},
            {7.1,  45.0, 3.7, 5.5, 60},
            {7.1,  60.0, 3.7, 5.5, 50},
            // Low-beta end of Chen+2013: beta_i = 0.29, beta_e = 0.40
            {7.1,  15.0, 0.29, 0.40, 65},
            {7.1,  45.0, 0.29, 0.40, 60},
            {7.1,  60.0, 0.29, 0.40, 50},
            {7.1,  70.0, 0.29, 0.40, 45},
            // Chen+2013 Fig. 1 beta = 1.96
            {7.1,  20.0, 1.96, 1.96, 65},
            {7.1,  45.0, 1.96, 1.96, 55},
            {7.1,  60.0, 1.96, 1.96, 50},
            {7.1,  70.0, 1.96, 1.96, 40},
            // K = 5.0 and K = 14.0 at theta = 30 and 60 deg, beta = 1.0
            {5.0,  30.0, 1.0, 1.0, 45},
            {5.0,  60.0, 1.0, 1.0, 40},
            {14.0, 60.0, 1.0, 1.0, 125},
            {14.0, 70.0, 1.0, 1.0, 95},
            {14.0, 75.0, 1.0, 1.0, 75}
        };
        for (size_t idx = 0; idx < cases.size(); ++idx) {
            const auto& c = cases[idx];
            double th = c.theta_deg * PI / 180.0;
            double Kp = c.K * std::sin(th);
            double Kz = c.K * std::cos(th);
            // Cold-whistler frequency guess including finite k d_e: W = K * Kz / (1 + K^2 / mu)
            double w_cold = c.K * Kz / (1.0 + c.K * c.K / MU_P_E);
            // Enforce whistler frequency window [0.55*w_cold, 1.8*w_cold] to reject W=0 and slow/entropy modes
            cd W_seed(w_cold, -0.01 * w_cold);
            {
                cd Wu;
                if (solve_root_mat([&](const cd& w) { return build_unmag(w, Kp, Kz, c.bi, c.be).D; },
                                   cd(1.02 * w_cold, -0.02 * w_cold), Wu, 0.55 * w_cold, 1.8 * w_cold, 100)) {
                    W_seed = Wu;
                }
            }
            int Ni_use = std::max(c.Ni, static_cast<int>(std::ceil(w_cold + 4.0 * Kz * std::sqrt(c.bi) + 25.0)));
            double hdiff = 0.0;
            ModeMetrics mm = solve_vm_mode(Kp, Kz, c.bi, c.be, W_seed, Ni_use, 4, &hdiff, 0.55 * w_cold, 1.8 * w_cold);
            if (!mm.ok) {
                mm = solve_vm_mode(Kp, Kz, c.bi, c.be, cd(w_cold, -0.08 * w_cold), Ni_use, 4, &hdiff, 0.55 * w_cold, 1.8 * w_cold);
            }
            if (!mm.ok) {
                mm = solve_vm_mode(Kp, Kz, c.bi, c.be, cd(1.05 * w_cold, -0.20 * w_cold), Ni_use, 4, &hdiff, 0.55 * w_cold, 1.8 * w_cold);
            }
            double alpha = 0.5 * (c.bi + c.be);
            double cK_asym = alpha / (1.0 + alpha);
            double cW_hall = (std::sin(th) * std::sin(th)) / (1.0 + std::cos(th) * std::cos(th));
            double r_eq3_est = mm.ok ? mm.r_norm / (1.0 + mm.c_comp - cK_asym * mm.r_norm) : 0.0;
            std::cout << "    {\"K\": " << fmt(c.K)
                      << ", \"theta_deg\": " << fmt(c.theta_deg)
                      << ", \"K_perp\": " << fmt(Kp)
                      << ", \"K_z\": " << fmt(Kz)
                      << ", \"beta_i\": " << fmt(c.bi)
                      << ", \"beta_e\": " << fmt(c.be)
                      << ", \"ok\": " << (mm.ok ? "true" : "false")
                      << ", \"omega_r\": " << fmt(mm.W.real())
                      << ", \"gamma\": " << fmt(mm.W.imag())
                      << ", \"W_over_KKz\": " << fmt(mm.W.real() / (c.K * Kz))
                      << ", \"W_over_wcold\": " << fmt(mm.W.real() / w_cold)
                      << ", \"gamma_over_omega\": " << fmt(mm.W.imag() / mm.W.real())
                      << ", \"rel_res\": " << fmt(mm.rel_res)
                      << ", \"qn_err\": " << fmt(mm.qn_err)
                      << ", \"harm_diff\": " << fmt(hdiff)
                      << ", \"dn2_over_B2\": " << fmt(mm.dn2_over_B2)
                      << ", \"r_W_norm\": " << fmt(mm.r_norm)
                      << ", \"r_W_eq3_est\": " << fmt(r_eq3_est)
                      << ", \"c_W\": " << fmt(mm.c_comp)
                      << ", \"c_W_hall\": " << fmt(cW_hall)
                      << ", \"dn_Bz_cos\": " << fmt(mm.dn_Bz_cos)
                      << "}" << (idx + 1 < cases.size() ? "," : "") << "\n";
        }
    }
    std::cout << "  ],\n";

    // 5. Cold Hall-MHD / EMHD compressibility verification vs Chen & Boldyrev (2017) Eq. (B18)
    std::cout << "  \"cold_hall_mhd_compressibility\": [\n";
    {
        std::vector<double> thetas = {0.0, 15.0, 30.0, 45.0, 60.0, 74.418, 80.0, 88.5};
        double K = 10.0;
        for (size_t idx = 0; idx < thetas.size(); ++idx) {
            double th = thetas[idx] * PI / 180.0;
            double Kp = K * std::sin(th), Kz = K * std::cos(th);
            double W = K * Kz;
            // Exact cold Hall-MHD matrix: [[Kz^2, iW], [-iW, K^2]] [Ex, Ey]^T = 0
            // Eigenvector: Ex = -i W / Kz^2 * Ey = -i (K/Kz) Ey; Ez = 0.
            cd Ex(0.0, -K / Kz);
            cd Ey(1.0, 0.0);
            cd Bx = -Kz * Ey / W;
            cd By = Kz * Ex / W;
            cd Bz = Kp * Ey / W;
            double cW_num = std::norm(Bz) / (std::norm(Bx) + std::norm(By));
            double cW_exact = (std::sin(th) * std::sin(th)) / (1.0 + std::cos(th) * std::cos(th));
            double Bz2_B2 = std::norm(Bz) / (std::norm(Bx) + std::norm(By) + std::norm(Bz));
            std::cout << "    {\"theta_deg\": " << fmt(thetas[idx])
                      << ", \"c_W_num\": " << fmt(cW_num)
                      << ", \"c_W_exact\": " << fmt(cW_exact)
                      << ", \"abs_err\": " << fmt(std::abs(cW_num - cW_exact))
                      << ", \"Bz2_over_B2\": " << fmt(Bz2_B2)
                      << ", \"cb17_B18_diff\": " << fmt(std::abs(cW_exact - 1.0))
                      << "}" << (idx + 1 < thetas.size() ? "," : "") << "\n";
        }
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
    return 0;
}
