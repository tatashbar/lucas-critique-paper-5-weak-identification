"""A time-series design in which the subset Anderson-Rubin (minimum CUE) test with the reduced chi2_1 critical
value over-rejects although every moment condition holds.

Design.  Two instruments z_t in R^2 and u_t = (eps_t, W_t) in R^2, independent of each other, each a "rotating"
Gaussian VAR(1):   z_t = a R_w z_{t-1} + eta_t,   u_t = a R_w u_{t-1} + e_t,   R_w = rotation by the angle w,
eta_t, e_t ~ N(0, I_2).  Structural equation y_t = W_t gamma + eps_t with gamma = 0; E[z_t eps_t] = 0 holds and the
instruments are irrelevant (E[z_t W_t] = 0).  Moments g_t(gamma) = z_t (eps_t - W_t gamma): d = 2, one nuisance
coefficient, so the reduced critical value is the chi2_1 quantile.

PROPOSITION 3 (equal persistence).  The long-run covariance of n^{-1/2} sum_t u_t z_t' (a 2x2 matrix) has variance sp2 on the directions
I, J and sm2 on D, F, with
        L = sp2/sm2 = 1 + 4 a^2 sin(w)^2 / (1 - a^2)^2 ,
so by Theorem 1(b) (function size_at_zero of size_2x2.py) the asymptotic null rejection probability is size_at_zero(L, chi2_1 quantile).

This script (i) checks the long-run covariance formula against the sample covariance of the scaled moment sums,
(ii) compares the simulated rejection frequency (known long-run covariance) with the closed form.

Usage: python -X utf8 ts_example.py [T] [reps] [seed]
"""
import sys

import numpy as np
from scipy import stats

from explore_symmetric import stat_min_ar
from size_2x2 import size_at_zero

CHI1 = stats.chi2.ppf(0.95, 1)


def simulate_moments(a, w, T, reps, rng, burn=200):
    """Complex AR(1) representation of the rotating VAR: x_t = a e^{iw} x_{t-1} + noise."""
    rot = a * np.exp(1j * w)
    z = np.zeros(reps, dtype=complex); u = np.zeros(reps, dtype=complex)
    S = np.zeros((reps, 2, 2))
    for t in range(-burn, T):
        z = rot * z + rng.standard_normal(reps) + 1j * rng.standard_normal(reps)
        u = rot * u + rng.standard_normal(reps) + 1j * rng.standard_normal(reps)
        if t >= 0:
            S[:, 0, 0] += u.real * z.real; S[:, 0, 1] += u.real * z.imag
            S[:, 1, 0] += u.imag * z.real; S[:, 1, 1] += u.imag * z.imag
    return S / np.sqrt(T)        # X[r, i, j] = T^{-1/2} sum_t u_i z_j


def longrun_sigma(a, w):
    """Covariance of vec(X) (columns stacked) implied by Proposition 3."""
    I = np.array([1, 0, 0, 1.0]); J = np.array([0, -1, 1, 0.0]); D = np.array([1, 0, 0, -1.0]); F = np.array([0, 1, 1, 0.0])
    s0 = (1 + a * a) / (1 - a * a)                                    # sum_s a^{2|s|}
    s2 = (1 - a ** 4) / (1 - 2 * a * a * np.cos(2 * w) + a ** 4)      # sum_s a^{2|s|} cos(2 s w)
    g0 = 1.0 / (1 - a * a) ** 2                                       # product of the two stationary variances
    return g0 * (s0 * (np.outer(I, I) + np.outer(J, J)) + s2 * (np.outer(D, D) + np.outer(F, F))) / 2, s0 / s2


if __name__ == "__main__":
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261130
    rng = np.random.default_rng(seed)
    print(f"T = {T}, replications = {reps}, seed = {seed}; s.e. of a rejection frequency near 0.05: {np.sqrt(0.05*0.95/reps):.4f}")
    print("a | angle | L formula | max rel. error of long-run covariance | rejection, simulated | closed form (asymptotic)")
    for a, w in ((0.0, np.pi / 2), (0.5, np.pi / 2), (0.8, np.pi / 2), (0.9, np.pi / 2), (0.9, np.pi / 6), (0.8, 0.0)):
        Sigma, L = longrun_sigma(a, w)
        X = simulate_moments(a, w, T, reps, rng)
        V = X.transpose(0, 2, 1).reshape(reps, 4)                     # vec with columns stacked
        emp = V.T @ V / reps
        err = np.max(np.abs(emp - Sigma)) / np.max(np.abs(Sigma))
        Lf = 1 + 4 * a * a * np.sin(w) ** 2 / (1 - a * a) ** 2
        assert abs(L - Lf) < 1e-9 * Lf
        # the IV moment vector is X' (1, -gamma)': test singularity of X' (same family under transposition)
        rej = np.mean(stat_min_ar(X.transpose(0, 2, 1), Sigma) > CHI1)
        print(f"{a:.1f} | {w:.4f} | {Lf:8.3f} | {err:.3f} | {rej:.4f} | {size_at_zero(Lf, CHI1):.4f}", flush=True)
