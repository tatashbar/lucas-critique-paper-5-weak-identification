"""The reduced-critical-value test with an ESTIMATED weight matrix, in the i.i.d. design of Section 9 of the paper.

Data: i.i.d. 2x2 matrices M_t = [Y_t, X_t] (Y_t, X_t in R^2), vec(M_t) ~ N(0, Sigma_L) with
Sigma_L = L (ii' + jj')/(L+1) + (dd' + ff')/(L+1), i, j, d, f the vectorised matrices I, J, D, F.
Moment function g_t(gamma) = Y_t - X_t gamma (two moments, one nuisance coefficient); E g_t(gamma) = 0 for
every gamma, the Jacobian E[-X_t] is zero.  Statistic, as in eq. (5) and (27) of arXiv 2507.01167 v1:
    AR_C = min over gamma of  n gbar(gamma)' Omega_hat(gamma)^{-1} gbar(gamma),
    Omega_hat(gamma) = n^{-1} sum_t g_t(gamma) g_t(gamma)'.
The test rejects when AR_C exceeds the 0.95 quantile of chi2_1.
Two versions of the minimum: over all directions (gamma in the extended real line) and over |gamma| <= 50
(a compact parameter space; this minimum is larger, so the test rejects at least as often).
Part 2 prints the limit values in 30-digit arithmetic.

Usage: python -X utf8 feasible_iid.py [n] [reps] [seed]
"""
import sys
import numpy as np
from scipy import stats
from size_2x2 import size_at_zero

CHI1 = stats.chi2.ppf(0.95, 1)
ANG = np.linspace(0.0, np.pi, 1441)[:-1]


def sigma_L(L):
    i = np.array([1, 0, 0, 1.0]); j = np.array([0, -1, 1, 0.0]); d = np.array([1, 0, 0, -1.0]); f = np.array([0, 1, 1, 0.0])
    return (L * (np.outer(i, i) + np.outer(j, j)) + np.outer(d, d) + np.outer(f, f)) / (L + 1)


def run(L, n, reps, rng, chunk=500):
    Lc = np.linalg.cholesky(sigma_L(L))
    rej_all = rej_cmp = 0
    compact = np.abs(np.cos(ANG)) * 50 >= np.abs(np.sin(ANG))      # w = (cos, sin) ~ (1, -gamma): |gamma| <= 50
    for start in range(0, reps, chunk):
        r = min(chunk, reps - start)
        V = rng.standard_normal((r, n, 4)) @ Lc.T                   # vec(M_t), columns stacked: (Y1, Y2, X1, X2)
        mbar = V.mean(axis=1)                                       # (r, 4)
        S2 = np.einsum("rti,rtj->rij", V, V) / n                    # (r, 4, 4) uncentred second moments
        best_all = np.full(r, np.inf); best_cmp = np.full(r, np.inf)
        for k, a in enumerate(ANG):
            w = np.array([np.cos(a), np.sin(a)])
            P = np.kron(w[None, :], np.eye(2))                      # vec(M) -> M w
            g = mbar @ P.T                                          # (r, 2)
            Om = np.einsum("ai,rij,bj->rab", P, S2, P)
            det = Om[:, 0, 0] * Om[:, 1, 1] - Om[:, 0, 1] ** 2
            q = (Om[:, 1, 1] * g[:, 0] ** 2 - 2 * Om[:, 0, 1] * g[:, 0] * g[:, 1] + Om[:, 0, 0] * g[:, 1] ** 2) / det
            best_all = np.minimum(best_all, n * q)
            if compact[k]:
                best_cmp = np.minimum(best_cmp, n * q)
        rej_all += np.sum(best_all > CHI1); rej_cmp += np.sum(best_cmp > CHI1)
    return rej_all / reps, rej_cmp / reps


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261130
    rng = np.random.default_rng(seed)
    print(f"n = {n}, replications = {reps}, seed = {seed}, nominal level 0.05")
    print("L | rejection, min over all gamma | s.e. | rejection, |gamma| <= 50 | limit formula (Theorem 1(b))")
    for L in (1.0, 19.0, 99.0):
        ra, rc = run(L, n, reps, rng)
        print(f"{L:5g} | {ra:.4f} | {np.sqrt(ra*(1-ra)/reps):.4f} | {rc:.4f} | {size_at_zero(L, CHI1):.4f}", flush=True)
    import mpmath as mp
    mp.mp.dps = 30
    c = mp.mpf(2) * mp.erfinv(mp.mpf("0.95")) ** 2                  # 0.95 quantile of chi2_1 = (Phi^{-1}(0.975))^2
    print("\n30-digit values: c = chi2_1 0.95 quantile =", c)
    print("limit L -> infinity of the size: exp(-c/2) =", mp.exp(-c / 2))
    def size(L):
        t = mp.sqrt(c); Q = lambda x: mp.erfc(x / mp.sqrt(2)) / 2
        return mp.exp(-t * t / 2) * (L / (L + 1) * mp.exp(-t * t / (2 * L)) - t * mp.sqrt(2 * mp.pi * L) / (L + 1) * Q(t / mp.sqrt(L))
                                     + 1 / (L + 1) * mp.exp(-L * t * t / 2) - t * mp.sqrt(2 * mp.pi * L) / (L + 1) * Q(mp.sqrt(L) * t))
    for L in (1, 9, 19, 99, 10**4, 10**8):
        print(f"size at L = {L}:", size(mp.mpf(L)))
