"""Checks for Section 8 and Theorem 2 of the paper.

PART 1 (Theorem 2, closed form).  J regimes, k = 2 moments per regime, one coefficient (p = 1), irrelevant
instruments, regime covariance of the "conformal" form with ratio L (Theorem 1 of the paper), total variance 1.
In complex notation the regime moment matrix acts as  v -> p_j z + m_j conj(z),  p_j, m_j independent complex
normal with E|p_j|^2 = 2L/(L+1), E|m_j|^2 = 2/(L+1), and the profiled stability statistic is
        S = sum_j (|p_j|^2 + |m_j|^2) - 2 | sum_j p_j conj(m_j) |.
Checked against direct minimisation over directions; rejection frequencies at the sharpened critical value
(chi2 with 2J - 1 degrees of freedom) and at the projection value (chi2 with 2J); limit L -> infinity is chi2_{2J}.

PART 2 (Theorem 9, accounting identity), exact rational arithmetic on random integer matrices:
  for B_1, B_2 (k x p) and beta_1, beta_2:  a common beta with B_j beta = B_j beta_j (j = 1, 2) exists
  iff beta_1 - beta_2 lies in ker B_1 + ker B_2;  and
  rank B_1 + rank B_2 - rank [B_1; B_2] = p - dim(ker B_1 + ker B_2).

PART 3 (the solvable example: a_t = gamma E_t z_{t+1}, z_{t+1} = rho_j z_t + eps).  Limit experiment: in regime j
(b_hat_j, rho_hat_j) ~ N((gamma_j rho_j, rho_j) sqrt(n), I) independent across regimes.  Tests of gamma_1 = gamma_2:
  reduced: min-AR statistic of the 2 x 2 matrix [b_j, rho_j] against chi2_1;  projection: against chi2_2;
  Wald: (b_1/rho_1 - b_2/rho_2)^2 / delta-method variance against chi2_1.

Usage: python -X utf8 stability_checks.py [n_draws] [seed]
"""
import random
import sys

import numpy as np
import sympy as sp
from scipy import stats


def part1(n, rng):
    print("PART 1 (Theorem 2): sharpened critical value under the conformal covariance, irrelevant instruments")
    # check of the closed form against direct minimisation
    J, L = 2, 19.0
    sp2, sm2 = L / (L + 1), 1 / (L + 1)
    p = (rng.standard_normal((2000, J)) + 1j * rng.standard_normal((2000, J))) * np.sqrt(sp2)
    m = (rng.standard_normal((2000, J)) + 1j * rng.standard_normal((2000, J))) * np.sqrt(sm2)
    closed = (np.abs(p) ** 2 + np.abs(m) ** 2).sum(1) - 2 * np.abs((p * np.conj(m)).sum(1))
    z = np.exp(1j * np.linspace(0, np.pi, 4001))
    direct = np.min(np.abs(p[:, :, None] * z + m[:, :, None] * np.conj(z)) ** 2, axis=2) if False else \
        np.min((np.abs(p[:, :, None] * z[None, None, :] + m[:, :, None] * np.conj(z)[None, None, :]) ** 2).sum(1), axis=1)
    print(f"  closed form against minimisation over 4,001 directions (2,000 draws): max difference {np.max(np.abs(closed - direct)):.2e}")
    print("  J | L | rejection at chi2_{2J-1} q. | rejection at chi2_{2J} q. | limit P(chi2_{2J} > chi2_{2J-1} q.)")
    for J in (1, 2, 3):
        c_red = stats.chi2.ppf(0.95, 2 * J - 1); c_proj = stats.chi2.ppf(0.95, 2 * J)
        for L in (1.0, 9.0, 19.0, 99.0, 1e4):
            sp2, sm2 = L / (L + 1), 1 / (L + 1)
            p = (rng.standard_normal((n, J)) + 1j * rng.standard_normal((n, J))) * np.sqrt(sp2)
            m = (rng.standard_normal((n, J)) + 1j * rng.standard_normal((n, J))) * np.sqrt(sm2)
            S = (np.abs(p) ** 2 + np.abs(m) ** 2).sum(1) - 2 * np.abs((p * np.conj(m)).sum(1))
            print(f"  {J} | {L:g} | {np.mean(S > c_red):.4f} | {np.mean(S > c_proj):.4f} | {stats.chi2.sf(c_red, 2 * J):.4f}")


def part2(seed):
    rng = random.Random(seed)
    ok = 0
    for _ in range(300):
        p = rng.choice([1, 2, 3, 4]); k = rng.choice([1, 2, 3, 4])
        def rmat(r, c, rank):
            A = sp.Matrix(r, rank, lambda i, j: rng.randint(-3, 3)); Bm = sp.Matrix(rank, c, lambda i, j: rng.randint(-3, 3))
            return A * Bm if rank > 0 else sp.zeros(r, c)
        B1 = rmat(k, p, rng.randint(0, min(k, p))); B2 = rmat(k, p, rng.randint(0, min(k, p)))
        K1 = B1.nullspace(); K2 = B2.nullspace()
        Ksum = sp.Matrix.hstack(*(K1 + K2)) if (K1 + K2) else sp.zeros(p, 1)
        dim_sum = Ksum.rank()
        assert B1.rank() + B2.rank() - B1.col_join(B2).rank() == p - dim_sum
        b1 = sp.Matrix(p, 1, lambda i, j: rng.randint(-4, 4)); b2 = sp.Matrix(p, 1, lambda i, j: rng.randint(-4, 4))
        # common beta exists iff the stacked system is consistent
        A = B1.col_join(B2); rhs = (B1 * b1).col_join(B2 * b2)
        consistent = A.rank() == A.row_join(rhs).rank()
        in_sum = Ksum.rank() == Ksum.row_join(b1 - b2).rank()
        assert consistent == in_sum
        ok += 1
    print(f"PART 2 (Theorem 9): accounting identity and detectability criterion verified exactly on {ok} random instances")


def min_ar_rows(r1, r2):
    """Rows independent with identity covariance: S = smallest eigenvalue of r1 r1' + r2 r2'."""
    a = r1[:, 0] ** 2 + r2[:, 0] ** 2; d = r1[:, 1] ** 2 + r2[:, 1] ** 2; b = r1[:, 0] * r1[:, 1] + r2[:, 0] * r2[:, 1]
    return 0.5 * (a + d - np.sqrt((a - d) ** 2 + 4 * b * b))


def part3(n, rng):
    print("PART 3 (example of Section 8): solvable example, tests of gamma_1 = gamma_2 at nominal 5% (gamma = 2 in both regimes)")
    print("  sqrt(n) rho_1 | sqrt(n) rho_2 | reduced (chi2_1) | projection (chi2_2) | Wald on the ratio")
    c1 = stats.chi2.ppf(0.95, 1); c2 = stats.chi2.ppf(0.95, 2)
    g = 2.0
    for s1, s2 in ((30, 80), (3, 8), (1, 8), (0.3, 8), (0, 8), (1, 1), (0, 0), (3, -3)):
        r1 = rng.standard_normal((n, 2)) + np.array([g * s1, s1])
        r2 = rng.standard_normal((n, 2)) + np.array([g * s2, s2])
        S = min_ar_rows(r1, r2)
        g1 = r1[:, 0] / r1[:, 1]; g2 = r2[:, 0] / r2[:, 1]
        v = (1 + g1 ** 2) / r1[:, 1] ** 2 + (1 + g2 ** 2) / r2[:, 1] ** 2
        W = (g1 - g2) ** 2 / v
        print(f"  {s1:g} | {s2:g} | {np.mean(S > c1):.4f} | {np.mean(S > c2):.4f} | {np.mean(W > c1):.4f}")
    print("  (in this limit experiment the covariance is the identity, a Kronecker case: the reduced test is valid by")
    print("   Lemma 2 of the paper; with unequal error variances across regimes it is not Kronecker, see PART 4)")
    print("PART 4: same, regime 2 with different variances: (b_hat_2, rho_hat_2) ~ N(., diag(9, 0.25))")
    print("  sqrt(n) rho_1 | sqrt(n) rho_2 | reduced (chi2_1) | projection (chi2_2)")
    ang = np.linspace(0, np.pi, 2001)[:-1]
    W_ = np.stack([np.cos(ang), np.sin(ang)])
    h2 = np.array([9.0, 0.25])
    for s1, s2 in ((30, 80), (3, 8), (1, 2), (1, 0.5), (0.3, 0.5), (0, 2), (0, 0), (2, -1)):
        m = min(n, 100000)
        r1 = rng.standard_normal((m, 2)) + np.array([g * s1, s1])
        r2 = rng.standard_normal((m, 2)) * np.sqrt(h2) + np.array([g * s2, s2])
        best = np.full(m, np.inf)
        for i in range(0, W_.shape[1], 250):
            w = W_[:, i:i + 250]
            val = (r1 @ w) ** 2 + (r2 @ w) ** 2 / (h2[0] * w[0] ** 2 + h2[1] * w[1] ** 2)
            best = np.minimum(best, val.min(axis=1))
        print(f"  {s1:g} | {s2:g} | {np.mean(best > c1):.4f} | {np.mean(best > c2):.4f}", flush=True)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261130
    rng = np.random.default_rng(seed)
    print(f"draws per cell {n}, seed {seed}; s.e. near 0.05: {np.sqrt(0.05*0.95/n):.4f}")
    part1(n, rng)
    part2(seed)
    part3(n, rng)
