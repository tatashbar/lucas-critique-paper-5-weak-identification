"""Size of the minimum-distance singularity test for a 2x2 Gaussian matrix when the covariance is not Kronecker.

Family.  M_hat = M + E (2x2),  E = u1*I + u4*J + u2*D + u3*F  with
    I = [[1,0],[0,1]], J = [[0,1],[-1,0]], D = [[1,0],[0,-1]], F = [[0,1],[1,0]],
u1, u4 ~ N(0, sp2), u2, u3 ~ N(0, sm2), independent.  (Kronecker case: sp2 = sm2.)
det(u1 I + u4 J + u2 D + u3 F) = u1^2 + u4^2 - u2^2 - u3^2.
S = squared Omega-distance from M_hat to the set of singular matrices.  With L = sp2/sm2 and standardised
coordinates x = (u1, u4)/sqrt(sp2), y = (u2, u3)/sqrt(sm2):

    THEOREM 1(a) (closed form):  S = ( sqrt(L)*|x| - |y| )^2 / (1 + L).
    THEOREM 1(b) (size at X = 0; M in this file is the mean X of the paper), t = sqrt(c):
        P(S > c) = exp(-t^2/2) * [ L/(L+1) * exp(-t^2/(2L)) - t*sqrt(2*pi*L)/(L+1) * Q(t/sqrt(L))
                                 + 1/(L+1) * exp(-L*t^2/2) - t*sqrt(2*pi*L)/(L+1) * Q(sqrt(L)*t) ],
        Q = standard normal upper tail.   L -> infinity: P -> exp(-c/2) = P(chi2_2 > c).

This script checks (a) against a generic numerical minimiser (explore_cone.dist2_cone), checks (b) against
simulation, tabulates (b), finds the L at which the nominal-5% chi2_1 test has size exactly 5% at X = 0,
and profiles the rejection probability along singular M of growing norm.

Usage: python -X utf8 size_2x2.py [seed]
"""
import sys

import numpy as np
from scipy import optimize, stats

from explore_cone import dist2_cone

CHI1 = stats.chi2.ppf(0.95, 1)
CHI2 = stats.chi2.ppf(0.95, 2)


def S_closed(x, y, L):
    return (np.sqrt(L) * np.linalg.norm(x, axis=-1) - np.linalg.norm(y, axis=-1)) ** 2 / (1 + L)


def size_at_zero(L, c):
    t = np.sqrt(c)
    Q = stats.norm.sf
    return np.exp(-t * t / 2) * (L / (L + 1) * np.exp(-t * t / (2 * L)) - t * np.sqrt(2 * np.pi * L) / (L + 1) * Q(t / np.sqrt(L))
                                 + 1 / (L + 1) * np.exp(-L * t * t / 2) - t * np.sqrt(2 * np.pi * L) / (L + 1) * Q(np.sqrt(L) * t))


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261130
    rng = np.random.default_rng(seed)

    # --- Theorem 1(a) against the generic minimiser (cone L*(x1^2+x2^2) = y1^2+y2^2 in standardised coordinates)
    worst = 0.0
    for L in (1.0, 2.5, 19.0, 400.0):
        for _ in range(300):
            v = rng.standard_normal(4) * rng.choice([0.3, 1.0, 5.0])
            a = dist2_cone(v, (L, L, 1.0, 1.0))
            b = S_closed(v[:2], v[2:], L)
            worst = max(worst, abs(a - b) / (1 + b))
    print(f"Theorem 1(a): largest relative gap between closed form and numerical minimiser over 1200 points: {worst:.2e}")

    # --- Theorem 1(b) against simulation
    n = 2_000_000
    print(f"\nTheorem 1(b), size at X = 0, critical value = 0.95 quantile of chi2_1 ({CHI1:.4f}); simulation with {n} draws, seed {seed}")
    print("L = sp2/sm2 | correlation (L-1)/(L+1) | formula | simulation | formula at the chi2_2 quantile")
    for L in (1, 2, 3, 5, 9, 19, 99, 999, 1e6):
        x = rng.standard_normal((n, 2)); y = rng.standard_normal((n, 2))
        sim = np.mean(S_closed(x, y, L) > CHI1)
        print(f"{L:9g} | {(L-1)/(L+1):.4f} | {size_at_zero(L, CHI1):.5f} | {sim:.5f} | {size_at_zero(L, CHI2):.5f}")
    print(f"limit L -> infinity: P(chi2_2 > {CHI1:.4f}) = {np.exp(-CHI1/2):.5f};  P(chi2_2 > {CHI2:.4f}) = {np.exp(-CHI2/2):.5f}")
    Lstar = optimize.brentq(lambda L: size_at_zero(L, CHI1) - 0.05, 1.0, 1e3)
    print(f"size at X = 0 equals 0.05 at L* = {Lstar:.4f}, i.e. correlation {(Lstar-1)/(Lstar+1):.4f}; above it the chi2_1 test over-rejects at X = 0")

    # --- profile along singular M:  M = a*(I + D)/... in standardised coordinates |mu_x| = a, |mu_y| = sqrt(L)*a
    print("\nRejection probability of the chi2_1 test along singular means X (standardised |mu_x| = a, |mu_y| = sqrt(L) a)")
    print("L | " + " | ".join(f"a={a:g}" for a in (0, 0.25, 0.5, 1, 2, 4, 8, 32)))
    n = 1_000_000
    for L in (1, 3, 5, 9, 19, 99):
        row = []
        for a in (0, 0.25, 0.5, 1, 2, 4, 8, 32):
            x = rng.standard_normal((n, 2)); x[:, 0] += a
            y = rng.standard_normal((n, 2)); y[:, 0] += np.sqrt(L) * a
            row.append(np.mean(S_closed(x, y, L) > CHI1))
        print(f"{L:4g} | " + " | ".join(f"{r:.4f}" for r in row))
