"""Theorem 5 of the paper (isoperimetric bound): for a Gaussian matrix with singular mean,
    P(S > c) <= Q(sqrt(c) - a) + Q(sqrt(c) + a),   a = |Phi^{-1}(pi_plus)|,  pi_plus = P(det X_hat > 0).
This script estimates pi_plus over the balanced (regression-type) 2x2 class in canonical form
    det ~ l1 x1^2 + l2 x2^2 - l3 x3^2 - l4 x4^2,  x ~ N(mu, I), mu on the cone,  l1 + l2 = l3 + l4,
and prints the largest |pi_plus - 1/2| found and the resulting bound at nominal 5%.
Exact check: for (2,0,1,1) at the zero mean pi_plus = 1 - 1/sqrt(3).
Usage: python -X utf8 side_probability.py [n_draws] [seed]"""
import sys
import numpy as np
from scipy import stats

def bound(a, c=stats.chi2.ppf(0.95, 1)):
    t = np.sqrt(c)
    return stats.norm.sf(t - a) + stats.norm.sf(t + a)

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 20261130)
    x = rng.standard_normal((n, 4))
    worst = (0, None)
    print(f"{n} draws (common random numbers), s.e. of pi_plus about {0.5/np.sqrt(n):.4f}")
    grid = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
    for d in grid:
        for e in grid:
            lam = np.array([1 + d, 1 - d, -(1 + e), -(1 - e)])
            # zero mean
            cands = [("zero mean", np.zeros(4))]
            for r in (0.5, 1.0, 2.0, 4.0):
                for _ in range(6):
                    p = rng.standard_normal(2); q = rng.standard_normal(2)
                    cp = lam[0] * p[0] ** 2 + lam[1] * p[1] ** 2; cq = -(lam[2] * q[0] ** 2 + lam[3] * q[1] ** 2)
                    if cp <= 1e-9 or cq <= 1e-9:
                        continue
                    mu = np.concatenate([p / np.sqrt(cp), q / np.sqrt(cq)]); mu = r * mu / np.linalg.norm(mu)
                    cands.append((f"radius {r}", mu))
            for name, mu in cands:
                pi = np.mean(((x + mu) ** 2) @ lam > 0)
                if abs(pi - 0.5) > worst[0]:
                    worst = (abs(pi - 0.5), (d, e, name, float(pi)))
    print("exact value for (2,0,1,1) at the zero mean: 1 - 1/sqrt(3) =", 1 - 1 / np.sqrt(3))
    print("largest |pi_plus - 1/2| found:", worst)
    a = abs(stats.norm.ppf(0.5 + worst[0]))
    print(f"a = {a:.4f}; bound on the rejection probability of the nominal 5% reduced test: {bound(a):.4f}")
    print(f"critical value that restores 5% under this a: t with Q(t-a)+Q(t+a) = 0.05 -> c = ", end="")
    from scipy.optimize import brentq
    t = brentq(lambda t: stats.norm.sf(t - a) + stats.norm.sf(t + a) - 0.05, 1.5, 4.0)
    print(f"{t*t:.4f} (chi2_1 quantile 3.8415, chi2_2 quantile 5.9915)")
    a1 = abs(stats.norm.ppf(1 - 1 / np.sqrt(3)))
    print(f"bound of Theorem 5 at pi_plus = 1 - 1/sqrt(3): {bound(a1):.4f}")
    a2 = abs(stats.norm.ppf(19 / 20))
    print(f"bound of Theorem 5 for the conformal family at L = 19 (pi_plus = L/(L+1)): {bound(a2):.4f}")
