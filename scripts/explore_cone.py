"""Exploration (not a proof): null rejection probability of the minimum-distance statistic
    S = dist^2( x , V ),   V = { y in R^4 : l1*y1^2 + l2*y2^2 - l3*y3^2 - l4*y4^2 = 0 },   x ~ N(mu, I_4), mu in V,
against the chi-square(1) critical value.  Every 2x2 problem "M_hat ~ N(M, Omega), H0: det M = 0, statistic =
squared Omega-distance from M_hat to the singular matrices" has this canonical form (simultaneous
diagonalisation of the determinant form and Omega^{-1}); Kronecker Omega corresponds to l1 = l2 = l3 = l4.

Usage: python -X utf8 explore_cone.py [n_draws] [seed]
"""
import sys

import numpy as np

CHI1 = 3.841458820694124      # 0.95 quantile of chi-square(1)
CHI2 = 5.991464547107979      # 0.95 quantile of chi-square(2)


def dist2_cone(x, lam):
    """Squared Euclidean distance from x (4,) to the cone sum_i s_i lam_i y_i^2 = 0, s = (+,+,-,-).
    Stationary points: y = (I + t D)^{-1} x with D = diag(s*lam), t a real root of
        sum_i d_i x_i^2 / (1 + t d_i)^2 = 0;   plus the point y = 0 as a candidate."""
    d = np.array([lam[0], lam[1], -lam[2], -lam[3]], dtype=float)
    # polynomial  P(t) = sum_i d_i x_i^2 prod_{j != i} (1 + t d_j)^2
    P = np.zeros(1)
    for i in range(4):
        q = np.array([d[i] * x[i] ** 2])
        for j in range(4):
            if j != i:
                q = np.polymul(q, np.polymul([d[j], 1.0], [d[j], 1.0]))
        P = np.polyadd(P, q)
    best = float(x @ x)                       # the point y = 0
    for t in np.roots(P):
        if abs(t.imag) > 1e-9 * (1 + abs(t.real)):
            continue
        t = t.real
        den = 1 + t * d
        if np.min(np.abs(den)) < 1e-12:
            continue
        y = x / den
        if abs(np.sum(d * y * y)) > 1e-6 * (1 + np.sum(np.abs(d) * y * y)):
            continue
        best = min(best, float(np.sum((x - y) ** 2)))
    return best


def rejection(lam, mu, n, rng):
    x = rng.standard_normal((n, 4)) + mu
    s = np.array([dist2_cone(xi, lam) for xi in x])
    return np.mean(s > CHI1), np.mean(s > CHI2), s


def point_on_cone(lam, direction, radius):
    """A point of the cone: choose (y1,y2) direction angle a and (y3,y4) angle b, scale to satisfy the equation."""
    a, b = direction
    p = np.array([np.cos(a), np.sin(a)])
    q = np.array([np.cos(b), np.sin(b)])
    cp = lam[0] * p[0] ** 2 + lam[1] * p[1] ** 2
    cq = lam[2] * q[0] ** 2 + lam[3] * q[1] ** 2
    y = np.concatenate([p / np.sqrt(cp), q / np.sqrt(cq)])
    return radius * y / np.linalg.norm(y)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261130
    rng = np.random.default_rng(seed)
    print(f"draws per cell {n}, seed {seed}; Monte Carlo s.e. at 0.05 about {np.sqrt(0.05*0.95/n):.4f}")
    print("lambda = (l1,l2,l3,l4) | centre | P(S > chi2_1 0.95 q) | P(S > chi2_2 0.95 q)")
    configs = [(1, 1, 1, 1), (4, 1, 1, 1), (100, 1, 1, 1), (4, 4, 1, 1), (25, 25, 1, 1), (400, 400, 1, 1),
               (1e4, 1e4, 1, 1), (25, 1, 25, 1), (25, 1, 1, 25), (100, 100, 100, 1), (100, 1, 1, 0.01)]
    for lam in configs:
        r1, r2, _ = rejection(lam, np.zeros(4), n, rng)
        print(f"{lam} | zero mean | {r1:.4f} | {r2:.4f}")
        for radius in (1.0, 3.0, 10.0, 100.0):
            worst = (0, None)
            for (a, b) in [(0, 0), (0, np.pi / 2), (np.pi / 2, 0), (np.pi / 2, np.pi / 2), (np.pi / 4, np.pi / 4)]:
                mu = point_on_cone(lam, (a, b), radius)
                r1, r2, _ = rejection(lam, mu, n // 4, rng)
                if r1 > worst[0]:
                    worst = (r1, (round(a, 2), round(b, 2)), r2)
            print(f"{lam} | radius {radius:g}, worst of 5 directions {worst[1]} | {worst[0]:.4f} | {worst[2]:.4f}")
