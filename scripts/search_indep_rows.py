"""Search for over-rejection in the 'independent rows' class (2x2): row 1 ~ N(m1 u, I), row 2 ~ N(m2 u, diag(a, b)),
independent; the mean matrix has rank <= 1 (both row means proportional to the unit vector u).
S = min over directions w of (r1.w)^2/|w|^2 + (r2.w)^2/(a w1^2 + b w2^2); test S > chi2_1 0.95 quantile.
Proved in the paper (Proposition 6): P <= 0.05 when m1 = 0 or m2 = 0.  This script looks at m1, m2 both nonzero.
Usage: python -X utf8 search_indep_rows.py [n_draws] [seed]"""
import sys
import numpy as np
CHI1 = 3.841458820694124
ANG = np.linspace(0, np.pi, 1441)[:-1]
W = np.stack([np.cos(ANG), np.sin(ANG)])          # (2, A)

def rej(a, b, phi, m1, m2, n, rng):
    u = np.array([np.cos(phi), np.sin(phi)])
    r1 = rng.standard_normal((n, 2)) + m1 * u
    r2 = rng.standard_normal((n, 2)) * np.sqrt([a, b]) + m2 * u
    best = np.full(n, np.inf)
    den2 = a * W[0] ** 2 + b * W[1] ** 2
    for s in range(0, len(ANG), 240):
        w = W[:, s:s + 240]
        v = (r1 @ w) ** 2 + (r2 @ w) ** 2 / den2[s:s + 240]
        best = np.minimum(best, v.min(axis=1))
    return float(np.mean(best > CHI1))

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 20261130)
    print(f"{n} draws per cell; s.e. near 0.05: {np.sqrt(0.05*0.95/n):.4f}", flush=True)
    top = []
    for ab in (1.0, 10.0, 100.0, 1e4):
        a, b = np.sqrt(ab), 1 / np.sqrt(ab)
        for phi in (0.0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2):
            for m1 in (0.5, 1.0, 2.0, 4.0, 8.0):
                for m2s in (0.5, 1.0, 2.0, 4.0, 8.0):
                    m2 = m2s * np.sqrt(a * np.cos(phi) ** 2 + b * np.sin(phi) ** 2)   # in s.d. units along u
                    p = rej(a, b, phi, m1, m2, n, rng)
                    top.append((p, ab, round(phi, 3), m1, m2s))
        best = sorted(top, reverse=True)[:5]
        print(f"after a/b = {ab:g}: five largest so far (rejection, a/b, angle, m1, m2 in s.d.):", best, flush=True)
