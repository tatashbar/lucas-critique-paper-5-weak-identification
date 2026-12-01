"""Independent numerical check of the remark at the end of Section 8 of the paper (not a proof).

J = 2 regimes, k = 2 moments each, p = 1.  After the within-regime whitening and rotation used in the proof the
four rows are independent: regime 1 rows ~ N(m u, G1) and N(0, G1); regime 2 rows ~ N(0, G2), N(0, G2).
(sum of ranks of the regime mean matrices = 1 = p.)  G1 and G2 are different, so the stacked covariance is not
Kronecker.  Statistic S = min over directions w of sum_i (r_i.w)^2 / (w'G_{j(i)} w); the theorem says
P(S > chi2_3 quantile) <= alpha for every m (identification strength of regime 1) and every direction u.
The script also evaluates the bounding variable used in the proof, AR at the direction orthogonal to row 1,
which must be exactly chi2_3.

Usage: python -X utf8 check_theorem2a.py [n_draws] [seed]
"""
import sys
import numpy as np
from scipy import stats

ANG = np.linspace(0, np.pi, 1441)[:-1]
W = np.stack([np.cos(ANG), np.sin(ANG)])


def ar_all(rows, Gs, w):
    """rows: list of (n,2); Gs: list of 2x2; w: (2, A) -> (n, A)"""
    tot = 0
    for r, G in zip(rows, Gs):
        den = np.einsum("ia,ij,ja->a", w, G, w)
        tot = tot + (r @ w) ** 2 / den
    return tot


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 20261130)
    c3 = stats.chi2.ppf(0.95, 3)
    G1 = np.array([[1.0, 0.3], [0.3, 0.5]]); G2 = np.array([[9.0, -1.0], [-1.0, 0.25]])
    L1 = np.linalg.cholesky(G1); L2 = np.linalg.cholesky(G2)
    Gs = [G1, G1, G2, G2]
    print(f"{n} draws per row; s.e. near 0.05: {np.sqrt(.05*.95/n):.4f}; critical value chi2_3 = {c3:.4f}")
    print("mean size m | direction of u | P(S > c) | P(bounding variable > c) (should be 0.05) | KS p-value of bounding variable vs chi2_3")
    for m in (0.0, 0.5, 1.0, 2.0, 5.0, 20.0):
        for ua in (0.0, 1.0, 2.2):
            u = np.array([np.cos(ua), np.sin(ua)])
            rows = [rng.standard_normal((n, 2)) @ L1.T + m * u, rng.standard_normal((n, 2)) @ L1.T,
                    rng.standard_normal((n, 2)) @ L2.T, rng.standard_normal((n, 2)) @ L2.T]
            best = np.full(n, np.inf)
            for s in range(0, W.shape[1], 180):
                best = np.minimum(best, ar_all(rows, Gs, W[:, s:s + 180]).min(axis=1))
            # bounding variable: w orthogonal to row 1
            r1 = rows[0]
            wb = np.stack([-r1[:, 1], r1[:, 0]], axis=1)
            bound = 0
            for r, G in zip(rows[1:], Gs[1:]):
                bound = bound + np.einsum("ni,ni->n", r, wb) ** 2 / np.einsum("ni,ij,nj->n", wb, G, wb)
            assert np.all(best <= bound + 1e-6 * (1 + bound) + 0.02)     # grid minimum is close to the true minimum
            ks = stats.kstest(bound[:20000], "chi2", args=(3,)).pvalue
            print(f"{m:5g} | {ua:3g} | {np.mean(best > c3):.4f} | {np.mean(bound > c3):.4f} | {ks:.3f}", flush=True)
