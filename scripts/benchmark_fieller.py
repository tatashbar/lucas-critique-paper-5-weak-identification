"""Benchmark : the Fieller set for theta = a/c against the delta-method interval.

Model: (a_hat, c_hat) ~ N((a, c), Sigma), Sigma known.  theta = a/c, c != 0.
Fieller set:   { t : (a_hat - t c_hat)^2 <= z^2 (1,-t) Sigma (1,-t)' }      (z = 0.975 normal quantile)
Delta method:  a_hat/c_hat +- z * sqrt( (1,-th) Sigma (1,-th)' ) / |c_hat|,  th = a_hat/c_hat.

Checked here by simulation (seed saved):
 1. coverage of the Fieller set is 1 - alpha for every (a, c), including c close to 0;
 2. coverage of the delta-method interval falls to 0 as c -> 0 with a fixed and nonzero;
 3. the Fieller set is unbounded exactly when c_hat^2 <= z^2 Sigma_cc, so
    P(unbounded) = P( chi2_1(c^2/Sigma_cc) <= z^2 ),  which tends to 1 - alpha as c -> 0;
 4. the three shapes (interval, complement of an interval, whole line) from the quadratic
    (c_hat^2 - z^2 S_cc) t^2 - 2 (a_hat c_hat - z^2 S_ac) t + (a_hat^2 - z^2 S_aa) <= 0.

Usage: python -X utf8 benchmark_fieller.py [n_draws] [seed]
"""
import sys

import numpy as np
from scipy import stats

Z = stats.norm.ppf(0.975)
Z2 = Z * Z


def simulate(a, c, Sigma, n, rng):
    L = np.linalg.cholesky(Sigma)
    e = rng.standard_normal((n, 2)) @ L.T
    ah, ch = a + e[:, 0], c + e[:, 1]
    saa, sac, scc = Sigma[0, 0], Sigma[0, 1], Sigma[1, 1]
    theta = a / c
    # Fieller: coverage and shape
    cover_f = (ah - theta * ch) ** 2 <= Z2 * (saa - 2 * theta * sac + theta ** 2 * scc)
    A = ch ** 2 - Z2 * scc
    B = -2 * (ah * ch - Z2 * sac)
    Cq = ah ** 2 - Z2 * saa
    disc = B ** 2 - 4 * A * Cq
    bounded = A > 0                     # then disc > 0 automatically (checked below)
    whole = (A < 0) & (disc < 0)
    compl = (A < 0) & (disc >= 0)
    length = np.where(bounded, np.sqrt(np.maximum(disc, 0)) / np.maximum(A, 1e-300), np.inf)
    # delta method
    th = ah / ch
    se = np.sqrt(saa - 2 * th * sac + th ** 2 * scc) / np.abs(ch)
    cover_d = np.abs(th - theta) <= Z * se
    return dict(fieller=cover_f.mean(), delta=cover_d.mean(), bounded=bounded.mean(), compl=compl.mean(),
                whole=whole.mean(), bad_disc=int(np.sum(bounded & (disc < 0))),
                med_len_f=float(np.median(length)), med_len_d=float(np.median(2 * Z * se)))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261130
    rng = np.random.default_rng(seed)
    print(f"draws per row {n}, seed {seed}; Monte Carlo s.e. at 0.95 about {np.sqrt(0.05*0.95/n):.5f}")
    for name, Sigma in (("Sigma = I", np.eye(2)), ("Sigma = [[2,0.9],[0.9,0.5]]", np.array([[2.0, 0.9], [0.9, 0.5]]))):
        print(f"\n{name};  a = 1 fixed, c -> 0")
        print("c/sd(c) | Fieller cov | delta cov | P(bounded) | formula | P(complement) | P(whole line) | median length F | median length delta")
        for cs in (10, 5, 3, 2, 1, 0.5, 0.1, 0.01):
            c = cs * np.sqrt(Sigma[1, 1])
            r = simulate(1.0, c, Sigma, n, rng)
            formula = stats.ncx2.sf(Z2, 1, cs ** 2)
            assert r["bad_disc"] == 0
            print(f"{cs:7g} | {r['fieller']:.4f} | {r['delta']:.4f} | {r['bounded']:.4f} | {formula:.4f} | "
                  f"{r['compl']:.4f} | {r['whole']:.4f} | {r['med_len_f']:.3g} | {r['med_len_d']:.3g}")
        print(f"\n{name};  theta = 0.5 fixed (a = theta c), c -> 0")
        print("c/sd(c) | Fieller cov | delta cov | P(bounded)")
        for cs in (10, 3, 1, 0.1, 0.001):
            c = cs * np.sqrt(Sigma[1, 1])
            r = simulate(0.5 * c, c, Sigma, n, rng)
            print(f"{cs:7g} | {r['fieller']:.4f} | {r['delta']:.4f} | {r['bounded']:.4f}")
