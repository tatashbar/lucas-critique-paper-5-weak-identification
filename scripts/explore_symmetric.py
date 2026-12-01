"""Exploration (not a proof).  2x2 matrix M_hat = M + E, vec(E) ~ N(0, Sigma), M singular.
Statistic S = min over directions w of  (M_hat w)' [ (w' x I) Sigma (w x I) ]^{-1} (M_hat w)   (minimum AR / CUE).
Question: is P(S > chi2_1 quantile) <= alpha when Sigma has the REGRESSION structure
      Sigma = E[ (z z') x (u u') ]     (columns of M_hat <-> instruments z, rows <-> variables u),
i.e. Sigma is a nonnegative combination of Kronecker products (a a') x (b b')?
(For unrestricted Sigma the answer is no: see size_2x2.py.)

vec stacks columns: vec(M) = (m11, m21, m12, m22); Sigma = sum_k (a_k a_k') kron (b_k b_k').

Usage: python -X utf8 explore_symmetric.py [n_random_sigmas] [n_draws] [seed]
"""
import sys

import numpy as np

CHI1 = 3.841458820694124
ANG = np.linspace(0.0, np.pi, 721)[:-1]
W = np.stack([np.cos(ANG), np.sin(ANG)], axis=1)          # (A, 2) directions


def stat_min_ar(Mh, Sigma):
    """Mh: (n, 2, 2).  Returns S (n,) by a grid over the direction w plus one local refinement."""
    n = Mh.shape[0]
    best = np.full(n, np.inf)
    arg = np.zeros(n, dtype=int)
    vals = np.empty((len(ANG), n))
    for k, w in enumerate(W):
        P = np.kron(w[None, :], np.eye(2))                # (2, 4): vec(M) -> M w
        Om = P @ Sigma @ P.T
        g = Mh @ w                                        # (n, 2)
        sol = np.linalg.solve(Om, g.T).T
        vals[k] = np.einsum("ij,ij->i", g, sol)
    arg = vals.argmin(axis=0)
    best = vals[arg, np.arange(n)]
    # parabolic refinement around the grid minimum
    km, kp = (arg - 1) % len(ANG), (arg + 1) % len(ANG)
    f0, fm, fp = best, vals[km, np.arange(n)], vals[kp, np.arange(n)]
    den = fm - 2 * f0 + fp
    shift = np.where(den > 1e-12, 0.5 * (fm - fp) / np.maximum(den, 1e-12), 0.0)
    return np.maximum(f0 - 0.25 * (fm - fp) * shift, 0.0)


def random_regression_sigma(rng, terms):
    S = np.zeros((4, 4))
    for _ in range(terms):
        a = rng.standard_normal(2) * rng.choice([0.2, 1.0, 5.0])
        b = rng.standard_normal(2) * rng.choice([0.2, 1.0, 5.0])
        S += np.kron(np.outer(a, a), np.outer(b, b))
    return S + 1e-9 * np.eye(4)


def rejection(Sigma, M, n, rng):
    L = np.linalg.cholesky(Sigma)
    E = (rng.standard_normal((n, 4)) @ L.T).reshape(n, 2, 2).transpose(0, 2, 1)   # columns stacked
    return float(np.mean(stat_min_ar(M + E, Sigma) > CHI1))


if __name__ == "__main__":
    nsig = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261130
    rng = np.random.default_rng(seed)
    # sanity: Kronecker Sigma at the zero mean must give about 0.0035; the equicorrelated family about 0.0746 at L = 19
    print("check, Sigma = I, M = 0:", rejection(np.eye(4), np.zeros((2, 2)), 200000, rng), "(closed form 0.00347)")
    sp2, sm2 = 19.0, 1.0
    basis = {"I": np.array([1, 0, 0, 1.0]), "J": np.array([0, -1, 1, 0.0]), "D": np.array([1, 0, 0, -1.0]), "F": np.array([0, 1, 1, 0.0])}
    Sg = sp2 * (np.outer(basis["I"], basis["I"]) + np.outer(basis["J"], basis["J"])) + sm2 * (np.outer(basis["D"], basis["D"]) + np.outer(basis["F"], basis["F"]))
    print("check, family L = 19, M = 0:", rejection(Sg, np.zeros((2, 2)), 200000, rng), "(closed form 0.07458)")
    worst = []
    for i in range(nsig):
        Sigma = random_regression_sigma(rng, int(rng.integers(2, 7)))
        scale = np.sqrt(np.trace(Sigma) / 4)
        res = [("zero mean", rejection(Sigma, np.zeros((2, 2)), n, rng))]
        for r in (0.5, 1.5, 4.0):
            a = rng.standard_normal(2); b = rng.standard_normal(2)
            M = r * scale * np.outer(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            res.append((f"rank one, norm {r} sd", rejection(Sigma, M, n, rng)))
        top = max(res, key=lambda t: t[1])
        worst.append((top[1], top[0], i, Sigma))
    worst.sort(key=lambda t: -t[0])
    print(f"\n{nsig} random regression-structured Sigma, {n} draws each, s.e. about {np.sqrt(0.05*0.95/n):.4f}")
    print("largest rejection probabilities found (nominal 0.05):")
    for val, where, i, Sigma in worst[:8]:
        print(f"  {val:.4f} at {where} (Sigma number {i})")
    np.save("explore_symmetric_worst_sigma.npy", worst[0][3])
    big = rejection(worst[0][3], np.zeros((2, 2)), 400000, rng)
    print(f"re-run of the worst Sigma at the zero mean with 400000 draws: {big:.4f}")
