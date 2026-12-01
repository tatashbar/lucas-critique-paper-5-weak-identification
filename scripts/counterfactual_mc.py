"""Monte Carlo for the smallest policy-counterfactual design: one outcome date (y), one instrument date (z), one
policy experiment (responses a, b), estimated baseline (y0, z0), counterfactual rule z = K y + d.

    C = b - K a,   theta = y0 + a (K y0 + d - z0) / C          (the counterfactual outcome)
    N(theta0) = [[ z0 - K y0 - d , b - K a ],
                 [ y0 - theta0   , a       ]]                  theta0 attainable  <=>  N(theta0) w = 0, w0 != 0
    AR(theta0, w) = (N_hat(theta0) w)' [ T Sigma(w) T' ]^{-1} (N_hat(theta0) w),   T = [[-K, 1], [1, 0]],
    Sigma(w) = Var(x0_hat w0 + g_hat w1),   S(theta0) = min over directions w.
Sets:  projection  { S <= chi2_2 quantile },  reduced  { S <= chi2_1 quantile },  delta-method interval.

Checks: (1) coverage of the three sets; (2) Theorem 8: the set { S <= c } is bounded iff S_C > c, where
S_C = (b_hat - K a_hat)^2 / Var(b_hat - K a_hat); verified through S(theta0) at theta0 = +-1e7 -> S_C;
(3) S_C <= S_G = g_hat' Var(g_hat)^{-1} g_hat for every K; (4) length of the bounded sets.

Usage: python -X utf8 counterfactual_mc.py [reps] [seed]
"""
import sys

import numpy as np
from scipy import stats

C1 = stats.chi2.ppf(0.95, 1)
C2 = stats.chi2.ppf(0.95, 2)
Z = stats.norm.ppf(0.975)
ANG = np.linspace(0.0, np.pi, 1441)[:-1]
WS = np.stack([np.cos(ANG), np.sin(ANG)], axis=1)


def precompute(K, Sigma_pi):
    """For each direction w: inverse of W(w) = T Sigma(w) T'."""
    T = np.array([[-K, 1.0], [1.0, 0.0]])
    Winv = np.empty((len(WS), 2, 2))
    for i, w in enumerate(WS):
        P = np.kron(w[None, :], np.eye(2))            # (2,4): (x0; g) -> x0 w0 + g w1
        Winv[i] = np.linalg.inv(T @ P @ Sigma_pi @ P.T @ T.T)
    return T, Winv


def S_of_theta(est, theta0, K, d, T, Winv):
    """est: (reps, 4) = (y0, z0, a, b).  Returns S(theta0) (reps,) on the direction grid with refinement."""
    y0, z0, a, b = est.T
    n0 = np.stack([z0 - K * y0 - d, y0 - theta0], axis=1)          # first column of N_hat
    n1 = np.stack([b - K * a, a], axis=1)                          # second column
    vals = np.empty((len(WS), est.shape[0]))
    for i, w in enumerate(WS):
        g = w[0] * n0 + w[1] * n1
        vals[i] = np.einsum("ri,ij,rj->r", g, Winv[i], g)
    arg = vals.argmin(axis=0); r = np.arange(est.shape[0])
    f0 = vals[arg, r]; fm = vals[(arg - 1) % len(WS), r]; fp = vals[(arg + 1) % len(WS), r]
    den = fm - 2 * f0 + fp
    shift = np.where(den > 1e-12, 0.5 * (fm - fp) / np.maximum(den, 1e-12), 0.0)
    return np.maximum(f0 - 0.25 * (fm - fp) * shift, 0.0)


def hull(est, K, d, T, Winv, c):
    """Hull of the union over directions (w0 != 0) of the intervals {theta0 : AR(theta0, w) <= c}."""
    y0, z0, a, b = est.T
    n0c = np.stack([z0 - K * y0 - d, y0], axis=1)
    n1 = np.stack([b - K * a, a], axis=1)
    lo = np.full(est.shape[0], np.inf); hi = np.full(est.shape[0], -np.inf)
    e = np.array([0.0, 1.0])
    for i, w in enumerate(WS):
        if abs(w[0]) < 1e-9:
            continue
        p = w[0] * n0c + w[1] * n1                                   # N w = p - w0 theta0 e
        A = w[0] ** 2 * (e @ Winv[i] @ e)
        B = w[0] * (p @ Winv[i] @ e)
        Cq = np.einsum("ri,ij,rj->r", p, Winv[i], p) - c
        disc = B * B - A * Cq
        ok = disc >= 0
        root = np.sqrt(np.where(ok, disc, 0.0))
        lo = np.where(ok, np.minimum(lo, (B - root) / A), lo)
        hi = np.where(ok, np.maximum(hi, (B + root) / A), hi)
    return lo, hi


def theta_fn(p, K, d):
    y0, z0, a, b = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    return y0 + a * (K * y0 + d - z0) / (b - K * a)


def run(name, pi, K, d, Sigma_pi, reps, rng):
    T, Winv = precompute(K, Sigma_pi)
    Lc = np.linalg.cholesky(Sigma_pi)
    est = pi + rng.standard_normal((reps, 4)) @ Lc.T
    C = pi[3] - K * pi[2]
    bb = K * pi[0] + d - pi[1]
    if abs(C) > 1e-12:
        theta = float(theta_fn(pi, K, d))
    elif abs(bb) < 1e-12 and abs(pi[2]) < 1e-12:
        theta = pi[0]                 # C = 0, rule already met, a = 0: every v gives theta = y0
    else:
        theta = None                  # not point identified (empty or the whole line)
    # boundedness statistics
    rvec = np.array([0.0, 0.0, -K, 1.0])
    SC = (est @ rvec) ** 2 / (rvec @ Sigma_pi @ rvec)
    SG = np.einsum("ri,ij,rj->r", est[:, 2:], np.linalg.inv(Sigma_pi[2:, 2:]), est[:, 2:])
    assert np.all(SC <= SG + 1e-9)
    far = np.minimum(S_of_theta(est, 1e7, K, d, T, Winv), S_of_theta(est, -1e7, K, d, T, Winv))
    gap = float(np.max(np.abs(far - SC) / (1 + SC)))
    out = [name]
    if theta is not None:
        S = S_of_theta(est, theta, K, d, T, Winv)
        # delta method
        h = 1e-6
        grad = np.stack([(theta_fn(est + h * np.eye(4)[j], K, d) - theta_fn(est - h * np.eye(4)[j], K, d)) / (2 * h) for j in range(4)], axis=1)
        se = np.sqrt(np.einsum("ri,ij,rj->r", grad, Sigma_pi, grad))
        cov_delta = np.mean(np.abs(theta_fn(est, K, d) - theta) <= Z * se)
        out += [f"{np.mean(S <= C2):.4f}", f"{np.mean(S <= C1):.4f}", f"{cov_delta:.4f}"]
    else:
        out += ["n/a", "n/a", "n/a"]
    for c in (C2, C1):
        bounded = SC > c
        lo, hi = hull(est, K, d, T, Winv, c)
        length = np.where(bounded, hi - lo, np.inf)
        out += [f"{bounded.mean():.4f}", f"{np.median(length):.3g}"]
    out += [f"{gap:.1e}"]
    print(" | ".join(out), flush=True)


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261130
    rng = np.random.default_rng(seed)
    I4 = np.eye(4)
    # a covariance for (y0, z0, a, b) whose image on the entries of N_hat is the conformal family with L = 19 (K = 0.5)
    def conformal_sigma(K, L):
        T = np.array([[-K, 1.0], [1.0, 0.0]])
        Ib = np.array([1, 0, 0, 1.0]); J = np.array([0, -1, 1, 0.0]); D = np.array([1, 0, 0, -1.0]); F = np.array([0, 1, 1, 0.0])
        SN = (L * (np.outer(Ib, Ib) + np.outer(J, J)) + (np.outer(D, D) + np.outer(F, F))) / (L + 1)
        Ti = np.kron(np.eye(2), np.linalg.inv(T))                   # vec(N) = (I x T) vec([x0, g])
        return Ti @ SN @ Ti.T
    print(f"replications {reps}, seed {seed}; s.e. of a coverage near 0.95: {np.sqrt(0.05*0.95/reps):.4f}")
    print("design | cover proj (chi2_2) | cover reduced (chi2_1) | cover delta | P(bounded) proj | median length proj | "
          "P(bounded) reduced | median length reduced | max |S(+-1e7) - S_C|/(1+S_C)")
    for label, Sig in (("Sigma = I", I4), ("conformal L=19", conformal_sigma(0.5, 19.0))):
        print(f"--- covariance: {label}; baseline y0 = 1, z0 = 0, rule z = 0.5 y (K = 0.5, d = 0), experiment (a, b) = s (-1, 1)")
        for s in (10.0, 3.0, 1.0, 0.3, 0.0):
            run(f"instrument strength s = {s:g}", np.array([1.0, 0.0, -s, s]), 0.5, 0.0, Sig, reps, rng)
        print(f"--- covariance: {label}; strong experiment (a, b) = (-10, 10), rule z = K y with K -> -1 (C = 10 (1 + K) -> 0)")
        for K in (-0.9, -0.97, -0.99, -1.0):
            Sg = Sig if label == "Sigma = I" else conformal_sigma(K, 19.0)
            run(f"K = {K:g}", np.array([1.0, 0.0, -10.0, 10.0]), K, 0.0, Sg, reps, rng)
        print(f"--- covariance: {label}; zero mean: irrelevant experiment (a, b) = 0 and baseline already on the rule (y0 = 1, z0 = 0.5, K = 0.5)")
        run("zero mean", np.array([1.0, 0.5, 0.0, 0.0]), 0.5, 0.0, Sig, reps, rng)
