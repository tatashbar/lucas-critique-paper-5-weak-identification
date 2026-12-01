"""Random search for over-rejection of the reduced-degrees-of-freedom test in the SYMMETRIC (regression) class.

X_hat is p x 2 (p moments/instruments, one nuisance coefficient), X_hat = X + sum_k z_k eta_k', eta_k ~ N(0, H_k)
independent, so Cov(vec X_hat) = sum_k H_k x z_k z_k' (columns x rows).  X has rank <= 1.
S = min over directions w of (X_hat w)' Omega(w)^{-1} (X_hat w), Omega(w) = sum_k (w'H_k w) z_k z_k'.
Reduced critical value: chi2 with p - 1 degrees of freedom.
Usage: python -X utf8 search_separable.py p n_designs n_draws [seed]"""
import sys
import numpy as np
from scipy import stats

ANG = np.linspace(0, np.pi, 361)[:-1]
WD = np.stack([np.cos(ANG), np.sin(ANG)], axis=1)


def design(p, rng):
    K = int(rng.integers(p, p + 4))
    Z = rng.standard_normal((K, p)) * rng.choice([0.1, 1.0, 10.0], size=(K, 1))
    Hs = []
    for _ in range(K):
        A = rng.standard_normal((2, 2)) * rng.choice([0.1, 1.0, 10.0], size=(1, 2))
        th = rng.uniform(0, np.pi); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        A = R @ np.diag(rng.choice([0.05, 1.0, 20.0], size=2)) @ rng.standard_normal((2, 2))
        Hs.append(A @ A.T + 1e-6 * np.eye(2))
    return Z, np.array(Hs)


def ar_at(Xh, Z, Hs, ang):
    """AR for per-draw angles ang (n,)."""
    w = np.stack([np.cos(ang), np.sin(ang)], axis=1)              # (n,2)
    hw = np.einsum("ni,kij,nj->nk", w, Hs, w)                     # (n,K)
    Om = np.einsum("kp,nk,kq->npq", Z, hw, Z)                     # (n,p,p)
    g = np.einsum("npc,nc->np", Xh, w)
    sol = np.linalg.solve(Om, g[:, :, None])[:, :, 0]
    return np.einsum("np,np->n", g, sol)


def rejection(Z, Hs, X, n, rng, crit):
    """Grid over directions, then four rounds of local zoom around each draw's best direction (the grid alone
    misses the minimiser when the mean is large relative to the noise)."""
    K, p = Z.shape
    Lc = np.linalg.cholesky(Hs)
    eta = np.einsum("kij,nkj->nki", Lc, rng.standard_normal((n, K, 2)))
    Xh = X + np.einsum("kp,nkc->npc", Z, eta)
    best = np.full(n, np.inf); arg = np.zeros(n)
    for a in ANG:
        v = ar_at(Xh, Z, Hs, np.full(n, a))
        upd = v < best
        best = np.where(upd, v, best); arg = np.where(upd, a, arg)
    step = ANG[1] - ANG[0]
    for _ in range(4):
        for d in np.linspace(-step, step, 9):
            v = ar_at(Xh, Z, Hs, arg + d)
            upd = v < best
            best = np.where(upd, v, best); arg = np.where(upd, arg + d, arg)
        step /= 4
    return float(np.mean(best > crit))


if __name__ == "__main__":
    p = int(sys.argv[1]); nd = int(sys.argv[2]); n = int(sys.argv[3])
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 20261130)
    crit = stats.chi2.ppf(0.95, p - 1)
    print(f"p = {p}, reduced critical value chi2_{p-1} = {crit:.4f}; {nd} designs, {n} draws each, s.e. near 0.05: {np.sqrt(.05*.95/n):.4f}", flush=True)
    top = []
    for i in range(nd):
        Z, Hs = design(p, rng)
        Sig_scale = np.sqrt(np.mean([np.trace(H) for H in Hs]) * np.mean(np.sum(Z ** 2, axis=1)))
        cases = [("zero mean", np.zeros((p, 2)))]
        for r in (0.3, 1.0, 3.0):
            a = rng.standard_normal(p); b = rng.standard_normal(2)
            cases.append((f"rank one, scale {r}", r * Sig_scale * np.outer(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
        for name, X in cases:
            top.append((rejection(Z, Hs, X, n, rng, crit), i, name))
        if (i + 1) % 50 == 0:
            print(f"{i+1} designs; largest so far:", sorted(top, reverse=True)[:4], flush=True)
    print("final five largest:", sorted(top, reverse=True)[:5])
