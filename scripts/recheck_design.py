"""Re-examination of a design flagged by search_separable.py: regenerate it with the same random stream, then
recompute the rejection probability with a much finer minimisation (40,000 directions and local zoom) and more
draws.  Usage: python -X utf8 recheck_design.py p index [n_draws]"""
import sys
import numpy as np
from scipy import stats
import search_separable as ss

p = int(sys.argv[1]); target = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
rng = np.random.default_rng(20261130)
crit = stats.chi2.ppf(0.95, p - 1)
for i in range(target + 1):
    Z, Hs = ss.design(p, rng)
    scale = np.sqrt(np.mean([np.trace(H) for H in Hs]) * np.mean(np.sum(Z ** 2, axis=1)))
    cases = [("zero mean", np.zeros((p, 2)))]
    for r in (0.3, 1.0, 3.0):
        a = rng.standard_normal(p); b = rng.standard_normal(2)
        cases.append((r, r * scale * np.outer(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
    if i < target:
        for name, X in cases:
            ss.rejection(Z, Hs, X, 10000, rng, crit)
np.set_printoptions(precision=4, suppress=True, linewidth=150)
print("design", target, "K =", len(Z)); print("Z =", Z.tolist()); print("H =", [h.round(4).tolist() for h in Hs])
ss.ANG = np.linspace(0, np.pi, 40001)[:-1]
ss.WD = np.stack([np.cos(ss.ANG), np.sin(ss.ANG)], axis=1)
rng2 = np.random.default_rng(777)
for name, X in cases:
    # the true null direction w0 (X w0 = 0) gives the projection bound AR(w0) ~ chi2_p: use it as a sanity check
    K = len(Z)
    Lc = np.linalg.cholesky(Hs)
    eta = np.einsum("kij,nkj->nki", Lc, rng2.standard_normal((n, K, 2)))
    Xh = X + np.einsum("kp,nkc->npc", Z, eta)
    best = np.full(n, np.inf); arg = np.zeros(n)
    for a in ss.ANG[::8]:
        v = ss.ar_at(Xh, Z, Hs, np.full(n, a)); upd = v < best
        best = np.where(upd, v, best); arg = np.where(upd, a, arg)
    step = ss.ANG[8] - ss.ANG[0]
    for _ in range(8):
        for d in np.linspace(-step, step, 17):
            v = ss.ar_at(Xh, Z, Hs, arg + d); upd = v < best
            best = np.where(upd, v, best); arg = np.where(upd, arg + d, arg)
        step /= 4
    if isinstance(name, float):
        u, sv, vt = np.linalg.svd(X); w0 = vt[-1]
        a0 = np.arctan2(w0[1], w0[0])
        v0 = ss.ar_at(Xh, Z, Hs, np.full(n, a0))
        extra = f"; AR at the true direction: mean {v0.mean():.3f} (chi2_{p} mean {p}), share with S > AR(true): {np.mean(best > v0 + 1e-9):.4f}"
    else:
        extra = ""
    print(f"case {name}: P(S > chi2_{p-1} q.) = {np.mean(best > crit):.4f} (s.e. {np.sqrt(.05*.95/n):.4f}){extra}")
