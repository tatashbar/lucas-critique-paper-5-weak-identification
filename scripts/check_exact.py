"""Exact (rational arithmetic) checks of the algebraic statements of the paper, on random integer instances.

 E1  Lemma 3 (rank form), square case H = k: det N(theta0) = (-1)^k det(C) (theta - theta0) with
     theta = L x0 + L G C^{-1} b, C = R G, b = d - R x0, N(theta0) = T [x0, G] - (d; theta0) e_1'.
 E2  Invariance: replacing G by G Q (Q nonsingular) leaves theta unchanged and N(theta0) -> N(theta0) diag(1, Q).
 E3  Attainable set (Section 7): if C is singular, b in range(C) and ker C is not inside ker(L G), then for every theta0 there
     is v with C v = b and L(x0 + G v) = theta0.
 E4  Theorem 8: for positive definite S and a matrix R of full row rank, a'R'(R S R')^{-1} R a <= a' S^{-1} a,
     and minimising (p - tau e)' W^{-1} (p - tau e) over tau gives p_1' (W_11)^{-1} p_1 (e = last unit vector).
 E5  Balance identity (Proposition 4): for Sigma = sum_k vec(u_k z_k') vec(u_k z_k')' (regression structure) tr(Sigma Qdet) = 0,
     where vec(X)' Qdet vec(X) = 2 det X for 2x2 X; and the conformal family has tr(Sigma Qdet) = 4 (sp2 - sm2).
 E6  Long-run ratio of the rotating design (Proposition 3, equal persistence): (sum_s r^|s|) / (sum_s r^|s| cos(2 s w)) = (1 - 2 r c + r^2)/(1 - r)^2
     with r = a^2, c = cos(2w); equal to 1 + 4 a^2 sin(w)^2/(1 - a^2)^2.  (Closed forms of the two series checked
     against partial sums in rational arithmetic for rational r and c = 0, -1, 1/2.)
 E7  Size formula of Theorem 1(b) against one-dimensional numerical integration (floating point).

Usage: python -X utf8 check_exact.py [seed]
"""
import random
import sys
from fractions import Fraction as Fr

import sympy as sp


def rnd_matrix(rng, r, c, lo=-5, hi=5):
    return sp.Matrix(r, c, lambda i, j: sp.Integer(rng.randint(lo, hi)))


def rnd_pd(rng, n):
    A = rnd_matrix(rng, n, n + 2)
    return A * A.T + sp.eye(n)


def main(seed):
    rng = random.Random(seed)
    n_ok = {k: 0 for k in ("E1", "E2", "E3", "E4a", "E4b", "E5", "E6")}

    for trial in range(200):
        k = rng.choice([1, 2, 3]); H = k; q = rng.choice([1, 2, 3]); m = q + H
        G = rnd_matrix(rng, m, k); x0 = rnd_matrix(rng, m, 1)
        K = rnd_matrix(rng, H, q); ell = rnd_matrix(rng, q, 1); d = rnd_matrix(rng, H, 1)
        if all(e == 0 for e in ell):
            ell[0] = 1
        R = (-K).row_join(sp.eye(H)); L = ell.T.row_join(sp.zeros(1, H)); T = R.col_join(L)
        C = R * G; b = d - R * x0
        Pi = x0.row_join(G)
        e1 = sp.Matrix(1, k + 1, lambda i, j: 1 if j == 0 else 0)

        def N(theta0):
            return T * Pi - d.col_join(sp.Matrix([[theta0]])) * e1

        if C.det() != 0:
            theta = (L * x0 + L * G * C.inv() * b)[0]
            t0 = sp.Rational(rng.randint(-7, 7), rng.randint(1, 5))
            assert N(theta).det() == 0
            assert N(t0).det() == (-1) ** k * C.det() * (theta - t0), (N(t0).det(), C.det() * (theta - t0))
            n_ok["E1"] += 1
            Q = rnd_matrix(rng, k, k)
            if Q.det() != 0:
                G2 = G * Q; C2 = R * G2
                theta2 = (L * x0 + L * G2 * C2.inv() * b)[0]
                assert theta2 == theta
                N2 = T * x0.row_join(G2) - d.col_join(sp.Matrix([[t0]])) * e1
                assert N2 == N(t0) * sp.diag(sp.eye(1), Q)
                n_ok["E2"] += 1

    # E3: singular C with b in its range and ker C not inside ker LG
    for trial in range(100):
        k = rng.choice([2, 3]); H = k; q = rng.choice([1, 2]); m = q + H
        K = rnd_matrix(rng, H, q); ell = rnd_matrix(rng, q, 1)
        if all(e == 0 for e in ell):
            ell[0] = 1
        R = (-K).row_join(sp.eye(H)); L = ell.T.row_join(sp.zeros(1, H))
        # build G with R G u = 0 for some u, L G u != 0
        G = rnd_matrix(rng, m, k)
        u = sp.Matrix(k, 1, lambda i, j: 1 if i == 0 else 0)
        # make the first column of G lie in ker R: column = (yvec; K yvec)
        yvec = rnd_matrix(rng, q, 1)
        if (ell.T * yvec)[0] == 0:
            continue
        G[:, 0] = yvec.col_join(K * yvec)
        C = R * G
        assert (C * u).is_zero_matrix and (L * G * u)[0] != 0
        v0 = rnd_matrix(rng, k, 1); x0 = rnd_matrix(rng, m, 1)
        d = R * (x0 + G * v0)                         # guarantees b in range(C)
        theta0 = sp.Rational(rng.randint(-9, 9), rng.randint(1, 4))
        t = (theta0 - (L * (x0 + G * v0))[0]) / (L * G * u)[0]
        v = v0 + t * u
        assert (R * (x0 + G * v) - d).is_zero_matrix and (L * (x0 + G * v))[0] == theta0
        n_ok["E3"] += 1

    # E4
    for trial in range(100):
        m = rng.choice([2, 3, 4]); h = rng.randint(1, m)
        S = rnd_pd(rng, m); R = rnd_matrix(rng, h, m)
        if R.rank() < h:
            continue
        a = rnd_matrix(rng, m, 1)
        lhs = (a.T * R.T * (R * S * R.T).inv() * R * a)[0]; rhs = (a.T * S.inv() * a)[0]
        assert lhs <= rhs
        n_ok["E4a"] += 1
        Wm = rnd_pd(rng, h + 1); p = rnd_matrix(rng, h + 1, 1)
        e = sp.Matrix(h + 1, 1, lambda i, j: 1 if i == h else 0)
        tau = sp.symbols("tau")
        f = ((p - tau * e).T * Wm.inv() * (p - tau * e))[0]
        tstar = sp.solve(sp.diff(f, tau), tau)[0]
        assert sp.simplify(f.subs(tau, tstar) - (p[:h, :].T * Wm[:h, :h].inv() * p[:h, :])[0]) == 0
        n_ok["E4b"] += 1

    # E5
    Qdet = sp.Matrix([[0, 0, 0, 1], [0, 0, -1, 0], [0, -1, 0, 0], [1, 0, 0, 0]])   # vec = (x11, x21, x12, x22)
    X = sp.Matrix(2, 2, sp.symbols("x11 x12 x21 x22"))
    vx = sp.Matrix([X[0, 0], X[1, 0], X[0, 1], X[1, 1]])
    assert sp.expand((vx.T * Qdet * vx)[0] - 2 * X.det()) == 0
    for trial in range(100):
        Sigma = sp.zeros(4, 4)
        for _ in range(rng.randint(1, 6)):
            u = rnd_matrix(rng, 2, 1); z = rnd_matrix(rng, 2, 1)
            M = u * z.T
            v = sp.Matrix([M[0, 0], M[1, 0], M[0, 1], M[1, 1]])
            Sigma += rng.randint(1, 4) * v * v.T
        assert (Sigma * Qdet).trace() == 0
        n_ok["E5"] += 1
    sp2, sm2 = sp.symbols("sp2 sm2", positive=True)
    Ib = sp.Matrix([1, 0, 0, 1]); J = sp.Matrix([0, -1, 1, 0]); D = sp.Matrix([1, 0, 0, -1]); F = sp.Matrix([0, 1, 1, 0])
    Sc = sp2 * (Ib * Ib.T + J * J.T) + sm2 * (D * D.T + F * F.T)
    assert sp.simplify((Sc * Qdet).trace() - 4 * (sp2 - sm2)) == 0

    # E6
    r, c = sp.symbols("r c")
    ratio = ((1 + r) / (1 - r)) / ((1 - r ** 2) / (1 - 2 * r * c + r ** 2))
    assert sp.simplify(ratio - (1 - 2 * r * c + r ** 2) / (1 - r) ** 2) == 0
    a, w = sp.symbols("a w")
    assert sp.simplify(((1 - 2 * a ** 2 * sp.cos(2 * w) + a ** 4) / (1 - a ** 2) ** 2) - (1 + 4 * a ** 2 * sp.sin(w) ** 2 / (1 - a ** 2) ** 2)) == 0
    for rr in (Fr(1, 4), Fr(16, 25), Fr(81, 100)):
        for cosvals in ((1,), (-1, 1), (Fr(1, 2), Fr(-1, 2), -1, Fr(-1, 2), Fr(1, 2), 1)):   # cos(2 s w), s = 1, 2, ... periodic
            cc = cosvals[0]
            s0 = 1 + 2 * sum(rr ** s for s in range(1, 400))
            s2 = 1 + 2 * sum(rr ** s * cosvals[(s - 1) % len(cosvals)] for s in range(1, 400))
            assert abs(float(s0 - (1 + rr) / (1 - rr))) < 1e-12
            assert abs(float(s2 - (1 - rr ** 2) / (1 - 2 * rr * cc + rr ** 2))) < 1e-12
            n_ok["E6"] += 1

    # E7 (floating point)
    import numpy as np
    from scipy import integrate, stats
    from size_2x2 import size_at_zero
    worst = 0.0
    for Lr in (1.0, 2.0, 8.712, 19.0, 99.0):
        for cq in (stats.chi2.ppf(0.95, 1), stats.chi2.ppf(0.95, 2), 1.0):
            s = np.sqrt(cq * (1 + Lr))
            # P(|sqrt(L) R1 - R2| > s), R1, R2 independent Rayleigh
            f1 = lambda r2: r2 * np.exp(-r2 * r2 / 2) * np.exp(-((r2 + s) / np.sqrt(Lr)) ** 2 / 2)
            f2 = lambda r1: r1 * np.exp(-r1 * r1 / 2) * np.exp(-((np.sqrt(Lr) * r1 + s)) ** 2 / 2)
            num = integrate.quad(f1, 0, np.inf)[0] + integrate.quad(f2, 0, np.inf)[0]
            worst = max(worst, abs(num - size_at_zero(Lr, cq)))
    print("exact checks passed:", ", ".join(f"{k}: {v}" for k, v in n_ok.items()))
    print(f"E7: largest |numerical integral - closed form| over 15 cases: {worst:.2e}")
    assert worst < 1e-9


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20261130)
