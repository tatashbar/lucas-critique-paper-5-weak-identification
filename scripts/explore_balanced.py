"""Exploration: canonical 2x2 covariances with variances (l1, l2, l3, l4) on the directions I, J, D, F.
Balanced means l1 + l2 = l3 + l4 (the regression structure).  Rejection probability of the chi2_1 test at the
zero mean (X = 0) and at random singular means X.  Usage: python -X utf8 explore_balanced.py [n_draws] [seed]"""
import sys
import numpy as np
from explore_symmetric import rejection

B = {"I": np.array([1, 0, 0, 1.0]), "J": np.array([0, -1, 1, 0.0]), "D": np.array([1, 0, 0, -1.0]), "F": np.array([0, 1, 1, 0.0])}

def sigma(l):
    return sum(li * np.outer(B[k], B[k]) for li, k in zip(l, "IJDF")) + 1e-9 * np.eye(4)

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 20261130)
    print(f"{n} draws per cell, s.e. about {np.sqrt(0.05*0.95/n):.4f}")
    print("(l1,l2,l3,l4) | zero mean | max over 6 random singular means of norm 1, 3, 8 sd")
    cases = []
    for d in (0.0, 0.5, 0.9, 0.99):
        for e in (0.0, 0.5, 0.9, 0.99):
            cases.append((1 + d, 1 - d, 1 + e, 1 - e))
    for l in cases:
        S = sigma(l)
        v = rejection(S, np.zeros((2, 2)), n, rng)
        out = []
        for r in (1.0, 3.0, 8.0):
            best = 0
            for _ in range(2):
                a = rng.standard_normal(2); b = rng.standard_normal(2)
                M = r * np.sqrt(np.trace(S) / 4) * np.outer(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                best = max(best, rejection(S, M, n // 2, rng))
            out.append(best)
        print(f"({l[0]:.2f},{l[1]:.2f},{l[2]:.2f},{l[3]:.2f}) | {v:.4f} | " + " ".join(f"{o:.4f}" for o in out), flush=True)
