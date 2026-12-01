"""Worked example of the paper (Section 7): one outcome, one instrument date, one experiment.
Estimates y0 = 1, z0 = 0, a = -1, b = 1, each with standard error 0.2, independent.  Two rules:
(i) z = 0.5 y   (C_hat = 1.5);   (ii) z = -0.9 y   (C_hat = 0.1, nearly singular).
Prints the plug-in value, the delta-method interval, the diagnostics S_G and S_C and the two Anderson-Rubin sets.
Usage: python -X utf8 worked_example.py"""
import numpy as np
from scipy import stats
from scipy.optimize import brentq
from counterfactual_mc import precompute, S_of_theta, hull, theta_fn, C1, C2, Z

est = np.array([[1.0, 0.0, -1.0, 1.0]])
Sigma = 0.04 * np.eye(4)
for K in (0.5, -0.9):
    d = 0.0
    T, Winv = precompute(K, Sigma)
    th = float(theta_fn(est, K, d)[0])
    h = 1e-6
    grad = np.array([(theta_fn(est + h * np.eye(4)[j], K, d) - theta_fn(est - h * np.eye(4)[j], K, d))[0] / (2 * h) for j in range(4)])
    se = float(np.sqrt(grad @ Sigma @ grad))
    rvec = np.array([0, 0, -K, 1.0])
    SC = float((est[0] @ rvec) ** 2 / (rvec @ Sigma @ rvec))
    SG = float(est[0, 2:] @ np.linalg.inv(Sigma[2:, 2:]) @ est[0, 2:])
    print(f"rule z = {K} y: C_hat = {est[0,3]-K*est[0,2]:.3f}; plug-in theta = {th:.4f}; delta-method 95% interval [{th-Z*se:.3f}, {th+Z*se:.3f}]")
    print(f"   S_G = {SG:.2f} (same for every rule), S_C = {SC:.3f}; chi2_2 quantile {C2:.3f}, chi2_1 quantile {C1:.3f}")
    for name, c in (("projection (chi2_2)", C2), ("reduced (chi2_1)", C1)):
        if SC > c:
            lo, hi = hull(est, K, d, T, Winv, c)
            print(f"   {name}: bounded, hull [{lo[0]:.3f}, {hi[0]:.3f}]")
        else:
            grid = np.concatenate([-np.logspace(4, -2, 400), np.linspace(-0.01, 0.01, 3), np.logspace(-2, 4, 400)])
            S = np.array([S_of_theta(est, t, K, d, T, Winv)[0] for t in grid])
            out = grid[S > c]
            if len(out) == 0:
                print(f"   {name}: unbounded; every grid value in [-1e4, 1e4] is in the set")
            else:
                # end points of the excluded interval by root finding between neighbouring grid values
                f = lambda t: S_of_theta(est, t, K, d, T, Winv)[0] - c
                idx = np.where(S > c)[0]
                lo_end = brentq(f, grid[idx.min() - 1], grid[idx.min()], xtol=1e-10)
                hi_end = brentq(f, grid[idx.max()], grid[idx.max() + 1], xtol=1e-10)
                print(f"   {name}: unbounded; the set is the complement of the interval ({lo_end:.3f}, {hi_end:.3f}) (end points by root finding)")
