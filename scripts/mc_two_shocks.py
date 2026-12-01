"""Monte Carlo beyond the smallest design: two policy experiments, two rule dates, estimated covariance.

Data (T observations).  Structural shocks e1 (policy surprise), e2 (policy news), e3 (demand), i.i.d. N(0,1).
    z_t = 1.0 e1_t + 0.3 e3_t + 0.5 e1_{t-1} + 1.0 e2_{t-1} + 0.4 e3_{t-1} + noise      (policy instrument)
    y_t = -0.3 e1_t - 0.2 e2_t + 0.8 e3_t - 0.8 e1_{t-1} - 0.5 e2_{t-1} + 1.0 e3_{t-1} + noise      (outcome)
Proxies p_jt = alpha_j e_jt + nu_jt (nu ~ N(0,1)); alpha_1 = alpha_2 = alpha (strength of the policy proxies),
alpha_3 = 2.  Optional conditional heteroskedasticity: all structural shocks and noises of period t are multiplied
by s_t = sqrt((1 + nu_1t^2 + nu_2t^2)/3), a function of the proxy noise, which makes the moment covariance
non-Kronecker.
Estimation: OLS of x_t = (y_t, y_{t+1}, z_t, z_{t+1}) on (p_t, p_{t-1}, constant); the coefficients on p_t are the
raw responses Pi = [x0, G] (baseline = response to the demand proxy; G = responses to the two policy proxies).
Covariance: heteroskedasticity-robust sandwich (HC0) for the 12 coefficients.
Counterfactual: rule z = phi * y at both dates (K = phi I_2, d = 0); target theta = counterfactual y_{t+1}
(l = (0, 1)), per unit of the demand proxy.  q = 2, H = 2, k = 2; N(theta0) is 3 x 3.
Sets: projection {S <= chi2_3 q.}, reduced {S <= chi2_1 q.}, delta-method interval.
S is minimised over a grid of 2,562 directions on the half sphere and refined by a local search.

Usage: python -X utf8 mc_two_shocks.py [reps] [T] [seed]
"""
import sys

import numpy as np
from scipy import optimize, stats

C1 = stats.chi2.ppf(0.95, 1); C3 = stats.chi2.ppf(0.95, 3); ZQ = stats.norm.ppf(0.975)
RESP = {  # responses of (y_t, y_{t+1}, z_t, z_{t+1}) to e1_t, e2_t, e3_t
    1: np.array([-0.3, -0.8, 1.0, 0.5]),
    2: np.array([-0.2, -0.5, 0.0, 1.0]),
    3: np.array([0.8, 1.0, 0.3, 0.4]),
}


def sphere_grid(n=2562):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - i / n)                 # half sphere
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


WG = sphere_grid()
HAC_LAGS = 0          # set to 1 by mc_two_shocks_followup.py


def simulate(T, alpha, hetero, rng):
    n = T + 2
    e = rng.standard_normal((n, 3)); nu = rng.standard_normal((n, 3)); xi = 0.5 * rng.standard_normal((n, 2))
    al = np.array([alpha, alpha, 2.0])
    p = al * e + nu
    if hetero:
        s = np.sqrt((1 + nu[:, 0] ** 2 + nu[:, 1] ** 2) / 3)[:, None]
        e = e * s; xi = xi * s
    y = np.zeros(n); z = np.zeros(n)
    y[1:] = (e[1:] @ np.array([-0.3, -0.2, 0.8]) + e[:-1] @ np.array([-0.8, -0.5, 1.0]) + xi[1:, 0])
    z[1:] = (e[1:] @ np.array([1.0, 0.0, 0.3]) + e[:-1] @ np.array([0.5, 1.0, 0.4]) + xi[1:, 1])
    t = np.arange(1, n - 1)
    X = np.column_stack([y[t], y[t + 1], z[t], z[t + 1]])
    Rg = np.column_stack([p[t], p[t - 1], np.ones(len(t))])
    B = np.linalg.lstsq(Rg, X, rcond=None)[0]                     # (7, 4)
    U = X - Rg @ B
    XtXi = np.linalg.inv(Rg.T @ Rg)
    # coefficient on proxy j for variable i: B[j, i]; raw responses Pi[i, col] with col order (p3, p1, p2)
    order = [2, 0, 1]
    Pi = B[order, :].T                                            # (4, 3)
    A = (Rg @ XtXi)[:, order]                                     # (T, 3): influence of obs t on the 3 coefficients
    # vec(Pi) with columns stacked: element (i, c) -> index c*4 + i ; influence = A[t, c] * U[t, i]
    infl = (A[:, :, None] * U[:, None, :]).reshape(len(t), 12)
    Sigma = infl.T @ infl                                         # covariance of vec(Pi_hat) (already divided by n)
    if HAC_LAGS:
        # the scores are serially correlated at lag one (the errors of the lead variables contain next period's
        # shocks, and current errors contain last period's): add the lag-1 autocovariances (no kernel weight)
        G1 = infl[1:].T @ infl[:-1]
        Sigma = Sigma + G1 + G1.T
    return Pi, Sigma


E_S = 0.955907029507250      # E sqrt((1 + chi2_2)/3): mean of the volatility factor s_t in the heteroskedastic design


def true_pi(alpha, hetero=False):
    """Population coefficients on the proxies.  In the heteroskedastic design the shocks are e_t s_t with s_t a
    function of the proxy noise, so Cov(p_jt, e_jt s_t) = alpha_j E[s]: every column, including the baseline, is
    scaled by E[s] < 1.  (The first version of this script omitted the factor and so used a wrong true value in
    the heteroskedastic rows.)"""
    al = np.array([alpha, alpha, 2.0])
    coef = al / (al ** 2 + 1) * (E_S if hetero else 1.0)
    return np.column_stack([coef[2] * RESP[3], coef[0] * RESP[1], coef[1] * RESP[2]])


def make_T(phi):
    R = np.hstack([-phi * np.eye(2), np.eye(2)]); L = np.array([[0.0, 1.0, 0.0, 0.0]])
    return np.vstack([R, L]), R, L


def theta_of(Pi, phi):
    T_, R, L = make_T(phi)
    x0, G = Pi[:, 0], Pi[:, 1:]
    C = R @ G; b = -R @ x0
    return float((L @ x0 + L @ G @ np.linalg.solve(C, b))[0])


def ar_values(Pi, Sigma, phi, theta0, W):
    """AR(theta0, w) for the rows w of W.  Sigma is the covariance of vec(Pi_hat) itself (no further scaling)."""
    T_, R, L = make_T(phi)
    N = T_ @ Pi
    N[2, 0] -= theta0
    g = W @ N.T                                                   # (nw, 3)
    S4 = Sigma.reshape(3, 4, 3, 4)                                # [c, i, c', i']
    Sw = np.einsum("wc,cidj,wd->wij", W, S4, W)                   # (nw, 4, 4)
    Ww = np.einsum("ai,wij,bj->wab", T_, Sw, T_)
    sol = np.linalg.solve(Ww, g[:, :, None])[:, :, 0]
    return np.einsum("wa,wa->w", g, sol)


def S_stat(Pi, Sigma, phi, theta0):
    v = ar_values(Pi, Sigma, phi, theta0, WG)
    k = int(np.argmin(v)); w0 = WG[k]
    f = lambda w: ar_values(Pi, Sigma, phi, theta0, (w / np.linalg.norm(w))[None, :])[0]
    r = optimize.minimize(f, w0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 400})
    return min(v[k], r.fun)


def rank_stat(Pi, Sigma, M):
    """min over unit u in R^2 of (M G u)' [M Sigma_G(u) M']^{-1} (M G u); M = R gives S_C, M = I_4 gives S_G."""
    ang = np.linspace(0, np.pi, 721)[:-1]
    U = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    G = Pi[:, 1:]
    S4 = Sigma.reshape(3, 4, 3, 4)[1:, :, 1:, :]
    g = U @ (M @ G).T
    Sw = np.einsum("wc,cidj,wd->wij", U, S4, U)
    Ww = np.einsum("ai,wij,bj->wab", M, Sw, M)
    sol = np.linalg.solve(Ww, g[:, :, None])[:, :, 0]
    return float(np.min(np.einsum("wa,wa->w", g, sol)))


def hull(Pi, Sigma, phi, c):
    """Hull of the union over grid directions with w0 != 0 of {theta0 : AR(theta0, w) <= c}."""
    T_, R, L = make_T(phi)
    W = WG[np.abs(WG[:, 0]) > 1e-6]
    N = T_ @ Pi
    p = W @ N.T
    S4 = Sigma.reshape(3, 4, 3, 4)
    Sw = np.einsum("wc,cidj,wd->wij", W, S4, W)
    Ww = np.einsum("ai,wij,bj->wab", T_, Sw, T_)
    Wi = np.linalg.inv(Ww)
    e = np.array([0.0, 0.0, 1.0])
    A = W[:, 0] ** 2 * Wi[:, 2, 2]
    B = W[:, 0] * np.einsum("wa,wab,b->w", p, Wi, e)
    Cq = np.einsum("wa,wab,wb->w", p, Wi, p) - c
    disc = B * B - A * Cq
    ok = disc >= 0
    if not ok.any():
        return np.nan, np.nan
    root = np.sqrt(disc[ok])
    return float(np.min((B[ok] - root) / A[ok])), float(np.max((B[ok] + root) / A[ok]))


def run(alpha, phi, hetero, reps, T, rng):
    th = theta_of(true_pi(alpha, hetero), phi)
    T_, R, L = make_T(phi)
    cov3 = cov1 = covd = b3 = b1 = 0
    len3 = []; len1 = []; lend = []
    for _ in range(reps):
        Pi, Sigma = simulate(T, alpha, hetero, rng)
        S = S_stat(Pi, Sigma, phi, th)
        cov3 += S <= C3; cov1 += S <= C1
        h = 1e-6; grad = np.zeros(12); v = Pi.T.reshape(-1).copy()          # vec with columns stacked
        base = lambda vv: theta_of(vv.reshape(3, 4).T, phi)
        for j in range(12):
            d = np.zeros(12); d[j] = h
            grad[j] = (base(v + d) - base(v - d)) / (2 * h)
        se = np.sqrt(grad @ Sigma @ grad)
        covd += abs(base(v) - th) <= ZQ * se
        lend.append(2 * ZQ * se)
        SC = rank_stat(Pi, Sigma, R)
        for c, tag in ((C3, 3), (C1, 1)):
            if SC > c:
                lo, hi = hull(Pi, Sigma, phi, c)
                (len3 if tag == 3 else len1).append(hi - lo)
                if tag == 3: b3 += 1
                else: b1 += 1
            else:
                (len3 if tag == 3 else len1).append(np.inf)
    med = lambda a: float(np.median(a))
    return (th, cov3 / reps, cov1 / reps, covd / reps, b3 / reps, b1 / reps, med(len3), med(len1), med(lend))


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261130
    rng = np.random.default_rng(seed)
    print(f"T = {T}, replications = {reps}, seed = {seed}; s.e. of a coverage near 0.95: {np.sqrt(0.05*0.95/reps):.4f}")
    print("errors | proxy strength alpha | rule phi | true theta | cover proj (chi2_3) | cover reduced (chi2_1) | cover delta | "
          "P(bounded) proj | P(bounded) reduced | median length proj | reduced | delta")
    for hetero in (False, True):
        for alpha, phi in ((2.0, 1.5), (0.5, 1.5), (0.15, 1.5), (2.0, -1.3), (2.0, -1.39)):
            r = run(alpha, phi, hetero, reps, T, rng)
            print(f"{'heterosk.' if hetero else 'homosk.'} | {alpha} | {phi} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.3f} | "
                  f"{r[4]:.3f} | {r[5]:.3f} | {r[6]:.3g} | {r[7]:.3g} | {r[8]:.3g}", flush=True)
