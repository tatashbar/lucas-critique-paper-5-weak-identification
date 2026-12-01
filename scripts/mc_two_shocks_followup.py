"""Follow-up to mc_two_shocks.py for the two rows with strong proxies and a well-conditioned rule (alpha = 2,
phi = 1.5), where the reduced set covered 0.932 (homoskedastic) and 0.925 (heteroskedastic) at T = 400.
(a) the same rows at T = 1600 with the estimated covariance;
(b) T = 400 with the TRUE covariance of the estimator in place of the estimated one (approximated by the
    sandwich estimate from one sample of 400,000 observations, rescaled to T = 400).
Usage: python -X utf8 mc_two_shocks_followup.py [reps] [seed]"""
import sys
import numpy as np
import mc_two_shocks as m

def cover(alpha, phi, hetero, reps, T, rng, Sigma_fixed=None):
    th = m.theta_of(m.true_pi(alpha, hetero), phi)
    c3 = c1 = cd = 0
    for _ in range(reps):
        Pi, Sigma = m.simulate(T, alpha, hetero, rng)
        if Sigma_fixed is not None:
            Sigma = Sigma_fixed
        S = m.S_stat(Pi, Sigma, phi, th)
        c3 += S <= m.C3; c1 += S <= m.C1
        v = Pi.T.reshape(-1).copy(); h = 1e-6; grad = np.zeros(12)
        base = lambda vv: m.theta_of(vv.reshape(3, 4).T, phi)
        for j in range(12):
            d = np.zeros(12); d[j] = h
            grad[j] = (base(v + d) - base(v - d)) / (2 * h)
        cd += abs(base(v) - th) <= m.ZQ * np.sqrt(grad @ Sigma @ grad)
    return c3 / reps, c1 / reps, cd / reps

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 20261201)
    print(f"replications {reps}; s.e. near 0.95: {np.sqrt(.05*.95/reps):.4f}")
    print("errors | case | cover proj (chi2_3) | cover reduced (chi2_1) | cover delta")
    m.HAC_LAGS = 0     # a lag-1 correction changes the variances by about one percent (checked on 200,000 observations)
    for hetero in (False, True):
        tag = "heterosk." if hetero else "homosk."
        r = cover(2.0, 1.5, hetero, reps, 1600, rng)
        print(f"{tag} | T = 1600, estimated covariance | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f}", flush=True)
        _, Sbig = m.simulate(400000, 2.0, hetero, rng)
        r = cover(2.0, 1.5, hetero, reps, 400, rng, Sigma_fixed=Sbig * (400000 / 400))
        print(f"{tag} | T = 400, true covariance | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f}", flush=True)
