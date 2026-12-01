"""Rerun of the heteroskedastic rows of mc_two_shocks.py with the corrected true value (see true_pi), plus the
strong-proxy row at T = 1600 and at T = 400 with the true covariance.
Usage: python -X utf8 mc_two_shocks_hetero_rerun.py [reps] [seed]"""
import sys
import numpy as np
import mc_two_shocks as m
from mc_two_shocks_followup import cover

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 20261202)
    print(f"heteroskedastic design, corrected true value; replications {reps}; s.e. near 0.95: {np.sqrt(.05*.95/reps):.4f}")
    print("case | proxy strength | rule phi | true theta | cover proj | cover reduced | cover delta | P(bounded) proj | P(bounded) reduced | median length proj / reduced / delta")
    r = cover(2.0, 1.5, True, reps, 1600, rng)
    print(f"T = 1600, estimated covariance | 2.0 | 1.5 | {m.theta_of(m.true_pi(2.0, True), 1.5):.3f} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f}", flush=True)
    _, Sbig = m.simulate(400000, 2.0, True, rng)
    r = cover(2.0, 1.5, True, reps, 400, rng, Sigma_fixed=Sbig * (400000 / 400))
    print(f"T = 400, true covariance | 2.0 | 1.5 | | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f}", flush=True)
    for alpha, phi in ((2.0, 1.5), (0.5, 1.5), (0.15, 1.5), (2.0, -1.3), (2.0, -1.39)):
        r = m.run(alpha, phi, True, reps, 400, rng)
        print(f"T = 400, estimated covariance | {alpha} | {phi} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3g} / {r[7]:.3g} / {r[8]:.3g}", flush=True)
