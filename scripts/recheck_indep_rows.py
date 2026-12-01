"""Recomputation of the largest cells of search_indep_rows.py (a/b = 10000) with a finer minimiser: the grid of
1440 directions of the search, then six rounds of local zoom around each draw's best direction, started from
every local minimum of the grid.  The grid alone over-estimates the minimum when a/b is large, because the
second term varies on a scale of sqrt(b/a) = 0.01 radians around w = (0, 1).
Usage: python -X utf8 recheck_indep_rows.py [n_draws] [seed]
       python -X utf8 recheck_indep_rows.py [n_draws] [seed] all     (all 125 cells of the search at a/b = 10000)
       python -X utf8 recheck_indep_rows.py [n_draws] [seed] top     (the three largest cells of the run "all", new draws)"""
import sys
import numpy as np
CHI1 = 3.841458820694124
ANG = np.linspace(0, np.pi, 1441)[:-1]

def val(r1, r2, a, b, ang):
    c, s = np.cos(ang), np.sin(ang)
    return (r1[:, [0]] * c + r1[:, [1]] * s) ** 2 + (r2[:, [0]] * c + r2[:, [1]] * s) ** 2 / (a * c ** 2 + b * s ** 2)

def rej(a, b, phi, m1, m2, n, rng):
    u = np.array([np.cos(phi), np.sin(phi)])
    out_grid = out_fine = 0
    for s0 in range(0, n, 5000):
        k = min(5000, n - s0)
        r1 = rng.standard_normal((k, 2)) + m1 * u
        r2 = rng.standard_normal((k, 2)) * np.sqrt([a, b]) + m2 * u
        v = val(r1, r2, a, b, ANG[None, :])                      # (k, A)
        grid = v.min(axis=1)
        # the three best grid points that are local minima, each refined
        loc = (v <= np.roll(v, 1, axis=1)) & (v <= np.roll(v, -1, axis=1))
        vv = np.where(loc, v, np.inf)
        idx = np.argsort(vv, axis=1)[:, :3]
        best = grid.copy()
        for j in range(3):
            arg = ANG[idx[:, j]][:, None]
            step = ANG[1] - ANG[0]
            cur = np.take_along_axis(v, idx[:, [j]], axis=1)[:, 0]
            for _ in range(6):
                cand = arg + np.linspace(-step, step, 41)[None, :]
                w = val(r1, r2, a, b, cand)
                i = w.argmin(axis=1)
                cur = np.minimum(cur, w.min(axis=1))
                arg = np.take_along_axis(cand, i[:, None], axis=1)
                step /= 8
            best = np.minimum(best, cur)
        out_grid += np.sum(grid > CHI1); out_fine += np.sum(best > CHI1)
    return out_grid / n, out_fine / n

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 20261130)
    print(f"{n} draws per cell; s.e. near 0.05: {np.sqrt(0.05*0.95/n):.5f}")
    print("a/b | angle | m1 | m2 (s.d.) | rejection, grid of the search | rejection, refined minimiser")
    if len(sys.argv) > 3 and sys.argv[3] == "all":
        ab = 1e4; a, b = np.sqrt(ab), 1 / np.sqrt(ab); top_g = top_f = 0.0
        for phi in (0.0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2):
            for m1 in (0.5, 1.0, 2.0, 4.0, 8.0):
                for m2s in (0.5, 1.0, 2.0, 4.0, 8.0):
                    m2 = m2s * np.sqrt(a * np.cos(phi) ** 2 + b * np.sin(phi) ** 2)
                    g, f = rej(a, b, phi, m1, m2, n, rng)
                    top_g = max(top_g, g); top_f = max(top_f, f)
                    print(f"{ab:g} | {phi:.3f} | {m1} | {m2s} | {g:.5f} | {f:.5f}", flush=True)
        print(f"largest of the 125 cells: grid of the search {top_g:.5f}, refined minimiser {top_f:.5f}")
        sys.exit()
    if len(sys.argv) > 3 and sys.argv[3] == "top":
        cells = ((1e4, np.pi / 2, 8.0, 0.5), (1e4, np.pi / 4, 8.0, 0.5), (1e4, np.pi / 2, 4.0, 2.0))
    else:
        cells = None
    for ab, phi, m1, m2s in cells or ((1e4, 0.0, 4.0, 8.0), (1e4, 0.0, 0.5, 8.0), (1e4, 0.0, 1.0, 8.0), (1e4, 0.0, 2.0, 8.0),
                             (1e4, 0.0, 8.0, 8.0), (100.0, np.pi / 2, 8.0, 2.0), (10.0, 3 * np.pi / 8, 8.0, 0.5)):
        a, b = np.sqrt(ab), 1 / np.sqrt(ab)
        m2 = m2s * np.sqrt(a * np.cos(phi) ** 2 + b * np.sin(phi) ** 2)
        g, f = rej(a, b, phi, m1, m2, n, rng)
        print(f"{ab:g} | {phi:.3f} | {m1} | {m2s} | {g:.5f} | {f:.5f}", flush=True)
