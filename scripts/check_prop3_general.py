"""Proposition 3 with different persistences: the long-run covariance of vec(u_t z_t') is summed numerically
and compared with L = 1 + 4 q sin(w)^2 / (1 - q)^2, q = a_z a_u."""
import numpy as np

def R(w):
    return np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]])

def ratio(az, au, w, n=4000):
    lr = np.zeros((4, 4))
    for s in range(-n, n + 1):
        Rs = R(s * w)
        lr += (az ** abs(s)) * (au ** abs(s)) * np.kron(Rs, Rs) / ((1 - az ** 2) * (1 - au ** 2))
    lr = (lr + lr.T) / 2
    I = np.eye(2).reshape(-1); J = np.array([[0, 1], [-1, 0]]).reshape(-1)
    D = np.diag([1, -1]).reshape(-1); F = np.array([[0, 1], [1, 0]]).reshape(-1)
    v = [b @ lr @ b / (b @ b) for b in (I, J, D, F)]
    off = max(abs(a @ lr @ b) for a in (I, J) for b in (D, F))
    return v, off

worst = 0.0
for az, au, w in [(0.8, 0.8, np.pi / 2), (0.9, 0.5, np.pi / 3), (0.6, 0.95, 1.0), (0.3, 0.7, 2.5), (0.9, 0.9, 0.2)]:
    v, off = ratio(az, au, w)
    q = az * au
    L = 1 + 4 * q * np.sin(w) ** 2 / (1 - q) ** 2
    num = v[0] / v[2]
    worst = max(worst, abs(num / L - 1), abs(v[0] / v[1] - 1), abs(v[2] / v[3] - 1), off)
    print(f"a_z = {az}, a_u = {au}, w = {w:.4f}: numerical ratio {num:.6f}, formula {L:.6f}")
print(f"largest relative deviation (ratio, equal variances within each plane, cross terms): {worst:.2e}")
