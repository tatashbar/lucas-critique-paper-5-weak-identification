"""Comparison of the closed form of Theorem 1 with the simulated values of Lee (2014, chapter 1, Table 1, rows
with no identification).  His design (k = 2, m_W = 1): after his normalisation the covariance of the two columns
(structural-error column, first-stage column) is [[(1 + eta^2) I, -eta R'], [-eta R, I]] with R = [[0,-1],[1,0]].
Rescaling the first column by (1 + eta^2)^(-1/2) gives unit variances and cross block rho * (rotation),
rho = eta / sqrt(1 + eta^2): the family of Theorem 1 with (L - 1)/(L + 1) = rho, i.e. L = (1 + rho)/(1 - rho).
The minimum-AR statistic is invariant to that rescaling.
Usage: python -X utf8 lee_table_check.py"""
import numpy as np
from scipy import optimize, stats
from size_2x2 import size_at_zero

lee_ar95 = {0: (1.67, 1.68, 1.68, 1.66, 1.70, 1.68), 1: (3.42, 3.37, 3.41, 3.37, 3.40, 3.37),
            4: (5.21, 5.21, 5.26, 5.19, 5.22, 5.18), 10: (5.70, 5.67, 5.66, 5.67, 5.69, 5.66)}
lee_se = {0: 0.014, 1: 0.029, 4: 0.036, 10: 0.037}
print("eta | rho | L | closed-form 0.95 quantile | Lee's six simulated values (s.e.) | closed-form P(S > 3.8415)")
for eta in (0, 1, 4, 10, 20):
    rho = eta / np.sqrt(1 + eta ** 2)
    L = (1 + rho) / (1 - rho)
    q = optimize.brentq(lambda c: size_at_zero(L, c) - 0.05, 0.01, 12.0)
    lee = lee_ar95.get(eta)
    print(f"{eta} | {rho:.5f} | {L:.3f} | {q:.4f} | {lee if lee else 'not in his Table 1'} ({lee_se.get(eta, '')}) | {size_at_zero(L, stats.chi2.ppf(0.95, 1)):.4f}")

# ---- his Table 3 (k = 2l instruments, block copies of eta R with eta = 20, no identification): the statistic is
# the closed form of Theorem 2 of the paper with J = k/2 blocks:
#     S = sum_j (|p_j|^2 + |m_j|^2) - 2 |sum_j p_j conj(m_j)|,   E|p_j|^2 = 2L/(L+1), E|m_j|^2 = 2/(L+1).
if __name__ == "__main__":
    rng = np.random.default_rng(20261130)
    lee3 = {4: (7.56, 9.28), 6: (10.42, 12.36), 10: (15.75, 18.05), 30: (39.93, 43.45)}
    eta = 20.0; rho = eta / np.sqrt(1 + eta ** 2); L = (1 + rho) / (1 - rho)
    n = 2_000_000
    print("\nk | closed-form law, simulated 0.90 and 0.95 quantiles (2,000,000 draws) | Lee's AR90, AR95 (his s.e. 0.03 to 0.07)")
    for k, (a90, a95) in lee3.items():
        J = k // 2
        m = min(n, 4_000_000 // J)
        p = (rng.standard_normal((m, J)) + 1j * rng.standard_normal((m, J))) * np.sqrt(L / (L + 1))
        mm = (rng.standard_normal((m, J)) + 1j * rng.standard_normal((m, J))) * np.sqrt(1 / (L + 1))
        S = (np.abs(p) ** 2 + np.abs(mm) ** 2).sum(1) - 2 * np.abs((p * np.conj(mm)).sum(1))
        print(f"{k} | {np.quantile(S, 0.90):.3f}, {np.quantile(S, 0.95):.3f} | {a90}, {a95}")
