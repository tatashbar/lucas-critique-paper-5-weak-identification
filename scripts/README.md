# Programs

Python 3.11; packages: numpy, scipy, sympy, mpmath. Run in this folder with `python -X utf8`. Seeds default to
20261130 and are printed. Saved outputs are in `outputs/`.

The programs print statement labels in the numbering of the paper. A few internal names remain
inside the code only: in `size_2x2.py` and `explore_symmetric.py` the mean matrix is the variable `M` (the X of
the paper); `stability_checks.py` is organised in PART 1 (Theorem 2), PART 2 (Theorem 9), PART 3 and PART 4
(the example of Section 8); `check_exact.py` numbers its checks E1 to E7 (E1, E2: Lemma 3; E3: attainable set of
Section 7; E4: Theorem 8; E5: Proposition 4; E6: Proposition 3 with equal persistence; E7: Theorem 1(b)).

| Command | What it checks or computes | Expected | Time |
|---|---|---|---|
| `python -X utf8 size_2x2.py` | Theorem 1: closed form against a numerical minimiser; size formula against 2,000,000 draws | `Theorem 1(a): ... 1.43e-08`; sizes 0.0035, 0.0746, 0.1120; `L* = 8.7120` | 1 minute |
| `python -X utf8 check_exact.py` | exact rational checks of Lemma 3, the attainable set, the inequalities of Theorem 8, Proposition 4, the series of Proposition 3 (equal persistence); Theorem 1(b) against numerical integration | `exact checks passed: E1: 194, E2: 175, E3: 94, E4a: 97, E4b: 97, E5: 100, E6: 9`; `E7: largest ... 2.43e-11` | 2 minutes |
| `python -X utf8 lee_table_check.py` | quantiles of the law of Theorems 1 and 2 against the simulated tables of Lee (2014) | 1.6750, 3.4017, 5.2106, 5.6804; 9.290, 12.371, 18.010, 43.331 | 1 minute |
| `python -X utf8 ts_example.py 2000 20000` | Proposition 3: long-run covariance and rejection frequency | rejection 0.0777 and 0.1123; closed form 0.0771 and 0.1106 | 1 minute |
| `python -X utf8 check_prop3_general.py` | Proposition 3 with different persistences: long-run covariance summed numerically against the formula for L | five lines with equal ratios; deviation of order 1e-14 | seconds |
| `python -X utf8 feasible_iid.py 500 20000` | reduced test with an estimated weight matrix (Section 9); 30-digit values of the size | 0.0762 at L = 19, 0.1065 at L = 99; `exp(-c/2) = 0.146500064486...` | 3 minutes |
| `python -X utf8 side_probability.py` | remarks after Theorem 5 | 0.42264973...; bounds 0.0544 and 0.3765 | under a minute |
| `python -X utf8 stability_checks.py` | Theorem 2 for 1, 2, 3 blocks; Theorem 9 in exact arithmetic (300 instances); the ratio test | limits 0.1465, 0.0986, 0.0862; 0.0461 and 0.0723 for two blocks at L = 19, 99 | a few minutes |
| `python -X utf8 check_theorem2a.py` | remark at the end of Section 8 (Kronecker within regimes) | rejection at most nominal | a few minutes |
| `python -X utf8 benchmark_fieller.py` | Appendix A | coverage 0.9496 to 0.9504; delta method 0.1123 | 1 minute |
| `python -X utf8 worked_example.py` | worked example of Section 7 | the intervals quoted there | seconds |
| `python -X utf8 counterfactual_mc.py 20000` | Section 9, smallest design | projection coverage at least 0.978; 0.926 in the last row | 7 minutes |
| `python -X utf8 mc_two_shocks.py 1000 400` | Table 1, homoskedastic rows; a second, independent replication of the heteroskedastic rows | `outputs/mc_two_shocks_output.txt` | 12 minutes |
| `python -X utf8 mc_two_shocks_hetero_rerun.py` | Table 1, heteroskedastic rows | `outputs/mc_two_shocks_hetero_rerun_output.txt` | 8 minutes |
| `python -X utf8 mc_two_shocks_followup.py` | first row of Table 1 at T = 1600 | 0.990, 0.950, 0.955 | 4 minutes |
| `python -X utf8 explore_balanced.py 30000` | Section 6, numerical evidence: 16 balanced covariances | largest cell 0.0539 | 7 minutes |
| `python -X utf8 search_separable.py 2 60 10000`, `search_separable.py 3 60 10000` | Section 6: sixty random separable designs for two and three moments | the logs in `outputs/` | 25 and 30 minutes |
| `python -X utf8 recheck_design.py 2 12`, `recheck_design.py 3 34` | Section 6: the two flagged designs with a finer minimiser | 0.050 to 0.052 | 20 and 30 minutes |
| `python -X utf8 search_indep_rows.py` | Section 6: independent rows with two rows of nonzero mean, search on a grid of directions | at most 0.0513 for variance ratios up to 100; 0.058 to 0.059 in five cells at ratio 10000 | 30 minutes |
| `python -X utf8 recheck_indep_rows.py 400000`; `recheck_indep_rows.py 100000 20261130 all`; `recheck_indep_rows.py 400000 20261201 top` | Section 6: the five largest cells of that search with a refined minimiser; all 125 cells at ratio 10000; the three largest cells of the run `all` with new draws | 0.0490 to 0.0505; largest of the 125 cells 0.0516; 0.0488 to 0.0496 | 5, 55 and 3 minutes |

`explore_symmetric.py` and `explore_cone.py` are helper modules (generic minimiser of the statistic on a grid of
directions). A grid minimiser over-estimates the minimum, which can only raise rejection frequencies.

Outputs in `outputs/`: every file was produced by running the command above in this folder, with the default
seeds. Notes on particular files:

- `mc_two_shocks_output.txt` and `mc_two_shocks_hetero_rerun_output.txt` both contain the five heteroskedastic
  rows at T = 400, from different random streams (seeds 20261130 and 20261202). Table 1 of the paper shows those of
  `mc_two_shocks_hetero_rerun_output.txt`; the others agree with them within sampling error (1,000 replications).
  In the same way the heteroskedastic row at T = 1600 appears in `mc_two_shocks_followup_output.txt` (0.997,
  0.941, 0.944) and in `mc_two_shocks_hetero_rerun_output.txt` (0.998, 0.958, 0.957).
- The logs of `search_separable.py` contain two flagged designs (0.2034 and 0.0569 for design 12 with two moments;
  0.2794 and 0.0773 for design 34 with three) that are artefacts of the minimiser; `recheck_design_p2_12_output.txt`
  and `recheck_design_p3_34_output.txt` have their recomputations.
- `search_indep_rows_output.txt` shows five cells of 0.058 to 0.059 at variance ratio 10000. These are artefacts of
  the grid of 1,440 directions (the statistic varies on a scale of 0.01 radians there).
  `recheck_indep_rows_output.txt` gives 0.0490 to 0.0505 for those cells with a refined minimiser (400,000 draws,
  standard error 0.0003); `recheck_indep_rows_all_output.txt` has all 125 cells at that ratio (100,000 draws,
  standard error 0.0007; largest 0.0516); `recheck_indep_rows_top_output.txt` has the three largest cells of that run
  with 400,000 new draws (0.0488 to 0.0496).
- In `ts_example_output.txt` the row with persistence 0.9 and angle pi/6 (simulated 0.0728, closed form 0.0806) is
  the one with the largest error of the simulated long-run covariance (0.038) at T = 2000; the formula for L at
  general angles is confirmed by `check_prop3_general.py`, so the gap is a finite-sample one. The paper does not
  quote that row.
