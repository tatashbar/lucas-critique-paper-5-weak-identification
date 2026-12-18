# Weak Identification and the Limits of a Standard Test: The Subset Anderson-Rubin Test under a General Covariance

Tohid Atashbar. Version v1.1, 2 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24702961 (all versions). Version 1.1: https://doi.org/10.5281/zenodo.24761233 . Version 1.0: https://doi.org/10.5281/zenodo.24702962 .

This is Paper 5 of the series "Policy-Rule Counterfactuals after the Lucas Critique". Version 1.0 (1 December 2026) was posted under the title "Policy-Rule Counterfactuals after the Lucas Critique, Paper 5: Weak identification and the limits of a standard test". Version 1.1 changes the title, the note on the first page and the date line only; no statement, proof, number or program has changed.

## What this is

A paper (`paper/paper_rank_failure.pdf`, 19 pages, with its LaTeX source) and the programs that produce the
numbers in it (`scripts/`), except those from separate check computations, whose programs are not in the
package; the paper says which.

## What is claimed

- The centre of the paper is an analytic treatment of the main design of the first chapter of Lee's (2014) MIT
  thesis. The
  phenomenon (the subset Anderson-Rubin test with reduced degrees of freedom over-rejects under a general
  covariance when the nuisance coefficient is weakly identified) and the numerical sharpness of the projection
  critical value are Lee's, by simulation.
- Proved here: the exact null law and a closed-form size in his two-instrument design at the point of no
  identification (up to 14.65% at nominal 5%); that the projection value is the smallest one valid for all
  covariances, for two instruments and for every even number with one nuisance coefficient; a stationary time-series design that produces
  these covariances; that they cannot arise from serially uncorrelated moments in the two-instrument case.
- Two partial answers to Lee's open question (a bound from Gaussian isoperimetry; validity of the reduced value
  for independent rows with enough zero-mean rows).
- Application to the counterfactual under a new policy rule: it is a rank condition on raw estimated responses;
  the projection set covers each attainable value for every rank; the rule-specific rank statistic is never
  larger than the rule-free one, which separates weak experiments from a nearly indeterminate rule.
- Application to tests of invariance across policy regimes: how many restrictions invariance imposes, and when
  they are testable.

## What is not claimed

- No new inference method. The projection argument, the Kronecker result (Guggenberger, Kleibergen, Mavroeidis
  and Chen 2012) and the boundedness dichotomy are known; Section 2 of the paper names what is known.
- Lee's question (is the reduced value valid under conditional heteroskedasticity alone?) remains open: no proof
  and no counterexample.
- Odd numbers of instruments: whether the projection value is sharp is open.
- Rules that the experiments cannot implement exactly (the least-squares target used in applied work) are not
  covered.
- On Kleibergen and Mavroeidis (2009, Theorem 1) and on the preprint arXiv:2507.01167 the paper says what its
  Section 10 says, with the limits stated there, and no more.
- We did not find an earlier statement of the results that Section 2 of the paper lists as added; Sections 2
  and 10 name and discuss the closest work. Section 11 names the results of others that are used as stated.

## How to check

See `scripts/README.md` for the commands, expected outputs and running times; saved outputs are in
`scripts/outputs/`. To rebuild the paper: `pdflatex paper_rank_failure.tex`, twice, in `paper/`.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of the AI system Claude (Anthropic) and his own tool,
Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's
direction and step-by-step guidance; see the last section of the paper. The author is responsible for the content
and for any errors.

## Licence

Paper and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

> This repository is part of my **experiments** with [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio), using different AI models ([summary of all repositories](https://github.com/tatashbar/tatashbar/blob/main/REPOSITORIES.md)). I choose each problem, suggest how to attack it, and guide the work step by step. I follow the main reasoning, and accept it, reject it, or suggest another way. I usually do not read every line of the texts or the code, except in specific cases. So if you ask me later about a specific line, I will most probably need to go back and read it to refresh my memory. Any errors are mine. The results are not yet peer reviewed.
