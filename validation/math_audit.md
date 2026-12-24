# Review of the mathematics for v0.9.0

This note records what a review of all formulas in v0.8.1 found, and what was done with each finding. The formulas for
the ten models, the likelihoods, the gradients, the metrics and the documentation were derived again, compared with the
code and the literature, and tested numerically: by enumeration of all graphs for small networks, with independent naive
implementations, and by sampling. Every finding was then checked a second time by an attempt to refute it. The 78
reports describe 45 distinct issues.

**What is correct.** The means, variances and within-dyad covariances of the matrix entries of all models, the
likelihoods and their gradients, and the expected motif counts under the DBCM and the RBCM (for networks without
self-loops).

**Regression tests.** `test/math_audit.jl` tests the corrections in the code against independent reference values.
Status "documented" means that the behaviour is unchanged and is now described where users will look for it.


## A. Errors in the code

| Id | Where | Finding | Evidence | Status |
|:---|:---|:---|:---|:---|
| A1 | `project(::BiCM)`, `project(::DBiCM)` | The multiple-testing correction covered only the pairs that co-occur. That selection depends on the data; the pool must contain all pairs. | Random bipartite graph without any signal (200 × 100 nodes, p = 0.005, first seed of the test): 214 of the 219 co-occurring pairs validated, 0 after the correction. The error depends on the density: at p = 0.03, v0.8.1 validates nothing either. | Fixed. `project` also returns an edgeless graph, instead of an error, when no pair co-occurs. |
| A2 | constructors, `motifs`, `M1`-`M13`, `motif_fluxes`, `reciprocity(G)` | The matrix formulas hold for a zero diagonal only, and the constructors counted self-loops in the degrees although the models exclude them. Four of the demo food webs contain self-loops. | Chesapeake Bay has one self-loop and no reciprocated triangle. The documentation reported z = 13.3 for `M13`; without the loop z = -0.80. | Fixed. Constructors drop self-loops with a warning, metrics ignore the diagonal. The data files are unchanged. |
| A3 | `ANND_in` | Averaged over the out-neighbours and divided by the in-degree. | Chesapeake Bay, node 5: 43.0 instead of 2.0. On maspalomas, 12 of 24 values exceeded the largest in-degree. | Fixed |
| A4 | `wedges` | ``½Σk(k-1)`` evaluated on `Ĝ` depends on the constrained degrees only, so the "expected" number equalled the observed one. The multilinear form ``½(Σk² - Σa²)`` is exact. | Karate club: 528.0, exact expectation 578.33. The standard deviation changes from 95.29 to 97.33. | Fixed |
| A5 | `softplus` | Written with `max` and `abs`, whose automatic derivatives do not combine correctly at 0. Leaves of a tree start exactly there. | Derivative at 0: -0.5 instead of 0.5. Solves of tree-like graphs failed. | Fixed |
| A6 | `UBCM`, `UECM`, `CReM` with a directed graph | Degrees and strengths were the sums over both directions, so a reciprocated link counted twice. | Up to twice the number of links. | Fixed. `UBCM` uses the number of distinct neighbours. `UECM` and `CReM` require explicit sequences. |
| A7 | `V_motifs(::BiCM; layer=:⊥, precomputed=false)` | The alias selected the wrong layer size. | Corporate club: 140.9 instead of 449.3. | Fixed |
| A8 | `Vn_sigma(...; method=:delta)` | Nodes with a degree below n were skipped, but the derivative of the polynomial is not zero there. | Tree-like example, n = 3: σ = 0 and z = -Inf; correct first-order value 1.04. | Fixed |
| A9 | `V_motifs(m, i, j)`, `V_PB_parameters` | For i = j the two entries are the same variable, so the probability is p and not p². | Corporate club, node 1: 1.127 instead of its degree, 3. | Fixed |
| A10 | `rand(::DBiCM)` | Built both dense probability matrices for every sample. |  | Fixed. The samples are identical for the same seed. |
| A11 | `initial_guess(...; method=:chung_lu)` | Normalised by the wrong number (UBCM, DBCM, RBCM). Affects the starting point only. | Karate club: 0.47 expected links at the guess instead of about 58. | Fixed |
| A12 | `AICc` | The correction has a pole at n = k + 1 and is negative beyond it, which rewards parameters. | RBCM with 4 nodes: AICc = -281. | Fixed. Returns `Inf` with a warning. |
| A13 | p-values in `project` | `1 - cdf` loses all digits for small tail probabilities. | Poisson(2), k = 25: 0 instead of 3.2e-19. | Fixed. No effect at the usual significance levels. |

## B. Approximations and conventions that were not stated

| Id | Where | Finding | Evidence | Status |
|:---|:---|:---|:---|:---|
| B1 | `σₓ` for the RBCM and the binary layer of the CRWCM | The gradient is evaluated at ``⟨a_ij⟩⟨a_ji⟩`` where the model has ``p↔_ij``. For metrics with such products this is not a consistent first-order result. The formula agrees with Squartini & Garlaschelli (2011), Eq. C.17. | Rhesus `M13`: 56.3, exact 72.7. Number of reciprocated links in a sparse network of 100 nodes: 3.25, exact 10.14. `M8` with 4 nodes: 0.22, exact 1.08. | Documented. `σₓ` is unchanged. `metric_sigma` linearises in the dyad states (rhesus `M13`: 69.3) and computes the exact value (72.7) for motifs and reciprocated links. |
| B2 | accuracy of `σₓ` | The documentation called it "highly reliable" and blamed failures on small expected counts. For multilinear metrics in independent entries it is always a lower bound, and the gap depends on the link probabilities. | DBCM motifs on three networks: 0.22 to 0.98 times the true value. Chesapeake Bay `M9`, expected count 10.6: z = -3.1, sampled -1.4. | Documented. `metric_sigma` with `method=:exact` gives the exact value for wedges, triangles, motifs and reciprocated links. `taylor_error` estimates the error for any other metric. |
| B3 | plug-in mean `X(Ĝ)` | Presented as an approximation for every metric. It is exact for multilinear metrics and depends on how a formula is written otherwise. | See `wedges`. | Documented, including for the DBiCM: the path count is exact, `reciprocity` is a ratio. |
| B4 | `ANND` of a model | A ratio of expectations. In the undirected case the numerator also misses the variance of the degree. | Karate club, node 12: plug-in 2.8 too high. | Documented, formula unchanged |
| B5 | ΣW² example on the five weighted model pages | `X(Ŵ)` leaves out the variance of the weights, and `σₓ` is much too small for this metric. | CReM on rhesus: z = +1.67; sampled z = -0.38. | Fixed. The pages now use the exact mean and a sampled σ. |
| B6 | `Vn_motifs(...; method=:delta)` | The mean assumes the central moments of a normal distribution, as in Saracco et al. (2015). | Corporate club, n = 3: 225.3, exact 228.9. | Documented. `:exact` is the default. |
| B7 | `weighted_reciprocity(W)`, `motif_flux(W, k)` in `σₓ` | Both test whether a weight is zero, but expected weights are positive also where links are absent (except for nodes with zero strength). The docstrings of DCReM and CRWCM recommended this use. | `weighted_reciprocity(Ŵ)` = 1 with σ = 0; correct 0.60. σ = 0 for 12 of the 13 fluxes. | Documented; the advice is removed |
| B8 | parameter count in `AIC`, `AICc`, `BIC` | Counted redundant (gauge) parameters and parameters fixed by a zero constraint. | Chesapeake Bay, AICc of DBCM and RBCM: 825.6 and 882.1; without these parameters 816.7 and 794.8, which reverses the ranking. | `identifiable=true` added; it removes redundant parameters and those of zero constraints. The default is unchanged, with a warning if more than a quarter of the constraints is zero. |
| B9 | DCReM against CRWCM | The advice to compare their criteria directly leaves out the binary layers, which differ. | Rhesus, AIC: 624 and 664 for the weights only; 929 and 951 with the binary layers; 925 and 909 with identifiable parameters. | Documented, with an example |
| B10 | likelihood of CReM, DCReM, CRWCM | It is the generalised likelihood, averaged over the binary ensemble, and not the likelihood given the observed topology. | Rhesus, DCReM: -280.2 and -282.6. | Documented. The criteria are unchanged. |
| B11 | number of observations of CReM, DCReM, CRWCM | `AICc` and `BIC` count node pairs, but only links carry a weight. Neither count is right for sparse networks. | 30 nodes, 162 links: simulated penalty 77.5; with pairs 63.4, with links 93.7. | Documented, unchanged |

## C. Errors in the documentation

| Id | Where | Finding | Evidence | Status |
|:---|:---|:---|:---|:---|
| C1 | `exact.md`, `simulated.md`: empirical p-values | Counted the samples above the observed value instead of those that reach it, and corrected over linked pairs only. |  | Fixed, with a note on the number of samples |
| C2 | `simulated.md` | Stated that the analytical method uses the distribution of the metric and that sampling does not. It is the other way round. |  | Fixed |
| C3 | gauge freedom of DBCM and RBCM | Described as absent. Both have exactly one: α + c, β - c. | Smallest eigenvalue of the Hessian 2.5e-15, next 0.83. | Fixed. The entry for v0.8.1 in the changelog has the same error and is corrected in the entry for v0.9.0. |
| C4 | warnings of RBCM and CRWCM | Without reciprocated links, these models do *not* reduce to the DBCM and the DCReM. The DBCM corresponds to γ = α + β. | 16 nodes: 6.85 expected reciprocated dyads under the DBCM, 0 under the RBCM. | Fixed |
| C5 | model pages UBCM, DBCM, RBCM, BiCM | Described the models as degree-preserving rewiring (microcanonical), and contained errors in formulas. |  | Fixed |
| C6 | meaning of `ftol` | It bounds the relative constraint residual for most models, and the absolute one for UECM and DECM. | Identity between increment and relative residual verified to 1e-14. | Fixed |
| C7 | `performance.md`, `performance/NOTES.md` | Listed metrics as matrix-free that need `Ĝ`, and overstated the memory about ten times. | Two matrices for 10,000 nodes take 1.6 GB, not 16 GB. | Fixed |
| C8 | `performance/NOTES.md`, EXP-013 | Blamed the element accessor for allocations that came from a type-unstable loop in the benchmark. |  | Fixed |
| C9 | field docstrings of all models | Standard deviations were called variances, and the two index maps between nodes and classes were exchanged. |  | Fixed |
| C10 | UECM and DECM docstrings | Errors in the description of the initial guesses, of the domain of Newton, and of the residual as monotone. |  | Fixed |
| C11 | motif functions | The number of times each occurrence is counted was not documented, and comments gave wrong factors. | Factors for `M1` to `M13`: 2, 1, 1, 2, 1, 2, 1, 2, 3, 1, 2, 1, 6. | Fixed |
| C12 | degree docstrings | Claimed that the entries of a dyad are independent in all models. Not true for RBCM and CRWCM. | `reciprocity(Ĝ)` = 0.563 for the RBCM on rhesus; correct 0.757. | Fixed |
| C13 | `squares` | The terms were reversed. The function counts the induced 4-cycles, i.e. those without a diagonal; the docstring called the larger, non-induced count "induced". |  | Fixed |
| C14 | DBiCM page | Mixed-direction Vn motifs were explained with the wrong joint distribution, and reciprocity was said to be under-predicted in general. |  | Fixed |
| C15 | `_anderson_memory_ladder` | Its docstring was attached to another function. |  | Fixed |

## D. Solvers and input checks

| Id | Where | Finding | Evidence | Status |
|:---|:---|:---|:---|:---|
| D1 | default solver of CReM, DCReM, CRWCM | Iterates on log θ, so it cannot reach a solution with a negative θ. Only the sums θ_i + θ_j must be positive. | 14 of 20 heavy-tailed networks fail; BFGS solves all 14. | Fixed: if no solution with positive rates is found, the solver continues with a block coordinate ascent and Newton steps. It solves 895 of the 901 networks of `performance/robustness/rates.jl` (v0.8.1: 390) |
| D2 | DCReM with sources or sinks | The default solver fails if a node has no in- or outgoing links. The gradient-based methods can report success for a wrong solution, most often `:Newton`. | 30 of 30 networks of 12 nodes with one sink. | Fixed: the rate of a node without links in one direction is left out of the solve and set to `Inf`. A node with links but zero strength gives an `ArgumentError` |
| D3 | DECM, DBCM with explicit sequences | Accepted out- and in-sequences with different sums, which no network satisfies. | DECM, BFGS: "Success" with a residual of NaN. | Partly fixed: both models give a warning. The checks of the DECM on single nodes are not yet applied to the UECM. |
| D4 | conditions for a finite solution (UECM, DECM) | The list `k = 0`, `k = N-1`, `s = k` is incomplete: a group of nodes can attain the Erdős-Gallai bound. | d = [3,2,1,1,1], s = [9,6,2,4,3]. | Documented. The solver does not diagnose this case. |
| D5 | gradient-based solvers of UECM (and DECM) | Report success for a wrong solution if the weights are very large. | UECM, BFGS: correct up to weights of 1e5, wrong or NaN for all 10 networks at 1e7. Newton was correct. | Fixed: the result is compared with the constraints and, if necessary, the model is solved again with scaled strength parameters and from a better starting point. A large residual gives a warning or an error, in all models. |
| D6 | `:fixedpoint` of UECM and DECM | The number of iterations grows in proportion to the weights. | UECM on rhesus with weights × 1, 10, 30: 40, 497, 1627 iterations (default limit 1000). The DECM shows the same growth on random networks, but not on rhesus (1064, 12, 70; default limit 10,000). | Open. The documentation now states the limitation. |

## Found while making the corrections

- **`ForwardStop`** (MultipleTesting.jl) assumes that the hypotheses have a natural order. Pairs of nodes do not, and the
  method validates noise: 76 of 1,000 uniform p-values. `project` now gives a warning.
- **`BIC(::DBiCM)`** warned about a small sample size, which only makes sense for the AIC. The warning is removed.
- **A test fixture** for the projection only separated two significance levels because of the error in A1. Its levels
  are adapted.

## Found by a second review of the corrections

Four independent reviews compared the corrected code with naive implementations, recomputed the numbers in the
documentation, and undid the corrections one at a time to see whether a test fails.

| Where | Finding | Status |
|:---|:---|:---|
| `project` | If exactly one pair co-occurs, MultipleTesting.jl returns its p-value uncorrected for four methods, including the default. | Fixed |
| `project` with `Hommel` | With all pairs in the correction, the method of MultipleTesting.jl takes a time that grows with the square of the number of pairs: more than 10 s for 500 nodes. | Fixed with an equivalent method that uses the co-occurring pairs only |
| `triangles`, `wedges` | Counted self-loops, as the directed motifs did. | Fixed |
| `AIC`, `AICc`, `BIC` of UECM and DECM | `NaN` for a network with a zero constraint, because the likelihood contained `0 * Inf`. | Fixed |
| `identifiable=true` | Does not detect parameters that diverge for another reason than a zero constraint: a node linked to all others, or strengths equal to the degrees. DECM on rhesus: count 62, rank 61. | Documented: the count is an upper bound |
| `ftol` of UECM and DECM, `API.md` | Still described the tolerance of the CReM family as absolute. | Fixed |
| `identifiable=true` without links | Subtracted a redundant parameter that a model without links does not have (DBCM: count -1). | Fixed |
| `M1` to `M13`, `AICc` | The return type could not be inferred for some inputs. | Fixed |
| documentation | Six more errors, among them the evidence of A1 in this file, which could not be reproduced, and the advice to use `σₓ` for motifs under the RBCM in `motif_zscores`. | Fixed |
| tests | Six weaknesses. In particular, the test of the correction in A1 used graphs on which v0.8.1 gives the same result. | Fixed. Each of the 16 corrections concerned was undone again, and the tests now detect it. |
