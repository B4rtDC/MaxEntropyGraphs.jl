# Changelog

## v0.9.0

A review of the mathematics. **Several results change**, because the previous ones were wrong. The complete list of
findings, with evidence, is in `validation/math_audit.md`.

### Results that change

- **`project` for the `BiCM` and the `DBiCM` validates fewer links.** The correction for multiple testing now covers all
  pairs of nodes in the layer. It used to cover only the pairs that share a neighbour, which made it too lenient, above
  all for sparse networks: on a random graph without any structure (200 × 100 nodes, link probability 0.005), 214 of the
  219 pairs that share a neighbour were validated, and now none. If you published a validated projection, please compute
  it again.
- **Self-loops are ignored.** The models never described self-loops, but the constructors counted them in the degrees and
  the motif functions gave wrong counts. Constructors now remove them with a warning (your graph is not modified), and
  `motifs`, `M1` to `M13`, `motif_fluxes`, `reciprocity`, `triangles` and `wedges` ignore them. This affects four of the
  food webs in the package: `chesapeakebay`, `everglades`, `littlerock` and `stmarks`.
- **`ANND_in`** averages over the in-neighbours. It used to average over the out-neighbours.
- **`wedges(m::UBCM)`** returns the expected number of wedges. It used to return the observed number. Values for graphs are
  unchanged; the standard deviation from `σₓ` changes slightly.
- **`UBCM` with a directed graph** uses the number of distinct neighbours. A reciprocated link used to count twice.
- **`Vn_sigma` and `Vn_zscore` with `method=:delta`** include the nodes with a degree below `n`. The default,
  `method=:exact`, is unchanged.
- **`V_motifs(m::BiCM, layer=:⊥, precomputed=false)`** used the wrong layer. For `i == j`, `V_motifs(m, i, j)` and
  `V_PB_parameters` now return the values that belong to the degree of the node.
- **`AICc`** returns `Inf`, with a warning, if there are not more than `k + 1` observations. It used to return a negative
  correction.

### Changes that can require an adaptation of your code

- `UECM` and `CReM` throw an `ArgumentError` for a directed graph, unless you pass both `d` and `s`.
- A wrong type of input for a constructor always gives a `TypeError`.
- `solve_model!` throws an `ArgumentError` for a `CReM` or `DCReM` in which a node has links but no strength, or the other way
  around. If the weighted layer of the `CReM`, `DCReM` or `CRWCM` cannot be solved, it throws a `ConvergenceError` and explains the
  cause in a warning. It used to throw an exception of `NLsolve`. If the binary layer fails, the error is that of the binary model,
  and a warning says so.
- For the `CReM`, `DCReM` and `CRWCM`, the second output of `solve_model!` is a `NamedTuple` (`zero`, `iterations`, `residual`,
  `converged`) if the first attempt of the solver fails. This is always the case if the solution has negative rates. Its `zero` contains
  the rates, whereas the `zero` of the `NLsolve` result contains their logarithm. The other outputs are unchanged.

### Added

- **`metric_mean`, `metric_sigma` and `metric_zscore`**: the expected value, the standard deviation and the z-score of a metric without
  `N×N` matrices, for all ten models. They support the sum of the entries, degrees, strengths, reciprocated links and degrees, `reciprocity`, `ANND`,
  `ANND_in`, `ANND_out`, `wedges`, `triangles`, `squares`, `M1` to `M13` and `motifs`. Nodes with the same constraints are treated together, so
  large networks are possible: for a UBCM with 100,000 nodes, the exact standard deviation of the number of triangles takes 5 ms
  and 18 KB.
  - `method=:delta` (default) gives the result of `σₓ`. The `RBCM` and the `CRWCM` are an exception for metrics with reciprocated links:
    `σₓ` can be several times too small or too large there, and `metric_sigma` uses the states of the dyads instead.
  - `method=:exact` gives the exact standard deviation of wedges, triangles, motifs and reciprocated links.
  - With `gradient=(i, j) -> …` you supply the derivatives of any other metric.
- **`taylor_error`** estimates the error of `X(m.Ĝ)` and `σₓ(m, X)`, which come from a Taylor series that is cut off after the first order. It
  returns the bias of the expected value and the corrected standard deviation, both with a standard error, for any differentiable metric and
  all ten models. If the metric is almost linear, this takes far fewer networks than an ordinary sample.
- `reciprocated_links`: the number of links that are reciprocated.
- `AIC`, `AICc` and `BIC` accept `identifiable=true`, which leaves out redundant parameters and parameters that are fixed by
  a constraint equal to zero. The default is unchanged. The criteria give a warning if more than a quarter of the
  constraints is zero, because the choice can then change the ranking of models.
- `DBCM` and `DECM` give a warning if the out- and in-sequences have different sums.

### Fixed

- **`CReM`, `DCReM` and `CRWCM`: the default solver often failed on networks with heterogeneous weights**, on most of them for the
  `CReM` and on 10 to 20 % for the `DCReM` and the `CRWCM`. It could only find positive rates, but a node whose strength is large
  compared to that of its neighbours has a negative one. The solver now continues with a block coordinate ascent and Newton steps in
  that case. It solves 895 of 901 difficult networks (v0.8.1: 390, `:BFGS`: 516). Networks that were already solved give exactly the same result.
- **`DCReM` accepts nodes without outgoing or incoming links.** The default solver used to fail. The gradient-based methods sometimes
  failed, sometimes found the solution and sometimes reported success for a wrong one, most often `:Newton`. If you used them for such a network, please
  compute the result again. The rate of a direction without links is `Inf` (it used to be an arbitrary number).
- `constraint_residual` and the analytical gradients of the `CReM` and the `DCReM` lost precision, or returned `NaN`, for solutions with a rate (or a
  sum of the two rates of a node) close to zero and for nodes with an extreme fitness.
- **`UECM` and `DECM`: a gradient-based method could report success for a wrong solution if the weights are very large** (from about 10⁶). The
  parameters of the strengths are then so small that a step of the optimiser leaves the domain of the model, after which it stops. `solve_model!` now compares the solution with the constraints. If the largest relative
  residual is above 0.001, it solves the model again with the strength parameters in units of one over the mean weight and from a better starting point. This works for weights up to about
  10¹¹, or 10⁹ if the weights differ by many orders of magnitude. If the residual remains above 0.001 there is a warning, and above 0.1 a `ConvergenceError`. If you fitted a `UECM` or `DECM` to such weights
  before, please check it with `constraint_residual`. The second attempt also helps if the first one fails, for example for networks with isolated nodes: of 125 test
  networks for the `DECM` 41 could not be solved, now 1, and of 124 for the `UECM` 31, now 3.
- `constraint_residual` returned `NaN` for some good solutions of the `UECM`, mostly for networks in which all weights are 1.
- **The default method of the binary models (`UBCM`, `DBCM`, `RBCM`, `BiCM`, `DBiCM`) solves more networks.** It failed for some networks with a node that is linked to
  all others (small wheel and star graphs), for most very dense networks (48 random graphs with link probability 0.95: 5 solved, now all 48), and for `RBCM` networks in which all nodes have the
  same three degrees with both one-way and reciprocated links. If the accelerated iteration does not converge, the solver now continues with a shorter memory
  and finally with half steps, which never decrease the likelihood. Networks that were already solved give exactly the same result.
- If `:fixedpoint` still does not converge for one of these five models, a warning describes the cause where it can be identified. This mainly happens for nested networks, in
  which many links are certain and the parameters are infinite.
- **All gradient-based methods compare their solution with the constraints.** They could report success for a wrong solution or for `NaN`, for example for nested
  networks and for the `CReM`, `DCReM` and `CRWCM` with very small weights (about 10⁻⁸). A largest relative residual above 0.001 now gives a warning, and above 0.1 a `ConvergenceError`. If you set
  a tolerance of the optimiser yourself (`abstol`, `reltol` or `g_tol`), a finite residual only gives the warning. A solution with parameters that are so large that
  the probability of a link overflows is always rejected: for nested networks, the expected matrix contained `NaN` for links that are certain, and samples did not contain these links.
- Networks with a tree-like structure could fail to solve, because the automatic derivative of `softplus` was wrong at 0.
- `project` returns a graph without edges if no two nodes share a neighbour. It used to throw an error.
- `AIC`, `AICc` and `BIC` of the `UECM` and the `DECM` returned `NaN` for a network with a constraint equal to zero.
- `σₓ` threw a `DomainError` for some metrics of the `RBCM` and the `CRWCM` that do not vary at all, such as the difference between the out- and the
  in-degree of a node that only has reciprocated links. With `gradient_method=:Zygote`, it failed for metrics without a gradient, and a metric that
  works in place changed the expected matrix of the model.
- `ensemble_zscores`, `motif_zscores` and `flux_zscores` no longer keep the complete sample in memory. The results are the same for the same seed.
- `rand(m::DBiCM)` no longer builds the dense probability matrices. The samples are the same for the same seed.
- A `UECM` or `DECM` that is built from the degrees and the strengths instead of a graph could not be solved with the default settings, because the
  starting point used the number of links of the graph. The number now follows from the degrees, in all models.
- `initial_guess(m, method=:chung_lu)` returns the Chung-Lu values for the `UBCM`, `DBCM` and `RBCM`, and no longer needs a
  graph.

### Documentation

- **A syllabus for Master and PhD students** (PDF, on the page "Syllabus" of the documentation): the theory of all models, how they are solved,
  the expected value and variance of metrics, significance and model comparison, with worked examples, exercises and solutions. All numbers
  in the text are computed with the package. The source is in `docs/syllabus`.
- The analytical page explains when the expected value of a metric is exact, and when `σₓ` is a lower bound or unreliable.
  For motifs under the `RBCM`, use `metric_sigma` or sampling.
- The analytical page explains that a z-score changes because the parameters are fitted to the same network, and how to correct for it
  with a parametric bootstrap.
- The food-web example reported a highly significant number of reciprocated triangles that came from a single self-loop.
- The z-scores of the sum of the squared weights had the wrong sign on all five pages of the weighted models.
- To compare the `DCReM` with the `CRWCM`, add the criterion of the binary layer.
- The expected `ANND` of a node with many links has an error as well, because its numerator contains a hidden square. The page gives its size.
- New warnings: the layers of a bipartite network that is not connected, and the names that Graphs.jl also exports (`triangles`, `indegree`,
  `outdegree`).
- The entry for v0.8.1 states that the `UBCM`, `DBCM` and `RBCM` have no gauge freedom. That is true for the `UBCM` only. The
  `DBCM` and the `RBCM` have one redundant parameter. The fix described there is not affected.

## v0.8.1

A patch release: solver robustness on the default path, and the harness that measures it.
No result changes on inputs that already solved, and no API changes.

### Fixed

- **`UBCM`, `DBCM` and `RBCM`: the default `:fixedpoint` solve threw on roughly one dense graph in
  five.** Measured over 147 well-posed random undirected graphs from the shipped defaults
  (`method = :fixedpoint`, `initial = :degrees`), `solve_model!` failed on **34** of them — 30
  `NLsolve.IsFiniteException` and 4 `LinearAlgebra.SingularException`, raised out of a dependency
  rather than wrapped as a `ConvergenceError`, and never once a failure to converge in time. The
  rate tracks density rather than size: 0 of 120 at `p = 0.10`, 13 at `p = 0.20`, 51 at `p = 0.35`
  and 63 at `p = 0.55`. Sparse networks, and both shipped demo networks, were unaffected, which is
  why this survived ordinary use.

  The cause is the Anderson accelerator's internal least-squares, and it is the same failure the
  `BiCM` was given a memory ladder for in v0.8.0 — but the `BiCM`'s exact gauge degeneracy turns
  out to be *sufficient, not necessary*. These three models have no gauge freedom at all and still
  break it. All 34 failures are cured by keeping less history (33 at `m = 2`, one at plain Picard),
  so `_gauge_fixedpoint_ladder` is generalised and renamed **`_anderson_memory_ladder`**, now also
  catching `SingularException`, and `UBCM`, `DBCM` and `RBCM` route through it. The `UBCM` keeps
  its damped `m = 5, beta = 0.5` retry as a final rung, since that answers a different problem
  (`exp` overflow at 250k nodes).

  After the change every cell of the sweep is 100 %: UBCM 147/147 from *every* initial guess
  (`:chung_lu` was 138/147), DBCM 148/148 (`:chung_lu` was 114/148), RBCM 150/150. The density
  sweep goes to 120/120/120/119, and the single remaining case is a clean `ConvergenceError`
  rather than a thrown dependency exception.

- **`RBCM`: fully reciprocal networks now solve with the default method.** On a degenerate input
  such as `taro_exchange()` (k→ = k← = 0 everywhere, so only the γ channel is identified) the
  accelerator still overshoots on its first attempt, but the ladder retries and converges in 13
  iterations to a `6·10⁻⁸` residual. The docstring no longer tells users to reach for `:BFGS`, and
  the test that asserted `solve_model!` *throws* there now asserts that it fits.

- The harness never benchmarked the `UECM` or `DECM` fixed point (`include_fixed_point` defaulted
  to `false` for both, and each driver overrode it to `false` per graph). That was correct before
  v0.8.0, when the method converged on none of 150 networks, but it meant the v0.8.0 benchmark
  refresh measured nothing of the change. The `UECM` fixed point is now benchmarked and is the
  fastest solver on the two larger problems (0.50 ms against 1.46 ms for BFGS at medium, 0.43 ms
  against 1.45 ms at large). The `DECM`'s is still excluded, but the reason is now written down:
  its fixture carries a runaway `s = k` constraint and it needs more than the harness's matched
  1000-iteration budget.

### Added

- **`performance/robustness/`** — the harness behind the convergence tables. The measurements in
  `validation/*.md` and in the v0.8.0 changelog came from one-off scripts that were never
  committed, so they could be read but not reproduced. It sweeps model × method × initial guess,
  which `performance/` does not (it pins `initial = :degrees` everywhere), and reproduces both
  published anchors exactly: the BiCM ladder (`plain 158/183` … `ladder 183/183` at 4551
  iterations) and the UECM/DECM cold start (98/100 and 71/71).

- **`performance/campaign.sh`** — one detachable driver for a full benchmark campaign
  (`./campaign.sh --detach`), with a preflight that resolves both environments from no manifest,
  per-stage checkpointing, and a status file readable from another machine.

- The `DBiCM` is benchmarked, against two NEMtropy `BipartiteGraph` solves — the decomposition the
  model is built on. Their expected sequences agree to `4.6·10⁻⁸` and `1.5·10⁻⁸`, which is an
  external check of the channel-separation result.

### Fixed (tooling)

- `performance/Project.toml` pinned `MaxEntropyGraphs = "0.7"`, so a fresh clone died on the first
  command of the benchmark instructions. Third recurrence of the same class of blocker.
- `benchmarks.sh` called `uv venv` unconditionally; current `uv` refuses an existing `.venv` and
  the script runs under `set -euo pipefail`, so every re-run died immediately.
- `BiCM_plots.jl` matched its input files with a bare `occursin("BiCM", …)`, which also matches
  `DBiCM_*.json`; the paper's BiCM figure would have been plotted from directed-bipartite data.

## v0.8.0

Adds the `DBiCM`, a directed bipartite configuration model, and with it the last missing directed
counterpart in the model table. Alongside it, solver correctness and robustness across the `BiCM`,
`DBCM`, `UECM` and `DECM`, and Julia 1.13.

**This release supersedes v0.7.1, which was never tagged**: its changes (the `NLsolve` 5 / `Optim` 2
compatibility work) ship here. The version is `0.8.0` rather than `0.7.2` because of the breaking `BiCM`
constructor change below.

### Fixed

- **`BiCM(::SimpleDiGraph)` silently produced the wrong layers *and* the wrong degrees.** The constructor
  warns that "the directional information will be lost" and then called `Graphs.is_bipartite` and
  `Graphs.bipartite_map` on the directed graph. That map BFSes over `outneighbors` only, so it explores
  just the out-reachable set of its seed and leaves every other vertex at the default colour: on
  `2→1, 2→3, 4→1` it returns `[1,1,1,1]` — one layer — while `is_bipartite` still reports `true`, because
  an empty traversal encounters no conflict. Separately, `Graphs.degree` on a digraph is in-degree plus
  out-degree, so a reciprocated pair was counted as two undirected edges rather than one, which also broke
  link conservation between the layers. Membership, the degree sequences and the isolated-vertex guard are
  now all read off the undirected skeleton. The failure was data-dependent — when every ⊥ vertex has
  out-edges the traversal happens to reach everything — so it survived casual use and would have
  mis-partitioned any network whose ⊥ layer contains pure receivers.
- **`Base.length(m::BiCM)` threw on every call.** It read `m.d⊥_ᵣ` and `m.d⊤_ᵣ`; the fields are `d⊥ᵣ` and
  `d⊤ᵣ`. The method is listed on the public API page, and its docstring said "UBCM".
- **`rand(m::BiCM; precomputed=true)` returned a directed graph**, and `rand(m, n; precomputed=true)`
  therefore threw, because the batch method preallocates a `Vector{SimpleGraph{Int}}`. Only the
  precomputed path was affected; the default path was already correct.

- **`UECM`/`DECM`: `:fixedpoint` could not be started from a cold guess at all — 0 of 150 each.** The
  method shipped with the warning *"very unstable … should not be used"*; measured over 150 random
  weighted networks and 150 random weighted digraphs from the package's own default `:strengths` guess, it
  converged on **none** of them. The reason is exact, not empirical, and it is an asymmetry between the two
  blocks of the Picard recipe. With `g = xᵢxⱼ`, `t = yᵢyⱼ` and `D(t) = (1-t)(1-t+gt)`:

  the degree step divides by a factor `A` with `∂A/∂xᵢ = -c²/(d₀+cxᵢ)² < 0`, so it **undershoots** — it
  always lands in `(xᵢ, xᵢ*)` — and `x` has no upper constraint, so it is safe. The strength step divides
  by `B ∝ Σⱼ wⱼ gⱼyⱼ/D(yᵢyⱼ)`, and `D'(0) = g - 2 < 0` throughout the sparse regime, so `B` *increases* in
  its own `yᵢ` and the step **overshoots** — without bound, since `B → xᵢΣⱼ wⱼxⱼyⱼ` as `yᵢ → 0`, giving
  `yᵢ ← O(1/(x²y))`. But the model is only defined for `t < 1`. Measured on the symmetrised rhesus
  network: the strength step overshoots its own root by **208×–1383×** on *every* class and every class
  lands outside its own feasibility ceiling, i.e. the map is out of the domain after **one** iteration.
  There was never any slack to absorb it — the optimum there sits at `max yᵢyⱼ = 0.974`.

  `:fixedpoint` is now **block coordinate ascent** (`UECM_reduced_coordinate_iter!` /
  `DECM_reduced_coordinate_iter!`), which solves each block *exactly* instead of freezing a factor. Both
  constraint functions are monotone in their own parameter, so this is unconditionally well posed:
  `⟨kᵢ⟩(xᵢ)` rises from `0` to `Σⱼ wⱼ` (a root exists unless the degree is saturated), and `⟨sᵢ⟩(yᵢ)` rises
  from `0` to `∞` on `(0, ȳᵢ)` — because `d/dt[gt/D] = g(1-(1-g)t²)/D² > 0` — so the strength root
  **always** exists, is unique, and is **feasible by construction**. A safeguarded 2×2 Newton step per node
  follows the runaway ridges that alternating 1-D moves only crawl along.

  | | `:fixedpoint` before | `:fixedpoint` now | `:BFGS` |
  |---|---|---|---|
  | UECM, well-posed (100) | **0** | **98** | 86 |
  | UECM, runaway constraint (50) | **0** | 8 | 38 |
  | DECM, well-posed (71) | **0** | **71** | 71 |
  | DECM, runaway constraint (79) | **0** | 22 | 78 |

  On a well-posed network it is now the *most accurate* path as well as much the cheapest: median residual
  `3·10⁻⁹` (UECM) and `1.5·10⁻⁹` (DECM) against `2.5·10⁻⁷` and `3.1·10⁻⁸` for `:BFGS`, and on a 250-vertex
  weighted network `9·10⁻⁹` in `0.28 s` against `1.4·10⁻⁵` in `57 s` (a 150-vertex weighted digraph:
  `9.9·10⁻⁹` in `0.19 s` against `1.7·10⁻⁶` in `593 s`). When a **runaway** constraint is
  present (`k = 0`, `k = N-1`, `s = k`) the optimum is at an infinite parameter and it usually cannot
  settle at `ftol`; it then fails loudly, with a diagnosis naming the offending constraint, reporting the
  best residual it reached, and pointing at `:BFGS`. Full derivation in
  `validation/uecm_decm_fixedpoint.md`, backed by `validation/symbolic/uecm_decm_fixedpoint.jl`.

  Two designs were tried and rejected, both recorded in the note: accepting the Newton step **per node on
  its own residual** with no sweep-level safeguard makes the iteration **cycle** (a global residual
  bouncing around `4·10⁻¹` forever), and a fixed-point-*increment* stopping test **hides** that, because a
  cycle occasionally passes near a repeat and reports success at an arbitrary residual. Line-searching each
  node on its own concave block likelihood instead is provably monotone but measurably worse on the
  runaway sets (2/50 and 11/79). The shipped form keeps the residual merit and safeguards the *pass* on the
  global residual.

- **`UECM`: `L_UECM_reduced` returned `NaN` on part of its own domain.** The same-class term was evaluated
  for every class and then multiplied by `Fᵢ(Fᵢ-1)/2`. For a **singleton** class that weight is zero — but
  the out-of-domain branch returns `NaN`, and `0 * NaN = NaN`, so the whole likelihood went non-finite
  whenever a singleton class had `βᵢ ≤ 0`, however comfortably every *real* pair satisfied `βᵢ + βⱼ > 0`.
  The term is now skipped when `Fᵢ = 1`. (`L_DECM_reduced` already guarded this with
  `iszero(w) && continue`; only the UECM's separately written diagonal term was missing it.)

- **`UECM`: the first-order box excluded genuine optima and reported `Success` from the wall.** The UECM is
  defined by the *pairwise* condition `βᵢ + βⱼ > 0`; only a class of multiplicity `Fᵢ ≥ 2` has a same-class
  pair and therefore needs `βᵢ > 0` itself. `_UECM_β_FLOOR` was applied to the whole `β` block (a
  consequence of the `NaN` above: the optimiser could not see past it). On **5 of 128** random weighted
  networks the ML optimum has a `βᵢ < 0` on a singleton class, and there `:BFGS` stopped against the floor
  and reported `Success` with a degree/strength residual between **0.17 and 2.31** — a silently wrong fit,
  the same failure mode as the dead-channel bug below. Evaluated with the corrected likelihood the true
  optimum is strictly better every time (`ΔL` from `+3·10⁻⁴` to `+0.20`). The floor now applies only to
  classes with `Fᵢ ≥ 2`; singleton classes are held in the domain by the objective, as the `DECM` does.

- **`BiCM`: the `:fixedpoint` default aborted on ~1 bipartite graph in 7.** Measured: **25 of 183** random
  bipartite graphs with no isolated vertices and no dead channels. The cause is the gauge freedom of §1.1
  of `validation/bicm_uecm_solver_geometry.md`, arriving through the solver rather than the likelihood.

  The fixed-point map is **gauge-equivariant**: under `α → α + c`, `β → β - c` every product `xᵢ·yⱼ` is
  unchanged and the inner sum is multiplied by exactly `e^c`, which the outer `-log` turns back into `+c`,
  so `G(θ + c·g) = G(θ) + c·g` (measured to `4e-16`). Hence `g` is an eigenvector of the Jacobian with
  eigenvalue **exactly 1**, the residual `G(θ) - θ` is completely **blind** to the gauge component, and the
  residual Jacobian is **singular along `g` by construction** (measured `rank 8` of `9`).

  Anderson acceleration solves a least-squares built from residual *differences*, every one of which
  therefore lies in `gᗮ`. The system is rank-deficient by design and its internal solve emits `NaN`
  (`IsFiniteException`). The signature: failures rise monotonically with the accelerator's memory —
  **0** at `m=0`, 2 at `m=2`, 25 at the default, 75 at `m=20` — and *every* failure is that `NaN`, never a
  failure to converge in time.

  `solve_model!` now walks a ladder: the default accelerator, then `m=2`, then `m=0` (plain Picard, which
  has no least-squares and cannot hit this). Result **183/183**, at 4 551 total iterations against 10 413
  for always-Picard and 158/183 for the accelerated path alone.

  Two approaches were tried and rejected, both recorded in the note: **damping** (`beta=0.5`, which is what
  the `UBCM` does for its own, different, overflow problem) is *worse than doing nothing* here — 148/183;
  and **projecting the gauge out** of the iterate, the obvious move given the diagnosis, is worse still at
  127/183.

- **`BiCM`: the saturation ceiling counted layer size instead of live vertices.** A vertex adjacent to
  every *available* counterpart forces `p_ij = 1`, so its fitness diverges — but a dead vertex can never be
  connected to and does not raise the ceiling. Comparing `max(d⊥)` against `length(d⊤)` let such inputs
  through, and they then ran to the iteration cap rather than being refused (3 of 393 realisable random
  degree pairs, each one a vertex adjacent to every live counterpart). The ceiling now counts live
  vertices; graph-built models have no dead channels, so for them the check is unchanged. Final state:
  **373/373** realisable degree sequences with dead channels, zero failures of either kind.

- **Dead channels were read off the initial guess instead of the data, so `initial = :uniform` or
  `:random` returned a silently wrong fit.** A class with zero degree (or zero strength) is a *dead
  channel*: its parameter belongs at `Inf`, so `x = e^{-θ} = 0` and the channel can never carry a link.
  `solve_model!` collects those indices in `ind_inf`, neutralises them for the solve and restores `Inf`
  afterwards — but it collected them as `findall(isinf, θ₀)`. Only the `:degrees`/`:strengths` family
  puts an `Inf` there (via `-log(0)`), so for every other initial guess `ind_inf` came back **empty**,
  each dead channel kept a finite parameter, and the corresponding rows of `Ĝ` picked up spurious edges
  — with the solver reporting `Success`. Measured on a planted bipartite graph with one zero-degree
  class: degree residual **9.85**, on all three optimisation methods.

  `ind_inf` is now derived from the degree/strength sequences in the `BiCM`, `DBCM`, `UECM` and `DECM`
  (the `RBCM` already did this, which is what made the discrepancy visible). On the
  `:degrees`/`:strengths` guesses the set is *identical* to before — `-log(x) = Inf ⟺ x = 0` — so the
  default path is unchanged; the other guesses are simply no longer wrong.

- **`BiCM` and `UECM`: `:Newton` aborted the Julia process when `Symbolics` was loaded**, the same crash
  fixed for the `DECM` in #14: `OptimizationBase` wraps the `:AutoZygote` default as
  `SecondOrder(AutoZygote, AutoForwardDiff)` for second-order methods, and that nested HVP path dies with
  `signal 4: illegal instruction` inside `DifferentiationInterface`'s `hvp!`. Both now build the `Newton`
  Hessian with `ForwardDiff` directly. An explicitly requested non-Zygote backend is honoured as given.

- **`DECM`: `:Newton` aborted the whole Julia process when `Symbolics` was loaded.** `:Newton` needs second
  derivatives; handed a first-order ADtype, `OptimizationBase` wraps it as `SecondOrder(inner,
  AutoForwardDiff)` (it warns that it is doing so), and with our `:AutoZygote` default as the inner backend
  that nested HVP path dies with `signal 4: illegal instruction` inside `DifferentiationInterface`'s `hvp!`
  once `Symbolics` is in the same session. `:Newton` now computes its Hessian with `ForwardDiff` directly —
  no nesting, and what the upstream warning recommends anyway. It is also markedly more accurate: the
  degree residual on the rhesus macaques network drops from `~4e-9` to `3.6e-15`. An explicitly requested
  non-Zygote backend is still honoured as given.

  ⚠️ **The same crash affects `BiCM` and `UECM` with `method = :Newton`** and is *not* fixed here — their
  solvers are untouched by this release. `AD_method = :AutoForwardDiff` (or `:AutoReverseDiff`) is a working
  workaround for both. The crash is state-sensitive: it reproduces in `validation/` but not in the package's
  own test sandbox, on byte-identical dependency versions.

- **`DECM`: `:Newton` returned garbage from a far initial guess.** `L_DECM_reduced` is **exactly** invariant
  under `(α_out, α_in) → (α_out + c, α_in - c)` and `(β_out, β_in) → (β_out + c, β_in - c)`: the pair terms
  depend only on the sums `α_out,ᵢ + α_in,ⱼ` and `β_out,ᵢ + β_in,ⱼ`, and the linear part shifts by
  `-c·(Σ F·k_out - Σ F·k_in)` resp. `-c·(Σ F·s_out - Σ F·s_in)`, both identically zero (one counts the edges
  twice over, the other the total weight twice over). The Hessian is therefore singular — `‖H·g‖ ≈ 2e-19`
  for both gauge vectors. `:Newton` factorises that Hessian, so the degeneracy handed it a meaningless step:
  from a `:uniform` start it returned `-L ≈ 1.0e4` against a true optimum of `384.49`, on **every** network
  tested (8/8). Perturbing the start does not help — the degeneracy is structural, not an artifact of a
  symmetric starting point. `solve_model!` now adds a gauge-fixing term on the `:Newton` path, pinning the
  representative with `Σα_out = Σα_in`, `Σβ_out = Σβ_in`. Because the likelihood is *flat* along those
  directions this changes **no gauge-invariant quantity** — `Ĝ`, `Ŵ` and every metric are untouched.

  It is applied to `:Newton` **only**. `BFGS`/`LBFGS` keep a positive definite *approximation*, never invert
  the true Hessian, and (since `∇L` is exactly orthogonal to the gauge) never travel along it, so for them
  the extra curvature is pure trajectory perturbation that helps or hurts at random — measured, `λ = 1e-2`
  broke a `BFGS` case that both `λ = 0` and `λ = 1` solve, and `λ = 1` broke a different one.

- **`DECM`: `:LBFGS` reported failure on a converged fit.** It was not diverging but slow: at the old
  `maxiters = 1000` it was already within `7e-4` of the optimum yet reported `MaxIters`, which
  `solve_model!` turns into a hard `ConvergenceError`. The `DECM` default `maxiters` is now `10_000`; it is
  only a cap, so it costs the faster methods nothing. `:LBFGS` remains not recommended for this model.

### Added

- **Directed projection tooling for the `DBiCM`.** An undirected bipartite pair has one way of sharing
  a neighbour; a directed pair has three, because either link may point either way: `:out` (`i → α ← j`),
  `:in` (`i ← α → j`) and `:path` (`i → α → j`). The first two are symmetric, the third is not.

  All three are **exactly** Poisson-binomial under the model — every factor is a product of two distinct
  Bernoulli entries, and the entries are independent within a dyad and across the shared node — so the
  existing significance pipeline applies with only the vector of per-node probabilities swapped. That
  includes the diagonal of the `:path` kernel, which counts a node's reciprocally linked partners and is
  exposed as `reciprocated_degree(m::DBiCM, i)`. Verified against 60 000 samples in
  `validation/numeric/dbicm_projection.jl`, comparing the **full pmf** rather than only the first two
  moments (largest deviation `4.3e-3`), and against an explicit triple loop for every observed count.

  `V_motifs`, `V_PB_parameters` and `project` gain `DBiCM` methods taking a `kind`, plus matrix and
  graph forms and a `biadjacency_matrices` accessor returning the two channels. `project` returns a
  `SimpleGraph` for the symmetric kinds and a `SimpleDiGraph` for `:path`.

  Two asymmetries are worth knowing and are documented at every relevant call site: the **totals count
  different index sets** (unordered pairs for `:out`/`:in`, ordered for `:path`), and a `:path`
  projection tests roughly **twice as many hypotheses**, so any multiple-testing correction is
  correspondingly more conservative on the same data.

  The higher-order `Vn` family is single-channel, so it takes `kind ∈ (:out, :in)` and delegates to the
  matching channel; `:path` is refused with a pointer. A mixed-direction higher-order motif would need
  the joint law of a shared node's in- and out-degree — a two-dimensional Poisson-multinomial over the
  four dyad states, rather than the one-dimensional convolution used here — and is out of scope.

- **`DBiCM` — a directed bipartite configuration model**, constraining all four degree sequences: the
  out- and in-degrees of both layers. It fills the one gap in the model table — every other model had a
  directed counterpart, so a directed bipartite network could previously only be fitted by discarding
  the directions.

  A directed bipartite graph has two disjoint link channels, `⊥ → ⊤` and `⊤ → ⊥`. Collected per entry
  the Hamiltonian reads `Σ (αᵢ + δ_α) B⁺ + Σ (βᵢ + γ_α) B⁻`, so **no term couples the two channels**:
  the model is exactly two `BiCM`s, one on `(d⊥_out, d⊤_in)` and one on `(d⊥_in, d⊤_out)`, and it
  introduces no new likelihood — `L_DBiCM_reduced` is `L_BiCM_reduced` evaluated on two disjoint blocks
  of θ and summed. Three consequences, all verified rather than assumed:

  - **Four independent class reductions.** The `DBCM` needs joint `(out, in)` classes only because its
    sums carry the self-exclusion `i ≠ j`. Bipartite sums range over disjoint vertex sets, the
    cross-channel second derivatives vanish identically (measured `< 1e-10`), and the joint pair never
    enters the likelihood. On the test fixture this is 23 parameter classes where a `DBCM`-style
    reduction would give 50.
  - **The two channels are solved separately.** This is the exact decomposition, not a compromise: it
    keeps each solve at a single gauge direction — the regime the `BiCM` fixed-point accelerator is
    measured on — where a joint four-block solve would make Anderson's least-squares rank-deficient by
    two, which is untested. The Hessian's null dimension is exactly 2 (measured eigenvalues `2.7e-16`,
    `2.0e-15`, then `0.99`) and the condition number off the gauge is `12.8`, inside the `BiCM`'s
    measured 9–23, so `:Newton` needs no gauge-fixing here either.
  - **A channel carrying no links is not iterated.** A purely one-directional bipartite network is an
    ordinary input, not an edge case; its reverse channel's optimum is `θ ≡ Inf`, `p ≡ 0` exactly, and
    running the fixed-point map on it would evaluate `-log(0/0)`.

  All of `:fixedpoint`, `:BFGS`, `:LBFGS` and `:Newton` reach a constraint residual below `1e-7` from
  every initial guess and reproduce all four constrained sequences.

  `reciprocity(m::DBiCM)` is exact, since `⟨B⁺B⁻⟩ = p⁺p⁻`. Note that the model does **not** constrain
  reciprocity — it is the bipartite analogue of the `DBCM`, not of the `RBCM` — so it will generally
  under-predict the reciprocated ⊥–⊤ dyads, and that gap is informative.

  Two selectors appear in the API and mean different things: `channel` is **absolute** (`:to_top` is
  `⊥ → ⊤`, `:to_bottom` is `⊤ → ⊥`), while `layer` is relative to the projected side. `:out`/`:in` are
  deliberately refused as a `channel`, with a pointer, because they are the projection API's vocabulary
  and would select the opposite matrix under `layer = :top`.

  The directed projection tooling built on this model is described in its own entry above.

- **`BiCM` now rejects degree sequences that no bipartite graph can realise.** `Σd⊥` and `Σd⊤` both count
  the edges of the same graph, so a pair that disagrees has no maximum-likelihood point at all: the ⊥
  block of the gradient wants `Σᵢ⟨kᵢ⟩ = Σd⊥` while the ⊤ block wants that same sum to equal `Σd⊤`. Such
  input previously ran to the iteration cap and then threw a bare `ConvergenceError` that said nothing
  about why. It is now a `DomainError` quoting both sums. This can only fire for models built from
  explicit sequences — graph-built models satisfy it automatically.

  The package's own `BiCM` docstring carried such a pair (`Σd⊥ = 18` against `Σd⊤ = 35`); its examples
  now use realisable sequences.

- **`validation/symbolic/bicm_uecm_geometry.jl`** (42 checks) and
  **`validation/bicm_uecm_solver_geometry.md`** — the companion analysis for the `BiCM` and `UECM`. The
  contrast between them is the useful part:

  | | gauge modes | runaways possible | κ off the gauge | `:Newton` |
  |---|---|---|---|---|
  | `BiCM` | **1** | **none** | **9 – 23** | fine everywhere |
  | `UECM` | **0** | `k = n-1`, `s = k` | 249 – 7 250 | fine from `:strengths` |
  | `DECM` | 2 | `k = N-1`, `s = k` | `10¹⁵` – `10¹⁷` | needs gauge-fixing |

  The `BiCM` has an exact gauge `(α, β) → (α + c, β - c)` (from `Σ f⊥·k⊥ = Σ f⊤·k⊤ = E`) and *nothing
  else* degenerate — a saturated degree is rejected at construction and there is no strength constraint —
  so a rank-1 deficiency in an otherwise well-conditioned Hessian costs `Newton` nothing, and **no
  gauge-fixing was added**. The lesson for the `DECM` is that it is not the singularity that breaks
  Newton but the singularity *plus* a `10¹⁵` condition number.

  The `UECM` has **no gauge at all** (its pair terms couple `αᵢ + αⱼ` within one block, so a shift adds
  `2c`) but does share the runaways: a saturated degree fits at `α ≈ -40.5`, and when *every* weight is
  `1` then `s = k` for every node, the whole `β` block runs away (`min β = 184`, far enough to overflow
  the Hessian) and the model degenerates to a `UBCM` — the strength sequence carries no information
  beyond the degree sequence.

- **`validation/symbolic/decm_gauge.jl`** (49 checks) — proves the gauge invariance and records the
  *degeneracy taxonomy* of the DECM Hessian. Beyond the two gauge modes it gains one near-null direction per
  constraint pinned at the edge of its feasible range, because the conjugate parameter runs away:

  | mechanism | condition | limit | handled |
  |---|---|---|---|
  | dead channel | `k = 0` | `α → +∞` | yes, `ind_inf` |
  | saturated degree | `k = N-1` | `α → -∞` (fitted `≈ -30…-55`) | no — runs away |
  | minimum strength | `s = k` | `β → +∞` (fitted `≈ +31`) | no — runs away |

  These runaways, not the gauge, are what make the DECM ill-conditioned (condition numbers `1e15`-`1e17` on
  affected networks versus `~1e3` on clean ones) and why first-order methods need many iterations there.
  They are a property of the **data** — such a constraint sits at the boundary of what any ensemble can
  realise, so its fitness is not identifiable — and not a defect: those fits still reproduce the constraints
  to `~1e-9`. The `rhesus_macaques` network shipped with the package has one `s = k` node.

  Recorded explicitly: the `UECM`'s box constraint (v0.7.1) must **not** be transplanted here. The DECM
  domain `β_out,ᵢ + β_in,ⱼ > 0` exempts the diagonal of singleton classes, and on a hub network the true
  optimum sits at `β_out,ᵢ + β_in,ᵢ = -0.204` — outside *every* box gauge — while all constrained `i≠j`
  pairs stay strictly feasible. A box would cut off the optimum.

- `DECM` solver-parity tests covering every recommended method × initial-guess combination, plus the gauge
  identities, so neither failure mode can regress silently.

### Changed

- **`validation/numeric/bicm_variance.jl` had been erroring out instead of reporting.** It carries its
  own copy of the `_planted_bipartite` fixture, and that copy never received the leftover-attachment
  repair its twin in `test/ensemble_validation.jl` did — so once the `BiCM` gained its isolated-vertex
  guard the script was refused its own input and stopped before finishing. The `73/88` verdict recorded
  in `validation/README.md` predates that. The fixture is repaired and the suite now completes at
  `124/124`.

- **Doctests run again, and now run on every CI platform.** `docs/make.jl` had `doctest=false`, which
  hid **18 broken examples** across `UBCM`, `DBCM`, `BiCM`, `CReM`, `metrics.jl` and `utils.jl` — and a
  further 23 in the manual pages, which were never checked at all. Among them: a `ParseError` from a
  matrix literal whose continuation lines were not indented under the `julia>` prompt (so Documenter
  read them as expected output); two internal helpers called unqualified, which cannot resolve from
  `Main`; `biadjacency_matrix` handed a matrix where the method takes a graph; a `CReM` example
  advertising 16 unique degrees where the model reports 8; an undefined `α` in the projection
  walkthrough; an unseeded `rand` whose output was compared verbatim; and a projection labelled
  `:organizations` that projected the `:bottom` layer.

  The reason it was switched off is worth recording, because it will recur otherwise: many examples
  print maximum-likelihood parameters, likelihoods and information criteria to all 17 digits. Those are
  results of an iterative solve, so their last digits depend on the BLAS, the platform and the optimiser
  version — pinning them makes the examples fail anywhere but the machine they were written on. They are
  now compared through a `doctestfilters` entry that truncates to 8 decimals, and the handful whose value
  is only determined to ~1e-8 by the solve are rounded at the call site instead of being quoted to a
  precision they never had. `SimpleWeightedGraphs` was also missing from the docs environment, so every
  weighted-model page failed on its first line.

- The `BiCM` `:fixedpoint` Anderson memory ladder moved to `_gauge_fixedpoint_ladder` in
  `src/Models/models.jl`, so the bipartite models can share one copy of the recipe and of the
  measurements justifying it. Pure extraction — no behavioural change.

- **`ftol` on the `UECM`/`DECM` `:fixedpoint` path now bounds the constraint residual**, not the
  parameter-space increment the binary models use (the `CReM`/`DCReM`/`CRWCM` layers already used it this
  way). The increment is not a usable test on these models: a runaway constraint has no finite fixed point,
  so the iterate keeps moving while the residual it is chasing falls — and a cycling orbit can dip under an
  increment threshold and report success at an arbitrary residual.
- `UECM_reduced_coordinate_iter!` and `DECM_reduced_coordinate_iter!` are exported. The legacy Picard maps
  `UECM_reduced_iter!` / `DECM_reduced_iter!` remain exported and unchanged, but are no longer used by
  `solve_model!`.

- **`BiCM` now rejects a graph containing isolated vertices** (`ArgumentError`, naming them). An isolated
  vertex has no determinable layer — the data says nothing about which side of the bipartition it belongs
  to — and `Graphs.bipartite_map` colours each component from 1, so every one of them silently landed in
  ⊥. Measured: a graph built as 18×40 came back as a **44×14** model, with 26 ⊤-vertices moved to ⊥. The
  *fit* was unaffected (live-vertex residual `2.7e-12`, isolated rows of `Ĝ` exactly zero), but `|⊥|` and
  `|⊤|` were wrong, so `rand(m)` sampled the wrong ensemble.

  This is **not** the `k = 0` constraint being unsatisfiable — it is satisfied exactly (`α → +∞`,
  `p_ij = 0`), and the other models fit isolated vertices without trouble. It is specific to the BiCM,
  where a vertex must also be placed in a layer. To state the partition yourself, build from the degree
  sequences, which may contain zeros: `BiCM(nothing; d⊥ = ..., d⊤ = ...)`.

  ⚠️ **Breaking** for callers passing such a graph — though their model was silently mis-specified before.
  The package's own `_planted_bipartite()` test fixture was one: a 24×100 graph being built as 57×67.
- `UECM` `solve_model!` documents that `:Newton` requires the default `initial = :strengths`. It is the
  one UECM method without box protection — `Fminbox` (which carries the `βᵢ > 0` domain for the
  first-order methods) does not accept `Newton` — so from a far start the Newton step overshoots past
  `β = 0`, where the objective is `NaN`, and the solve aborts. That honest `ConvergenceError` is
  deliberate: `IPNewton` with the box removes the failures but reports success far from the optimum
  instead (measured off by up to `5·10³` in `-L`, and it also breaks cases the unconstrained solver gets
  right), and line-search tuning likewise introduced a silent wrong answer. Both were rejected; see
  `validation/bicm_uecm_solver_geometry.md`.
- `DECM` `solve_model!` now defaults to `maxiters = 10_000` (was `1000`), and `:Newton` defaults to a
  `ForwardDiff` Hessian rather than the Zygote `SecondOrder` path. Both documented on the method.

## v0.7.1 — never released; folded into v0.8.0

Compatibility with the modern SciML optimisation stack (`NLsolve` 5 / `Optim` 2).

### Compatibility
- **`NLsolve` is now `"4.5, 5"`.** This is a far larger change than it looks. `NLsolve` 4.5 requires
  `NLSolversBase` 7, `Optim` 1.13 requires `NLSolversBase` 7.9 and `Optim` 2 requires `NLSolversBase` 8,
  so the old bound transitively pinned the package to **`Optim` 1** — and with it `OptimizationOptimJL`
  0.4.8, even though our own `OptimizationOptimJL = "0.4"` already admitted 0.4.21 (which requires
  `Optim` 2). That pin was accidental rather than intended. Both stacks now solve correctly; `Optim` 1
  remains supported and is what the `downgrade` job exercises.
- Julia **1.13** added to the CI matrix (1.10 LTS through 1.13, plus `pre`). No source change was
  needed: `julia = "1.10"` already admits it.

### Fixed
- **Models whose initial guess contains `Inf` could not be solved by any gradient method.**
  `solve_model!` neutralises the `Inf` entries of `θ₀` (zero-degree / zero-strength classes) before
  solving, but on the `DBCM`, `BiCM`, `DECM` and `UECM` it did so only inside the `:fixedpoint` branch,
  while restoring `m.θᵣ[ind_inf] .= Inf` in **both**. The optimisation branch therefore handed a
  non-finite `θ₀` straight to `Optim`. `Optim` 1 absorbed that silently; `Optim` 2 validates every trial
  iterate (`accept_step!`) and aborts the solve, so `DBCM(maspalomas())` — which has zero-degree nodes
  and sits in the precompile workload — made the **package fail to precompile**, taking the docs build
  down with it. The neutralisation is now unconditional, matching what the `RBCM` already did, and the
  `DBCM` and `BiCM` now also **restore** those entries to `Inf` after an optimisation solve — previously
  that happened only by accident, because the `Inf` was handed to the optimiser and came back untouched,
  and the `DECM`/`RBCM`/`UECM` already restored it explicitly in both branches. Results are unchanged on
  `Optim` 1: degree residuals on *maspalomas* stay at `2.25e-9` (out) / `4.46e-9` (in), and the four
  solvers still agree on `Ĝ` to `8.1e-9`.
- **`UECM` first-order solves are now genuinely box-constrained instead of relying on `NaN`.** The
  likelihood is only defined on `yᵢyⱼ < 1`, and because the diagonal self-pair term
  (`om_c2 = -expm1(-2βᵢ)`) is evaluated for every class, that domain is *exactly* the open box
  `βᵢ > 0 ∀i`. It was previously solved unconstrained, leaving the out-of-domain `NaN` to repel the line
  search. `Optim` 2 (with `LineSearches` 7.8) turns a line search that cannot reach a finite point into a
  hard failure rather than muddling through, which pinned `BFGS` against the barrier: on the *rhesus
  macaques* network it stopped at `-L = 2189.7` with `min βᵢ ≈ 2e-14`, against a true optimum of
  `264.8103`. `BFGS` and `LBFGS` now carry the box `βᵢ ≥ 1e-10` and reach `264.8103` under **both**
  `Optim` 1 and `Optim` 2. `Newton` is unchanged (`Fminbox` does not accept it, and it converges
  unconstrained). Networks whose ML solution genuinely pushes a `βᵢ` onto the boundary now report it
  resting on that floor instead of at an arbitrary value produced by the barrier.

### CI
- **The `downgrade` job no longer fails on every CompatHelper PR.** `julia-runtest` leaves
  `force_latest_compatible_version` at `auto`, which it flips to `true` on CompatHelper/Dependabot
  branches — the exact opposite of what a floors job tests, and unsatisfiable in combination with it:
  forcing latest pulls `Symbolics` 7 (a test-only dep), which needs `Preferences ≥ 1.5`, while the
  downgrade pin holds `Preferences` at `~1.4`. It is now pinned to `false` for that job.

## v0.7.0

Convergence is now expressed in the units users actually care about.

### Breaking
- **The `CReM`, `DCReM` and `CRWCM` fixed-point solves now iterate in `log θ`, so `ftol` is a
  *relative* constraint tolerance rather than an absolute parameter-space one.** The fitted `θ` move
  at roughly the `1e-8` level, and for the `DCReM`/`CRWCM` they may also land on a different (equally
  valid) representative of their gauge orbit, so values compared bit-for-bit against stored 0.6.x
  output will differ. All gauge-invariant predictions (`Ĝ`, `Ŵ`, the dyadic probabilities, every
  metric) agree to `~1e-9`.

### Fixed
- **`ftol` silently failed to control accuracy on the two-step weighted models.** It is forwarded to
  `NLsolve`, which bounds the fixed-point *increment* `‖G(θ) - θ‖∞` in **parameter** space. Because
  the map obeys `Gᵢ = θᵢ⟨sᵢ⟩/sᵢ` exactly, the achieved constraint residual was
  `≈ ftol · max(sᵢ/θᵢ)`, and since `θ` scales like `1/s` that factor grows as the **square of the
  weight scale**. It is `~10` for the binary models (harmless) but `~5·10³` on the weighted layer of
  the *rhesus macaques* network, and `~4.5·10⁷` once its weights are scaled by 100. Concretely, a
  `DCReM` on a network with weights of order `10³` returned `retcode Success` with a strength
  constraint off by **61.7** in absolute units. Iterating in `log θ` makes the increment exactly
  `log(⟨sᵢ⟩/sᵢ)`, so the residual is now scale-invariant: measured at a constant `3.2e-9` relative
  across a 1000× range of weight scales, where it was previously `5.3e-5`, `0.45` and `61.7`.
  This also enforces `θ > 0` for free.
- **The `UBCM` was unsolvable at large scale: `exp` overflow made the default fixed point crash and
  the quasi-Newton path report false convergence.** Both kernels evaluated terms of the form
  `x/(1 + x·y)` with `x = exp(-θ)`, which overflows to `Inf/Inf = NaN` once a fitted parameter
  passes `θ < -710` (hub nodes on graphs with more than a few hundred distinct degrees). The fixed
  point then crashed with an `NLsolve.IsFiniteException`, while `BFGS` aborted its line search on
  the `NaN` gradient and reported `Success` at a garbage point (constraint residual `~4·10⁴`).
  The kernels now use the algebraically identical, overflow-safe forms `1/(exp(θⱼ) + exp(-θᵢ))`
  (fixed-point map) and `1/(1 + yᵢ·xⱼ)` (gradient) at the same cost, and the fixed-point solve
  retries once with damped Anderson acceleration (`m = 5`, `β = 0.5`) if the accelerator itself
  diverges. A 250,000-node scale-free graph (1,044 distinct degrees) now solves in ~0.2 s with a
  relative constraint residual of `9·10⁻⁹`; results on small graphs are bit-identical.
- The `θ` accessors of the two-step models (`strength`, `outstrength`, `instrength`) rebuilt the full
  per-node fitness vectors inside every per-node call, and their accumulator was type-unstable
  (`zero(precision(m))` does not infer). The vector forms are **60-64× faster** with ~200× fewer
  allocations; returned values are bit-identical.

### Added
- **`DECM`** — the Directed Enhanced Configuration Model (constrains the out-/in-degree **and** the
  integer out-/in-strength sequences, jointly — the directed counterpart of the `UECM`). Numerically-
  stable log-likelihood over the ordered pairs, branch-free SIMD gradient (verified against Zygote),
  reduction on unique `(k^out, k^in, s^out, s^in)` quadruples, seeded reproducible sampling
  (Bernoulli–geometric per directed channel), the full accessor/variance/information-criterion API
  (`k = 4N` parameters, `n = N(N-1)` observations), a NEMtropy (`decm_exp`) performance/accuracy
  comparison, and documentation. Because the likelihood is only defined on the feasible region
  `β^out_i + β^in_j > 0`, the solver uses a `BackTracking` line search (`BFGS` default; the fixed
  point is unstable for this model, as for the `UECM`). The delta-method `σₓ` carries **no**
  within-dyad covariance term: the two directions of a dyad are independent random variables
  (validated symbolically and by a 10k-sample Monte-Carlo gate in `validation/`).
- **`constraint_residual(m; relative=false)`**: what a solve actually achieved, in constraint units.
  It reuses each model's existing analytical gradient, which by ERGM stationarity *is* the constraint
  residual `⟨xᵢ⟩ - xᵢ`, so it is exact and costs well under 1% of a solve. Available for all nine
  models; the `relative` form masks zero-valued constraints (dead channels).

### Changed
- The `ftol` and `g_tol` docstrings now say what those knobs actually bound. `ftol` bounds the
  fixed-point increment in parameter space and is **not** the constraint residual; `g_tol` maps to
  Optim's `g_abstol`, which is a stopping criterion rather than a guarantee, since Optim may also
  stop on its function or parameter checks. Both point at `constraint_residual`.
- Passing `ftol` on a path that ignores it (for example the `UECM`'s default `:BFGS`, where it was
  silently discarded) now warns instead of doing nothing quietly.
- The `UECM`'s BackTracking optimizer instances were hoisted from `UECM.jl` into
  `backtracking_optimization_methods` (`src/Models/models.jl`) so the enhanced models (`UECM`/`DECM`)
  share them. Internal rename only; behaviour is unchanged.

## v0.6.0

Homogenized expectation & variance machinery across all eight models
(Squartini & Garlaschelli 2011, App. A.3/A.4/B; Saracco et al. 2015 SI for the BiCM),
together with the reciprocity-aware directed models and triadic statistics detailed below.

### Breaking
- **`σₓ` gained the within-dyad covariance term for undirected models** (UBCM, and the binary layer of
  UECM/CReM), so the variances and z-scores it returns for those models change (they were previously low
  by up to `√2`). This behavioural change — detailed under *Fixed* — is what warrants the minor bump; a
  `0.x` minor increment is a breaking release under Julia's SemVer convention.
- **The `:NelderMead` solver option was removed.** `solve_model!(m, method=:NelderMead)` now raises an
  `ArgumentError`; use the fixed-point default or a gradient-based method (`BFGS`/`LBFGS`/`Newton`).

### Fixed
- **Undirected delta-method `σₓ` was missing the within-dyad covariance term** (UBCM, and the binary
  layer of UECM/CReM). For an undirected model `aᵢⱼ` and `aⱼᵢ` are the *same* random variable, so the
  ordered-pair sum of Squartini & Garlaschelli Eq. B.16 requires the cross-term
  `Cov(aᵢⱼ,aⱼᵢ)·(∂X/∂aᵢⱼ)(∂X/∂aⱼᵢ)` with `Cov = σ²[aᵢⱼ]`. Without it, `σₓ` was low by exactly `√2`
  for metrics written on the full symmetric matrix (e.g. `sum`, ANND — Monte-Carlo confirmed on the
  karate club: 10.03 vs a sampled 14.24) and could even *overestimate* for direction-selective metrics
  (ANND of a single node: 2.52 vs a sampled 1.42). Metrics written on a single triangle were unaffected.
  The corrected form is now independent of which convention the metric uses. z-scores computed with
  `σₓ` for undirected models change accordingly (this is the reason for the 0.6.0 version bump).

### Added
- **UECM & CReM weighted-layer variance**: `Ŵ` is now stored via `set_Ŵ!`, and the new `σʷ`/`set_σʷ!`
  provide the per-edge weight standard deviations (UECM: Bernoulli–geometric mixture,
  `Var(wᵢⱼ) = pᵢⱼ(1 + yᵢyⱼ - pᵢⱼ)/(1 - yᵢyⱼ)²`; CReM: Bernoulli–exponential mixture,
  `Var(wᵢⱼ) = fᵢⱼ(2 - fᵢⱼ)/(θᵢ + θⱼ)²`). `σₓ` gained the `layer=:binary|:weighted` keyword (same API
  as the DCReM/CRWCM). Both formulas are derived symbolically and validated against ensemble sampling
  in `validation/`.
- **BiCM variance machinery**: `σˣ`/`set_σ!` (per-entry Bernoulli standard deviations of the
  biadjacency matrix) and the delta-method `σₓ` (independent entries, no covariance terms) now exist
  for the BiCM, closing the last gap in the common model API.
- **BiCM `Vn`/`Λn` motif families**: `Vn_motifs` (observed & expected `n`-fold co-occurrence counts),
  `Vn_sigma` and `Vn_zscore`, for any `n ≥ 2` and both layers. The default `method=:exact` evaluates
  the mean and variance *exactly* from the Poisson-binomial distribution of the random opposite-layer
  degrees (independent across nodes); `method=:delta` provides the closed forms of Saracco et al.
  (2015, SI Eqs. III.6-III.13), which are accurate when the opposite-layer degrees are large compared
  to `n` (they underestimate the variance for sparse layers — Monte-Carlo measured σ ratios down to
  0.15 at degrees ≈ n, hence the exact default).
- **`validation/`**: a standalone validation suite deriving every model's per-dyad moments
  (`⟨g⟩`, `Var[g]`, `Cov(gᵢⱼ,gⱼᵢ)`) symbolically with Symbolics.jl (state sums, probability generating
  functions, moment generating functions) and Monte-Carlo gates for all new/changed formulas; a fast
  distilled subset runs in CI (`test/symbolics.jl`).

Reciprocity-aware directed models and triadic statistics
(Squartini & Garlaschelli 2011; Di Vece, Pijpers & Garlaschelli 2023 — the model family of the NuMeTriS package).

### Added
- **`RBCM`** — the Reciprocal Binary Configuration Model (constrains, per node, the non-reciprocated
  out-degree `k→`, non-reciprocated in-degree `k←` and reciprocated degree `k↔`). Parameter reduction over
  the unique degree triples, a numerically-stable four-term log-sum-exp likelihood, branch-free SIMD
  analytical gradient, a stable fixed-point default, dyadic probability accessors, **exact** expected
  motif spectra evaluated from the dyadic probabilities (within a dyad `aᵢⱼ` and `aⱼᵢ` are correlated, so
  the `Ĝ`-based evaluation valid for the DBCM would be wrong), a covariance-aware delta-method `σₓ`,
  dyad-state sampling, `reciprocity` model methods (also for the `DBCM` baseline), and the full
  accessor/information-criterion API (`k = 3N`, same observation count as the DBCM, so the two are
  directly comparable).
- **`DCReM`** — the directed Conditional Reconstruction Method (CReM_A in the literature; `DBCM+CReMa` in
  NuMeTriS): a two-step model for weighted directed networks with continuous weights (internally solved
  DBCM topology + exponential conditional weights constraining the out/in-strengths). Includes the
  expected-weight machinery `Ŵ`/`set_Ŵ!`/`σʷ`/`set_σʷ!` (now exported) and a layer-aware `σₓ`
  (`layer=:binary`/`:weighted`).
- **`CRWCM`** — the Conditionally Reciprocal Weighted Configuration Model (Di Vece et al. 2023;
  `RBCM+CRWCM` in NuMeTriS): a two-step model constraining the four reciprocal strength sequences
  (`s→`, `s←`, `s↔out`, `s↔in`) conditional on an internally solved RBCM topology. The block-separable
  4N system is solved jointly; dead channels are pinned automatically; the within-dyad weight covariance
  `Cov(wᵢⱼ, wⱼᵢ) ≠ 0` is available analytically and enters the layer-aware `σₓ`.
- **Reciprocity metrics**: `reciprocity` (topological, `r_t`) and `weighted_reciprocity` (`r_w`), plus the
  reciprocal degree sequences (`nonreciprocated_outdegree`, `nonreciprocated_indegree`,
  `reciprocated_degree`) and reciprocal strength sequences (`nonreciprocated_outstrength`,
  `nonreciprocated_instrength`, `reciprocated_outstrength`, `reciprocated_instrength`), each with graph,
  matrix, single-node and model methods.
- **Triadic statistics**: `motif_fluxes`/`motif_flux` (the weight circulating on each of the 13 directed
  3-node motifs; BLAS-backed trace formulation with **exact** expected spectra for the DCReM and CRWCM),
  `motif_intensities` (Onnela geometric-mean intensities), and the sampling-based significance utilities
  `ensemble_zscores`/`motif_zscores`/`flux_zscores` (NuMeTriS `numerical_triadic_zscores` parity).
- A **"Which model when?"** documentation page guiding model selection (incl. the reciprocity
  diagnostics), plus model and API documentation pages for the three new models.

### Removed
- The `:NelderMead` solver option. It existed for testing purposes only: the derivative-free simplex
  rarely converges on these likelihoods and adds no value next to the fixed-point and gradient-based
  methods. `solve_model!(m, method=:NelderMead)` now raises an `ArgumentError` listing the supported
  methods.

### Fixed
- `Base.length(m::DBCM)` referenced a nonexistent field and would error when called.

## v0.5.3

Weighted, undirected models brought to full parity with the binary trio (UBCM/DBCM/BiCM).

### Added
- **`UECM`** — the Undirected Enhanced Configuration Model (constrains the degree **and** the integer
  strength sequence). Numerically-stable log-likelihood, branch-free SIMD gradient, seeded reproducible
  sampling, the full accessor/variance/information-criterion API, a NEMtropy (`ecm_exp`)
  performance/accuracy comparison, and documentation. Because the likelihood is only defined on the
  feasible region, the solver uses a `BackTracking` line search (`BFGS` default; the fixed point is
  unstable for this model).
- **`CReM`** — the Conditional Reconstruction Method (a two-step model for weighted, undirected networks
  with **continuous** positive weights: a binary UBCM layer supplies the edge probabilities `fᵢⱼ`,
  conditional on which the weights are exponential with rate `θᵢ+θⱼ`, constraining the strength
  sequence). Branch-free SIMD kernels, seeded reproducible sampling, the full accessor/variance/
  information-criterion API (`k = N` parameters), a NEMtropy (`crema`) performance/accuracy comparison,
  and documentation. The fixed-point recipe is stable and is the default; `BFGS`/`Newton` are also
  available.

## v0.5.2

Metric-computation performance.

### Performance
- Accelerated the metric kernels (algorithmic simplifications, BLAS-backed inner products, and AD- and
  memory-aware implementations); the kernel equivalences are documented.

### Changed
- Refreshed citation metadata (`CITATION.cff`, Zenodo concept DOI) and listed the network motifs in the
  API reference.

## v0.5.1

Solver fixes and robustness.

### Fixed
- `maxiters` is now forwarded to the gradient-based optimisers (BFGS/LBFGS/Newton); it was previously
  accepted by `solve_model!` but silently ignored for those methods.
- Made the BiCM automatic-differentiation gradient path robust to the current
  Zygote/DifferentiationInterface stack: the differentiated objective no longer captures the model's
  `status` dictionary (which triggered a `BoundsError` in the AD `dict_getindex` pullback).

### Added
- `g_tol` keyword for `solve_model!` (maps to Optim's gradient tolerance `g_abstol`), so a solve can
  stop before over-converging.

## v0.5.0

Modernization, correctness and performance release.

### Breaking
- **Minimum Julia is now 1.10 (LTS)** — Julia 1.9 (end-of-life) is no longer supported.
- **Dependency majors bumped**: Optimization 3 → 4, ForwardDiff 0.10 → 1, Zygote 0.6 → 0.7,
  OptimizationOptimJL 0.1 → 0.4.
- **Removed dependencies**: `Revise` and `Dates` (not used at run time; `Revise` as a hard dependency
  forced it onto every downstream user) and `OptimizationNLopt` (no NLopt optimizer was wired in).

### Added
- **Reproducible, thread-safe sampling**: `rand(m; rng=…)` and `rand(m, n; rng=…)` for UBCM/DBCM/BiCM.
  Batch sampling draws a per-sample seeded stream, so results are reproducible and independent of the
  thread schedule / thread count.
- **Low-precision guard**: `solve_model!` now warns when solving a `Float16`/`Float32` model (kept, but
  documented as storage-oriented since the solver may not converge at low precision).
- Quality assurance via **Aqua.jl** and solver-interface regression tests.
- An accurate performance/scalability/GPU page in the documentation.

### Changed / Performance
- **UBCM gradient is 8.6–11.7× faster** (branch-free, SIMD-friendly inner loop; exact to ~1e-15).
  DBCM/BiCM gradients simplified to be branch-free as well.
- Numerically stable `softplus` in the log-likelihoods (avoids overflow for hub nodes and precision
  loss at low precision).
- Modernized CI: matrix over Julia 1.10/1.11/pre × Linux/macOS/Windows (+ Apple Silicon), current
  GitHub Actions, CompatHelper, TagBot, a `[compat]`-downgrade job, and codecov configuration.

### Fixed
- The precompile workload (previously broken — wrong `project` kwarg, missing `set_Ĝ!`, and it disabled
  itself at load) now runs correctly and is enabled by default.
- `solve_model!(verbose=true)` no longer errors on Optimization 4 (`sol.solve_time` → `sol.stats.time`).
- Model type parameters are now properly constrained (the previous `<: AbstractMaxEntropyModel where {…}`
  form silently ignored the bounds); `ConvergenceError` is constructible with a `nothing` retcode.
- Removed the empty unused `src/Models/RCM.jl`.
