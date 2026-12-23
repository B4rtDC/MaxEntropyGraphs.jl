# Performance and scalability

## Memory: what needs the dense matrix

The expected adjacency matrix ``\hat{G}`` is dense and takes ``8 n^2`` bytes in `Float64`: 0.5 GB at
``n = 8\,000`` and 500 GB at ``n = 250\,000``. A part of the package does not need it:

| Without the dense matrix | With the dense matrix |
|:--- |:--- |
| solving, likelihoods, information criteria | `Ĝ`/`set_Ĝ!`, `σˣ`/`set_σ!`, `Ŵ`/`set_Ŵ!`, `σʷ`/`set_σʷ!` |
| sampling: `rand(m)` | sampling with `precomputed=true` |
| degrees, strengths, reciprocity of a model | `ANND`, `wedges`, `triangles`, `squares`, motifs of a model |
| `project(m)`, `Vn_motifs`, `Vn_sigma`, `Vn_zscore` | `V_motifs(m)` (unless `precomputed=false`) |
| `metric_mean`, `metric_sigma`, `metric_zscore` for the built-in metrics | `σₓ` for any metric |

The methods on the left compute each entry from the maximum-likelihood parameters when they need it.
`degree(m)` allocates 0.06 MB for a UBCM with ``n = 2\,000`` nodes, against 32 MB for the matrix. The projections and
`V_motifs` return or use one value per pair of nodes in a layer, so their memory still grows with the square of the
size of that layer.

## Variance (`σₓ`): backend choice and scaling

`σₓ(m, X)` evaluates the delta-method variance of a metric `X` by (auto)differentiating `X` at the
materialized expected matrix and weighting by the per-edge standard deviations. Benchmarks
(`performance/variance_benchmarks.jl`) give the following guidance:

- **Backend (`gradient_method`).** The default **`:ReverseDiff` is the right general choice.** For
  matrix-multiplication metrics (`triangles`, `motifs`) it is the *only* practical backend: `:Zygote`
  materializes ``O(n^2)`` BLAS pullback adjoints and blows up (tens of GB at ``n \approx 10^3``, TB at
  ``n \approx 3000``), and `:ForwardDiff` is already ~1000× slower at ``n = 100`` (its cost grows with
  the ``n^2`` inputs). For metrics without matrix products (`sum`, `degree`, `ANND`) all three agree and
  `:Zygote` is ~1.5–2× faster, but `:ReverseDiff` is safe everywhere.
- **Memory.** Storing `Ĝ` and `σ` takes ``16 n^2`` bytes: 0.14 GB at ``n = 3\,000`` and 1.6 GB at ``n = 10\,000``.
  The automatic differentiation comes on top of that. With `:ReverseDiff`, `σₓ(m, triangles)` allocates about
  ``80 n^2`` bytes (measured: 1.3 GB in 4 s at ``n = 4\,000``), hence about 8 GB at ``n = 10\,000``. The time grows as
  ``n^3``. Materialize once (`set_Ĝ!`/`set_σ!`) and reuse the matrices for all metrics: that is ~100× cheaper per call
  than rebuilding them each time.
- **Beyond the wall.** For larger networks you have three options:
  1. **[`metric_sigma`](@ref)** for the built-in metrics (next section).
  2. **`metric_sigma` with your own gradient**, if you can write down ``\partial X/\partial g_{ij}``. This takes ``O(n^2)`` time
     and no memory beyond the parameters: 0.06 s for ``n = 10\,000`` and a constant gradient.
  3. **Sampling**: draw networks with `rand(m, k)` and evaluate the metric on the sampled graphs. This is the general route for any
     metric, including those that the delta method does not cover (e.g. weighted intensities). [`ensemble_zscores`](@ref) does this for you, but it
     passes a dense matrix to the metric (about ``17n^2`` bytes for each sample), so it has the same limit as `σₓ`.

## Variance without matrices (`metric_sigma`)

Nodes with the same constraints have the same parameters, so they are interchangeable. `metric_sigma` replaces the sums over nodes by sums over the ``U``
distinct values of the constraints, and evaluates the moments of each pair from the parameters. In networks with a heavy-tailed degree
distribution, ``U`` is much smaller than ``n``. The table shows the time for the exact standard deviation (one thread, Barabási–Albert graphs with
6 links per new node; for the directed networks, 20 % of the connected pairs have a link in both directions):

| Metric | Model | ``n`` | ``U`` | Time | Allocated memory |
|:--- |:--- | ---:| ---:| ---:| ---:|
| `triangles` | UBCM | 10,000 | 125 | 0.5 ms | 8 KB |
| `triangles` | UBCM | 100,000 | 272 | 5 ms | 18 KB |
| `M13` | DBCM | 10,000 | 606 | 0.14 s | 56 KB |
| `motifs` (all 13) | DBCM | 10,000 | 606 | 1.5 s | 174 KB |

For comparison, the matrices `Ĝ` and `σ` take 1.6 GB for ``n = 10\,000`` and 160 GB for ``n = 100\,000``.

The gain depends on the number of distinct constraint values:

- The binary models profit most. With more constraints per node there are more distinct combinations: the RBCM has ``U = 1\,382`` for the directed network with 10,000
  nodes above, and all exact motifs take 4 s with four threads.
- In the UECM and the DECM the strength is a constraint too, so ``U`` is closer to ``n``. For the DECM it is often almost equal to ``n``. The time for motifs grows as ``U^3``: about
  0.5 s for one motif and 5 s for all of them for ``U = 925`` (one thread).
- The weighted layer of the CReM, DCReM and CRWCM has a separate parameter for each node. The strengths and the total weight do not need matrices either, but the time grows as ``n^2``.

The loops over classes run in parallel if Julia has several threads and there are more than 100 classes. The result does not depend on the number of threads.

## Multithreading

Sampling `rand(m, n)`, the p-value computations and `metric_sigma` run in parallel; start Julia
with `-t auto` (or set `JULIA_NUM_THREADS`). `rand(m, n; rng = …)` is reproducible **and** independent
of the thread count — each sample draws its own seeded `Xoshiro` stream from the supplied `rng`.

## GPU acceleration (assessment)

GPU support is **not currently shipped**. Where it would (and would not) help:

| Kernel | GPU-amenable? | Verdict |
|---|---|---|
| Sampling Bernoulli draws / ``\hat{G}``-element evaluation | Yes — elementwise, embarrassingly parallel | Best (and only) candidate, and only at large ``n`` (``\gtrsim 10^5``) × many samples |
| Likelihood / gradient | No — the reduced loops are ``O(K^2)`` over *unique* degrees (``K`` small); kernel-launch overhead dominates | Keep on CPU |
| Metric p-values / motif counts | Partly — but the Poisson / Poisson–binomial CDFs are not trivially GPU-portable | Low priority |

Recommended design (future, optional): a package **extension** (`ext/…`) with the GPU backend as a
`[weakdeps]`, so the package stays installable without a GPU. Write kernels with
[`KernelAbstractions.jl`](https://github.com/JuliaGPU/KernelAbstractions.jl) for vendor portability
(CUDA / Metal / ROCm), detect hardware at run time (e.g. `CUDA.functional()`), default to `gpu=false`,
and keep a CPU fallback that is exercised in CI (which has no GPU). Ship it only if it clearly beats
the threaded CPU sampler at scale.
