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
| | `σₓ` for any metric |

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
- **Beyond the wall.** For larger networks you have two options:
  1. **Sampling** — estimate the variance from `rand(m, k)` (matrix-free, ``O(n)`` memory), the general
     route for any metric including those the delta method does not cover (e.g. weighted intensities).
  2. **A matrix-free analytic gradient** — for metrics whose ``\partial X/\partial g_{ij}`` is known in
     closed form (edge count, degree, ANND, triangles), streaming the delta-method sum with the element
     accessor `MaxEntropyGraphs.A(m, i, j)` is ``O(n)`` in memory: benchmarked at **0 bytes** for the
     edge count and **28 KiB at ``n = 3162``** for triangles, versus Zygote's 1.38 TB at the same size.
     A generic matrix-free `σₓ` fast path for these metrics is a planned addition; until then it can be
     written directly against `A(m, i, j)` (see `performance/variance_benchmarks.jl` for worked
     examples).

## Multithreading

Sampling `rand(m, n)` and the p-value computations parallelise over `Threads.@threads`; start Julia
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
