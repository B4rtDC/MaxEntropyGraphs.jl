# CRWCM
## Model description
The Conditionally Reciprocal Weighted Configuration Model (CRWCM) is the **reciprocity-aware** counterpart of the [`DCReM`](@ref MaxEntropyGraphs.DCReM): a maximum-entropy null model for **weighted, directed** networks with **continuous, positive** weights that accounts for the different nature of the links weights sit on. It was introduced in [[1]](#1) (`RBCM+CRWCM` in the NuMeTriS package [[2]](#2)) and is a **two-step** model:

1. a **binary layer** fixes the topology *including its reciprocity structure*: an internally-solved [`RBCM`](@ref MaxEntropyGraphs.RBCM) on the reciprocal degree sequences supplies the dyadic probabilities ``f^{→}_{ij} = p^{→}_{ij}`` (single link `i→j`) and ``f^{↔}_{ij} = p^{↔}_{ij}`` (reciprocated dyad);
2. a **weighted layer** fixes the four *reciprocal strength* sequences. Conditional on the dyad state, the weights are exponential: a non-reciprocated link `i→j` has rate ``\theta^{→}_i + \theta^{←}_j``, while a reciprocated pair carries two (conditionally independent) weights with rates ``\theta^{↔,o}_i + \theta^{↔,i}_j`` and ``\theta^{↔,o}_j + \theta^{↔,i}_i``.

The ``4N`` parameters ``\theta = [\theta^{→}; \theta^{←}; \theta^{↔,o}; \theta^{↔,i}]`` are obtained by maximising the generalised (conditional) log-likelihood, which is **block-separable** into the non-reciprocated system ``\{\theta^{→}, \theta^{←}\}`` and the reciprocated system ``\{\theta^{↔,o}, \theta^{↔,i}\}`` (solved jointly for API uniformity; the Hessian is block-diagonal).

| Description                        | Formula |
| --------------------------         | :-------------------------------------------------------------------------------- |
| Constraints                        | `` \forall i: \begin{cases} s^{→}_{i}(W^{*}) = \sum_{j \ne i} a^{*→}_{ij} w^{*}_{ij} \\ s^{←}_{i}(W^{*}) = \sum_{j \ne i} a^{*←}_{ij} w^{*}_{ji} \\ s^{↔,out}_{i}(W^{*}) = \sum_{j \ne i} a^{*↔}_{ij} w^{*}_{ij} \\ s^{↔,in}_{i}(W^{*}) = \sum_{j \ne i} a^{*↔}_{ij} w^{*}_{ji} \end{cases} ``|
| Hamiltonian                        | `` H(W, \theta) = \sum_{i=1}^{N} \left[ \theta^{→}_i s^{→}_{i} + \theta^{←}_i s^{←}_{i} + \theta^{↔,o}_i s^{↔,out}_{i} + \theta^{↔,i}_i s^{↔,in}_{i} \right]`` |
| $q(w_{ij} \mid \text{dyad state})$ | `` \begin{cases} (\theta^{→}_i + \theta^{←}_j)\, e^{-(\theta^{→}_i + \theta^{←}_j) w} & \text{single link } i→j \\ (\theta^{↔,o}_i + \theta^{↔,i}_j)\, e^{-(\theta^{↔,o}_i + \theta^{↔,i}_j) w} & \text{reciprocated dyad} \end{cases}`` |
| Log-likelihood                     | `` \mathcal{G}(\theta) = -\sum_{i} \left[ \theta^{→}_i s^{→}_{i} + \theta^{←}_i s^{←}_{i} + \theta^{↔,o}_i s^{↔,out}_{i} + \theta^{↔,i}_i s^{↔,in}_{i} \right] + \sum_{i \ne j} \left[ f^{→}_{ij} \ln (\theta^{→}_i + \theta^{←}_j) + f^{↔}_{ij} \ln (\theta^{↔,o}_i + \theta^{↔,i}_j) \right]``|
| $\langle w_{ij} \rangle$           | `` \frac{f^{→}_{ij}}{\theta^{→}_i + \theta^{←}_j} + \frac{f^{↔}_{ij}}{\theta^{↔,o}_i + \theta^{↔,i}_j}`` |
| $\mathrm{Var}(w_{ij})$             | `` \frac{2f^{→}_{ij}}{(\theta^{→}_i + \theta^{←}_j)^{2}} + \frac{2f^{↔}_{ij}}{(\theta^{↔,o}_i + \theta^{↔,i}_j)^{2}} - \langle w_{ij} \rangle^{2}`` |
| $\mathrm{Cov}(w_{ij}, w_{ji})$     | `` \frac{f^{↔}_{ij}}{(\theta^{↔,o}_i + \theta^{↔,i}_j)(\theta^{↔,o}_j + \theta^{↔,i}_i)} - \langle w_{ij} \rangle \langle w_{ji} \rangle \ne 0`` |

!!! note "When to use the CRWCM instead of the DCReM"

    Within a dyad the two weights are **correlated** under the CRWCM (they are simultaneously non-zero exactly when the dyad is reciprocated). This is the defining difference with the [`DCReM`](@ref MaxEntropyGraphs.DCReM), where ``\mathrm{Cov}(w_{ij}, w_{ji}) = 0``. If the observed (weighted) reciprocity of the network deviates from the DBCM/DCReM baseline (compare `weighted_reciprocity(G)` with `weighted_reciprocity(::DCReM)`), weights sit on reciprocated links in a structured way and the CRWCM is the appropriate benchmark. Also see the [Which model when?](../model_selection.md) page and [[1]](#1).

## Creation
```julia
using MaxEntropyGraphs

# a weighted, directed network with substantial (weighted) reciprocity (r_w ≈ 0.9)
G = rhesus_macaques()

# instantiate a CRWCM model
model = CRWCM(G)
```

Because the weights are strictly positive, a node has a zero strength in a channel *iff* its degree in that channel is zero; the constructor enforces this consistency.

## Obtaining the parameters
```julia
# solve using the default settings (two-step: internal RBCM, then the fixed-point weighted layer)
solve_model!(model)
```

!!! note

    The weighted parameters ``\theta`` are the **direct** exponential rates, so a solution requires positive rate sums. The rates may be negative, and the sign of a single rate has no meaning because of the gauge freedom described below. In some networks, however, no shift makes all rates positive: this happens if a node has a large out-strength and a large in-strength in the same block (one-way or reciprocated) compared to its neighbours. The default `fixedpoint` method therefore works in two steps. It first tries a fast iteration on ``\ln(\theta)``, which can only find positive rates. If that fails, it continues with a block coordinate ascent, combined with Newton steps if the network needs them (they use a matrix with one row and one column per node). `BFGS` and `Newton` are also available and use a `BackTracking` line search to stay inside the feasible region, but they are less reliable if the weights span many orders of magnitude (see `performance/robustness/readme.md` in the repository).

    *Dead channels* (zero strength ⟺ zero dyadic probability everywhere, e.g. nodes without any non-reciprocated out-link) have an undetermined parameter: they are excluded from the optimisation and pinned to ``+\infty`` (an infinite rate, i.e. an exactly zero weight) after the solve. Like the DCReM, the weighted layer has a per-block gauge freedom, so only rate sums are identified.

## Expected adjacency and weights
```julia
# expected (binary) adjacency matrix from the RBCM layer; and its dyadic probabilities
set_Ĝ!(model)

# expected weighted adjacency matrix; row/column sums reproduce the TOTAL out-/in-strengths (s→ + s↔out etc.)
set_Ŵ!(model)
```

## Expectation and variance
Under the CRWCM every dyad carries a **two-layer** random variable: the pair ``(a_{ij}, a_{ji})`` follows the four-state dyadic distribution of the RBCM layer, while the weights follow the three-channel exponential mixture of the weighted layer (a weight is present on exactly the channels the dyad state activates). Writing ``r^{→}_{ij} = \theta^{→}_i + \theta^{←}_j`` and ``r^{↔}_{ij} = \theta^{↔,o}_i + \theta^{↔,i}_j`` for the exponential rates, the first two moments are:

| Layer                | ``\langle g_{ij} \rangle`` | ``\text{Var}(g_{ij})`` | ``\text{Cov}(g_{ij}, g_{ji})`` |
| -------------------- | :--- | :--- | :--- |
| binary ``(g = a)``   | ``f^{→}_{ij} + f^{↔}_{ij}`` | ``\langle a_{ij} \rangle (1 - \langle a_{ij} \rangle)`` | ``f^{↔}_{ij} - \langle a_{ij} \rangle \langle a_{ji} \rangle`` |
| weighted ``(g = w)`` | ``\frac{f^{→}_{ij}}{r^{→}_{ij}} + \frac{f^{↔}_{ij}}{r^{↔}_{ij}}`` | ``\frac{2f^{→}_{ij}}{(r^{→}_{ij})^{2}} + \frac{2f^{↔}_{ij}}{(r^{↔}_{ij})^{2}} - \langle w_{ij} \rangle^{2}`` | ``\frac{f^{↔}_{ij}}{r^{↔}_{ij} r^{↔}_{ji}} - \langle w_{ij} \rangle \langle w_{ji} \rangle`` |

The two layers of the same pair are correlated as well: ``\text{Cov}(a_{ij}, w_{ij}) = \langle w_{ij} \rangle (1 - \langle a_{ij} \rangle)``.

!!! note "Variance propagation is per-layer, dyadic covariance included"

    `σₓ` propagates the uncertainty of **one layer at a time** (`layer=:binary`, the default, or `layer=:weighted`), and within each layer it **includes** the within-dyad covariance cross-terms of the table above (the binary layer inherits the RBCM dyadic covariance; the weighted layer the reciprocated-channel correlation). The cross-layer covariance is documented for reference but not propagated: for a metric that mixes both layers, estimate its variance by sampling the ensemble (`rand(model, n)`).

```julia
# precompute the expected values and standard deviations of both layers
set_Ĝ!(model); set_σ!(model)     # binary (RBCM) layer
set_Ŵ!(model); set_σʷ!(model)    # weighted layer

# delta-method standard deviation of a weighted metric (use layer=:binary for adjacency-based metrics)
# here: the total weight on the links that leave the first five nodes
σₓ(model, W -> sum(W[1:5, :]), layer=:weighted)
```

This works for metrics in which every weight occurs to the first power. The sum of the squared weights needs more care:

```julia
X = W -> sum(W .^ 2)
# the plug-in estimate Σ⟨w⟩² is not the expected value of this metric, because ⟨w²⟩ = ⟨w⟩² + σ²[w]
X_plugin = X(model.Ŵ)                              # 5325.6 for the rhesus macaques network
X_expected = X_plugin + sum(abs2, model.σʷ)        # 18480.9
X_observed = X(MaxEntropyGraphs.Graphs.weights(G)) # 10289.0
```

The plug-in estimate `X(model.Ŵ)` and `σₓ` are meant for metrics in which every weight occurs to the first power. The square of a weight is the simplest counterexample. Its expectation contains the variance, which here contributes more than the square of the mean, and the first-order standard deviation is much too small: 4,534, against 20,813 in a sample of 20,000 networks. Estimate the standard deviation from a sample instead:

```julia
using Statistics
samples = [X(MaxEntropyGraphs.Graphs.weights(g)) for g in rand(model, 1000)]
z_X = (X_observed - X_expected) / std(samples)     # about -0.4
```

The observed value is slightly below its expectation. The plug-in estimate combined with `σₓ` would have suggested ``z = +1.1``, with the wrong sign.

!!! warning "Memory footprint"

    `Ĝ`/`σˣ` and `Ŵ`/`σʷ` (with their `set_Ĝ!`/`set_σ!`/`set_Ŵ!`/`set_σʷ!` variants) materialize dense ``N \times N`` matrices, and `σₓ` requires them. This is ``O(N^2)`` memory, intended for small networks. [`metric_sigma`](@ref) needs no matrices for the strengths, the degrees, `ANND_in`, `ANND_out`, the reciprocity and the motifs, see [Without matrices](@ref matrix_free). For other metrics on large networks, use [sampling](../simulated.md).

## Sampling the ensemble
```julia
# generate 10 random weighted directed instances (per-dyad four-state draw + exponential weights)
rand(model, 10)
```

## Model comparison
```julia
# compute the AIC of the weighted layer (4N parameters)
AIC(model)
# to compare with the DCReM, add the binary layer: the two models rest on different topologies
binary = RBCM(MaxEntropyGraphs.Graphs.SimpleDiGraph(G)); solve_model!(binary)
AIC(binary) + AIC(model)
```

## Triadic fluxes
The CRWCM is the reciprocity-aware benchmark for weighted triadic analysis [[1]](#1): `motif_fluxes(model)` returns the **exact** expected weight circulating on each of the 13 directed 3-node motifs (the within-dyad correlation is handled through the dyadic expectations), and `flux_zscores` provides sampling-based significance:

```julia
motif_fluxes(model)            # exact ⟨F₁⟩, …, ⟨F₁₃⟩
flux_zscores(model, n=500)     # sampling-based z-scores of the observed fluxes (NuMeTriS-style)
motif_zscores(model, n=500)    # binary motif z-scores under the RBCM layer
```

_References_

```@raw html
<ul>
<li>
<a id="1">[1]</a> 
Di Vece, Marzio and Pijpers, Frank P. and Garlaschelli, Diego. <!--  author(s) --> 
<em>"Commodity-specific triads in the Dutch inter-industry production network"</em> <!--  title --> 
Sci Rep 14, 3625 (2024) / arXiv:2305.12179. <!--  publisher(s) --> 
<a href="https://arxiv.org/abs/2305.12179">https://arxiv.org/abs/2305.12179</a>
</li>
<li>
<a id="2">[2]</a> 
Di Vece, Marzio. <!--  author(s) --> 
<em>"NuMeTriS: Null Models for Triadic Structures"</em> <!--  title --> 
<a href="https://github.com/MarsMDK/NuMeTriS">https://github.com/MarsMDK/NuMeTriS</a>
</li>
<li>
<a id="3">[3]</a> 
Parisi, Federica and Squartini, Tiziano and Garlaschelli, Diego. <!--  author(s) --> 
<em>"A faster horse on a safer trail: generalized inference for the efficient reconstruction of weighted networks"</em> <!--  title --> 
New Journal of Physics 22, 2020. <!--  publisher(s) --> 
<a href="https://doi.org/10.1088/1367-2630/ab74a7">https://doi.org/10.1088/1367-2630/ab74a7</a>
</li>
</ul>
```
