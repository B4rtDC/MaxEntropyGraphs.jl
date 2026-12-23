# DCReM
## Model description
The directed Conditional Reconstruction Method (DCReM) is the **directed** counterpart of the [`CReM`](@ref MaxEntropyGraphs.CReM): a maximum-entropy null model for **weighted, directed** networks with **continuous, positive** weights. In the literature the model is known as CReM``_A`` [[1]](#1); the NuMeTriS package [[3]](#3) calls it `DBCM+CReMa`. It is a **two-step** model:

1. a **binary layer** fixes the topology. The marginal probability of a link `i→j`, ``f_{ij} = \langle a_{ij} \rangle``, is supplied by an internally-solved [`DBCM`](@ref MaxEntropyGraphs.DBCM) on the out- and in-degree sequences, so ``f_{ij} = \frac{x_i y_j}{1 + x_i y_j}`` with ``x_i = e^{-\alpha_i}``, ``y_i = e^{-\beta_i}``;
2. a **weighted layer** fixes the out- and in-strengths. Conditional on a link `i→j` existing, its weight is exponentially distributed with rate ``\theta^{o}_i + \theta^{i}_j``. The ``2N`` parameters ``\theta = [\theta^{o}; \theta^{i}]`` are obtained by maximising the generalised (conditional) log-likelihood [[1](#1),[2](#2)].

| Description                    | Formula |
| --------------------------     | :-------------------------------------------------------------------------------- |
| Constraints                    | `` \forall i: \begin{cases} s^{out}_{i}(W^{*}) = \sum_{j \ne i} w^{*}_{ij} \\ s^{in}_{i}(W^{*}) = \sum_{j \ne i} w^{*}_{ji} \end{cases} ``|
| Hamiltonian                    | `` H(W, \theta) = \sum_{i=1}^{N} \left[ \theta^{o}_i s^{out}_{i}(W) + \theta^{i}_i s^{in}_{i}(W) \right]`` |
| $\langle a_{ij} \rangle$       | `` f_{ij} = \frac{x_i y_j}{1 + x_i y_j} \quad (\text{binary/DBCM layer})`` |
| $q(w_{ij} \mid a_{ij}=1)$      | `` (\theta^{o}_i + \theta^{i}_j)\, e^{-(\theta^{o}_i + \theta^{i}_j) w} , \quad w > 0`` |
| Log-likelihood                 | `` \mathcal{L}(\theta) = -\sum_{i=1}^{N} \left[ \theta^{o}_i s^{out}_{i} + \theta^{i}_i s^{in}_{i} \right] + \sum_{i \ne j} f_{ij} \ln (\theta^{o}_i + \theta^{i}_j) ``|
| $\langle w_{ij} \rangle$       | `` \frac{f_{ij}}{\theta^{o}_i + \theta^{i}_j}`` |
| $\mathrm{Var}(w_{ij})$         | `` \frac{f_{ij}(2 - f_{ij})}{(\theta^{o}_i + \theta^{i}_j)^{2}}`` |
| $\mathrm{Cov}(w_{ij}, w_{ji})$ | `` 0 \quad (\text{directions independent under the DBCM layer})`` |

## Creation
```julia
using MaxEntropyGraphs

# a weighted, directed network (continuous positive weights)
G = rhesus_macaques()

# instantiate a DCReM model
model = DCReM(G)
```

## Obtaining the parameters
```julia
# solve using the default settings (two-step: internal DBCM, then the fixed-point weighted layer)
solve_model!(model)
```

!!! note

    The weighted parameters ``\theta`` are the **direct** exponential rates (they appear as ``\ln(\theta^{o}_i + \theta^{i}_j)`` in the log-likelihood), so a solution requires ``\theta^{o}_i + \theta^{i}_j > 0`` for every ``i \neq j``. The rates may be negative, and the sign of a single rate has no meaning because of the gauge freedom described below. In some networks, however, no shift makes all rates positive: this happens if a node has a large out-strength and a large in-strength compared to its neighbours. The default `fixedpoint` method therefore works in two steps. It first tries a fast iteration on ``\ln(\theta)``, which can only find positive rates. If that fails, it continues with a block coordinate ascent, combined with Newton steps if the network needs them (they use a matrix with one row and one column per node). `BFGS` and `Newton` are also available and use a `BackTracking` line search to stay inside the feasible region, but they are less reliable if the weights span many orders of magnitude (see `performance/robustness/readme.md` in the repository).

    A node without outgoing (or incoming) links is allowed. The corresponding rate does not enter the likelihood. It is excluded from the optimisation and set to ``+\infty`` (an exactly zero weight) after the solve.

    Note that the directed weighted layer has a *gauge freedom* (``\theta^{o} + c``, ``\theta^{i} - c`` leaves all rates invariant): individual parameter values are not unique, only the rate sums are.

## Expected adjacency and weights
```julia
# expected (binary) adjacency matrix; row/column sums reproduce the out-/in-degree sequences
Ĝ(model)

# expected weighted adjacency matrix; row/column sums reproduce the out-/in-strength sequences
set_Ŵ!(model)
```

## Expectation and variance
Under the DCReM every ordered node pair carries a **two-layer** random variable: the adjacency entry ``a_{ij}`` follows a Bernoulli distribution (the DBCM layer), while the weight ``w_{ij}`` follows a Bernoulli–exponential mixture (no weight without a link, an exponentially distributed weight conditional on a link). The two directions of a dyad are **independent**, so `σₓ` contains no within-dyad cross-terms:

| Layer                | ``\langle g_{ij} \rangle`` | ``\text{Var}(g_{ij})`` | ``\text{Cov}(g_{ij}, g_{ji})`` |
| -------------------- | :--- | :--- | :--- |
| binary ``(g = a)``   | ``f_{ij} = \frac{x_i y_j}{1 + x_i y_j}`` | ``f_{ij}(1 - f_{ij})`` | ``0`` (independent) |
| weighted ``(g = w)`` | ``\frac{f_{ij}}{\theta^{o}_i + \theta^{i}_j}`` | ``\frac{f_{ij}(2 - f_{ij})}{(\theta^{o}_i + \theta^{i}_j)^{2}}`` | ``0`` (independent) |

The two layers of the same pair are correlated, however: ``\text{Cov}(a_{ij}, w_{ij}) = \langle w_{ij} \rangle (1 - f_{ij})``.

!!! note "Variance propagation is per-layer"

    `σₓ` propagates the uncertainty of **one layer at a time** (`layer=:binary`, the default, or `layer=:weighted`); the cross-layer covariance above is documented for reference but not propagated. For a metric that mixes both layers, estimate its variance by sampling the ensemble (`rand(model, n)`).

```julia
# precompute the expected values and standard deviations of both layers
set_Ĝ!(model); set_σ!(model)     # binary layer
set_Ŵ!(model); set_σʷ!(model)    # weighted layer

# delta-method standard deviation of a weighted metric (use layer=:binary for adjacency-based metrics)
# here: the total weight on the links that leave the first five nodes
σₓ(model, W -> sum(W[1:5, :]), layer=:weighted)
```

This works for metrics in which every weight occurs to the first power. The sum of the squared weights needs more care:

```julia
X = W -> sum(W .^ 2)
# the plug-in estimate Σ⟨w⟩² is not the expected value of this metric, because ⟨w²⟩ = ⟨w⟩² + σ²[w]
X_plugin = X(model.Ŵ)                              # 5118.3 for the rhesus macaques network
X_expected = X_plugin + sum(abs2, model.σʷ)        # 14855.2
X_observed = X(MaxEntropyGraphs.Graphs.weights(G)) # 10289.0
```

The plug-in estimate `X(model.Ŵ)` and `σₓ` are meant for metrics in which every weight occurs to the first power. The square of a weight is the simplest counterexample. Its expectation contains the variance, which here contributes more than the square of the mean, and the first-order standard deviation is much too small: 3,643, against 11,832 in a sample of 20,000 networks. Estimate the standard deviation from a sample instead:

```julia
using Statistics
samples = [X(MaxEntropyGraphs.Graphs.weights(g)) for g in rand(model, 1000)]
z_X = (X_observed - X_expected) / std(samples)     # about -0.4
```

The observed value is slightly below its expectation. The plug-in estimate combined with `σₓ` would have suggested ``z = +1.4``, with the wrong sign.

!!! warning "Memory footprint"

    `Ĝ`/`σˣ` and `Ŵ`/`σʷ` (with their `set_Ĝ!`/`set_σ!`/`set_Ŵ!`/`set_σʷ!` variants) materialize dense ``N \times N`` matrices, and `σₓ` requires them. This is ``O(N^2)`` memory, intended for small networks. [`metric_sigma`](@ref) needs no matrices for the strengths, the degrees, `ANND_in`, `ANND_out`, the reciprocity and the motifs, see [Without matrices](@ref matrix_free). For other metrics on large networks, use [sampling](../simulated.md).

## Sampling the ensemble
```julia
# generate 10 random weighted directed instances of the ensemble (continuous, exponential weights)
rand(model, 10)
```

## Model comparison
```julia
# compute the AIC of the weighted layer (2N parameters)
AIC(model)
# to compare with the CRWCM, add the binary layer: the two models rest on different topologies
binary = DBCM(MaxEntropyGraphs.Graphs.SimpleDiGraph(G)); solve_model!(binary)
AIC(binary) + AIC(model)
```

## Triadic fluxes
The DCReM is the reciprocity-agnostic benchmark for weighted triadic analysis [[2]](#2): `motif_fluxes(model)` returns the **exact** expected weight circulating on each of the 13 directed 3-node motifs, and `flux_zscores` provides sampling-based significance:

```julia
motif_fluxes(model)            # exact ⟨F₁⟩, …, ⟨F₁₃⟩
flux_zscores(model, n=500)     # sampling-based z-scores of the observed fluxes
```

_References_

```@raw html
<ul>
<li>
<a id="1">[1]</a> 
Parisi, Federica and Squartini, Tiziano and Garlaschelli, Diego. <!--  author(s) --> 
<em>"A faster horse on a safer trail: generalized inference for the efficient reconstruction of weighted networks"</em> <!--  title --> 
New Journal of Physics 22, 2020. <!--  publisher(s) --> 
<a href="https://doi.org/10.1088/1367-2630/ab74a7">https://doi.org/10.1088/1367-2630/ab74a7</a>
</li>
<li>
<a id="2">[2]</a> 
Di Vece, Marzio and Pijpers, Frank P. and Garlaschelli, Diego. <!--  author(s) --> 
<em>"Commodity-specific triads in the Dutch inter-industry production network"</em> <!--  title --> 
Sci Rep 14, 3625 (2024) / arXiv:2305.12179. <!--  publisher(s) --> 
<a href="https://arxiv.org/abs/2305.12179">https://arxiv.org/abs/2305.12179</a>
</li>
<li>
<a id="3">[3]</a> 
Di Vece, Marzio. <!--  author(s) --> 
<em>"NuMeTriS: Null Models for Triadic Structures"</em> <!--  title --> 
<a href="https://github.com/MarsMDK/NuMeTriS">https://github.com/MarsMDK/NuMeTriS</a>
</li>
</ul>
```
