# CReM
## Model description
The Conditional Reconstruction Method (CReM) is a maximum-entropy null model for **weighted, undirected** networks with **continuous, positive** weights. It is a **two-step** model [[1](#1),[2](#2)]:

1. a **binary layer** fixes the topology. The marginal probability of an edge, ``f_{ij} = \langle a_{ij} \rangle``, is supplied by a prior binary model. Here an internally-solved [`UBCM`](@ref) on the degree sequence, so ``f_{ij} = \frac{x_i x_j}{1 + x_i x_j}`` with ``x_i = e^{-\alpha_i}``;
2. a **weighted layer** fixes the strengths. Conditional on an edge existing, the weight is exponentially distributed with rate ``\theta_i + \theta_j``. The parameters ``\theta`` (one per node) are obtained by maximising the generalised log-likelihood [[2]](#2), which averages the conditional log-likelihood of the weights over the binary ensemble (``f_{ij}`` takes the place of ``a^{*}_{ij}``).

Because the binary structure is taken as given, the CReM is easier to solve than the joint [`UECM`](@ref): both the fixed-point and Newton recipes converge well [[1]](#1), and the fixed point is the default.

| Description                    | Formula |
| --------------------------     | :-------------------------------------------------------------------------------- |
| Constraints                    | `` \forall i: \begin{cases} k_{i}(A^{*}) = \sum_{j \ne i} a^{*}_{ij} \\ s_{i}(W^{*}) = \sum_{j \ne i} w^{*}_{ij} \end{cases} ``|
| Hamiltonian                    | `` H(W, \theta) = \sum_{i=1}^{N} \theta_i s_{i}(W)`` |
| $\langle a_{ij} \rangle$       | `` f_{ij} = \frac{x_i x_j}{1 + x_i x_j} \quad (\text{binary/UBCM layer})`` |
| $q(w_{ij} \mid a_{ij}=1)$      | `` (\theta_i + \theta_j)\, e^{-(\theta_i + \theta_j) w} , \quad w > 0`` |
| Generalised log-likelihood     | `` \mathcal{L}(\theta) = -\sum_{i=1}^{N} \theta_i s_{i}(W^{*}) + \sum_{i=1}^{N} \sum_{j=1, j < i}^{N} f_{ij} \ln (\theta_i + \theta_j) ``|
| $\langle w_{ij} \rangle$       | `` \frac{f_{ij}}{\theta_i + \theta_j}`` |
| $\sigma^{*}(X)$                | ``\sqrt{\sum_{i,j} \left( \sigma^{*}[a_{ij}] \frac{\partial X}{\partial a_{ij}}  \right)^{2}_{A = \langle A^{*} \rangle} + \dots }`` |
| $\sigma^{*}[a_{ij}]$           | ``\sqrt{f_{ij} (1 - f_{ij})} ``   |

## Creation
```julia
using Graphs, SimpleWeightedGraphs
using MaxEntropyGraphs

# a weighted, undirected network (here: the symmetrised rhesus macaques grooming network; the CReM
# treats the weights as continuous positive quantities)
G = SimpleWeightedGraph(rhesus_macaques())

# instantiate a CReM model
model = CReM(G)
```

## Obtaining the parameters
```julia
# solve using the default settings (two-step: internal UBCM, then the fixed-point weighted layer)
solve_model!(model)
```

!!! note

    The weighted parameters ``\theta`` are the **direct** exponential rates (they appear as ``\ln(\theta_i + \theta_j)`` in the log-likelihood), so a solution requires ``\theta_i + \theta_j > 0`` for every pair of nodes. The rates may be negative. This is common: a node whose strength is large compared to that of its neighbours has a negative rate. The default `fixedpoint` method therefore works in two steps. It first tries a fast iteration on ``\ln(\theta)``, which can only find positive rates. If that fails, it continues with a block coordinate ascent, combined with Newton steps if the network needs them (they use a matrix with one row and one column per node). `BFGS` and `Newton` are also available and use a `BackTracking` line search to stay inside the feasible region, but they are less reliable if the weights span many orders of magnitude (see `performance/robustness/readme.md` in the repository).

    Every node needs at least one link and a positive strength.

## Expected adjacency and weights
```julia
# expected (binary) adjacency matrix; row sums reproduce the degree sequence
Ĝ(model)

# expected weighted adjacency matrix; row sums reproduce the strength sequence
Ŵ(model)
```

## Expectation and variance
Under the CReM each pair of nodes carries a **two-layer** random variable: the adjacency entry ``a_{ij}`` follows a Bernoulli distribution (the UBCM layer), while the weight ``w_{ij}`` follows a Bernoulli–exponential mixture (no weight without a link, an exponentially distributed weight conditional on a link). The first two moments are:

| Layer                | ``\langle g_{ij} \rangle`` | ``\text{Var}(g_{ij})`` | ``\text{Cov}(g_{ij}, g_{ji})`` |
| -------------------- | :--- | :--- | :--- |
| binary ``(g = a)``   | ``f_{ij} = \frac{x_i x_j}{1 + x_i x_j}`` | ``f_{ij}(1 - f_{ij})`` | ``= \text{Var}(a_{ij})`` (same variable) |
| weighted ``(g = w)`` | ``\frac{f_{ij}}{\theta_i + \theta_j}`` | ``\frac{f_{ij}(2 - f_{ij})}{(\theta_i + \theta_j)^{2}}`` | ``= \text{Var}(w_{ij})`` (same variable) |

The two layers of a pair are correlated as well: ``\text{Cov}(a_{ij}, w_{ij}) = \langle w_{ij} \rangle (1 - f_{ij})``.

!!! note "Variance propagation is per-layer"

    `σₓ` propagates the uncertainty of **one layer at a time** (`layer=:binary`, the default, or `layer=:weighted`); the cross-layer covariance above is documented for reference but not propagated. For a metric that mixes both layers, estimate its variance by sampling the ensemble (`rand(model, n)`). Because the weighted layer is conditional on the binary one, `σʷ`/`set_σʷ!` require both the binary and the conditional parameters; `solve_model!` computes both.

The workflow mirrors that of the binary models: precompute the expected matrices and the entry-wise standard deviations, then propagate them through a metric `X` with `σₓ` (the delta method):

```jldoctest CReM_variance; output = false
using Graphs, SimpleWeightedGraphs
using MaxEntropyGraphs

G = SimpleWeightedGraph(rhesus_macaques())
model = CReM(G)
solve_model!(model)

# precompute the expected values and standard deviations of both layers
set_Ĝ!(model); set_σ!(model)     # binary layer
set_Ŵ!(model); set_σʷ!(model)    # weighted layer
nothing

# output


```

```jldoctest CReM_variance; output = false
# metric: the total weight of the network (a function of the weighted adjacency matrix)
X = W -> sum(W) / 2
# delta-method standard deviation under the null model
# rounded: the fitted parameters are converged to ~1e-8, so later digits are not determined
round(σₓ(model, X, layer=:weighted), digits=4)

# output

108.6428
```

```jldoctest CReM_variance; output = false
# metric: the sum of the squared weights (not a constrained quantity)
X = W -> sum(W .^ 2) / 2
# the plug-in estimate Σ⟨w⟩² is not the expected value of this metric, because ⟨w²⟩ = ⟨w⟩² + σ²[w]
X_plugin = X(model.Ŵ)
X_expected = X_plugin + sum(abs2, model.σʷ) / 2
X_observed = X(Graphs.weights(G))
round.((X_observed, X_plugin, X_expected), digits=1)

# output

(14923.0, 7581.5, 19384.7)
```

The plug-in estimate `X(model.Ŵ)` and `σₓ` are meant for metrics in which every weight occurs to the first power. The square of a weight is the simplest counterexample. Its expectation contains the variance, which here contributes more than the square of the mean, and the first-order standard deviation is much too small: 4,404, against 11,698 in a sample of 20,000 networks. Estimate the standard deviation from a sample instead:

```julia
using Statistics
samples = [X(MaxEntropyGraphs.Graphs.weights(g)) for g in rand(model, 1000)]
z_X = (X_observed - X_expected) / std(samples)     # about -0.4
```

The observed value is slightly below its expectation. The plug-in estimate combined with `σₓ` would have suggested ``z = +1.7``, with the wrong sign.

!!! note "Within-dyad covariance"

    The network is undirected, so ``g_{ij}`` and ``g_{ji}`` denote the **same** random variable: `σₓ` includes the corresponding within-dyad covariance term. The result is therefore consistent between the one-triangle and full-matrix conventions for writing a metric, e.g. ``\sigma_X\left(W \mapsto \sum_{i<j} w_{ij}\right) = \sigma_X\left(W \mapsto \sum_{i,j} w_{ij}\right)/2``.

!!! warning "Memory footprint"

    `Ĝ`/`σˣ` and `Ŵ`/`σʷ` (with their `set_Ĝ!`/`set_σ!`/`set_Ŵ!`/`set_σʷ!` variants) materialize dense ``N \times N`` matrices, and `σₓ` requires them. This is ``O(N^2)`` memory, intended for small networks. [`metric_sigma`](@ref) needs no matrices for the strengths, the degrees, `ANND`, wedges, triangles and squares, see [Without matrices](@ref matrix_free). For other metrics on large networks, use [sampling](../simulated.md).

## Sampling the ensemble
```julia
# generate 10 random weighted instances of the ensemble (continuous, exponential weights)
rand(model, 10)
```

## Model comparison
```julia
# compute the AIC (the conditional CReM has N parameters, one θ per node)
AIC(model)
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
Vallarano, Nicolò and Bruno, Matteo and Marchese, Emiliano and Trapani, Giuseppe and Saracco, Fabio and Cimini, Giulio and Zanon, Mario and Squartini, Tiziano. <!--  author(s) --> 
<em>"Fast and scalable likelihood maximization for Exponential Random Graph Models with local constraints"</em> <!--  title --> 
Scientific Reports 11, 2021. <!--  publisher(s) --> 
<a href="https://doi.org/10.1038/s41598-021-93830-4">https://doi.org/10.1038/s41598-021-93830-4</a>
</li>
</ul>
```
