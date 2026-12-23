# Analytical
The maximum likelihood method can be used to compute the expected value and the standard deviation of any metric that is a (differentiable) function of the adjacency matrix — analytically, without sampling the ensemble. Depending on the underlying model, some details change, but the principle remains. This formalism allows us to compute z-scores and assess which topological properties are consistent with their randomized value within a statistical error, and which deviate significantly from the null model expectation. In the latter case, the observed property cannot be traced back to the constraints, and therefore requires additional explanations or generating mechanisms besides those required in order to explain the constraints themselves [[1](@ref exact_references), [2](@ref exact_references)].

Some topological properties are available in the package by default (e.g. [`ANND`](@ref) and different network motifs), but you can define additional metrics as well. This allows you to obtain both the expected value and the standard deviation of any metric in a standardized way. In the expression of the variance of a topological property ``X``, we find the partial derivatives ``\frac{\partial X}{\partial g_{ij}}``. We leverage Julia's autodiff capabilities to compute these terms: the `gradient_method` keyword argument of [`σₓ`](@ref MaxEntropyGraphs.σₓ(::UBCM, ::Function)) selects the backend (`:ReverseDiff` (default), `:ForwardDiff` or `:Zygote`). Depending on the size of the problem, different autodiff techniques can give different performance results, so you might want to experiment a bit for your own use case. If desired, you can always compute the gradient of a specific metric by hand and implement it yourself as well.

!!! warning "Memory usage"
    This approach requires the complete expected adjacency matrix, its entry-wise standard deviations and the (dense) gradient of the metric, i.e. ``O(N^2)`` memory for a graph with ``N`` nodes. It is therefore not suited for the analysis of very large graphs. For the built-in metrics, [`metric_sigma`](@ref) gives the same results [without matrices](@ref matrix_free). For other metrics, consider the [sampling-based approach](simulated.md).

## Expected value
Let ``\langle G \rangle`` denote the matrix of expected entries ``\langle g_{ij} \rangle``, which is known in closed form for every model in the package (cf. [the moments table](@ref exact_moments) below). Truncating the multidimensional Taylor expansion of ``X`` around ``\langle G \rangle`` after the first-order term gives the *plug-in* estimate (Eq. (A.3) in [[1](@ref exact_references)]):

```math
\langle X \rangle  \approx  X \left( \left< G \right> \right)
```

In the package, `set_Ĝ!(model)` computes and stores ``\langle G \rangle``, after which `X(model.Ĝ)` evaluates the plug-in estimate. For the weighted layer of the two-layer models, `set_Ŵ!(model)` and `model.Ŵ` play the same role.

### [When is the plug-in exact?](@id plugin_exactness)
The estimate ignores the second- and higher-order terms of the expansion. Whether these matter depends on the form of ``X``:

* **Exact** if ``X`` is a polynomial in *independent* entries in which each entry occurs at most to the first power (``X`` is *multilinear*). Examples are the number of links, the degrees and strengths, triangles and squares in an undirected model, and the motifs `M1` to `M13` under the DBCM.
* **Dependent on how ``X`` is written** if a power is hidden in the formula. For a binary entry ``a^2 = a``, so two formulas can agree on every adjacency matrix and still differ on ``\langle G \rangle``. The number of wedges is an example. Written as ``\frac{1}{2}\sum_i k_i (k_i - 1)`` it contains squared entries, and evaluating it on ``\langle G \rangle`` returns the observed number (528 for the karate club). Written as ``\frac{1}{2}\left(\sum_i k_i^2 - \sum_{i,j} a_{ij}^2\right)`` the squares cancel, so the formula is multilinear and gives the exact expectation, 578.3. [`wedges`](@ref) uses the second form.
* **Approximate** for ratios such as [`ANND`](@ref) and for powers of a weight. The first neglected term is ``\frac{1}{2} \sum \sigma^{2}[g_{ij}] \frac{\partial^2 X}{\partial g_{ij}^2}``, summed over the independent entries. For a squared weight this term is the variance itself, ``\left< w^2 \right> = \left< w \right>^2 + \sigma^2[w]``, and in the CReM family it is at least as large as ``\left< w \right>^2``.
* **Not applicable** if ``X`` tests whether an entry is zero, as [`weighted_reciprocity`](@ref) does: expected weights are positive also where the network has no link. Use the method for the model, `weighted_reciprocity(model)`.

Under the RBCM and the CRWCM the two directions of a dyad are dependent, and the expectation of ``a_{ij}a_{ji}`` is ``p^{\leftrightarrow}_{ij}`` instead of ``\left< a_{ij} \right>\left< a_{ji} \right>``. Methods that take the model, such as `motifs(model)`, use the correct probabilities. `X(model.Ĝ)` cannot.

## Variance
Propagating the fluctuations of the matrix entries through the same first-order expansion (the *delta method*, Eq. (B.16) in [[1](@ref exact_references)]) yields the variance of a topological property ``X``:

```math
\sigma ^{2} \left[ X \right] = \sum_{i,j} \sum_{t,s} \sigma \left[g_{ij}, g_{ts} \right] \left(  \frac{\partial X}{\partial g_{ij}} \frac{\partial X}{\partial g_{ts}}  \right)_{G = \left< G \right>}
```

where

```math
\sigma \left[ g_{ij}, g_{ts} \right] = \left< g_{ij}g_{ts}\right> - \left< g_{ij}\right>\left< g_{ts}\right>
```

For all models in this package, entries belonging to *different* node pairs are statistically independent, so every covariance between distinct dyads vanishes. Only the within-dyad terms survive, and the double sum collapses to a single sum over ordered pairs ``(i,j)``:

```math
\sigma ^{2} \left[ X \right] = \sum_{i,j} \left[ \left( \sigma \left[ g_{ij} \right] \frac{\partial X}{\partial g_{ij}} \right)^{2} + \sigma \left[ g_{ij}, g_{ji} \right] \frac{\partial X}{\partial g_{ij}} \frac{\partial X}{\partial g_{ji}} \right]_{G = \left< G \right>}
```

This is exactly the quantity computed by `σₓ(model, X)`: `set_σ!(model)` stores the entry-wise standard deviations ``\sigma[g_{ij}]``, autodiff supplies the gradient of ``X`` evaluated at ``\langle G \rangle``, and the model supplies the within-dyad covariance ``\sigma[g_{ij}, g_{ji}]``. Using the appropriate model-specific expressions (cf. [the moments table](@ref exact_moments) below), this gives the first-order estimate of the variance. Its accuracy is discussed [below](@ref delta_accuracy).

### Undirected networks and the within-dyad term
For an undirected model the matrix entries ``g_{ij}`` and ``g_{ji}`` denote the *same* random variable, so the within-dyad covariance equals the variance: ``\sigma[g_{ij}, g_{ji}] = \sigma^{2}[g_{ij}]``. The package includes this cross-term in the error propagation, which makes the result independent of the matrix convention: whether the metric reads one triangle of the matrix or the full symmetric matrix, the fluctuations are propagated consistently. (This does not cover a formula with ``a_{ij}^2`` instead of ``a_{ij}``, cf. [the previous section](@ref plugin_exactness).) For example, counting every dyad twice simply doubles both the expected value and the standard deviation:

```math
\sigma_{X}\left( A \mapsto \sum_{i,j} a_{ij} \right) = 2\, \sigma_{X}\left( A \mapsto \sum_{i<j} a_{ij} \right)
```

For the other model families the within-dyad term takes a different form:
* the directed models with independent entries ([`DBCM`](@ref MaxEntropyGraphs.DBCM), [`DCReM`](@ref MaxEntropyGraphs.DCReM)) and the bipartite [`BiCM`](@ref MaxEntropyGraphs.BiCM) and [`DBiCM`](@ref MaxEntropyGraphs.DBiCM) have ``\sigma[g_{ij}, g_{ji}] = 0`` (for the BiCM the biadjacency matrix is rectangular and every entry is a distinct, independent variable), so the formula reduces to the familiar sum of squares;
* the reciprocal models ([`RBCM`](@ref MaxEntropyGraphs.RBCM), [`CRWCM`](@ref MaxEntropyGraphs.CRWCM)) draw both directions of a dyad *jointly*, so ``g_{ij}`` and ``g_{ji}`` are correlated through the reciprocity constraint; `σₓ` includes the corresponding dyadic covariance. For metrics that contain products ``a_{ij}a_{ji}`` this is not sufficient, see [the next section](@ref delta_accuracy).

### [Accuracy of the first-order variance](@id delta_accuracy)
For a multilinear metric in independent entries, the complete variance is a sum of non-negative terms, one for every non-empty set ``S`` of entries:

```math
\sigma^{2}\left[X\right] = \sum_{S \neq \emptyset} \left( \frac{\partial^{|S|} X}{\prod_{e \in S} \partial g_e} \right)^{2}_{G = \left< G \right>} \prod_{e \in S} \sigma^{2}\left[ g_e \right]
```

`σₓ` keeps the terms with ``|S| = 1``. For these metrics it is therefore a **lower bound**: the standard deviation is never overestimated, and a z-score based on it is never too small in absolute value. The gap is not restricted to rare patterns. It grows when the links that form a pattern have small probabilities, also if the expected count is not small. [The motif example](@ref Motif_analytical) contains a motif with an expected count of 10.6 for which `σₓ` returns less than half of the standard deviation.

In other cases `σₓ` can be wrong in both directions:
* **Reciprocated links and motifs under the RBCM and the CRWCM.** `σₓ` differentiates with respect to ``a_{ij}`` and evaluates products ``a_{ij}a_{ji}`` as ``\left< a_{ij} \right>\left< a_{ji} \right>``. For the rhesus macaques network the results lie between 0.3 and 6 times the correct value.
* **Powers of a single weight.** For the sum of the squared weights under the CReM (same network), `σₓ` returns 4,404 and a sample of 20,000 networks 11,698.

For reciprocated links, wedges, triangles and motifs, `metric_sigma(model, X, method=:exact)` returns the [exact standard deviation](@ref matrix_free). In the other cases, and whenever a z-score is close to the threshold you use, estimate the error with [`taylor_error`](@ref) (next section) or check the result with [a sample](simulated.md).

### [How large is the error?](@id taylor_error_section)
The analytical method uses the Taylor series of ``X`` around the expected matrix, cut off after the first order:

```math
X(G) = \underbrace{X\left(\left<G\right>\right)}_{\text{plug-in value}} + \underbrace{\sum_{i,j} \frac{\partial X}{\partial g_{ij}} \left(g_{ij} - \left<g_{ij}\right>\right)}_{L,\ \text{first order}} + \underbrace{R(G)}_{\text{all higher orders}}
```

The remainder ``R`` causes both errors: ``\left<X\right> - X(\left<G\right>) = \left<R\right>``, and ``\sigma[X]`` differs from ``\sigma[L]``, which is the result of `σₓ`. [`taylor_error`](@ref) estimates both:

```julia
model = UBCM(MaxEntropyGraphs.Graphs.smallgraph(:karate))
solve_model!(model); set_Ĝ!(model); set_σ!(model)
taylor_error(model, A -> ANND(A, 12))
# (plugin = 10.07, bias = -2.6 ± 0.2, σ_delta = 5.46, σ = 6.8 ± 0.1), abbreviated
```

It draws networks (1,000 by default) and evaluates ``X`` and ``L`` for each of them. The mean of ``L`` is zero and its variance is known from the model. This makes ``L`` a *control variate*: with the regression slope ``\beta`` of ``X`` on ``L`` and the residuals ``r``, the estimates are

```math
\left<X\right> \approx \overline{X} - \beta \overline{L}, \qquad \sigma^{2}[X] \approx s_{r}^{2} + \beta^{2} \sigma^{2}[L]
```

Only the part of ``X`` that is not linear has to be learned from the sample. If ``L`` explains less than half of the variance of ``X``, the second formula has no advantage, and `σ` is the standard deviation of the sample. If the variance of ``L`` in the sample differs from its known value, the sample misses rare networks that matter for ``L``. The function then gives a warning and returns the results of an ordinary sample.

The table compares the first order and the corrected values (from 2,000 networks) with a sample of 20,000 networks. All values are mean ± standard deviation of the metric:

| Metric | Model, network | First order | Corrected | Large sample |
|:--- |:--- | ---:| ---:| ---:|
| `ANND` of node 12 (degree 1) | UBCM, karate club | 10.07 ± 5.46 | 7.31 ± 6.77 | 7.30 ± 6.82 |
| `squares` | UBCM, karate club | 45.6 ± 15.0 | 45.9 ± 20.3 | 46.0 ± 20.3 |
| `reciprocity` | DBCM, Maspalomas | 0.112 ± 0.032 | 0.111 ± 0.045 | 0.110 ± 0.045 |
| `reciprocity` | RBCM, rhesus macaques | 0.563 ± 0.045 | 0.756 ± 0.041 | 0.756 ± 0.041 |
| triples of persons with a common club (``V_3``) | BiCM, corporate club | 1,794 ± 405 | 1,962 ± 412 | 1,961 ± 414 |
| sum of the squared weights | CReM, rhesus macaques | 7,581 ± 4,404 | 19,220 ± 10,760 | 19,410 ± 11,700 |

If ``X`` is almost linear, the estimate is much more precise than an ordinary sample of the same size. For the ``V_3`` motif of the table, an ordinary sample needs 24 times as many networks for the same precision of the mean. If the linear part explains little, as for `M9` under the RBCM, the estimate is as precise as that of an ordinary sample, and a warning tells that the first-order result has no value for this metric.

The first row of the table needs an explanation. In 35 % of the networks, node 12 has no link, and its `ANND` is then set to 0. This causes the negative bias: in the other networks, the mean is 11.2.

With `method=:second_order`, the function only adds the second order of the series. It draws no networks, and it is exact on average for metrics that are sums of products of two independent entries. In other cases it can mislead. For the `ANND` of node 12 it returns a bias of about +1.2, whereas the true one is -2.8: a series around the expected matrix does not see the jump to 0 for a node without links. For metrics with squares of entries or degrees, `σ` can be much too small, because the squared deviation of a single dyad is left out. Use this method as a quick check, not as a correction.

The two functions complement each other. `metric_sigma(model, X, method=:exact)` is exact and handles large networks, but only knows [a list of metrics](@ref metric_sigma). For the motifs of the bipartite models, such as ``V_3`` in the table, [`Vn_sigma`](@ref) is exact. `taylor_error` accepts any differentiable metric and needs the matrices with ``N^2`` entries.

## [Without matrices](@id matrix_free)
`σₓ` works for any differentiable metric, but it needs matrices with ``N^2`` entries. For the built-in metrics, [`metric_mean`](@ref), [`metric_sigma`](@ref) and [`metric_zscore`](@ref) only need a solved model:

```jldoctest matrix_free_demo
using MaxEntropyGraphs
model = UBCM(MaxEntropyGraphs.Graphs.smallgraph(:karate));
solve_model!(model);
# expected number of triangles, first-order and exact standard deviation
round.((metric_mean(model, triangles), metric_sigma(model, triangles), metric_sigma(model, triangles, method=:exact)), digits=3)

# output

(52.849, 12.741, 13.712)
```

This rests on two properties of the models:
* **Nodes with the same constraints are interchangeable.** The derivative of the number of triangles with respect to ``a_{ij}``, for example, only depends on the degrees of ``i`` and ``j``. A sum over ``N`` nodes becomes a sum over the ``U`` distinct degrees, weighted by the number of nodes ``f_c`` with each degree. Nodes that already occur in the term do not count again, so for a pair of nodes with degrees ``a`` and ``b`` the weight is ``f_c - \delta_{ca} - \delta_{cb}``:

```math
\frac{\partial X}{\partial a_{ij}} = \sum_{k \ne i,j} p_{ik} p_{kj} = \sum_{c=1}^{U} \left( f_c - \delta_{ca} - \delta_{cb} \right) p_{ac}\, p_{cb}
```

* **Dyads are independent.** Two different triples of nodes have at most one dyad in common. The exact variance of a count over triples then consists of the first-order term and a sum over single triples that is never negative:

```math
\sigma^{2}[X] = \underbrace{\sum_{d} \mathrm{Var}\left[\, E[X \mid s_d] \,\right]}_{\text{first order}} + \sum_{t} \left( \mathrm{Var}[I_t] - \sum_{d \in t} \mathrm{Var}\left[\, E[I_t \mid s_d] \,\right] \right)
```

  Here ``s_d`` is the state of dyad ``d`` (for a directed network: a link in one direction, in the other direction, in both, or none) and ``I_t`` indicates whether triple ``t`` forms the pattern.

With `method=:delta` (the default), `metric_sigma` returns a first-order approximation:

- Undirected models: the first-order term above. It is equal to the result of `σₓ`.
- Directed models with independent directions (DBCM, DECM, DCReM and DBiCM): the result of `σₓ`, which linearises in ``a_{ij}`` and in ``a_{ji}`` separately. For a metric that contains the product ``a_{ij}a_{ji}``, such as the number of reciprocated links and several motifs, this is less than the first-order term above. `method=:exact` contains the complete term.
- RBCM and CRWCM: the first-order term above, with the probabilities of the dyad states. It differs from `σₓ`, and it removes the error [described above](@ref delta_accuracy). For `M13` in the rhesus macaques network, `σₓ` returns 56.3, `metric_sigma` 69.3, and the exact value is 72.7.

For a metric that is not built in, you can supply the derivatives. As for `σₓ`, the entries ``(i,j)`` and ``(j,i)`` of an undirected model count separately:

```jldoctest matrix_free_demo
# number of links between the first ten nodes: A -> sum(A[1:10, 1:10]) / 2
∂X(i, j) = (i <= 10 && j <= 10) ? 1/2 : 0.0
round(metric_sigma(model, gradient=∂X), digits=4)

# output

2.5831
```

The [list of metrics](@ref metric_sigma) is part of the documentation of `metric_sigma`. The [performance page](performance.md) contains computation times.

## [Model-specific moments](@id exact_moments)
The table below lists, for each model (and each layer of the two-layer models), the distribution of a matrix entry ``g_{ij}``, its expected value, its variance and the within-dyad covariance used by `σₓ`. For the undirected models "``= \sigma^2[g_{ij}]``" indicates that the covariance equals the variance because ``g_{ij}`` and ``g_{ji}`` are the same variable.

| Model (layer) | distribution of ``g_{ij}`` | ``\left< g_{ij} \right>`` | ``\sigma^{2}[g_{ij}]`` | ``\sigma[g_{ij}, g_{ji}]`` |
|:--- |:--- |:--- |:--- |:--- |
| UBCM | Bernoulli | ``p_{ij}=\frac{x_ix_j}{1+x_ix_j}`` | ``p_{ij}(1-p_{ij})`` | ``= \sigma^2[g_{ij}]`` |
| DBCM | Bernoulli | ``p_{ij}=\frac{x_iy_j}{1+x_iy_j}`` | ``p_{ij}(1-p_{ij})`` | ``0`` |
| RBCM | 4-state dyad | ``\left< a_{ij} \right>=\frac{x_iy_j+z_iz_j}{D_{ij}}`` | ``\left< a_{ij} \right>(1-\left< a_{ij} \right>)`` | ``p^{\leftrightarrow}_{ij}-\left< a_{ij} \right>\left< a_{ji} \right>`` |
| BiCM (biadjacency) | Bernoulli | ``p_{i\alpha}=\frac{x_iy_\alpha}{1+x_iy_\alpha}`` | ``p_{i\alpha}(1-p_{i\alpha})`` | n/a (independent entries) |
| DBiCM (biadjacency, per channel) | Bernoulli | ``p^{\pm}_{i\alpha}`` (see [`DBiCM`](@ref MaxEntropyGraphs.DBiCM)) | ``p^{\pm}_{i\alpha}(1-p^{\pm}_{i\alpha})`` | ``0`` — the two channels are independent |
| UECM (binary) | Bernoulli | ``p_{ij}=\frac{xy}{1-y+xy}`` | ``p_{ij}(1-p_{ij})`` | ``= \sigma^2[g_{ij}]`` |
| UECM (weighted) | Bernoulli–geometric | ``\left< w_{ij} \right>=\frac{p_{ij}}{1-y}`` | ``\frac{p_{ij}(1+y-p_{ij})}{(1-y)^{2}}`` | ``= \sigma^2[g_{ij}]`` |
| CReM (binary) | Bernoulli | ``f_{ij}=\frac{x_ix_j}{1+x_ix_j}`` | ``f_{ij}(1-f_{ij})`` | ``= \sigma^2[g_{ij}]`` |
| CReM (weighted) | Bernoulli–exponential | ``\left< w_{ij} \right>=\frac{f_{ij}}{\theta_i+\theta_j}`` | ``\frac{f_{ij}(2-f_{ij})}{(\theta_i+\theta_j)^{2}}`` | ``= \sigma^2[g_{ij}]`` |
| DCReM (binary) | Bernoulli | ``f_{ij}=\frac{x_iy_j}{1+x_iy_j}`` | ``f_{ij}(1-f_{ij})`` | ``0`` |
| DCReM (weighted) | Bernoulli–exponential | ``\left< w_{ij} \right>=\frac{f_{ij}}{\theta^{o}_i+\theta^{i}_j}`` | ``\frac{f_{ij}(2-f_{ij})}{(\theta^{o}_i+\theta^{i}_j)^{2}}`` | ``0`` |
| CRWCM (binary) | 4-state dyad (as RBCM) | ``\left< a_{ij} \right>=\frac{x_iy_j+z_iz_j}{D_{ij}}`` | ``\left< a_{ij} \right>(1-\left< a_{ij} \right>)`` | ``p^{\leftrightarrow}_{ij}-\left< a_{ij} \right>\left< a_{ji} \right>`` |
| CRWCM (weighted) | 3-channel exponential mixture | ``\left< w_{ij} \right>=\frac{f^{\rightarrow}_{ij}}{r^{\rightarrow}_{ij}}+\frac{f^{\leftrightarrow}_{ij}}{r^{\leftrightarrow}_{ij}}`` | ``\frac{2f^{\rightarrow}_{ij}}{(r^{\rightarrow}_{ij})^{2}}+\frac{2f^{\leftrightarrow}_{ij}}{(r^{\leftrightarrow}_{ij})^{2}}-\left< w_{ij} \right>^{2}`` | ``\frac{f^{\leftrightarrow}_{ij}}{r^{\leftrightarrow}_{ij}\, r^{\leftrightarrow}_{ji}}-\left< w_{ij} \right>\left< w_{ji} \right>`` |

Notation (see the individual model pages for the full definitions):
* ``x_i``, ``y_i``, ``z_i`` denote the exponentiated Lagrange multipliers of the respective models; for the UECM ``x = x_ix_j`` and ``y = y_iy_j``;
* for the reciprocal models ``D_{ij} = 1 + x_iy_j + x_jy_i + z_iz_j`` and ``p^{\leftrightarrow}_{ij} = \frac{z_iz_j}{D_{ij}}`` is the probability of a reciprocated dyad;
* for the CReM family ``\theta`` denotes the conditional exponential rates (``\theta^{o}``/``\theta^{i}`` for the out/in rates of the DCReM);
* for the CRWCM ``f^{\rightarrow}_{ij}`` (``f^{\leftrightarrow}_{ij}``) is the probability of a single (reciprocated) link and ``r^{\rightarrow}_{ij} = \theta^{\rightarrow}_i + \theta^{\leftarrow}_j``, ``r^{\leftrightarrow}_{ij} = \theta^{\leftrightarrow,o}_i + \theta^{\leftrightarrow,i}_j`` are the associated exponential rates.

### Layers of the two-layer models
For the two-layer models (UECM, CReM, DCReM, CRWCM), `σₓ` accepts a `layer` keyword argument:
* `σₓ(model, X)` or `σₓ(model, X, layer=:binary)` treats `X` as a function of the *adjacency* matrix and requires `set_Ĝ!(model)` and `set_σ!(model)`;
* `σₓ(model, X, layer=:weighted)` treats `X` as a function of the *weight* matrix and requires `set_Ŵ!(model)` and `set_σʷ!(model)`.

!!! note "Cross-layer covariance"
    Within a node pair the binary entry and the weight are correlated: ``\sigma[a_{ij}, w_{ij}] = \left< w_{ij} \right>(1 - p_{ij})`` (there is no weight without a link). This cross-layer covariance is documented here for completeness, but it is *not* propagated by `σₓ`, which works per layer. For a metric that mixes binary and weighted quantities, use the [sampling-based approach](simulated.md) instead.

## Examples
Some examples using built-in functions of the package are listed below:
* [Assortativity in the UBCM](@ref Assortativity_analytical)
* [Motif significance in the DBCM](@ref Motif_analytical)
* [Significance of V-motifs and projection in the BiCM](@ref BiCM_Vmotifs_analytical)

### [Assortativity in the UBCM](@id Assortativity_analytical)
Let us consider the UBCM applied to the Zachary Karate Club network. We want to analyze if the assortativity of each node (measured by its ANND) is statistically significant from what one would expect under the null model.

First, we define the network and the associated UBCM model.
```jldoctest UBCM_z_demo
using Graphs
using MaxEntropyGraphs

# define the network
G = MaxEntropyGraphs.Graphs.SimpleGraphs.smallgraph(:karate)
# generate a UBCM model from the karate club network
model = UBCM(G);
# compute the maximum likelihood parameters
solve_model!(model);
# compute and set the expected adjacency matrix
set_Ĝ!(model);
# compute and set the standard deviation of the adjacency matrix
set_σ!(model);
nothing

# output


```

Now we can define our specific metric. Before computing the z-score for all nodes, we illustrate the process for a single node. We use `X` as variable name for our metric. Defining methods for `X` in such a way that it can work
with both an `AbstractArray` and an `AbstractGraph` is recommended, but not necessary.
```jldoctest UBCM_z_demo
# We consider the ANND of node 1 as our metric
node_id = 1
X = A -> ANND(A, node_id, check_dimensions=false, check_directed=false);
# Expected value under the null model
X_expected = X(model.Ĝ)
# Expected standard deviation under the null model
X_std = σₓ(model, X)
# Observed value (using the underlying network)
X_observed = X(model.G)
# compute z-score
z_X = (X_observed - X_expected) / X_std

# output

-1.6289646436441225
```

In the same way, we can compute the z-score for every node:
```jldoctest UBCM_z_demo
# Observed value
ANND_obs = [ANND(G, i) for i in vertices(G)]
# Expected values
ANND_exp = [ANND(model.Ĝ, i) for i in vertices(G)]
# Standard deviation
ANND_std = [σₓ(model, A -> ANND(A, i, check_dimensions=false, check_directed=false)) for i in vertices(G)]
# Z-score
Z_ANND = (ANND_obs - ANND_exp) ./ ANND_std

# output

34-element Vector{Float64}:
 -1.6289646436441225
 -1.053660062962129
 -0.1729140902358404
 -0.2745008132148558
 -0.5514938959670105
 -1.0938255625612319
 -1.0938255625612325
  0.5584124741043061
  1.5745559084120984
  1.0315044121643198
  ⋮
 -1.5807614460636297
  0.224928239079853
 -0.06117678964527059
  0.5921367152514553
  0.04208808764632542
  0.7649422286874977
  0.4598931201169171
 -1.2585480308297787
 -2.2346220475416696
```

!!! note "The expected ANND is an approximation"
    There are two reasons:
    - The degree in the denominator fluctuates as well. This matters most for nodes with a small degree. Node 12 has a single link, and in many sampled networks none at all, in which case its ANND is 0. Its sampled mean lies 2.8 below the plug-in value.
    - The numerator ``\sum_j a_{ij} k_j`` contains a hidden square: the degree of a neighbour ``j`` includes the link back to ``i``. The plug-in value is therefore too low by ``\sigma^2[k_i] / \left<k_i\right>``. For nodes with many links this is the main error. For node 1 the plug-in value is 5.42, the value without the square is 5.86, and the mean of 20,000 sampled networks is 5.91. The z-score of this node is about -2.1 when it is computed from the sample, instead of -1.6.

    [`taylor_error`](@ref) estimates the total error for a node.

Because the UBCM is undirected, `σₓ` includes the within-dyad covariance term (cf. [Undirected networks and the within-dyad term](@ref)), so the result does not depend on whether a metric reads one triangle of the matrix or the full symmetric matrix. We can verify the factor-two relation from above explicitly:
```jldoctest UBCM_z_demo
# metric written on the full (symmetric) matrix: every dyad counted twice
X_full = A -> sum(A)
# the same metric written on the strict upper triangle: every dyad counted once
X_triangle = A -> sum(A[i,j] for j in axes(A,2) for i in 1:j-1)
# the standard deviations scale with the same double-counting factor as the metric itself
# (rounded: the identity is exact in theory and holds to floating-point precision in practice)
round(σₓ(model, X_full) / σₓ(model, X_triangle), digits=10)

# output

2.0
```

### [Motif significance in the DBCM](@id Motif_analytical)
Let us consider the DBCM applied to the Chesapeake Bay foodweb. We want to analyze if any of the different network motifs is statistically significant of what one would expect under the null model.

First, we define the network and the associated DBCM model.
```jldoctest DBCM_z_demo
using Graphs
using MaxEntropyGraphs

# define the network
G = chesapeakebay()
# this food web contains one self-loop, which the null models do not describe
# (the constructors drop self-loops with a warning; here we remove it ourselves)
rem_edge!(G, 19, 19)
# extract its adjacency matrix
A = adjacency_matrix(G)
# generate a DBCM model from the Chesapeake Bay foodweb
model = DBCM(G);
# compute the maximum likelihood parameters
solve_model!(model);
# compute and set the expected adjacency matrix
set_Ĝ!(model);
# compute and set the standard deviation of the adjacency matrix
set_σ!(model);
nothing

# output


```

We want to know the values of `M1`, ..., `M13`. These are network-wide measures.
```jldoctest DBCM_z_demo
# compute the observed motif counts
motifs_observed = [@eval begin $(f)(A) end for f in MaxEntropyGraphs.directed_graph_motif_function_names];
# Expected value under the null model
motifs_expected = [@eval begin $(f)(model) end for f in MaxEntropyGraphs.directed_graph_motif_function_names];
# Expected standard deviation under the null model
motifs_std = [@eval begin  σₓ(model, $(f), gradient_method=:ForwardDiff) end for f in MaxEntropyGraphs.directed_graph_motif_function_names];
# compute the z-score
motifs_z = (motifs_observed .- motifs_expected) ./ motifs_std
round.(motifs_z, digits=3)

# output

13-element Vector{Float64}:
 -0.02
  0.567
 -0.489
 -0.331
 -1.996
  0.092
  1.106
 -0.808
 -3.116
  1.42
  0.972
  5.199
 -0.799
```

The expected values are exact for the DBCM, the standard deviations are [lower bounds](@ref delta_accuracy). [`metric_sigma`](@ref) can compute the exact standard deviations. It does not need `set_Ĝ!` and `set_σ!`:
```jldoctest DBCM_z_demo
round.(metric_zscore(model, motifs, method=:exact), digits=3)

# output

13-element Vector{Float64}:
 -0.019
  0.44
 -0.325
 -0.326
 -1.799
  0.06
  0.932
 -0.439
 -1.446
  1.113
  0.765
  3.27
 -0.179
```

The motifs with the largest z-scores show why this matters. The last column is the standard deviation in a sample of 20,000 networks:

| Motif | observed | expected | `σₓ` | z | exact ``\sigma`` | exact z | sampled ``\sigma`` |
|:--- | ---:| ---:| ---:| ---:| ---:| ---:| ---:|
| `M9`  | 0 | 10.55 | 3.39 | -3.12 | 7.30 | -1.45 | 7.28 |
| `M12` | 6 | 1.10  | 0.94 | 5.20  | 1.50 | 3.27  | 1.52 |
| `M13` | 0 | 0.20  | 0.26 | -0.80 | 1.15 | -0.18 | 1.14 |

With the first-order standard deviation, `M9` has ``|z| > 3``. With the exact one it has not. `M12` remains unusual, although less so.

!!! warning "The parameters are fitted to the same network"
    The usual limits for a z-score, such as ``|z| > 2``, assume that the parameters of the model are known. Here they are estimated from the network that is tested. This changes the distribution of the z-score under the null model: its mean is no longer zero, and it is usually narrower. To take this into account, repeat the complete analysis, including the fit, for networks sampled from the fitted model (a *parametric bootstrap*):

    ```julia
    z = metric_zscore(model, M9, method=:exact)          # -1.45
    z_null = map(rand(model, 10_000)) do g
        m = DBCM(g)
        solve_model!(m)
        metric_zscore(m, M9, method=:exact)
    end
    (count(<=(z), z_null) + 1) / (length(z_null) + 1)     # about 0.0015
    ```

    ``z = -1.45`` seems harmless, but only about 15 in 10,000 networks have such a low z-score. About 7 % of the sampled networks have no `M9` either. Their own fit expects 6 on average, however, and not 10.55, so their z-score is closer to zero. After a correction for 13 motifs and two sides, the p-value is about 0.04: a borderline case. The shift can also make a z-score look too large: in a network with 10,000 nodes and strong hubs, networks sampled from the null model itself had a mean ``z`` of -2.7 for the number of triangles.

!!! note "What is counted"
    The motif functions count ordered triples of nodes, so an occurrence is counted once for every symmetry of the pattern. A fully reciprocated triangle contributes 6 to `M13`: the expected value of 0.20 stands for 0.034 triangles, and only 3 % of the sampled networks contain one. The factors for all motifs are listed in the documentation of [`motifs`](@ref). They cancel in a z-score.

!!! warning "Self-loops"
    Up to v0.8.1 this example kept the self-loop of the food web and reported ``z = 13.3`` for `M13`. The network does not contain a single reciprocated triangle: the count came entirely from the self-loop. Since v0.9.0 the constructors remove self-loops and the motif functions ignore the diagonal.

### [Significance of V-motifs and projection in the BiCM](@id BiCM_Vmotifs_analytical)
Let us consider the BiCM applied to the [corporate club membership network](http://konect.cc/networks/brunson_club-membership/). This bipartite network is composed of 25 persons and 15 social organizations. An edge between a person and a social organization shows that the person is a member. We want to obtain the projection of this network on both the person and the social organization layer. We also want to determine if any of these connections in the projected networks are statistically significant under the BiCM null model. This is done by evaluating if the number of organizations that two users have in common is more than what one would expect under the null model.

First, we define the network and the associated BiCM model.
```jldoctest BiCM_projection_demo
using MaxEntropyGraphs
using Graphs

# define the network
G = corporateclub();
# project the model on its layers
G_persons, G_organizations = project(G, layer=:bottom), project(G, layer=:top);
# generate a BiCM from the corporate club network
model = BiCM(G);
# compute the maximum likelihood parameters
solve_model!(model);
# determine the validated projected networks
G_persons_validated, G_organizations_validated = project(model, layer=:bottom), project(model, layer=:top);
# check the number of (validated) edges in both networks
(ne(G_persons),ne(G_persons_validated)),(ne(G_organizations), ne(G_organizations_validated))

# output

((259, 0), (66, 0))
```
We can observe that no links were found to be statistically significant, using the default settings, i.e. a significance threshold of ``\alpha=0.05`` and the [Benjamini Hochberg](https://en.wikipedia.org/wiki/False_discovery_rate) procedure from MultipleTesting to correct for multiple testing. These can be modified if required. The correction accounts for all pairs of nodes in the layer (300 pairs of persons), including the pairs without a common organization.

The next example contains a pattern to find. Every person is a member of four organizations, chosen such that two persons share at most one of them. Two persons then join the same eight organizations:

```jldoctest BiCM_projection_demo
# 30 persons (nodes 1 to 30) and 60 organizations (nodes 31 to 90)
G = SimpleGraph(90)
for person in 1:30, offset in (0, 1, 4, 13)
    add_edge!(G, person, 30 + mod1(2 * person + offset, 60))
end
# persons 1 and 2 join organizations 1 to 8
for person in (1, 2), organization in 1:8
    add_edge!(G, person, 30 + organization)
end
model = BiCM(G);
solve_model!(model);
# number of pairs that share an organization, and the pairs that are validated
ne(project(G, layer=:bottom)), collect(edges(project(model, layer=:bottom)))

# output

(71, Graphs.SimpleGraphs.SimpleEdge{Int64}[Edge 1 => 2])
```

Beyond the pairwise V-motifs underlying the projection, the analytical machinery also covers the higher-order ``V_n``-motifs (``n`` nodes of one layer sharing a common neighbor in the other layer): [`Vn_motifs`](@ref), [`Vn_sigma`](@ref) and [`Vn_zscore`](@ref) provide the observed counts, expected values, standard deviations and z-scores under the BiCM, with both an exact and a delta-method backend (see [the BiCM model page](models/BiCM.md) for an example).

## [References](@id exact_references)

```@raw html
<ul>
<li>
<a id="1">[1]</a> 
Squartini, Tiziano and Garlaschelli, Diego. <!--  author(s) --> 
<em>"Maximum-Entropy Networks: Pattern Detection, Network Reconstruction and Graph Combinatorics"</em> <!--  title --> 
Springer-Verlag GmbH; 1st ed. 2017 edition (25 Dec. 2017). <!--  publisher(s) --> 
<a href="https://link.springer.com/book/10.1007/978-3-319-69438-2">https://link.springer.com/book/10.1007/978-3-319-69438-2</a>
</li>
</ul>

<ul>
<li>
<a id="2">[2]</a> 
Squartini, Tiziano and Garlaschelli, Diego. <!--  author(s) --> 
<em>"Analytical maximum-likelihood method to detect patterns in real networks"</em> <!--  title --> 
New Journal of Physics 13, 083001, 2011. <!--  publisher(s) --> 
<a href="https://doi.org/10.1088/1367-2630/13/8/083001">https://doi.org/10.1088/1367-2630/13/8/083001</a>
</li>
</ul>
```
