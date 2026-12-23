# MaxEntropyGraphs.jl


# Overview
The goal of the *MaxEntropyGraphs.jl* package is to group the various maximum-entropy null models for network randomization and make them available to the Julia community in a single package. This work was in part inspired by the [Maximum Entropy Hub](https://meh.imtlucca.it), but unlike the latter, this package works in an integrated way with the existing Julia ecosystem for handling graphs, optimization tools and numerical solvers and groups all models in a single framework.

The package provides the following functionalities:
* Computing the likelihood maximizing parameters for a broad set of network models (cf. `Models` section of the documentation).
* Sampling of networks from a network ensemble once the parameters have been computed.
* Analytically computing ensemble averages and their standard deviations for every model, with an estimate of the error of this approximation. For the built-in metrics, large networks do not need any matrix.
* Running motif based analysis for directed and bipartite networks.
* Bipartite network projections with statistical significance analysis.

Each network model can be solved in different ways, and the default method is a good first choice. Some networks have no finite solution or are hard to solve. The package then gives a warning or an error, usually with [the cause](./models.md).

The theory behind the models is explained in the [syllabus](./syllabus.md), with worked examples and exercises. Common usage for each model is given in the [Models](./models.md) section. For additional use cases, check the specific model page or the API reference.

*Note:* in alignment with the underlying theoretical framework, the graphs in the ensemble all have exactly the same number of nodes as the original network.

# Installation
Assuming that you already have Julia correctly installed, installation is straightforward. 
It suffices to import MaxEntropyGraphs.jl in the standard way:
```julia
using Pkg
Pkg.add("MaxEntropyGraphs")
```
or enter the Pkg mode by hitting ```]```, and then run the following command:
```Julia
pkg> add MaxEntropyGraphs
```

# The maximum entropy principle for networks
The maximum entropy principle is a general principle in statistical mechanics that states that, given a set of constraints on a system, the probability distribution that maximizes the entropy subject to those constraints is the one that should be used to describe the system. The maximum entropy principle provides a way of constructing null models that are as unbiased or as uncertain as possible, subject to the available information, and that can be used to make statistical inferences about the underlying processes that generate the observed networks.

When applied to networks, we can use this principle for the construction of an ensemble of random graphs with given constraints. This in turn allows different applications such as the detection of statistically significant structural patterns, the reconstruction of networks from partial empirical information and the sampling of graphs with specified topological properties.  

The idea is to specify a set of constraints that capture some of the structural features of the network, such as the degree sequence, the clustering coefficient, or the degree-degree correlations, and then to generate random networks that satisfy those constraints while being as unbiased or as uncertain as possible with respect to other structural features. The resulting null models can be used to test whether the observed structural features of a real-world network are statistically significant or whether they can be explained by chance alone. 
The principle and its applications are explained in detail in [[1]](#1). Mathematically speaking, we want to maximize the Shannon entropy $S$ for the canonical ensemble $\mathcal{G}$ of graphs $G$:

```math
\mathcal{S} = - \sum_{G \in \mathcal{G}} P(G) \ln P(G) \text{ with } \sum_{G \in \mathcal{G}} P(G) = 1
```

under a given set of constraints 

```math
C(G)
```

We thus consider an ensemble of graphs $\mathcal{G}$ constrained by $C(G)$, where $C(G)$ is based on an observed network $G^{*}$ with its adjacency matrix $A^{*}$. 
The constraints are imposed on average (canonical ensemble), i.e. $\langle C \rangle = C^{*}$, which in terms of the probability of the ensemble leads to the following:

```math
\langle C \rangle = \sum_{G \in \mathcal{G}} C(G) P(G) = C^{*}
```

This optimization problem can solved by introducing a set of Langrange multipliers $\Theta$ with the same size as the number of constraints, leading to:

```math
P(G | \Theta) = \frac{e^{-H(G,\Theta)}}{Z(\Theta)}
```

where 

```math
H(G,\Theta) = \Theta    \cdot C(G)
```

is the graph Hamiltonian and
```math
Z(\Theta) = \sum_{G \in \mathcal{G}} e^{-H(G,\Theta)}
```

is the partition function. 



For a given choice of the constraints $C^{*}$, the maximum-entropy graph ensemble representing the observed network $G^{*}$ is obtained by 
maximizing the log-likelihood $\mathcal{L}$ defined as

```math
\mathcal{L}(\Theta) \equiv \ln P(G | \Theta) = -H(G^{*},\Theta) - \ln Z(\Theta)
```

The canonical approach is unbiased and mathematically tractable and additionally, it is also the most appropriate choice if one wants to account for possible errors in the data, since canonical ensembles appropriately describe systems in contact with an external reservoir (source of errors) affecting the value of the constraints


*Note:* An adequate choice of the set of constraints can allow the probability coefficient $P(G)$ te be written in function of the adjacency matrix, so that a probability coefficient $P(A)$ can be assigned to every adjacency matrix in the ensemble. In that case, $\vec{C}(G)$ can also be written in function of the adjacency matrix $\vec{C}(A)$. 



# Citing MaxEntropyGraphs
When using this package for your scientific research please consider citing it; the canonical metadata is in [`CITATION.cff`](https://github.com/B4rtDC/MaxEntropyGraphs.jl/blob/main/CITATION.cff).
```
@software{de_clerck_maxentropygraphs,
  author       = {De Clerck, Bart},
  title        = {{MaxEntropyGraphs.jl}},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.9.0},
  doi          = {10.5281/zenodo.8314609},
  url          = {https://github.com/B4rtDC/MaxEntropyGraphs.jl}
}
```


_References_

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
```

