[![CI](https://github.com/B4rtDC/MaxEntropyGraphs.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/B4rtDC/MaxEntropyGraphs.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/B4rtDC/MaxEntropyGraphs.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/B4rtDC/MaxEntropyGraphs.jl)
[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://B4rtDC.github.io/MaxEntropyGraphs.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://B4rtDC.github.io/MaxEntropyGraphs.jl/dev/)
[![DOI](https://zenodo.org/badge/437887003.svg)](https://zenodo.org/badge/latestdoi/437887003)

# MaxEntropyGraphs
The goal of the *MaxEntropyGraphs.jl* package is to group the various maximum-entropy null models for network randomization and make them available to the Julia community in a single package. This work was in part inspired by the [Maximum Entropy Hub](https://meh.imtlucca.it), but unlike the latter, this package works in an integrated way with the existing Julia ecosystem for handling graphs, optimization tools and numerical solvers and groups all models in a single framework.

It is meant for researchers in network science, economics, ecology, social science and related fields who want to know whether a pattern in a network is more than a consequence of the degrees or strengths of its nodes, or who want to reconstruct a network from such partial information.

The package provides the following functionalities:
* Computing the likelihood maximizing parameters for a broad set of network models: binary and weighted, undirected, directed, bipartite and reciprocity-aware.
* Sampling of networks from a network ensemble once the parameters have been computed.
* Analytically computing ensemble averages and their standard deviations, for every model and any differentiable metric, via the delta method on the expected (bi)adjacency matrix, with an estimate of the error of this approximation (`taylor_error`).
* For the built-in metrics: averages and standard deviations of large networks without a matrix (`metric_mean`, `metric_sigma`), for the main ones also exact.
* Running motif based analysis: the thirteen directed three-node motifs, their weighted fluxes and intensities, and the bipartite motif families.
* Bipartite network projections with statistical significance analysis.
* Reciprocity and triadic diagnostics for directed networks.

Each network model can be solved in different ways, and the default method is a good first choice. Some networks have no finite solution or are hard to solve. The package then gives a warning or an error, usually with the cause.


### Table of contents
* [Installation](#installation)
* [Example usage](#example-usage)
* [Available models](#available-models)
* [Related software](#related-software)
* [Running the tests](#running-the-tests)
* [Getting help](#getting-help)
* [Citing](#citing)

## Installation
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

## Example usage
More detailed information is available in the [documentation](https://B4rtDC.github.io/MaxEntropyGraphs.jl/stable/).
```julia
using Graphs
using MaxEntropyGraphs
# generate a simple graph
G = smallgraph(:karate)
# generate a model
model = UBCM(G)
# solve the model
solve_model!(model)
# generate 100 random instances from the ensemble
G_sample = rand(model, 100)
```

Ensemble averages and their standard deviations can also be obtained analytically, without sampling:
```julia
set_Ĝ!(model)                      # expected adjacency matrix
set_σ!(model)                      # per-edge standard deviations
X(A) = sum(A) / 2                  # the metric of interest: the number of edges
μ, σ = X(model.Ĝ), σₓ(model, X)    # 78.0, 7.095
```

The built-in metrics do not need these matrices:
```julia
metric_zscore(model, MaxEntropyGraphs.triangles, method=:exact)    # -0.572
```

## Available models
`MaxEntropyGraphs.jl` is intended to do *network randomization*. The specific kind of network to randomize and the properties to preserve defines the model you need. 
Sometimes multiple models might be applicable. In that case, you can use information theory-based metrics to help make an informed decision. 
The Bayesian Information Criterion (BIC) and Akaike Information Criterion (AIC) are available to quantify this.
Lower BIC or AIC values indicate a better model fit, considering the trade-off between complexity and fit.
The [Which model when?](https://B4rtDC.github.io/MaxEntropyGraphs.jl/stable/model_selection/) page walks through that choice.

The package currently implements the following models (see the [Models](https://B4rtDC.github.io/MaxEntropyGraphs.jl/stable/models/) section of the documentation for details):

| Model | Network type | Constraints |
| ----- | ------------ | ----------- |
| **UBCM** | undirected, binary | degree sequence |
| **DBCM** | directed, binary | out- and in-degree sequences |
| **RBCM** | directed, binary | non-reciprocated out-/in-degree and reciprocated degree sequences |
| **BiCM** | bipartite, binary | degree sequences of both layers |
| **DBiCM** | bipartite, directed, binary | out- and in-degree sequences of both layers |
| **UECM** | undirected, weighted (integer) | degree and strength sequences |
| **DECM** | directed, weighted (integer) | out-/in-degree and out-/in-strength sequences |
| **CReM** | undirected, weighted (continuous) | strength sequence, conditional on a UBCM topology |
| **DCReM** | directed, weighted (continuous) | out-/in-strength sequences, conditional on a DBCM topology |
| **CRWCM** | directed, weighted (continuous) | reciprocal strength sequences, conditional on an RBCM topology |

## Related software
[NEMtropy](https://github.com/nicoloval/NEMtropy) (Python) solves many of the same models, and it has a weighted bipartite model that this package does not have. [NuMeTriS](https://github.com/MarsMDK/NuMeTriS) (Python) covers the models with reciprocity. `MaxEntropyGraphs.jl` brings these models together for the Julia ecosystem and adds standard deviations of metrics without sampling, for any differentiable metric. The results are compared with those of both packages in [`performance`](performance/readme.md).

## Running the tests
To run the test suite, activate the package environment and call `Pkg.test`:
```julia
using Pkg
Pkg.test("MaxEntropyGraphs")
```
The tests also run automatically on every push and pull request via GitHub Actions (Julia 1.10–1.13 on Linux, macOS, and Windows) and include [Aqua.jl](https://github.com/JuliaTesting/Aqua.jl) quality checks.

## Getting help
* Documentation: <https://B4rtDC.github.io/MaxEntropyGraphs.jl/stable/>
* Theory: the [syllabus](https://B4rtDC.github.io/MaxEntropyGraphs.jl/stable/syllabus/) explains the models from the beginning, with examples, exercises and solutions
* Questions, bug reports and feature requests: [GitHub Issues](https://github.com/B4rtDC/MaxEntropyGraphs.jl/issues)
* Contributing: see [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md)

## Citing
When using this package in your scientific research, please cite it. The canonical citation metadata lives in [`CITATION.cff`](CITATION.cff). A BibTeX entry for the software release:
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

* <a id="1">[1]</a>
    Squartini, Tiziano, Rossana Mastrandrea, and Diego Garlaschelli.
    "Unbiased sampling of network ensembles."
    New Journal of Physics 17.2 (2015): 023052.
    https://arxiv.org/abs/1406.1197
* <a id="2">[2]</a>
    Parisi, Federica, Tiziano Squartini, and Diego Garlaschelli.
    "A faster horse on a safer trail: generalized inference for the efficient reconstruction of weighted networks."
    New Journal of Physics 22.5 (2020): 053053.
    https://arxiv.org/abs/1811.09829
* <a id="3">[3]</a>
    Saracco, Fabio, Riccardo Di Clemente, Andrea Gabrielli, and Tiziano Squartini.
	"Randomizing bipartite networks: the case of the World Trade Web." 
	Scientific reports 5, no. 1 (2015): 1-18.
    https://doi.org/10.1038/srep10595
* <a id="4">[4]</a>
    Vallarano, Nicolò, Matteo Bruno, Emiliano Marchese, Giuseppe Trapani, Fabio Saracco, Giulio Cimini, Mario Zanon, and Tiziano Squartini.
    "Fast and scalable likelihood maximization for Exponential Random Graph Models with local constraints."
    Scientific Reports 11 (2021): 15227.
    https://doi.org/10.1038/s41598-021-93830-4
