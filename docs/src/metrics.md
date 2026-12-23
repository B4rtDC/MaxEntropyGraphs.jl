# Overview
Metrics are a crucial part of network analysis. They provide a way to quantify and understand the structure and behavior of a network. In the context of graph theory, metrics can be used to analyze various properties of a network, such as its connectivity, centrality, community structure and the presence of motifs. 

Within the package, there are two main approaches to compute metrics in network analysis: analytical and simulation. 

### Analytical
The analytical approach involves using mathematical methods to compute the expected value and the standard deviation of any metric that is based on the adjacency matrix. This approach allows us to compute z-scores and assess which topological properties are consistent with their randomized value within a statistical error, and which deviate significantly from the null model expectation. 

The analytical method can be computationally expensive for large graphs due to the need for:
- the complete adjacency matrix
- the gradient of the metric with respect to the adjacency matrix. 

For the built-in metrics (degrees, strengths, `ANND`, reciprocity, wedges, triangles, squares and motifs), [`metric_mean`](@ref), [`metric_sigma`](@ref) and [`metric_zscore`](@ref) avoid both. They work from the parameters of the model and handle networks of 100,000 nodes. See [Without matrices](@ref matrix_free).

The variance is a first-order estimate. It is a lower bound for metrics such as motif counts, and it can be inaccurate for others. For wedges, triangles and motifs, `metric_sigma` can also compute the exact value. For more details, see the [Analytical](./exact.md) section.

### Simulation
The simulation approach involves generating a large number of random graphs from the ensemble and computing the value of the metric(s) for each graph. This method can be more efficient for large graphs where the analytical method becomes computationally expensive. For more details, see the [Simulation](./simulated.md) section.

!!! note "Names that also exist in Graphs.jl"

    `triangles`, `indegree` and `outdegree` are exported by this package and by Graphs.jl, and they are different functions. If you load both
    packages with `using`, Julia does not choose between them and reports that the name is not defined. Choose one yourself:
    ```julia
    using Graphs, MaxEntropyGraphs
    using MaxEntropyGraphs: triangles      # or write MaxEntropyGraphs.triangles
    ```

### Examples
The same examples are provided for both approaches.