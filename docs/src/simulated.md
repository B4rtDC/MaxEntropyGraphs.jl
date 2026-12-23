# Simulation
The analytical method can quickly become expensive to compute since each element in the adjacency matrix has a non-zero value. It is also possible to estimate a metric and its standard deviation by generating a large number of random graphs from the ensemble and computing the metric for each of them.

The two approaches make different errors. The analytical method uses the means and the variances of the individual matrix entries and a linear approximation of the metric, so its error depends on the metric and does not shrink with more work (cf. [the accuracy of the first-order variance](@ref delta_accuracy)). The sample mean and the sample standard deviation converge to the true values for any metric. Their statistical error decreases as ``1/\sqrt{n}`` with the number of samples ``n``. For a metric with an approximately normal distribution, the relative error of the standard deviation is about ``1/\sqrt{2n}``: 7 % for 100 samples and 2 % for 1,000. It is larger for skewed distributions.

A sample also provides the complete distribution of the metric. This matters for the interpretation: the rule that ``|z| \ge 3`` is significant assumes a normal distribution, which is not appropriate for rare patterns. An empirical p-value does not need this assumption. With ``n`` samples, of which ``m`` reach at least the observed value, it equals ``(m+1)/(n+1)``.

## Examples
Some examples using built-in function of package are listed below:
* [Assortativity in the UBCM](@ref Assortativity_simulation)
* [Motif significance in the DBCM](@ref Motif_simulation)
* [Significance of V-motifs and projection in the BiCM](@ref BiCM_Vmotifs_simulation)

### [Assortativity in the UBCM](@id Assortativity_simulation)
Let us consider the UBCM applied to the Zachary Karate Club network. We want to analyze if the assortativity of each node (measured by its ANND) is statistically significant from what one would expect under the null model.

First, we define the network and the associated UBCM model.
```jldoctest UBCM_z_demo; output = false
using Graphs
using MaxEntropyGraphs

# define the network
G = MaxEntropyGraphs.Graphs.SimpleGraphs.smallgraph(:karate)
# generate a UBCM model from the karate club network
model = UBCM(G); 
# compute the maximum likelihood parameters
solve_model!(model); 
# compute and set the expected adjacency matrix
set_Ĝ!(model); 
# compute and set the standard deviation of the adjacency matrix
set_σ!(model); 
nothing

# output


```

We generate a sample, compute the ANND of every node in every graph and determine the z-scores.
```jldoctest UBCM_z_demo; output = false
using Statistics
# sample from the ensemble (seeded, so the result is reproducible)
S = rand(model, 1000; rng=MaxEntropyGraphs.Xoshiro(161));
# one row per node, one column per sampled graph
ANND_S = reduce(hcat, [[ANND(g, i) for i in vertices(g)] for g in S]);
# compute the z-score
z_S = ([ANND(G, i) for i in vertices(G)] .- vec(mean(ANND_S, dims=2))) ./ vec(std(ANND_S, dims=2));
length(z_S)

# output

34
```

### [Motif significance in the DBCM](@id Motif_simulation)
Let us consider the DBCM applied to the Chesapeake Bay foodweb. We want to analyze if any of the different network motifs is statistically significant of what one would expect under the null model. We want to know the values of `M1`, ..., `M13`. These are network-wide measures. 

First, we define the network and the associated DBCM model. This food web contains one self-loop, which we remove because the null models describe networks without self-loops.
```jldoctest DBCM_simulation_demo; output = false
using Graphs
using MaxEntropyGraphs
import Statistics: mean, std

# define the network
G = chesapeakebay();
rem_edge!(G, 19, 19);
# extract its adjacency matrix
A = adjacency_matrix(G);
# generate a DBCM model from the food web
model = DBCM(G); 
# compute the maximum likelihood parameters
solve_model!(model); 
# compute and set the expected adjacency matrix
set_Ĝ!(model); 
# compute and set the standard deviation of the adjacency matrix
set_σ!(model); 
# compute the observed motif counts
motifs_observed = [@eval begin $(f)(A) end for f in MaxEntropyGraphs.directed_graph_motif_function_names];
nothing

# output


```

Now we need to generate a sample from the network ensemble so that we can compute the sample mean and standard deviation for each motif.


```jldoctest DBCM_simulation_demo; output = false
# Get sample adjacency matrix
S = adjacency_matrix.(rand(model, 100));
# compute the motifs
motif_counts_S = hcat(map(s -> [@eval begin $(f)($s) end for f in MaxEntropyGraphs.directed_graph_motif_function_names], S)...);
# compute the sample mean and standard deviation
motifs_mean_S = reshape(mean(motif_counts_S, dims=2),:);
motifs_std_S = reshape(std(motif_counts_S, dims=2),:);
# compute the z-score
motifs_z_S = (motifs_observed .- motifs_mean_S) ./ motifs_std_S;
nothing

# output


```


### [Significance of V-motifs and projection in the BiCM](@id BiCM_Vmotifs_simulation)
Let us consider the BiCM applied to the [corporate club membership network](http://konect.cc/networks/brunson_club-membership/). This bipartite network is composed of 25 persons and 15 social organizations. An edge between a person and a social organization shows that the person is a member. We want to obtain the projection of this network on both the person and the social organization layer. We also want to determine if any of these connections in the projected networks are statistically significant under the BiCM null model. This is done by evaluating if the number of organizations that two users have in common is more than what one would expect under the null model.

First, we define the network and obtain its weighted projection. This tells us how often a specific connection was observed the real network.
```jldoctest BiCM_projection_demo_sampling; output = false
using MaxEntropyGraphs
using Graphs
using MultipleTesting

# define the network
G = corporateclub();
# project the model on its layers
G_persons, G_organizations = project(G, layer=:bottom, method=:weighted), project(G, layer=:top, method=:weighted);
nothing

# output

```

We then define a BiCM, compute its likelihood maximizing parameters, generate a sample and the projections of the sample
```jldoctest BiCM_projection_demo_sampling; output = false
# generate a BiCM from the corporate club network
model = BiCM(G); 
# compute the maximum likelihood parameters
solve_model!(model); 
# sample (seeded, so the empirical p-values below are reproducible)
S = rand(model, 100; rng=MaxEntropyGraphs.Xoshiro(161));
# projected samples
S_persons, S_organizations = project.(S, layer=:bottom, method=:weighted), project.(S, layer=:top, method=:weighted);
nothing

# output

```

For each edge in the original network, we can now compare how its weight compares to the distribution of weights in the random sample and determine their empirical p-values.
```jldoctest BiCM_projection_demo_sampling; output = true
# significance level
α = 0.05
# determine the empirical pvalues
p = zeros(length(edges(G_persons)))
for (i,e) in enumerate(edges(G_persons))
    e_w   = e.weight
    e_w_s = map(s -> s.weights[e.src, e.dst], S_persons)
    # probability of a weight at least as large as the observed one
    p[i] = (sum(e_w_s .>= e_w) + 1) / (length(e_w_s) + 1)
end
# correct the p-values for the number of tests: all pairs of persons, also those without an edge
# (a pair without an edge has an observed weight of zero, hence a p-value of 1)
n_pairs = binomial(nv(G_persons), 2)
p_all = vcat(p, ones(n_pairs - length(p)))
p_corrected = adjust(p_all, BenjaminiHochberg())[eachindex(p)]
# get significant edges
filter(x -> x[1] < α, collect(zip(p_corrected, edges(G_persons))))

# output
Tuple{Float64, SimpleWeightedGraphs.SimpleWeightedEdge{Int64, Int64}}[]
```

We find no statistically significant edges in the projected network, as with `project(model)`.

!!! warning "Number of samples"
    An empirical p-value is never smaller than ``1/(n+1)``. To validate a single edge among 300 pairs at ``\alpha = 0.05``, its p-value must be below ``0.05/300``, which requires at least 6,000 samples. The 100 samples in this example illustrate the procedure, but they could not have validated an isolated edge. `project(model)` computes the p-values from the distribution of the co-occurrences and does not have this limitation.
