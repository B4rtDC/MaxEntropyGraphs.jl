# Exact variance of motif, triangle and wedge counts (`metric_sigma(m, X, method=:exact)`) against sampling.
#
# The formulas are checked against a complete enumeration of all small networks in `test/variance.jl`. This script checks them on
# real networks: the sampled standard deviation must agree with the exact one within its own standard error, which is estimated from
# the fourth central moment of the sample.
#
#   julia -t auto --project=validation validation/numeric/streaming_variance.jl

using MaxEntropyGraphs, Printf
using MaxEntropyGraphs: Graphs, Xoshiro

const NSAMPLES = 20_000
const LIMIT = 4.5     # standard errors; about 60 comparisons
failures = 0

function check(label, m, X, evaluate)
    names = X === motifs ? ["M$k" for k in 1:13] : [string(nameof(X))]
    μ, σ, δ = metric_mean(m, X), metric_sigma(m, X, method=:exact), metric_sigma(m, X)
    values = Vector{Vector{Float64}}(undef, NSAMPLES)
    seeds = rand(Xoshiro(161), UInt64, NSAMPLES)
    Threads.@threads for s in 1:NSAMPLES
        values[s] = vcat(evaluate(rand(m, rng=Xoshiro(seeds[s]))))
    end
    for k in eachindex(names)
        x = getindex.(values, k)
        x̄ = sum(x) / NSAMPLES
        s² = sum(abs2, x .- x̄) / (NSAMPLES - 1)
        m₄ = sum(v -> (v - x̄)^4, x) / NSAMPLES
        t_mean = (x̄ - μ[k]) / (σ[k] / sqrt(NSAMPLES))
        t_var = (s² - σ[k]^2) / sqrt((m₄ - s²^2) / NSAMPLES)
        ok = abs(t_mean) < LIMIT && abs(t_var) < LIMIT && δ[k] ≤ σ[k] * (1 + 1e-12)
        global failures += !ok
        @printf("%-22s %-9s | mean %10.3f  sampled %10.3f (%5.1f se) | σ first order %8.3f  exact %8.3f  sampled %8.3f (%5.1f se) | %s\n",
                label, names[k], μ[k], x̄, t_mean, δ[k], σ[k], sqrt(s²), t_var, ok ? "ok" : "FAIL")
    end
end

binary(g) = Float64.(Matrix(Graphs.adjacency_matrix(g)) .> 0)
karate = UBCM(Graphs.smallgraph(:karate)); solve_model!(karate)
check("UBCM karate", karate, triangles, triangles)
check("UBCM karate", karate, wedges, wedges)
chesapeake = chesapeakebay(); Graphs.rem_edge!(chesapeake, 19, 19)
for (label, m) in (("DBCM chesapeake", DBCM(chesapeake)), ("DBCM maspalomas", DBCM(maspalomas())),
                   ("RBCM rhesus", RBCM(Graphs.SimpleDiGraph(rhesus_macaques()))), ("CRWCM rhesus", CRWCM(rhesus_macaques())))
    solve_model!(m)
    check(label, m, motifs, g -> motifs(binary(g)))
end
println(failures == 0 ? "\nAll comparisons passed." : "\n$failures comparison(s) failed.")
exit(failures == 0 ? 0 : 1)
