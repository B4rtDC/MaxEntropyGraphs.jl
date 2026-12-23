# `taylor_error(m, X)`, the estimated error of the first-order approximation, against ordinary samples of 20,000 networks.
#
# The corrected expected value (`plugin + bias`) and the standard deviation from 2,000 networks must agree with those of the large sample
# within the combined standard errors. For most of these metrics the package has no exact values. The exceptions are `M9`, `M13` and the Vn motifs,
# see `metric_sigma` and `Vn_sigma`. The last columns compare the standard errors with those of an ordinary sample of the same size.
#
#   julia -t auto --project=validation validation/numeric/taylor_error.jl

using MaxEntropyGraphs, Printf
using MaxEntropyGraphs: Graphs, SimpleWeightedGraphs, Xoshiro

const NREF = 20_000
const N = 2_000
const LIMIT = 4.5     # standard errors
failures = 0

function check(label, m, X; layer=:binary, channel=nothing)
    set_Ĝ!(m); set_σ!(m)
    layer === :weighted && (set_Ŵ!(m); set_σʷ!(m))
    values = Vector{Float64}(undef, NREF)
    seeds = rand(Xoshiro(161), UInt64, NREF)
    Threads.@threads for i in 1:NREF
        values[i] = X(MaxEntropyGraphs._sample_matrix(m, rand(m, rng=Xoshiro(seeds[i])), layer, channel))
    end
    x̄ = sum(values) / NREF
    s² = sum(v -> (v - x̄)^2, values) / (NREF - 1)
    s, s_se = sqrt(s²), sqrt((sum(v -> (v - x̄)^4, values) / NREF - s²^2) / NREF) / (2sqrt(s²))
    res = taylor_error(m, X; n=N, layer=layer, channel=channel, rng=Xoshiro(7))
    t_mean = (res.plugin + res.bias - x̄) / sqrt(res.bias_se^2 + s² / NREF)
    t_σ = (res.σ - s) / sqrt(res.σ_se^2 + s_se^2)
    ok = abs(t_mean) < LIMIT && abs(t_σ) < LIMIT
    global failures += !ok
    @printf("%-26s | first order %10.5g ± %8.5g | corrected %10.5g ± %8.5g | sample %10.5g ± %8.5g | %5.1f %5.1f se | error of an ordinary sample: %5.1f x (mean) %5.1f x (σ) | %s\n",
            label, res.plugin, res.σ_delta, res.plugin + res.bias, res.σ, x̄, s, t_mean, t_σ, sqrt(s² / N) / res.bias_se, s_se * sqrt(NREF / N) / res.σ_se, ok ? "ok" : "FAIL")
end

solved(m) = (m isa Union{UECM, DECM} ? solve_model!(m, method=:BFGS, analytical_gradient=true) : solve_model!(m); m)
rhesus = rhesus_macaques()
rhesus_undirected = SimpleWeightedGraphs.SimpleWeightedGraph(rhesus)
chesapeake = chesapeakebay(); Graphs.rem_edge!(chesapeake, 19, 19)
club = Graphs.SimpleDiGraph(corporateclub()); foreach(v -> Graphs.rem_edge!(club, 1, v), Graphs.outneighbors(club, 1)[1:2])

karate = solved(UBCM(Graphs.smallgraph(:karate)))
check("UBCM karate ANND(12)", karate, A -> ANND(A, 12))
check("UBCM karate ANND(1)", karate, A -> ANND(A, 1))
check("UBCM karate squares", karate, squares)
check("DBCM maspalomas recipr.", solved(DBCM(maspalomas())), reciprocity)
check("DBCM chesapeake M9", solved(DBCM(chesapeake)), M9)
r = solved(RBCM(Graphs.SimpleDiGraph(rhesus)))
check("RBCM rhesus M9", r, M9)
check("RBCM rhesus M13", r, M13)
check("RBCM rhesus reciprocity", r, reciprocity)
check("BiCM corporate V3 persons", solved(BiCM(corporateclub())), B -> Vn_motifs(B, 3, skipchecks=true))
check("DBiCM corporate path", solved(DBiCM(club)), B -> (n = size(B, 1) ÷ 2; sum(sum(B[1:n, :], dims=1) .* sum(B[n+1:end, :], dims=1))); channel=:both)
# every weight counts once
squared(m) = m isa Union{UECM, CReM} ? W -> sum(abs2, W) / 2 : W -> sum(abs2, W)
for (label, m) in (("UECM", UECM(rhesus_undirected)), ("DECM", DECM(rhesus)), ("CReM", CReM(rhesus_undirected)), ("DCReM", DCReM(rhesus)), ("CRWCM", CRWCM(rhesus)))
    check("$label rhesus Σw²", solved(m), squared(m); layer=:weighted)
end
println(failures == 0 ? "\nAll comparisons passed." : "\n$failures comparison(s) failed.")
exit(failures == 0 ? 0 : 1)
