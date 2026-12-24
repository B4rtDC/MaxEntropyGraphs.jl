# Numbers and figures of chapter 10: significance
include("common.jl")
import Logging
using Distributions, MultipleTesting
using LinearAlgebra: dot, diag
const M = MaxEntropyGraphs
Logging.disable_logging(Logging.Warn)     # warnings about nodes without links in sampled networks

mean(x) = sum(x) / length(x)
std(x) = sqrt(sum(abs2, x .- mean(x)) / (length(x) - 1))
skewness(x) = mean((x .- mean(x)) .^ 3) / std(x)^3
normal_p(z) = 2 * ccdf(Normal(), abs(z))                       # two-sided, normal distribution
upper_p(sample, x) = (count(>=(x - 1e-9), sample) + 1) / (length(sample) + 1)
lower_p(sample, x) = (count(<=(x + 1e-9), sample) + 1) / (length(sample) + 1)
two_sided(sample, x) = min(1, 2 * min(upper_p(sample, x), lower_p(sample, x)))
counts(G) = motifs(M._binary_matrix(G))

# distribution of a sum of independent Bernoulli variables, by the recursion of the text: P(V = 0), ..., P(V = n)
poisson_binomial(q) = foldl((P, x) -> [P; 0.0] .* (1 - x) .+ [0.0; P] .* x, q; init=[1.0])
# P(V ≥ v), with one absorbing state for "v or more"
function tail(q, v::Int)
    v <= 0 && return 1.0
    P = zeros(v); P[1] = 1.0; top = 0.0
    for x in q
        top += P[v] * x
        for k in v:-1:2; P[k] = P[k] * (1 - x) + P[k-1] * x; end
        P[1] *= 1 - x
    end
    return min(top, 1.0)
end
"All pairs (i, j, v, p-value) of the bottom layer that share at least v = 1 node, and the number of pairs"
function pairs_with_overlap(m)
    B = Matrix(M.biadjacency_matrix(m.G)); V = B * B'; n = size(B, 1)
    list = [(i=i, j=j, v=V[i, j], p=tail(M.V_PB_parameters(m, i, j), V[i, j])) for i in 1:n for j in i+1:n if V[i, j] > 0]
    return list, binomial(n, 2)
end
"Number of p-values rejected by Benjamini-Hochberg among m tests, of which the ones not in the list have p = 1"
reject(p, m, method; α=0.05) = adjust(p, m, method) .< α

numbers("ch10") do
    # ---- one triangle, three nodes, p = 1/2 -------------------------------------------------------------
    let π = 1 / 8, z = (1 - π) / sqrt(π * (1 - π))
        @assert z ≈ sqrt(7) ≈ sqrt((1 - π) / π) && 1 / (1 + z^2) ≈ π
        val!("toy-z", z); val!("toy-normal", ccdf(Normal(), z); digits=3)
    end
    val!("normal-three", ccdf(Normal(), 3); digits=4)

    # ---- motifs of the food web ---------------------------------------------------------------------------
    G = chesapeake(); m = solved(DBCM(G)); obs = counts(G)
    μ, σΔ, σ = metric_mean(m, motifs), metric_sigma(m, motifs), metric_sigma(m, motifs, method=:exact)
    n = 20_000
    X = reduce(hcat, [counts(g) for g in rand(m, n; rng=Xoshiro(1))])
    val!("food-n", n)
    for k in (4, 5, 9, 12, 13)
        x = X[k, :]; z = (obs[k] - μ[k]) / σ[k]
        @assert abs(mean(x) - μ[k]) < 5 * σ[k] / sqrt(n)
        val!("M$k-obs", Int(obs[k])); val!("M$k-mean", μ[k]; digits=k < 9 ? 0 : 1)
        val!("M$k-sigma", σ[k]; digits=k < 9 ? 0 : 1); val!("M$k-zdelta", (obs[k] - μ[k]) / σΔ[k]); val!("M$k-z", z)
        val!("M$k-skew", skewness(x); digits=1)
        val!("M$k-pnormal", normal_p(z); digits=k == 12 ? 3 : 2); val!("M$k-psample", two_sided(x, obs[k]); digits=2)
    end
    val!("M12-cantelli", 1 / (1 + ((obs[12] - μ[12]) / σ[12])^2); digits=3)
    val!("M12-upper", upper_p(X[12, :], obs[12]); digits=3)
    # one complete triad (M13 counts it 6 times) in a network where 0 were observed
    z1 = (6 - μ[13]) / σ[13]
    val!("M13-one-z", z1; digits=1); val!("M13-one-p", upper_p(X[13, :], 6); digits=3); val!("M13-one-normal", texsci(ccdf(Normal(), z1); digits=0))
    val!("M13-zero", 100 * count(==(0), X[13, :]) / n; digits=0)
    val!("M13-triads", μ[13] / 6; digits=3)
    for (k, edges) in ((4, 1420:40:2540), (12, -0.5:1:11.5))
        table!("hist$k", histogram(X[k, :], edges))
        grid = range(k == 12 ? -3.5 : first(edges), last(edges), length=120)
        table!("normal$k", (x=grid, y=step(edges) .* pdf.(Normal(μ[k], σ[k]), grid)))
    end

    # ---- the parameters are fitted: triangles of the karate club ---------------------------------------------
    K = karate(); u = solved(UBCM(K)); Tobs = triangles(K)
    μT, σT = metric_mean(u, triangles), metric_sigma(u, triangles, method=:exact)
    zT = (Tobs - μT) / σT
    val!("karate-upper", upper_p([triangles(g) for g in rand(u, 10_000; rng=Xoshiro(4))], Tobs); digits=2)
    val!("karate-obs", Tobs); val!("karate-mean", μT; digits=1); val!("karate-sigma", σT; digits=1); val!("karate-z", zT)
    # first-order covariances: dT/da_ij = (P²)_ij
    P = u.Ĝ; N = size(P, 1); V = P .* (1 .- P); D = P * P
    Cov = [i == j ? sum(V[i, l] for l in 1:N if l != i) : V[i, j] for i in 1:N, j in 1:N]
    c = [sum(V[i, j] * D[i, j] for j in 1:N if j != i) for i in 1:N]
    @assert sum(V[i, j] * D[i, j]^2 for i in 1:N for j in i+1:N) ≈ metric_sigma(u, triangles)^2
    R² = dot(c, Cov \ c) / σT^2
    val!("karate-R2", 100 * R²; digits=0); val!("karate-zsd-theory", sqrt(1 - R²))
    # refit every sampled network (nodes without links are left out: they cannot be in a triangle)
    withlinks(g) = Graphs.induced_subgraph(g, findall(>(0), Graphs.degree(g)))[1]
    function refit_z(g)
        s = fitted(UBCM, withlinks(g))
        return (triangles(g) - metric_mean(s, triangles)) / metric_sigma(s, triangles, method=:exact)
    end
    Z = [refit_z(g) for g in rand(u, 10_000; rng=Xoshiro(1))]
    val!("refit-n", length(Z)); val!("refit-mean", mean(Z)); val!("refit-sd", std(Z)); val!("refit-upper", upper_p(Z, zT); digits=2)
    val!("refit-reject", 100 * count(z -> abs(z) > 1.96, Z) / length(Z); digits=1)
    table!("refit", histogram(Z, -3.3:0.1:3.3))
    grid = range(-3.3, 3.3, length=120); table!("refit-normal", (x=grid, y=0.1 .* pdf.(Normal(), grid)))
    # the same question for networks with exactly these degrees: rewiring that keeps all degrees
    function rewire!(A, E, steps, rng)
        for _ in 1:steps
            a, b = rand(rng, eachindex(E)), rand(rng, eachindex(E))
            (i, j), (k, l) = E[a], rand(rng, Bool) ? E[b] : reverse(E[b])
            (a == b || i == l || k == j || i == k || j == l || A[i, l] || A[k, j]) && continue
            A[i, j] = A[j, i] = A[k, l] = A[l, k] = false; A[i, l] = A[l, i] = A[k, j] = A[j, k] = true
            E[a], E[b] = (i, l), (k, j)
        end
    end
    A = Matrix(Graphs.adjacency_matrix(K)) .== 1; E = [(e.src, e.dst) for e in Graphs.edges(K)]; rng = Xoshiro(3)
    rewire!(A, E, 10_000, rng)
    T = map(1:10_000) do _
        rewire!(A, E, 1000, rng)
        triangles(Graphs.SimpleGraph(A))
    end
    @assert vec(sum(A, dims=1)) == Graphs.degree(K)
    val!("micro-mean", mean(T); digits=1); val!("micro-sd", std(T); digits=1); val!("micro-upper", upper_p(T, Tobs); digits=2)
    # rhesus monkeys, DBCM: number of complete triads
    R = rhesus_binary(); d = DBCM(R); solve_model!(d); z13 = metric_zscore(d, M13, method=:exact)
    Z13 = [metric_zscore(fitted(DBCM, g), M13, method=:exact) for g in rand(d, 2000; rng=Xoshiro(2))]
    @assert all(Z13 .< z13)     # "none reached"
    val!("rhesus-refit-mean", mean(Z13); digits=1); val!("rhesus-refit-sd", std(Z13); digits=1)
    val!("rhesus-refit-upper", upper_p(Z13, z13); digits=4); val!("rhesus-refit-n", length(Z13))
    # food web, DBCM: motifs M12 and M9
    z12, z9 = metric_zscore(m, M12, method=:exact), metric_zscore(m, M9, method=:exact)
    sampled = rand(m, 20_000; rng=Xoshiro(7))
    refits = map(sampled) do g
        s = fitted(DBCM, g)
        (metric_zscore(s, M12, method=:exact), metric_zscore(s, M9, method=:exact))
    end
    Z12, Z9 = first.(refits), last.(refits)
    val!("M9-refit-p", two_sided(Z9, z9); digits=3)
    @assert 0.015 < 13 * two_sided(Z9, z9) < 0.055     # "between 0.02 and 0.05" in the text
    val!("M9-refit-sd", std(Z9); digits=1); val!("M9-refit-reject", 100 * count(z -> abs(z) > 1.96, Z9) / length(Z9); digits=0)
    # share of the variance of M9 that the degrees explain: linear regression in the sample
    degrees = reduce(vcat, [1; Graphs.outdegree(g); Graphs.indegree(g)]' for g in sampled)
    cycles = M9.(sampled)
    val!("M9-R2", 1 - sum(abs2, cycles - degrees * (degrees \ cycles)) / sum(abs2, cycles .- mean(cycles)); digits=1)
    val!("M12-refit-n", length(Z12)); val!("M12-refit-mean", mean(Z12); digits=1); val!("M12-refit-sd", std(Z12); digits=1)
    val!("M12-refit-p", two_sided(Z12, z12); digits=3); println("  one-sided: ", upper_p(Z12, z12), "  not finite: ", count(!isfinite, Z12))
    @assert 0.01 < 13 * two_sided(Z12, z12) < 0.025     # "0.01 to 0.02" in the text; ten other seeds together give 0.014
    val!("M12-refit-tail", count(>=(z12 - 1e-9), Z12))
    val!("rhesus-normal-upper", ccdf(Normal(), z13); digits=2)

    # ---- the choice of the null model: rhesus monkeys ----------------------------------------------------------
    r = RBCM(R); solve_model!(r); o = counts(R)
    for (name, model) in (("dbcm", d), ("rbcm", r))
        μ2, z2 = metric_mean(model, motifs), metric_zscore(model, motifs, method=:exact)
        for k in (8, 10, 13); val!("rhesus-$name-M$k-mean", μ2[k]; digits=1); val!("rhesus-$name-M$k-z", z2[k]; digits=1); end
    end
    for k in (8, 10, 13); val!("rhesus-M$k-obs", Int(o[k])); end
    val!("rhesus-M8-ratio", o[8] / metric_mean(d, motifs)[8]; digits=1)

    # ---- Poisson-binomial by hand: q = (0.5, 0.2, 0.1) ----------------------------------------------------------
    let q = [0.5, 0.2, 0.1], P = poisson_binomial(q)
        @assert P ≈ [0.36, 0.49, 0.14, 0.01] && poisson_binomial(q[1:2]) ≈ [0.4, 0.5, 0.1] && P ≈ pdf.(PoissonBinomial(q), 0:3)
        @assert sum(q) ≈ 0.8 && sum(q .* (1 .- q)) ≈ 0.5 && tail(q, 2) ≈ 0.15 && tail(q, 3) ≈ 0.01
        val!("toy-poisson2", ccdf(Poisson(0.8), 1); digits=2); val!("toy-poisson3", ccdf(Poisson(0.8), 2); digits=3)
        # exercise: q = (1/2, 1/2, 1/4)
        q = [1 / 2, 1 / 2, 1 / 4]; @assert poisson_binomial(q) ≈ [3, 7, 5, 1] ./ 16 && sum(q) ≈ 1.25 && sum(q .* (1 .- q)) ≈ 11 / 16
        val!("ex-poisson2", ccdf(Poisson(1.25), 1); digits=3); val!("ex-poisson3", ccdf(Poisson(1.25), 2); digits=3)
    end

    # ---- corporate club --------------------------------------------------------------------------------------------
    C = corporateclub(); b = BiCM(C); solve_model!(b)
    B = Matrix(M.biadjacency_matrix(C)); k = vec(sum(B, dims=2))
    list, pairs = pairs_with_overlap(b); sort!(list, by=x -> x.p); best = first(list)
    q = M.V_PB_parameters(b, best.i, best.j); Pq = poisson_binomial(q)
    @assert Pq ≈ pdf.(PoissonBinomial(q), 0:length(q))
    val!("club-pairs", pairs); val!("club-overlap", length(list))
    val!("club-i", best.i); val!("club-j", best.j); val!("club-v", best.v); val!("club-ki", k[best.i]); val!("club-kj", k[best.j])
    val!("club-lambda", sum(q)); val!("club-var", sum(q .* (1 .- q))); val!("club-sumq2", sum(abs2, q))
    val!("club-p", best.p; digits=3); val!("club-p-poisson", ccdf(Poisson(sum(q)), best.v - 1); digits=3)
    val!("club-naive", count(x -> x.p < 0.05, list))
    for v in 0:5; val!("club-pb$v", Pq[v+1]; digits=3); val!("club-po$v", pdf(Poisson(sum(q)), v); digits=3); end
    val!("club-minadjusted", minimum(adjust([x.p for x in list], pairs, BenjaminiHochberg())); digits=1)
    @assert Graphs.ne(project(b, layer=:bottom, distribution=:PoissonBinomial)) == 0
    val!("club-expected-false", sum(let q = M.V_PB_parameters(b, i, j), Q = poisson_binomial(q)
        sum(Q[v+1] for v in 0:length(q) if tail(q, v) < 0.05; init=0.0) end for i in 1:length(k) for j in i+1:length(k)); digits=0)
    # smallest p-value that a pair with these degrees can reach: complete overlap
    possible = sort([tail(M.V_PB_parameters(b, i, j), min(k[i], k[j])) for i in 1:length(k) for j in i+1:length(k)])
    val!("club-possible", first(possible); digits=3); val!("club-bonferroni", texsci(0.05 / pairs; digits=1))
    val!("club-possible-bh", count(i -> possible[i] <= 0.05 * i / pairs, eachindex(possible)))
    val!("club-samples", ceil(Int, pairs / 0.05) - 1)

    # ---- a bipartite network without signal: which tests belong to the pool? ------------------------------------
    function noise(rng, n1, n2, p)                    # every pair is linked with probability p; no node without links
        g = Graphs.SimpleGraph(n1 + n2)
        for i in 1:n1, j in n1+1:n1+n2; rand(rng) < p && Graphs.add_edge!(g, i, j); end
        for v in 1:n1; Graphs.degree(g, v) == 0 && Graphs.add_edge!(g, v, n1 + rand(rng, 1:n2)); end
        for v in n1+1:n1+n2; Graphs.degree(g, v) == 0 && Graphs.add_edge!(g, rand(rng, 1:n1), v); end
        return g
    end
    e = BiCM(noise(Xoshiro(1), 200, 100, 0.005)); solve_model!(e)
    list, pairs = pairs_with_overlap(e); p = [x.p for x in list]
    val!("noise-pairs", pairs); val!("noise-overlap", length(list)); val!("noise-max", maximum(x.v for x in list))
    val!("noise-wrong", count(reject(p, length(p), BenjaminiHochberg()))); val!("noise-right", count(reject(p, pairs, BenjaminiHochberg())))
    @assert Graphs.ne(project(e, layer=:bottom)) == 0
    ok = map(1:100) do s
        e = BiCM(noise(Xoshiro(s), 200, 100, 0.005)); solve_model!(e); l, all = pairs_with_overlap(e); p = [x.p for x in l]
        (any(reject(p, length(p), BenjaminiHochberg())), any(reject(p, all, BenjaminiHochberg())))
    end
    val!("noise-networks", length(ok)); val!("noise-networks-wrong", count(first, ok)); val!("noise-networks-right", count(last, ok))
    val!("noise-by-hand", texsci(0.05 * 50 / 19900; digits=1)); @assert 200 * 199 ÷ 2 == 19900

    # ---- a bipartite network with two hidden groups ----------------------------------------------------------------
    # 60 persons are members of 10 of 200 clubs. Persons 1-5 choose 9 of them among clubs 1-12, persons 6-10 among 13-24.
    function groups(rng)
        draw(v, k) = v[sortperm(rand(rng, length(v)))[1:k]]     # `shuffle` differs between versions of Julia
        g = Graphs.SimpleGraph(260)
        for i in 1:60
            own = i <= 5 ? (1:12) : i <= 10 ? (13:24) : (1:0)
            clubs = isempty(own) ? draw(1:200, 10) : [draw(own, 9); draw(setdiff(1:200, own), 1)]
            foreach(j -> Graphs.add_edge!(g, i, 60 + j), clubs)
        end
        for v in 61:260; Graphs.degree(g, v) == 0 && Graphs.add_edge!(g, rand(rng, 11:60), v); end
        return g
    end
    hidden(x) = x.j <= 5 || 6 <= x.i <= x.j <= 10
    methods = ("bonferroni" => Bonferroni(), "bh" => BenjaminiHochberg(), "by" => BenjaminiYekutieli())
    h = BiCM(groups(Xoshiro(1))); solve_model!(h); list, pairs = pairs_with_overlap(h); sort!(list, by=x -> x.p); p = [x.p for x in list]
    val!("groups-pairs", pairs); val!("groups-overlap", length(list)); val!("groups-hidden", count(hidden, list))
    val!("groups-raw-true", count(x -> x.p < 0.05 && hidden(x), list)); val!("groups-raw-false", count(x -> x.p < 0.05 && !hidden(x), list))
    for (name, method) in methods
        s = reject(p, pairs, method)
        val!("groups-$name-true", count(s .& hidden.(list))); val!("groups-$name-false", count(s .& .!hidden.(list)))
    end
    found = reject(p, pairs, BenjaminiHochberg())
    @assert count(found) == 20 && all(hidden, list[found])     # "exactly the hidden pairs", "rank 20"
    @assert Graphs.ne(project(h, layer=:bottom, distribution=:PoissonBinomial)) == count(found)
    table!("groups-overlap", (x=[x.i for x in list], y=[x.j for x in list]))
    table!("groups-valid", (x=[x.j for x in list[found]], y=[x.i for x in list[found]]))
    show = 1:45
    table!("bh-hidden", (x=[r for r in show if hidden(list[r])], y=[p[r] for r in show if hidden(list[r])]))
    table!("bh-other", (x=[r for r in show if !hidden(list[r])], y=[p[r] for r in show if !hidden(list[r])]))
    table!("bh-lines", (x=collect(show), bh=[0.05 * r / pairs for r in show], bonferroni=fill(0.05 / pairs, length(show))))
    # averages over many such networks: false discovery proportion, and hidden pairs found
    networks = 200; fdp = Dict(name => 0.0 for (name, _) in methods); hits = copy(fdp); raw = 0
    for s in 1:networks
        h = BiCM(groups(Xoshiro(1000 + s))); solve_model!(h); l, all = pairs_with_overlap(h); p = [x.p for x in l]; is = hidden.(l)
        raw += count((p .< 0.05) .& .!is)
        for (name, method) in methods
            f = reject(p, all, method); fdp[name] += sum(f .& .!is) / max(1, sum(f)) / networks; hits[name] += sum(f .& is) / networks
        end
    end
    val!("groups-networks", networks); val!("groups-mean-raw-false", raw / networks; digits=0)
    for (name, _) in methods; val!("groups-mean-$name-true", hits[name]; digits=0); val!("groups-mean-$name-fdr", 100 * fdp[name]; digits=2); end

    # ---- multiple tests by hand ---------------------------------------------------------------------------------------
    p = [0.004, 0.018, 0.024, 0.041, 0.3, 0.7]
    @assert [count(adjust(p, a) .<= 0.05) for a in (Bonferroni(), BenjaminiHochberg(), BenjaminiYekutieli())] == [1, 3, 0]
    @assert adjust(p, BenjaminiHochberg()) ≈ [0.024, 0.048, 0.048, 0.0615, 0.36, 0.7]
    p = [0.0005, 0.009, 0.013, 0.019, 0.032, 0.2, 0.5, 0.9]     # exercise
    @assert [count(adjust(p, a) .<= 0.05) for a in (Bonferroni(), BenjaminiHochberg(), BenjaminiYekutieli())] == [1, 4, 1]
    @assert adjust(p, BenjaminiHochberg()) ≈ [0.004, 0.0104 / 0.3, 0.0104 / 0.3, 0.038, 0.0512, 0.8 / 3, 4 / 7, 0.9]
    val!("familywise-13", 1 - 0.95^13)

    # ---- exercise: M9 and M12 of the food web under the RBCM -----------------------------------------------------------
    f = RBCM(G); solve_model!(f); Y = reduce(hcat, [counts(g) for g in rand(f, 10_000; rng=Xoshiro(1))])
    for k in (9, 12)
        val!("rbcm-M$k-mean", metric_mean(f, motifs)[k]; digits=1); val!("rbcm-M$k-z", metric_zscore(f, motifs, method=:exact)[k]; digits=1)
        val!("rbcm-M$k-p", two_sided(Y[k, :], obs[k]); digits=2)
    end
end
