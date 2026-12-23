# Numbers and figures of chapter 4, bipartite networks: BiCM and DBiCM
include("common.jl")
using LinearAlgebra: dot

"Distribution of a sum of independent Bernoulli variables with probabilities q: P(V = v) for v = 0, 1, ..."
function poisson_binomial(q)
    p = [1.0]
    for qₐ in q
        p = [p; 0.0] .* (1 - qₐ) .+ [0.0; p] .* qₐ
    end
    return p
end
sd(q) = sqrt(sum(q .* (1 .- q)))

numbers("ch04") do
    # ---- three persons and three clubs, solved by hand -----------------------------------------------------
    B = [1 1 0; 1 0 0; 0 0 1]
    m = BiCM(d⊥=vec(sum(B, dims=2)), d⊤=vec(sum(B, dims=1))); solve_model!(m)
    T = Ĝ(m)
    f(q) = 2 * (1 - q)^4 - q^2 * (2q - 1) * (1 + q)
    lo, hi = 0.5, 0.7
    for _ in 1:60
        mid = (lo + hi) / 2
        f(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    @assert isapprox([T[1, 1], T[1, 2], T[2, 1], T[2, 2]], [2 - 2lo, lo, lo, (1 - lo) / 2], atol=1e-6)
    @assert round.((T[1, 1], T[1, 2], T[2, 2]), digits=3) == (0.863, 0.568, 0.216)
    @assert f(0.56) > 0 > f(0.57) && f(0.568) > 0 > f(0.569)
    q = T[1, :] .* T[2, :]; pmf = poisson_binomial(q)
    @assert round.(q, digits=3) == [0.491, 0.123, 0.123] && round(sum(q), digits=3) == 0.736 && round(sum(q .* (1 .- q)), digits=3) == 0.465
    @assert round.(pmf, digits=3) == [0.392, 0.487, 0.113, 0.007]
    @assert round(exp(-sum(q)), digits=3) == 0.479 && round(1 - exp(-sum(q)), digits=3) == 0.521            # Poisson
    q₂₃ = T[2, :] .* T[3, :]
    @assert round.((sum(q₂₃), sum(q₂₃ .* (1 .- q₂₃)), prod(1 .- q₂₃)), digits=3) == (0.416, 0.308, 0.615)
    # enumeration of the 512 networks: distribution of V₁₂, and the expected number of pairs that share a club
    networks = [reshape([(s >> b) & 1 for b in 0:8], 3, 3) for s in 0:511]
    weight = [prod(X[i, a] == 1 ? T[i, a] : 1 - T[i, a] for i in 1:3, a in 1:3) for X in networks]
    V(X, i, j) = dot(X[i, :], X[j, :])
    @assert isapprox([sum(weight[V.(networks, 1, 2) .== v]) for v in 0:3], pmf)
    total = sum(weight .* [V(X, 1, 2) + V(X, 1, 3) + V(X, 2, 3) for X in networks])
    @assert isapprox(total, 1 + sum(T .* (1 .- T)) / 2, atol=1e-6) && round(sum(T .* (1 .- T)) / 2, digits=2) == 0.89
    cov = sum(weight .* V.(networks, 1, 2) .* V.(networks, 1, 3)) - sum(weight .* V.(networks, 1, 2)) * sum(weight .* V.(networks, 1, 3))
    @assert isapprox(cov, sum(T[1, :] .* (1 .- T[1, :]) .* T[2, :] .* T[3, :])) && round(cov, digits=3) == 0.061

    # ---- corporate club ------------------------------------------------------------------------------------
    G = corporateclub(); m = solved(BiCM(G)); P = m.Ĝ
    n⊥, n⊤ = size(P); L = Graphs.ne(G)
    @assert (n⊥, n⊤, L) == (25, 15, 95) && m.⊥nodes == 1:25 && m.⊤nodes == 26:40
    B = [Int(Graphs.has_edge(G, i, a)) for i in m.⊥nodes, a in m.⊤nodes]
    k, d = vec(sum(B, dims=2)), vec(sum(B, dims=1))
    @assert k == m.d⊥ && d == m.d⊤ && maximum(d) == d[1] == 21 && sort(d)[end-1:end-1] == [11] && d[[5, 9]] == [11, 11] && extrema(k) == (2, 7) && count(==(7), k) == 1 && (k[13], k[19]) == (7, 5) && sort(k)[end-1] == k[16]
    val!("residual", texsci(constraint_residual(m); digits=0))
    for kᵢ in (2, 3, 5, 7), dₐ in (3, 5, 11, 21)
        val!("p-$kᵢ-$dₐ", P[findfirst(==(kᵢ), k), findfirst(==(dₐ), d)])
    end
    val!("density", L / (n⊥ * n⊤))

    # the UBCM on the same network, and the DBCM on the network with all links directed from persons to organisations
    u = solved(UBCM(G)); U = u.Ĝ
    within = (sum(U[1:n⊥, 1:n⊥]) + sum(U[n⊥+1:end, n⊥+1:end])) / 2
    @assert isapprox(sum(U[1:n⊥, 1:n⊥]), sum(U[n⊥+1:end, n⊥+1:end]), rtol=1e-6)
    val!("ubcm-within", within; digits=0); val!("ubcm-triangles", metric_mean(u, triangles); digits=0)
    D = Graphs.SimpleDiGraph(n⊥ + n⊤); foreach(e -> Graphs.add_edge!(D, Graphs.src(e), Graphs.dst(e)), Graphs.edges(G))
    directed = solved(DBCM(D))
    @assert isapprox(directed.Ĝ[1:n⊥, n⊥+1:end], P, atol=1e-7) && isapprox(sum(directed.Ĝ), sum(P))

    # common organisations of two persons
    pairs = [(i, j) for i in 1:n⊥ for j in i+1:n⊥]
    qs = Dict(p => P[p[1], :] .* P[p[2], :] for p in pairs)
    count_V = Dict(p => dot(B[p[1], :], B[p[2], :]) for p in pairs)
    tail = Dict(p => sum(poisson_binomial(qs[p])[count_V[p]+1:end]) for p in pairs)     # P(V ≥ observed)
    @assert maximum(values(count_V)) == 5 && sort([p for p in pairs if count_V[p] == 5]) == [(13, 16), (13, 19)]
    @assert all(isapprox(sum(qs[(i, j)]), V_motifs(m, i, j)) for (i, j) in pairs)
    for p in ((13, 19), (13, 16), (14, 22), (2, 25), (3, 22))
        name = "$(p[1])-$(p[2])"
        val!("V-$name", count_V[p]); val!("k-$name", "$(k[p[1]]),\\ $(k[p[2]])")
        val!("mean-$name", sum(qs[p])); val!("sd-$name", sd(qs[p])); val!("tail-$name", tail[p])
        val!("equal-$name", k[p[1]] * k[p[2]] / n⊤)
    end
    @assert argmin(tail) == (14, 22)
    val!("share-largest", 100 * qs[(13, 19)][1] / sum(qs[(13, 19)]); digits=0)
    @assert min(P[13, 1], P[19, 1]) > 0.9
    val!("poisson-var", sum(qs[(13, 19)])); val!("exact-var", sd(qs[(13, 19)])^2)
    # number of pairs with a tail probability of at most 0.1: observed, and expected under the model
    expected_small(level) = sum(pairs) do p
        cumulative = reverse(cumsum(reverse(poisson_binomial(qs[p]))))
        maximum([c for c in cumulative if c <= level]; init=0.0)
    end
    val!("small-observed", count(<=(0.1), values(tail))); val!("small-expected", expected_small(0.1); digits=0)
    val!("extreme-expected", expected_small(tail[(14, 22)] + 1e-9); digits=0)

    # the same number in 2,000 sampled networks: the pairs are not independent, so it varies much
    upper = Dict(p => reverse(cumsum(reverse(poisson_binomial(qs[p])))) for p in pairs)
    small = map(rand(m, 2_000; rng=Xoshiro(1))) do g
        X = [Int(Graphs.has_edge(g, i, a)) for i in m.⊥nodes, a in m.⊤nodes]; W = X * X'
        count(p -> upper[p][W[p...] + 1] <= 0.1, pairs)
    end
    println("   sampled number of pairs with a tail of at most 0.1: ", sum(small) / 2_000)
    val!("small-sd", sqrt(sum(abs2, small .- sum(small) / 2_000) / 1_999); digits=0)
    # the model fitted again to each sampled network: the share of the networks with at least one pair as extreme as 14--22
    extreme = map(rand(m, 2_000; rng=Xoshiro(2))) do g
        X = [Int(Graphs.has_edge(g, i, a)) for i in m.⊥nodes, a in m.⊤nodes]; W = X * X'
        rows, columns = vec(sum(X, dims=2)), vec(sum(X, dims=1))
        # the package refuses a node that is linked to all nodes with links in the other layer
        (maximum(rows) >= count(>(0), columns) || maximum(columns) >= count(>(0), rows)) && return missing
        s = BiCM(d⊥=rows, d⊤=columns); solve_model!(s); Q = Ĝ(s)
        count(p -> sum(poisson_binomial(Q[p[1], :] .* Q[p[2], :])[W[p...]+1:end]) <= tail[(14, 22)] + 1e-9, pairs)
    end
    refitted = collect(skipmissing(extreme))
    println("   refitted: ", length(refitted), " networks, on average ", sum(refitted) / length(refitted), " pairs as extreme as 14--22")
    @assert length(refitted) > 1_900 && sum(refitted) / length(refitted) < 0.5     # "much rarer" in the text
    val!("extreme-refit", 100 * count(>(0), refitted) / length(refitted); digits=0)

    pmf = poisson_binomial(qs[(13, 19)]); μ = sum(qs[(13, 19)])
    table!("distribution", (v = 0:9, exact = pmf[1:10], poisson = [exp(-μ) * μ^v / factorial(v) for v in 0:9]))
    println("   P(V > 9) = ", sum(pmf[11:end]))
    points = sort(unique([(round(sum(qs[p]), digits=6), count_V[p]) for p in pairs]))
    sizes = [count(p -> (round(sum(qs[p]), digits=6), count_V[p]) == t, pairs) for t in points]
    @assert sum(sizes) == 300
    table!("pairs", (expected = first.(points), observed = last.(points), n = sizes))

    # total over all pairs
    observed_total = sum(values(count_V))
    @assert observed_total == sum(d .* (d .- 1)) ÷ 2 && isapprox(sum(sum, values(qs)), Vn_motifs(m, 2)) && isapprox(sum(sum, values(qs)), observed_total + sum(P .* (1 .- P)) / 2, atol=1e-5)
    val!("total", observed_total); val!("total-mean", Vn_motifs(m, 2); digits=1); val!("total-sd", Vn_sigma(m, 2); digits=1)
    val!("total-surplus", sum(P .* (1 .- P)) / 2; digits=1); val!("total-equal", sum(k[i] * k[j] for (i, j) in pairs) / n⊤; digits=0)
    val!("cooccurring", count(>(0), values(count_V)))

    # ---- which layer is ⊥? a network with two components, clubs numbered 4 to 7 --------------------------------
    E = Graphs.SimpleGraph(8); foreach(e -> Graphs.add_edge!(E, e...), ((1, 4), (1, 5), (2, 4), (3, 4), (3, 5), (6, 8), (7, 8)))
    @assert findall(==(1), Graphs.bipartite_map(E)) == [1, 2, 3, 6, 7]

    withzero = BiCM(d⊥=[2, 1, 1, 0], d⊤=[2, 1, 1]); solve_model!(withzero)
    @assert isapprox(Ĝ(withzero)[1:3, :], T, atol=1e-6) && all(iszero, Ĝ(withzero)[4, :])

    # ---- DBiCM: users and posts ----------------------------------------------------------------------------
    H = Graphs.SimpleDiGraph(8)
    foreach(e -> Graphs.add_edge!(H, e...), ((1, 5), (1, 6), (2, 6), (2, 7), (3, 7), (4, 8), (5, 2), (6, 3), (7, 4), (8, 1)))
    m = DBiCM(H); solve_model!(m)
    P⁺, P⁻ = Ĝ(m, channel=:to_top), Ĝ(m, channel=:to_bottom)
    single = BiCM(d⊥=[2, 2, 1, 1], d⊤=[1, 2, 2, 1]); solve_model!(single)
    @assert isapprox(P⁺, Ĝ(single), atol=1e-7) && isapprox(P⁻, fill(1/4, 4, 4), atol=1e-7)
    @assert isapprox(V_motifs(m, 1, 2, kind=:path), sum(P⁺[1, :] .* P⁻[2, :])) && isapprox(V_motifs(m, 1, 2, kind=:path), 0.5, atol=1e-6)

    # ---- exercises -----------------------------------------------------------------------------------------
    pairs⊤ = [(a, b) for a in 1:n⊤ for b in a+1:n⊤]
    q⊤ = Dict(p => P[:, p[1]] .* P[:, p[2]] for p in pairs⊤); V⊤ = Dict(p => dot(B[:, p[1]], B[:, p[2]]) for p in pairs⊤)
    tail⊤ = Dict(p => sum(poisson_binomial(q⊤[p])[V⊤[p]+1:end]) for p in pairs⊤)
    largest = argmax(V⊤); smallest = minimum(values(tail⊤))
    println("   organisations: largest V ", largest, " ", V⊤[largest], ", smallest tail ", smallest, " at ", [p for p in pairs⊤ if tail⊤[p] ≈ smallest])
    @assert count(==(V⊤[largest]), values(V⊤)) == 1
    val!("top-largest-a", largest[1]); val!("top-largest-b", largest[2]); val!("top-V", V⊤[largest]); val!("top-mean", sum(q⊤[largest])); val!("top-sd", sd(q⊤[largest]))
    val!("top-da", d[largest[1]]); val!("top-db", d[largest[2]]); val!("top-tail", tail⊤[largest]); val!("top-smallest", smallest)
    val!("top-pairs", length(pairs⊤)); val!("top-total", sum(values(V⊤))); val!("top-total-mean", sum(sum, values(q⊤)); digits=1)
end
