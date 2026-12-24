# Numbers of chapter 9: exact variance of motifs, large networks
include("common.jl")
const M = MaxEntropyGraphs
const MOTIFS = (M1, M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13)
const STATES = ((1, 0), (0, 1), (1, 1), (0, 0))     # (a_ij, a_ji) for the states →, ←, ↔, ∅
# the states of the dyads (i,j), (j,k), (k,i) in which three nodes form each motif, found with the functions of the package
const CONFIGURATIONS = let found = [NTuple{3, Int}[] for _ in 1:13]
    for s in Iterators.product(1:4, 1:4, 1:4)
        A = zeros(Int, 3, 3)
        for (k, (i, j)) in enumerate(((1, 2), (2, 3), (3, 1)))
            A[i, j], A[j, i] = STATES[s[k]]
        end
        foreach(m -> MOTIFS[m](A) > 0 && push!(found[m], s), 1:13)
    end
    found
end
const MULTIPLICITY = [6 ÷ length(c) for c in CONFIGURATIONS]     # times that a triple is counted by the package

reversed(s) = s == 1 ? 2 : s == 2 ? 1 : s

"""
Theorem th:motif-variance as it is written in the text, with loops over all dyads and all triples. `dyad(i, j)` returns the
probabilities of the four states. Returns the mean, the first-order term (states of the dyads) and the sum over single triples.
"""
function motif_variance(dyad, N, m)
    p = [i == j ? (0.0, 0.0, 0.0, 0.0) : dyad(i, j) for i in 1:N, j in 1:N]
    # probability of the motif for the triple (i,j,k), given the state s of (i,j)
    h(i, j, k, s) = sum(p[j, k][c[2]] * p[k, i][c[3]] for c in CONFIGURATIONS[m] if c[1] == s; init=0.0)
    first, rest, mean = 0.0, 0.0, 0.0
    for i in 1:N, j in i+1:N
        S = [sum(h(i, j, k, s) for k in 1:N if k != i && k != j) for s in 1:4]
        S̄ = sum(p[i, j] .* S)
        first += sum(p[i, j] .* (S .- S̄) .^ 2)
        for k in j+1:N
            π = sum(p[i, j][s] * h(i, j, k, s) for s in 1:4)
            r = π * (1 - π) - sum(sum(p[a, b][s] * (h(a, b, c, s) - π)^2 for s in 1:4) for (a, b, c) in ((i, j, k), (j, k, i), (k, i, j)))
            @assert r > -1e-14
            rest += r
            mean += π
        end
    end
    n = MULTIPLICITY[m]
    return n * mean, n^2 * first, n^2 * rest
end

"All directed networks with 3 nodes: mean and variance of a metric if each of the 64 networks has the same probability"
function all_directed(X)
    v = Float64[]
    for s in Iterators.product(STATES, STATES, STATES)
        A = zeros(Int, 3, 3)
        for ((i, j), (x, y)) in zip(((1, 2), (2, 3), (3, 1)), s)
            A[i, j], A[j, i] = x, y
        end
        push!(v, X(A))
    end
    μ = sum(v) / 64
    return μ, sum(abs2, v .- μ) / 64
end

"All undirected networks with N nodes: the expected value of f(A) if each network has the same probability"
function average_all(f, N)
    pairs = [(i, j) for i in 1:N for j in i+1:N]
    A, total = zeros(N, N), 0.0
    for code in 0:2^length(pairs)-1
        for (k, (i, j)) in enumerate(pairs)
            A[i, j] = A[j, i] = (code >> (k - 1)) & 1
        end
        total += f(A)
    end
    return total / 2^length(pairs)
end

numbers("ch09") do
    # ---- by hand ------------------------------------------------------------------------------------------------
    @assert length.(CONFIGURATIONS) == [3, 6, 6, 3, 6, 3, 6, 3, 2, 6, 3, 6, 1] && sum(length, CONFIGURATIONS) == 54
    @assert MULTIPLICITY == [2, 1, 1, 2, 1, 2, 1, 2, 3, 1, 2, 1, 6]
    # directed ring of three nodes: every link has probability 1/2
    ring3 = solved(DBCM(Graphs.cycle_digraph(3)))
    @assert all(isapprox(ring3.Ĝ[i, j], i == j ? 0 : 1/2, atol=1e-6) for i in 1:3, j in 1:3)
    quarter(i, j) = (0.25, 0.25, 0.25, 0.25)
    @assert all(motif_variance(quarter, 3, 9) .≈ (3/32, 9 * 3/1024, 9 * 28/1024)) && all(all_directed(M9) .≈ (3/32, 9 * 31/1024))
    @assert isapprox(metric_sigma(ring3, M9), 0, atol=1e-6) && isapprox(metric_sigma(ring3, M9, method=:exact)^2, 9 * 31/1024, atol=1e-6)
    @assert all(motif_variance(quarter, 3, 13) .≈ (6/64, 36 * 9/4096, 36 * 54/4096)) && all(all_directed(M13) .≈ (6/64, 36 * 63/4096))
    @assert isapprox(metric_sigma(ring3, M13)^2, 36 * 6/4096, atol=1e-6)
    # undirected ring of five nodes
    ring5 = solved(UBCM(Graphs.cycle_graph(5)))
    @assert isapprox(metric_sigma(ring5, triangles, method=:exact)^2, 45/32 + 10/16, atol=1e-6)
    @assert isapprox(metric_sigma(ring5, wedges, method=:exact)^2, 22.5 + 30/16, atol=1e-6)
    tri(A) = triangles(A, check_directed=false); wed(A) = wedges(A, check_directed=false)
    @assert average_all(A -> tri(A) * wed(A), 5) - 1.25 * 7.5 ≈ 5.625 + 0.9375
    val!("ring5-correlation", 6.5625 / sqrt(2.03125 * 24.375))

    # ---- the food web ------------------------------------------------------------------------------------------------
    F = chesapeake()
    d = solved(DBCM(F))
    observed = Int.(motifs(Graphs.adjacency_matrix(F)))
    μ, first, exact = metric_mean(d, motifs), metric_sigma(d, motifs), metric_sigma(d, motifs, method=:exact)
    L = Graphs.ne(F)
    val!("fw-N", Graphs.nv(F)); val!("fw-L", L); val!("fw-U", length(d.f))
    links_of = [2, 2, 3, 2, 3, 4, 3, 4, 3, 4, 4, 5, 6]
    @assert links_of == [sum(sum(STATES[s]) for s in c[1]) for c in CONFIGURATIONS]
    for k in 1:13
        val!("fw-M$k-obs", observed[k])
        val!("fw-M$k-mean", μ[k])
        val!("fw-M$k-sd1", first[k])
        val!("fw-M$k-sd", exact[k])
        val!("fw-M$k-z1", (observed[k] - μ[k]) / first[k])
        val!("fw-M$k-z", (observed[k] - μ[k]) / exact[k])
        # expected number of times that a link is part of the motif
        val!("fw-M$k-perlink", links_of[k] * μ[k] / MULTIPLICITY[k] / L)
    end
    val!("fw-M9-triples", μ[9] / 3; digits=1)
    val!("fw-M13-triples", μ[13] / 6; digits=3)
    states = [motif_variance((i, j) -> (p = d.Ĝ[i, j]; q = d.Ĝ[j, i]; (p * (1 - q), (1 - p) * q, p * q, (1 - p) * (1 - q))), 39, k) for k in (9, 13)]
    @assert states[1][1] ≈ μ[9] && sqrt(states[1][2] + states[1][3]) ≈ exact[9]
    @assert states[2][1] ≈ μ[13] && sqrt(states[2][2] + states[2][3]) ≈ exact[13]
    val!("fw-M9-sd-states", sqrt(states[1][2]))
    table!("zscores", (motif=1:13, first=(observed .- μ) ./ first, exact=(observed .- μ) ./ exact))
    # the cycle under the RBCM, also in the two largest food webs of the package
    for (name, web) in (("fw", F), ("florida", florida()), ("littlerock", littlerock()))
        foreach(v -> Graphs.has_edge(web, v, v) && Graphs.rem_edge!(web, v, v), Graphs.vertices(web))
        r = RBCM(web)
        solve_model!(r)
        val!("$name-M9-rbcm", metric_zscore(r, M9, method=:exact); digits=1)
        name == "fw" ? val!("fw-M9-rbcm1", metric_zscore(r, M9); digits=1) : val!("$name-N", Graphs.nv(web))
    end
    # the self-loop of the original data in the matrix formula of M13: tr(R³) with R = A .* A'
    raw = Matrix(Graphs.adjacency_matrix(chesapeakebay()))
    cube(A) = (R = A .* transpose(A); sum(R * R .* transpose(R)))
    loops = DBCM(d_out=vec(sum(raw, dims=2)), d_in=vec(sum(raw, dims=1)))
    solve_model!(loops); set_Ĝ!(loops); set_σ!(loops)
    val!("loop-obs", Int(cube(raw)))
    val!("loop-z", (cube(raw) - cube(loops.Ĝ)) / σₓ(loops, cube); digits=1)
    @assert observed[13] == 0

    # ---- classes of nodes -----------------------------------------------------------------------------------------------
    K = karate()
    m = solved(UBCM(K))
    val!("karate-mean", metric_mean(m, triangles))
    val!("karate-sd1", metric_sigma(m, triangles))
    val!("karate-sd", metric_sigma(m, triangles, method=:exact))
    x, f, U = m.xᵣ, m.f, length(m.f)
    p(a, b) = x[a] * x[b] / (1 + x[a] * x[b])
    classes(weight) = sum(f[a] * weight(a, b) * weight(a, b, c) * p(a, b) * p(b, c) * p(c, a) for a in 1:U, b in 1:U, c in 1:U) / 6
    correct(a, b) = f[b] - (a == b); correct(a, b, c) = f[c] - (a == c) - (b == c)
    wrong(a, b) = f[b]; wrong(a, b, c) = f[c]
    @assert classes(correct) ≈ metric_mean(m, triangles)
    val!("karate-U", U)
    val!("karate-wrong", classes(wrong); digits=1)
    val!("karate-wrong-percent", 100 * (classes(wrong) / classes(correct) - 1); digits=0)
    # path of five nodes: two classes
    path = solved(UBCM(Graphs.path_graph(5)))
    paa, pab, pbb = path.Ĝ[2, 3], path.Ĝ[1, 2], path.Ĝ[1, 5]
    @assert isapprox(2paa + 2pab, 2, atol=1e-6) && isapprox(3pab + pbb, 1, atol=1e-6)
    Daa, Dab, Dbb = paa^2 + 2pab^2, 2paa * pab + pab * pbb, 3pab^2
    v(p) = p * (1 - p)
    @assert (3paa * Daa + 6pab * Dab + pbb * Dbb) / 3 ≈ metric_mean(path, triangles)
    @assert paa^3 + 6paa * pab^2 + 3pab^2 * pbb ≈ metric_mean(path, triangles)
    @assert sqrt(3v(paa) * Daa^2 + 6v(pab) * Dab^2 + v(pbb) * Dbb^2) ≈ metric_sigma(path, triangles)
    for (name, value) in (("paa", paa), ("pab", pab), ("pbb", pbb), ("Daa", Daa), ("Dab", Dab), ("Dbb", Dbb),
                          ("mean", metric_mean(path, triangles)), ("sd1", metric_sigma(path, triangles)), ("sd", metric_sigma(path, triangles, method=:exact)))
        val!("path-$name", value; digits=3)
    end
    Waa, Wab, Wbb = 3paa^2 + 2pab^2, 3paa * pab + 2pab * pbb, 3pab^2 + 2pbb^2
    val!("path-wrong", (9paa * Waa + 12pab * Wab + 4pbb * Wbb) / 6; digits=2)

    # a large network with a few nodes of very high degree
    B = Graphs.barabasi_albert(10_000, 6, rng=Xoshiro(161))
    b = UBCM(B)
    solve_model!(b)
    metric_sigma(b, triangles, method=:exact)
    @assert minimum(@elapsed(metric_sigma(b, triangles, method=:exact)) for _ in 1:5) < 0.01     # "about a millisecond" in the text
    UB = length(b.f)
    val!("ba-N", Graphs.nv(B)); val!("ba-L", Graphs.ne(B)); val!("ba-U", UB)
    val!("ba-bound", floor(Int, 2sqrt(Graphs.ne(B))))
    val!("ba-triples", texsci(binomial(10_000, 3)))
    val!("ba-cube", texsci(UB^3))
    val!("ba-obs", Int(triangles(B)))
    val!("ba-mean", metric_mean(b, triangles); digits=0)
    val!("ba-sd1", metric_sigma(b, triangles); digits=0)
    val!("ba-sd", metric_sigma(b, triangles, method=:exact); digits=0)
    val!("ba-z", metric_zscore(b, triangles, method=:exact); digits=1)
    # networks from this model, each fitted again without its nodes without links
    Z = map(rand(b, 400; rng=Xoshiro(1))) do g
        metric_zscore(fitted(UBCM, Graphs.induced_subgraph(g, findall(>(0), Graphs.degree(g)))[1]), triangles, method=:exact)
    end
    val!("ba-refit-mean", sum(Z) / length(Z); digits=1)
    # the same sum without the corrections for nodes that occur twice
    PB = [b.xᵣ[i] * b.xᵣ[j] / (1 + b.xᵣ[i] * b.xᵣ[j]) for i in 1:UB, j in 1:UB]
    wrong_mean = sum(b.f[i] * b.f[j] * PB[i, j] * sum(b.f[k] * PB[i, k] * PB[k, j] for k in 1:UB) for i in 1:UB, j in 1:UB) / 6
    val!("ba-wrong-percent", 100 * (wrong_mean / metric_mean(b, triangles) - 1); digits=1)
    val!("ba-wrong-sigma", (wrong_mean - metric_mean(b, triangles)) / metric_sigma(b, triangles, method=:exact); digits=1)

    # ---- exercises ----------------------------------------------------------------------------------------------------------
    # ring of four nodes, all probabilities 2/3
    ring4 = solved(UBCM(Graphs.cycle_graph(4)))
    @assert isapprox(metric_sigma(ring4, triangles, method=:exact)^2, 992/729, atol=1e-6) && 768/992 ≈ 24/31
    # a hub (probability q) and n other nodes (probability p)
    q₁, p₁, n = 0.7, 0.3, 6
    hub = [i == j ? 0.0 : (i == 1 || j == 1) ? q₁ : p₁ for i in 1:n+1, j in 1:n+1]
    @assert tri(hub) ≈ n * (n - 1) / 2 * q₁^2 * p₁ + n * (n - 1) * (n - 2) / 6 * p₁^3
    # another food web: first-order and exact z-scores, and a sample
    S = stmarks()
    foreach(v -> Graphs.has_edge(S, v, v) && Graphs.rem_edge!(S, v, v), Graphs.vertices(S))
    s = solved(DBCM(S))
    val!("st-N", Graphs.nv(S)); val!("st-L", Graphs.ne(S))
    z1, z = metric_zscore(s, motifs), metric_zscore(s, motifs, method=:exact)
    changed = [k for k in 1:13 if (abs(z1[k]) > 2) != (abs(z[k]) > 2)]
    @assert changed == [8, 11]      # named in the solution
    for k in (2, 3, 6, 8, 9, 11)
        val!("st-M$k-z1", z1[k]); val!("st-M$k-z", z[k])
    end
    @assert [k for k in 1:13 if abs(z[k]) > 2] == [2, 3, 6, 9]
    counts = [M8(Graphs.adjacency_matrix(g)) for g in rand(s, 5000, rng=Xoshiro(161))]
    x̄ = sum(counts) / 5000
    s² = sum(abs2, counts .- x̄) / 4999
    μ₄ = sum((counts .- x̄) .^ 4) / 5000
    val!("st-M8-sd1", metric_sigma(s, M8)); val!("st-M8-sd", metric_sigma(s, M8, method=:exact))
    val!("st-M8-sample", sqrt(s²); digits=1)
    val!("st-M8-sample-se", sqrt((μ₄ - s²^2) / 5000) / (2sqrt(s²)); digits=1)
end
