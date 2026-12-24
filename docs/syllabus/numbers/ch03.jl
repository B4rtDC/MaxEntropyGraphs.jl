# Numbers and figures of chapter 3, binary networks: UBCM, DBCM and RBCM
include("common.jl")
using Statistics: mean, std, quantile

adj(G) = Matrix(Graphs.adjacency_matrix(G))
# average degree of the neighbours of every node; NaN for a node without links
function annd(G)
    k = Graphs.degree(G)
    return [k[i] == 0 ? NaN : sum(k[j] for j in Graphs.neighbors(G, i)) / k[i] for i in Graphs.vertices(G)]
end
# distribution of the number of links that are returned: exact mean and standard deviation
reciprocated(m) = (metric_mean(m, reciprocated_links), metric_sigma(m, reciprocated_links, method=:exact))

"Expected value of f(A) by enumeration of all undirected networks, for independent links with probabilities P"
function enumerate_undirected(f, P)
    N = size(P, 1); pairs = [(i, j) for i in 1:N for j in i+1:N]; total = 0.0
    for s in 0:2^length(pairs)-1
        A = zeros(Int, N, N); p = 1.0
        for (b, (i, j)) in enumerate(pairs)
            A[i, j] = A[j, i] = (s >> (b - 1)) & 1
            p *= A[i, j] == 1 ? P[i, j] : 1 - P[i, j]
        end
        total += p * f(A)
    end
    return total
end

numbers("ch03") do
    # statements in the text about the food web, and products of the examples
    let F = chesapeake()
        @assert all(e -> !Graphs.has_edge(F, e.dst, e.src) || !isdisjoint((e.src, e.dst), (35, 36)), Graphs.edges(F)) && reciprocated_links(F) == 12
        @assert findall(iszero, Graphs.indegree(F)) == [37] && findall(iszero, Graphs.outdegree(F)) == [38, 39]      # input; output and respiration
        @assert round.(((1 / 3)^6, (2 / 9)^4 * (4 / 9)^2), digits=4) == (0.0014, 0.0005)
    end
    # ---- the path of five nodes, solved by hand ----------------------------------------------------------
    u = 1 + cbrt(2)
    pA, pB, pC = u / (1 + u), 1 / (1 + u), 1 / (1 + u^3)
    m = UBCM(d=[2, 2, 2, 1, 1]); solve_model!(m)
    P = Ĝ(m)
    @assert isapprox([P[1, 2], P[1, 4], P[4, 5]], [pA, pB, pC], atol=1e-7)
    @assert round.((u, pA, pB, pC), digits=3) == (2.260, 0.693, 0.307, 0.080)
    @assert all(isapprox.([enumerate_undirected(A -> sum(A[i, :]), P) for i in 1:5], [2, 2, 2, 1, 1], atol=1e-6))
    observed(A) = vec(sum(A, dims=1)) == [2, 2, 2, 1, 1]
    p_observed = enumerate_undirected(observed, P)
    @assert round(p_observed, digits=3) == 0.021
    @assert isapprox(7 * pA^2 * (1 - pA) * pB^2 * (1 - pB)^4 * (1 - pC), p_observed, atol=1e-7)     # seven networks
    @assert round(pA^2 * (1 - pA) * pB^2 * (1 - pB)^4 * (1 - pC), digits=4) == 0.0029
    @assert 3 * 0.5 + 6 * 0.25 + 0.125 == 3.125                                                      # Chung-Lu, exercise

    # ---- karate club -------------------------------------------------------------------------------------
    G = karate(); m = solved(UBCM(G)); P = m.Ĝ
    k = Graphs.degree(G); L = Graphs.ne(G); N = Graphs.nv(G)
    @assert (N, L, k[1], k[34], length(m.dᵣ)) == (34, 78, 16, 17, 11) && !Graphs.has_edge(G, 1, 34)
    x = m.xᵣ[m.dᵣ_ind]
    val!("p-1-34", P[1, 34]); val!("x-34", x[34]); val!("x-12", x[12]; digits=3)
    val!("residual", texsci(constraint_residual(m); digits=0))
    val!("sd-degree-34", sqrt(sum(P[34, :] .* (1 .- P[34, :]))); digits=1)

    # Chung-Lu: the value k_i k_j / 2L
    C = [i == j ? 0.0 : k[i] * k[j] / 2L for i in 1:N, j in 1:N]
    capped = min.(C, 1)
    @assert count(>(1), C) == 2 * 5                                       # five pairs
    val!("cl-1-34", C[1, 34]); val!("cl-links", sum(capped) / 2; digits=1)
    val!("cl-degree-34", sum(capped[34, :]); digits=1)
    val!("triangles-observed", triangles(G)); val!("triangles-ubcm", triangles(P); digits=1); val!("triangles-cl", triangles(capped); digits=1)
    first_node = m.d_ind
    pairs = [(a, b) for a in eachindex(m.dᵣ) for b in a:length(m.dᵣ) if a != b || m.f[a] > 1]
    table!("chunglu", (cl = [m.dᵣ[a] * m.dᵣ[b] / 2L for (a, b) in pairs], p = [m.xᵣ[a] * m.xᵣ[b] / (1 + m.xᵣ[a] * m.xᵣ[b]) for (a, b) in pairs]))

    # degrees of the neighbours: 10,000 samples
    S = rand(m, 10_000; rng=Xoshiro(1))
    observed_annd = annd(G); sampled = reduce(hcat, annd.(S))
    rows = map(m.dᵣ) do d
        nodes = findall(==(d), k)
        class = [mean(filter(!isnan, v)) for v in eachcol(sampled[nodes, :]) if !all(isnan, v)]
        (mean(observed_annd[nodes]), mean(class), quantile(class, 0.025), quantile(class, 0.975))
    end
    columns = (k = m.dᵣ, obs = first.(rows), mean = getindex.(rows, 2), low = getindex.(rows, 3), high = getindex.(rows, 4))
    table!("annd", columns)
    table!("annd-sparse", (k = [0, 18], annd = fill(sum(abs2, k) / 2L, 2)))
    foreach(r -> println("   ", r), zip(columns...))
    for (d, name) in ((2, "2"), (16, "16"), (17, "17"))
        c = findfirst(==(d), m.dᵣ)
        val!("annd-obs-$name", columns.obs[c]; digits=1); val!("annd-mean-$name", columns.mean[c]; digits=d == 2 ? 0 : 1)
        val!("annd-low-$name", columns.low[c]; digits=1); val!("annd-high-$name", columns.high[c]; digits=1)
    end
    r = Graphs.assortativity.(S); r_obs = Graphs.assortativity(G)
    ends = [(k[Graphs.src(e)], k[Graphs.dst(e)]) for e in Graphs.edges(G)]
    a, b = [first.(ends); last.(ends)], [last.(ends); first.(ends)]
    @assert isapprox(r_obs, mean((a .- mean(a)) .* (b .- mean(b))) / mean((a .- mean(a)) .^ 2))       # it is a correlation
    rng = Xoshiro(2)
    er = [Graphs.assortativity(Graphs.erdos_renyi(N, L / binomial(N, 2); rng=rng)) for _ in 1:10_000]
    val!("assort-obs", r_obs); val!("assort-ubcm", mean(r)); val!("assort-ubcm-sd", std(r)); val!("assort-er", mean(er)); val!("assort-er-sd", std(er))
    val!("assort-share", 100 * mean(r .<= r_obs); digits=0)
    val!("isolated", sum(prod(1 - P[i, j] for j in 1:N if j != i) for i in 1:N); digits=1)

    # ---- directed networks -------------------------------------------------------------------------------
    zs = Dict{String, Vector{Float64}}()
    for (name, D) in (("rhesus", rhesus_binary()), ("food", chesapeake()))
        A = adj(D); L, n = Graphs.ne(D), Graphs.nv(D)
        dbcm, rbcm = solved(DBCM(D)), solved(RBCM(D))
        obs = reciprocated_links(D)
        μ, σ = reciprocated(dbcm); μr, σr = reciprocated(rbcm)
        # the formulas of the text, evaluated directly
        q = [dbcm.Ĝ[i, j] * dbcm.Ĝ[j, i] for i in 1:n for j in i+1:n]
        @assert isapprox(μ, 2sum(q)) && isapprox(σ, 2sqrt(sum(q .* (1 .- q)))) && isapprox(μr, obs, rtol=1e-6)
        val!("$name-links", L); val!("$name-rec", obs); val!("$name-r", reciprocity(D)); val!("$name-density", L / (n * (n - 1)))
        val!("$name-dbcm-rec", μ; digits=1); val!("$name-dbcm-rec-sd", σ; digits=1); val!("$name-dbcm-r", μ / L); val!("$name-dbcm-z", (obs - μ) / σ; digits=1)
        val!("$name-rbcm-rec", μr; digits=1); val!("$name-rbcm-rec-sd", σr; digits=1)
        val!("$name-rbcm-plugin", reciprocity(rbcm.Ĝ)); val!("$name-norec", count(iszero, reciprocated_degree(D)))
        zd, zr = metric_zscore(dbcm, motifs, method=:exact), metric_zscore(rbcm, motifs, method=:exact)
        table!("motifs-$name", (motif = 1:13, dbcm = zd, rbcm = zr))
        println("   DBCM ", round.(zd, digits=2)); println("   RBCM ", round.(zr, digits=2))
        for i in (2, 5, 8, 10, 12)
            val!("$name-dbcm-m$i", zd[i]; digits=1); val!("$name-rbcm-m$i", zr[i]; digits=1)
        end
        val!("$name-rbcm-maxz", maximum(abs, zr); digits=1)
        zs[name] = zd
    end
    @assert all(abs.(zs["rhesus"][[1, 3, 4, 6, 7, 9, 11, 12, 13]]) .< 2) && all(abs.(zs["rhesus"][[2, 5, 8, 10]]) .> 2)
    @assert count(>(2), abs.(zs["food"])) == 1

    # ---- the ring of four nodes --------------------------------------------------------------------------
    R = Graphs.SimpleDiGraph(4); foreach(i -> Graphs.add_edge!(R, i, mod1(i + 1, 4)), 1:4)
    dbcm, rbcm = DBCM(R), RBCM(R); solve_model!(dbcm); solve_model!(rbcm)
    @assert isapprox(Ĝ(dbcm)[1, 2], 1/3, atol=1e-7) && isapprox(metric_mean(dbcm, reciprocated_links), 4/3, atol=1e-6)
    @assert isapprox(MaxEntropyGraphs.p⭢(rbcm, 1, 2), 1/3, atol=1e-7) && metric_mean(rbcm, reciprocated_links) == 0

    # ---- exercises ---------------------------------------------------------------------------------------
    chain(N) = (C = Graphs.SimpleDiGraph(N); foreach(i -> Graphs.add_edge!(C, i, i + 1), 1:N-1); C)
    q = 0.6; for _ in 1:100; q -= (q^3 * (2q - 1) - 2 * (1 - q)^4) / (8q^3 - 3q^2 + 8 * (1 - q)^3); end      # Newton
    c4 = DBCM(chain(4)); solve_model!(c4); Q = Ĝ(c4)
    @assert isapprox([Q[2, 3], Q[3, 2], Q[1, 2], Q[2, 4], Q[1, 4]], [q, q, 1 - q, 1 - q, 2q - 1], atol=1e-6)
    @assert round.((q, 1 - q, 2q - 1, q^2), digits=3) == (0.607, 0.393, 0.214, 0.368)
    @assert round.((0.607^3 * 0.214, 2 * 0.393^4), digits=3) == (0.048, 0.048)
    @assert isapprox(metric_mean(c4, reciprocated_links), 2q^2, atol=1e-6)
    linked(x) = [i == j ? 0.0 : x[i] * x[j] / (1 + x[i] * x[j]) for i in eachindex(x), j in eachindex(x)]
    P = linked([5, 1, 1, 1, 1/5])                                            # the toy network of chapter 1
    @assert isapprox(vec(sum(P, dims=2)), [3, 2, 2, 2, 1])
    p_degrees = enumerate_undirected(A -> vec(sum(A, dims=1)) == [3, 2, 2, 2, 1], P)
    @assert isapprox(p_degrees, 6 * (5/6)^5 * (1/2)^4 / 6) && round(p_degrees, digits=3) == 0.025 && round(p_degrees / 6, digits=4) == 0.0042
    @assert isapprox(vec(sum(linked([2, 1, 1/2]), dims=2)), [7/6, 1, 5/6])
    @assert round((8/9)^6, digits=2) == 0.49 && round((1 - 1/999^2)^(1000 * 999 / 2), digits=2) == 0.61
    everglades_web = everglades()
    foreach(v -> Graphs.has_edge(everglades_web, v, v) && Graphs.rem_edge!(everglades_web, v, v), Graphs.vertices(everglades_web))
    m = DBCM(everglades_web); solve_model!(m); μ, σ = reciprocated(m); L = Graphs.ne(everglades_web)
    val!("everglades-nodes", Graphs.nv(everglades_web)); val!("everglades-links", L)
    val!("everglades-rec", reciprocated_links(everglades_web)); val!("everglades-r", reciprocity(everglades_web); digits=3)
    val!("everglades-dbcm-rec", μ; digits=1); val!("everglades-dbcm-sd", σ; digits=1); val!("everglades-dbcm-r3", μ / L; digits=3)
    val!("everglades-z", (reciprocated_links(everglades_web) - μ) / σ; digits=1)
    food = chesapeake(); val!("food-r3", reciprocity(food); digits=3)
    m = DBCM(food); solve_model!(m); val!("food-dbcm-r3", reciprocity(m); digits=3)
end
