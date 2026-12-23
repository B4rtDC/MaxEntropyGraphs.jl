# Numbers of chapter 8: expected value and variance of a metric
include("common.jl")
const M = MaxEntropyGraphs

"Mean and variance of X over all networks with N nodes in which every link has probability 1/2"
function all_networks(X, N)
    pairs = [(i, j) for i in 1:N for j in i+1:N]
    A = zeros(N, N)
    values = map(0:2^length(pairs)-1) do code
        for (k, (i, j)) in enumerate(pairs)
            A[i, j] = A[j, i] = (code >> (k - 1)) & 1
        end
        X(A)
    end
    μ = sum(values) / length(values)
    return μ, sum(abs2, values .- μ) / length(values)
end

# the same metrics, written so that they accept the expected matrix without a test for symmetry
tri(A) = triangles(A, check_dimensions=false, check_directed=false)
wed(A) = wedges(A, check_dimensions=false, check_directed=false)
squ(A) = squares(A, check_dimensions=false, check_directed=false)
annd(i) = A -> ANND(A, i, check_dimensions=false, check_directed=false)
wed_square(A) = sum(k * (k - 1) / 2 for k in sum(A, dims=1))    # contains a_ij²
clustering(A) = 3tri(A) / wed(A)
isolated(A) = sum(prod(1 - A[i, j] for j in axes(A, 2) if j != i) for i in axes(A, 1))
sum_squares(W) = sum(abs2, W)

"Distribution of the sum of independent Bernoulli variables with probabilities v: element k is P(sum = k-1)"
function poisson_binomial(v)
    d = [1.0]
    for p in v
        d = [d; 0.0] .* (1 - p) .+ [0.0; d] .* p
    end
    return d
end

"Exact expected value of the ANND of node i, and the probability that i has no links"
function annd_exact(P, i)
    N = size(P, 1)
    total = 0.0
    for j in 1:N
        j == i && continue
        K = poisson_binomial([P[i, l] for l in 1:N if l != i && l != j])
        m = sum(P[j, l] for l in 1:N if l != i && l != j)
        total += P[i, j] * (1 + m) * sum(K[k] / k for k in eachindex(K))
    end
    return total, prod(1 - P[i, l] for l in 1:N if l != i)
end

mean_sd(v) = (μ = sum(v) / length(v); (μ, sqrt(sum(abs2, v .- μ) / (length(v) - 1))))

numbers("ch08") do
    # the point that is typed in the figure of the share of the first order: N = 1000, p = 0.01
    let c = 998 * 0.01^2, p = 0.01; @assert round(sqrt(3c / (3c + (1 - p) * (1 + 2p))), digits=3) == 0.478; end
    # ---- by hand: the ring of five nodes, all networks equally likely -------------------------------------
    ring = solved(UBCM(Graphs.cycle_graph(5)))
    @assert all(isapprox(ring.Ĝ[i, j], i == j ? 0 : 1/2, atol=1e-6) for i in 1:5, j in 1:5)
    @assert all(all_networks(tri, 5) .≈ (1.25, 1.40625 + 0.625))
    @assert all(all_networks(wed, 5) .≈ (7.5, 24.375))
    @assert isapprox(wed_square(ring.Ĝ), 5, atol=1e-6) && isapprox(metric_sigma(ring, triangles)^2, 1.40625, atol=1e-6)
    @assert isapprox(metric_sigma(ring, triangles, method=:exact)^2, 2.03125, atol=1e-6)
    @assert isapprox(metric_sigma(ring, wedges)^2, 22.5, atol=1e-6)
    @assert annd(1)([i == j ? 0.0 : 0.5 for i in 1:5, j in 1:5]) ≈ 2 && all_networks(annd(1), 5)[1] ≈ 2.34375

    # ring of four nodes (exercise): p = 2/3
    ring4 = solved(UBCM(Graphs.cycle_graph(4)))
    @assert isapprox(metric_mean(ring4, triangles), 32/27, atol=1e-6) && isapprox(metric_mean(ring4, wedges), 16/3, atol=1e-6)
    @assert isapprox(metric_sigma(ring4, triangles)^2, 256/243, atol=1e-6)
    @assert isapprox(metric_sigma(ring4, triangles, method=:exact)^2, 256/243 + 224/729, atol=1e-6)
    @assert isapprox(metric_sigma(ring4, wedges)^2, 6 * 2/9 * (8/3)^2, atol=1e-6)

    # ---- the karate club ------------------------------------------------------------------------------------
    G = karate()
    m = solved(UBCM(G))
    P = m.Ĝ
    val!("networks", texsci(2.0^561))
    val!("tri-obs", Int(triangles(G)))
    val!("tri-mean", metric_mean(m, triangles))
    val!("tri-sd1", metric_sigma(m, triangles))
    val!("tri-sd", metric_sigma(m, triangles, method=:exact))
    val!("tri-z1", metric_zscore(m, triangles))
    val!("tri-z", metric_zscore(m, triangles, method=:exact))
    share = (metric_sigma(m, triangles) / metric_sigma(m, triangles, method=:exact))^2
    val!("tri-share", 100share; digits=0)
    val!("tri-rho", sqrt(share); digits=3)
    val!("tri-gain-theory", 1 / (1 - share); digits=1)
    val!("wed-obs", Int(wedges(G)))
    val!("wed-square", wed_square(P))
    val!("wed-mean", metric_mean(m, wedges))
    val!("wed-diff", metric_mean(m, wedges) - wed_square(P))
    val!("wed-sd1-square", σₓ(m, wed_square))
    val!("wed-sd1", metric_sigma(m, wedges))
    val!("wed-sd", metric_sigma(m, wedges, method=:exact))
    val!("wed-z", metric_zscore(m, wedges, method=:exact))
    val!("links-sd", metric_sigma(m, gradient=(i, j) -> 1/2))
    @assert metric_sigma(m, gradient=(i, j) -> 1/2)^2 ≈ metric_mean(m, wedges) - wed_square(P)

    # average nearest neighbour degree: observed, plug-in, numerator without squares, exact
    for (name, i) in (("a", 1), ("b", 17), ("c", 12))
        k = sum(P[i, :])
        exact, empty = annd_exact(P, i)
        val!("annd-$name-node", i)
        val!("annd-$name-degree", Int(round(k)))
        val!("annd-$name-obs", ANND(G, i))
        val!("annd-$name-plugin", ANND(P, i))
        val!("annd-$name-linear", sum(P[i, j] * (1 + sum(P[j, :]) - P[i, j]) for j in 1:34 if j != i) / k)
        val!("annd-$name-exact", exact)
        val!("annd-$name-empty", 100empty; digits=0)
        val!("annd-$name-given", exact / (1 - empty))
        val!("annd-$name-sd1", metric_sigma(m, ANND, i))
        val!("annd-$name-z1", (ANND(G, i) - ANND(P, i)) / metric_sigma(m, ANND, i))
        val!("annd-$name-z2", (ANND(G, i) - exact) / metric_sigma(m, ANND, i))
    end

    # ---- dependent directions: rhesus macaques ----------------------------------------------------------------
    R = rhesus_binary()
    r = solved(RBCM(R))
    val!("recip-obs", reciprocity(R); digits=3)
    val!("recip-plugin", reciprocity(r.Ĝ); digits=3)
    val!("recip-mean", metric_mean(r, reciprocity); digits=3)
    for (name, X) in (("L", reciprocated_links), ("M5", M5), ("M8", M8), ("M9", M9), ("M13", M13))
        val!("rh-$name-obs", Int(X(R)))
        val!("rh-$name-plugin", X(r.Ĝ); digits=1)
        val!("rh-$name-mean", metric_mean(r, X); digits=1)
        val!("rh-$name-sd-entries", σₓ(r, X))
        val!("rh-$name-sd-states", metric_sigma(r, X))
        val!("rh-$name-sd", metric_sigma(r, X, method=:exact))
    end
    val!("rh-M8-factor", metric_sigma(r, M8, method=:exact) / σₓ(r, M8); digits=1)
    val!("rh-M9-factor", σₓ(r, M9) / metric_sigma(r, M9, method=:exact); digits=1)
    # one dyad with p = q = 0.1 and probability 0.08 of a reciprocated pair (exercise)
    p, q, b = 0.1, 0.1, 0.08
    @assert b * (1 - b) ≈ 0.0736 && q^2 * p * (1 - p) + p^2 * q * (1 - q) + 2p * q * (b - p * q) ≈ 0.0032

    # ---- squares of weights: rhesus macaques, undirected ---------------------------------------------------------
    W = rhesus_undirected()
    c = solved(CReM(W))
    rate(i, j) = c.θ[i] + c.θ[j]
    pairs = [(i, j) for i in 1:16 for j in i+1:16]
    # ⟨wⁿ⟩ = f n!/rⁿ; every pair occurs twice in the sum over the matrix
    w2_mean = sum(2 * 2c.Ĝ[i, j] / rate(i, j)^2 for (i, j) in pairs)
    w2_sd = sqrt(sum(4 * (24c.Ĝ[i, j] - 4c.Ĝ[i, j]^2) / rate(i, j)^4 for (i, j) in pairs))
    @assert w2_mean ≈ sum(abs2, c.Ŵ) + sum(abs2, c.σʷ)
    w2_obs, w2_sd1 = sum_squares(W.weights), σₓ(c, sum_squares, layer=:weighted)
    val!("w2-obs", w2_obs; digits=0)
    val!("w2-plugin", sum_squares(c.Ŵ); digits=0)
    val!("w2-sd1", w2_sd1; digits=0)
    val!("w2-z1", (w2_obs - sum_squares(c.Ŵ)) / w2_sd1)
    val!("w2-mean", w2_mean; digits=0)
    val!("w2-sd", w2_sd; digits=0)
    val!("w2-z", (w2_obs - w2_mean) / w2_sd)

    # ---- the error of the first order: taylor_error ------------------------------------------------------------------
    n = 2000
    val!("n", n)
    val!("n-large", 20_000)
    function row!(name, model, X, digits, reference; kwargs...)
        res = taylor_error(model, X; n=n, rng=Xoshiro(161), kwargs...)
        for (field, x) in (("plugin", res.plugin), ("sd1", res.σ_delta), ("mean", res.plugin + res.bias), ("mean-se", res.bias_se),
                           ("sd", res.σ), ("sd-se", res.σ_se), ("ref-mean", reference[1]), ("ref-sd", reference[2]))
            val!("te-$name-$field", x; digits=digits)
        end
        val!("te-$name-gain", (res.σ / res.bias_se)^2 / n; digits=1)
        return res
    end
    sample(X) = mean_sd([X(Graphs.adjacency_matrix(g)) for g in rand(m, 20_000, rng=Xoshiro(3))])
    row!("tri", m, tri, 2, (metric_mean(m, triangles), metric_sigma(m, triangles, method=:exact)))
    row!("squ", m, squ, 2, (squ(P), sample(squ)[2]))
    row!("annd", m, annd(12), 2, (annd_exact(P, 12)[1], sample(annd(12))[2]))
    row!("w2", c, sum_squares, 0, (w2_mean, w2_sd); layer=:weighted)
    second = taylor_error(m, annd(12), method=:second_order, n=100_000, rng=Xoshiro(161))
    val!("annd-second", second.bias; digits=1)
    val!("annd-second-mean", second.plugin + second.bias; digits=1)
    val!("annd-bias", annd_exact(P, 12)[1] - second.plugin; digits=1)

    # figure: X against its linear part L in sampled networks
    function scatter!(name, X, n)
        ∇ = M.ReverseDiff.gradient(X, P)
        nets = [Matrix{Float64}(Graphs.adjacency_matrix(g)) for g in rand(m, n, rng=Xoshiro(11))]
        x, l = X.(nets), [sum(∇ .* (A .- P)) for A in nets]
        table!("scatter-$name", (l=round.(l[1:400], digits=3), x=round.(x[1:400], digits=3)))
        x̄, l̄ = sum(x) / n, sum(l) / n
        β = sum((x .- x̄) .* (l .- l̄)) / sum(abs2, l .- l̄)
        ends = collect(extrema(l[1:400]))
        table!("line-$name", (l=ends, first=X(P) .+ ends, fit=x̄ .+ β .* (ends .- l̄)))
        return β
    end
    val!("slope-tri", scatter!("tri", tri, 4000))
    val!("slope-annd", scatter!("annd", annd(12), 4000); digits=1)

    # ---- exercises ----------------------------------------------------------------------------------------------------
    val!("isolated", isolated(P))
    # homogeneous network: share of the first order in the variance of the number of triangles
    first_share(N, p) = (c = (N - 2) * p^2; 3c / (3c + (1 - p) * (1 + 2p)))
    @assert first_share(5, 1/2) ≈ 1.40625 / 2.03125 && first_share(4, 2/3) ≈ (256/243) / (256/243 + 224/729)
    val!("er-count", binomial(1000, 3) * 0.01^3; digits=0)
    val!("er-common", 998 * 0.01^2; digits=3)
    val!("er-share", 100first_share(1000, 0.01); digits=0)
    val!("er-ratio", sqrt(first_share(1000, 0.01)))
    val!("er-z", 2.6 * sqrt(first_share(1000, 0.01)); digits=1)
    val!("one-ratio-half", sqrt(first_share(3, 1/2)); digits=2)
    val!("one-ratio-tenth", sqrt(first_share(3, 1/10)); digits=2)
    val!("dyad-ratio", sqrt(0.0736 / 0.0032); digits=1)
    # clustering coefficient
    res = taylor_error(m, clustering, n=n, rng=Xoshiro(1))
    val!("C-obs", clustering(Matrix{Float64}(Graphs.adjacency_matrix(G))); digits=3)
    val!("C-er", 78/561; digits=3)
    val!("C-plugin", res.plugin; digits=3)
    val!("C-sd1", res.σ_delta; digits=3)
    val!("C-mean", res.plugin + res.bias; digits=3)
    val!("C-mean-se", res.bias_se; digits=4)
    val!("C-sd", res.σ; digits=3)
    val!("C-z", (3triangles(G) / wedges(G) - res.plugin - res.bias) / res.σ; digits=1)
end
