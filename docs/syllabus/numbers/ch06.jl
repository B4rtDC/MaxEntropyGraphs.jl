# Numbers of chapter 6: continuous weights (CReM, DCReM, CRWCM)
include("common.jl")
using LinearAlgebra: Diagonal, dot
using Statistics: mean, std

rows(A) = vec(sum(A, dims=2))
approx(a, b) = isapprox(a, b; atol=1e-6, rtol=1e-6)
weight_matrix(G) = Matrix(transpose(G.weights))          # entry (i, j) is the weight of i → j

"Newton's method for the strengths of a two-step model with link probabilities `f` (undirected)"
function solve_rates(f, s, θ)
    N = length(s)
    pairs = [(i, j) for i in 1:N for j in 1:i-1 if f[i, j] > 0]
    L(θ) = all(θ[i] + θ[j] > 0 for (i, j) in pairs) ? sum(f[i, j] * log(θ[i] + θ[j]) for (i, j) in pairs) - dot(θ, s) : -Inf
    for _ in 1:200
        R = [f[i, j] > 0 ? 1 / (θ[i] + θ[j]) : 0.0 for i in 1:N, j in 1:N]
        g = rows(f .* R) .- s
        maximum(abs, g) < 1e-10 * maximum(s) && return θ, L(θ)
        V = f .* R .^ 2
        d = (V + Diagonal(rows(V))) \ g
        t = 1.0
        while L(θ + t * d) < L(θ) - 1e-12 * abs(L(θ)); t /= 2; end
        θ = θ + t * d
    end
    error("no solution")
end

"Joint model of links and continuous weights: Newton's method on the degree and strength equations"
function solve_one_step(k, s, α, β)
    N = length(k)
    function equations(α, β)
        r = [i == j ? Inf : β[i] + β[j] for i in 1:N, j in 1:N]
        p = [i == j ? 0.0 : 1 / (1 + r[i, j] * exp(α[i] + α[j])) for i in 1:N, j in 1:N]
        return p, r, [rows(p) .- k; rows(p ./ r) .- s]
    end
    for _ in 1:100
        p, r, g = equations(α, β)
        maximum(abs, g) < 1e-9 && return p, r
        w = p ./ r
        A, B, C = p .* (1 .- p), w .* (1 .- p), p .* (2 .- p) ./ r .^ 2
        full(M) = M + Diagonal(rows(M))
        d = [full(A) full(B); full(B) full(C)] \ g
        t = 1.0
        while maximum(abs, last(equations(α .+ t .* d[1:N], β .+ t .* d[N+1:end]))) > maximum(abs, g) ||
              any(β[i] + β[j] + t * (d[N+i] + d[N+j]) <= 0 for i in 1:N for j in 1:i-1); t /= 2; end
        α, β = α .+ t .* d[1:N], β .+ t .* d[N+1:end]
    end
    error("no solution")
end

numbers("ch06") do
    # ---- by hand -------------------------------------------------------------------------------------
    ring = solved(CReM(SimpleWeightedGraphs.SimpleWeightedGraph([1, 2, 3, 4], [2, 3, 4, 1], [1, 3, 1, 3])))
    @assert approx(ring.Ĝ[1, 2], 2/3) && approx(ring.θ[1], 1/4) && approx(ring.Ŵ[1, 2], 4/3) && approx(ring.σʷ[1, 2]^2, 32/9)
    θ, _ = solve_rates([0.0 1 1; 1 0 1; 1 1 0], [8.0, 5.0, 5.0], fill(0.2, 3))
    @assert approx(θ[1], -1/4) && approx(θ[2], 1/2) && approx(θ[3], 1/2)
    θ, _ = solve_rates([0.0 1 1; 1 0 1; 1 1 0] ./ 2, [5.0, 3.0, 4.0], fill(0.2, 3))      # exercise
    @assert approx(θ[1], -1/24) && approx(θ[2], 7/24) && approx(θ[3], 5/24)

    # ---- rhesus macaques, undirected: CReM ----------------------------------------------------------
    G = rhesus_undirected()
    W = Matrix(Graphs.weights(G)); A = Float64.(W .> 0)
    N = size(W, 1); k = rows(A); s = rows(W)
    m = solved(CReM(G))
    m10 = solved(CReM(SimpleWeightedGraphs.SimpleWeightedGraph(10 .* W)))
    @assert all(approx.(10 .* m10.θ, m.θ)) && all(approx.(m10.Ŵ, 10 .* m.Ŵ)) && all(approx.(m10.σʷ, 10 .* m.σʷ))
    links = sum(m.Ĝ) / 2
    @assert approx(L_CReM(m10), L_CReM(m) - links * log(10))
    val!("L", round(Int, links)); val!("crem-lik", L_CReM(m); digits=1); val!("crem-lik10", L_CReM(m10); digits=1)
    val!("shift", links * log(10); digits=1)
    R = [i == j ? Inf : m.θ[i] + m.θ[j] for i in 1:N, j in 1:N]
    entropy = sum(m.Ĝ[i, j] * (1 - log(R[i, j])) for i in 1:N for j in 1:i-1)
    @assert approx(entropy, -L_CReM(m))
    # likelihood of the weights given the observed topology
    conditional = sum(A[i, j] * log(R[i, j]) for i in 1:N for j in 1:i-1) - dot(m.θ, s)
    val!("crem-lik-observed", conditional; digits=1)
    θA, LA = solve_rates(A, s, copy(m.θ))
    val!("crem-lik-observed-max", LA; digits=1)
    RA = [i == j ? Inf : θA[i] + θA[j] for i in 1:N, j in 1:N]; @assert all(RA .> 0)
    ratio = rows(m.Ĝ ./ RA) ./ s
    val!("observed-low", 100 * (1 - minimum(ratio)); digits=0); val!("observed-high", 100 * (maximum(ratio) - 1); digits=0)
    println("ratio of strengths: ", round.(ratio, digits=3))
    val!("crem-negative", count(m.θ .< 0))

    # ---- directed: DCReM and CRWCM -------------------------------------------------------------------
    Gd = rhesus()
    D = weight_matrix(Gd); B = Float64.(D .> 0)
    d = solved(DCReM(Gd)); c = solved(CRWCM(Gd))
    offdiag = [(i, j) for i in 1:N for j in 1:N if i ≠ j]
    val!("Ld", Int(sum(B))); val!("Wd", Int(sum(D)))
    val!("rec-obs", reciprocity(Graphs.SimpleDiGraph(Gd))); val!("rec-dcrem", reciprocity(d)); val!("rec-crwcm", reciprocity(c))
    val!("wrec-obs", weighted_reciprocity(Gd)); val!("wrec-dcrem", weighted_reciprocity(d)); val!("wrec-crwcm", weighted_reciprocity(c))
    @assert weighted_reciprocity(d.Ŵ) == 1
    table!("wrec-obs", (x = fill(weighted_reciprocity(Gd), 2), y = [0, 0.4]))
    val!("rec-z", metric_zscore(d, reciprocated_links; method=:exact); digits=1)
    mutual = B .* transpose(B); oneway = B .- mutual
    val!("w-mutual-obs", sum(D .* mutual) / sum(mutual); digits=1); val!("w-oneway-obs", sum(D .* oneway) / sum(oneway); digits=1)
    val!("n-mutual", Int(sum(mutual))); val!("n-oneway", Int(sum(oneway)))
    f = d.Ĝ; fm = f .* transpose(f)
    val!("w-mutual-dcrem", sum(d.Ŵ .* transpose(f)) / sum(fm); digits=1)
    val!("w-oneway-dcrem", sum(d.Ŵ .* (1 .- transpose(f))) / sum(f .- fm); digits=1)
    val!("w-crwcm-dead", count(isinf, c.θ))
    # likelihood of the DCReM, averaged over the topology and for the observed topology
    rate(i, j) = d.θ[i] + d.θ[N+j]
    val!("dcrem-lik", L_DCReM(d); digits=1)
    val!("dcrem-lik-observed", sum(B[i, j] * log(rate(i, j)) - rate(i, j) * D[i, j] for (i, j) in offdiag if B[i, j] > 0); digits=1)

    # exercise: the unit does not matter for the z-score of the weighted reciprocity
    d60 = solved(DCReM(SimpleWeightedGraphs.SimpleWeightedDiGraph(60 .* D)))
    z1, z60 = (ensemble_zscores(model, weighted_reciprocity; n=1000, weighted=true, rng=Xoshiro(1)).z for model in (d, d60))
    @assert approx(z1, z60)
    val!("unit-z", z1; digits=1); val!("dcrem-lik60", L_DCReM(d60); digits=1); val!("dcrem-shift60", sum(f) * log(60); digits=1)
    @assert approx(L_DCReM(d) - L_DCReM(d60), sum(f) * log(60))

    # weighted reciprocity by sampling
    n = 20_000
    val!("n", n)
    samples = Dict(name => weight_matrix.(rand(model, n; rng=Xoshiro(6))) for (name, model) in ("dcrem" => d, "crwcm" => c))
    for name in ("dcrem", "crwcm")
        r = weighted_reciprocity.(samples[name])
        val!("wrec-$name-mean", mean(r)); val!("wrec-$name-sd", std(r))
        @assert name != "dcrem" || all(r .< weighted_reciprocity(D))     # "none of the sampled networks"
        println("  z = ", (weighted_reciprocity(D) - mean(r)) / std(r), "  p = ", mean(r .>= weighted_reciprocity(D)))
        name == "dcrem" && val!("wrec-dcrem-z", (weighted_reciprocity(D) - mean(r)) / std(r); digits=1)
        name == "dcrem" && val!("wrec-dcrem-above", count(r .>= weighted_reciprocity(D)))
        table!("wrec-$name", histogram(r, 0.2:0.04:1.0001))
    end

    # are the one-way links lighter than expected?
    function mean_oneway(W)
        single = (W .> 0) .& (transpose(W) .== 0)
        return any(single) ? mean(W[single]) : Inf
    end
    light = mean(mean_oneway.(samples["dcrem"]) .<= mean_oneway(D))
    println("  fraction of samples with one-way links that are as light: ", light)
    @assert 0 < light < 0.001
    val!("w-oneway-below", count(mean_oneway.(samples["dcrem"]) .<= mean_oneway(D)))

    # the same with integer weights
    r = weighted_reciprocity.(weight_matrix.(rand(solved(DECM(Gd)), n; rng=Xoshiro(6))))
    val!("wrec-decm-mean", mean(r)); val!("wrec-decm-z", (weighted_reciprocity(D) - mean(r)) / std(r); digits=1)

    # do the amounts match? X = sum over pairs of w_ij w_ji: exact mean and variance, tail by sampling
    X(W) = sum(W .* transpose(W)) / 2
    val!("X-obs", Int(X(D)))
    fr(i, j) = MaxEntropyGraphs.p⭤(c, i, j)
    rr(i, j) = c.θ[2N+i] + c.θ[3N+j]
    joint = Dict("dcrem" => [(f[i, j] * f[j, i], rate(i, j) * rate(j, i)) for i in 1:N for j in i+1:N],
                 "crwcm" => [(fr(i, j), rr(i, j) * rr(j, i)) for i in 1:N for j in i+1:N])
    for name in ("dcrem", "crwcm")
        μ = sum(p > 0 ? p / q : 0.0 for (p, q) in joint[name])
        σ = sqrt(sum(p > 0 ? 4p / q^2 - (p / q)^2 : 0.0 for (p, q) in joint[name]))
        x = X.(samples[name])
        println("  sampled: ", mean(x), " ± ", std(x) / sqrt(n), ", sd ", std(x))
        @assert abs(mean(x) - μ) < 4 * σ / sqrt(n)
        val!("X-$name-mean", μ; digits=0); val!("X-$name-sd", σ; digits=0); val!("X-$name-z", (X(D) - μ) / σ; digits=1)
        val!("X-$name-p", mean(x .>= X(D)))
    end

    # ---- one step or two steps --------------------------------------------------------------------------
    u = solved(UECM(G))
    u10 = solved(UECM(SimpleWeightedGraphs.SimpleWeightedGraph(10 .* W)))
    x10, y10 = u10.xᵣ[u10.dᵣ_ind], u10.yᵣ[u10.dᵣ_ind]
    p, r = solve_one_step(k, s, -log.(x10) .- log(10) / 2, -10 .* log.(y10))
    val!("p-uecm-limit", maximum(abs, u.Ĝ .- p); digits=3); val!("p-uecm10-limit", maximum(abs, u10.Ĝ .- p); digits=3)
    val!("p-crem-limit", maximum(abs, m.Ĝ .- p); digits=3)
    val!("p-max", maximum(abs, u.Ĝ .- m.Ĝ))
    @assert argmax(u.Ĝ .- m.Ĝ) in (CartesianIndex(1, 3), CartesianIndex(3, 1))
    val!("p13-uecm", u.Ĝ[1, 3]); val!("p13-crem", m.Ĝ[1, 3])
    val!("s1", Int(s[1])); val!("k1", Int(k[1])); val!("s3", Int(s[3]))
    pairs = [(i, j) for i in 1:N for j in i+1:N]
    table!("pf", (f = [m.Ĝ[i, j] for (i, j) in pairs], p = [u.Ĝ[i, j] for (i, j) in pairs]))
end
