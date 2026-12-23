# Numbers and figures of chapter 11: comparing models
include("common.jl")
import Logging
using Distributions
using LinearAlgebra: Symmetric, eigvals, logdet
const M = MaxEntropyGraphs
Logging.disable_logging(Logging.Warn)     # warnings about many parameters and about zero constraints

mean(x) = sum(x) / length(x)
std(x) = sqrt(sum(abs2, x .- mean(x)) / (length(x) - 1))
L(m) = M._ic_inputs(m, false)[3]                                           # log-likelihood
nominal(m) = M._ic_inputs(m, false)[1]; identifiable(m) = M._ic_inputs(m, true)[1]
n_obs(m) = Int(M._ic_inputs(m, false)[2])
fallbacks = 0
function fit(Model, G)
    m = Model(G)
    try
        solve_model!(m)
    catch
        global fallbacks += 1
        m = Model(G); solve_model!(m, method=:BFGS)
    end
    return m
end
joint(Model, G) = (m = Model(G); solve_model!(m, method=:BFGS, analytical_gradient=true); m)
LR(G) = 2 * (L(fit(RBCM, G)) - L(fit(DBCM, G)))
upper_p(sample, x) = (count(>=(x), sample) + 1) / (length(sample) + 1)
binary(G) = M._binary_matrix(G)

# independent computation of the likelihood of the binary models, link by link
function naive(m::DBCM)
    A, P = binary(m.G), Ĝ(m)
    return sum(A[i, j] == 1 ? log(P[i, j]) : log1p(-P[i, j]) for i in axes(A, 1), j in axes(A, 2) if i != j)
end
function states(m::RBCM)
    x, y, z = m.xᵣ[m.dᵣ_ind], m.yᵣ[m.dᵣ_ind], m.zᵣ[m.dᵣ_ind]
    return function (i, j)
        w = (x[i] * y[j], x[j] * y[i], z[i] * z[j], 1.0)
        return w ./ sum(w)
    end
end
"Log-likelihood of the network `G` with the parameters of the fitted RBCM `m`"
function loglik(m::RBCM, G)
    A, p = binary(G), states(m)
    return sum(log(p(i, j)[A[i, j] == 1 ? (A[j, i] == 1 ? 3 : 1) : (A[j, i] == 1 ? 2 : 4)]) for i in axes(A, 1) for j in i+1:size(A, 1))
end
naive(m::RBCM) = loglik(m, m.G)
"Rank of the covariance matrix of the constraints of the RBCM: the number of parameters that the data determine"
function covariance_rank(m::RBCM)
    N = Graphs.nv(m.G); p = states(m); C = zeros(3N, 3N)
    for i in 1:N, j in i+1:N
        e = [zeros(3N) for _ in 1:4]
        e[1][[i, N + j]] .= 1; e[2][[j, N + i]] .= 1; e[3][[2N + i, 2N + j]] .= 1
        q = p(i, j); μ = sum(q .* e)
        for s in 1:4; C .+= q[s] .* (e[s] - μ) * (e[s] - μ)'; end
    end
    return count(>(1e-6), eigvals(Symmetric(C)))
end

function covariance_rank(m::DBCM)
    P = Ĝ(m); Q = [i == j ? 0.0 : P[i, j] * (1 - P[i, j]) for i in axes(P, 1), j in axes(P, 2)]
    diagonal(v) = [i == j ? v[i] : 0.0 for i in eachindex(v), j in eachindex(v)]
    C = [diagonal(vec(sum(Q, dims=2))) Q; Q' diagonal(vec(sum(Q, dims=1)))]
    return count(>(1e-6), eigvals(Symmetric(C)))
end

numbers("ch11") do
    # ---- by hand: the directed ring of four nodes ------------------------------------------------------------
    ring = Graphs.SimpleDiGraph(4); foreach(i -> Graphs.add_edge!(ring, i, mod1(i + 1, 4)), 1:4)
    d, r = fit(DBCM, ring), fit(RBCM, ring)
    Ld, Lr = 4log(1 / 3) + 8log(2 / 3), 6log(1 / 3)
    @assert isapprox(L(d), Ld, atol=1e-6) && isapprox(L(r), Lr, atol=1e-6)
    @assert (nominal(d), nominal(r), identifiable(d), identifiable(r)) == (8, 12, 7, 7)
    val!("ring-LD", Ld); val!("ring-LR", Lr); val!("ring-stat", 2 * (Lr - Ld))
    for (name, k, l) in (("D", 8, Ld), ("R", 12, Lr), ("Di", 7, Ld), ("Ri", 7, Lr)); val!("ring-aic$name", 2k - 2l; digits=1); end
    @assert AIC(r) ≈ 24 - 2Lr atol = 1e-6
    # exercise: two reciprocated pairs, four nodes
    two = Graphs.SimpleDiGraph(4); foreach(e -> Graphs.add_edge!(two, e...), ((1, 2), (2, 1), (3, 4), (4, 3)))
    d, r = fit(DBCM, two), fit(RBCM, two); Ld, Lr = 4log(1 / 3) + 8log(2 / 3), 2log(1 / 3) + 4log(2 / 3)
    @assert isapprox(L(d), Ld, atol=1e-6) && isapprox(L(r), Lr, atol=1e-6) && Ld ≈ 2Lr
    @assert (nominal(d), nominal(r), identifiable(d), identifiable(r)) == (8, 12, 7, 4)
    val!("two-LD", Ld); val!("two-LR", Lr)
    for (name, k, l) in (("D", 8, Ld), ("R", 12, Lr), ("Di", 7, Ld), ("Ri", 4, Lr)); val!("two-aic$name", 2k - 2l; digits=1); end

    # ---- karate club: Erdős-Rényi against the UBCM ----------------------------------------------------------------
    K = karate(); u = fit(UBCM, K); N, E = Graphs.nv(K), Graphs.ne(K); n = N * (N - 1) ÷ 2; p = E / n
    Ler = E * log(p) + (n - E) * log(1 - p)
    val!("karate-n", n); val!("karate-LER", Ler; digits=1); val!("karate-L", L(u); digits=1); val!("karate-stat", 2 * (L(u) - Ler); digits=1)
    val!("karate-LERpair", Ler / n; digits=3); val!("karate-Lpair", L(u) / n; digits=3)
    val!("karate-aicER", 2 - 2Ler; digits=1); val!("karate-aic", AIC(u); digits=1)
    val!("karate-aiccER", 2 - 2Ler + 4 / (n - 2); digits=1); val!("karate-aicc", AICc(u); digits=1)
    val!("karate-bicER", log(n) - 2Ler; digits=1); val!("karate-bic", BIC(u); digits=1)
    P = Ĝ(u)      # the information about θ_i is the variance of k_i
    info = [sum(P[i, j] * (1 - P[i, j]) for j in 1:N if j != i) for i in 1:N]
    covariance = [i == j ? info[i] : P[i, j] * (1 - P[i, j]) for i in 1:N, j in 1:N]
    val!("karate-info", logdet(covariance); digits=0); println("sum of the logarithms of the variances: ", sum(log, info))
    val!("karate-klnn", N * log(n); digits=0); val!("karate-klnN", N * log(N - 1); digits=0)
    # exercise on the BIC: n = N - 1 for the UBCM, and ln det Σ if all pairs had the same probability
    val!("karate-bicN", N * log(N - 1) - 2L(u); digits=1)
    q = p * (1 - p); same = [i == j ? (N - 1) * q : q for i in 1:N, j in 1:N]
    val!("karate-q", q; digits=2); val!("karate-info-same", logdet(same); digits=0); val!("karate-lndiag", N * log((N - 1) * q); digits=0)
    val!("karate-laplace", logdet(covariance) - 2L(u); digits=1); val!("karate-laplaceER", log(n * q) - 2Ler; digits=1)

    # ---- the two directed binary models on the food web and the rhesus monkeys --------------------------------------
    for (name, G) in (("food", chesapeake()), ("rhesus", rhesus_binary()))
        d, r = fit(DBCM, G), fit(RBCM, G)
        @assert isapprox(L(d), naive(d), atol=1e-5) && isapprox(L(r), naive(r), atol=1e-5)
        stat = 2 * (L(r) - L(d))
        val!("$name-N", Graphs.nv(G)); val!("$name-n", n_obs(d)); val!("$name-stat", stat; digits=1)
        val!("$name-reciprocated", reciprocated_links(G)); val!("$name-reciprocated-dbcm", metric_mean(d, reciprocated_links); digits=1)
        val!("$name-reciprocated-z", metric_zscore(d, reciprocated_links, method=:exact); digits=1)
        for (s, m, dead) in (("D", d, count(iszero, [d.d_out; d.d_in])), ("R", r, count(iszero, [r.d_out; r.d_in; r.d_rec])))
            val!("$name-L$s", L(m); digits=1); val!("$name-k$s", nominal(m)); val!("$name-i$s", identifiable(m)); val!("$name-dead$s", dead)
            for (f, F) in (("aic", AIC), ("aicc", AICc), ("bic", BIC))
                val!("$name-$f$s", F(m); digits=1); val!("$name-$f$(s)i", F(m, identifiable=true); digits=1)
            end
        end
        @assert covariance_rank(r) == identifiable(r) && covariance_rank(d) == identifiable(d)
        val!("$name-bicpenalty", (identifiable(r) - identifiable(d)) * log(n_obs(d)); digits=1)
        val!("$name-dk", nominal(r) - nominal(d)); val!("$name-di", identifiable(r) - identifiable(d))
        val!("$name-chi2", ccdf(Chisq(Graphs.nv(G)), stat); digits=name == "food" ? 2 : 5)
        # parametric bootstrap: networks from each of the two models
        B = 1000
        for (truth, m) in (("D", d), ("R", r))
            stats = Float64[]; chosen = zeros(6); gain = 0.0
            for g in rand(m, B; rng=Xoshiro(5))
                a, b = fit(DBCM, g), fit(RBCM, g); push!(stats, 2 * (L(b) - L(a)))
                truth == "R" && (gain += 2 * (L(b) - loglik(m, g)) / B)
                for (i, (F, id)) in enumerate(((AIC, false), (AICc, false), (BIC, false), (AIC, true), (AICc, true), (BIC, true)))
                    chosen[i] += F(b, identifiable=id) < F(a, identifiable=id)
                end
            end
            for (i, f) in enumerate(("aic", "aicc", "bic", "aici", "aicci", "bici")); val!("$name-chosen-$truth-$f", 100 * chosen[i] / B; digits=0); end
            val!("$name-boot-$truth-mean", mean(stats); digits=1); val!("$name-boot-$truth-sd", std(stats); digits=1)
            truth == "R" && val!("$name-gain", gain; digits=0)
            if truth == "D"
                @assert name != "rhesus" || all(stats .< stat)     # "none of the networks"
                val!("$name-boot-p", upper_p(stats, stat); digits=name == "food" ? 2 : 3)
                name == "food" && table!("boot", histogram(stats, 0:3:78))
                name == "food" && (x = range(0, 78, length=120); table!("chi2", (x=x, y=3 .* pdf.(Chisq(39), x))))
            end
        end
    end
    val!("boot-n", 1000)
    # how often is the bootstrap p-value at most 0.05 if the DBCM is true? "almost one in ten" in the text
    level = map(enumerate(rand(fit(DBCM, chesapeake()), 300; rng=Xoshiro(12)))) do (i, g)
        upper_p([LR(h) for h in rand(fit(DBCM, g), 99; rng=Xoshiro(1000 + i))], LR(g)) <= 0.05
    end
    println("level of the bootstrap: ", mean(level)); @assert 0.05 < mean(level) < 0.15

    # ---- two-step models: rhesus monkeys with weights -------------------------------------------------------------------
    W, G = rhesus(), rhesus_binary(); links = Graphs.ne(G)
    d, r, dc, cr = fit(DBCM, G), fit(RBCM, G), fit(DCReM, W), fit(CRWCM, W)
    val!("w-links", links); val!("w-total", Int(sum(e.weight for e in Graphs.edges(W))))
    for (name, m) in (("D", dc), ("R", cr))
        val!("w-L$name", L(m); digits=1); val!("w-k$name", nominal(m)); val!("w-i$name", identifiable(m))
        val!("w-aic$name", AIC(m); digits=1); val!("w-aic$(name)i", AIC(m, identifiable=true); digits=1)
    end
    for (name, a, b) in (("D", d, dc), ("R", r, cr))
        val!("w-sum$name", AIC(a) + AIC(b); digits=1); val!("w-sum$(name)i", AIC(a, identifiable=true) + AIC(b, identifiable=true); digits=1)
    end
    val!("w-decm", identifiable(joint(DECM, W)))
    # generalised likelihood against the likelihood given the observed links, for the same parameters
    A, V, N, θ = binary(G), M._weight_matrix(W), Graphs.nv(G), dc.θ
    given = sum(A[i, j] == 1 ? log(θ[i] + θ[N+j]) - (θ[i] + θ[N+j]) * V[i, j] : 0.0 for i in 1:N, j in 1:N if i != j)
    val!("w-given", given; digits=1)
    # bootstrap from DBCM + DCReM: statistic of the links and of the weights
    stats(X) = (H = Graphs.SimpleDiGraph(X); (2 * (L(fit(RBCM, H)) - L(fit(DBCM, H))), 2 * (L(fit(CRWCM, X)) - L(fit(DCReM, X)))))
    seen = stats(W); sampled = Tuple{Float64, Float64}[]; failed = 0
    for X in rand(dc, 1000; rng=Xoshiro(4))
        try; push!(sampled, stats(X)); catch; failed += 1; end
    end
    println("bootstrap of the weighted models: ", failed, " of 1000 networks not solved")
    val!("w-stat", seen[2]; digits=1); val!("w-boot-mean", mean(last.(sampled)); digits=1); val!("w-boot-sd", std(last.(sampled)); digits=1)
    val!("w-boot-p", upper_p(last.(sampled), seen[2]); digits=1)

    # ---- units: joint against two-step models for the undirected network --------------------------------------------------
    U = rhesus_undirected(); links = Graphs.ne(U)
    function rescaled(G, c)
        X = SimpleWeightedGraphs.SimpleWeightedGraph(Graphs.nv(G))
        foreach(e -> Graphs.add_edge!(X, e.src, e.dst, c * e.weight), Graphs.edges(G))
        return X
    end
    ub, ue, c1, c10 = fit(UBCM, Graphs.SimpleGraph(U)), joint(UECM, U), fit(CReM, U), fit(CReM, rescaled(U, 0.1))
    @assert isapprox(L(c10) - L(c1), links * log(10), atol=1e-3)
    val!("u-links", links); val!("u-shift", links * log(10); digits=1); val!("u-shift2", 2 * links * log(10); digits=1)
    val!("u-uecm", AIC(ue); digits=1); val!("u-ubcm", AIC(ub); digits=1); val!("u-crem", AIC(c1); digits=1); val!("u-crem10", AIC(c10); digits=1)
    val!("u-sum", AIC(ub) + AIC(c1); digits=1); val!("u-sum10", AIC(ub) + AIC(c10); digits=1)
    val!("u-tie", exp((AIC(ub) + AIC(c1) - AIC(ue)) / (2 * links)); digits=2)
    val!("u-LUECM", L(ue); digits=1); val!("u-LCReM", L(c1); digits=1)

    # ---- exercises ------------------------------------------------------------------------------------------------------------
    Δ = [0.0, 1.5, 6.0, 14.0]; w = exp.(-Δ ./ 2) ./ sum(exp.(-Δ ./ 2))
    for i in 1:4; val!("ex-weight$i", w[i]; digits=3); end; val!("ex-ratio", exp(6 / 2); digits=0)
    w2 = exp.(-Δ) ./ sum(exp.(-Δ))
    for i in 1:3; val!("ex-double$i", w2[i]; digits=3); end; val!("ex-ratio2", exp(6); digits=0)
    @assert round(2 * 300 * log(100), digits=1) == 2763.1             # conversion of euros to cents, 300 links
    # smallest N for which AICc is defined, n > k + 1
    smallest(k, n) = first(N for N in 2:20 if n(N) > k(N) + 1)
    @assert [smallest(N -> N, N -> N * (N - 1) / 2), smallest(N -> 2N, N -> N * (N - 1)), smallest(N -> 3N, N -> N * (N - 1)),
             smallest(N -> 4N, N -> N * (N - 1))] == [4, 4, 5, 6]
    H = maspalomas(); foreach(v -> Graphs.has_edge(H, v, v) && Graphs.rem_edge!(H, v, v), Graphs.vertices(H))
    a, b = fit(DBCM, H), fit(RBCM, H); stat = 2 * (L(b) - L(a)); sample = [LR(g) for g in rand(a, 1000; rng=Xoshiro(6))]
    val!("masp-N", Graphs.nv(H)); val!("masp-links", Graphs.ne(H)); val!("masp-aicD", AIC(a); digits=1); val!("masp-aicR", AIC(b); digits=1)
    val!("masp-aicDi", AIC(a, identifiable=true); digits=1); val!("masp-aicRi", AIC(b, identifiable=true); digits=1)
    val!("masp-stat", stat; digits=1); val!("masp-mean", mean(sample); digits=1); val!("masp-p", upper_p(sample, stat); digits=1)
    for (s, m) in (("D", a), ("R", b))
        val!("masp-chosen-$s", 100 * mean([BIC(fit(RBCM, g), identifiable=true) < BIC(fit(DBCM, g), identifiable=true) for g in rand(m, 1000; rng=Xoshiro(7))]); digits=0)
    end
    println("solved with the second method: ", fallbacks)
end
