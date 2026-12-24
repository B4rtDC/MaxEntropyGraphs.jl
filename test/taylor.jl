###########################################################################################
# Error of the first-order approximation (src/taylor.jl)
#
# The reference values are exact: from the enumeration of all networks with a few nodes, or from `metric_sigma` with
# `method=:exact`, which is checked against an enumeration in `variance.jl`. The seeds are fixed, so the tests are not random;
# the limit of 4.5 standard errors leaves room for another random stream in a new Julia version.
###########################################################################################

using Logging

module TaylorTests
using MaxEntropyGraphs, Logging
const M = MaxEntropyGraphs
const SW = M.SimpleWeightedGraphs

# mean and standard deviation of X over all networks of a small model. The states of a dyad are (a_ij, a_ji).
function enumerate_moments(X, n, dyad)
    dyads = [(i, j) for i in 1:n for j in i+1:n]
    states = ((1, 0), (0, 1), (1, 1), (0, 0))
    ps = [dyad(i, j) for (i, j) in dyads]
    m₁ = m₂ = 0.0
    A = zeros(n, n)
    for s in Iterators.product((findall(!iszero, collect(p)) for p in ps)...)
        w = prod(ps[k][s[k]] for k in eachindex(dyads))
        for (k, (i, j)) in enumerate(dyads)
            A[i, j], A[j, i] = states[s[k]]
        end
        x = X(A)
        m₁ += w * x; m₂ += w * x^2
    end
    return m₁, sqrt(m₂ - m₁^2)
end

function solved(m)
    m isa Union{UECM, DECM} ? solve_model!(m, method=:BFGS, analytical_gradient=true) : solve_model!(m)
    set_Ĝ!(m); set_σ!(m)
    m isa Union{UECM, DECM, CReM, DCReM, CRWCM} && (set_Ŵ!(m); set_σʷ!(m))
    return m
end
karate() = solved(UBCM(M.Graphs.smallgraph(:karate)))
rhesus() = solved(RBCM(M.Graphs.SimpleDiGraph(rhesus_macaques())))
function directed_club()    # with different numbers of links in the two directions
    G = M.Graphs.SimpleDiGraph(corporateclub())
    foreach(v -> M.Graphs.rem_edge!(G, 1, v), M.Graphs.outneighbors(G, 1)[1:2])
    return G
end
# the same network with other node numbers. In `corporateclub` and `directed_club`, the first layer has the first numbers.
renumbered(G) = M.Graphs.induced_subgraph(G, sortperm(sin.(M.Graphs.vertices(G))))[1]
# a sparse network with a few hubs and with weights of very different sizes
function sparse_weights(N)
    G = SW.SimpleWeightedGraph(N)
    for i in 1:N, j in i+1:N
        abs(sin(13i + 57j)) < 1.4 / sqrt(i * j) && SW.add_edge!(G, i, j, exp(3sin(5i + 11j)))
    end
    foreach(v -> M.Graphs.degree(G, v) == 0 && SW.add_edge!(G, v, v == 1 ? 2 : 1, exp(3sin(16v))), 1:N)
    return G
end
unchecked(X) = A -> X(A, check_dimensions=false, check_directed=false)
quiet(f) = with_logger(f, NullLogger())
close_to(estimate, se, value) = abs(estimate - value) < 4.5 * se
end # module

@testset "Taylor error" begin
    T = TaylorTests; M = T.M
    rng(k) = M.Xoshiro(k)

    @testset "against all networks with a few nodes" begin
        # not a polynomial, and not symmetric in the nodes
        X(A) = exp(-sum(A[i, j] * A[j, k] * (i + k) for i in 1:4, j in 1:4, k in 1:4) / 20) + A[1, 2] / (1 + A[3, 4] + A[2, 1])
        G = M.Graphs.path_graph(4)
        D = M.Graphs.SimpleDiGraph(4); foreach(e -> M.Graphs.add_edge!(D, e...), ((1, 2), (2, 1), (2, 3), (3, 4), (4, 3), (4, 1), (1, 3)))
        u = UBCM(G); solve_model!(u, method=:BFGS); d = DBCM(D); solve_model!(d, method=:BFGS); r = RBCM(D); solve_model!(r, method=:BFGS)
        dyads = ((i, j) -> (p = M.A(u, i, j); (0.0, 0.0, p, 1 - p)),
                 (i, j) -> (p = M.A(d, i, j); q = M.A(d, j, i); (p * (1 - q), q * (1 - p), p * q, (1 - p) * (1 - q))),
                 (i, j) -> (p = M.p⭢(r, i, j); q = M.p⭢(r, j, i); b = M.p⭤(r, i, j); (p, q, b, 1 - p - q - b)))
        for (m, dyad) in zip((u, d, r), dyads)
            set_Ĝ!(m); set_σ!(m)
            μ, σ = T.enumerate_moments(X, 4, dyad)
            res = taylor_error(m, X, n=4000, rng=rng(1))
            @test res.plugin ≈ X(m.Ĝ) && res.σ_delta ≈ σₓ(m, X)
            @test T.close_to(res.plugin + res.bias, res.bias_se, μ)
            @test T.close_to(res.σ, res.σ_se, σ)
            @test res.bias_se < σ / sqrt(4000)            # better than the mean of the sample
        end
    end

    @testset "a linear metric has no error" begin
        # also checks that the sampled matrices have the layout of the expected matrix: the variance and the mean of the
        # linear part would be wrong otherwise
        rh = rhesus_macaques(); rhu = T.SW.SimpleWeightedGraph(rh)
        club = T.directed_club()
        models = Any[(T.karate(), (;)), (T.solved(DBCM(maspalomas())), (;)), (T.rhesus(), (;)), (T.solved(BiCM(corporateclub())), (;))]
        push!(models, (T.solved(BiCM(T.renumbered(corporateclub()))), (;)))
        for db in (T.solved(DBiCM(club)), T.solved(DBiCM(T.renumbered(club)))), c in (:to_top, :to_bottom, :both)
            push!(models, (db, (channel=c,)))
        end
        for m in (UECM(rhu), DECM(rh), CReM(rhu), DCReM(rh), CRWCM(rh)), layer in (:binary, :weighted)
            push!(models, (T.solved(m), (layer=layer,)))
        end
        for (m, kw) in models
            weight(i, j) = sin(3i + 7j) + (i > j) / 2
            X(A) = sum(A[i, j] * weight(i, j) for i in axes(A, 1), j in axes(A, 2))
            # in a small sample, the linear part can by chance have a variance that is too different from the known one. The
            # estimates are then those of an ordinary sample, so more than one sample is allowed
            exact(res) = isapprox(res.σ, res.σ_delta, rtol=1e-8) && res.σ_se < 1e-6 * res.σ_delta &&
                         abs(res.bias) < 1e-8 * res.σ_delta && res.bias_se < 1e-8 * res.σ_delta
            @test any(k -> exact(T.quiet(() -> taylor_error(m, X; n=50, rng=rng(k), kw...))), 1:4)
            res = T.quiet(() -> taylor_error(m, X; n=3, rng=rng(3), kw...))
            @test res.σ_delta ≈ σₓ(m, X; kw...)
            second = taylor_error(m, X; n=5, method=:second_order, rng=rng(3), kw...)
            @test second.bias == 0 && second.σ ≈ res.σ_delta
            # the sampled linear part itself
            e = m isa DBiCM ? M._expansion(m, :binary, kw.channel) : M._expansion(m, get(kw, :layer, :binary))
            ∇X = M._metric_gradient(X, e.mean, :ReverseDiff)
            _, l = M._sample_expansion(m, X, ∇X, e, 2000, get(kw, :layer, :binary), get(kw, :channel, nothing), rng(4))
            @test abs(sum(l) / 2000) < 4.5 * res.σ_delta / sqrt(2000)
            @test sum(abs2, l) / 2000 ≈ res.σ_delta^2 rtol=0.35
        end
        # the default channel is that of `σₓ`
        db = T.solved(DBiCM(club))
        error_of(; kw...) = T.quiet(() -> taylor_error(db, B -> sum(B[1, :])^2; n=20, rng=rng(3), kw...))
        @test error_of() == error_of(channel=:to_top) != error_of(channel=:to_bottom)
    end

    @testset "counts of patterns with a known variance" begin
        k = T.karate(); r = T.rhesus()
        for (m, X, known) in ((k, T.unchecked(wedges), wedges), (k, T.unchecked(triangles), triangles), (r, M13, M13), (r, M10, M10), (r, reciprocated_links, reciprocated_links))
            res = taylor_error(m, X, rng=rng(5))
            @test T.close_to(res.plugin + res.bias, res.bias_se, metric_mean(m, known))
            @test T.close_to(res.σ, res.σ_se, metric_sigma(m, known, method=:exact))
        end
        # `X` and its linear part are almost uncorrelated: with a fixed slope of 1, the variance could be negative
        res = @test_logs (:warn, r"less than 10 %") taylor_error(r, M9, rng=rng(6))
        @test T.close_to(res.plugin + res.bias, res.bias_se, metric_mean(r, M9)) && T.close_to(res.σ, res.σ_se, metric_sigma(r, M9, method=:exact))
        # In a sparse network the derivative of √w is very large for unlikely links, much larger than the effect of such a link. The
        # known variance of the linear part is then 16 times that of the metric. A regression without a check gives σ = 25 ± 0.7 for
        # a network of this type instead of 18.
        c = T.solved(CReM(T.sparse_weights(60)))
        X(W) = sum(sqrt(W[i, j]) for j in axes(W, 2) for i in 1:j-1)
        s = [i == j ? 0.0 : c.Ŵ[i, j] / c.Ĝ[i, j] for i in 1:60, j in 1:60]          # expected weight of a link: E[√w] = √(πs)/2
        exact = sqrt(sum(c.Ĝ[i, j] * s[i, j] - (c.Ĝ[i, j]^2 * π * s[i, j]) / 4 for j in 1:60 for i in 1:j-1))
        @test σₓ(c, X, layer=:weighted) > 2 * exact
        for k in 1:4
            res = T.quiet(() -> taylor_error(c, X, layer=:weighted, rng=rng(k)))
            @test T.close_to(res.σ, res.σ_se, exact) && res.σ_se < 0.05 * exact
        end
        # an almost linear metric: far more precise than the standard deviation of the same sample (about σ/√2n)
        res = taylor_error(k, T.unchecked(wedges), n=1000, rng=rng(7))
        @test res.σ_se < 0.3 * res.σ / sqrt(2000)
    end

    @testset "second order" begin
        k = T.karate(); r = T.rhesus()
        # a sum of products of two independent entries: there is no third order, and the products add nothing to the mean
        res = taylor_error(k, T.unchecked(wedges), method=:second_order, n=2000, rng=rng(8))
        @test res.method === :second_order
        @test T.close_to(res.bias, res.bias_se, 0) && T.close_to(res.σ, res.σ_se, metric_sigma(k, wedges, method=:exact))
        # products of three entries: larger than the first order, smaller than the complete variance
        res = taylor_error(k, T.unchecked(triangles), method=:second_order, n=2000, rng=rng(9))
        @test res.σ_delta < res.σ - 4.5 * res.σ_se && res.σ + 4.5 * res.σ_se < metric_sigma(k, triangles, method=:exact)
        # the mean of 2 Σ a_ij a_ji only depends on the covariance within the dyads
        res = taylor_error(r, reciprocated_links, method=:second_order, n=2000, rng=rng(10))
        @test T.close_to(res.plugin + res.bias, res.bias_se, metric_mean(r, reciprocated_links))
        # a square: E[w²] = E[w]² + σ²
        c = T.solved(CReM(T.SW.SimpleWeightedGraph(rhesus_macaques())))
        res = taylor_error(c, W -> sum(abs2, W), method=:second_order, layer=:weighted, n=50, rng=rng(11))
        @test res.bias ≈ sum(abs2, c.σʷ)
        # the variance of the squared deviations is left out in all models, so this is σₓ, whatever the order of the nodes
        c = T.solved(CRWCM(rhesus_macaques()))
        res = taylor_error(c, W -> sum(abs2, W), method=:second_order, layer=:weighted, n=50, rng=rng(11))
        @test res.σ ≈ res.σ_delta && res.bias ≈ sum(abs2, c.σʷ)
        # both directions of an undirected dyad are the same variable
        res = taylor_error(k, A -> sum(A .* transpose(A)), method=:second_order, n=20, rng=rng(11))
        @test res.bias ≈ sum(abs2, k.σ)
        # the random directions have the right moments
        e = M._expansion(r, :binary)
        Z = [M._probe(e, rng(k)) for k in 1:4000]
        for (i, j) in ((1, 2), (3, 9), (16, 4))
            @test all(z -> abs(z[i, j]) ≤ 2 * e.sd[i, j], Z)
            @test sum(z[i, j]^2 for z in Z) / 4000 ≈ e.sd[i, j]^2 rtol=0.1
            @test abs(sum(z[i, j] * z[j, i] for z in Z) / 4000 - e.cov[i, j]) < 0.1 * e.sd[i, j] * e.sd[j, i]
        end
    end

    @testset "warnings and errors" begin
        k = T.karate()
        # a gradient of zero, although the metric varies
        res = @test_logs (:warn, r"first-order variance is zero") taylor_error(k, A -> count(>(0.99), A), gradient_method=:ForwardDiff, n=50, rng=rng(12))
        @test res.σ_delta == 0 && res.σ > 0
        # a pattern that is not in the sample
        rare(A) = prod(A[33, j] for j in 1:32)
        @test_logs (:warn, r"very rare") taylor_error(k, rare, n=20, rng=rng(13))
        # a network that is almost certain: all sampled matrices are equal, and a regression on their rounding errors gave σ = 8262
        G = M.Graphs.SimpleGraph(4); foreach(e -> M.Graphs.add_edge!(G, e...), ((1, 2), (2, 3), (3, 4), (2, 4)))
        # the parameters are fixed here, because they are infinite in theory: where the optimiser stops depends on its version
        m = UBCM(G); m.θᵣ .= [28.63, -9.54, -47.57]; m.status[:params_computed] = true; M.set_xᵣ!(m); set_Ĝ!(m); set_σ!(m)
        res = @test_logs (:warn, r"almost certain") taylor_error(m, A -> exp(-sum(A * A) / 20) + A[1, 2], n=200, rng=rng(13))
        @test res.σ < 1e-3 && abs(res.bias) < 1e-3
        # the variation of L is missing from the sample, but the metric still varies
        x, l = [1.0, 2.0, 1.0, 2.0], [1.0, 1.0 + 1e-15, 1.0, 1.0]
        est = M._control_variate(x, l, 0.01)
        @test !est.represented && est.μ == 1.5 && est.σ² ≈ 1 / 3
        # no gradient at a root of zero (the diagonal): the sample is still useful, but not the first and the second order
        c = T.solved(CReM(T.SW.SimpleWeightedGraph(rhesus_macaques())))
        res = @test_logs (:warn, r"gradient of the metric is not finite") taylor_error(c, W -> sum(sqrt, W), layer=:weighted, n=200, rng=rng(14))
        off(W) = sum(sqrt(W[i, j]) for i in 1:16, j in 1:16 if i != j)
        good = taylor_error(c, off, layer=:weighted, n=200, rng=rng(14))
        @test isnan(res.σ_delta) && isfinite(good.σ_delta) && T.close_to(res.bias, res.bias_se, good.bias) && T.close_to(res.σ, res.σ_se, good.σ)
        res = @test_logs (:warn, r"second-order estimates are not defined") taylor_error(c, W -> sum(sqrt, W), layer=:weighted, method=:second_order, n=5)
        @test isnan(res.bias)
        # the two parts of the variance cancel for a node that only has reciprocated links. Rounding made it negative in some cases.
        s = T.solved(RBCM(M.Graphs.SimpleDiGraph(M.Graphs.smallgraph(:karate))))
        for v in (1, 13, 16, 17)
            X(A) = sum(A[v, :]) - sum(A[:, v])
            @test σₓ(s, X) == 0
            res = @test_logs taylor_error(s, X, n=20, rng=rng(14))
            @test res.σ == 0 && abs(res.bias) < 1e-10
        end
        # not finite in some of the networks
        res = T.quiet(() -> taylor_error(k, A -> 1 / sum(A[12, :]), n=200, rng=rng(14)))
        @test !isfinite(res.bias)
        @test_logs (:warn, r"not finite") match_mode=:any taylor_error(k, A -> 1 / sum(A[12, :]), n=200, rng=rng(14))
        # a constant has no error, and gives no warning
        res = @test_logs taylor_error(k, A -> 0 * sum(A) + 2.0, n=20, rng=rng(15))
        @test res.bias == 0 && res.σ == 0 && res.σ_se == 0

        @test_throws ArgumentError taylor_error(k, sum, method=:exact)
        @test_throws ArgumentError taylor_error(k, sum, n=2)
        @test_throws ArgumentError taylor_error(k, sum, layer=:weighted)
        @test_throws ArgumentError taylor_error(k, sum, channel=:both)
        @test_throws ArgumentError taylor_error(k, sum, gradient_method=:foo)
        @test_throws ArgumentError taylor_error(k, A -> vec(sum(A, dims=1)))
        m = UBCM(M.Graphs.smallgraph(:karate)); solve_model!(m)
        @test_throws ArgumentError taylor_error(m, sum)          # no expected values yet
        set_Ĝ!(m)
        @test_throws ArgumentError taylor_error(m, sum)          # no standard deviations yet
        db = T.solved(DBiCM(T.directed_club()))
        @test_throws ArgumentError taylor_error(db, sum, channel=:foo)
        @test_throws ArgumentError taylor_error(db, sum, layer=:weighted)
        w = T.solved(CReM(T.SW.SimpleWeightedGraph(rhesus_macaques())))
        @test_throws ArgumentError taylor_error(w, sum, layer=:foo)
    end

    @testset "metrics that work in place, and metrics without a gradient" begin
        k = T.karate(); Ĝ₀ = copy(k.Ĝ)
        double(A) = (A .*= 2; sum(A))
        for method in (:remainder, :second_order)
            res = taylor_error(k, double, gradient_method=:ForwardDiff, method=method, n=50, rng=rng(1))
            @test abs(res.bias) < 1e-8 && res.plugin ≈ 2 * sum(Ĝ₀) && k.Ĝ == Ĝ₀
        end
        # the other two methods do not support this, but they must not change the model either
        for gradient_method in (:Zygote, :ReverseDiff)
            @test_throws Exception taylor_error(k, double, gradient_method=gradient_method)
            @test_throws Exception σₓ(k, double, gradient_method=gradient_method)
            @test k.Ĝ == Ĝ₀
        end
        # a step function, for which Zygote returns `nothing`
        step(A) = count(>(0.5), A)
        @test σₓ(k, step, gradient_method=:Zygote) == 0
        res = @test_logs (:warn, r"first-order variance is zero") taylor_error(k, step, gradient_method=:Zygote, n=50, rng=rng(2))
        @test isequal(res, T.quiet(() -> taylor_error(k, step, gradient_method=:ForwardDiff, n=50, rng=rng(2))))
        @test taylor_error(k, T.unchecked(wedges), gradient_method=:Zygote, n=50, rng=rng(1)).σ_delta ≈ metric_sigma(k, wedges)
    end

    @testset "type of the result and reproducibility" begin
        k = T.karate()
        X = T.unchecked(triangles)
        @test taylor_error(k, X, n=30, rng=rng(16)) == taylor_error(k, X, n=30, rng=rng(16))
        # the sample is that of `rand(m, n)`
        A = [M._binary_matrix(g) for g in rand(k, 30, rng=rng(17))]
        e = M._expansion(k, :binary)
        x, l = M._sample_expansion(k, X, ones(34, 34), e, 30, :binary, nothing, rng(17))
        @test x == X.(A) && l ≈ [sum(a) - sum(k.Ĝ) for a in A]
        m = UBCM(M.Graphs.smallgraph(:karate), precision=Float32); solve_model!(m); set_Ĝ!(m); set_σ!(m)
        res = taylor_error(m, X, n=100, rng=rng(18))
        @test all(v -> v isa Union{Float32, Symbol}, res)
        @test res.σ ≈ taylor_error(k, X, n=100, rng=rng(18)).σ rtol=0.05
    end
end
