###########################################################################################
# Expected value and standard deviation without N×N matrices (src/moments.jl, src/variance.jl)
#
# The reference values come from a complete enumeration of all networks with a few nodes. That uses the definition of the
# models and the metrics on 0/1 matrices, and none of the formulas under test.
###########################################################################################

using Logging

const MEG = MaxEntropyGraphs
const MOTIFS = (M1, M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13)

# ---- enumeration ------------------------------------------------------------------------
# A dyad has the states 1: i→j, 2: j→i, 3: both, 4: none. For an undirected network: 3 or 4.
function enumerate_networks(n, dyad_distribution)
    dyads = [(i, j) for i in 1:n for j in i+1:n]
    dists = [dyad_distribution(i, j) for (i, j) in dyads]
    networks = Tuple{Vector{Int}, Matrix{Int}, Float64}[]
    for states in Iterators.product((findall(!iszero, collect(d)) for d in dists)...)
        A, prob = zeros(Int, n, n), 1.0
        for ((i, j), s, d) in zip(dyads, states, dists)
            A[i, j], A[j, i] = s in (1, 3), s in (2, 3)
            prob *= d[s]
        end
        push!(networks, (collect(states), A, prob))
    end
    @assert sum(last, networks) ≈ 1
    return networks
end

expectation(X, networks) = sum(p * X(A) for (_, A, p) in networks)
variance(X, networks) = (μ = expectation(X, networks); sum(p * (X(A) - μ)^2 for (_, A, p) in networks))

# Σ_d Var(E[X | state of d]): the part of the variance that the dyads explain one by one
function first_order_variance(X, networks)
    μ = expectation(X, networks)
    values = [X(A) for (_, A, _) in networks]
    return sum(eachindex(networks[1][1])) do d
        sum(1:4) do s
            idx = findall(net -> net[1][d] == s, networks)
            isempty(idx) && return 0.0
            ps = sum(networks[k][3] for k in idx)
            (sum(networks[k][3] * values[k] for k in idx) / ps - μ)^2 * ps
        end
    end
end

# a model with the classes of the given constraints, but with arbitrary parameters
undirected_distribution(m) = (i, j) -> (p = MEG.A(m, i, j); (0.0, 0.0, p, 1 - p))
independent_distribution(m) = (i, j) -> (p = MEG.A(m, i, j); q = MEG.A(m, j, i); (p * (1 - q), q * (1 - p), p * q, (1 - p) * (1 - q)))
reciprocal_distribution(m) = (i, j) -> (MEG.p⭢(m, i, j), MEG.p⭢(m, j, i), MEG.p⭤(m, i, j), 1 - MEG.p⭢(m, i, j) - MEG.p⭢(m, j, i) - MEG.p⭤(m, i, j))

function ubcm_with(x, d)
    m = UBCM(d = d)
    m.xᵣ .= x[1:length(m.xᵣ)]
    m.status[:params_computed] = true
    return m
end
function dbcm_with(x, y, d_out, d_in)
    m = DBCM(d_out = d_out, d_in = d_in)
    m.xᵣ .= x[1:length(m.xᵣ)]; m.yᵣ .= y[1:length(m.yᵣ)]
    m.status[:params_computed] = true
    return m
end
function rbcm_with(x, y, z, d_out, d_in, d_rec)
    m = RBCM(d_out = d_out, d_in = d_in, d_rec = d_rec)
    m.xᵣ .= x[1:length(m.xᵣ)]; m.yᵣ .= y[1:length(m.yᵣ)]; m.zᵣ .= z[1:length(m.zᵣ)]
    m.status[:params_computed] = true
    return m
end

# the same moments with every node in its own class: the sums then run over nodes
function per_node(M::MEG._Undirected{K, L}) where {K, L}
    MEG._Undirected{K, L}(map(v -> v[M.class], M.par), ones(Int, length(M.class)), collect(eachindex(M.class)))
end
function per_node(M::MEG._Directed{K, L}) where {K, L}
    MEG._Directed{K, L}(map(v -> v[M.class], M.par), ones(Int, length(M.class)), collect(eachindex(M.class)))
end
flat(x::Tuple) = collect(x)
flat(x::AbstractVector) = reduce(vcat, map(collect, x))

undirected_checks = (check_dimensions = false, check_directed = false)

@testset "Matrix-free variance" begin
    @testset "UBCM against all 1,024 graphs with 5 nodes" begin
        for (x, d) in (([0.3, 1.1, 2.5], [1, 2, 2, 3, 2]), ([0.8, 1.7], [2, 2, 2, 3, 3]), ([1.3], [2, 2, 2, 2, 2]), ([1e-3, 0.5, 40.0, 3.0], [1, 2, 3, 4, 4]))
            m = ubcm_with(x, d)
            networks = enumerate_networks(5, undirected_distribution(m))
            for X in (triangles, wedges, squares)
                Y(A) = X(A; undirected_checks...)
                @test metric_mean(m, X) ≈ expectation(Y, networks) rtol=1e-10
                @test metric_sigma(m, X) ≈ sqrt(first_order_variance(Y, networks)) rtol=1e-10
                X === squares || @test metric_sigma(m, X, method=:exact) ≈ sqrt(variance(Y, networks)) rtol=1e-10
            end
            for method in (:delta, :exact)
                @test metric_mean(m, sum) ≈ expectation(sum, networks) rtol=1e-10
                @test metric_sigma(m, sum, method=method) ≈ sqrt(variance(sum, networks)) rtol=1e-10
                for i in 1:5
                    Y(A) = sum(A[i, :])
                    @test metric_mean(m, degree, i) ≈ expectation(Y, networks) rtol=1e-10
                    @test metric_sigma(m, degree, i, method=method) ≈ sqrt(variance(Y, networks)) rtol=1e-10
                end
            end
        end
    end

    @testset "Directed models against all 4,096 digraphs with 4 nodes" begin
        x, y, z = [0.4, 1.2, 0.7, 2.0], [1.5, 0.3, 0.9, 0.6], [0.8, 0.1, 1.9, 0.5]
        cases = Any[(m, independent_distribution(m), false) for m in (dbcm_with(x, y, [1, 1, 2, 2], [2, 2, 1, 1]), dbcm_with(x, y, [1, 1, 1, 1], [1, 1, 1, 1]),
                                                                   dbcm_with(x, y, [1, 2, 3, 1], [2, 1, 1, 3]))]
        append!(cases, [(m, reciprocal_distribution(m), true) for m in (rbcm_with(x, y, z, [1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]),
                                                                        rbcm_with(x, y, z, [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]),
                                                                        rbcm_with(x, y, z, [1, 0, 1, 2], [2, 1, 1, 0], [0, 2, 1, 1]))])
        for (m, distribution, correlated) in cases
            networks = enumerate_networks(4, distribution)
            G̃ = [MEG.A(m, i, j) for i in 1:4, j in 1:4]
            σ̃ = sqrt.(G̃ .* (1 .- G̃))
            entry_delta(X) = sqrt(sum(abs2, σ̃ .* MEG.ForwardDiff.gradient(X, G̃)))

            μ, δ, σ = metric_mean(m, motifs), metric_sigma(m, motifs), metric_sigma(m, motifs, method=:exact)
            for (k, M) in enumerate(MOTIFS)
                @test μ[k] ≈ expectation(M, networks) rtol=1e-10
                @test δ[k] ≈ (correlated ? sqrt(first_order_variance(M, networks)) : entry_delta(M)) rtol=1e-10
                @test σ[k] ≈ sqrt(variance(M, networks)) rtol=1e-10
                @test σ[k] ≥ δ[k] * (1 - 1e-12)
                @test metric_mean(m, M) ≈ μ[k] rtol=1e-12
                @test metric_sigma(m, M) ≈ δ[k] rtol=1e-12
                @test metric_sigma(m, M, method=:exact) ≈ σ[k] rtol=1e-12
            end

            totals = ((sum, sum), (reciprocated_links, reciprocated_links))
            nodes = [(X, i, Y) for i in 1:4 for (X, Y) in ((outdegree, A -> sum(A[i, :])), (indegree, A -> sum(A[:, i])), (degree, A -> sum(A[i, :]) + sum(A[:, i])),
                     (reciprocated_degree, A -> reciprocated_degree(A, i)), (nonreciprocated_outdegree, A -> nonreciprocated_outdegree(A, i)),
                     (nonreciprocated_indegree, A -> nonreciprocated_indegree(A, i)))]
            for (args, Y) in vcat([((X,), Y) for (X, Y) in totals], [((X, i), Y) for (X, i, Y) in nodes])
                @test metric_mean(m, args...) ≈ expectation(Y, networks) rtol=1e-10
                @test metric_sigma(m, args..., method=:exact) ≈ sqrt(variance(Y, networks)) rtol=1e-10
                @test metric_sigma(m, args...) ≈ (correlated ? sqrt(first_order_variance(Y, networks)) : entry_delta(Y)) rtol=1e-10
            end

            # A ratio S/k is linearised as (S - r k)/⟨k⟩ with r = ⟨S⟩/⟨k⟩. Its first-order variance follows from the enumeration.
            ratios = Any[((reciprocity,), reciprocated_links, sum)]
            for i in 1:4
                push!(ratios, ((ANND_out, i), A -> sum(A[i, j] * sum(A[j, :]) for j in 1:4), A -> sum(A[i, :])))
                push!(ratios, ((ANND_in, i), A -> sum(A[j, i] * sum(A[:, j]) for j in 1:4), A -> sum(A[:, i])))
            end
            for (args, S, k) in ratios
                k̄ = expectation(k, networks)
                r = expectation(S, networks) / k̄
                @test metric_mean(m, args...) ≈ r rtol=1e-10
                if correlated
                    @test metric_sigma(m, args...) ≈ sqrt(first_order_variance(A -> (S(A) - r * k(A)) / k̄, networks)) rtol=1e-10
                else
                    @test metric_sigma(m, args...) ≈ entry_delta(A -> S(A) / k(A)) rtol=1e-10
                end
            end
        end
    end

    @testset "Equal to σₓ" begin
        same(x, y) = isapprox(x, y; rtol=1e-9)
        rhesus = MEG.rhesus_macaques()
        # undirected
        for m in (UBCM(MEG.Graphs.smallgraph(:karate)), UECM(MEG.SimpleWeightedGraphs.SimpleWeightedGraph(rhesus)), CReM(MEG.SimpleWeightedGraphs.SimpleWeightedGraph(rhesus)))
            m isa UECM ? solve_model!(m, method=:BFGS, analytical_gradient=true) : solve_model!(m)
            set_Ĝ!(m); set_σ!(m)
            n = size(m.Ĝ, 1)
            @test same(metric_sigma(m, sum), σₓ(m, sum))
            for X in (triangles, wedges, squares)
                Y(A) = X(A; undirected_checks...)
                @test same(metric_mean(m, X), Y(m.Ĝ))
                @test same(metric_sigma(m, X), σₓ(m, Y))
            end
            μ, σ = metric_mean(m, ANND), metric_sigma(m, ANND)
            @test length(μ) == length(σ) == n
            for i in 1:7:n
                @test same(μ[i], ANND(m.Ĝ, i; undirected_checks...))
                @test same(σ[i], σₓ(m, A -> ANND(A, i; undirected_checks...)))
                @test metric_sigma(m, ANND, i) == σ[i]
                @test same(metric_sigma(m, degree, i), σₓ(m, A -> sum(A[i, :])))
            end
            @test same(metric_sigma(m, gradient = (i, j) -> i * j / 10), σₓ(m, A -> sum(A[i, j] * i * j / 10 for i in 1:n, j in 1:n)))
            if !(m isa UBCM)
                set_Ŵ!(m); set_σʷ!(m)
                @test same(metric_mean(m, sum, layer=:weighted), sum(m.Ŵ))
                @test same(metric_sigma(m, sum, layer=:weighted), σₓ(m, sum, layer=:weighted))
                @test same(metric_mean(m, strength, 3), sum(m.Ŵ[3, :]))
                @test same(metric_sigma(m, strength, 3), σₓ(m, W -> sum(W[3, :]), layer=:weighted))
                @test metric_sigma(m, strength)[3] == metric_sigma(m, strength, 3)
                @test same(metric_sigma(m, layer=:weighted, gradient = (i, j) -> i - j / 3), σₓ(m, A -> sum(A[i, j] * (i - j / 3) for i in 1:n, j in 1:n), layer=:weighted))
            end
        end
        # directed
        for m in (DBCM(MEG.chesapeakebay()), RBCM(MEG.Graphs.SimpleDiGraph(rhesus)), DECM(rhesus), DCReM(rhesus), CRWCM(rhesus))
            m isa DECM ? solve_model!(m, method=:BFGS, analytical_gradient=true) : solve_model!(m)
            set_Ĝ!(m); set_σ!(m)
            n = size(m.Ĝ, 1)
            for (X, Y) in ((outdegree, A -> sum(A[2, :])), (indegree, A -> sum(A[:, 2])), (degree, A -> sum(A[2, :]) + sum(A[:, 2])))
                @test same(metric_mean(m, X, 2), Y(m.Ĝ))
                @test same(metric_sigma(m, X, 2), σₓ(m, Y))
                @test metric_sigma(m, X)[2] == metric_sigma(m, X, 2)
            end
            @test same(metric_sigma(m, sum), σₓ(m, sum))
            @test same(metric_sigma(m, gradient = (i, j) -> i + 3j), σₓ(m, A -> sum(A[i, j] * (i + 3j) for i in 1:n, j in 1:n)))
            if m isa Union{RBCM, CRWCM}
                # correlated directions: linearisation in the states of a dyad, which is not what σₓ does
                @test !isapprox(metric_sigma(m, M13), σₓ(m, M13); rtol=0.05)
                m isa RBCM && @test all(same.(metric_mean(m, motifs), motifs(m)))
            else
                σ = metric_sigma(m, motifs)
                @test all(same.(metric_mean(m, motifs), motifs(m.Ĝ)))
                @test all(same(σ[k], σₓ(m, MOTIFS[k])) for k in 1:13)
                @test same(metric_sigma(m, reciprocity), σₓ(m, reciprocity))
                @test same(metric_sigma(m, reciprocated_links), σₓ(m, reciprocated_links))
                for i in 1:7:n
                    @test same(metric_sigma(m, ANND_out, i), σₓ(m, A -> ANND_out(A, i, check_dimensions=false)))
                    @test same(metric_sigma(m, ANND_in, i), σₓ(m, A -> ANND_in(A, i, check_dimensions=false)))
                end
                @test same(metric_mean(m, ANND_in, 2), ANND_in(m.Ĝ, 2))
            end
            @test same(metric_mean(m, reciprocity), m isa DECM ? reciprocity(m.Ĝ) : reciprocity(m))
            if m isa Union{DECM, DCReM, CRWCM}
                set_Ŵ!(m); set_σʷ!(m)
                for (X, Y) in ((outstrength, W -> sum(W[2, :])), (instrength, W -> sum(W[:, 2])), (strength, W -> sum(W[2, :]) + sum(W[:, 2])))
                    @test same(metric_mean(m, X, 2), Y(m.Ŵ))
                    @test same(metric_sigma(m, X, 2), σₓ(m, Y, layer=:weighted))
                    @test metric_sigma(m, X)[2] == metric_sigma(m, X, 2)
                end
                @test same(metric_sigma(m, sum, layer=:weighted), σₓ(m, sum, layer=:weighted))
                @test same(metric_sigma(m, layer=:weighted, gradient = (i, j) -> i + 3j), σₓ(m, W -> sum(W[i, j] * (i + 3j) for i in 1:n, j in 1:n), layer=:weighted))
            end
        end
        # bipartite
        m = BiCM(corporateclub()); solve_model!(m); set_Ĝ!(m); set_σ!(m)
        @test same(metric_mean(m, sum), sum(m.Ĝ)) && same(metric_sigma(m, sum), σₓ(m, sum))
        i = m.⊤nodes[3]
        @test same(metric_mean(m, degree, i), sum(m.Ĝ[:, 3])) && same(metric_sigma(m, degree, i), σₓ(m, B -> sum(B[:, 3])))
        @test same(metric_sigma(m, gradient = (i, α) -> i + 2α), σₓ(m, B -> sum(B[i, α] * (i + 2α) for i in axes(B, 1), α in axes(B, 2))))

        G = MEG.Graphs.SimpleDiGraph(corporateclub())
        MEG.Graphs.rem_edge!(G, 1, first(MEG.Graphs.outneighbors(G, 1)))
        m = DBiCM(G); solve_model!(m); set_Ĝ!(m); set_σ!(m)
        for channel in (:to_top, :to_bottom, :both)
            @test same(metric_sigma(m, sum, channel=channel), σₓ(m, sum, channel=channel))
            @test same(metric_sigma(m, gradient = (i, α) -> i + 2α, channel=channel), σₓ(m, B -> sum(B[i, α] * (i + 2α) for i in axes(B, 1), α in axes(B, 2)), channel=channel))
        end
        @test metric_mean(m, sum) ≈ sum(m.Ĝ⁺) + sum(m.Ĝ⁻)
        @test metric_mean(m, sum, channel=:to_top) ≈ sum(m.Ĝ⁺)
        i = m.⊥nodes[2]
        @test same(metric_mean(m, outdegree, i), sum(m.Ĝ⁺[2, :])) && same(metric_sigma(m, outdegree, i), sqrt(sum(abs2, m.σ⁺[2, :])))
        @test same(metric_mean(m, indegree, i), sum(m.Ĝ⁻[2, :])) && same(metric_sigma(m, indegree, i), sqrt(sum(abs2, m.σ⁻[2, :])))
        @test same(metric_mean(m, reciprocity), reciprocity(m))
        @test same(metric_mean(m, reciprocated_links), 2 * sum(m.Ĝ⁺ .* m.Ĝ⁻))
        # exact variance of 2 Σ a⁺a⁻, a sum of independent terms
        P = m.Ĝ⁺ .* m.Ĝ⁻
        @test same(metric_sigma(m, reciprocated_links, method=:exact), 2 * sqrt(sum(P .* (1 .- P))))
    end

    @testset "Classes and nodes give the same sums" begin
        rhesus = MEG.rhesus_macaques()
        # A star-like weighted network: the class of the hub has one node. In the UECM, the parameters of a heavy node can then give a
        # negative variance for the pair (hub, hub), which does not exist.
        m = UECM(d = [6, 2, 2, 2, 2, 2, 2], s = [600, 101, 101, 101, 101, 101, 101])
        hub = m.dᵣ_ind[1]
        m.xᵣ .= 1.0; m.yᵣ .= 0.5; m.yᵣ[hub] = 1.4
        m.status[:params_computed] = true
        @test MEG._entry(MEG._moments(m, :weighted), hub, hub)[2] < 0 || MEG._entry(MEG._moments(m, :binary), hub, hub)[2] < 0
        models = Any[(m, (:binary, :weighted))]
        # at the edge, the moments of that pair are infinite or NaN, so a kernel must not even multiply them by zero
        for (x, y) in ((1.0, 1.0), (0.6, 1.25))
            m = UECM(d = [6, 2, 2, 2, 2, 2, 2], s = [600, 101, 101, 101, 101, 101, 101])
            m.xᵣ .= 1.0; m.yᵣ .= 0.5; m.xᵣ[hub] = x; m.yᵣ[hub] = y; m.status[:params_computed] = true
            @test any(l -> !all(isfinite, MEG._entry(MEG._moments(m, l), hub, hub)), (:binary, :weighted))
            push!(models, (m, (:binary, :weighted)))
        end
        m = DECM(d_out = [4, 1, 1, 1, 1], d_in = [4, 1, 1, 1, 1], s_out = [40, 9, 9, 9, 9], s_in = [40, 9, 9, 9, 9])
        hub = m.dᵣ_ind[1]
        m.xᵣ_out .= 0.7; m.xᵣ_in .= 1.2; m.yᵣ_out .= 0.4; m.yᵣ_in .= 0.6; m.yᵣ_out[hub] = 1.25; m.yᵣ_in[hub] = 1.3
        m.status[:params_computed] = true
        push!(models, (m, (:binary, :weighted)))
        for (x, y) in ((1.0, 1.0), (0.6, 1.25))
            m = DECM(d_out = [4, 1, 1, 1, 1], d_in = [4, 1, 1, 1, 1], s_out = [40, 9, 9, 9, 9], s_in = [40, 9, 9, 9, 9])
            m.xᵣ_out .= 0.7; m.xᵣ_in .= 1.2; m.yᵣ_out .= 0.4; m.yᵣ_in .= 0.6
            m.xᵣ_out[hub] = m.xᵣ_in[hub] = x; m.yᵣ_out[hub] = m.yᵣ_in[hub] = y; m.status[:params_computed] = true
            @test any(l -> !all(isfinite, MEG._entries(MEG._moments(m, l), hub, hub)), (:binary, :weighted))
            push!(models, (m, (:binary, :weighted)))
        end
        for (m, method) in ((UBCM(MEG.Graphs.smallgraph(:karate)), :fixedpoint), (DBCM(MEG.maspalomas()), :fixedpoint), (RBCM(MEG.Graphs.SimpleDiGraph(rhesus)), :fixedpoint),
                            (BiCM(corporateclub()), :fixedpoint), (DBiCM(MEG.Graphs.SimpleDiGraph(corporateclub())), :fixedpoint))
            solve_model!(m, method=method)
            push!(models, (m, (:binary,)))
        end
        undirected = (sum, degree, wedges, triangles, squares, ANND)
        directed = (sum, reciprocated_links, degree, outdegree, reciprocated_degree, reciprocity, ANND_in, ANND_out, motifs)
        for (m, layers) in models, layer in layers
            M = MEG._moments(m, layer)
            M̃ = per_node(M)
            Xs = layer === :weighted ? (m isa DECM ? (sum, strength, outstrength, instrength) : (sum, strength)) :
                 m isa BiCM ? (sum, degree) : m isa DBiCM ? directed[1:6] : M isa MEG._Undirected ? undirected : directed
            for X in Xs, method in (Val(:delta), Val(:exact))
                method === Val(:exact) && X in (squares, ANND, ANND_in, ANND_out, reciprocity) && continue
                a, b = flat(MEG._metric(M, X, nothing, method)), flat(MEG._metric(M̃, X, nothing, method))
                @test all(isfinite, a)
                @test a ≈ b rtol=1e-10
            end
        end
    end

    @testset "z-scores and observed values" begin
        rhesus = MEG.rhesus_macaques()
        W = Matrix(transpose(rhesus.weights)); B = Int.(W .> 0)
        m = CRWCM(rhesus); solve_model!(m)
        obs(X, args...; layer=MEG._default_layer(X)) = MEG._observed_metric(m, X, isempty(args) ? nothing : args[1], layer, nothing)
        @test obs(sum) == sum(B) && obs(sum, layer=:weighted) == sum(W)
        @test obs(motifs) == motifs(B) && obs(M4) == M4(B)
        @test obs(outstrength, 2) == sum(W[2, :]) && obs(instrength) == vec(sum(W, dims=1))
        @test obs(reciprocity) == reciprocity(B) && obs(reciprocated_links) == reciprocated_links(B)
        @test obs(ANND_in) ≈ ANND_in(B) && obs(ANND_out, 3) ≈ ANND_out(B, 3)
        @test metric_zscore(m, motifs, method=:exact) ≈ (motifs(B) .- metric_mean(m, motifs)) ./ metric_sigma(m, motifs, method=:exact)
        @test metric_zscore(m, M13) ≈ (M13(B) - metric_mean(m, M13)) / metric_sigma(m, M13)
        @test maximum(abs, metric_zscore(m, outdegree)) < 1e-5     # fixed by the constraints
        @test maximum(abs, metric_zscore(m, outstrength)) < 1e-5
        m = DBCM(maspalomas()); solve_model!(m)     # nodes 23 and 24 have no outgoing links
        z = metric_zscore(m, outdegree)
        @test findall(isnan, z) == [23, 24] && maximum(abs, filter(!isnan, z)) < 1e-5
        m = DCReM(rhesus); solve_model!(m)
        @test obs(strength) == vec(sum(W, dims=1)) .+ vec(sum(W, dims=2)) && obs(strength, 3) == sum(W[3, :]) + sum(W[:, 3])
        @test maximum(abs, metric_zscore(m, strength)) < 1e-5

        Gu = MEG.SimpleWeightedGraphs.SimpleWeightedGraph(rhesus)
        m = CReM(Gu); solve_model!(m)
        Wu = Matrix(Gu.weights); Bu = Int.(Wu .> 0)
        @test obs(sum) == sum(Bu) && obs(sum, layer=:weighted) == sum(Wu)
        @test obs(triangles) == triangles(Bu) && obs(wedges) == wedges(Bu) && obs(strength, 4) == sum(Wu[4, :])
        @test metric_zscore(m, triangles) ≈ (triangles(Bu) - metric_mean(m, triangles)) / metric_sigma(m, triangles)
        @test obs(ANND) ≈ ANND(Bu) && obs(ANND, 2) ≈ ANND(Bu, 2) && obs(squares) == squares(Bu)

        # a directed model reads every link of an undirected graph in both directions
        for model in (DCReM, CRWCM)
            m = with_logger(() -> model(Gu), NullLogger()); solve_model!(m, method_conditional=:BFGS)
            @test obs(strength) ≈ 2 .* vec(sum(Wu, dims=1)) && obs(sum) == sum(Bu) && obs(outdegree) == vec(sum(Bu, dims=2))
            @test maximum(abs, metric_zscore(m, strength)) < 1e-4 && maximum(abs, metric_zscore(m, sum)) < 1e-4
        end
        m = with_logger(() -> DBCM(MEG.Graphs.SimpleGraph(Gu)), NullLogger()); solve_model!(m, method=:BFGS)
        @test obs(motifs) == motifs(Bu) && obs(sum) == sum(Bu) && obs(reciprocity) == 1

        G = MEG.Graphs.SimpleDiGraph(corporateclub())
        MEG.Graphs.rem_edge!(G, 1, first(MEG.Graphs.outneighbors(G, 1)))
        m = DBiCM(G); solve_model!(m)
        B⁺, B⁻ = biadjacency_matrices(m)
        @test MEG._observed_metric(m, sum, nothing, :binary, :to_top) == sum(B⁺)
        @test MEG._observed_metric(m, sum, nothing, :binary, :to_bottom) == sum(B⁻)
        @test MEG._observed_metric(m, sum, nothing, :binary, nothing) == sum(B⁺) + sum(B⁻)

        # no observed network
        m = UBCM(d = [2, 2, 1, 1]); solve_model!(m)
        @test_throws ArgumentError metric_zscore(m, triangles)
        @test metric_mean(m, degree) ≈ [2, 2, 1, 1] rtol=1e-6
    end

    @testset "Unsupported combinations" begin
        karate = UBCM(MEG.Graphs.smallgraph(:karate))
        @test_throws ArgumentError metric_sigma(karate, triangles)               # not solved
        solve_model!(karate)
        message(f) = try f(); "" catch e; e isa ArgumentError ? sprint(showerror, e) : rethrow() end
        @test occursin("σₓ", message(() -> metric_sigma(karate, M13)))
        @test occursin("ensemble_zscores", message(() -> metric_sigma(karate, A -> sum(A)^2)))
        @test occursin("no exact variance", message(() -> metric_sigma(karate, squares, method=:exact)))
        @test occursin("no exact variance", message(() -> metric_sigma(karate, ANND, 3, method=:exact)))
        @test occursin("single node", message(() -> metric_sigma(karate, triangles, 3)))
        @test occursin("no :weighted layer", message(() -> metric_sigma(karate, sum, layer=:weighted)))
        @test occursin("only links", message(() -> metric_sigma(karate, strength)))
        @test occursin("No matrix-free formula", message(() -> metric_sigma(karate, reciprocity, method=:exact)))   # `:delta` does not exist either
        @test occursin("this function", message(() -> metric_sigma(karate, A -> 1.0))) && !occursin("Vn_", message(() -> metric_sigma(karate, V_motifs)))
        @test_throws ArgumentError metric_sigma(karate, triangles, method=:foo)
        @test_throws ArgumentError metric_sigma(karate, degree, 35)
        @test_throws ArgumentError metric_sigma(karate, sum, channel=:both)
        @test_throws ArgumentError metric_sigma(karate, gradient = (i, j) -> 1, channel=:both)
        @test_throws UndefKeywordError metric_sigma(karate)
        d = DECM(MEG.rhesus_macaques()); solve_model!(d, method=:BFGS, analytical_gradient=true)
        @test occursin("ANND_in", message(() -> metric_sigma(d, ANND)))
        @test occursin("weighted layer", message(() -> metric_sigma(d, motifs, layer=:weighted)))
        @test occursin("weighted layer", message(() -> metric_sigma(d, strength, layer=:binary)))
        b = BiCM(corporateclub()); solve_model!(b)
        @test occursin("Vn_sigma", message(() -> metric_sigma(b, V_motifs)))
        for X in (triangles, wedges, squares, ANND)
            @test_throws ArgumentError metric_sigma(b, X)
        end
        db = DBiCM(MEG.Graphs.SimpleDiGraph(corporateclub())); solve_model!(db)
        for X in (motifs, ANND_in, ANND_out)
            @test_throws ArgumentError metric_sigma(db, X)
        end
        @test !occursin("Use `ANND_in`", message(() -> metric_sigma(db, ANND)))
        @test_throws ArgumentError metric_sigma(db, M13)
        @test_throws ArgumentError metric_sigma(db, reciprocity, channel=:to_top)
        @test_throws ArgumentError metric_sigma(db, sum, channel=:out)
    end

    @testset "Memory, precision and inference" begin
        G = MEG.Graphs.barabasi_albert(3000, 4, seed=161)
        m = UBCM(G); solve_model!(m)
        d = DBCM(MEG.Graphs.SimpleDiGraph(G)); solve_model!(d)
        # a matrix of 3000 × 3000 takes 72 MB
        for (model, X, limit) in ((m, triangles, 1e6), (m, wedges, 1e6), (m, squares, 1e6), (m, degree, 1e6), (m, ANND, 5e6), (d, M13, 1e6), (d, motifs, 1e6), (d, reciprocity, 1e6), (d, ANND_out, 1e6))
            metric_sigma(model, X)
            @test (@allocated metric_sigma(model, X)) < limit * max(1, Threads.nthreads() / 2)
        end
        g(i, j) = 0.5
        metric_sigma(m, gradient=g)
        @test (@allocated metric_sigma(m, gradient=g)) < 1e5
        @test isnothing(m.Ĝ) && isnothing(d.Ĝ)

        # derivatives in a type with a small range: the square of the integer does not fit in an `Int`
        karate = UBCM(MEG.Graphs.smallgraph(:karate)); solve_model!(karate)
        rhesus = DBCM(MEG.Graphs.SimpleDiGraph(MEG.rhesus_macaques())); solve_model!(rhesus)
        club = BiCM(corporateclub()); solve_model!(club)
        directed_club = DBiCM(MEG.Graphs.SimpleDiGraph(corporateclub())); solve_model!(directed_club)
        for model in (karate, rhesus, club, directed_club)
            unit = metric_sigma(model, gradient=(i, j) -> 1.0)
            @test metric_sigma(model, gradient=(i, j) -> 4_000_000_000) ≈ 4e9 * unit
            @test metric_sigma(model, gradient=(i, j) -> Int8(100)) ≈ 100 * unit
            @test metric_sigma(model, gradient=(i, j) -> Float16(300)) ≈ 300 * unit
        end

        m₃₂ = UBCM(MEG.Graphs.smallgraph(:karate), precision=Float32); solve_model!(m₃₂)
        m₆₄ = UBCM(MEG.Graphs.smallgraph(:karate)); solve_model!(m₆₄)
        @test metric_sigma(m₃₂, triangles, method=:exact) isa Float32
        @test metric_sigma(m₃₂, triangles, method=:exact) ≈ metric_sigma(m₆₄, triangles, method=:exact) rtol=1e-3
        @test metric_mean(m₃₂, degree) isa Vector{Float32}
        @test metric_zscore(m₃₂, wedges) isa Float32

        M = MEG._moments(m₆₄, :binary)
        for X in (triangles, wedges, squares, sum)
            @test @inferred(MEG._metric(M, X, nothing, Val(:delta))) isa Tuple{Float64, Float64}
        end
        r = RBCM(MEG.Graphs.SimpleDiGraph(MEG.rhesus_macaques())); solve_model!(r)
        M = MEG._moments(r, :binary)
        @test @inferred(MEG._metric(M, M13, nothing, Val(:exact))) isa Tuple{Float64, Float64}
        @test @inferred(MEG._metric(M, ANND_in, 1, Val(:delta))) isa Tuple{Float64, Float64}
    end

    @testset "The number of tasks does not change the result" begin
        # more than 100 classes, so that the sums are spread over the threads (when there are several)
        rng = MEG.Xoshiro(7)
        G = MEG.Graphs.SimpleDiGraph(1500)
        for e in MEG.Graphs.edges(MEG.Graphs.barabasi_albert(1500, 5, seed=7))
            u, v, r = MEG.Graphs.src(e), MEG.Graphs.dst(e), rand(rng)
            r < 0.7 && MEG.Graphs.add_edge!(G, u, v)
            r > 0.4 && MEG.Graphs.add_edge!(G, v, u)
        end
        m = RBCM(G); solve_model!(m)
        M = MEG._moments(m, :binary)
        @test MEG._nclasses(M) > 200
        exact = MEG._motif_moments(M, ntuple(Val, 13), Val(:exact))
        @test MEG._motif_moments(M, ntuple(Val, 13), Val(:exact)) == exact
        @test collect(first.(exact)) ≈ motifs(m) rtol=1e-10                # from the dense dyadic matrices
        @test all(last.(exact) .≥ last.(MEG._motif_moments(M, ntuple(Val, 13), Val(:delta))))
        # a buffer that is shared between tasks gives wrong sums
        row(buffer, a) = (fill!(buffer, a); yield(); sum(buffer))
        @test MEG._map_rows(row, Int, 400, () -> zeros(Int, 50); ntasks=8) == 50 .* (1:400) == MEG._map_rows(row, Int, 400, () -> zeros(Int, 50); ntasks=1)
    end

    @testset "ensemble_zscores draws the same sample as rand(m, n)" begin
        m = RBCM(MEG.Graphs.SimpleDiGraph(MEG.rhesus_macaques())); solve_model!(m)
        res = ensemble_zscores(m, motifs, n=37, rng=MEG.Xoshiro(5))
        values = [motifs(MEG._binary_matrix(g)) for g in rand(m, 37, rng=MEG.Xoshiro(5))]
        μ = sum(values) ./ 37
        @test res.μ == μ
        @test res.σ == sqrt.(sum(v -> (v .- μ) .^ 2, values) ./ 36)
        @test ensemble_zscores(m, sum, n=5, rng=MEG.Xoshiro(5)).μ isa Float64
    end

    @testset "reciprocated_links" begin
        G = MEG.Graphs.SimpleDiGraph(MEG.rhesus_macaques())
        A = Matrix(MEG.Graphs.adjacency_matrix(G))
        @test reciprocated_links(G) == reciprocated_links(A) == sum(A .* A')
        @test reciprocated_links(G) / MEG.Graphs.ne(G) ≈ reciprocity(G)
        L = copy(G); MEG.Graphs.add_edge!(L, 1, 1)
        @test reciprocated_links(L) == reciprocated_links(G)      # a self-loop is not a reciprocated link
        @test_throws DimensionMismatch reciprocated_links(rand(2, 3))
        @test_throws ArgumentError reciprocated_links(MEG.Graphs.smallgraph(:karate))
    end
end
