using Test
using MaxEntropyGraphs
import LinearAlgebra

# End-to-end validation of the package's headline scientific claims, complementing the
# unit tests in models.jl / metrics.jl:
#   1. Solver parity   - the different solution methods converge to the SAME maximum-likelihood
#                        point (not just each satisfying the constraints in isolation).
#   2. Ensemble vs.    - the analytically computed ensemble averages (degrees, edges, triangles,
#      sampling          strengths, bipartite motifs) agree with a Monte-Carlo estimate from sampled
#                        graphs, and the sampler reproduces the models' analytical second moments
#                        (edge-count / weight variances and the delta-method σₓ, including the
#                        within-dyad covariance terms of the undirected and reciprocal models).
#   3. Projection      - the statistical validation of bipartite projections actually filters:
#      significance      a stricter significance level yields a subset of the looser one.
# All stochastic checks use a fixed RNG seed (Xoshiro), so they are deterministic.

const Graphs = MaxEntropyGraphs.Graphs

_mean(xs) = sum(xs) / length(xs)
_var(xs) = (m = _mean(xs); sum(abs2, xs .- m) / (length(xs) - 1))

# A deterministic bipartite graph with a *planted* significant co-occurrence: three "hub"
# bottom nodes each share the same 10 top neighbours (out of 100), so their observed
# co-occurrence (~10) far exceeds the BiCM expectation (~10^2/100 = 1) and must survive the
# projection's significance filter. The remaining bottom nodes get a sparse deterministic
# background so the degree sequence is non-degenerate.
function _planted_bipartite()
    Nb, Nt, hubs, hubdeg = 24, 100, 3, 10
    g = Graphs.SimpleGraph(Nb + Nt)
    topnode(j) = Nb + j
    for b in 1:hubs, j in 1:hubdeg
        Graphs.add_edge!(g, b, topnode(j))
    end
    for b in (hubs+1):Nb, k in 0:2
        j = ((b * 7 + k * 13) % Nt) + 1
        Graphs.add_edge!(g, b, topnode(j))
    end
    # The patterns above leave part of the top layer untouched. Those vertices are isolated, and an
    # isolated vertex has no determinable layer — `bipartite_map` would put every one of them in ⊥,
    # turning this 24x100 graph into a 57x67 model. `BiCM` now refuses such input, so attach the
    # leftovers deterministically; the planted hub co-occurrence that the projection tests rely on is
    # untouched.
    for j in 1:Nt
        Graphs.degree(g, topnode(j)) == 0 && Graphs.add_edge!(g, hubs + 1 + (j % (Nb - hubs)), topnode(j))
    end
    return g
end

@testset "ensemble validation" begin

    @testset "solver parity (UBCM)" begin
        G = Graphs.SimpleGraphs.smallgraph(:karate)
        d = Graphs.degree(G)
        # (method, analytical_gradient) combinations that should all reach the MLE
        configs = [(:fixedpoint, false), (:BFGS, true), (:BFGS, false), (:LBFGS, true), (:Newton, false)]
        expected = Vector{Vector{Float64}}()
        for (method, ag) in configs
            m = UBCM(G)
            solve_model!(m, method = method, analytical_gradient = ag)
            push!(expected, Float64.(degree(m, method = :reduced)))
        end
        # every method reproduces the observed degree sequence (the constraint / MLE)
        for e in expected
            @test isapprox(e, d, rtol = 1e-3)
        end
        # every method converges to the same point as the fixed-point reference
        for e in expected[2:end]
            @test isapprox(expected[1], e, rtol = 1e-3)
        end
    end

    @testset "solver parity (DBCM)" begin
        G = MaxEntropyGraphs.maspalomas()
        dout = Graphs.outdegree(G)
        din = Graphs.indegree(G)
        mats = Matrix{Float64}[]
        for (method, ag) in [(:fixedpoint, false), (:BFGS, true), (:BFGS, false), (:Newton, false)]
            m = DBCM(G)
            solve_model!(m, method = method, analytical_gradient = ag)
            push!(mats, Float64.(MaxEntropyGraphs.Ĝ(m)))
        end
        # each solution reproduces the directed degree constraints
        for A in mats
            @test isapprox(vec(sum(A, dims = 2)), dout, rtol = 1e-3)
            @test isapprox(vec(sum(A, dims = 1)), din, rtol = 1e-3)
        end
        # all methods agree on the expected adjacency matrix
        for A in mats[2:end]
            @test isapprox(mats[1], A, rtol = 1e-3)
        end
    end

    @testset "solver parity (RBCM)" begin
        G = Graphs.SimpleDiGraph(MaxEntropyGraphs.rhesus_macaques())
        dout = MaxEntropyGraphs.nonreciprocated_outdegree(G)
        din = MaxEntropyGraphs.nonreciprocated_indegree(G)
        drec = MaxEntropyGraphs.reciprocated_degree(G)
        mats = Matrix{Float64}[]
        for (method, ag) in [(:fixedpoint, false), (:BFGS, true), (:BFGS, false), (:Newton, false)]
            m = RBCM(G)
            solve_model!(m, method = method, analytical_gradient = ag)
            # each solution reproduces the three reciprocal degree constraints
            @test isapprox(MaxEntropyGraphs.nonreciprocated_outdegree(m), dout, rtol = 1e-3)
            @test isapprox(MaxEntropyGraphs.nonreciprocated_indegree(m), din, rtol = 1e-3)
            @test isapprox(MaxEntropyGraphs.reciprocated_degree(m), drec, rtol = 1e-3)
            push!(mats, Float64.(MaxEntropyGraphs.Ĝ(m)))
        end
        # all methods agree on the expected adjacency matrix
        for A in mats[2:end]
            @test isapprox(mats[1], A, rtol = 1e-3)
        end
    end

    @testset "BiCM :fixedpoint survives the gauge-singular accelerator" begin
        # The BiCM fixed-point map is gauge-equivariant, G(θ+c·g) = G(θ)+c·g, so g is an eigenvector
        # of its Jacobian with eigenvalue exactly 1 and the residual is blind to the gauge component.
        # Anderson's least-squares — built from residual differences, all of which then lie in gᗮ — is
        # therefore rank-deficient by construction and emits NaN. `solve_model!` steps the accelerator's
        # memory down (default -> m=2 -> m=0/Picard) to escape it. These seeds are graphs on which the
        # un-laddered accelerator provably blows up; each must now solve.
        function _bip(seed, Nb, Nt, p)
            rng = MaxEntropyGraphs.Xoshiro(seed); g = Graphs.SimpleGraph(Nb + Nt)
            for b in 1:Nb, t in 1:Nt; rand(rng) < p && Graphs.add_edge!(g, b, Nb + t); end
            for b in 1:Nb; Graphs.degree(g, b) == 0 && Graphs.add_edge!(g, b, Nb + rand(rng, 1:Nt)); end
            for t in 1:Nt; Graphs.degree(g, Nb + t) == 0 && Graphs.add_edge!(g, rand(rng, 1:Nb), Nb + t); end
            g
        end
        for (seed, Nb, Nt, p) in [(4, 12, 19, 0.52), (11, 19, 10, 0.48), (34, 16, 19, 0.52),
                                  (38, 20, 16, 0.44), (47, 16, 13, 0.56), (48, 17, 16, 0.44)]
            m = BiCM(_bip(seed, Nb, Nt, p))
            solve_model!(m, method = :fixedpoint)          # the default method
            MaxEntropyGraphs.set_Ĝ!(m)
            @test isapprox(vec(sum(m.Ĝ, dims = 2)), m.d⊥, atol = 1e-6)
            @test isapprox(vec(sum(m.Ĝ, dims = 1)), m.d⊤, atol = 1e-6)
        end

        # the gauge identity the whole thing rests on
        m = BiCM(_bip(4, 12, 19, 0.52))
        n⊥ = m.status[:d⊥_unique]; nθ = length(m.θᵣ)
        θ = MaxEntropyGraphs.initial_guess(m); θ[isinf.(θ)] .= 0.0
        g = vcat(ones(n⊥), -ones(nθ - n⊥))
        xb = zeros(length(m.d⊥ᵣ)); yb = zeros(length(m.d⊤ᵣ)); Gb = zeros(nθ)
        step(v) = copy(MaxEntropyGraphs.BiCM_reduced_iter!(copy(v), m.d⊥ᵣ, m.d⊤ᵣ, m.f⊥, m.f⊤,
                                                           m.d⊥ᵣ_nz, m.d⊤ᵣ_nz, xb, yb, Gb, n⊥))
        for c in (0.3, -1.5)
            @test step(θ .+ c .* g) ≈ step(θ) .+ c .* g   rtol = 1e-12
        end
    end

    @testset "BiCM saturation ceiling counts live vertices" begin
        # a vertex adjacent to every LIVE counterpart forces p = 1, so its fitness diverges; dead
        # vertices cannot be connected to and must not raise the ceiling
        @test_throws DomainError BiCM(nothing; d⊥ = [4, 2, 2, 1, 0], d⊤ = [3, 3, 2, 1, 0])
        @test BiCM(nothing; d⊥ = [4, 2, 2, 1, 0], d⊤ = [2, 2, 2, 2, 1]) isa BiCM
    end

    @testset "dead channels are honoured from every initial guess" begin
        # `ind_inf` used to be `findall(isinf, θ₀)`, i.e. read off the INITIAL GUESS. Only the
        # `:degrees`/`:strengths` family puts an Inf there, so `:uniform`/`:random` left every
        # zero-degree class with a finite parameter and the fit came back silently wrong while
        # reporting Success (BiCM on a planted bipartite graph: degree residual 9.85). It is now
        # derived from the data. Guard all four affected models — the RBCM already did it right.
        @testset "BiCM (from degree sequences — the supported way to have a dead channel)" begin
            # A BiCM built from a GRAPH can no longer contain a dead channel: a zero-degree vertex is
            # an isolated vertex, whose layer is undetermined, and the constructor now refuses it.
            # From explicit degree sequences the partition is stated by the caller, so zeros are fine.
            d⊥ = [0, 2, 2, 1, 3, 0]
            d⊤ = [2, 3, 1, 2, 0]
            m0 = BiCM(nothing; d⊥ = d⊥, d⊤ = d⊤)
            @test count(iszero, m0.d⊥ᵣ) + count(iszero, m0.d⊤ᵣ) > 0    # the probe is actually degenerate
            # `:chung_lu` needs the graph, so it is not applicable here
            for initial in (:degrees, :uniform, :random)
                m = BiCM(nothing; d⊥ = d⊥, d⊤ = d⊤)
                solve_model!(m, method = :BFGS, initial = initial)
                MaxEntropyGraphs.set_Ĝ!(m)
                @test isapprox(vec(sum(m.Ĝ, dims = 2)), d⊥, atol = 1e-6)
                @test isapprox(vec(sum(m.Ĝ, dims = 1)), d⊤, atol = 1e-6)
            end
        end

        @testset "BiCM rejects a graph with isolated vertices" begin
            g = Graphs.SimpleGraph(8)
            for b in 1:3; Graphs.add_edge!(g, b, 3 + b); end            # vertices 7, 8 isolated
            @test_throws ArgumentError BiCM(g)
            # ... and accepts the same graph once they are gone
            g2 = Graphs.SimpleGraph(6)
            for b in 1:3; Graphs.add_edge!(g2, b, 3 + b); end
            @test BiCM(g2) isa BiCM
        end

        @testset "DBCM" begin
            G = MaxEntropyGraphs.maspalomas()                    # has zero out- and in-degrees
            dout = Graphs.outdegree(G); din = Graphs.indegree(G)
            @test count(iszero, dout) + count(iszero, din) > 0
            for initial in (:degrees, :uniform, :chung_lu)
                m = DBCM(G)
                solve_model!(m, method = :BFGS, initial = initial)
                MaxEntropyGraphs.set_Ĝ!(m)
                @test isapprox(vec(sum(m.Ĝ, dims = 2)), dout, atol = 1e-5)
                @test isapprox(vec(sum(m.Ĝ, dims = 1)), din, atol = 1e-5)
            end
        end
    end

    @testset "solver parity + gauge structure (DECM)" begin
        G = MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedDiGraph(MaxEntropyGraphs.rhesus_macaques())
        A = MaxEntropyGraphs.SimpleWeightedGraphs.weights(G)
        dout = Graphs.outdegree(G); din = Graphs.indegree(G)
        sout = vec(sum(A, dims = 2)); sin_ = vec(sum(A, dims = 1))
        mats = Matrix{Float64}[]
        # The recommended methods must work from EVERY initial guess: `:Newton` used to fail outright
        # from `:uniform` (singular Hessian — see `_decm_gauge`) on every network tested, so that
        # combination is the regression guard. `:LBFGS` is documented as not recommended here (the
        # limited-memory approximation cannot represent this Hessian, so it needs ~7300 iterations from
        # `:strengths` and exceeds the cap from the far `:uniform` start); it is covered only from the
        # guesses where it is expected to converge.
        combos = vcat([(meth, init) for meth in (:BFGS, :Newton)
                                    for init in (:strengths, :strengths_minor, :uniform)],
                      [(:LBFGS, :strengths), (:LBFGS, :strengths_minor)])
        for (method, initial) in combos
            m = DECM(G)
            solve_model!(m, method = method, initial = initial)
            MaxEntropyGraphs.set_Ĝ!(m); MaxEntropyGraphs.set_Ŵ!(m)
            @test isapprox(vec(sum(m.Ĝ, dims = 2)), dout, rtol = 1e-3)
            @test isapprox(vec(sum(m.Ĝ, dims = 1)), din, rtol = 1e-3)
            @test isapprox(vec(sum(m.Ŵ, dims = 2)), sout, rtol = 1e-3)
            @test isapprox(vec(sum(m.Ŵ, dims = 1)), sin_, rtol = 1e-3)
            push!(mats, Float64.(m.Ĝ))
        end
        # every method/initial-guess combination agrees on the expected adjacency matrix
        for M in mats[2:end]
            @test isapprox(mats[1], M, rtol = 1e-3)
        end

        # the likelihood is EXACTLY flat along the two gauge directions (this is what makes the
        # Hessian singular and what `_decm_gauge` compensates for in the `:Newton` path)
        m = DECM(G); n = length(m.dᵣ_out)
        L = θ -> MaxEntropyGraphs.L_DECM_reduced(θ, m.dᵣ_out, m.dᵣ_in, m.sᵣ_out, m.sᵣ_in, m.f, n)
        θ = MaxEntropyGraphs.initial_guess(m); θ[isinf.(θ)] .= 0.0
        θ[2n+1:end] .= abs.(θ[2n+1:end]) .+ 0.5          # strictly inside β_out,i + β_in,j > 0
        gα = vcat(ones(n), -ones(n), zeros(2n))
        gβ = vcat(zeros(2n), ones(n), -ones(n))
        @test sum(m.f .* m.dᵣ_out) == sum(m.f .* m.dᵣ_in)     # balance that makes the α gauge exact
        @test sum(m.f .* m.sᵣ_out) == sum(m.f .* m.sᵣ_in)     # balance that makes the β gauge exact
        for c in (0.25, -1.5, 3.0)
            @test L(θ .+ c .* gα) ≈ L(θ) rtol = 1e-14
            @test L(θ .+ c .* gβ) ≈ L(θ) rtol = 1e-14
        end
        # the gauge term itself vanishes on the canonical representative and is gauge-covariant
        @test MaxEntropyGraphs._decm_gauge(θ .- (sum(θ[1:n]) - sum(θ[n+1:2n])) / (2n) .* gα
                                             .- (sum(θ[2n+1:3n]) - sum(θ[3n+1:end])) / (2n) .* gβ, n) < 1e-20
    end

    @testset "analytical ensemble averages vs sampling (RBCM)" begin
        G = Graphs.SimpleDiGraph(MaxEntropyGraphs.rhesus_macaques())
        nv = Graphs.nv(G)
        model = RBCM(G)
        solve_model!(model)
        set_Ĝ!(model)
        set_σ!(model)
        N = 2000
        S = rand(model, N; rng = MaxEntropyGraphs.Xoshiro(161))
        @test length(S) == N

        # (a) sampled mean reciprocal degree sequences == the constraints (exact in expectation)
        sampled_rec = zeros(Float64, nv)
        sampled_nro = zeros(Float64, nv)
        for g in S
            sampled_rec .+= MaxEntropyGraphs.reciprocated_degree(g)
            sampled_nro .+= MaxEntropyGraphs.nonreciprocated_outdegree(g)
        end
        sampled_rec ./= N
        sampled_nro ./= N
        @test isapprox(sampled_rec, model.d_rec, atol = 0.4)
        @test isapprox(sampled_nro, model.d_out, atol = 0.4)

        # (b) the sampler reproduces the analytical within-dyad covariance Cov(aᵢⱼ, aⱼᵢ) = p⭤ - ⟨aᵢⱼ⟩⟨aⱼᵢ⟩
        #     (the defining difference with the DBCM). Checked on the 5 largest-|C| dyads.
        C = MaxEntropyGraphs._cov_dyads(model)
        pairs = [(i, j) for i in 1:nv for j in i+1:nv]
        sort!(pairs, by = p -> -abs(C[p...]))
        for (i, j) in pairs[1:5]
            a_ij = [Float64(Graphs.has_edge(g, i, j)) for g in S]
            a_ji = [Float64(Graphs.has_edge(g, j, i)) for g in S]
            emp_cov = _mean(a_ij .* a_ji) - _mean(a_ij) * _mean(a_ji)
            # standard error of a covariance of Bernoullis is ≲ 1/(2√N); use a 4·SE guard band
            @test isapprox(emp_cov, C[i, j], atol = 4 / (2 * sqrt(N)))
        end

        # (c) exact analytical motif expectations == sampled means (Squartini eq. C.16)
        expected_motifs = motifs(model)
        sampled_motifs = _mean([motifs(Matrix(Graphs.adjacency_matrix(g))) for g in S])
        for k in [1, 6, 8, 13] # well-populated motifs on this network
            @test isapprox(expected_motifs[k], sampled_motifs[k], rtol = 0.1)
        end

        # (d) the covariance-aware delta method is exact for linear metrics:
        #     Var(#links) = Σ σ²ᵢⱼ + Σ Cov(aᵢⱼ,aⱼᵢ) reproduced by the sampler
        analytical_σL = MaxEntropyGraphs.σₓ(model, sum)
        ne_samples = [Graphs.ne(g) for g in S]
        @test isapprox(analytical_σL, sqrt(_var(ne_samples)), rtol = 0.1)
        # without the covariance term the variance would be underestimated on this
        # high-reciprocity network (this is what distinguishes the RBCM from the DBCM)
        @test sqrt(sum(model.σ .^ 2)) < 0.9 * sqrt(_var(ne_samples))
    end

    @testset "analytical ensemble averages vs sampling (DCReM)" begin
        G = MaxEntropyGraphs.rhesus_macaques()
        nv = Graphs.nv(G)
        model = DCReM(G)
        solve_model!(model)
        set_Ĝ!(model); set_σ!(model); set_Ŵ!(model); set_σʷ!(model)
        N = 2000
        S = rand(model, N; rng = MaxEntropyGraphs.Xoshiro(161))

        # (a) sampled mean out/in-strengths == the constraints (exact in expectation);
        #     per-node tolerance from the weight variances: 5·SE of the row sums
        sampled_sout = zeros(Float64, nv)
        for g in S
            sampled_sout .+= MaxEntropyGraphs.outstrength(g)
        end
        sampled_sout ./= N
        se_sout = sqrt.(vec(sum(model.σʷ .^ 2, dims = 2)) ./ N)
        @test all(abs.(sampled_sout .- model.s_out) .<= 5 .* se_sout)

        # (b) under the DBCM binary layer the two directions of a dyad are independent:
        #     empirical Cov(wᵢⱼ, wⱼᵢ) is statistically compatible with zero on the heaviest dyads
        Wm = model.Ŵ
        pairs = [(i, j) for i in 1:nv for j in i+1:nv]
        sort!(pairs, by = p -> -(Wm[p...] + Wm[p[2], p[1]]))
        for (i, j) in pairs[1:5]
            w_ij = [Float64(g.weights[j, i]) for g in S] # SimpleWeightedGraphs stores weights[dst, src]
            w_ji = [Float64(g.weights[i, j]) for g in S]
            emp_cov = _mean(w_ij .* w_ji) - _mean(w_ij) * _mean(w_ji)
            se = sqrt(_var(w_ij) * _var(w_ji) / N)
            @test abs(emp_cov) <= 5 * se
        end

        # (c) the weighted delta method is exact for linear metrics: σ[W_tot] reproduced by the sampler
        analytical_σW = MaxEntropyGraphs.σₓ(model, sum, layer = :weighted)
        Wtot_samples = [sum(g.weights) for g in S]
        @test isapprox(analytical_σW, sqrt(_var(Wtot_samples)), rtol = 0.1)
    end

    @testset "analytical ensemble averages vs sampling (CRWCM)" begin
        G = MaxEntropyGraphs.rhesus_macaques()
        nv = Graphs.nv(G)
        model = CRWCM(G)
        solve_model!(model)
        set_Ĝ!(model); set_σ!(model); set_Ŵ!(model); set_σʷ!(model)
        N = 2000
        S = rand(model, N; rng = MaxEntropyGraphs.Xoshiro(161))

        # (a) sampled mean reciprocal strength sequences == the constraints (exact in expectation);
        #     per-node tolerance from the weight variances: 5·SE of the row sums (loose upper bound,
        #     using the total-weight variance as a proxy for each channel)
        sampled_srec = zeros(Float64, nv)
        for g in S
            sampled_srec .+= MaxEntropyGraphs.reciprocated_outstrength(g)
        end
        sampled_srec ./= N
        se_row = sqrt.(vec(sum(model.σʷ .^ 2, dims = 2)) ./ N)
        @test all(abs.(sampled_srec .- model.s_rec_out) .<= 5 .* se_row)

        # (b) the sampler reproduces the analytical within-dyad WEIGHT covariance
        #     Cov(wᵢⱼ, wⱼᵢ) (the defining difference with the DCReM). Checked on the 3 largest-|Cʷ| dyads.
        Cw = MaxEntropyGraphs._covʷ(model)
        pairs = [(i, j) for i in 1:nv for j in i+1:nv]
        sort!(pairs, by = p -> -abs(Cw[p...]))
        for (i, j) in pairs[1:3]
            w_ij = [Float64(g.weights[j, i]) for g in S] # SimpleWeightedGraphs stores weights[dst, src]
            w_ji = [Float64(g.weights[i, j]) for g in S]
            emp_cov = _mean(w_ij .* w_ji) - _mean(w_ij) * _mean(w_ji)
            se = sqrt(_var(w_ij) * _var(w_ji) / N) # conservative SE for the covariance estimator
            @test abs(emp_cov - Cw[i, j]) <= 5 * se
            @test Cw[i, j] > 0 # reciprocated-heavy dyads have positively correlated weights
        end

        # (c) the covariance-aware weighted delta method is exact for linear metrics:
        #     σ[W_tot] reproduced by the sampler, and underestimated without the covariance term
        analytical_σW = MaxEntropyGraphs.σₓ(model, sum, layer = :weighted)
        Wtot_samples = [sum(g.weights) for g in S]
        @test isapprox(analytical_σW, sqrt(_var(Wtot_samples)), rtol = 0.15)
        @test sqrt(sum(model.σʷ .^ 2)) < analytical_σW # the covariance term is positive on this network

        # (d) the exact expected triadic fluxes match the ensemble means (well-populated motifs)
        expected_F = motif_fluxes(model)
        sampled_F = _mean([motif_fluxes(Matrix(transpose(g.weights))) for g in S])
        for k in [1, 6, 8, 13]
            @test isapprox(expected_F[k], sampled_F[k], rtol = 0.1)
        end
    end

    @testset "exact expected fluxes vs sampling (DCReM)" begin
        model = DCReM(MaxEntropyGraphs.rhesus_macaques())
        solve_model!(model)
        S = rand(model, 2000; rng = MaxEntropyGraphs.Xoshiro(161))
        expected_F = motif_fluxes(model)
        sampled_F = _mean([motif_fluxes(Matrix(transpose(g.weights))) for g in S])
        for k in [1, 6, 8, 13]
            @test isapprox(expected_F[k], sampled_F[k], rtol = 0.1)
        end
    end

    @testset "analytical ensemble averages vs sampling (UBCM)" begin
        G = Graphs.SimpleGraphs.smallgraph(:karate)
        nv = Graphs.nv(G)
        model = UBCM(G)
        solve_model!(model)
        set_Ĝ!(model)
        set_σ!(model)
        N = 4000
        S = rand(model, N; rng = MaxEntropyGraphs.Xoshiro(161))
        @test length(S) == N

        # (a) expected degree sequence == sampled mean degree (exact in expectation)
        expected_deg = Float64.(degree(model, method = :reduced))
        sampled_deg = zeros(Float64, nv)
        for g in S
            sampled_deg .+= Graphs.degree(g)
        end
        sampled_deg ./= N
        @test isapprox(expected_deg, sampled_deg, atol = 0.4)

        # (b) expected number of edges == sampled mean (exact in expectation)
        Ghat = MaxEntropyGraphs.Ĝ(model)
        expected_edges = sum(Ghat) / 2
        ne_samples = [Graphs.ne(g) for g in S]
        @test isapprox(expected_edges, _mean(ne_samples), rtol = 0.05)

        # (c) expected triangle count == sampled mean (analytical motif over the ensemble)
        expected_tri = triangles(model)
        sampled_tri = _mean([triangles(g) for g in S])
        @test isapprox(expected_tri, sampled_tri, rtol = 0.1)

        # (d) the sampler reproduces the model's analytical edge-count variance.
        #     For undirected entries the upper triangle is independent, so
        #     Var(#edges) = sum_{i<j} p_ij (1 - p_ij) exactly.
        analytical_var = sum(Ghat[i, j] * (1 - Ghat[i, j]) for i in 1:nv-1 for j in i+1:nv)
        @test isapprox(analytical_var, _var(ne_samples), rtol = 0.15)

        # (e) regression test for the undirected delta method: the entries (i,j) and (j,i) of the
        #     adjacency matrix are the SAME random variable, so σₓ must include the within-dyad
        #     cross-term Cov(a_ij, a_ji) = σ²[a_ij]. With X = half the full-matrix sum (= #edges),
        #     σₓ then reproduces both the exact edge-count variance of (d) and the sampler.
        analytical_σL = MaxEntropyGraphs.σₓ(model, A -> sum(A) / 2)
        @test isapprox(analytical_σL, sqrt(analytical_var), rtol = 1e-6)
        @test isapprox(analytical_σL, sqrt(_var(ne_samples)), rtol = 0.1)
    end

    @testset "analytical ensemble averages vs sampling (UECM)" begin
        # symmetrised rhesus network (the UECM requires integer weights)
        G = MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedGraph(MaxEntropyGraphs.rhesus_macaques())
        nv = Graphs.nv(G)
        model = UECM(G)
        solve_model!(model, method = :BFGS) # the fixed point recipe is unstable for the UECM
        set_Ĝ!(model); set_σ!(model); set_Ŵ!(model); set_σʷ!(model)
        N = 2000
        S = rand(model, N; rng = MaxEntropyGraphs.Xoshiro(161))
        @test length(S) == N

        # (a) sampled mean total weight == half the sum of the Ŵ-based strengths (exact in expectation)
        Wtot_samples = [sum(g.weights) / 2 for g in S] # symmetric weight matrix -> halve the full sum
        expected_Wtot = sum(vec(sum(model.Ŵ, dims = 2))) / 2
        @test isapprox(_mean(Wtot_samples), expected_Wtot, rtol = 0.05)

        # (b) the sampler reproduces the analytical weight variance Var(wᵢⱼ) = σʷᵢⱼ² of the
        #     Bernoulli-geometric mixture. Checked on the 3 largest-⟨w⟩ dyads with a 5·SE guard band
        #     (SE of a sample variance from the empirical fourth moment).
        pairs = [(i, j) for i in 1:nv for j in i+1:nv]
        sort!(pairs, by = p -> -model.Ŵ[p...])
        for (i, j) in pairs[1:3]
            w = [Float64(g.weights[i, j]) for g in S]
            emp_var = _var(w)
            m4 = _mean((w .- _mean(w)) .^ 4)
            se = sqrt((m4 - emp_var^2) / N)
            @test abs(emp_var - model.σʷ[i, j]^2) <= 5 * se
        end

        # (c) the weighted delta method (with the undirected within-dyad cross-term) is exact for
        #     linear metrics: σ[W_tot] reproduced by the sampler
        analytical_σW = MaxEntropyGraphs.σₓ(model, W -> sum(W) / 2, layer = :weighted)
        @test isapprox(analytical_σW, sqrt(_var(Wtot_samples)), rtol = 0.1)

        # (d) same for the binary layer: σ[#edges] reproduced by the sampler
        analytical_σL = MaxEntropyGraphs.σₓ(model, A -> sum(A) / 2)
        ne_samples = [sum(g.weights .> 0) / 2 for g in S] # binary adjacency = weights .> 0
        @test isapprox(analytical_σL, sqrt(_var(ne_samples)), rtol = 0.1)
    end

    @testset "analytical ensemble averages vs sampling (DECM)" begin
        # directed rhesus network, used unsymmetrised (the DECM requires integer weights)
        G = MaxEntropyGraphs.rhesus_macaques()
        nv = Graphs.nv(G)
        model = DECM(G)
        solve_model!(model, method = :BFGS) # the fixed point recipe is unstable for the DECM
        set_Ĝ!(model); set_σ!(model); set_Ŵ!(model); set_σʷ!(model)
        N = 2000
        S = rand(model, N; rng = MaxEntropyGraphs.Xoshiro(161))
        @test length(S) == N

        # (a) sampled mean total weight == the sum of Ŵ (exact in expectation; the pairs are
        #     ordered for a directed model, so no halving as in the UECM)
        Wtot_samples = [sum(g.weights) for g in S]
        expected_Wtot = sum(model.Ŵ)
        @test isapprox(_mean(Wtot_samples), expected_Wtot, rtol = 0.05)

        # (b) the sampler reproduces the analytical weight variance Var(wᵢⱼ) = σʷᵢⱼ² of the
        #     Bernoulli-geometric mixture. Checked on the 3 largest-⟨w⟩ ordered pairs with a 5·SE
        #     guard band (SE of a sample variance from the empirical fourth moment).
        pairs = [(i, j) for i in 1:nv for j in 1:nv if i ≠ j]
        sort!(pairs, by = p -> -model.Ŵ[p...])
        for (i, j) in pairs[1:3]
            w = [Float64(g.weights[j, i]) for g in S] # SimpleWeightedGraphs stores weights[dst, src]
            emp_var = _var(w)
            m4 = _mean((w .- _mean(w)) .^ 4)
            se = sqrt((m4 - emp_var^2) / N)
            @test abs(emp_var - model.σʷ[i, j]^2) <= 5 * se
        end

        # (c) the two directions of a dyad are independent under the DECM: the empirical
        #     Cov(wᵢⱼ, wⱼᵢ) is statistically compatible with zero on the heaviest dyads
        ud_pairs = [(i, j) for i in 1:nv for j in i+1:nv]
        sort!(ud_pairs, by = p -> -(model.Ŵ[p...] + model.Ŵ[p[2], p[1]]))
        for (i, j) in ud_pairs[1:5]
            w_ij = [Float64(g.weights[j, i]) for g in S] # SimpleWeightedGraphs stores weights[dst, src]
            w_ji = [Float64(g.weights[i, j]) for g in S]
            emp_cov = _mean(w_ij .* w_ji) - _mean(w_ij) * _mean(w_ji)
            se = sqrt(_var(w_ij) * _var(w_ji) / N)
            @test abs(emp_cov) <= 5 * se
        end

        # (d) the weighted delta method (no within-dyad cross-term for a directed model) is exact
        #     for linear metrics: σ[W_tot] reproduced by the sampler
        analytical_σW = MaxEntropyGraphs.σₓ(model, sum, layer = :weighted)
        @test isapprox(analytical_σW, sqrt(_var(Wtot_samples)), rtol = 0.1)

        # (e) same for the binary layer: σ[#links] reproduced by the sampler
        analytical_σL = MaxEntropyGraphs.σₓ(model, sum)
        ne_samples = [Graphs.ne(g) for g in S]
        @test isapprox(analytical_σL, sqrt(_var(ne_samples)), rtol = 0.1)
    end

    @testset "analytical ensemble averages vs sampling (CReM)" begin
        # symmetrised rhesus network; the CReM models CONTINUOUS weights conditional on a UBCM
        # binary layer (solve_model! performs the two-step solve: binary layer, then weighted layer)
        G = MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedGraph(MaxEntropyGraphs.rhesus_macaques())
        nv = Graphs.nv(G)
        model = CReM(G)
        solve_model!(model) # the CReM fixed-point recipe is stable (unlike the UECM's)
        set_Ĝ!(model); set_σ!(model); set_Ŵ!(model); set_σʷ!(model)
        N = 2000
        S = rand(model, N; rng = MaxEntropyGraphs.Xoshiro(161))
        # continuous weights (exponential conditional on the edge being present)
        @test all(w -> w > 0, MaxEntropyGraphs.SimpleWeightedGraphs.weight.(collect(Graphs.edges(S[1]))))

        # (a) sampled mean total weight == half the sum of the Ŵ-based strengths (exact in expectation)
        Wtot_samples = [sum(g.weights) / 2 for g in S]
        expected_Wtot = sum(vec(sum(model.Ŵ, dims = 2))) / 2
        @test isapprox(_mean(Wtot_samples), expected_Wtot, rtol = 0.05)

        # (b) the sampler reproduces the analytical weight variance Var(wᵢⱼ) = fᵢⱼ(2-fᵢⱼ)/(θᵢ+θⱼ)²
        #     of the Bernoulli-exponential mixture. Checked on the 3 largest-⟨w⟩ dyads (5·SE band).
        pairs = [(i, j) for i in 1:nv for j in i+1:nv]
        sort!(pairs, by = p -> -model.Ŵ[p...])
        for (i, j) in pairs[1:3]
            w = [Float64(g.weights[i, j]) for g in S]
            emp_var = _var(w)
            m4 = _mean((w .- _mean(w)) .^ 4)
            se = sqrt((m4 - emp_var^2) / N)
            @test abs(emp_var - model.σʷ[i, j]^2) <= 5 * se
        end

        # (c) the weighted delta method (with the undirected within-dyad cross-term) is exact for
        #     linear metrics: σ[W_tot] reproduced by the sampler
        analytical_σW = MaxEntropyGraphs.σₓ(model, W -> sum(W) / 2, layer = :weighted)
        @test isapprox(analytical_σW, sqrt(_var(Wtot_samples)), rtol = 0.1)

        # (d) same for the binary layer: σ[#edges] reproduced by the sampler
        analytical_σL = MaxEntropyGraphs.σₓ(model, A -> sum(A) / 2)
        ne_samples = [sum(g.weights .> 0) / 2 for g in S] # binary adjacency = weights .> 0
        @test isapprox(analytical_σL, sqrt(_var(ne_samples)), rtol = 0.1)
    end

    @testset "analytical ensemble averages vs sampling (BiCM)" begin
        Gb = MaxEntropyGraphs.corporateclub()
        model = BiCM(Gb)
        solve_model!(model)
        set_Ĝ!(model); set_σ!(model)
        N = 2000
        S = rand(model, N; rng = MaxEntropyGraphs.Xoshiro(161))
        # the sampled graphs keep the original vertex labels, so the model's layer memberships give
        # the (n⊥ × n⊤) biadjacency matrix of any sample with a consistent orientation
        biadjacency(g) = Graphs.adjacency_matrix(g)[model.⊥nodes, model.⊤nodes]

        # (a) the biadjacency entries are independent Bernoulli variables (no cross-term): the delta
        #     method reproduces the sampled edge-count standard deviation. The sum over the
        #     biadjacency matrix counts each edge ONCE (unlike an adjacency matrix).
        ne_samples = [Graphs.ne(g) for g in S]
        @test isapprox(MaxEntropyGraphs.σₓ(model, sum), sqrt(_var(ne_samples)), rtol = 0.1)

        # (b) Λ3 motifs (triple co-occurrences between top-layer nodes): the exact Poisson-binomial
        #     expectation and standard deviation are reproduced by the sampler
        v3_samples = [Vn_motifs(biadjacency(g), 3, layer = :top, skipchecks = true) for g in S]
        @test isapprox(_mean(v3_samples), Vn_motifs(model, 3, layer = :top), rtol = 0.05)
        @test isapprox(sqrt(_var(v3_samples)), Vn_sigma(model, 3, layer = :top), rtol = 0.15)

        # (c) the analytical z-score matches the Monte-Carlo z-score of the observed count
        observed_v3 = Vn_motifs(biadjacency(Gb), 3, layer = :top, skipchecks = true)
        z_sampled = (observed_v3 - _mean(v3_samples)) / sqrt(_var(v3_samples))
        @test isapprox(z_sampled, Vn_zscore(model, 3, layer = :top), atol = 0.25)
        @test Vn_zscore(model, 3, layer = :top) <= 0 # sign-definite under the BiCM (one-sided test)
    end

    @testset "projection significance filters (BiCM)" begin
        model = BiCM(_planted_bipartite())
        solve_model!(model)
        set_Ĝ!(model)
        total_strict = 0
        total_medium = 0
        total_loose = 0
        for layer in (:bottom, :top)
            for distribution in (:Poisson, :PoissonBinomial)
                strict = project(model, layer = layer, distribution = distribution, α = 1e-5)
                medium = project(model, layer = layer, distribution = distribution, α = 0.001)
                loose  = project(model, layer = layer, distribution = distribution, α = 0.5)
                @test strict isa Graphs.SimpleGraph
                @test loose isa Graphs.SimpleGraph
                @test Graphs.nv(strict) == Graphs.nv(loose)
                # a stricter significance level can only remove edges -> subset (FDR monotonicity)
                strict_edges = Set((Graphs.src(e), Graphs.dst(e)) for e in Graphs.edges(strict))
                medium_edges = Set((Graphs.src(e), Graphs.dst(e)) for e in Graphs.edges(medium))
                loose_edges  = Set((Graphs.src(e), Graphs.dst(e)) for e in Graphs.edges(loose))
                @test issubset(strict_edges, medium_edges)
                @test issubset(medium_edges, loose_edges)
                total_strict += length(strict_edges)
                total_medium += length(medium_edges)
                total_loose += length(loose_edges)
            end
        end
        # Both looser levels find exactly the three planted hub pairs of the ⊥ layer, with both distributions,
        # and nothing in the ⊤ layer. The strictest level rejects even those. (With a correction over the
        # co-occurring pairs only, the counts are 506, 6 and 6.)
        @test total_loose == 6
        @test total_medium == 6
        @test total_strict == 0
    end


    @testset "fixed point: block coordinate ascent (UECM/DECM)" begin
        SWG = MaxEntropyGraphs.SimpleWeightedGraphs
        rhesus_u = SWG.SimpleWeightedGraph(MaxEntropyGraphs.rhesus_macaques())

        # (a) REGRESSION GUARD on the documented negative: the Picard recipe that `:fixedpoint` used up
        #     to v0.7.0 leaves the model's domain (yᵢyⱼ < 1) on its very FIRST iteration from the default
        #     cold start. It is still exported, so guard that it is not quietly reinstated as the default.
        let m = UECM(rhesus_u)
            n = length(m.dᵣ)
            xb = zeros(n); yb = zeros(n); Gb = zeros(2n)
            θ₀ = MaxEntropyGraphs.initial_guess(m); θ₀[isinf.(θ₀)] .= 0.0
            start = maximum(exp(-θ₀[n+i])*exp(-θ₀[n+j]) for i in 1:n, j in 1:n if m.f[j]-(i==j) != 0)
            @test start < 1                      # the start itself is comfortably feasible
            θ₁ = copy(MaxEntropyGraphs.UECM_reduced_iter!(copy(θ₀), m.dᵣ, m.sᵣ, m.f, xb, yb, Gb, m.nz, n))
            y₁ = exp.(-θ₁[n+1:end])
            @test maximum(y₁[i]*y₁[j] for i in 1:n, j in 1:n if m.f[j]-(i==j) != 0) > 1
        end

        # (b) the replacement converges from that same cold start, and agrees with the gradient path
        let mf = UECM(rhesus_u), mb = UECM(rhesus_u)
            solve_model!(mf, method = :fixedpoint)
            solve_model!(mb, method = :BFGS)
            @test MaxEntropyGraphs.constraint_residual(mf) < 1e-7
            @test isapprox(mf.θᵣ, mb.θᵣ, atol = 1e-5)   # the UECM has no gauge freedom
            # the optimum sits very close to the domain wall, which is why overshooting is fatal
            n = length(mf.dᵣ); y = mf.yᵣ
            wall = maximum(y[i]*y[j] for i in 1:n, j in 1:n if mf.f[j]-(i==j) != 0)
            @test 0.9 < wall < 1
        end

        # (c) a spread of well-posed random weighted networks: every one converges. `wug` guarantees no
        #     isolated vertex; the filter drops the runaway cases, which are covered by (d).
        let rng = MaxEntropyGraphs.Xoshiro(2026), tested = 0
            wug = function (nv, p, wmax)
                A = zeros(Int, nv, nv)
                for i in 1:nv, j in i+1:nv
                    rand(rng) < p && (A[i,j] = A[j,i] = rand(rng, 1:wmax))
                end
                for i in 1:nv
                    if all(iszero, @view A[i,:]); j = mod1(i+1, nv); A[i,j] = A[j,i] = rand(rng, 1:wmax); end
                end
                SWG.SimpleWeightedGraph(A)
            end
            for _ in 1:40
                g = wug(rand(rng, 8:16), 0.25 + 0.3rand(rng), rand(rng, 2:6))
                m = UECM(g); N = sum(m.f)
                runaway = any(iszero, m.dᵣ) || any(==(N-1), m.dᵣ) ||
                          any(i -> m.sᵣ[i] == m.dᵣ[i], eachindex(m.dᵣ))
                runaway && continue
                tested += 1
                solve_model!(m, method = :fixedpoint)
                @test MaxEntropyGraphs.constraint_residual(m) < 1e-6
            end
            @test tested >= 10          # the filter must not have emptied the corpus
        end

        # (d) a runaway constraint (`s = k`, every incident link of weight 1) puts the optimum at an
        #     INFINITE parameter. The coordinate map may or may not reach `ftol` on such a network — what
        #     must never happen is a silent wrong answer. So: either it converges to a genuinely small
        #     residual, or it throws. This is the invariant that matters, and it does not pin behaviour
        #     that is legitimately data-dependent.
        let cases = ([2,4,3,1,2,2,1,1] => [5,15,8,2,4,5,2,1],
                     [1,2,2,3,3,1]     => [1,5,2,7,9,1],
                     [2,2,3,3,2,2]     => [2,6,3,11,2,5],
                     [1,3,3,2,2,1]     => [1,8,4,2,6,1])
            for (d, s) in cases
                m = UECM(d = collect(d), s = collect(s))
                @test any(i -> m.sᵣ[i] == m.dᵣ[i], eachindex(m.dᵣ))   # it really is a runaway
                converged = try
                    solve_model!(m, method = :fixedpoint, initial = :strengths_minor); true
                catch e
                    @test e isa MaxEntropyGraphs.ConvergenceError
                    false
                end
                if converged
                    @test MaxEntropyGraphs.constraint_residual(m) < 1e-6
                else
                    @test !m.status[:params_computed]
                end
            end
        end

        # (e) `L_UECM_reduced` must be finite on all of its own domain. The same-class term is weighted
        #     Fᵢ(Fᵢ-1)/2, which is zero for a SINGLETON class — and `0 * NaN = NaN` used to poison the
        #     whole sum whenever such a class had βᵢ ≤ 0, even with every real pair strictly feasible.
        let d = [1, 2, 2], s = [3, 5, 6], F = [1, 1, 1], n = 3, α = [0.5, 0.4, 0.3]
            inside  = [-0.20, 0.5, 0.5]        # every EXISTING pair has βᵢ + βⱼ > 0
            outside = [-0.51, 0.5, 0.5]        # β₁ + β₂ < 0 — genuinely out of the domain
            @test all(inside[i] + inside[j] > 0 for i in 1:n for j in 1:i-1)
            @test isfinite(MaxEntropyGraphs.L_UECM_reduced(vcat(α, inside), d, s, F, n))
            @test isnan(MaxEntropyGraphs.L_UECM_reduced(vcat(α, outside), d, s, F, n))
            # a class of multiplicity F ≥ 2 DOES have a same-class pair, so βᵢ < 0 is out of ITS domain
            @test isnan(MaxEntropyGraphs.L_UECM_reduced(vcat(α, inside), d, s, [2, 1, 1], n))
        end

        # (f) the `Fminbox` floor must apply only to classes with a same-class pair. This network's ML
        #     optimum has βᵢ < 0 on a singleton class; flooring the whole β block pinned `:BFGS` against
        #     a wall that is not part of the model and reported Success at a residual of 0.22.
        let mb = UECM(d = [2,1,3,2,2,2], s = [5,5,9,5,5,3])
            solve_model!(mb, method = :BFGS, initial = :strengths_minor)
            nθ = length(mb.dᵣ)
            @test minimum(mb.θᵣ[nθ+1:end]) < 0                      # reached, not pinned at the floor
            @test MaxEntropyGraphs.constraint_residual(mb) < 1e-6
            @test any(i -> mb.f[i] == 1, eachindex(mb.f))           # ... on a singleton class
        end
    end
    @testset "DBiCM: the two channels are exactly two BiCM" begin
        # The DBiCM's defining claim is that its Hamiltonian separates: no term couples the ⊥→⊤ and
        # ⊤→⊥ channels, so each is a BiCM on its own pair of sequences and the two are independent.
        # Everything here is a consequence of that, checked against references that are correct by
        # construction rather than against a tolerance.
        function _planted_dibipartite(seed=17, Nb=13, Nt=8, p⁺=0.32, p⁻=0.25)
            rng = MaxEntropyGraphs.Xoshiro(seed)
            g = MaxEntropyGraphs.Graphs.SimpleDiGraph(Nb + Nt)
            for i in 1:Nb, j in 1:Nt
                rand(rng) < p⁺ && MaxEntropyGraphs.Graphs.add_edge!(g, i, Nb + j)
                rand(rng) < p⁻ && MaxEntropyGraphs.Graphs.add_edge!(g, Nb + j, i)
            end
            for v in MaxEntropyGraphs.Graphs.vertices(g)
                if iszero(MaxEntropyGraphs.Graphs.degree(g, v))
                    v <= Nb ? MaxEntropyGraphs.Graphs.add_edge!(g, v, Nb + 1 + (v % Nt)) :
                              MaxEntropyGraphs.Graphs.add_edge!(g, 1 + (v % Nb), v)
                end
            end
            return g
        end
        G = _planted_dibipartite()
        model = DBiCM(G); MaxEntropyGraphs.solve_model!(model, method=:BFGS)

        @testset "each channel equals a standalone BiCM on its own sequences" begin
            # The BiCM performs its own class reduction, builds its own θ layout and runs its own
            # solve, so agreeing with it validates the DBiCM's four independent reductions and all
            # four class-index maps against a genuinely separate implementation.
            b⁺ = BiCM(nothing; d⊥ = model.d⊥_out, d⊤ = model.d⊤_in)
            b⁻ = BiCM(nothing; d⊥ = model.d⊥_in,  d⊤ = model.d⊤_out)
            MaxEntropyGraphs.solve_model!(b⁺, method=:BFGS); MaxEntropyGraphs.solve_model!(b⁻, method=:BFGS)
            @test maximum(abs.(MaxEntropyGraphs.Ĝ(model, channel=:to_top)    .- MaxEntropyGraphs.Ĝ(b⁺))) < 1e-6
            @test maximum(abs.(MaxEntropyGraphs.Ĝ(model, channel=:to_bottom) .- MaxEntropyGraphs.Ĝ(b⁻))) < 1e-6
            @test MaxEntropyGraphs.L_DBiCM_reduced(model) ≈ MaxEntropyGraphs.L_BiCM_reduced(b⁺) + MaxEntropyGraphs.L_BiCM_reduced(b⁻)
        end

        @testset "gauge structure: exactly two flat directions, no cross-channel curvature" begin
            θ = copy(model.θᵣ); live = findall(isfinite, θ)
            posmap = Dict(i => k for (k,i) in enumerate(live))
            # dead classes lie outside every `nz` range, so their value is never read
            f = t -> MaxEntropyGraphs.L_DBiCM_reduced(map(i -> haskey(posmap,i) ? t[posmap[i]] : zero(eltype(t)), eachindex(θ)), model)
            H = MaxEntropyGraphs.ForwardDiff.hessian(f, θ[live])
            ev = sort(abs.(LinearAlgebra.eigvals(LinearAlgebra.Symmetric(H))))
            # one gauge per channel: `L` depends on θ only through αᵢ + δ_α within each block
            @test ev[1] < 1e-8 && ev[2] < 1e-8
            @test ev[3] > 1e-4                       # and nothing else is flat
            # the block-diagonal structure is what licenses solving the two channels separately
            n⁺live = count(<=(model.status[:n⁺]), live)
            @test maximum(abs.(H[1:n⁺live, n⁺live+1:end])) < 1e-10
            # off the gauge the problem is as well conditioned as the BiCM's (measured 9-23 there),
            # which is why :Newton needs no gauge-fixing here either
            @test ev[end]/ev[3] < 1e3
        end

        @testset "fully reciprocal network" begin
            U  = MaxEntropyGraphs.corporateclub()
            Gr = MaxEntropyGraphs.Graphs.SimpleDiGraph(U)     # every edge present both ways
            mb = BiCM(U);   MaxEntropyGraphs.solve_model!(mb, method=:BFGS)
            md = @test_logs match_mode=:any DBiCM(Gr)
            MaxEntropyGraphs.solve_model!(md, method=:BFGS)
            Pb = MaxEntropyGraphs.Ĝ(mb)
            @test maximum(abs.(MaxEntropyGraphs.Ĝ(md, channel=:to_top)    .- Pb)) < 1e-6
            @test maximum(abs.(MaxEntropyGraphs.Ĝ(md, channel=:to_bottom) .- Pb)) < 1e-6
            # The DBiCM does not constrain reciprocity, so it cannot reproduce the observed r = 1 even
            # here: with p⁺ = p⁻ = p the ratio of expectations is Σp²/Σp < 1. Under-predicting
            # reciprocity is the model's defining property - it is the bipartite analogue of the DBCM,
            # not of the RBCM.
            @test MaxEntropyGraphs.reciprocity(Gr) ≈ 1.0
            @test MaxEntropyGraphs.reciprocity(md) ≈ sum(Pb .^ 2) / sum(Pb)
            @test MaxEntropyGraphs.reciprocity(md) < 1.0
        end

        @testset "purely one-directional network" begin
            # Every edge ⊥ → ⊤. This is an ordinary input, not an edge case, and the ⁻ channel's
            # optimum is θ ≡ Inf exactly - running the fixed point map on it would evaluate -log(0/0).
            U = MaxEntropyGraphs.corporateclub()
            G1 = MaxEntropyGraphs.Graphs.SimpleDiGraph(MaxEntropyGraphs.Graphs.nv(U))
            for e in MaxEntropyGraphs.Graphs.edges(U)
                MaxEntropyGraphs.Graphs.add_edge!(G1, MaxEntropyGraphs.Graphs.src(e), MaxEntropyGraphs.Graphs.dst(e))
            end
            m1 = DBiCM(G1); MaxEntropyGraphs.solve_model!(m1)
            @test m1.status[:E⁻] == 0
            @test m1.status[:params_computed]
            @test all(isinf, m1.θᵣ[m1.status[:n⁺]+1:end])
            @test all(iszero, MaxEntropyGraphs.Ĝ(m1, channel=:to_bottom))
            @test iszero(MaxEntropyGraphs.reciprocity(m1))
            mb = BiCM(U); MaxEntropyGraphs.solve_model!(mb, method=:BFGS)
            @test maximum(abs.(MaxEntropyGraphs.Ĝ(m1, channel=:to_top) .- MaxEntropyGraphs.Ĝ(mb))) < 1e-6
            # and no sample can contain a ⊤ → ⊥ edge
            S = rand(m1, 5; rng=MaxEntropyGraphs.Xoshiro(3))
            @test all(g -> all(e -> m1.is⊥[MaxEntropyGraphs.Graphs.src(e)], MaxEntropyGraphs.Graphs.edges(g)), S)
        end

        @testset "reverse-graph swap" begin
            # Reversing every edge must swap the two channels exactly. This is the cheapest check that
            # catches a transposed θ block layout, which would otherwise solve cleanly and be wrong.
            mR = DBiCM(MaxEntropyGraphs.Graphs.reverse(G)); MaxEntropyGraphs.solve_model!(mR, method=:BFGS)
            @test maximum(abs.(MaxEntropyGraphs.Ĝ(mR, channel=:to_top)    .- MaxEntropyGraphs.Ĝ(model, channel=:to_bottom))) < 1e-6
            @test maximum(abs.(MaxEntropyGraphs.Ĝ(mR, channel=:to_bottom) .- MaxEntropyGraphs.Ĝ(model, channel=:to_top))) < 1e-6
            @test MaxEntropyGraphs.reciprocity(mR) ≈ MaxEntropyGraphs.reciprocity(model)
        end

        @testset "analytical ensemble averages vs sampling" begin
            rng = MaxEntropyGraphs.Xoshiro(4242)
            S = rand(model, 2000; rng=rng)
            N⊥ = model.status[:N⊥]
            chan(g) = (A = Matrix(MaxEntropyGraphs.Graphs.adjacency_matrix(g));
                       (A[model.⊥nodes, model.⊤nodes], permutedims(A[model.⊤nodes, model.⊥nodes])))
            B⁺s = [chan(g)[1] for g in S]; B⁻s = [chan(g)[2] for g in S]
            mean⁺ = sum(B⁺s) ./ length(S); mean⁻ = sum(B⁻s) ./ length(S)
            @test maximum(abs.(mean⁺ .- MaxEntropyGraphs.Ĝ(model, channel=:to_top)))    < 0.06
            @test maximum(abs.(mean⁻ .- MaxEntropyGraphs.Ĝ(model, channel=:to_bottom))) < 0.06
            # reciprocity is a ratio OF expectations, so it is compared to the same ratio built from
            # the sampled means, not to a mean of ratios
            r_samp = 2*sum(mean⁺ .* mean⁻) / sum(mean⁺ .+ mean⁻)
            @test isapprox(MaxEntropyGraphs.reciprocity(model), r_samp, rtol=0.15)
            # the delta method, per channel and for the two at once
            MaxEntropyGraphs.set_Ĝ!(model); MaxEntropyGraphs.set_σ!(model)
            n⁺s = [sum(b) for b in B⁺s]; n⁻s = [sum(b) for b in B⁻s]
            @test isapprox(MaxEntropyGraphs.σₓ(model, sum, channel=:to_top),    _var(n⁺s)^0.5, rtol=0.15)
            @test isapprox(MaxEntropyGraphs.σₓ(model, sum, channel=:to_bottom), _var(n⁻s)^0.5, rtol=0.15)
            # the channels are independent, so the total's variance is the sum of theirs
            @test isapprox(MaxEntropyGraphs.σₓ(model, sum, channel=:both), _var(n⁺s .+ n⁻s)^0.5, rtol=0.15)
        end
    end

end
