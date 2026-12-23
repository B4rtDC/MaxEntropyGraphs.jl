using Test
using MaxEntropyGraphs
using Logging
using Random
using LinearAlgebra: triu
const Graphs = MaxEntropyGraphs.Graphs

# Regression tests for the optimiser solution interface and the ConvergenceError type.
# These guard against the two Optimization.jl-4 issues fixed during modernization:
#   * `OptimizationSolution` lost the `solve_time` field (now `sol.stats.time`), which the
#     `verbose=true` logging path interpolates;
#   * `ConvergenceError` must be constructible with a `nothing` retcode (the fixed-point path).
@testset "solver solution interface" begin
    G = MaxEntropyGraphs.Graphs.SimpleGraphs.smallgraph(:karate)
    for method in (:BFGS, :LBFGS, :Newton)
        m = UBCM(G)
        _, sol = solve_model!(m, method = method)
        @test sol.stats.time isa Real            # field the verbose @info relies on (Optimization 4)
        @test hasproperty(sol, :retcode)
        @test length(sol.u) == length(m.θᵣ)
        # The verbose path must not raise an error-level log record (it would if a solution field
        # were renamed again, since the failing @info interpolation is reported at :error level).
        @test_logs min_level = Logging.Error solve_model!(UBCM(G), method = method, verbose = true)
    end

    # ConvergenceError constructs and prints in both the typed and fixed-point (`nothing`) forms.
    e = MaxEntropyGraphs.ConvergenceError(:fixedpoint, nothing)
    @test e isa Exception
    @test occursin("did not converge", sprint(showerror, e))
end

# A seeded `rng` must make sampling fully reproducible. The batch `rand(m, n; rng)` pre-draws
# per-sample seeds, so it is reproducible AND independent of the thread schedule / thread count.
@testset "sampling reproducibility" begin
    # undirected (UBCM), directed (DBCM) and bipartite (BiCM) all support the `rng` keyword
    ubcm = UBCM(MaxEntropyGraphs.Graphs.SimpleGraphs.smallgraph(:karate)); solve_model!(ubcm)
    dbcm = DBCM(MaxEntropyGraphs.maspalomas()); solve_model!(dbcm)
    bicm = BiCM(MaxEntropyGraphs.corporateclub()); solve_model!(bicm)
    for m in (ubcm, dbcm, bicm)
        # single sample: same seed -> identical graph
        @test rand(m; rng = Xoshiro(1)) == rand(m; rng = Xoshiro(1))
        # batch sample: same seed -> identical, different seed -> different
        @test rand(m, 8; rng = Xoshiro(1)) == rand(m, 8; rng = Xoshiro(1))
        @test rand(m, 8; rng = Xoshiro(1)) != rand(m, 8; rng = Xoshiro(2))
    end
end

# Low-precision (Float16/Float32) solving is kept but flagged: solve_model! warns that it is
# experimental and may not converge. The warning fires regardless of whether the solve ultimately
# converges (which is exactly why it exists), so the call is wrapped to swallow a ConvergenceError.
@testset "low-precision solve warning" begin
    G = MaxEntropyGraphs.Graphs.SimpleGraphs.smallgraph(:karate)
    @test_logs (:warn,) match_mode = :any try
        solve_model!(UBCM(G, precision = Float32))
    catch
    end
end

# `maxiters` is now forwarded to the gradient-based optimisers (it used to be silently ignored),
# and `g_tol` exposes Optim's gradient tolerance so the solve can stop before over-converging.
@testset "maxiters and g_tol kwargs" begin
    G = MaxEntropyGraphs.Graphs.SimpleGraphs.smallgraph(:karate)
    # A tiny iteration cap now actually takes effect -> BFGS cannot converge -> ConvergenceError.
    @test_throws MaxEntropyGraphs.ConvergenceError solve_model!(UBCM(G), method = :BFGS, maxiters = 1)
    # A looser gradient tolerance still yields a valid solution that respects the degree constraints.
    m = UBCM(G)
    solve_model!(m, method = :BFGS, analytical_gradient = true, g_tol = 1e-5)
    @test isapprox(vec(sum(MaxEntropyGraphs.Ĝ(m), dims = 2)), m.d, rtol = 1e-3)
end

# The weighted CReM/DCReM/CRWCM layers are solved in log-parameter space (`_logspace_fixedpoint`),
# which turns `ftol` into a *relative* strength tolerance. Solving in θ directly bounded
# |G_i - θ_i| = (θ_i/s_i)|⟨s_i⟩ - s_i| instead, whose conversion factor s_i/θ_i grows as the square of
# the weight scale: a solve reporting success at ftol=1e-8 could miss a strength by O(1) absolute units
# once the weights were rescaled (DCReM on rhesus: 5.3e-5 at c=1, but 0.45 at c=100 and 61.75 at c=1000).
@testset "log-space fixed point: ftol is a scale-invariant relative tolerance" begin
    A₀ = collect(MaxEntropyGraphs.SimpleWeightedGraphs.weights(MaxEntropyGraphs.rhesus_macaques()))
    build(M, c) = M === :CReM ?
                      CReM(MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedGraph((A₀ .* c .+ (A₀ .* c)') ./ 2)) :
                  M === :DCReM ?
                      DCReM(MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedDiGraph(A₀ .* c)) :
                      CRWCM(MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedDiGraph(A₀ .* c))
    for M in (:CReM, :DCReM, :CRWCM)
        rel = map((1.0, 100.0, 1000.0)) do c
            m = build(M, c)
            solve_model!(m)                                     # default ftol
            MaxEntropyGraphs.constraint_residual(m, relative = true)
        end
        # the relative residual respects the default ftol whatever the weight scale ...
        @test all(<(MaxEntropyGraphs._DEFAULT_FTOL), rel)
        # ... and is scale-invariant (the log-space problem is invariant under s -> c*s, up to the
        # rounding introduced by forming the rescaled weights). Before the fix these drifted by ~c².
        @test rel[2] ≈ rel[1] rtol = 1e-4
        @test rel[3] ≈ rel[1] rtol = 1e-4
        # the absolute residual is in strength units, so it may only grow *linearly* with the scale
        m₁ = build(M, 1.0);    solve_model!(m₁)
        m₃ = build(M, 1000.0); solve_model!(m₃)
        @test MaxEntropyGraphs.constraint_residual(m₃) < 1e4 * MaxEntropyGraphs.constraint_residual(m₁)
    end
end

# `ftol` must still bite on the log-space path (a loose tolerance yields a worse relative residual).
@testset "log-space fixed point: ftol still controls the solve" begin
    G = MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedGraph(MaxEntropyGraphs.rhesus_macaques())
    m_loose = CReM(G); solve_model!(m_loose, ftol = 1e-2)
    m_tight = CReM(G); solve_model!(m_tight, ftol = 1e-12)
    @test MaxEntropyGraphs.constraint_residual(m_tight, relative = true) <
          MaxEntropyGraphs.constraint_residual(m_loose, relative = true)
    @test MaxEntropyGraphs.constraint_residual(m_tight, relative = true) < 1e-10
end

# Dead channels: a node without outgoing (incoming) links has no strength in that direction and its rate does not enter
# the likelihood. DCReM and CRWCM leave these rates out of the solve and set them to their optimum, +Inf.
@testset "log-space fixed point: dead channels" begin
    # CRWCM: rhesus has 9 dead channels out of 4n = 64; the live solve must be unaffected by them
    m = CRWCM(MaxEntropyGraphs.rhesus_macaques())
    @test count(iszero, vcat(m.s_out, m.s_in, m.s_rec_out, m.s_rec_in)) > 0
    solve_model!(m)
    dead = findall(iszero, vcat(m.s_out, m.s_in, m.s_rec_out, m.s_rec_in))
    @test all(isinf, m.θ[dead])                       # pinned at their analytical optimum
    @test all(isfinite, m.θ[setdiff(eachindex(m.θ), dead)])
    @test MaxEntropyGraphs.constraint_residual(m, relative = true) < MaxEntropyGraphs._DEFAULT_FTOL

    # DCReM with a sink (node 4), a source (node 5) and a sink-source pair that cannot be linked in one direction
    W = [0 2 0 3 0; 0 0 1.5 0.5 0; 1 0 0 0 0; 0 0 0 0 0; 2 0 1 0 0]
    models = map(((:fixedpoint, false), (:BFGS, false), (:BFGS, true), (:LBFGS, true))) do (method, analytical)
        local md
        for store in (false, true)
            # a new model for each value, because a stored matrix is used by all later computations
            md = @test_logs DCReM(MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedDiGraph(W))
            solve_model!(md, method = method, analytical_gradient = analytical, store_adjacency = store)
            @test findall(isinf, md.θ) == [4, 5 + 5]                    # out-rate of the sink, in-rate of the source
            @test MaxEntropyGraphs.constraint_residual(md, relative = true) < 1e-6
            @test MaxEntropyGraphs.outstrength(md) ≈ vec(sum(W, dims = 2)) rtol = 1e-6
            @test MaxEntropyGraphs.instrength(md) ≈ vec(sum(W, dims = 1)) rtol = 1e-6
            @test all(isfinite, MaxEntropyGraphs.Ŵ(md)) && all(isfinite, MaxEntropyGraphs.σʷ(md))
            @test all(isfinite, (MaxEntropyGraphs.L_DCReM(md), AIC(md), AICc(md, identifiable = true), BIC(md)))
        end
        md
    end
    # the likelihood is finite and does not depend on the method, and equals the direct sum over the live pairs
    md = first(models); f = MaxEntropyGraphs.Ĝ(md); w = MaxEntropyGraphs.Ŵ(md)
    direct = sum(f[i,j] * log(f[i,j] / w[i,j]) for i in 1:5, j in 1:5 if w[i,j] > 0) - sum(f[i,j] for i in 1:5, j in 1:5 if w[i,j] > 0)
    @test MaxEntropyGraphs.L_DCReM(md) ≈ direct rtol = 1e-7
    @test all(mk -> MaxEntropyGraphs.L_DCReM(mk) ≈ direct, models)
    @test all(g -> Graphs.outdegree(g, 4) == 0 && Graphs.indegree(g, 5) == 0, rand(md, 20, rng = Xoshiro(1)))
end

# The model only needs positive SUMS θ_i + θ_j. A node whose strength is large compared to that of its neighbours has a
# negative rate, which the iteration on log(θ) cannot reach. `solve_model!` then continues with exact block updates.
@testset "negative rates in the CReM family" begin
    SWG = MaxEntropyGraphs.SimpleWeightedGraphs
    residual(m) = MaxEntropyGraphs.constraint_residual(m, relative = true)
    quietly(f) = with_logger(f, NullLogger())

    @testset "known solution, CReM" begin
        # all link probabilities are 1/2 and ⟨w⟩ = (10, 10, 1), so that θ₁ + θ₂ = θ₁ + θ₃ = 1/20 and θ₂ + θ₃ = 1/2
        for store in (false, true), initial in (:strengths, :strengths_minor, :random)
            m = CReM(d = [1, 1, 1], s = [20.0, 11.0, 11.0])
            _, sol = solve_model!(m, store_adjacency = store, initial = initial)
            @test m.θ ≈ [-0.2, 0.25, 0.25] rtol = 1e-6
            @test sol.converged && sol.residual <= 1e-8 && sol.zero == m.θ && sol.iterations >= 1
            @test MaxEntropyGraphs.Ŵ(m) ≈ [0 10 10; 10 0 1; 10 1 0] rtol = 1e-7
        end
    end

    @testset "known solution, DCReM and CRWCM" begin
        # Rates of node 1 are negative in both directions. That is allowed because the pair (1, 1) does not exist, but no
        # shift between the out- and in-rates makes all of them positive.
        n = 7; a = [-0.3; 0.5 .+ (1:n-1) ./ 10]; b = [-0.4; 0.6 .+ (n-1:-1:1) ./ 10]
        rates = [i == j ? 1.0 : a[i] + b[j] for i in 1:n, j in 1:n]
        @assert all(>(0), rates) && minimum(a) + minimum(b) < 0
        d_out = [3, 2, 4, 1, 2, 3, 2]; d_in = [2, 3, 1, 4, 3, 2, 2]
        binary = DBCM(d_out = d_out, d_in = d_in); solve_model!(binary, ftol = 1e-12)
        w = MaxEntropyGraphs.Ĝ(binary) ./ rates
        for store in (false, true)
            m = DCReM(d_out = d_out, d_in = d_in, s_out = vec(sum(w, dims = 2)), s_in = vec(sum(w, dims = 1)))
            _, sol = solve_model!(m, store_adjacency = store)
            @test sol isa NamedTuple && sol.converged
            @test MaxEntropyGraphs.Ŵ(m) ≈ w rtol = 1e-6         # the rates themselves are only determined up to a shift
        end

        k_out = [2, 1, 1, 0, 1, 1, 1]; k_in = [1, 1, 1, 2, 1, 1, 0]; k_rec = [2, 1, 1, 1, 1, 1, 1]
        binary = RBCM(d_out = k_out, d_in = k_in, d_rec = k_rec); solve_model!(binary, ftol = 1e-12)
        one_way = [i == j ? 0.0 : MaxEntropyGraphs.p⭢(binary, i, j) for i in 1:n, j in 1:n] ./ rates
        mutual  = [i == j ? 0.0 : MaxEntropyGraphs.p⭤(binary, i, j) for i in 1:n, j in 1:n] ./ rates
        m = CRWCM(d_out = k_out, d_in = k_in, d_rec = k_rec, s_out = vec(sum(one_way, dims = 2)), s_in = vec(sum(one_way, dims = 1)),
                  s_rec_out = vec(sum(mutual, dims = 2)), s_rec_in = vec(sum(mutual, dims = 1)))
        _, sol = solve_model!(m)
        @test sol isa NamedTuple && sol.converged
        @test MaxEntropyGraphs.Ŵ(m) ≈ one_way .+ mutual rtol = 1e-6
        @test findall(isinf, m.θ) == [4, n + 7]                 # no one-way out-links at node 4, no in-links at node 7
    end

    @testset "random networks with heterogeneous weights" begin
        function network(seed, n, σ, directed)
            rng = Xoshiro(seed); a = exp.(σ .* randn(rng, n)); b = directed ? exp.(σ .* randn(rng, n)) : a
            W = [i != j && (abs(i - j) == 1 || rand(rng) < 0.3) ? a[i] * b[j] * randexp(rng) : 0.0 for i in 1:n, j in 1:n]
            directed || (W = triu(W) .+ transpose(triu(W)))
            return W
        end
        build = (CReM = W -> CReM(SWG.SimpleWeightedGraph(W)), DCReM = W -> DCReM(SWG.SimpleWeightedDiGraph(W)),
                 CRWCM = W -> CRWCM(SWG.SimpleWeightedDiGraph(W)))
        for name in keys(build), n in (12, 30)
            ascents = 0
            for seed in 1:8, σ in (1.0, 3.0)
                W = network(seed, n, σ, name != :CReM)
                m = quietly(() -> build[name](W)); _, sol = quietly(() -> solve_model!(m))
                @test residual(m) <= 1.01e-8
                if sol isa NamedTuple
                    ascents += 1
                    @test sol.residual ≈ residual(m) atol = 1e-12
                    @test sol.iterations <= 100
                end
                # the solution follows a change of units, over the whole range of weights
                scaled = quietly(() -> build[name](1e12 .* W)); quietly(() -> solve_model!(scaled))
                @test residual(scaled) <= 1.01e-8
                @test MaxEntropyGraphs.Ŵ(scaled) ≈ 1e12 .* MaxEntropyGraphs.Ŵ(m) rtol = 1e-5
                if σ == 1.0     # an independent method finds the same optimum
                    other = quietly(() -> build[name](W))
                    quietly(() -> solve_model!(other, method = :BFGS, analytical_gradient = true, g_tol = 1e-9))
                    residual(other) < 1e-7 && @test MaxEntropyGraphs.Ŵ(other) ≈ MaxEntropyGraphs.Ŵ(m) rtol = 1e-4
                end
            end
            @test ascents >= (name == :CReM ? 5 : 1)    # the corpus does contain networks with negative rates
        end
    end

    @testset "a hub and one weak link" begin
        # the hub is linked to all nodes, so that most link probabilities are zero or one up to rounding
        for n in (6, 15)
            W = zeros(n, n); W[1, 2:n] = W[2:n, 1] = 1 ./ (1:n-1); W[2, 3] = W[3, 2] = 1e-3
            m = CReM(SWG.SimpleWeightedGraph(W)); solve_model!(m)
            @test residual(m) <= 1.01e-8
            @test MaxEntropyGraphs.Ŵ(m) ≈ W rtol = 1e-5     # the constraints leave no freedom
            @test minimum(m.θ) < -400
        end
        # the sweeps alone do not converge for a weaker link
        for weak in (1e-4, 1e-5, 1e-6, 1e-8)
            W = [0 1 2; 1 0 weak; 2 weak 0]
            m = CReM(SWG.SimpleWeightedGraph(W)); _, sol = solve_model!(m)
            @test residual(m) <= 1.01e-8 && sol.iterations <= 150
        end
    end

    @testset "a hub with most of the weight" begin
        # link probabilities are moderate, but the sweeps alone need thousands of iterations
        function hub(rng, n, factor, directed)
            W = [i != j && (abs(i - j) == 1 || i == 1 && rand(rng) < 0.5 || rand(rng) < 0.3) ? randexp(rng) : 0.0 for i in 1:n, j in 1:n]
            directed || (W = triu(W) .+ transpose(triu(W)))
            W[1, :] .*= factor; W[:, 1] .*= factor
            return W
        end
        for (n, factor) in ((60, 1e4), (150, 1e3)), seed in 1:3
            m = CReM(SWG.SimpleWeightedGraph(hub(Xoshiro(seed), n, factor, false)))
            _, sol = quietly(() -> solve_model!(m))
            @test residual(m) <= 1.01e-8 && sol.iterations <= 150
            W = hub(Xoshiro(seed), n, factor, true)
            for build in (DCReM, CRWCM)
                m = quietly(() -> build(SWG.SimpleWeightedDiGraph(W))); _, sol = quietly(() -> solve_model!(m, method_conditional = :BFGS, analytical_gradient_conditional = true))
                @test residual(m) <= 1.01e-8 && sol.iterations <= 150
                @test MaxEntropyGraphs.outstrength(m) ≈ vec(sum(W, dims = 2)) rtol = 1e-6
            end
        end
        # weights over eight orders of magnitude; some links have a probability of zero or one up to rounding
        for seed in 1:10
            rng = Xoshiro(seed); W = [i != j && (mod(j - i, 8) == 1 || rand(rng) < 0.7) ? 10.0^(8 * rand(rng) - 4) : 0.0 for i in 1:8, j in 1:8]
            m = CReM(SWG.SimpleWeightedGraph(max.(W, transpose(W))))
            if (quietly(() -> try solve_model!(m); true catch; false end))
                @test residual(m) <= 1.01e-8
            else
                @test !m.status[:params_computed]
            end
        end
    end

    @testset "input without a solution" begin
        zero_strength = @test_logs (:warn,) match_mode = :any CReM(d = [2, 2, 2, 2], s = [3.0, 5.0, 4.0, 0.0])
        @test_throws "node(s) 4 have links but zero strength" solve_model!(zero_strength)
        @test_throws ArgumentError solve_model!(zero_strength, method = :BFGS)
        zero_out = quietly(() -> DCReM(d_out = [1, 1, 1], d_in = [1, 1, 1], s_out = [0.0, 1.0, 1.0], s_in = [1.0, 0.5, 0.5]))
        @test_throws ArgumentError solve_model!(zero_out)
        zero_in = quietly(() -> DCReM(d_out = [1, 1, 1], d_in = [1, 1, 1], s_out = [1.0, 0.5, 0.5], s_in = [0.0, 1.0, 1.0]))
        @test_throws ArgumentError solve_model!(zero_in)
        # a strength without links
        no_link = quietly(() -> DCReM(d_out = [1, 1, 1], d_in = [0, 2, 1], s_out = [1.0, 1.0, 1.0], s_in = [1.0, 1.0, 1.0]))
        @test_throws ArgumentError solve_model!(no_link)
        @test_throws ArgumentError solve_model!(quietly(() -> CReM(d = [2, 2, 2, 0], s = [3.0, 4.0, 3.0, 1.0])))
        # one of the two blocks of the CRWCM has no solution
        possible = [10.0, 8, 7, 5, 6, 6], [10.0, 7, 8, 5, 6, 6]; impossible = [9.0, 1, 1, 1, 1, 1], [9.0, 1, 1, 1, 1, 1]
        for (one_way, mutual) in ((impossible, possible), (possible, impossible))
            m = CRWCM(d_out = ones(Int, 6), d_in = ones(Int, 6), d_rec = ones(Int, 6), s_out = one_way[1], s_in = one_way[2], s_rec_out = mutual[1], s_rec_in = mutual[2])
            @test_throws MaxEntropyGraphs.ConvergenceError quietly(() -> solve_model!(m))
            @test !m.status[:params_computed]
        end
        # strengths that no network can have
        for (m, reason) in ((CReM(d = [2, 2, 2, 2], s = [30.0, 5.0, 4.0, 1.0]), r"node 1 has a larger strength than all other nodes"),
                            (DCReM(d_out = [1, 1, 1], d_in = [1, 1, 1], s_out = [1.0, 2.0, 3.0], s_in = [1.0, 2.0, 4.0]), r"out-strengths sum to 6"),
                            (DCReM(d_out = [1, 1, 1], d_in = [1, 1, 1], s_out = [4.0, 1.0, 1.0], s_in = [4.0, 1.0, 1.0]), r"node 1 together exceed"))
            @test_logs (:warn, reason) match_mode = :any (@test_throws MaxEntropyGraphs.ConvergenceError solve_model!(m))
            @test !m.status[:params_computed]
        end
        # too few iterations: the message states what was reached
        m = CReM(d = [1, 1, 1], s = [20.0, 11.0, 11.0])
        @test_logs (:warn, r"stopped after 2 sweeps") match_mode = :any (@test_throws MaxEntropyGraphs.ConvergenceError solve_model!(m, maxiters = 2, method_conditional = :BFGS))
    end

    @testset "the residual does not depend on the pair (i,i), which does not exist" begin
        # the two rates of node 1 add up to zero in the solution
        m = DCReM(d_out = ones(Int, 4), d_in = ones(Int, 4), s_out = [1, 2/3, 2/3, 2/3], s_in = [1, 2/3, 2/3, 2/3])
        solve_model!(m, ftol = 1e-12)
        @test abs(m.θ[1] + m.θ[5]) < 1e-9
        @test constraint_residual(m, relative = true) < 1e-11
        @test all(isfinite, MaxEntropyGraphs.∇L_DCReM!(zeros(8), [0.0, 1, 1, 1, 0, 1, 1, 1], m.s_out, m.s_in, Matrix(Ĝ(m))))
        # node 3 has a link to everyone: its fitness is about 1e211, so its square is infinite
        d, s = [3, 4, 5, 3, 1, 2], [4, 13, 19, 9, 5, 10]
        for kwargs in ((;), (; method = :BFGS, analytical_gradient = true))
            m = CReM(d = d, s = s)
            solve_model!(m; kwargs...)
            @test constraint_residual(m, relative = true) < 1e-6
            @test strength(m) ≈ s rtol = 1e-6
        end
    end

    @testset "explanations" begin
        # the binary layer fails, here because it gets a single iteration
        W = [0 1 2 3; 4 0 5 6; 7 8 0 9; 1 2 3 0]
        m = DCReM(MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedDiGraph(W))
        @test_logs (:warn, r"binary layer \(DBCM\) could not be solved.*method_conditional = :BFGS") match_mode = :any (@test_throws MaxEntropyGraphs.ConvergenceError solve_model!(m, method = :BFGS, maxiters = 1))
        # an isolated node, in the binary layer and in the weighted layer
        isolated = CReM(d = [1, 1, 1, 0], s = [2, 2, 2, 0])
        @test_logs (:warn, r"Node\(s\) 4 have no links") match_mode = :any (@test_throws Exception solve_model!(isolated))
        @test_logs (:warn, r"Node\(s\) 4 have no links") match_mode = :any (@test_throws MaxEntropyGraphs.ConvergenceError solve_model!(isolated, method_conditional = :BFGS))
        # the rounding of single precision is not a contradiction between the strengths
        @test isnothing(MaxEntropyGraphs._unreachable_strengths(Float32[13.108303, 13.108303], Float32[13.108301, 13.108301], 1f-8))
        @test isnothing(MaxEntropyGraphs._unreachable_strengths(Float32[2.6000001, 1.3, 1.3], 1f-8))
        @test !isnothing(MaxEntropyGraphs._unreachable_strengths([13.108303, 13.108303], [13.108301, 13.108301], 1e-8))
        # `sol.zero` contains the rates, also those of the directions without links
        W = [0 2 0 30 0; 0 0 1.5 0.5 0; 1 0 0 0 0; 0 0 0 0 0; 2 0 1 0 0]
        m = DCReM(MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedDiGraph(W))
        _, sol = solve_model!(m)
        @test sol isa NamedTuple && sol.zero == m.θ && isinf(sol.zero[4])
    end

    @testset "Newton step" begin
        # maximise L(x) = Σ_{i<j} log(x_i + x_j) - Σ s_i x_i, as in the CReM with all probabilities equal to one
        s = [3.0, 4.0, 5.0, 6.0]
        L(x) = sum(x[i] + x[j] > 0 ? log(x[i] + x[j]) : NaN for i in 1:4 for j in i+1:4) - sum(s .* x)
        gradient(x) = [sum(1 / (x[i] + x[j]) for j in 1:4 if j != i) - s[i] for i in 1:4]
        hessian(x) = [i == j ? sum(1 / (x[i] + x[k])^2 for k in 1:4 if k != i) : 1 / (x[i] + x[j])^2 for i in 1:4, j in 1:4]
        state(x) = (L(x), 1e-14, maximum(abs, gradient(x) ./ s))
        x = fill(5.0, 4)            # far away: a full step leaves the domain
        for _ in 1:60
            before = L(x)
            @test MaxEntropyGraphs._newton_step!(x, hessian(x), gradient(x), state, 1e-8)
            @test L(x) >= before - 1e-14
            maximum(abs, gradient(x)) < 1e-12 && break
        end
        @test maximum(abs, gradient(x)) < 1e-12
        # no step from a point outside the domain, which is left unchanged
        x = [-1.0, 0.5, 0.5, 0.5]
        @test !MaxEntropyGraphs._newton_step!(x, hessian(x), gradient(x), state, 1e-8) && x == [-1.0, 0.5, 0.5, 0.5]
    end

    @testset "extended precision" begin
        m = CReM(d = [1, 1, 1], s = [20.0, 11.0, 11.0], precision = BigFloat); solve_model!(m, ftol = 1e-20)
        @test eltype(m.θ) == BigFloat
        @test m.θ ≈ [-1/big(5), 1/big(4), 1/big(4)] rtol = 1e-7
    end

    @testset "exact update of one rate" begin
        root(w, b, s, t₀ = 1.0) = MaxEntropyGraphs._rate_root(w, b, s, t₀, similar(b))
        rng = Xoshiro(4)
        for _ in 1:200
            k = rand(rng, 1:8); b = randn(rng, k) .* 10.0 .^ rand(rng, -3:3, k); w = rand(rng, k); s = 10.0^(16 * rand(rng) - 8)
            t = root(w, b, s, 100 * randn(rng))
            distance = big(t) + minimum(b)
            @test distance > 0
            value = sum(big.(w) ./ (big(t) .+ big.(b)))
            # relative accuracy up to the rounding of `t` itself
            @test abs(value / s - 1) <= 1e-13 + 4 * eps() * (abs(t) + maximum(abs, b)) / Float64(distance)
        end
        @test root([0.5, 0.0], [1.0, -50.0], 2.0) ≈ -0.75       # an entry with probability zero does not limit the domain
        @test root([0.0, 0.0], [1.0, 2.0], 1.0) == Inf
        @test root([1e-34], [3.0], 1.0) + 3.0 > 0               # the distance is too small to be stored: still inside the domain
    end
end

@testset "fixed point of the binary models: cycles and infinite parameters" begin
    M = MaxEntropyGraphs
    circulant(N, oneway, mutual) = (D = Graphs.SimpleDiGraph(N); for i in 1:N; for s in oneway; Graphs.add_edge!(D, i, mod1(i + s, N)); end;
                                    for s in mutual; Graphs.add_edge!(D, i, mod1(i + s, N)); Graphs.add_edge!(D, mod1(i + s, N), i); end; end; D)

    @testset "all nodes with the same three degrees (RBCM)" begin
        # the full step jumps between two points for ever: an eigenvalue of -1. The solver continues with other settings
        for (N, oneway, mutual) in ((10, (1,), (2,)), (20, (1, 2, 3), (4, 5)), (100, (1,), (2,))), initial in (:degrees, :uniform, :random, :chung_lu)
            m = RBCM(circulant(N, oneway, mutual)); solve_model!(m; initial)
            @test constraint_residual(m, relative = true) < 1e-6
            # the probabilities are the same for all pairs
            @test only(unique(round.(filter(>(0), Ĝ(m)), digits = 6))) ≈ (length(oneway) + 2 * length(mutual)) / (N - 1) atol = 1e-6
        end
    end

    @testset "very dense networks and networks with a hub (UBCM)" begin
        solved = 0
        for seed in 1:20
            G = Graphs.erdos_renyi(100, 0.95; seed)
            isnothing(M._tight_degrees(Graphs.degree(G))) || continue
            m = UBCM(G); solve_model!(m); solved += 1
            @test constraint_residual(m, relative = true) < 1e-6
        end
        @test solved > 5
        for n in 5:20, G in (Graphs.wheel_graph(n), Graphs.star_graph(n))
            m = UBCM(G); solve_model!(m)
            @test constraint_residual(m, relative = true) < 1e-6
        end
    end

    @testset "half a step never decreases the likelihood" begin
        rng = Xoshiro(3)
        for rep in 1:20
            D = Graphs.SimpleDiGraph(12); for i in 1:12, j in 1:12; i != j && rand(rng) < 0.4 && Graphs.add_edge!(D, i, j); end
            G = Graphs.SimpleGraph(D)
            B = rand(rng, 6, 8) .< 0.5; bip = Graphs.SimpleGraph([zeros(Bool, 6, 6) B; B' zeros(Bool, 8, 8)])
            u, d, r = UBCM(G), DBCM(D), RBCM(D)
            buffers(m, k) = [zeros(length(m.θᵣ)) for _ in 1:k]
            maps = Any[(θ -> M.UBCM_reduced_iter!(θ, u.dᵣ, u.f, buffers(u, 2)...), θ -> M.L_UBCM_reduced(θ, u.dᵣ, u.f), length(u.θᵣ)),
                       (θ -> M.DBCM_reduced_iter!(θ, d.dᵣ_out, d.dᵣ_in, d.f, d.dᵣ_out_nz, d.dᵣ_in_nz, buffers(d, 3)..., d.status[:d_unique]),
                        θ -> M.L_DBCM_reduced(θ, d.dᵣ_out, d.dᵣ_in, d.f, d.dᵣ_out_nz, d.dᵣ_in_nz), length(d.θᵣ)),
                       (θ -> M.RBCM_reduced_iter!(θ, r.dᵣ_out, r.dᵣ_in, r.dᵣ_rec, r.f, r.dᵣ_out_nz, r.dᵣ_in_nz, r.dᵣ_rec_nz, buffers(r, 4)..., r.status[:d_unique]),
                        θ -> M.L_RBCM_reduced(θ, r.dᵣ_out, r.dᵣ_in, r.dᵣ_rec, r.f, r.dᵣ_out_nz, r.dᵣ_in_nz, r.dᵣ_rec_nz), length(r.θᵣ))]
            if all(0 .< sum(B, dims = 1) .< 6) && all(0 .< sum(B, dims = 2) .< 8)
                b = BiCM(bip)
                push!(maps, (θ -> M.BiCM_reduced_iter!(θ, b.d⊥ᵣ, b.d⊤ᵣ, b.f⊥, b.f⊤, b.d⊥ᵣ_nz, b.d⊤ᵣ_nz, buffers(b, 3)..., b.status[:d⊥_unique]),
                             θ -> M.L_BiCM_reduced(θ, b.d⊥ᵣ, b.d⊤ᵣ, b.f⊥, b.f⊤, b.d⊥ᵣ_nz, b.d⊤ᵣ_nz, b.status[:d⊥_unique]), length(b.θᵣ)))
            end
            for (recipe, L, n) in maps
                θ = 3 .* randn(rng, n); value = L(θ); rises = true
                for _ in 1:30
                    G = copy(recipe(copy(θ)))
                    live = isfinite.(G)
                    θ[live] .= (θ[live] .+ G[live]) ./ 2
                    next = L(θ); rises &= next >= value - 1e-10 * abs(value); value = next
                end
                @test rises
            end
        end
    end

    @testset "groups of nodes with certain links" begin
        # every degree sequence of a network of five nodes; the reference takes the inequality for all pairs of groups
        function on_boundary(d)
            d = sort(d, rev = true); n = length(d)
            return any(a + b > 0 && sum(d[1:a]) - sum(d[n-b+1:n]) == a * (n - 1 - b) for a in 0:n for b in 0:n-a)
        end
        pairs = [(i, j) for i in 1:5 for j in i+1:5]
        sequences = Set(sort([count(p -> i in p, pairs[findall(isodd, code .>> (0:9))]) for i in 1:5]) for code in 1:2^10-1)
        @test length(sequences) == 30
        @test all(isnothing(M._tight_degrees(d)) == !on_boundary(d) for d in sequences if all(>(0), d))
        @test M._tight_degrees([5, 3, 3, 3, 3, 3]) == 1         # the hub of a wheel
        @test M._tight_degrees([3, 3, 1, 1, 1, 1]) == 2         # two linked hubs, each with its own leaves
        @test isnothing(M._tight_degrees(fill(3, 8)))
        # the same for two layers of three and four nodes
        function on_boundary(k, d)
            k = sort(k, rev = true); d = sort(d, rev = true); n, m = length(k), length(d)
            return any((a, b) ∉ ((0, 0), (n, m)) && sum(k[1:a]) - sum(d[m-b+1:m]) == a * (m - b) for a in 0:n for b in 0:m)
        end
        layers = Set((vec(sum(B, dims = 2)), vec(sum(B, dims = 1))) for B in (reshape(isodd.(code .>> (0:11)), 3, 4) for code in 1:2^12-1))
        @test all(isnothing(M._tight_degrees(k, d)) == !on_boundary(k, d) for (k, d) in layers if all(>(0), k) && all(>(0), d))
    end

    @testset "warning and error without a finite solution" begin
        # few iterations: with more of them the acceleration can by chance reach a good approximation
        function fails(m, pattern)
            @test_logs (:warn, pattern) match_mode = :any (@test_throws M.ConvergenceError solve_model!(m, maxiters = 5))
            @test !m.status[:params_computed]
            solve_model!(m, method = :BFGS)
            @test constraint_residual(m, relative = true) < 1e-4
        end
        fails(UBCM(Graphs.wheel_graph(6)), r"did not converge for this UBCM.*linked to all other nodes: node 1\n.*BFGS"s)
        two_hubs = Graphs.SimpleGraph(6); foreach(e -> Graphs.add_edge!(two_hubs, e...), ((1, 2), (1, 3), (1, 4), (2, 5), (2, 6)))
        fails(UBCM(two_hubs), r"the 2 nodes with the largest degrees \(3 or more\) are all linked with each other"s)
        hub = circulant(8, (1,), ()); foreach(i -> Graphs.add_edge!(hub, 1, i), 2:8)
        fails(DBCM(hub), r"a link to all nodes with incoming links: node 1"s)
        hub = circulant(9, (1, 2), (3,)); foreach(i -> Graphs.has_edge(hub, i, 1) || Graphs.add_edge!(hub, 1, i), 2:9)
        fails(RBCM(hub), r"a link with all other nodes that have links: node 1"s)
        # the BiCM refuses a node that is linked to the whole other layer, but not a group of nodes
        nested = Graphs.SimpleGraph(8); foreach(e -> Graphs.add_edge!(nested, e...), ((1, 5), (1, 6), (1, 7), (2, 5), (2, 6), (2, 8), (3, 5), (4, 6)))
        fails(BiCM(nested), r"the 2 nodes with the largest degrees in the ⊥ layer are linked to all nodes of the ⊤ layer with at least 2 links"s)
        # too few iterations for a network that has a solution
        fails(UBCM(Graphs.smallgraph(:karate)), r"A finite solution exists, but more iterations are necessary")
    end
end

@testset "gradient-based methods compare the solution with the constraints" begin
    M = MaxEntropyGraphs
    # a nested network: all links are certain. With automatic derivatives the optimiser reports success for a wrong solution
    nested = Graphs.SimpleGraph(40); for i in 1:40, j in i+1:40; i + j > 40 && Graphs.add_edge!(nested, i, j); end
    m = UBCM(nested); before = copy(m.θᵣ)
    @test_logs (:warn, r"probability of some links cannot be computed") match_mode = :any (@test_throws M.ConvergenceError solve_model!(m, method = :BFGS))
    @test !m.status[:params_computed] && isequal(m.θᵣ, before)
    @test_logs (:warn, r"linked to all other nodes: node 40.*larger `ftol`"s) match_mode = :any (@test_throws M.ConvergenceError solve_model!(m))
    solve_model!(m, ftol = 1e-3)
    @test constraint_residual(m, relative = true) < 1e-3

    # nodes without links: a clear message for the default method
    G = Graphs.SimpleGraph(5); foreach(e -> Graphs.add_edge!(G, e...), ((1, 2), (2, 3), (3, 4), (4, 1), (1, 3)))
    @test_logs (:warn, r"nodes without links: node 5") match_mode = :any (@test_throws M.ConvergenceError solve_model!(UBCM(G)))

    # very small weights: the default method is correct, the others must not accept a wrong solution
    W = [0 3 0 1 2; 1 0 4 0 1; 2 0 0 5 0; 0 1 1 0 7; 1 0 2 1 0] .* 1e-9
    sums = (; d_out = vec(sum(W .> 0, dims = 2)), d_in = vec(sum(W .> 0, dims = 1)), s_out = vec(sum(W, dims = 2)), s_in = vec(sum(W, dims = 1)))
    S = W + W'; both = (; d = vec(sum(S .> 0, dims = 2)), s = vec(sum(S, dims = 2)))
    for make in (() -> CReM(; both...), () -> DCReM(; sums...)), method in (:fixedpoint, :BFGS, :Newton)
        m = make(); r = NaN
        accepted, logs = Test.collect_test_logs() do
            try solve_model!(m; method); r = constraint_residual(m, relative = true); true catch e; e isa M.ConvergenceError || rethrow(); false end
        end |> reverse
        warned = any(l -> occursin("does not reproduce the constraints well", l.message), logs)
        method == :fixedpoint && @test accepted && r < 1e-6
        @test !accepted || r <= 1e-3 || (warned && r <= 0.1)
    end

    # with a tolerance from the user only a result that is not finite is an error
    @test M._rejected(NaN, false) && M._rejected(Inf, false) && !M._rejected(0.5, false) && M._rejected(0.5, true) && !M._rejected(0.05, true)
end

@testset "UECM and DECM with very large weights" begin
    M = MaxEntropyGraphs; SWG = M.SimpleWeightedGraphs
    function weights(rng, n, scale, directed)
        W = zeros(Int, n, n)
        for i in 1:n, j in (directed ? (1:n) : (i+1:n))
            (i != j && (rand(rng) < 0.3 || j == mod1(i + 1, n) || (i, j) == (1, n))) || continue
            W[i, j] = round(Int, scale * exp(randn(rng))); directed || (W[j, i] = W[i, j])
        end
        return W
    end
    for (Model, Net, directed) in ((UECM, SWG.SimpleWeightedGraph, false), (DECM, SWG.SimpleWeightedDiGraph, true)), scale in (10^3, 10^7, 10^9), seed in 1:2
        m = Model(Net(weights(Xoshiro(seed), 12, scale, directed)))
        solve_model!(m, method = :BFGS, analytical_gradient = true)
        @test constraint_residual(m, relative = true) < 1e-4
    end
    # with automatic derivatives and with Newton's method
    for kwargs in ((; method = :BFGS), (; method = :Newton, analytical_gradient = true)), (Model, Net, directed) in ((UECM, SWG.SimpleWeightedGraph, false), (DECM, SWG.SimpleWeightedDiGraph, true))
        m = Model(Net(weights(Xoshiro(1), 8, 10^7, directed))); solve_model!(m; kwargs...)
        @test constraint_residual(m, relative = true) < 1e-4
    end

    @testset "all weights equal to 1: parameters go to infinity, but the solution is good" begin
        # a class with one node has no pair with itself, and the terms of that pair can be NaN: they must not count
        star = zeros(Int, 6, 6); star[1, 2:6] .= star[2:6, 1] .= 1
        random = [(B = rand(Xoshiro(seed), 10, 10) .< 0.4; Int.((B .| B') .& (1:10 .!= (1:10)'))) for seed in 1:12]
        for W in [[star]; filter(W -> all(>(0), sum(W, dims = 1)), random)]
            # analytical gradient: with automatic derivatives, Optim 1 reports a failure for one of these networks
            m = UECM(SWG.SimpleWeightedGraph(W)); solve_model!(m, analytical_gradient = true)
            @test constraint_residual(m, relative = true) < 0.01
            @test vec(sum(M.Ĝ(m), dims = 2)) ≈ vec(sum(W, dims = 2)) rtol = 0.01
            @test vec(sum(M.Ŵ(m), dims = 2)) ≈ vec(sum(W, dims = 2)) rtol = 0.01
        end
    end

    # nodes with the same constraints: their parameters have a lower bound, which must not exclude the solution
    for scale in (10^9, 10^11)
        W = zeros(Int, 12, 12); for i in 1:12, s in 1:2; j = mod1(i + s, 12); W[i, j] = W[j, i] = scale; end
        m = UECM(SWG.SimpleWeightedGraph(W)); solve_model!(m)
        @test constraint_residual(m, relative = true) < 1e-3
    end

    @testset "parameters for which a link probability overflows are rejected" begin
        # exp(-(θᵢ + θⱼ)) = Inf for the links between the two nodes of degree 2: the probability is 1, but it was computed as NaN
        Graphs = M.Graphs; paw = Graphs.SimpleGraph(4); foreach(e -> Graphs.add_edge!(paw, e...), ((1, 2), (2, 3), (3, 4), (2, 4)))
        success = M.Optimization.SciMLBase.ReturnCode.Success
        m = UBCM(paw); before = copy(m.θᵣ); good = [28.6, -9.5, -47.6]; bad = [442.9, -283.9, -607.7]
        store(θ; strict = true) = M._store_checked!(() -> (m.θᵣ .= θ), m, m.θᵣ, (u = θ, retcode = success, stats = (; time = 0.0)), :BFGS, strict, false)
        for strict in (true, false)
            @test_logs (:warn, r"probability of some links cannot be computed") (@test_throws M.ConvergenceError store(bad; strict))
            @test isequal(m.θᵣ, before) && !m.status[:params_computed]     # `before` is uninitialised memory and can contain NaN
        end
        @test_logs (:warn, r"does not reproduce the constraints: .* rejected") (@test_throws M.ConvergenceError store(zeros(3)))
        store(good); M.set_xᵣ!(m)
        @test all(isfinite, M.Ĝ(m)) && constraint_residual(m, relative = true) < 1e-3
        # only pairs that exist count: a class of one node has no pair with itself
        @test !M._overflows([-400.0, 0.0], [-400.0, 0.0], [1, 3]) && M._overflows([-400.0, 0.0], [-400.0, 0.0], [2, 3])
        @test M._overflows([-400.0, 0.0], [-400.0, 0.0], nothing) && M._overflows([-800.0, 900.0], [900.0, 900.0], nothing)
        @test !M._overflows([Inf, 1.0], [Inf, 2.0], nothing) && M._overflows(Float32[-50, 0], Float32[-50, 0], nothing)
        # all binary models: the answer agrees with the matrices of the model
        directed = Graphs.SimpleDiGraph(6); foreach(e -> Graphs.add_edge!(directed, e...), ((1, 2), (2, 1), (2, 3), (3, 4), (4, 3), (4, 5), (5, 6), (6, 2), (1, 4)))
        bipartite = Graphs.SimpleGraph(7); foreach(e -> Graphs.add_edge!(bipartite, e...), ((1, 4), (1, 5), (2, 5), (2, 6), (3, 6), (3, 7), (1, 7)))
        sending = Graphs.SimpleDiGraph(7); foreach(e -> Graphs.add_edge!(sending, e...), ((1, 4), (5, 1), (2, 5), (6, 2), (3, 6), (7, 3), (1, 7), (4, 2)))
        for model in (UBCM(paw), DBCM(directed), RBCM(directed), BiCM(bipartite), DBiCM(sending)), scale in (1, 20, 300, 340)
            spread = range(-1.2, 1.2, length = length(model.θᵣ)); model.θᵣ .= scale .* spread; model.status[:params_computed] = true
            M.set_xᵣ!(model); hasproperty(model, :yᵣ) && M.set_yᵣ!(model); hasproperty(model, :zᵣ) && M.set_zᵣ!(model)
            matrices = model isa DBiCM ? (M.Ĝ(model, channel = :to_top), M.Ĝ(model, channel = :to_bottom)) : (M.Ĝ(model),)
            @test M._links_overflow(model) == any(A -> any(!isfinite, A), matrices)
        end
    end

    @testset "checks on the result of the optimiser" begin
        m = UECM(SWG.SimpleWeightedGraph(weights(Xoshiro(1), 8, 50, false)))
        solve_model!(m); θ = copy(m.θᵣ); n = length(θ) ÷ 2; dead = Int[]
        success, limit, failure = M.Optimization.SciMLBase.ReturnCode.Success, M.Optimization.SciMLBase.ReturnCode.MaxIters, M.Optimization.SciMLBase.ReturnCode.Failure
        result(u, retcode = success) = (; u, retcode, stats = (; time = 0.0))
        unit = 0.02; scaled = vcat(θ[1:n], θ[n+1:end] ./ unit)
        solve(attempt; strict = true) = M._solve_enhanced!(m, attempt, copy(θ), copy(θ), unit, dead, :BFGS, strict, false)
        wrong = θ .+ 1.0; slightly = copy(θ); slightly[1] += 0.02
        # a wrong first result, reported as a success: replaced by the second one
        for first_result in (result(wrong), result(fill(NaN, 2n)), result(θ, failure))
            solve((u, unit) -> unit == 1 ? first_result : result(scaled))
            @test m.θᵣ ≈ θ && m.xᵣ ≈ exp.(-θ[1:n]) && m.yᵣ ≈ exp.(-θ[n+1:end])
        end
        # both wrong: an error, and the parameters of the model do not change
        for u in (wrong, fill(NaN, 2n))
            @test_logs (:warn, r"does not reproduce the constraints: .* rejected") (@test_throws M.ConvergenceError solve((_, _) -> result(u)))
            @test m.θᵣ ≈ θ && m.status[:params_computed]
        end
        # a small error remains: a warning
        @test_logs (:warn, r"does not reproduce the constraints well") solve((_, unit) -> unit == 1 ? result(slightly) : result(wrong))
        @test m.θᵣ ≈ slightly
        # with tolerances from the user there is only a second attempt if the first result is far off, and no error
        attempts = Ref(0)
        @test_logs (:warn, r"does not reproduce the constraints well") solve((_, _) -> (attempts[] += 1; result(slightly)), strict = false)
        @test attempts[] == 1 && m.θᵣ ≈ slightly
        for first_result in (result(wrong), result(fill(NaN, 2n)))
            solve((_, unit) -> unit == 1 ? first_result : result(scaled), strict = false)
            @test m.θᵣ ≈ θ
        end
        @test_logs (:warn, r"does not reproduce the constraints well") solve((_, unit) -> result(unit == 1 ? wrong : vcat(wrong[1:n], wrong[n+1:end] ./ unit)), strict = false)
        @test m.θᵣ ≈ wrong
        # both attempts can run out of iterations, and the second one can succeed
        attempts[] = 0
        @test_throws M.ConvergenceError solve((_, _) -> (attempts[] += 1; result(θ, limit)))
        @test attempts[] == 2
        solve((_, unit) -> unit == 1 ? result(θ, limit) : result(scaled))
        @test m.θᵣ ≈ θ
    end
end
