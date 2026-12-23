using Test
using MaxEntropyGraphs

# Regression tests for the errors found in the review of the mathematics for v0.9.0. The background of every
# item is in `validation/math_audit.md`. Reference values are computed independently of the package: by
# enumeration, by a naive loop or by a closed form.

module MathAudit # keeps the helpers away from those of the other test files
using MaxEntropyGraphs
const M  = MaxEntropyGraphs
const Gr = M.Graphs
const SW = M.SimpleWeightedGraphs

# the 13 motifs by their definition: a loop over ordered triples of DISTINCT nodes
state(A, i, j) = (A[i,j] != 0, A[j,i] != 0)
const OUT, IN, BOTH, NONE = (true, false), (false, true), (true, true), (false, false)
const MOTIFS = ((IN,OUT,NONE), (IN,IN,NONE), (IN,BOTH,NONE), (IN,NONE,OUT), (IN,OUT,OUT), (IN,BOTH,OUT), (OUT,BOTH,NONE),
                (BOTH,BOTH,NONE), (OUT,OUT,OUT), (BOTH,OUT,OUT), (BOTH,IN,OUT), (BOTH,BOTH,OUT), (BOTH,BOTH,BOTH))
naive_motifs(A) = [count(t -> allunique(t) && (state(A, t[1], t[2]), state(A, t[2], t[3]), state(A, t[3], t[1])) == s,
                         vec(collect(Iterators.product(axes(A,1), axes(A,1), axes(A,1))))) for s in MOTIFS]

function random_digraph(rng, n, p; loops=())
    g = Gr.SimpleDiGraph(n)
    for i in 1:n, j in 1:n
        i != j && rand(rng) < p && Gr.add_edge!(g, i, j)
    end
    foreach(v -> Gr.add_edge!(g, v, v), loops)
    return g
end
dense(g) = Matrix{Float64}(Gr.adjacency_matrix(g))

# a bipartite graph in which every pair is linked with the same probability: it contains no signal
function random_bipartite(rng, n1, n2, p)
    g = Gr.SimpleGraph(n1 + n2)
    for i in 1:n1, j in n1+1:n1+n2
        rand(rng) < p && Gr.add_edge!(g, i, j)
    end
    for v in 1:n1;       Gr.degree(g, v) == 0 && Gr.add_edge!(g, v, n1 + rand(rng, 1:n2)); end
    for v in n1+1:n1+n2; Gr.degree(g, v) == 0 && Gr.add_edge!(g, rand(rng, 1:n1), v); end
    return g
end

# directed bipartite noise: every directed pair between the layers is linked with the same probability
function random_directed_bipartite(rng, n1, n2, p)
    g = Gr.SimpleDiGraph(n1 + n2)
    for i in 1:n1, j in n1+1:n1+n2
        rand(rng) < p && Gr.add_edge!(g, i, j)
        rand(rng) < p && Gr.add_edge!(g, j, i)
    end
    for v in 1:n1+n2; isempty(Gr.all_neighbors(g, v)) && Gr.add_edge!(g, v, v ≤ n1 ? n1 + rand(rng, 1:n2) : rand(rng, 1:n1)); end
    return g
end

# log-likelihoods from the probabilities of the individual entries, over the pairs selected by `keep`
loglik_binary(A, P, keep) = sum(A[i,j] == 1 ? log(P[i,j]) : log1p(-P[i,j]) for i in axes(A,1), j in axes(A,2) if keep(i,j))
# integer weights: P(0) = 1 - p and P(w) = p·y^(w-1)·(1-y), where ⟨w⟩ = p/(1-y)
function loglik_integer(W, P, E, keep)
    L = 0.0
    for i in axes(W,1), j in axes(W,2)
        keep(i,j) || continue
        w, p = W[i,j], P[i,j]; y = p > 0 ? 1 - p / E[i,j] : 0.0
        L += w == 0 ? log1p(-p) : log(p) + log1p(-y) + (w > 1 ? (w - 1) * log(y) : 0.0)
    end
    return L
end
end # module

@testset "math audit (v0.9.0)" begin
    M, Gr, SW = MathAudit.M, MathAudit.Gr, MathAudit.SW
    MT = M.MultipleTesting

    @testset "softplus: derivative at 0" begin
        for x in (0.0, 0.3, -0.3, 40.0, -40.0, 800.0, -800.0)
            exact = 1 / (1 + exp(-x))
            @test M.ForwardDiff.derivative(M.softplus, x) ≈ exact
            @test M.ReverseDiff.gradient(v -> M.softplus(v[1]), [x])[1] ≈ exact
            @test M.Zygote.gradient(M.softplus, x)[1] ≈ exact
        end
        @test M.softplus(0.0) == log(2)
        @test M.softplus(800.0) == 800.0 && M.softplus(-800.0) == 0.0
        @test M.softplus(1.0f0) isa Float32
        # the form in which it enters the likelihood, at the starting point of two leaves: θ = -log(1) = -0.0
        pair(v) = M.softplus(-v[1] - v[2])
        for g in (M.ForwardDiff.gradient(pair, [-0.0, -0.0]), M.ReverseDiff.gradient(pair, [-0.0, -0.0]), M.Zygote.gradient(pair, [-0.0, -0.0])[1])
            @test g ≈ [-0.5, -0.5]
        end
        # a tree that could not be solved with :AutoForwardDiff because of it
        tree = Gr.SimpleGraph(12)
        for (i,j) in ((1,2), (1,9), (2,3), (2,5), (2,6), (2,8), (2,11), (2,12), (3,4), (3,10), (5,7)); Gr.add_edge!(tree, i, j); end
        for ad in (:AutoZygote, :AutoForwardDiff, :AutoReverseDiff)
            m = UBCM(tree); solve_model!(m, method=:BFGS, AD_method=ad)
            @test constraint_residual(m) < 1e-6
        end
    end

    @testset "self-loops: constructors" begin
        rng = M.Xoshiro(1)
        looped, clean = MathAudit.random_digraph(rng, 9, 0.3, loops=(2, 5)), nothing
        clean = copy(looped); foreach(v -> Gr.rem_edge!(clean, v, v), (2, 5))
        wl = SW.SimpleWeightedDiGraph(MathAudit.dense(looped) .* 3.0); wc = SW.SimpleWeightedDiGraph(MathAudit.dense(clean) .* 3.0)
        ul = SW.SimpleWeightedGraph(max.(MathAudit.dense(looped), MathAudit.dense(looped)')); uc = copy(ul); foreach(v -> Gr.rem_edge!(uc, v, v), (2, 5))
        cases = ((UBCM, Gr.SimpleGraph(looped), Gr.SimpleGraph(clean), (:d,)), (DBCM, looped, clean, (:d_out, :d_in)),
                 (RBCM, looped, clean, (:d_out, :d_in, :d_rec)), (UECM, ul, uc, (:d, :s)), (CReM, ul, uc, (:d, :s)),
                 (DECM, wl, wc, (:d_out, :d_in, :s_out, :s_in)), (DCReM, wl, wc, (:d_out, :d_in, :s_out, :s_in)),
                 (CRWCM, wl, wc, (:d_out, :d_in, :d_rec, :s_out, :s_in, :s_rec_out, :s_rec_in)))
        for (model, gl, gc, fields) in cases
            a = @test_logs (:warn, r"2 self-loop\(s\)") match_mode=:any model(gl)
            b = model(gc)
            @test all(f -> getfield(a, f) == getfield(b, f), fields)
            @test Gr.num_self_loops(a.G) == 0
            @test Gr.num_self_loops(gl) == 2            # the input is not modified
            @test typeof(a) == typeof(b)
        end
        # explicit sequences are used as given, and the warning says so
        d = Gr.outdegree(looped)
        m = @test_logs (:warn, r"used as given") match_mode=:any DBCM(looped, d_out=d, d_in=Gr.indegree(looped))
        @test m.d_out == d
        # a node with a self-loop cannot belong to one side of a bipartite graph
        b = Gr.SimpleGraph(4); for (i,j) in ((1,3), (2,4), (1,1)); Gr.add_edge!(b, i, j); end
        @test_throws ArgumentError BiCM(b)
        # an ordinary graph gives no warning
        @test_logs min_level=Base.CoreLogging.Warn DBCM(clean, d_out=ones(Int, 9), d_in=ones(Int, 9))
    end

    @testset "self-loops: metrics" begin
        for seed in 1:3
            looped = MathAudit.random_digraph(M.Xoshiro(seed), 8, 0.45, loops=(1, 4, 8))
            A = MathAudit.dense(looped); reference = MathAudit.naive_motifs(A)
            @test motifs(A) == reference
            @test [f(A) for f in (M1,M2,M3,M4,M5,M6,M7,M8,M9,M10,M11,M12,M13)] == reference
            @test [f(looped) for f in (M1,M2,M3,M4,M5,M6,M7,M8,M9,M10,M11,M12,M13)] == reference
            W = A .* reshape(1.0:64.0, 8, 8); W0 = copy(W); foreach(i -> W0[i,i] = 0, 1:8)
            @test motif_fluxes(W) == motif_fluxes(W0)
            @test MaxEntropyGraphs.reciprocity(looped) ≈ MaxEntropyGraphs.reciprocity(A)
            # the gradient has to ignore the diagonal as well, with every backend
            offdiag = [i != j for i in 1:8, j in 1:8]; P = 0.1 .+ 0.8 .* A
            for g in (M.ForwardDiff.gradient(M13, P), M.ReverseDiff.gradient(M13, P), M.Zygote.gradient(M13, P)[1])
                @test all(iszero, g[.!offdiag])
                P0 = P .* offdiag
                @test g[offdiag] ≈ M.ForwardDiff.gradient(M13, P0)[offdiag]
            end
        end
        only_loops = Gr.SimpleDiGraph(3); Gr.add_edge!(only_loops, 1, 1)
        @test_throws ArgumentError MaxEntropyGraphs.reciprocity(only_loops)
        # the undirected counts: one link and one self-loop contain neither a triangle nor a wedge
        pair = Gr.SimpleGraph([1 1; 1 0])
        @test triangles(pair) == triangles([1 1; 1 0]) == 0
        @test wedges(pair) == wedges([1 1; 1 0]) == 0
        web = Gr.SimpleGraph(Gr.SimpleDiGraph(littlerock())); clean = UBCM(web).G
        @test triangles(web) == triangles(Gr.adjacency_matrix(web)) == triangles(clean)
        @test wedges(web) == wedges(Gr.adjacency_matrix(web)) == wedges(clean)
        # removing the diagonal may change the type of the matrix, but not the inferred result
        X = rand(M.Xoshiro(1), 5, 5)
        @test (@inferred M13(X)) ≈ (@inferred M13(transpose(collect(transpose(X))))) ≈ (@inferred M13(view(X, 1:5, 1:5)))
        # the published example: one self-loop (19 → 19) made M13 look highly significant
        food = Gr.SimpleDiGraph(chesapeakebay())
        @test Gr.num_self_loops(food) == 1
        @test M13(food) == 0
    end

    @testset "motif multiplicity" begin
        # number of ordered triples per occurrence, from every digraph on three nodes
        factor = zeros(Int, 13)
        for bits in 0:63
            g = Gr.SimpleDiGraph(3)
            for (b, (i,j)) in enumerate(((1,2), (2,1), (1,3), (3,1), (2,3), (3,2))); (bits >> (b-1)) & 1 == 1 && Gr.add_edge!(g, i, j); end
            c = motifs(MathAudit.dense(g)); k = findfirst(!iszero, c)
            @test count(!iszero, c) ≤ 1
            isnothing(k) || (factor[k] = c[k])
        end
        @test factor == [2, 1, 1, 2, 1, 2, 1, 2, 3, 1, 2, 1, 6]
    end

    @testset "directed input of the undirected models" begin
        g = Gr.SimpleDiGraph(4); for (i,j) in ((1,2), (2,1), (2,3), (4,2)); Gr.add_edge!(g, i, j); end
        @test (@test_logs (:warn, r"directed") match_mode=:any UBCM(g)).d == [1, 3, 1, 1] # and not [2, 4, 1, 1]
        w = SW.SimpleWeightedDiGraph(MathAudit.dense(g))
        for model in (UECM, CReM)
            @test_throws ArgumentError model(w)
            @test_throws ArgumentError model(w, d=[1, 3, 1, 1])
            m = @test_logs (:warn, r"directed") match_mode=:any model(w, d=[1, 3, 1, 1], s=[2, 4, 1, 1])
            @test m.s == [2, 4, 1, 1]
        end
    end

    @testset "constraints that no network satisfies" begin
        @test_logs (:warn, r"outdegrees sum to 4 and the indegrees to 3") match_mode=:any DBCM(d_out=[2, 1, 1], d_in=[1, 1, 1])
        @test_logs (:warn, r"outdegrees sum to 4 and the indegrees to 3") match_mode=:any DECM(d_out=[2, 1, 1], d_in=[1, 1, 1], s_out=[2, 1, 1], s_in=[2, 1, 1])
        @test_logs (:warn, r"outstrengths sum to 5 and the instrengths to 4") match_mode=:any DECM(d_out=[1, 1, 1], d_in=[1, 1, 1], s_out=[3, 1, 1], s_in=[2, 1, 1])
        for f in (UBCM, DBCM, RBCM, UECM, DECM, CReM, DCReM, CRWCM)
            @test_throws ArgumentError f(nothing)
        end
        @test_throws DimensionMismatch DBCM(Gr.SimpleDiGraph(4), d_out=[1, 1, 1], d_in=[1, 1, 1])
    end

    @testset "ANND_in averages over the in-neighbours" begin
        g = MathAudit.random_digraph(M.Xoshiro(3), 12, 0.25); A = MathAudit.dense(g)
        k = vec(sum(A, dims=1))
        reference = [iszero(k[i]) ? 0.0 : sum(k[j] for j in 1:12 if A[j,i] == 1) / k[i] for i in 1:12]
        @test ANND_in(A) ≈ reference
        @test ANND_in(g) ≈ reference
        @test [ANND_in(A, i) for i in 1:12] ≈ reference
        @test ANND_in(Gr.adjacency_matrix(g)) ≈ reference
        @test ANND_in(A) ≈ ANND_out(collect(transpose(A)))
        @test ANND_in(Gr.SimpleDiGraph(chesapeakebay()))[5] ≈ 2.0
    end

    @testset "wedges: the model value is the exact expectation" begin
        # enumerate all 1024 graphs on 5 nodes with unequal link probabilities
        pairs = [(i,j) for i in 1:5 for j in i+1:5]; p = [0.05 + 0.09 * k for k in eachindex(pairs)]
        P = zeros(5, 5); for (k, (i,j)) in enumerate(pairs); P[i,j] = P[j,i] = p[k]; end
        mean = 0.0
        for bits in 0:2^10-1
            on = [(bits >> (k-1)) & 1 == 1 for k in 1:10]
            deg = zeros(Int, 5); for (k, (i,j)) in enumerate(pairs); on[k] && (deg[i] += 1; deg[j] += 1); end
            mean += prod(ifelse.(on, p, 1 .- p)) * sum(d * (d - 1) for d in deg) / 2
        end
        @test wedges(P) ≈ mean
        m = UBCM(Gr.smallgraph(:karate)); solve_model!(m); set_Ĝ!(m)
        @test wedges(m) ≈ 578.3336 atol=1e-3                                      # the observed value is 528
        @test wedges(m) ≈ wedges(m.G) + sum(m.Ĝ .* (1 .- m.Ĝ)) / 2 rtol=1e-6      # ⟨k²⟩ = ⟨k⟩² + Var(k)
    end

    @testset "projection: the correction covers all pairs" begin
        # No signal, hence nothing to validate. On these sparse graphs almost every pair that co-occurs has a small
        # p-value: v0.8.1 validated 214 of the 219 pairs (seed 1) and 233 of 255 (seed 2) in the bottom layer.
        for seed in 1:2
            m = BiCM(MathAudit.random_bipartite(M.Xoshiro(seed), 200, 100, 0.005)); solve_model!(m)
            for layer in (:bottom, :top), distribution in (:Poisson, :PoissonBinomial)
                @test Gr.ne(project(m, layer=layer, distribution=distribution)) == 0
            end
            dm = DBiCM(MathAudit.random_directed_bipartite(M.Xoshiro(seed), 200, 100, 0.005)); solve_model!(dm)
            for layer in (:bottom, :top), kind in (:out, :in, :path)
                @test Gr.ne(project(dm, layer=layer, kind=kind)) == 0
            end
        end
        # the number of tests is N(N-1)/2, or N(N-1) for the ordered pairs of :path. Plant one strong pair, and place the
        # significance level just below and just above its Bonferroni-corrected p-value.
        N = 60
        g = MathAudit.random_bipartite(M.Xoshiro(4), N, 80, 0.03); foreach(a -> (Gr.add_edge!(g, 1, N + a); Gr.add_edge!(g, 2, N + a)), 1:8)
        m = BiCM(g); solve_model!(m)
        p = M._upper_tail(M.Poisson(V_motifs(m, 1, 2, layer=:bottom, precomputed=false)), length(Gr.common_neighbors(g, 1, 2)))
        @test [Gr.ne(project(m, adjustment=MT.Bonferroni(), α=c * p * N * (N - 1) / 2)) for c in (0.99, 1.01)] == [0, 1]
        dg = MathAudit.random_directed_bipartite(M.Xoshiro(4), N, 80, 0.03); foreach(a -> (Gr.add_edge!(dg, 1, N + a); Gr.add_edge!(dg, N + a, 2)), 1:8)
        dm = DBiCM(dg); solve_model!(dm)
        p = M._upper_tail(M.Poisson(V_motifs(dm, 1, 2, kind=:path)), length(intersect(Gr.outneighbors(dg, 1), Gr.inneighbors(dg, 2))))
        @test [Gr.ne(project(dm, kind=:path, adjustment=MT.Bonferroni(), α=c * p * N * (N - 1))) for c in (0.99, 1.01)] == [0, 1]
        # exactly one pair that co-occurs: MultipleTesting returns a single p-value uncorrected
        single = Gr.SimpleGraph(120); for i in 1:60; Gr.add_edge!(single, i, 60 + i); end; Gr.add_edge!(single, 2, 61)
        m = BiCM(single); solve_model!(m)
        for a in (MT.BenjaminiHochberg(), MT.BenjaminiYekutieli(), MT.Hochberg(), MT.Hommel(), MT.Bonferroni())
            @test Gr.ne(project(m, adjustment=a)) == 0
        end
        # every method must agree with listing the missing p-values, which are exactly 1
        P = rand(M.Xoshiro(2), 20) .^ 6; P[2] = P[1]
        for a in (MT.Bonferroni(), MT.BenjaminiHochberg(), MT.BenjaminiHochbergAdaptive(), MT.BenjaminiHochbergAdaptive(MT.Storey()),
                  MT.BenjaminiYekutieli(), MT.BenjaminiLiu(), MT.Hochberg(), MT.Holm(), MT.Hommel(), MT.Sidak(), MT.BarberCandes())
            for k in (1, 2, 20), n in (k, k + 1, 100)
                @test M._adjust_pvalues(P[1:k], n, a) ≈ MT.adjust(vcat(P[1:k], ones(n - k)), a)[1:k]
            end
        end
        @test_logs (:warn, r"natural order") M._adjust_pvalues(P, 100, MT.ForwardStop())
        # nodes that share no neighbour at all: an edgeless projection instead of an error
        matching = Gr.SimpleGraph(12); for i in 1:6; Gr.add_edge!(matching, i, 6 + i); end
        m = BiCM(matching); solve_model!(m)
        @test project(m) == Gr.SimpleGraph(6)
        dm = Gr.SimpleDiGraph(12); for i in 1:6; Gr.add_edge!(dm, i, 6 + i); end
        m = DBiCM(dm); solve_model!(m)
        @test project(m, kind=:out) == Gr.SimpleGraph(6)
        @test project(m, kind=:path) == Gr.SimpleDiGraph(6)
    end

    @testset "projection: accuracy of small p-values" begin
        q = fill(0.01, 30); exact(k) = sum(binomial(30, l) * 0.01^l * 0.99^(30 - l) for l in k:30)
        for k in (1, 5, 12, 25)
            @test M._upper_tail(M.PoissonBinomial(q), k) ≈ exact(k) rtol=1e-10    # `1 - cdf` returns 0 for the last two
        end
        λ = 0.3; tail(k) = sum(exp(-λ) * λ^l / factorial(big(l)) for l in k:60)
        for k in (1, 5, 12, 20)
            @test M._upper_tail(M.Poisson(λ), k) ≈ Float64(tail(k)) rtol=1e-10
        end
    end

    @testset "V-motifs: layer alias and equal nodes" begin
        m = BiCM(corporateclub()); solve_model!(m); set_Ĝ!(m)
        for (alias, layer) in ((:⊥, :bottom), (:⊤, :top))
            @test V_motifs(m, layer=alias, precomputed=false) ≈ V_motifs(m, layer=layer, precomputed=true)
        end
        @test_throws ArgumentError V_motifs(m, layer=:sideways, precomputed=false)
        # a node shares all of its own neighbours with itself: the count is its degree
        for pre in (true, false)
            @test V_motifs(m, 3, 3, layer=:bottom, precomputed=pre) ≈ m.d⊥[3] rtol=1e-6
            @test V_motifs(m, 4, 4, layer=:top, precomputed=pre) ≈ m.d⊤[4] rtol=1e-6
            @test sum(M.V_PB_parameters(m, 3, 3, layer=:bottom, precomputed=pre)) ≈ m.d⊥[3] rtol=1e-6
        end
        g = Gr.SimpleDiGraph(8); for (a,b) in ((1,5),(1,6),(2,6),(2,7),(3,7),(4,8),(5,2),(6,3),(7,4),(8,1)); Gr.add_edge!(g, a, b); end
        dm = DBiCM(g); solve_model!(dm)
        @test V_motifs(dm, 1, 1, kind=:out) ≈ dm.d⊥_out[1] rtol=1e-6
        @test V_motifs(dm, 1, 1, kind=:in) ≈ dm.d⊥_in[1] rtol=1e-6
        @test V_motifs(dm, 1, 1, kind=:path) ≈ reciprocated_degree(dm, 1)          # two different entries: a product
    end

    @testset "Vn delta method: nodes with a degree below n" begin
        # derivative of u(u-1)…(u-n+1)/n!
        for u in 0:6
            @test M._binomial_derivative(u, 2) ≈ (2u - 1) / 2
            @test M._binomial_derivative(u, 3) ≈ (3u^2 - 6u + 2) / 6
            @test M._binomial_derivative(u, 4) ≈ (4u^3 - 18u^2 + 22u - 6) / 24
        end
        # a graph in which most nodes of the aggregated layer have degree 1
        m = BiCM(MathAudit.random_bipartite(M.Xoshiro(5), 12, 30, 0.08)); solve_model!(m); set_Ĝ!(m); set_σ!(m)
        @test count(==(1), m.d⊤) > 5
        s2 = vec(sum(m.σ .^ 2, dims=1))
        @test Vn_sigma(m, 2, layer=:bottom, method=:delta) ≈ sqrt(sum(((2u - 1) / 2)^2 * v for (u, v) in zip(m.d⊤, s2)))
        # it now equals the general delta method applied to the same metric
        @test Vn_sigma(m, 2, layer=:bottom, method=:delta) ≈ σₓ(m, B -> Vn_motifs(B, 2, layer=:bottom, skipchecks=true)) rtol=1e-6
        @test [Vn_motifs(reshape(Float64.(1:12 .<= u), 12, 1), 3) for u in 0:5] ≈ binomial.(0:5, 3)
    end

    @testset "information criteria" begin
        nominal(m) = M._ic_inputs(m, false)[1]; identifiable(m) = M._ic_inputs(m, true)[1]
        w = rhesus_macaques(); g = Gr.SimpleDiGraph(w); u = SW.SimpleWeightedGraph(w); N = 16
        club = corporateclub(); karate = Gr.smallgraph(:karate)
        # (model, number of parameters, redundant ones including those of zero constraints, observations, AIC). The AIC of the
        # models with independent links and of the integer weights is computed below from the individual probabilities. The
        # others are the values of v0.8.1, which the review confirmed.
        cases = ((UBCM(karate), 34, 0, 34 * 33 ÷ 2, nothing), (DBCM(g), 2N, 1, N * (N - 1), nothing), (BiCM(club), 40, 1, 25 * 15, nothing),
                 (UECM(u), 2N, 0, N * (N - 1) ÷ 2, nothing), (DECM(w), 4N, 2, N * (N - 1), nothing), (RBCM(g), 3N, 1 + 9, N * (N - 1), 287.353),
                 (CReM(u), N, 0, N * (N - 1) ÷ 2, 448.771), (DCReM(w), 2N, 1, N * (N - 1), 624.355), (CRWCM(w), 4N, 2 + 9, N * (N - 1), 663.877))
        for (m, k, redundant, n, value) in cases
            solve_model!(m)
            @test nominal(m) == k
            @test identifiable(m) == k - redundant
            above(i, j) = i < j; other(i, j) = i != j
            L = if m isa UBCM;     MathAudit.loglik_binary(MathAudit.dense(m.G), Ĝ(m), above)
                elseif m isa DBCM; MathAudit.loglik_binary(MathAudit.dense(m.G), Ĝ(m), other)
                elseif m isa BiCM; MathAudit.loglik_binary(MathAudit.dense(m.G)[m.⊥nodes, m.⊤nodes], Ĝ(m), (i, j) -> true)
                elseif m isa UECM; MathAudit.loglik_integer(Matrix(Gr.weights(m.G)), Ĝ(m), Ŵ(m), above)
                elseif m isa DECM; MathAudit.loglik_integer(Matrix(Gr.weights(m.G)), Ĝ(m), Ŵ(m), other)
                else k - value / 2 end
            for (kk, id) in ((k, false), (k - redundant, true))
                @test AIC(m, identifiable=id) ≈ 2kk - 2L rtol=1e-5
                @test AICc(m, identifiable=id) ≈ 2kk - 2L + 2kk * (kk + 1) / (n - kk - 1) rtol=1e-5
                @test BIC(m, identifiable=id) ≈ kk * log(n) - 2L rtol=1e-5
            end
        end
        # DBiCM: two independent BiCMs, with one redundant parameter for each channel that has links
        dg = MathAudit.random_directed_bipartite(M.Xoshiro(4), 12, 9, 0.3); m = DBiCM(dg); solve_model!(m)
        A = MathAudit.dense(dg); up, down = A[m.⊥nodes, m.⊤nodes], collect(transpose(A[m.⊤nodes, m.⊥nodes]))
        channel(B) = (b = BiCM(d⊥=Int.(vec(sum(B, dims=2))), d⊤=Int.(vec(sum(B, dims=1)))); solve_model!(b); MathAudit.loglik_binary(B, Ĝ(b), (i, j) -> true))
        zeros_ = sum(B -> count(iszero, sum(B, dims=1)) + count(iszero, sum(B, dims=2)), (up, down)); L = channel(up) + channel(down)
        @test nominal(m) == 2 * 21 && identifiable(m) == 2 * 21 - zeros_ - 2
        @test AIC(m) ≈ 2 * 42 - 2L rtol=1e-5
        @test (@test_logs min_level=Base.CoreLogging.Warn BIC(m)) ≈ 42 * log(2 * 12 * 9) - 2L rtol=1e-5
        # a channel without links has no gauge direction. Fully reciprocated: only the reciprocated channel is alive
        both = Gr.SimpleDiGraph(karate); m = RBCM(both); solve_model!(m)
        @test identifiable(m) == 34
        m = CRWCM(SW.SimpleWeightedDiGraph(MathAudit.dense(both) .* [1.0 + (i + 2j) % 5 for i in 1:34, j in 1:34])); solve_model!(m)
        @test identifiable(m) == 2 * 34 - 1
        for model in (DBCM(Gr.SimpleDiGraph(6)), DECM(SW.SimpleWeightedDiGraph(6)))
            solve_model!(model)
            @test identifiable(model) == 0
        end
        # a zero constraint has an infinite parameter, which must not turn the likelihood into NaN
        W = Float64[0 2 1 0 3 1; 1 0 0 2 0 1; 0 3 0 1 1 2; 2 0 1 0 0 1; 0 1 0 4 0 2; 0 0 0 0 0 0]                    # node 6 is a sink
        m = DECM(SW.SimpleWeightedDiGraph(W)); solve_model!(m)
        L = MathAudit.loglik_integer(W, Ĝ(m), Ŵ(m), (i, j) -> i != j)
        @test AIC(m) ≈ 2 * 24 - 2L rtol=1e-5
        @test AIC(m, identifiable=true) ≈ 2 * (24 - 2 - 2) - 2L rtol=1e-5
        W = zeros(7, 7); for (i,j,x) in ((1,2,2), (1,3,1), (2,3,3), (3,4,1), (4,5,2), (5,6,1), (1,6,4), (2,5,2)); W[i,j] = W[j,i] = x; end  # node 7 is isolated
        m = UECM(SW.SimpleWeightedGraph(W)); solve_model!(m, method=:fixedpoint)
        @test AIC(m) ≈ 2 * 14 - 2 * MathAudit.loglik_integer(W, Ĝ(m), Ŵ(m), (i, j) -> i < j) rtol=1e-5
        # the gauge is real: shifting (α, β) by (c, -c) leaves the likelihood of the DBCM and the RBCM unchanged
        for m in (DBCM(g), RBCM(g))
            solve_model!(m); L = M._ic_inputs(m, false)[3]; n = length(m.f)
            m.θᵣ[1:n] .+= 0.7; m.θᵣ[n+1:2n] .-= 0.7
            @test M._ic_inputs(m, false)[3] ≈ L
        end
        # AICc has a pole at n = k + 1 and is negative beyond it
        small = DBCM(d_out=[1, 1, 1], d_in=[1, 1, 1]); solve_model!(small)
        @test (@test_logs (:warn, r"not defined") match_mode=:any AICc(small)) === Inf
        # many zero constraints inflate the nominal count: 32 % of the RBCM constraints of this food web are zero
        food = Gr.SimpleDiGraph(chesapeakebay()); Gr.rem_edge!(food, 19, 19); m = RBCM(food); solve_model!(m)
        @test_logs (:warn, r"constraints are zero") match_mode=:any AIC(m)
        @test_logs min_level=Base.CoreLogging.Warn BIC(m, identifiable=true)
    end

    @testset ":chung_lu gives the Chung-Lu probabilities" begin
        k = Gr.smallgraph(:karate); m = UBCM(k); x = exp.(-initial_guess(m, method=:chung_lu))[m.dᵣ_ind]
        @test x * x' ≈ m.d * m.d' ./ (2 * Gr.ne(k))
        g = Gr.SimpleDiGraph(rhesus_macaques()); m = DBCM(g); θ = initial_guess(m, method=:chung_lu); n = length(m.f)
        @test exp.(-θ[1:n]) * exp.(-θ[n+1:2n])' ≈ m.dᵣ_out * m.dᵣ_in' ./ Gr.ne(g)
        m = RBCM(g); θ = initial_guess(m, method=:chung_lu); n = length(m.f)
        @test exp.(-θ[1:n]) * exp.(-θ[n+1:2n])' ≈ m.dᵣ_out * m.dᵣ_in' ./ sum(m.d_out)
        @test exp.(-θ[2n+1:3n]) * exp.(-θ[2n+1:3n])' ≈ m.dᵣ_rec * m.dᵣ_rec' ./ sum(m.d_rec)
        # the degrees suffice, no graph is needed; an empty channel stays at infinity
        @test all(isfinite, initial_guess(UBCM(d=[1, 1, 2, 2]), method=:chung_lu))
        @test all(isfinite, initial_guess(DBCM(d_out=[1, 1, 2], d_in=[2, 1, 1]), method=:chung_lu))
        @test all(isfinite, initial_guess(RBCM(d_out=ones(Int, 6), d_in=ones(Int, 6), d_rec=[1, 1, 2, 2, 1, 1]), method=:chung_lu))
        star = Gr.SimpleDiGraph(5); for j in 2:5; Gr.add_edge!(star, 1, j); end
        @test !any(isnan, initial_guess(RBCM(star), method=:chung_lu))
    end

    @testset "the starting point only needs the constraints" begin
        # the number of links used to be read from the graph, so a UECM or DECM that is built from sequences failed with the default settings
        k = Gr.smallgraph(:karate); rh = rhesus_macaques(); rb = Gr.SimpleDiGraph(rh); ru = SW.SimpleWeightedGraph(rh); club = corporateclub()
        b = BiCM(club); u = UBCM(k); d = DBCM(rb); r = RBCM(rb); ue = UECM(ru); de = DECM(rh)
        pairs = ((u, UBCM(d=u.d), :degrees_minor, 78), (d, DBCM(d_out=d.d_out, d_in=d.d_in), :degrees_minor, 111),
                 (r, RBCM(d_out=r.d_out, d_in=r.d_in, d_rec=r.d_rec), :degrees_minor, 111), (b, BiCM(d⊥=b.d⊥, d⊤=b.d⊤), :chung_lu, 95),
                 (ue, UECM(d=ue.d, s=ue.s), :strengths, 69), (de, DECM(d_out=de.d_out, d_in=de.d_in, s_out=de.s_out, s_in=de.s_in), :strengths, 111))
        for (graph, sequences, method, links) in pairs
            @test isnothing(sequences.G) && Gr.ne(graph.G) == links
            @test initial_guess(graph, method=method) == initial_guess(sequences, method=method)
        end
        @test initial_guess(ue)[1] ≈ -log(ue.dᵣ[1] / 70) && initial_guess(u, method=:degrees_minor)[1] ≈ -log(u.dᵣ[1] / (sqrt(78) + 1))
        for m in (UECM(d=[2, 2, 2, 2, 2], s=[5, 4, 6, 5, 6]), DECM(d_out=fill(2, 5), d_in=fill(2, 5), s_out=[5, 4, 6, 5, 6], s_in=[5, 4, 6, 5, 6]))
            solve_model!(m)
            @test constraint_residual(m) < 1e-5
        end
    end

    @testset "DBiCM: sampling does not build the probability matrices" begin
        rng = M.Xoshiro(1); N1, N2 = 600, 400; g = Gr.SimpleDiGraph(N1 + N2)
        for i in 1:N1, j in N1+1:N1+N2; rand(rng) < 0.01 && Gr.add_edge!(g, i, j); rand(rng) < 0.01 && Gr.add_edge!(g, j, i); end
        for v in 1:N1+N2; isempty(Gr.all_neighbors(g, v)) && Gr.add_edge!(g, v, v ≤ N1 ? N1 + 1 : 1); end
        m = DBiCM(g); solve_model!(m)
        rand(m, rng=M.Xoshiro(3))
        @test (@allocated rand(m, rng=M.Xoshiro(3))) < 2 * N1 * N2 * 8             # the size of the two dense matrices
        set_Ĝ!(m)
        @test rand(m, rng=M.Xoshiro(3)) == rand(m, precomputed=true, rng=M.Xoshiro(3))
    end
end
