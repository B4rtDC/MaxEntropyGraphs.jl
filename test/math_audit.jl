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

end
