# Numbers of chapter 2: entropy, the maximum-entropy distribution, likelihood, existence of a finite optimum
include("common.jl")
using LinearAlgebra

h(p) = (p <= 0 || p >= 1) ? 0.0 : -p * log(p) - (1 - p) * log(1 - p)         # entropy of one link
S(P) = -sum(q * log(q) for q in P if q > 0)                                   # entropy of a list of probabilities
D(P, Q) = sum(p * log(p / q) for (p, q) in zip(P, Q) if p > 0)                # relative entropy

"All networks with `N` nodes as a list of links, and the pairs of nodes"
pairsof(N) = [(i, j) for i in 1:N for j in i+1:N]
networks(N) = [[pr for (q, pr) in enumerate(pairsof(N)) if (b >> (q - 1)) & 1 == 1] for b in 0:2^binomial(N, 2)-1]
degrees(N, links) = [count(l -> i in l, links) for i in 1:N]
wedgecount(N, links) = sum(k -> k * (k - 1) ÷ 2, degrees(N, links))

"Test of the text: do the degrees `k` allow a finite solution of the UBCM?"
function finite_optimum(k)
    N = length(k); s = sort(k, rev=true)
    full(f, e) = sum(s[1:f]) - sum(s[N-e+1:N]) == f * (N - 1 - e)
    return !any(full(f, e) for f in 0:N for e in 0:N-f if f + e > 0)
end
"The same question without the proposition: does Newton's method find parameters that reproduce the degrees `k`?"
function newton_finds_it(k)
    N = length(k); θ = zeros(N)
    for _ in 1:60
        P = [i == j ? 0.0 : 1 / (1 + exp(θ[i] + θ[j])) for i in 1:N, j in 1:N]
        gradient = vec(sum(P, dims=2)) .- k; V = P .* (1 .- P); C = Symmetric(V + Diagonal(vec(sum(V, dims=2))))
        eigmin(C) < 1e-9 && return false
        maximum(abs, gradient) < 1e-12 && return true
        step = C \ gradient
        θ .+= step .* min(1, 2 / maximum(abs, step))
    end
    return false
end
"Definition of the text: sets F (linked to all, except perhaps E) and E (linked to none, except perhaps F)"
function blocked(N, links)
    for c in 1:3^N-1
        label = digits(c, base=3, pad=N)                                       # 1: in F, 2: in E
        ok = all(pairsof(N)) do (i, j)
            a, b = minmax(label[i], label[j])
            (a, b) in ((0, 0), (1, 2)) || ((i, j) in links) == (a == 1 || b == 1)
        end
        ok && return true
    end
    return false
end

numbers("ch02") do
    # coordinates that are typed in the figure of the concave log-likelihood
    @assert round(78 / 561, digits=5) == 0.13904 && round(log((1 - 78 / 561) / (78 / 561)), digits=4) == 1.8233
    let p = 78 / 561; @assert round(p * log(p) + (1 - p) * log(1 - p), digits=4) == -0.4032; end
    # ---- three nodes, average degrees (1, 1, 1/2) --------------------------------------------------------------
    nets = networks(3); P(p) = [prod(pr in g ? p[q] : 1 - p[q] for (q, pr) in enumerate(pairsof(3))) for g in nets]
    average(P, X) = sum(p * X(g) for (p, g) in zip(P, nets))
    dependent = [g == [(1, 2)] ? 3 / 4 : g == [(1, 3), (2, 3)] ? 1 / 4 : 0.0 for g in nets]
    independent = P([3 / 4, 1 / 4, 1 / 4])
    for Q in (dependent, independent)
        @assert sum(Q) ≈ 1 && average(Q, g -> degrees(3, g)) ≈ [1, 1, 1 / 2]
    end
    @assert sort(independent .* 64) ≈ [1, 3, 3, 3, 9, 9, 9, 27]
    val!("three-S1", S(dependent); digits=3); val!("three-S2", S(independent); digits=3); val!("three-Smax", log(8); digits=3)
    val!("three-D", D(dependent, independent); digits=3)
    @assert S(independent) - S(dependent) ≈ D(dependent, independent) && S(independent) ≈ 3 * h(1 / 4)
    x = [√3, √3, 1 / (3√3)]
    @assert [x[i] * x[j] / (1 + x[i] * x[j]) for (i, j) in pairsof(3)] ≈ [3 / 4, 1 / 4, 1 / 4]
    val!("three-theta1", -log(x[1])); val!("three-theta3", -log(x[3]))

    # ---- entropy of one link, and of the ensembles of the karate club --------------------------------------------
    G = karate(); n = 561; p = 78 / n
    m = solved(UBCM(G)); Ŝ = sum(h(m.Ĝ[i, j]) for i in 1:34 for j in i+1:34)
    @assert abs(L_UBCM_reduced(m) + Ŝ) < 1e-5 && constraint_residual(m) < 1e-6
    val!("karate-L", L_UBCM_reduced(m); digits=1)
    for (name, s) in (("all", n * log(2)), ("er", n * h(p)), ("ubcm", Ŝ))
        val!("S-$name", s; digits=1); val!("bits-$name", s / log(2); digits=0); val!("size-$name", "10^{$(round(Int, s / log(10)))}")
    end
    val!("er-theta", log((1 - p) / p)); val!("er-perpair", -h(p); digits=3)

    # ---- cumulants: derivatives of ln Z against the definition, for a model that does not factorise ----------------
    H(τ) = [τ * wedgecount(3, g) for g in nets]; lnZ(τ) = log(sum(exp.(-H(τ))))
    for t in (2.0, 1 / 2)                                                       # t = exp(-τ)
        τ = -log(t); Q = exp.(-H(τ)) ./ exp(lnZ(τ)); δ = 1e-4
        @assert exp(lnZ(τ)) ≈ 4 + 3t + t^3
        V = average(Q, g -> wedgecount(3, g)); @assert V ≈ (3t + 3t^3) / (4 + 3t + t^3)
        @assert abs(-(lnZ(τ + δ) - lnZ(τ - δ)) / 2δ - V) < 1e-6
        @assert abs((lnZ(τ + δ) - 2lnZ(τ) + lnZ(τ - δ)) / δ^2 - (average(Q, g -> wedgecount(3, g)^2) - V^2)) < 1e-4
        one, two = average(Q, g -> (1, 2) in g), average(Q, g -> (1, 2) in g && (1, 3) in g)
        @assert one ≈ (t == 2 ? 13 / 18 : 17 / 45) && two ≈ (t == 2 ? 10 / 18 : 1 / 9)
        val!("wedge-cov$(t == 2 ? "+" : "-")", two - one^2; digits=3)
    end

    for t in (0.5, 1.0, 3.0)                                                    # constraint on the triangles
        Q = [length(g) == 3 ? t : 1.0 for g in nets] ./ (7 + t)
        one, two = average(Q, g -> (1, 2) in g), average(Q, g -> (1, 2) in g && (1, 3) in g)
        @assert sum(Q) ≈ 1 && one ≈ (3 + t) / (7 + t) && isapprox(two - one^2, 2(t - 1) / (7 + t)^2; atol=1e-14)
    end

    # ---- two constraints: links and reciprocated pairs of the macaques ----------------------------------------------
    A = Matrix(Graphs.adjacency_matrix(rhesus_binary())); d = 120; L = sum(A); R = sum(A .* A') ÷ 2
    both, onedir = R / d, (L - 2R) / 2d; none = 1 - both - 2onedir
    @assert (L, R) == (111, 42) && both ≈ 0.35 && onedir ≈ 0.1125 && none ≈ 0.425
    θ, ρ = log(none / onedir), log(onedir^2 / (none * both))
    val!("rhesus-theta", θ); val!("rhesus-rho", ρ); val!("rhesus-odds", exp(-ρ); digits=1)
    Zd = 1 + 2exp(-θ) + exp(-2θ - ρ)
    @assert 2d * exp(-θ) / Zd + 2d * exp(-2θ - ρ) / Zd ≈ L && d * exp(-2θ - ρ) / Zd ≈ R
    q = L / 2d
    val!("rhesus-p", q; digits=3); val!("rhesus-R-er", d * q^2; digits=1)
    L1, L2 = 2d * (q * log(q) + (1 - q) * log(1 - q)), d * (both * log(both) + 2onedir * log(onedir) + none * log(none))
    @assert L2 ≈ -θ * L - ρ * R - d * log(Zd) && L1 ≈ -log((1 - q) / q) * L - 2d * log(1 + q / (1 - q))
    val!("rhesus-L1", L1; digits=1); val!("rhesus-L2", L2; digits=1)

    # figure: possible values of (L, R) for 4 nodes, i.e. 6 dyads
    points = [(2r + s, r) for r in 0:6 for s in 0:6-r]; inside((l, r)) = r > 0 && l - 2r > 0 && l - r < 6
    @assert length(points) == 28 && count(inside, points) == 10
    table!("inside", (L = first.(filter(inside, points)), R = last.(filter(inside, points))))
    table!("boundary", (L = first.(filter(!inside, points)), R = last.(filter(!inside, points))))

    # ---- which networks have a finite solution? -----------------------------------------------------------------------
    for N in 3:7
        found = Dict{Vector{Int}, Int}(); k = zeros(Int, N); pr = pairsof(N)
        for b in 0:2^length(pr)-1                                               # number of networks per degree sequence
            fill!(k, 0)
            for (q, (i, j)) in enumerate(pr)
                (b >> (q - 1)) & 1 == 1 && (k[i] += 1; k[j] += 1)
            end
            s = sort(k); found[s] = get(found, s, 0) + 1
        end
        @assert all(finite_optimum(s) == newton_finds_it(s) for s in keys(found))
        total, good = 2^length(pr), sum((c for (s, c) in found if finite_optimum(s)); init=0)
        val!("total-$N", total); val!("finite-$N", good); val!("share-$N", 100good / total; digits=0)
        N <= 5 && @assert all(finite_optimum(degrees(N, g)) == !blocked(N, g) for g in networks(N))
        N == 4 && @assert sort([s for s in keys(found) if finite_optimum(s)]) == [[1, 1, 1, 1], [2, 2, 2, 2]]
    end
    @assert finite_optimum(Graphs.degree(G)) && finite_optimum([3, 2, 2, 2, 1])
    @assert !finite_optimum([2, 2, 1, 1]) && !finite_optimum([5, 1, 1, 1, 1, 1])
    # exercise: path of five nodes, cycle, bow tie, complete bipartite 2 + 3, perfect matching
    @assert finite_optimum([1, 2, 2, 2, 1]) && finite_optimum([2, 2, 2, 2, 2]) && !finite_optimum([4, 2, 2, 2, 2])
    @assert finite_optimum([3, 3, 2, 2, 2]) && finite_optimum([1, 1, 1, 1])
    @assert !finite_optimum([3, 3, 3, 1, 1, 1]) && blocked(6, [(1, 2), (1, 3), (2, 3), (1, 4), (2, 5), (3, 6)])      # triangle with three leaves
    # path of four nodes: the limit distribution reproduces the degrees and is the limit of the likelihood
    limit = Dict((1, 2) => 1 / 2, (1, 3) => 1 / 2, (1, 4) => 0.0, (2, 3) => 1.0, (2, 4) => 1 / 2, (3, 4) => 1 / 2)
    @assert [sum(v for (l, v) in limit if i in l) for i in 1:4] ≈ [1, 2, 2, 1]
    c = 12.0; ℓ(θ, k) = -dot(θ, k) - sum(log1p(exp(-θ[i] - θ[j])) for (i, j) in pairsof(4))
    @assert abs(ℓ([c, -c, -c, c], [1, 2, 2, 1]) - 4 * log(1 / 2)) < 1e-4
    val!("path-limit", 4 * log(1 / 2))
    for method in (:fixedpoint, :BFGS)                                         # both stop, far apart, with (almost) the right degrees
        pm = UBCM(Graphs.path_graph(4)); solve_model!(pm, method=method, analytical_gradient=(method == :BFGS))
        @assert constraint_residual(pm) < 1e-6
        val!("path-$method", pm.θᵣ[1]; digits=1)
    end

    # ---- toy network of chapter 1 -----------------------------------------------------------------------------------------
    nets5 = networks(5); k = [3, 2, 2, 2, 1]
    pt = Dict((i, j) => (x = [5, 1, 1, 1, 1 / 5]; x[i] * x[j] / (1 + x[i] * x[j])) for (i, j) in pairsof(5))
    prob = [prod(l in g ? pt[l] : 1 - pt[l] for l in pairsof(5)) for g in nets5]
    @assert sum(prob) ≈ 1 && sum(prob .* degrees.(5, nets5)) ≈ k
    P★ = 5^5 / (2^4 * 6^6)
    @assert S(prob) ≈ -log(P★) && all(prob[i] ≈ P★ for i in eachindex(nets5) if degrees(5, nets5[i]) == k)
    val!("toy-S", S(prob)); val!("toy-size", exp(S(prob)); digits=0); val!("toy-Smicro", log(6)); val!("toy-Snone", log(1024)); val!("toy-L", log(P★)); val!("toy-share", 600P★; digits=1)

    # ---- exercises ------------------------------------------------------------------------------------------------------------
    val!("ex-h14", h(1 / 4); digits=3); val!("ex-S14", 3h(1 / 4); digits=3); val!("ex-S13", 3h(1 / 3); digits=3); val!("ex-ln3", log(3); digits=3)
    @assert S(P(fill(1 / 4, 3))) ≈ 3h(1 / 4)
    x = [√3, 1 / √3, 1 / √3]; @assert average(P([x[i] * x[j] / (1 + x[i] * x[j]) for (i, j) in pairsof(3)]), g -> degrees(3, g)) ≈ [1, 3 / 4, 3 / 4]
    geometric = [(1 / 2)^(w + 1) for w in 0:200]; poisson = [exp(-1) / factorial(big(w)) for w in 0:60]
    @assert sum(w * geometric[w+1] for w in 0:200) ≈ 1 && S(geometric) ≈ 2log(2)
    val!("ex-geometric", S(geometric); digits=3); val!("ex-poisson", Float64(S(poisson)); digits=3)
end
