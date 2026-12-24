# Numbers of chapter 5: integer weights (UECM, DECM)
include("common.jl")
using LinearAlgebra: Diagonal, dot
using Statistics: cor, mean, std

# Model with only the strengths as constraints (not in the package): Newton's method on the log-likelihood
function strengths_only(s)
    N = length(s)
    L(β) = -dot(β, s) + sum(log(-expm1(-(β[i] + β[j]))) for i in 1:N for j in 1:i-1)
    feasible(β) = all(β[i] + β[j] > 0 for i in 1:N for j in 1:i-1)
    β = fill(log1p((N - 1) * N / sum(s)) / 2, N)
    for _ in 1:200
        W = [i == j ? 0.0 : 1 / expm1(β[i] + β[j]) for i in 1:N, j in 1:N]
        g = vec(sum(W, dims=2)) .- s
        maximum(abs, g) < 1e-10 * maximum(s) && return exp.(-β)
        V = W .+ W .^ 2
        d = (V + Diagonal(vec(sum(V, dims=2)))) \ g
        t = 1.0
        while !feasible(β + t * d) || L(β + t * d) < L(β) - 1e-12 * abs(L(β)); t /= 2; end
        β += t * d
    end
    error("no solution")
end
probabilities_strengths_only(y) = [i == j ? 0.0 : y[i] * y[j] for i in eachindex(y), j in eachindex(y)]
scaled(W, c) = SimpleWeightedGraphs.SimpleWeightedGraph(W .* c)
nodes(m) = (m.xᵣ[m.dᵣ_ind], m.yᵣ[m.dᵣ_ind])
rows(A) = vec(sum(A, dims=2))
approx(a, b) = isapprox(a, b; atol=1e-6, rtol=1e-6)

numbers("ch05") do
    # ---- the ring of four nodes, by hand --------------------------------------------------------------
    ring(c) = SimpleWeightedGraphs.SimpleWeightedGraph([1, 2, 3, 4], [2, 3, 4, 1], c .* [1, 3, 1, 3])
    m = solved(UECM(ring(1)))
    x, y = nodes(m)
    @assert approx(x[1] * x[2], 2) && approx(y[1] * y[2], 1/2) && approx(m.Ĝ[1, 2], 2/3) && approx(m.Ŵ[1, 2], 4/3)
    @assert approx(m.σʷ[1, 2]^2, 20/9)
    m10 = solved(UECM(ring(10)))
    @assert approx(m10.Ĝ[1, 2], 2/3) && approx(m10.yᵣ[1]^2, 0.95)
    ys = strengths_only(fill(4.0, 4)); @assert approx(ys[1]^2, 4/7)
    ys = strengths_only(fill(40.0, 4)); @assert approx(ys[1]^2, 40/43)
    # exercises: a ring of five nodes
    ring5(w) = SimpleWeightedGraphs.SimpleWeightedGraph([1, 2, 3, 4, 5], [2, 3, 4, 5, 1], w)
    m = solved(UECM(ring5([3, 3, 3, 3, 3])))
    x, y = nodes(m)
    @assert approx(m.Ĝ[1, 2], 1/2) && approx(y[1]^2, 2/3) && approx(x[1]^2, 1/2) && approx(m.Ŵ[1, 2], 3/2)
    @assert approx(m.σʷ[1, 2]^2, 21/4) && approx(m.Ĝ[1, 2] * y[1]^6, 4/27)
    @assert approx(strengths_only(fill(6.0, 5))[1]^2, 3/5)
    m = solved(UECM(ring5([2, 1, 3, 1, 2])))
    @assert constraint_residual(m) < 1e-6 && maximum(abs, m.θᵣ) < 10

    # ---- the network of the rhesus macaques, undirected ----------------------------------------------
    G = rhesus_undirected()
    W = Matrix(Graphs.weights(G)); A = W .> 0
    N = size(W, 1); k = rows(A); s = rows(W)
    pairs = [(i, j) for i in 1:N for j in i+1:N]
    val!("N", N); val!("L", sum(k) ÷ 2); val!("W", Int(sum(s)) ÷ 2); val!("npairs", length(pairs))
    val!("mean-weight", sum(s) / sum(k); digits=1)
    val!("mean-pair", sum(s) / 2 / length(pairs); digits=1)
    y0 = strengths_only(s)
    P0 = probabilities_strengths_only(y0)
    @assert maximum(abs, rows(P0 ./ (1 .- P0)) .- s) < 1e-6
    k0 = rows(P0)
    val!("wcm-L", sum(P0) / 2; digits=1)
    table!("wcm", (k = k, e = k0))
    val!("k1", k[1]); val!("s1", Int(s[1])); val!("wcm-k1", k0[1]; digits=1)
    val!("wcm-above", count(k0 .> k))
    val!("triangles", triangles(Float64.(A)) |> Int)
    val!("wcm-triangles", triangles(P0); digits=0)

    u = solved(UECM(G))
    x, y = nodes(u)
    @assert maximum(abs, rows(u.Ĝ) .- k) < 1e-5 && maximum(abs, rows(u.Ŵ) .- s) < 1e-5
    val!("residual", texsci(constraint_residual(u)))
    val!("uecm-triangles", triangles(u.Ĝ); digits=0)
    @assert all(s .> k) && maximum(k) < N - 1

    # ---- which links are unusually strong? -----------------------------------------------------------
    yy(i, j) = y[i] * y[j]
    tail(i, j) = W[i, j] == 0 ? 1.0 : u.Ĝ[i, j] * yy(i, j)^(W[i, j] - 1)
    heavy = first(sort(pairs, by=p -> -W[p...]), 3)
    rare = first(sort(pairs, by=p -> tail(p...)), 3)
    chosen = sort(union(heavy, rare), by=p -> -W[p...])
    @assert chosen == [(1, 2), (2, 3), (3, 15), (10, 13), (6, 8), (9, 14)]
    for (i, j) in chosen
        n = "link-$i-$j"
        val!("$n-w", Int(W[i, j])); val!("$n-p", u.Ĝ[i, j]); val!("$n-m", u.Ŵ[i, j]; digits=1)
        val!("$n-sd", u.σʷ[i, j]; digits=1)
        val!("$n-z", (W[i, j] - u.Ŵ[i, j]) / u.σʷ[i, j]; digits=1); val!("$n-tail", tail(i, j); digits=3)
    end
    val!("s8", Int(s[8]))
    val!("bonferroni", length(pairs) * tail(6, 8); digits=2)
    # expected number of pairs with a tail probability of at most 0.05 if the model is true
    level(i, j) = (w = 1; while u.Ĝ[i, j] * yy(i, j)^(w - 1) > 0.05; w += 1; end; u.Ĝ[i, j] * yy(i, j)^(w - 1))
    val!("n-below", count(p -> tail(p...) <= 0.05, pairs))
    val!("n-below-expected", sum(p -> level(p...), pairs); digits=1)

    # degree and strength of the same node are correlated
    ck = sum(u.Ŵ[1, :] .* (1 .- u.Ĝ[1, :])) / sqrt(sum(u.σ[1, :] .^ 2) * sum(u.σʷ[1, :] .^ 2))
    sample = rand(u, 20_000; rng=Xoshiro(5))
    simulated = cor([Graphs.degree(g, 1) for g in sample], [strength(g)[1] for g in sample])
    val!("cor-ks", ck); println("simulated correlation: ", simulated)
    @assert abs(ck - simulated) < 0.02
    val!("sd-k1", sqrt(sum(u.σ[1, :] .^ 2)); digits=1); val!("sd-s1", sqrt(sum(u.σʷ[1, :] .^ 2)); digits=0)

    # ---- directed: the DECM ---------------------------------------------------------------------------
    Gd = rhesus()
    d = solved(DECM(Gd))
    val!("Ld", Graphs.ne(Gd))
    val!("decm-residual", texsci(constraint_residual(d)))
    val!("rec-obs", reciprocity(Graphs.SimpleDiGraph(Gd)))
    val!("rec-decm", sum(d.Ĝ .* transpose(d.Ĝ)) / sum(d.Ĝ))
    @assert outstrength(Gd)[4] == Graphs.outdegree(Gd, 4) == 1
    U = d.status[:d_unique]; c4 = d.dᵣ_ind[4]
    val!("a4", d.θᵣ[c4]; digits=1); val!("b4", d.θᵣ[2U + c4]; digits=1); val!("ab4", d.θᵣ[c4] + d.θᵣ[2U + c4]; digits=1)
    yout, yin = d.yᵣ_out[d.dᵣ_ind], d.yᵣ_in[d.dᵣ_ind]
    val!("yout-max", maximum(yout); digits=1)
    val!("yy-max", maximum(yout[i] * yin[j] for i in 1:N for j in 1:N if i ≠ j))

    # ---- the unit of the weights ----------------------------------------------------------------------
    for c in (1, 10, 100)
        yc = strengths_only(s .* c)
        val!("unit$c-wcm", sum(probabilities_strengths_only(yc)) / 2; digits=1)
        uc = c == 1 ? u : solved(UECM(scaled(W, c)))
        @assert constraint_residual(uc, relative=true) < 1e-5
        val!("unit$c-uecm", sum(uc.Ĝ) / 2; digits=1)
        xc, y2 = nodes(uc)
        val!("unit$c-y", mean(y2[i] * y2[j] for (i, j) in pairs); digits=3)
        val!("unit$c-p", uc.Ĝ[6, 8]; digits=3)
        val!("unit$c-tail", uc.Ĝ[6, 8] * (y2[6] * y2[8])^(c * W[6, 8] - 1); digits=4)
    end
end
