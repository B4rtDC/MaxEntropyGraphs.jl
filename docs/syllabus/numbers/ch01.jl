# Numbers of chapter 1: metrics of the example networks, Erdős-Rényi, hard and soft constraints
include("common.jl")
using LinearAlgebra
using Statistics: mean, std

# ---- fast counts for networks with at most 64 nodes: row i of A is one 64-bit number ---------------------
const Rows = Vector{UInt64}
bit(j) = UInt64(1) << (j - 1)
linked(r::Rows, i, j) = r[i] & bit(j) != 0
flip!(r::Rows, i, j) = (r[i] ⊻= bit(j); r[j] ⊻= bit(i); r)
neighbours(r::Rows, i) = (j for j in eachindex(r) if linked(r, i, j))
rows(G) = [reduce(|, (bit(j) for j in Graphs.neighbors(G, i)); init=UInt64(0)) for i in Graphs.vertices(G)]
around(r::Rows, i) = sum((count_ones(r[i] & r[j]) for j in neighbours(r, i)); init=0) ÷ 2    # triangles that contain i
ntriangles(r::Rows) = sum(around(r, i) for i in eachindex(r)) ÷ 3
nwedges(r::Rows) = sum(k * (k - 1) ÷ 2 for k in count_ones.(r))
localclustering(r::Rows, i) = (k = count_ones(r[i]); k < 2 ? 0.0 : around(r, i) / (k * (k - 1) / 2))
avgclustering(r::Rows) = mean(localclustering(r, i) for i in eachindex(r))
globalclustering(r::Rows) = 3 * ntriangles(r) / nwedges(r)

"One Erdős-Rényi network"
function erdosrenyi(N, p, rng)
    r = zeros(UInt64, N)
    for i in 1:N, j in i+1:N
        rand(rng) < p && flip!(r, i, j)
    end
    return r
end

"`n` proposals of the switching chain: links i-j and u-v become i-v and u-j. A rejected proposal leaves the network unchanged"
function switch!(r::Rows, links, n, rng)
    for _ in 1:n
        a, b = rand(rng, eachindex(links)), rand(rng, eachindex(links))
        (i, j), (u, v) = links[a], links[b]
        rand(rng, Bool) && ((u, v) = (v, u))
        (a == b || i == v || u == j || linked(r, i, v) || linked(r, u, j)) && continue
        flip!(flip!(flip!(flip!(r, i, j), u, v), i, v), u, j)
        links[a], links[b] = (i, v), (u, j)
    end
    return r
end
linklist(G) = [(Graphs.src(e), Graphs.dst(e)) for e in Graphs.edges(G)]

"All networks with `N` nodes, as rows"
function allnetworks(N)
    pairs = [(i, j) for i in 1:N for j in i+1:N]
    return [foldl((r, q) -> (b >> (q - 1)) & 1 == 1 ? flip!(r, pairs[q]...) : r, eachindex(pairs); init=zeros(UInt64, N)) for b in 0:2^length(pairs)-1]
end
"Uniform ensemble of all networks with degrees `d`"
fixeddegrees(d) = filter(r -> count_ones.(r) == d, allnetworks(length(d)))
"The networks that one valid switch can reach from `r`"
function reachable(r::Rows)
    links = [(i, j) for i in eachindex(r) for j in i+1:length(r) if linked(r, i, j)]
    found = Set{Rows}()
    for a in eachindex(links), b in a+1:length(links), (u, v) in (links[b], reverse(links[b]))
        i, j = links[a]
        (length(Set((i, j, u, v))) < 4 || linked(r, i, v) || linked(r, u, j)) && continue
        push!(found, flip!(flip!(flip!(flip!(copy(r), i, j), u, v), i, v), u, j))
    end
    return found
end
graph(N, links) = (G = Graphs.SimpleGraph(N); foreach(l -> Graphs.add_edge!(G, l...), links); G)
digraph(N, links) = (G = Graphs.SimpleDiGraph(N); foreach(l -> Graphs.add_edge!(G, l...), links); G)

"Positions of the nodes for a drawing (Fruchterman and Reingold)"
function layout(G; steps=600, rng=Xoshiro(4))
    N = Graphs.nv(G); d = 1 / sqrt(N); pos = [rand(rng, 2) for _ in 1:N]
    for s in 1:steps
        move = [zeros(2) for _ in 1:N]
        for i in 1:N, j in 1:N
            i == j && continue
            δ = pos[i] - pos[j]; r = max(norm(δ), 1e-3)
            move[i] += δ / r * d^2 / r
            Graphs.has_edge(G, i, j) && (move[i] -= δ / r * r^2 / d)
            move[i] -= 0.02 * (pos[i] .- 0.5) / N
        end
        t = 0.1 * (1 - s / steps)
        foreach(i -> pos[i] += move[i] / max(norm(move[i]), 1e-9) * min(norm(move[i]), t), 1:N)
    end
    # to the size of the drawing (in points), then move circles apart that overlap
    lo, hi = minimum(reduce(hcat, pos), dims=2), maximum(reduce(hcat, pos), dims=2)
    pos = [vec((q .- lo) ./ (hi .- lo) .* [350, 210]) for q in pos]
    for _ in 1:300, i in 1:N, j in i+1:N
        δ = pos[i] - pos[j]; r = norm(δ)
        r < 17 && (pos[i] += δ / r * (17 - r) / 2; pos[j] -= δ / r * (17 - r) / 2)
    end
    return pos
end

numbers("ch01") do
    # ---- the example networks -------------------------------------------------------------------------------
    G = karate(); N = Graphs.nv(G); L = Graphs.ne(G); pairs = binomial(N, 2); p = L / pairs; k = Graphs.degree(G); r = rows(G)
    F = chesapeake(); R = rhesus(); Rb = rhesus_binary(); C = corporateclub()
    val!("karate-density", p; digits=3); val!("karate-pairs", pairs); val!("karate-meandegree", 2L / N); val!("karate-maxdegree", maximum(k))
    val!("food-N", Graphs.nv(F)); val!("food-L", Graphs.ne(F)); val!("food-density", Graphs.ne(F) / (39 * 38); digits=3)
    val!("rhesus-N", Graphs.nv(R)); val!("rhesus-L", Graphs.ne(Rb)); val!("rhesus-density", Graphs.ne(Rb) / (16 * 15); digits=3)
    val!("rhesus-weight", Int(sum(R.weights)))
    val!("club-L", Graphs.ne(C)); val!("club-density", Graphs.ne(C) / (25 * 15); digits=3)
    @assert (N, L, Graphs.nv(C)) == (34, 78, 40) && size(MaxEntropyGraphs.biadjacency_matrix(C)) in ((25, 15), (15, 25))

    # metrics of the karate club, computed twice: with the package and with the functions above
    @assert triangles(G) == ntriangles(r) == 45 && wedges(G) == nwedges(r) == 528
    @assert Graphs.global_clustering_coefficient(G) ≈ globalclustering(r) ≈ 3 * 45 / 528
    @assert mean(Graphs.local_clustering_coefficient(G)) ≈ avgclustering(r)
    A = Matrix(Graphs.adjacency_matrix(G))
    val!("karate-global", globalclustering(r); digits=3); val!("karate-average", avgclustering(r); digits=3)
    val!("karate-squares", Int(squares(G)))
    allsquares = sum(binomial(sum(A[i, l] * A[j, l] for l in 1:N), 2) for i in 1:N for j in i+1:N) ÷ 2     # with or without diagonals
    val!("karate-squares-all", allsquares)
    @assert ANND(G, 12) == 16 && k[12] == 1
    val!("karate-annd1", ANND(G, 1); digits=1)
    val!("karate-friends", sum(abs2, k) / sum(k)); @assert sum(k .* ANND(G)) ≈ sum(abs2, k)
    val!("karate-two", count(==(2), k)); val!("karate-two-closed", count(i -> k[i] == 2 && localclustering(r, i) == 1, 1:N))
    val!("food-reciprocity", MaxEntropyGraphs.reciprocity(F); digits=3); val!("rhesus-reciprocity", MaxEntropyGraphs.reciprocity(Rb); digits=3)
    val!("rhesus-reciprocated", reciprocated_links(Rb)); val!("rhesus-wreciprocity", weighted_reciprocity(R); digits=3)
    # drawing of the club
    xy = layout(G)
    table!("nodes", (x = first.(xy), y = last.(xy), size = 1.6 .+ 0.95 .* sqrt.(k)))
    table!("labels", (x = [xy[i][1] for i in (1, 34)], y = [xy[i][2] for i in (1, 34)], node = [1, 34]))
    table!("leaf", (x = [xy[12][1]], y = [xy[12][2]], node = [12]))
    e = linklist(G)
    table!("links", (x = [xy[i][1] for (i, j) in e], y = [xy[i][2] for (i, j) in e], u = [xy[j][1] - xy[i][1] for (i, j) in e], v = [xy[j][2] - xy[i][2] for (i, j) in e]))

    # ---- the toy network of the chapter: links 12, 13, 23, 14, 45 ---------------------------------------------
    toy = graph(5, [(1, 2), (1, 3), (2, 3), (1, 4), (4, 5)]); d = [3, 2, 2, 2, 1]; t = rows(toy)
    @assert Graphs.degree(toy) == d && nwedges(t) == 6 && ntriangles(t) == 1 && globalclustering(t) ≈ 1 / 2
    @assert [localclustering(t, i) for i in 1:5] ≈ [1 / 3, 1, 1, 0, 0] && avgclustering(t) ≈ 7 / 15
    @assert ANND(toy) ≈ [2, 2.5, 2.5, 2, 2]
    # directed toy network: 1 and 2 linked in both directions, both point to 3, 3 points to 4
    D = digraph(4, [(1, 2), (2, 1), (1, 3), (2, 3), (3, 4)]); M = motifs(Matrix(Graphs.adjacency_matrix(D)))
    @assert M == [0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0] && MaxEntropyGraphs.reciprocity(D) == 2 / 5
    @assert ANND_out(D) == [1.5, 1.5, 0, 0] && ANND_in(D) == [1, 1, 1, 2]

    # ---- numbering and multiplicity of the motifs: the table of the text against the package ---------------------
    states = ["<>o", "<<o", "<=o", "<o>", "<>>", "<=>", ">=o", "==o", ">>>", "=>>", "=<>", "==>", "==="]      # (i,j), (j,k), (k,i)
    factor = [2, 1, 1, 2, 1, 2, 1, 2, 3, 1, 2, 1, 6]
    state(A, i, j) = A[i, j] == 1 ? (A[j, i] == 1 ? '=' : '>') : (A[j, i] == 1 ? '<' : 'o')
    B = Matrix(Graphs.adjacency_matrix(F)); perms = [(a, b, c) for a in 1:3 for b in 1:3 for c in 1:3 if a != b && b != c && a != c]
    counts = [count(((i, j, l),) -> i != j && j != l && i != l && string(state(B, i, j), state(B, j, l), state(B, l, i)) == s,
                    Iterators.product(1:39, 1:39, 1:39)) for s in states]
    @assert counts == motifs(B)
    for (m, s) in enumerate(states)
        X = zeros(Int, 3, 3)
        for (q, (i, j)) in enumerate(((1, 2), (2, 3), (3, 1)))
            s[q] in ('>', '=') && (X[i, j] = 1); s[q] in ('<', '=') && (X[j, i] = 1)
        end
        @assert count(π -> all(X[π[i], π[j]] == X[i, j] for i in 1:3, j in 1:3), perms) == factor[m] == motifs(X)[m]
    end
    val!("food-M5", counts[5]); val!("food-M9", counts[9]); val!("food-M4", counts[4]); val!("food-M4-triples", counts[4] ÷ 2)

    # ---- Erdős-Rényi ---------------------------------------------------------------------------------------------
    n = 100_000
    ET = binomial(N, 3) * p^3
    σT = sqrt(binomial(N, 3) * (p^3 - p^6) + binomial(N, 2) * (N - 2) * (N - 3) * (p^5 - p^6))    # pairs of triangles that share a link
    val!("er-triangles", ET; digits=1); val!("er-triangles-sd", σT; digits=1); val!("er-triangles-z", (45 - ET) / σT; digits=1)
    val!("er-wedges", N * binomial(N - 1, 2) * p^2; digits=0)
    er = [erdosrenyi(N, p, Xoshiro(s)) for s in 1:n]; Ter = ntriangles.(er)
    @assert abs(mean(Ter) - ET) < 0.1 && abs(std(Ter) - σT) < 0.1
    @assert 0 < mean(Ter .>= 45) < 0.001                                                          # "fewer than 1 in 1000"
    val!("er-samples", n)
    tail = sum(binomial(33, q) * p^q * (1 - p)^(33 - q) for q in 16:33)
    val!("er-hub", texsci(tail)); val!("er-degree-sd", sqrt(33 * p * (1 - p)); digits=1)
    val!("er-links-sd", sqrt(pairs * p * (1 - p)); digits=1)
    val!("er-exactly", exp(sum(log, L+1:pairs) - sum(log, 1:pairs-L) + L * log(p) + (pairs - L) * log(1 - p)); digits=3)

    # ---- unequal degrees and triangles: 20 nodes with p_ij = q_i q_j ------------------------------------------------
    e2(q) = sum(q[i] * q[j] for i in eachindex(q) for j in i+1:length(q))
    e3(q) = sum(q[i] * q[j] * q[l] for i in eachindex(q) for j in i+1:length(q) for l in j+1:length(q))
    equal, hubs = fill(0.3, 20), [fill(0.9, 4); fill(0.15, 16)]
    @assert sum(equal) ≈ sum(hubs) ≈ 6
    val!("equal-links", e2(equal); digits=1); val!("hubs-links", e2(hubs); digits=1)
    val!("equal-triangles", e3(equal .^ 2)); val!("hubs-triangles", e3(hubs .^ 2))
    @assert round.((4 * 0.81^3, 6 * 16 * 0.81 * 0.135^2, 4 * 120 * 0.135^2 * 0.0225, 560 * 0.0225^3), digits=3) == (2.126, 1.417, 0.197, 0.006)
    val!("hubs-core", 4 * 0.81^3 + 6 * 16 * 0.81^2 * 0.15^2)
    val!("hubs-ratio", e3(hubs .^ 2) / e3(equal .^ 2); digits=1)

    # ---- degrees as soft constraints: UBCM ---------------------------------------------------------------------------
    m = solved(UBCM(G)); P = m.Ĝ
    ET, σT = metric_mean(m, triangles), metric_sigma(m, triangles, method=:exact)
    val!("soft-triangles", ET; digits=1); val!("soft-triangles-sd", σT; digits=1); val!("soft-triangles-z", (45 - ET) / σT; digits=1)
    val!("soft-wedges", metric_mean(m, wedges); digits=1); val!("soft-wedges-extra", metric_mean(m, wedges) - 528; digits=1)
    @assert abs(metric_mean(m, wedges) - 528 - sum(P[i, j] * (1 - P[i, j]) for i in 1:N for j in i+1:N)) < 1e-5
    soft = rows.(rand(m, n; rng=Xoshiro(1))); Tsoft = ntriangles.(soft)
    @assert abs(mean(Tsoft) - ET) < 0.2 && abs(std(Tsoft) - σT) < 0.2
    val!("soft-above", mean(Tsoft .>= 45); digits=1)
    sd(i) = sqrt(sum(P[i, j] * (1 - P[i, j]) for j in 1:N if j != i)); alone(i) = prod(1 - P[i, j] for j in 1:N if j != i)
    val!("soft-hub-sd", sd(34); digits=1); val!("soft-leaf-alone", alone(12)); val!("soft-alone", sum(alone, 1:N); digits=1)
    K = count_ones.(reduce(hcat, soft))
    @assert maximum(abs, mean(K, dims=2) .- k) < 0.05
    val!("soft-equal", mean(sum(K .== k, dims=1)); digits=0)
    @assert !any(all(K .== k, dims=1))                                                             # no sample has all observed degrees
    val!("soft-link", P[1, 34]); @assert !Graphs.has_edge(G, 1, 34)
    val!("samples", n)
    # degrees in one sample; points that coincide are drawn once, with a size that shows how many there are
    pts = [(k[i], K[i, 1]) for i in 1:N]; u = unique(pts)
    table!("degrees", (observed = first.(u), sampled = last.(u), size = 1.4 .* sqrt.([count(==(q), pts) for q in u])))
    edges = 0:4:120
    her, hsoft = histogram(Ter, edges), histogram(Tsoft, edges)
    table!("triangles", (x = her.x, er = her.y, soft = hsoft.y))

    # ---- degrees as hard constraints: switching ------------------------------------------------------------------------
    rng = Xoshiro(2); q = rows(G); links = linklist(G); switch!(q, links, 50_000, rng)
    hard = [copy(switch!(q, links, 1000, rng)) for _ in 1:n]; Thard = ntriangles.(hard)
    @assert all(h -> count_ones.(h) == k, hard[1:1000:end])
    val!("hard-triangles", mean(Thard); digits=0); val!("hard-triangles-sd", std(Thard); digits=0); val!("hard-triangles-z", (45 - mean(Thard)) / std(Thard); digits=1)
    edges = 20:2:100
    table!("hardsoft", (x = histogram(Thard, edges).x, hard = histogram(Thard, edges).y, soft = histogram(Tsoft, edges).y))

    # ---- the metric matters: average clustering coefficient ----------------------------------------------------------------
    for (name, s) in (("er", er), ("soft", soft), ("hard", hard)), (metric, f) in (("average", avgclustering), ("global", globalclustering))
        x = f.(s)
        z = (f(r) - mean(x)) / std(x)
        val!("$name-$metric", mean(x)); val!("$name-$metric-sd", std(x)); val!("$name-$metric-z", z; digits=(abs(z) > 4 ? 0 : 1))
    end

    # ---- toy network: three ensembles, by hand in the text --------------------------------------------------------------------
    everything = allnetworks(5); six = fixeddegrees(d)
    @assert length(everything) == 1024 && count(s -> sum(count_ones, s) == 10, everything) == 252 && length(six) == 6
    @assert sort(ntriangles.(six)) == [0, 0, 0, 1, 1, 1] && t in six
    tm = UBCM(d=d); solve_model!(tm); set_Ĝ!(tm)
    exact = [0 5/6 5/6 5/6 1/2; 5/6 0 1/2 1/2 1/6; 5/6 1/2 0 1/2 1/6; 5/6 1/2 1/2 0 1/6; 1/2 1/6 1/6 1/6 0]
    @assert maximum(abs, tm.Ĝ - exact) < 1e-8 && vec(sum(exact, dims=2)) ≈ d
    prob(s) = prod(linked(s, i, j) ? exact[i, j] : 1 - exact[i, j] for i in 1:5 for j in i+1:5)
    @assert sum(prob, everything) ≈ 1 && sum(s -> prob(s) * ntriangles(s), everything) ≈ 17 / 12
    @assert all(s -> prob(s) ≈ 5^5 / (2^4 * 6^6), six)
    val!("toy-exact", 100 * sum(prob, six); digits=1)
    @assert length(everything) * (1 / 2)^10 == 1 && 10 * (1 / 2)^3 == 5 / 4
    @assert all(s -> length(reachable(s)) == 4, six)

    # ---- exercises ----------------------------------------------------------------------------------------------------------
    H = graph(5, [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (3, 5)]); h = rows(H)
    @assert Graphs.degree(H) == [2, 3, 4, 2, 1] && nwedges(h) == 11 && ntriangles(h) == 2 && globalclustering(h) ≈ 6 / 11
    @assert [localclustering(h, i) for i in 1:5] ≈ [1, 2 / 3, 1 / 3, 1, 0] && avgclustering(h) ≈ 3 / 5 && squares(H) == 0
    @assert ANND(H)[[1, 3, 5]] ≈ [3.5, 2, 4]
    D = digraph(4, [(1, 2), (2, 3), (3, 1), (3, 4), (4, 3)]); M = motifs(Matrix(Graphs.adjacency_matrix(D)))
    @assert M == [0, 0, 1, 0, 0, 0, 1, 0, 3, 0, 0, 0, 0] && MaxEntropyGraphs.reciprocity(D) == 2 / 5
    # seven networks with degrees (2, 2, 2, 1, 1), and the switching chain that does not count rejected proposals
    seven = fixeddegrees([2, 2, 2, 1, 1]); moves = [length(reachable(s)) for s in seven]
    @assert length(seven) == 7 && sort(ntriangles.(seven)) == [0, 0, 0, 0, 0, 0, 1]
    @assert all(ntriangles(s) == 1 ? c == 6 : c == 4 for (s, c) in zip(seven, moves))
    @assert sum(moves[ntriangles.(seven) .== 1]) / sum(moves) ≈ 1 / 5
    # exercise with Julia: 1000 samples
    S = rand(m, 1000; rng=Xoshiro(1))
    val!("ex-hub", mean(s -> Graphs.degree(s, 34), S); digits=1); val!("ex-hub-sd", std([Graphs.degree(s, 34) for s in S]); digits=1)
    val!("ex-alone", mean(s -> Graphs.degree(s, 12) == 0, S)); val!("ex-wedges", mean(wedges, S); digits=0)
    val!("ex-wedges-se", std(wedges.(S)) / sqrt(1000); digits=0)
end
