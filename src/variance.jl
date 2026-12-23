########################################################################################################
# Expected value and standard deviation of a metric, without N×N matrices
#
# Notation: d is a dyad (unordered pair of nodes) with state s: in a directed model one of ⭢, ⭠, ⭤, ∅, in an undirected
# model link or no link. Dyads are independent.
#
#   first order   σ² = Σ_d Var[g_d(s_d)],  with g_d(s) the expected change of the metric when dyad d is put in state s
#                 (all other dyads at random). For models with independent directions, σₓ linearises in a_ij and a_ji
#                 separately. This is what `:delta` does for these models as well, so that both give the same number.
#   exact         for a sum over node triples t, σ² = Σ_d Var[g_d(s_d)] + Σ_t (variance of the indicator of t that is
#                 not explained by its three dyads one by one). The second sum is never negative: the first order is a
#                 lower bound. This is the Hoeffding decomposition; two triples only share a dyad or nothing at all, so
#                 there are no other terms.
#
# Sums over nodes are sums over classes of equivalent nodes (see `moments.jl`). For a pair of nodes in the classes a and b
# there are f_c - δ_ca - δ_cb nodes left in class c, and a class has f_a(f_a - 1)/2 pairs of its own.
########################################################################################################

# ---- sums over classes ----------------------------------------------------------------------------------
_add(x::Number, y::Number) = x + y
_add(x::Tuple, y::Tuple) = map(_add, x, y)

# number of unordered pairs of nodes with one node in class a and the other one in class b
@inline _npairs(f::Vector{Int}, a::Int, b::Int) = @inbounds a == b ? (f[a] * (f[a] - 1)) ÷ 2 : f[a] * f[b]

# `[g(buffer, a) for a in 1:n]`, spread over the available threads. Each task has its own buffer, so the memory is
# O(n) per thread. The result does not depend on the number of threads.
function _map_rows(g::G, ::Type{R}, n::Int, newbuffer::B; ntasks::Int=n > 100 ? min(Threads.nthreads(), n) : 1) where {G, R, B}
    rows = Vector{R}(undef, n)
    next = Threads.Atomic{Int}(1)
    if ntasks == 1
        _fill_rows!(rows, next, g, newbuffer())
    else
        @sync for _ in 1:ntasks
            Threads.@spawn _fill_rows!(rows, next, g, newbuffer())
        end
    end
    return rows
end

# take the next row that nobody has started yet, until there are none left
function _fill_rows!(rows::Vector, next::Threads.Atomic{Int}, g::G, buffer) where {G}
    while (a = Threads.atomic_add!(next, 1)) <= length(rows)
        rows[a] = g(buffer, a)
    end
    return nothing
end

_sum_rows(g::G, ::Type{R}, n::Int, newbuffer::B) where {G, R, B} = foldl(_add, _map_rows(g, R, n, newbuffer))
_no_buffer() = nothing

# Σ_c w_c h(c) over the nodes other than the one node in class a
@inline function _sum_others(h::H, M::_DyadMoments{T}, a::Int) where {H, T}
    acc = (zero(T), zero(T))
    @inbounds for c in 1:_nclasses(M)
        w = M.f[c] - (c == a)
        w == 0 && continue
        acc = _add(acc, map(x -> w * x, h(c)))
    end
    return acc
end

# Σ h(a, b) over the unordered pairs of nodes
function _sum_pairs(h::H, M::_DyadMoments{T}) where {H, T}
    return _sum_rows(Tuple{T, T}, _nclasses(M), _no_buffer) do _, a
        acc = (zero(T), zero(T))
        for b in a:_nclasses(M)
            w = _npairs(M.f, a, b)
            w == 0 && continue
            acc = _add(acc, map(x -> w * x, h(a, b)))
        end
        acc
    end
end

# kernel(M, a) for the node i, or for all nodes: one evaluation per class
_per_node(kernel::F, M::_DyadMoments, i::Int) where {F} = kernel(M, M.class[i])
function _per_node(kernel::F, M::_DyadMoments{T}, ::Nothing) where {F, T}
    return _map_rows((_, a) -> kernel(M, a), Tuple{T, T}, _nclasses(M), _no_buffer)[M.class]
end

# ---- variance contributed by one dyad ---------------------------------------------------------------------
# variance of g(s) when the state s of the dyad has distribution p
@inline function _state_variance(p::NTuple{4, T}, g::NTuple{4, T}) where {T}
    ḡ = p[1] * g[1] + p[2] * g[2] + p[3] * g[3] + p[4] * g[4]
    return p[1] * (g[1] - ḡ)^2 + p[2] * (g[2] - ḡ)^2 + p[3] * (g[3] - ḡ)^2 + p[4] * (g[4] - ḡ)^2
end

# variance of g(s) after linearisation in a_ij and a_ji, for independent directions. The derivative with respect to
# a_ij is the difference between "link" and "no link", averaged over the other direction.
@inline function _entry_variance(p::NTuple{4, T}, g::NTuple{4, T}) where {T}
    pij, qij = p[1] + p[3], p[2] + p[4]
    pji, qji = p[2] + p[3], p[1] + p[4]
    ∂ij = qji * (g[1] - g[4]) + pji * (g[3] - g[2])
    ∂ji = qij * (g[2] - g[4]) + pij * (g[3] - g[1])
    return pij * qij * ∂ij^2 + pji * qji * ∂ji^2
end

@inline _dyad_variance(M::_Directed, p, g, ::Val{:exact}) = _state_variance(p, g)
@inline _dyad_variance(M::_Directed, p, g, ::Val{:delta}) = _correlated(M) ? _state_variance(p, g) : _entry_variance(p, g)

# ---- metrics that are a sum over dyads ----------------------------------------------------------------------
# value of the metric per state (⭢, ⭠, ⭤, ∅) of a dyad, seen from its first node
const _DyadCount = Union{typeof(degree), typeof(outdegree), typeof(indegree), typeof(reciprocated_degree),
                         typeof(nonreciprocated_outdegree), typeof(nonreciprocated_indegree)}
_state_values(::typeof(degree)) = (1, 1, 2, 0)
_state_values(::typeof(outdegree)) = (1, 0, 1, 0)
_state_values(::typeof(indegree)) = (0, 1, 1, 0)
_state_values(::typeof(reciprocated_degree)) = (0, 0, 1, 0)
_state_values(::typeof(nonreciprocated_outdegree)) = (1, 0, 0, 0)
_state_values(::typeof(nonreciprocated_indegree)) = (0, 1, 0, 0)
_state_values(::typeof(sum)) = (1, 1, 2, 0)
_state_values(::typeof(reciprocated_links)) = (0, 0, 2, 0)

# weight given to (w_ij, w_ji)
const _DyadWeight = Union{typeof(strength), typeof(outstrength), typeof(instrength)}
_direction_values(::typeof(strength)) = (1, 1)
_direction_values(::typeof(outstrength)) = (1, 0)
_direction_values(::typeof(instrength)) = (0, 1)
_direction_values(::typeof(sum)) = (1, 1)

# `sum` adds all entries of the matrix that describes the network: every link of an undirected network counts twice in an
# adjacency matrix and once in a biadjacency matrix
_entries_per_link(::_Undirected) = 2
_entries_per_link(::_Undirected{:BiCM}) = 1

const _AnyMethod = Union{Val{:delta}, Val{:exact}}  # the same result: the metric is linear, or a sum over dyads

function _metric(M::_Undirected, ::typeof(sum), ::Nothing, ::_AnyMethod)
    c = _entries_per_link(M)
    μ, v = _sum_pairs((a, b) -> _entry(M, a, b), M)
    return c * μ, c^2 * v
end

_undirected_node(M::_Undirected, a::Int) = _sum_others(c -> _entry(M, a, c), M, a)
_metric(M::_Undirected{K, :binary}, ::typeof(degree), i::Union{Nothing, Int}, ::_AnyMethod) where {K} = _per_node(_undirected_node, M, i)
_metric(M::_Undirected{K, :weighted}, ::typeof(strength), i::Union{Nothing, Int}, ::_AnyMethod) where {K} = _per_node(_undirected_node, M, i)

@inline function _state_moments(M::_Directed, a::Int, b::Int, g::NTuple{4, T}, method) where {T}
    p = _dyad(M, a, b)
    return p[1] * g[1] + p[2] * g[2] + p[3] * g[3] + p[4] * g[4], _dyad_variance(M, p, g, method)
end

function _metric(M::_Directed{K, :binary, T}, X::Union{typeof(sum), typeof(reciprocated_links)}, ::Nothing, method::_AnyMethod) where {K, T}
    g = map(T, _state_values(X))
    return _sum_pairs((a, b) -> _state_moments(M, a, b, g, method), M)
end

function _metric(M::_Directed{K, :binary, T}, X::_DyadCount, i::Union{Nothing, Int}, method::_AnyMethod) where {K, T}
    g = map(T, _state_values(X))
    return _per_node((M, a) -> _sum_others(c -> _state_moments(M, a, c, g, method), M, a), M, i)
end

@inline function _weight_moments(M::_Directed, a::Int, b::Int, (α, β))
    μ₁, μ₂, v₁, v₂, c = _entries(M, a, b)
    return α * μ₁ + β * μ₂, α^2 * v₁ + β^2 * v₂ + 2α * β * c
end

function _metric(M::_Directed{K, :weighted}, X::typeof(sum), ::Nothing, ::_AnyMethod) where {K}
    g = _direction_values(X)
    return _sum_pairs((a, b) -> _weight_moments(M, a, b, g), M)
end

function _metric(M::_Directed{K, :weighted}, X::_DyadWeight, i::Union{Nothing, Int}, ::_AnyMethod) where {K}
    g = _direction_values(X)
    return _per_node((M, a) -> _sum_others(c -> _weight_moments(M, a, c, g), M, a), M, i)
end

# ---- reciprocity: a ratio of two sums over dyads --------------------------------------------------------------
function _metric(M::_Directed{K, :binary, T}, ::typeof(reciprocity), ::Nothing, method::Val{:delta}) where {K, T}
    Lʳ, L = _sum_pairs(M) do a, b
        p = _dyad(M, a, b)
        2 * p[3], p[1] + p[2] + 2 * p[3]
    end
    iszero(L) && throw(ArgumentError("The expected network has no links, reciprocity is undefined"))
    r = Lʳ / L
    g = (-r / L, -r / L, 2 * (one(T) - r) / L, zero(T))
    return r, _sum_pairs((a, b) -> _state_moments(M, a, b, g, method), M)[2]
end

# ---- average nearest neighbour degree -----------------------------------------------------------------------------
# undirected: X = S/k with S = Σ_j a_ij k_j. The dyad (i,j) changes S by k_j + a_ij and k by 1; the dyad (j,l) changes S
# by a_ij + a_il.
function _annd_node(M::_Undirected, a::Int, k::Vector{T}, s²::Vector{T}) where {T}
    kᵢ = k[a]
    iszero(kᵢ) && return zero(T), zero(T)
    U = _nclasses(M)
    p = Vector{T}(undef, U)
    v = Vector{T}(undef, U)
    _entry_row!(p, v, M, a)
    w = _others(M, a)
    S = sum(w[c] * p[c] * k[c] for c in 1:U)
    var = zero(T)
    @inbounds for c in 1:U
        w[c] == 0 && continue
        # Σ over pairs {j,l} of v_jl (p_ij + p_il)², written as sums over ordered pairs
        cross = zero(T)
        @simd for d in 1:U
            cross += ifelse(d == c, zero(T), w[d] * p[d] * _entry(M, c, d)[2])
        end
        w[c] > 1 && (cross += (w[c] - 1) * p[c] * _entry(M, c, c)[2])
        var += w[c] * (v[c] * (k[c] + p[c] - S / kᵢ)^2 + p[c]^2 * (s²[c] - v[c]) + p[c] * cross)
    end
    return S / kᵢ, var / kᵢ^2
end

function _metric(M::_Undirected{K, :binary, T}, ::typeof(ANND), i::Union{Nothing, Int}, ::Val{:delta}) where {K, T}
    rows = _map_rows((_, a) -> _undirected_node(M, a), Tuple{T, T}, _nclasses(M), _no_buffer)
    k, s² = first.(rows), last.(rows)
    return _per_node((M, a) -> _annd_node(M, a, k, s²), M, i)
end

# directed: X = S/k with S = Σ_j a_ij k_j and k the outdegrees (for `ANND_in`, the same with all links reversed)
@inline _orient(p::NTuple{4}, reversed::Bool) = reversed ? (p[2], p[1], p[3], p[4]) : p

function _annd_node(M::_Directed, a::Int, k::Vector{T}, s²::Vector{T}, reversed::Bool) where {T}
    kᵢ = k[a]
    iszero(kᵢ) && return zero(T), zero(T)
    U = _nclasses(M)
    w = _others(M, a)
    S = zero(T)
    @inbounds for c in 1:U
        w[c] == 0 && continue
        p = _orient(_dyad(M, a, c), reversed)
        S += w[c] * ((p[1] + p[3]) * (k[c] - (p[2] + p[3])) + p[3])
    end
    var = zero(T)
    @inbounds for c in 1:U
        w[c] == 0 && continue
        # the dyad (i,j): j contributes its links to other nodes, plus one if it links back to i
        p = _orient(_dyad(M, a, c), reversed)
        pij, pji = p[1] + p[3], p[2] + p[3]
        g = k[c] - pji - S / kᵢ
        var += w[c] * _dyad_variance(M, p, (g, zero(T), g + one(T), zero(T)), Val(:delta))
        # the dyads (j,l): each link that leaves j counts with weight a_ij
        var += w[c] * pij^2 * max(s²[c] - pji * (p[1] + p[4]), zero(T))
        if _correlated(M)
            cross = zero(T)
            for d in 1:U
                n = w[d] - (d == c)
                n <= 0 && continue
                q = _orient(_dyad(M, a, d), reversed)
                cross += n * (q[1] + q[3]) * _entries(M, c, d)[5]
            end
            var += w[c] * pij * cross
        end
    end
    return S / kᵢ, var / kᵢ^2
end

function _metric(M::_Directed{K, :binary, T}, X::Union{typeof(ANND_in), typeof(ANND_out)}, i::Union{Nothing, Int}, ::Val{:delta}) where {K, T}
    rows = _metric(M, X === ANND_in ? indegree : outdegree, nothing, Val(:delta))
    k, s² = zeros(T, _nclasses(M)), zeros(T, _nclasses(M))
    for (node, c) in enumerate(M.class)
        k[c], s²[c] = rows[node]
    end
    return _per_node((M, a) -> _annd_node(M, a, k, s², X === ANND_in), M, i)
end

# number of nodes per class, other than the one node in class a
function _others(M::_DyadMoments{T}, a::Int) where {T}
    w = T.(M.f)
    w[a] -= 1
    return w
end

# ---- undirected counts: wedges, triangles and squares ------------------------------------------------------------------
# means and variances of the entries between a node in class a and one in each class (zero for a pair that does not exist)
function _entry_row!(p::Vector{T}, v::Vector{T}, M::_Undirected, a::Int) where {T}
    @inbounds @simd ivdep for c in eachindex(p, v)
        p[c], v[c] = _entry(M, a, c)
    end
    if M.f[a] == 1
        p[a] = v[a] = zero(T)
    end
    return nothing
end

# W = Σ_i Σ_{j<l} a_ij a_il. A dyad (i,j) changes W by (k_i - a_ij) + (k_j - a_ij). The products v_ij v_il are the rest.
function _metric(M::_Undirected{K, :binary, T}, ::typeof(wedges), ::Nothing, method::_AnyMethod) where {K, T}
    U = _nclasses(M)
    node = _map_rows(Tuple{Tuple{T, T}, Tuple{T, T}}, U, _no_buffer) do _, a
        _undirected_node(M, a), _sum_others(M, a) do c
            p, v = _entry(M, a, c)
            p^2, v^2
        end
    end
    k = [n[1][1] for n in node]
    μ = sum(M.f[a] * (k[a]^2 - node[a][2][1]) / 2 for a in 1:U)
    var = _sum_pairs(M) do a, b
        p, v = _entry(M, a, b)
        v * (k[a] + k[b] - 2p)^2, zero(T)
    end[1]
    if method === Val(:exact)
        var += sum(M.f[a] * (node[a][1][2]^2 - node[a][2][2]) / 2 for a in 1:U)
    end
    return μ, var
end

# T = Σ_{i<j<k} a_ij a_jk a_ki. A dyad (i,j) changes T by Σ_k a_jk a_ki. The rest per triple is
# v_ij v_jk p_ki² (three times, once for every choice of two dyads) + v_ij v_jk v_ki.
function _metric(M::_Undirected{K, :binary, T}, ::typeof(triangles), ::Nothing, method::_AnyMethod) where {K, T}
    U = _nclasses(M)
    newbuffer() = (T.(M.f), ntuple(_ -> Vector{T}(undef, U), 4)...)
    exact = method === Val(:exact)
    return _sum_rows(Tuple{T, T}, U, newbuffer) do (w, pa, va, pb, vb), a
        acc = (zero(T), zero(T))
        _entry_row!(pa, va, M, a)
        w[a] -= 1
        for b in a:U
            n = _npairs(M.f, a, b)
            n == 0 && continue
            _entry_row!(pb, vb, M, b)
            w[b] -= 1
            D, V = zero(T), zero(T)
            @inbounds @simd for c in 1:U
                D += w[c] * pa[c] * pb[c]
                V += w[c] * va[c] * vb[c]
            end
            w[b] += 1
            p, v = pa[b], va[b]
            acc = _add(acc, (n * p * D / 3, n * (v * D^2 + (exact ? (p^2 + v / 3) * V : zero(T)))))
        end
        w[a] += 1
        acc
    end
end

# Squares without diagonals. A dyad (i,j) is a side of the cycles i-j-k-l, and a diagonal of the cycles i-k-j-l:
#   D_ij = Σ_{k≠l} a_jk a_kl a_li (1 - a_ik)(1 - a_jl)  -  Σ_{k<l} a_ik a_kj a_jl a_li (1 - a_kl).
# The time is O(U⁴) for U classes, so the matrix of the link probabilities between the classes costs nothing extra.
function _metric(M::_Undirected{K, :binary, T}, ::typeof(squares), ::Nothing, ::Val{:delta}) where {K, T}
    U = _nclasses(M)
    P, v = Matrix{T}(undef, U, U), Vector{T}(undef, U)
    for a in 1:U
        _entry_row!(v, similar(v), M, a)
        P[:, a] .= v
    end
    newbuffer() = (T.(M.f), ntuple(_ -> Vector{T}(undef, U), 4)...)
    return _sum_rows(Tuple{T, T}, U, newbuffer) do (w, u, t, s, column), a
        acc = (zero(T), zero(T))
        w[a] -= 1
        for b in a:U
            n = _npairs(M.f, a, b)
            n == 0 && continue
            w[b] -= 1
            side, diagonal = zero(T), zero(T)
            @inbounds for c in 1:U
                u[c] = w[c] * P[c, b] * (one(T) - P[c, a])
                t[c] = w[c] * P[c, a] * (one(T) - P[c, b])
                s[c] = w[c] * P[c, a] * P[c, b]
            end
            @inbounds for d in 1:U
                w[d] == 0 && continue
                x, y = zero(T), zero(T)
                @simd for c in 1:U
                    x += u[c] * P[c, d]
                    y += s[c] * (one(T) - P[c, d])
                end
                # k and l are two different nodes: remove one node of class d from the sum over k
                side += t[d] * (x - u[d] * P[d, d] / w[d])
                diagonal += s[d] * (y - s[d] * (one(T) - P[d, d]) / w[d]) / 2
            end
            w[b] += 1
            p = P[b, a]
            acc = _add(acc, (n * p * side / 4, n * p * (one(T) - p) * (side - diagonal)^2))
        end
        w[a] += 1
        acc
    end
end

# ---- directed 3-node motifs --------------------------------------------------------------------------------------------
# For each motif, the states (s₁, s₂, s₃) of the dyads (i,j), (j,k), (k,i) in which the three nodes form that motif. The
# ordered sum that defines the motif counts such a triple `_motif_symmetry[m]` times.
const _motif_configurations, _motif_symmetry = let
    reverse_state(s) = s == 1 ? 2 : s == 2 ? 1 : s
    rotations(s) = ((s[1], s[2], s[3]), (s[2], s[3], s[1]), (s[3], s[1], s[2]))
    # the same three nodes in the opposite order (i, k, j)
    mirror(s) = (reverse_state(s[3]), reverse_state(s[2]), reverse_state(s[1]))
    configurations = map(_motif_specs) do spec
        s = map(l -> _state_code[l], spec[1:3])
        Tuple(unique([rotations(s)..., rotations(mirror(s))...]))
    end
    configurations, map(c -> 6 ÷ length(c), configurations)
end

# distribution of the states of the dyads between a node in class a and one in each class
struct _DyadRow{T}
    p⭢::Vector{T}
    p⭠::Vector{T}
    p⭤::Vector{T}
    p∅::Vector{T}
end
_DyadRow{T}(n::Int) where {T} = _DyadRow{T}(ntuple(_ -> Vector{T}(undef, n), 4)...)

function _dyad_row!(row::_DyadRow{T}, M::_Directed, a::Int) where {T}
    p⭢, p⭠, p⭤, p∅ = row.p⭢, row.p⭠, row.p⭤, row.p∅
    @inbounds @simd ivdep for c in eachindex(p⭢, p⭠, p⭤, p∅)
        p⭢[c], p⭠[c], p⭤[c], p∅[c] = _dyad(M, a, c)
    end
    if M.f[a] == 1
        p⭢[a] = p⭠[a] = p⭤[a] = zero(T)
        p∅[a] = one(T)
    end
    return nothing
end

# For a dyad (i,j) with i in class a, j in class b and state distribution p, and for t(s, k) the probability that i, j, k
# form motif m given the state s of (i,j):
#   (Σ_k t(⭢,k), Σ_k t(⭠,k), Σ_k t(⭤,k), Σ_k t(∅,k)),   Σ_k (Σ_s p_s t(s,k)² - ⅔ (Σ_s p_s t(s,k))²)
# The loop is generated per motif, because each motif only needs a few of the 16 products of two states.
for m in 1:13
    state(row, s) = :($row.$((:p⭢, :p⭠, :p⭤, :p∅)[s])[c])
    # s₂ is the state of (j,k) seen from j, s₃ that of (k,i) seen from k: the row of i sees it reversed
    term(s) = begin
        products = [:($(state(:rb, s₂)) * $(state(:ra, s₃ == 1 ? 2 : s₃ == 2 ? 1 : s₃))) for (s₁, s₂, s₃) in _motif_configurations[m] if s₁ == s]
        isempty(products) ? :(zero(T)) : length(products) == 1 ? products[1] : Expr(:call, :+, products...)
    end
    @eval function _motif_row(::Val{$m}, ::Val{exact}, w::Vector{T}, ra::_DyadRow{T}, rb::_DyadRow{T}, p::NTuple{4, T}) where {T, exact}
        S₁ = S₂ = S₃ = S₄ = R = zero(T)
        @inbounds @simd for c in eachindex(w)
            t₁, t₂, t₃, t₄ = $(term(1)), $(term(2)), $(term(3)), $(term(4))
            S₁ += w[c] * t₁
            S₂ += w[c] * t₂
            S₃ += w[c] * t₃
            S₄ += w[c] * t₄
            if exact
                t̄ = p[1] * t₁ + p[2] * t₂ + p[3] * t₃ + p[4] * t₄
                R += w[c] * (p[1] * t₁^2 + p[2] * t₂^2 + p[3] * t₃^2 + p[4] * t₄^2 - 2 * t̄^2 / 3)
            end
        end
        return (S₁, S₂, S₃, S₄), R
    end
end

# mean and variance of the counts of the motifs `motifs` (a tuple of `Val`s)
function _motif_moments(M::_Directed{K, :binary, T}, motifs::NTuple{n, Any}, method::_AnyMethod) where {K, T, n}
    U = _nclasses(M)
    exact = Val(method === Val(:exact))
    newbuffer() = (T.(M.f), _DyadRow{T}(U), _DyadRow{T}(U))
    moments = _sum_rows(NTuple{n, Tuple{T, T}}, U, newbuffer) do (w, ra, rb), a
        acc = ntuple(_ -> (zero(T), zero(T)), Val(n))
        _dyad_row!(ra, M, a)
        w[a] -= 1
        for b in a:U
            npairs = _npairs(M.f, a, b)
            npairs == 0 && continue
            _dyad_row!(rb, M, b)
            w[b] -= 1
            p = @inbounds (ra.p⭢[b], ra.p⭠[b], ra.p⭤[b], ra.p∅[b])
            acc = map(acc, motifs) do (μ, v), motif
                S, R = _motif_row(motif, exact, w, ra, rb, p)
                # every triple has three dyads, so a sum over dyads and third nodes counts it three times
                S̄ = (p[1] * S[1] + p[2] * S[2] + p[3] * S[3] + p[4] * S[4]) / 3
                δ = _dyad_variance(M, p, S, method)
                μ + npairs * S̄, v + npairs * (exact === Val(true) ? δ + (S̄ - R) : δ)
            end
            w[b] += 1
        end
        w[a] += 1
        acc
    end
    return map(_ordered_count, moments, motifs)
end
_ordered_count((μ, v), ::Val{m}) where {m} = (_motif_symmetry[m] * μ, _motif_symmetry[m]^2 * v)

_metric(M::_Directed{K, :binary}, ::typeof(motifs), ::Nothing, method::_AnyMethod) where {K} = collect(_motif_moments(M, ntuple(Val, Val(13)), method))
for m in 1:13
    @eval _metric(M::_Directed{K, :binary}, ::typeof($(directed_graph_motif_function_names[m])), ::Nothing, method::_AnyMethod) where {K} = _motif_moments(M, (Val($m),), method)[1]
end


# ---- gradient supplied by the user -----------------------------------------------------------------------------------------
# The derivatives are converted to `T` before they are squared: the square of a large integer overflows without an error.
# The first-order variance over all dyads, with ∂(i,j) = ∂X/∂M[i,j] for the entry (i,j) of the matrix that `σₓ` uses
function _gradient_variance(M::_Undirected{K, L, T}, m::AbstractMaxEntropyModel, ∂::F, ::Nothing) where {K, L, T, F}
    var, n = zero(T), length(M.class)
    for i in 1:n, j in i+1:n
        var += _entry(M, M.class[i], M.class[j])[2] * (T(∂(i, j)) + T(∂(j, i)))^2   # w_ij and w_ji are the same variable
    end
    return var
end

function _gradient_variance(M::_Directed{K, L, T}, m::AbstractMaxEntropyModel, ∂::F, ::Nothing) where {K, L, T, F}
    var, n = zero(T), length(M.class)
    for i in 1:n, j in i+1:n
        _, _, v₁, v₂, c = _entries(M, M.class[i], M.class[j])
        ∂₁, ∂₂ = T(∂(i, j)), T(∂(j, i))
        var += v₁ * ∂₁^2 + v₂ * ∂₂^2 + 2 * c * ∂₁ * ∂₂
    end
    return var
end

# the bipartite models use the indices of the biadjacency matrix
function _gradient_variance(M::_Undirected{:BiCM, L, T}, m::BiCM, ∂::F, ::Nothing) where {L, T, F}
    var = zero(T)
    for (i, u) in enumerate(m.⊥nodes), (α, v) in enumerate(m.⊤nodes)
        var += _entry(M, M.class[u], M.class[v])[2] * T(∂(i, α))^2
    end
    return var
end

function _gradient_variance(M::_Directed{:DBiCM, L, T}, m::DBiCM, ∂::F, channel::Symbol) where {L, T, F}
    var = zero(T)
    # with both channels, the rows of the second one come after those of the first one, as in `σₓ`
    shift = channel === :both ? length(m.⊥nodes) : 0
    top, bottom = channel === :both ? (true, true) : (_channel_id(channel) === :plus, _channel_id(channel) === :minus)
    for (i, u) in enumerate(m.⊥nodes), (α, v) in enumerate(m.⊤nodes)
        _, _, v₁, v₂, _ = _entries(M, M.class[u], M.class[v])
        top && (var += v₁ * T(∂(i, α))^2)
        bottom && (var += v₂ * T(∂(i + shift, α))^2)
    end
    return var
end

# ---- public functions ------------------------------------------------------------------------------------------------------
_default_layer(::Function) = :binary
_default_layer(::_DyadWeight) = :weighted

const _UnipartiteOnly = Union{typeof(ANND), typeof(ANND_in), typeof(ANND_out), typeof(wedges), typeof(triangles), typeof(squares),
                              typeof(motifs), map(name -> typeof(getfield(@__MODULE__, name)), directed_graph_motif_function_names)...}

function _streaming_moments(m::AbstractMaxEntropyModel, X::Function, i::Union{Nothing, Int}, method::Symbol, layer::Symbol, channel::Union{Nothing, Symbol})
    method === :delta || method === :exact || throw(ArgumentError("Invalid method $(repr(method)), only :delta and :exact are accepted"))
    M = _select_channel(_moments(m, layer), m, X, channel)
    isnothing(i) || 1 <= i <= length(M.class) || throw(ArgumentError("There is no node $(i): the model has $(length(M.class)) nodes"))
    X isa _UnipartiteOnly && m isa Union{BiCM, DBiCM} && _no_kernel(M, X, i)
    return _metric(M, X, i, Val(method))
end

_select_channel(M::_DyadMoments, m, X, ::Nothing) = M
_select_channel(M::_DyadMoments, m, X, channel::Symbol) = throw(ArgumentError("The `channel` keyword is only available for the DBiCM"))
function _select_channel(M::_Directed{:DBiCM}, m, X, channel::Symbol)
    channel === :both && return M
    X === sum || throw(ArgumentError("`channel` can only be combined with `sum` or with a `gradient`: $(nameof(X)) needs both directions"))
    # without the parameters of the other direction, its links have probability zero
    top = _channel_id(channel) === :plus
    keep = M.par.bottom .== top   # the classes that send links in this channel
    return _Directed{:DBiCM, :binary}((x = M.par.x .* keep, y = M.par.y .* .!keep, bottom = M.par.bottom), M.f, M.class)
end

# everything that is not covered by a method above
_metric(M::_DyadMoments, X::Function, i, method) = _no_kernel(M, X, i)
_model_name(::Union{_Undirected{K}, _Directed{K}}) where {K} = K
_layer_name(::Union{_Undirected{K, L}, _Directed{K, L}}) where {K, L} = L

const _RatioOrSquares = Union{typeof(reciprocity), typeof(ANND), typeof(ANND_in), typeof(ANND_out), typeof(squares)}
function _metric(M::_DyadMoments, X::_RatioOrSquares, i, ::Val{:exact})
    # does `:delta` have a method of its own, or only the one for unknown metrics?
    which(_metric, Tuple{typeof(M), typeof(X), typeof(i), Val{:delta}}) == which(_metric, Tuple{_DyadMoments, Function, Any, Any}) && _no_kernel(M, X, i)
    throw(ArgumentError("There is no exact variance for `$(nameof(X))`: use `method=:delta` (first order) or `ensemble_zscores` (sampling)"))
end

function _no_kernel(M::_DyadMoments, X::Function, i)
    name = startswith(string(nameof(X)), "#") ? "this function" : "`$(nameof(X))`"
    what = isnothing(i) ? name : string(name, " of a single node")
    bipartite = _model_name(M) in (:BiCM, :DBiCM)
    hint = X === ANND && M isa _Directed && !bipartite && _layer_name(M) === :binary ? "Use `ANND_in` or `ANND_out` for a directed model. " :
           (X === V_motifs || X === Vn_motifs) && bipartite ? "Use `Vn_motifs`, `Vn_sigma` and `Vn_zscore` for this family. " :
           X isa _DyadWeight && _layer_name(M) === :binary ? "This metric needs weights, i.e., the weighted layer of a weighted model. " :
           _layer_name(M) === :weighted && !(X isa _DyadWeight) ? "In the weighted layer, only `sum` and the strengths have a closed form. " : ""
    throw(ArgumentError(string("No matrix-free formula for ", what, " in the ", _layer_name(M), " layer of the ", _model_name(M), ". ", hint,
        "Alternatives: supply the derivatives with the `gradient` keyword of `metric_sigma` (no matrices), use `σₓ` ",
        "(stored matrices and automatic differentiation) or `ensemble_zscores` (sampling).")))
end

_standard_deviation(m, var) = convert(precision(m), sqrt(max(var, zero(var))))
_expected_value(m, μ) = convert(precision(m), μ)

"""
    metric_mean(m::AbstractMaxEntropyModel, X::Function; layer=:binary)
    metric_mean(m::AbstractMaxEntropyModel, X::Function, i::Int; layer=:binary)

Expected value of the metric `X` under the model `m`, computed without the ``N×N`` matrices of the model: only its
parameters are needed, not `set_Ĝ!`. See [`metric_sigma`](@ref) for the available metrics, the arguments and the cost.

The result is the exact expected value, except for the two ratios ([`reciprocity`](@ref) and the `ANND` family). For
these it is the ratio of the expected values, which is an approximation. For the `ANND` in an undirected model it is equal to the
value of [`ANND`](@ref) on the expected adjacency matrix.

# Examples
```jldoctest metric_mean_docs
julia> model = UBCM(MaxEntropyGraphs.Graphs.smallgraph(:karate));

julia> solve_model!(model);

julia> round(metric_mean(model, triangles), digits=4)
52.8493

julia> round(metric_mean(model, degree, 1), digits=4)
16.0
```

See also: [`metric_sigma`](@ref), [`metric_zscore`](@ref)
"""
function metric_mean(m::AbstractMaxEntropyModel, X::Function, i::Union{Nothing, Int}=nothing; layer::Symbol=_default_layer(X), channel::Union{Nothing, Symbol}=nothing)
    res = _streaming_moments(m, X, i, :delta, layer, channel)
    return res isa AbstractVector ? [_expected_value(m, r[1]) for r in res] : _expected_value(m, res[1])
end

"""
    metric_sigma(m::AbstractMaxEntropyModel, X::Function; method=:delta, layer=:binary)
    metric_sigma(m::AbstractMaxEntropyModel, X::Function, i::Int; method=:delta, layer=:binary)
    metric_sigma(m::AbstractMaxEntropyModel; gradient::Function, layer=:binary)

Standard deviation of the metric `X` under the model `m`, computed without the ``N×N`` matrices of the model.

Where [`σₓ`](@ref) needs the matrices `m.Ĝ` and `m.σ` and differentiates `X` automatically, this function has a formula for
each supported metric and evaluates it from the parameters of the model. Nodes with the same constraints are
interchangeable, so the work depends on the number ``U`` of distinct constraint values rather than on the number of nodes
``N``. The memory is of order ``N`` (for `squares` of order ``U^2``).

# Metrics

| `X` | models | `:exact` | time |
|:--- |:--- |:--- |:--- |
| `sum` (sum of the matrix entries) | all, both layers | same as `:delta` | ``U^2`` |
| `degree` | all | same as `:delta` | ``U`` per node |
| `outdegree`, `indegree` | directed | same as `:delta` | ``U`` per node |
| `strength` | weighted | same as `:delta` | ``U`` per node |
| `outstrength`, `instrength` | directed weighted | same as `:delta` | ``U`` per node |
| `reciprocated_links` | directed | yes | ``U^2`` |
| `reciprocated_degree`, `nonreciprocated_outdegree`, `nonreciprocated_indegree` | directed | yes | ``U`` per node |
| `reciprocity` | directed | no | ``U^2`` |
| `ANND` | `UBCM`, `UECM`, `CReM` | no | ``U^2`` per node |
| `ANND_in`, `ANND_out` | `DBCM`, `RBCM`, `DECM`, `DCReM`, `CRWCM` | no | ``U^2`` per node |
| `wedges` | `UBCM`, `UECM`, `CReM` | yes | ``U^2`` |
| `triangles` | `UBCM`, `UECM`, `CReM` | yes | ``U^3`` |
| `squares` | `UBCM`, `UECM`, `CReM` | no | ``U^4`` |
| `M1`, …, `M13`, `motifs` | `DBCM`, `RBCM`, `DECM`, `DCReM`, `CRWCM` | yes | ``U^3`` |

The metrics with a value per node accept a node `i`. Without it, they return the values for all nodes. `motifs` returns the
values of the 13 motifs. The strengths, and `sum` with `layer=:weighted`, refer to the weights. All other metrics refer to the
links, also in a weighted model. In the weighted layer of the two-step models (`CReM`, `DCReM` and `CRWCM`) every node has its
own parameter, so there ``U = N``. For any other metric, use the `gradient` keyword, `σₓ` or [`ensemble_zscores`](@ref). The co-occurrence
motifs of the bipartite models have their own functions, see [`Vn_sigma`](@ref).

# Arguments
- `method`:
    - `:delta` (default): first order. The result is equal to that of `σₓ(m, X)` (for the `DBiCM`: with the same `channel`), with one
      exception: in the `RBCM` and the `CRWCM` the two directions of a dyad are correlated, and metrics that contain the product
      ``a_{ij}a_{ji}`` are linearised in the state of the dyad (link one way, the other way, both or none) instead of in the entries
      ``a_{ij}``. The result is then never larger than the exact one, whereas `σₓ` can be several times too small or too large.
    - `:exact`: the exact standard deviation. It is never smaller than the first-order result (for metrics other than ratios).
- `layer`: `:binary` or `:weighted`. The default follows from the metric.
- `gradient`: a function `(i, j) -> ∂X/∂M[i,j]` with the derivative of the metric with respect to the entry `(i, j)` of the
  expected matrix, for a metric that is not in the table. All entries count as separate variables, exactly as in `σₓ`: for an undirected
  model, the number of links `sum(A)/2` has gradient `1/2`. The result is that of `σₓ`. The time is of order ``N^2``. For the `BiCM` and the `DBiCM`, `(i, j)`
  are the indices of the biadjacency matrix. For the `DBiCM` without a `channel`, this is the stacked matrix `[B⁺; B⁻]`, so `i` runs to ``2N_⊥``.
- `channel`: only for the `DBiCM`, with `sum` or `gradient`: `:to_top`, `:to_bottom` or `:both` (default). With `:both`, the rows of the second
  channel follow those of the first one, as in `σₓ`. The default of `σₓ` is `:to_top`, so pass the same `channel` to both functions to compare them.

# Examples
```jldoctest metric_sigma_docs
julia> model = UBCM(MaxEntropyGraphs.Graphs.smallgraph(:karate));

julia> solve_model!(model);

julia> round(metric_sigma(model, triangles), digits=4)
12.7412

julia> round(metric_sigma(model, triangles, method=:exact), digits=4)
13.7124

julia> round(metric_sigma(model, gradient = (i, j) -> 1/2), digits=4) # number of links
7.0946
```

See also: [`metric_mean`](@ref), [`metric_zscore`](@ref), [`σₓ`](@ref)
"""
function metric_sigma(m::AbstractMaxEntropyModel, X::Function, i::Union{Nothing, Int}=nothing; method::Symbol=:delta, layer::Symbol=_default_layer(X), channel::Union{Nothing, Symbol}=nothing)
    res = _streaming_moments(m, X, i, method, layer, channel)
    return res isa AbstractVector ? [_standard_deviation(m, r[2]) for r in res] : _standard_deviation(m, res[2])
end

function metric_sigma(m::AbstractMaxEntropyModel; gradient::Function, layer::Symbol=:binary, channel::Union{Nothing, Symbol}=nothing)
    m isa DBiCM && isnothing(channel) && (channel = :both)
    m isa DBiCM || isnothing(channel) || throw(ArgumentError("The `channel` keyword is only available for the DBiCM"))
    return _standard_deviation(m, _gradient_variance(_moments(m, layer), m, gradient, channel))
end

"""
    metric_zscore(m::AbstractMaxEntropyModel, X::Function; method=:delta, layer=:binary)
    metric_zscore(m::AbstractMaxEntropyModel, X::Function, i::Int; method=:delta, layer=:binary)

z-score of the metric `X` of the observed network `m.G` under the model `m`: `(observed - metric_mean) / metric_sigma`, computed without
the ``N×N`` matrices of the model. See [`metric_sigma`](@ref) for the available metrics and the arguments.

A z-score only translates into a probability when the metric is close to normally distributed. This often fails for counts of
rare patterns; [`ensemble_zscores`](@ref) and an empirical p-value do not need that assumption. The parameters are fitted to
the same network, which also changes the distribution of the z-score: it is usually narrower than a standard normal distribution,
and its mean is not zero. The manual shows how to correct for this with a parametric bootstrap. For metrics that are fixed
by the constraints, such as the degrees, the z-score is zero up to the tolerance of the solver. It is `NaN` if the standard deviation
is zero, for example for the outdegree of a node without outgoing links.

# Examples
```jldoctest metric_zscore_docs
julia> model = DBCM(maspalomas());

julia> solve_model!(model);

julia> round(metric_zscore(model, M13, method=:exact), digits=3)
-0.244
```

See also: [`metric_mean`](@ref), [`metric_sigma`](@ref), [`ensemble_zscores`](@ref)
"""
function metric_zscore(m::AbstractMaxEntropyModel, X::Function, i::Union{Nothing, Int}=nothing; method::Symbol=:delta, layer::Symbol=_default_layer(X), channel::Union{Nothing, Symbol}=nothing)
    isnothing(m.G) && throw(ArgumentError("The model must hold an observed graph (m.G) to compute a z-score. Without one, use `metric_mean` and `metric_sigma`."))
    res = _streaming_moments(m, X, i, method, layer, channel)
    obs = _observed_metric(m, X, i, layer, channel)
    z(x, (μ, v)) = convert(precision(m), (x - μ) / sqrt(max(v, zero(v))))
    return res isa AbstractVector ? map(z, obs, res) : z(obs, res)
end

# ---- value of the metric in the observed network, from the graph ---------------------------------------------------------------
function _observed_metric(m, X::Function, i, layer::Symbol, channel)
    X === sum && return _observed_sum(m, layer, channel)
    G = layer === :weighted ? m.G : _binary_graph(m)
    if X isa _DyadWeight
        observed(dir) = isnothing(i) ? strength(G, dir=dir) : strength(G, i, dir=dir)
        # a directed model reads every link of an undirected graph in both directions
        return X === outstrength ? observed(:out) : X === instrength ? observed(:in) :
               _is_directed_model(m) ? observed(:out) .+ observed(:in) : observed(:both)
    end
    X === motifs && return [M(G) for M in (M1, M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13)]
    X isa _PerNode || return X(G)
    return isnothing(i) ? [_observed_node(X, G, j) for j in Graphs.vertices(G)] : _observed_node(X, G, i)
end
const _PerNode = Union{_DyadCount, typeof(ANND), typeof(ANND_in), typeof(ANND_out)}
_observed_node(X::Function, G, i::Int) = X(G, i)
# the package defines these for its models only, the methods for graphs have another name
_observed_node(::typeof(outdegree), G, i::Int) = Graphs.outdegree(G, i)
_observed_node(::typeof(indegree), G, i::Int) = Graphs.indegree(G, i)

function _observed_sum(m, layer::Symbol, channel)
    layer === :weighted && return sum(m.G.weights)
    G = _binary_graph(m)
    if m isa DBiCM && !isnothing(channel) && channel !== :both
        from_bottom = _channel_id(channel) === :plus
        return count(e -> m.is⊥[Graphs.src(e)] == from_bottom, Graphs.edges(G))
    end
    return Graphs.ne(G) * (m isa Union{UBCM, UECM, CReM} ? 2 : 1)
end

_is_directed_model(m) = m isa Union{DBCM, RBCM, DBiCM, DECM, DCReM, CRWCM}

# the links of the observed network, as an unweighted graph of the kind that the model describes
function _binary_graph(m)
    G = m.G
    directed = _is_directed_model(m)
    G isa (directed ? Graphs.SimpleDiGraph : Graphs.SimpleGraph) && return G
    B = directed ? Graphs.SimpleDiGraph(Graphs.nv(G)) : Graphs.SimpleGraph(Graphs.nv(G))
    for e in Graphs.edges(G)
        Graphs.src(e) == Graphs.dst(e) && continue
        Graphs.add_edge!(B, Graphs.src(e), Graphs.dst(e))
        directed && !Graphs.is_directed(G) && Graphs.add_edge!(B, Graphs.dst(e), Graphs.src(e))
    end
    return B
end
