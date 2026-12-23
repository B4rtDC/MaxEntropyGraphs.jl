########################################################################################################
# Moments of a single dyad, without N×N matrices
#
# Every model in this package treats dyads (unordered pairs of nodes) as independent, and the distribution of a dyad
# only depends on the parameters of its two nodes. Nodes with the same constraints have the same parameters, so they
# form a *class*: a sum over nodes becomes a sum over classes, weighted by the number of nodes in the class. The types
# below hold what is needed to evaluate the moments of a dyad for a pair of classes: the parameter vectors, the number
# of nodes per class and the class of every node. This takes O(N) memory; the matrices Ĝ and σ are not used.
#
# The kernels in `variance.jl` are written against this interface:
#   _Undirected : _entry(M, a, b)   -> (μ, v)             mean and variance of a_ij, with i in class a, j in class b
#   _Directed   : _dyad(M, a, b)    -> (p⭢, p⭠, p⭤, p∅)   distribution of the four states of the dyad (binary layer)
#                 _entries(M, a, b) -> (μᵢⱼ, μⱼᵢ, vᵢⱼ, vⱼᵢ, c)  means, variances and covariance of the two directions
#
# The bipartite models fit in the same scheme: a dyad within one layer never holds a link.
#
# The value for a pair (a, a) refers to two *different* nodes of the same class. When the class has a single node, that
# pair does not exist. The kernels skip it with a branch.
########################################################################################################

# `T` is the type of the numbers. It is a parameter, so that closures in the kernels know it at compile time.
abstract type _DyadMoments{T<:AbstractFloat} end

"""
    _Undirected{K, L}

Moments of the entries of an undirected model `K` in layer `L` (`:binary`), per pair of node classes.
"""
struct _Undirected{K, L, T, P<:NamedTuple} <: _DyadMoments{T}
    par::P
    f::Vector{Int}      # number of nodes in each class
    class::Vector{Int}  # class of each node
end

"""
    _Directed{K, L}

Moments of the dyads of a directed model `K` in layer `L` (`:binary`), per pair of node classes.
"""
struct _Directed{K, L, T, P<:NamedTuple} <: _DyadMoments{T}
    par::P
    f::Vector{Int}
    class::Vector{Int}
end

_Undirected{K, L}(par::P, f, class) where {K, L, P<:NamedTuple} = _Undirected{K, L, eltype(first(par)), P}(par, f, class)
_Directed{K, L}(par::P, f, class) where {K, L, P<:NamedTuple} = _Directed{K, L, eltype(first(par)), P}(par, f, class)

_nclasses(M::_DyadMoments) = length(M.f)

# The two directions of a dyad are correlated in the models that constrain reciprocity, and independent in the others
_correlated(::_Directed) = false
_correlated(::_Directed{:RBCM}) = true

# Sums run in (at least) double precision, also for a model with Float32 parameters: a running sum over N² small
# terms stops growing in single precision. `_params` does not copy a vector that has the right type already.
_params(x::AbstractVector{T}) where {T<:AbstractFloat} = convert(Vector{promote_type(T, Float64)}, x)

# ---- construction: one method per model, the only place where the untyped `m.status` is read -----------
_layer_error(m, layer) = throw(ArgumentError("$(nameof(typeof(m))) has no $(repr(layer)) layer, only links: use `layer=:binary` and a metric of the links"))

function _check_solved(m, flag::Symbol)
    m.status[flag]::Bool || throw(ArgumentError("The parameters must be computed for `m` first, see `solve_model!`"))
    return nothing
end

function _moments(m::UBCM, layer::Symbol)
    layer === :binary || _layer_error(m, layer)
    _check_solved(m, :params_computed)
    return _Undirected{:UBCM, :binary}((x = _params(m.xᵣ),), m.f, m.dᵣ_ind)
end

function _moments(m::DBCM, layer::Symbol)
    layer === :binary || _layer_error(m, layer)
    _check_solved(m, :params_computed)
    return _Directed{:DBCM, :binary}((x = _params(m.xᵣ), y = _params(m.yᵣ)), m.f, m.dᵣ_ind)
end

function _moments(m::RBCM, layer::Symbol)
    layer === :binary || _layer_error(m, layer)
    _check_solved(m, :params_computed)
    return _Directed{:RBCM, :binary}((x = _params(m.xᵣ), y = _params(m.yᵣ), z = _params(m.zᵣ)), m.f, m.dᵣ_ind)
end

function _moments(m::BiCM, layer::Symbol)
    layer === :binary || _layer_error(m, layer)
    _check_solved(m, :params_computed)
    # classes of the ⊥ layer first, then those of the ⊤ layer
    U⊥ = length(m.xᵣ)
    class = Vector{Int}(undef, length(m.is⊥))
    class[m.⊥nodes] .= m.d⊥ᵣ_ind
    class[m.⊤nodes] .= U⊥ .+ m.d⊤ᵣ_ind
    par = (x = _params(vcat(m.xᵣ, m.yᵣ)), bottom = vcat(trues(U⊥), falses(length(m.yᵣ))) |> Vector{Bool})
    return _Undirected{:BiCM, :binary}(par, vcat(m.f⊥, m.f⊤), class)
end

function _moments(m::DBiCM, layer::Symbol)
    layer === :binary || _layer_error(m, layer)
    _check_solved(m, :params_computed)
    # the two channels have their own classes, so a class of nodes is a combination (sending class, receiving class)
    class = Vector{Int}(undef, length(m.is⊥))
    label = Dict{Tuple{Bool, Int, Int}, Int}()
    f, T = Int[], promote_type(precision(m), Float64)
    x, y, bottom = T[], T[], Bool[]
    for (isb, nodes, out, in, xout, xin) in ((true,  m.⊥nodes, m.d⊥ᵣ_out_ind, m.d⊥ᵣ_in_ind, m.x⊥ᵣ_out, m.x⊥ᵣ_in),
                                             (false, m.⊤nodes, m.d⊤ᵣ_out_ind, m.d⊤ᵣ_in_ind, m.x⊤ᵣ_out, m.x⊤ᵣ_in))
        for (node, o, i) in zip(nodes, out, in)
            c = get!(label, (isb, o, i)) do
                push!(f, 0); push!(x, xout[o]); push!(y, xin[i]); push!(bottom, isb)
                length(f)
            end
            f[c] += 1
            class[node] = c
        end
    end
    return _Directed{:DBiCM, :binary}((x = x, y = y, bottom = bottom), f, class)
end

_moments(m::AbstractMaxEntropyModel, ::Symbol) =
    throw(ArgumentError("The $(nameof(typeof(m))) is not supported. Use `σₓ` (stored matrices) or `ensemble_zscores` (sampling) instead"))

# ---- undirected models: mean and variance of one entry --------------------------------------------------
@inline function _entry(M::_Undirected{K, :binary}, a::Int, b::Int) where {K}
    p = _link_probability(M, a, b)
    return p, p * (one(p) - p)
end

@inline function _link_probability(M::_Undirected, a::Int, b::Int)  # UBCM
    @inbounds v = M.par.x[a] * M.par.x[b]
    return v / (one(v) + v)
end

@inline function _link_probability(M::_Undirected{:BiCM}, a::Int, b::Int)
    @inbounds v = M.par.x[a] * M.par.x[b]
    @inbounds return ifelse(M.par.bottom[a] == M.par.bottom[b], zero(v), v / (one(v) + v))
end

# ---- directed models: distribution of the dyad states (binary layer) -------------------------------------
@inline function _dyad(M::_Directed{K, :binary}, a::Int, b::Int) where {K}
    p, q = _link_probabilities(M, a, b)
    o = one(p)
    return p * (o - q), (o - p) * q, p * q, (o - p) * (o - q)
end

@inline _dyad(M::_Directed{:RBCM, :binary}, a::Int, b::Int) = _reciprocal_dyad(M, a, b)
@inline function _reciprocal_dyad(M::_Directed, a::Int, b::Int)
    @inbounds xy = M.par.x[a] * M.par.y[b]
    @inbounds yx = M.par.x[b] * M.par.y[a]
    @inbounds zz = M.par.z[a] * M.par.z[b]
    o = one(xy)
    D = o + xy + yx + zz
    return xy / D, yx / D, zz / D, o / D
end

@inline function _link_probabilities(M::_Directed, a::Int, b::Int)  # DBCM
    @inbounds v = M.par.x[a] * M.par.y[b]
    @inbounds w = M.par.x[b] * M.par.y[a]
    return v / (one(v) + v), w / (one(w) + w)
end

@inline function _link_probabilities(M::_Directed{:DBiCM}, a::Int, b::Int)
    @inbounds v = M.par.x[a] * M.par.y[b]
    @inbounds w = M.par.x[b] * M.par.y[a]
    @inbounds same = M.par.bottom[a] == M.par.bottom[b]
    return ifelse(same, zero(v), v / (one(v) + v)), ifelse(same, zero(w), w / (one(w) + w))
end

# ---- directed models: means, variances and covariance of the two directions -------------------------------
@inline function _entries(M::_Directed{K, :binary}, a::Int, b::Int) where {K}
    p⭢, p⭠, p⭤, p∅ = _dyad(M, a, b)
    # Cov(a_ij, a_ji) = P(both) - P(i→j)P(j→i) = p⭤p∅ - p⭢p⭠, which is zero for independent directions
    c = _correlated(M) ? p⭤ * p∅ - p⭢ * p⭠ : zero(p⭢)
    return p⭢ + p⭤, p⭠ + p⭤, (p⭢ + p⭤) * (p⭠ + p∅), (p⭠ + p⭤) * (p⭢ + p∅), c
end
