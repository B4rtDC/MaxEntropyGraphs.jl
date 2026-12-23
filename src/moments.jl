########################################################################################################
# Moments of a single dyad, without N×N matrices
#
# Every model in this package treats dyads (unordered pairs of nodes) as independent, and the distribution of a dyad
# only depends on the parameters of its two nodes. Nodes with the same constraints have the same parameters, so they
# form a *class*: a sum over nodes becomes a sum over classes, weighted by the number of nodes in the class. The types
# below hold what is needed to evaluate the moments of a dyad for a pair of classes: the parameter vectors, the number
# of nodes per class and the class of every node. This takes O(N) memory; the matrices Ĝ, σ, Ŵ and σʷ are not used.
#
# The kernels in `variance.jl` are written against this interface:
#   _Undirected : _entry(M, a, b)   -> (μ, v)             mean and variance of a_ij (or w_ij), with i in class a, j in class b
#   _Directed   : _dyad(M, a, b)    -> (p⭢, p⭠, p⭤, p∅)   distribution of the four states of the dyad (binary layer)
#                 _entries(M, a, b) -> (μᵢⱼ, μⱼᵢ, vᵢⱼ, vⱼᵢ, c)  means, variances and covariance of the two directions
#
# The bipartite models fit in the same scheme: a dyad within one layer never holds a link.
#
# The value for a pair (a, a) refers to two *different* nodes of the same class. When the class has a single node, that
# pair does not exist, and the expression can be meaningless (in the UECM and the DECM the variance can be negative or
# infinite). The kernels must skip it with a branch, because multiplying it by a zero weight still gives a NaN.
########################################################################################################

# `T` is the type of the numbers. It is a parameter, so that closures in the kernels know it at compile time.
abstract type _DyadMoments{T<:AbstractFloat} end

"""
    _Undirected{K, L}

Moments of the entries of an undirected model `K` in layer `L` (`:binary` or `:weighted`), per pair of node classes.
"""
struct _Undirected{K, L, T, P<:NamedTuple} <: _DyadMoments{T}
    par::P
    f::Vector{Int}      # number of nodes in each class
    class::Vector{Int}  # class of each node
end

"""
    _Directed{K, L}

Moments of the dyads of a directed model `K` in layer `L` (`:binary` or `:weighted`), per pair of node classes.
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
_correlated(::_Directed{:CRWCM}) = true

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

function _moments(m::UECM, layer::Symbol)
    layer === :binary || layer === :weighted || _layer_error(m, layer)
    _check_solved(m, :params_computed)
    return _Undirected{:UECM, layer}((x = _params(m.xᵣ), y = _params(m.yᵣ)), m.f, m.dᵣ_ind)
end

function _moments(m::DECM, layer::Symbol)
    layer === :binary || layer === :weighted || _layer_error(m, layer)
    _check_solved(m, :params_computed)
    par = (x_out = _params(m.xᵣ_out), x_in = _params(m.xᵣ_in), y_out = _params(m.yᵣ_out), y_in = _params(m.yᵣ_in))
    return _Directed{:DECM, layer}(par, m.f, m.dᵣ_ind)
end

# In the two-step models the classes only exist in the binary layer: the weighted layer has its own parameter for every
# node, so there each node is a class.
_each_node(n::Int) = (ones(Int, n), collect(1:n))

function _moments(m::CReM, layer::Symbol)
    if layer === :binary
        _check_solved(m, :conditional_params_computed)
        return _Undirected{:CReM, :binary}((x = _params(m.xᵣ),), m.f, m.dᵣ_ind)
    elseif layer === :weighted
        _check_solved(m, :params_computed)
        return _Undirected{:CReM, :weighted}((x = _params(m.xᵣ[m.dᵣ_ind]), θ = _params(m.θ)), _each_node(length(m.dᵣ_ind))...)
    end
    _layer_error(m, layer)
end

function _moments(m::DCReM, layer::Symbol)
    if layer === :binary
        _check_solved(m, :conditional_params_computed)
        return _Directed{:DCReM, :binary}((x = _params(m.xᵣ), y = _params(m.yᵣ)), m.f, m.dᵣ_ind)
    elseif layer === :weighted
        _check_solved(m, :params_computed)
        n = length(m.dᵣ_ind)
        par = (x = _params(m.xᵣ[m.dᵣ_ind]), y = _params(m.yᵣ[m.dᵣ_ind]), θ_out = _params(m.θ[1:n]), θ_in = _params(m.θ[n+1:2n]))
        return _Directed{:DCReM, :weighted}(par, _each_node(n)...)
    end
    _layer_error(m, layer)
end

function _moments(m::CRWCM, layer::Symbol)
    if layer === :binary
        _check_solved(m, :conditional_params_computed)
        return _Directed{:CRWCM, :binary}((x = _params(m.xᵣ), y = _params(m.yᵣ), z = _params(m.zᵣ)), m.f, m.dᵣ_ind)
    elseif layer === :weighted
        _check_solved(m, :params_computed)
        n = length(m.dᵣ_ind)
        par = (x = _params(m.xᵣ[m.dᵣ_ind]), y = _params(m.yᵣ[m.dᵣ_ind]), z = _params(m.zᵣ[m.dᵣ_ind]),
               θ_out = _params(m.θ[1:n]), θ_in = _params(m.θ[n+1:2n]),
               θ_rec_out = _params(m.θ[2n+1:3n]), θ_rec_in = _params(m.θ[3n+1:4n]))
        return _Directed{:CRWCM, :weighted}(par, _each_node(n)...)
    end
    _layer_error(m, layer)
end

# ---- undirected models: mean and variance of one entry --------------------------------------------------
@inline function _entry(M::_Undirected{K, :binary}, a::Int, b::Int) where {K}
    p = _link_probability(M, a, b)
    return p, p * (one(p) - p)
end

@inline function _link_probability(M::_Undirected, a::Int, b::Int)  # UBCM, CReM
    @inbounds v = M.par.x[a] * M.par.x[b]
    return v / (one(v) + v)
end

@inline function _link_probability(M::_Undirected{:BiCM}, a::Int, b::Int)
    @inbounds v = M.par.x[a] * M.par.x[b]
    @inbounds return ifelse(M.par.bottom[a] == M.par.bottom[b], zero(v), v / (one(v) + v))
end

@inline function _link_probability(M::_Undirected{:UECM}, a::Int, b::Int)
    @inbounds yy = M.par.y[a] * M.par.y[b]
    @inbounds xxyy = M.par.x[a] * M.par.x[b] * yy
    return xxyy / (one(yy) - yy + xxyy)
end

@inline function _entry(M::_Undirected{:UECM, :weighted}, a::Int, b::Int)
    @inbounds yy = M.par.y[a] * M.par.y[b]
    return _geometric_moments(_link_probability(M, a, b), yy)
end

@inline function _entry(M::_Undirected{:CReM, :weighted}, a::Int, b::Int)
    @inbounds return _exponential_moments(_link_probability(M, a, b), M.par.θ[a] + M.par.θ[b])
end

# weight = (link present with probability p) × (geometric weight 1, 2, … with ratio yy)
@inline function _geometric_moments(p, yy)
    q = one(yy) - yy
    return p / q, p * (one(yy) + yy - p) / q^2
end

# weight = (link present with probability p) × (exponential weight with rate r)
@inline _exponential_moments(p, r) = (p / r, p * (2 - p) / r^2)

# ---- directed models: distribution of the dyad states (binary layer) -------------------------------------
@inline function _dyad(M::_Directed{K, :binary}, a::Int, b::Int) where {K}
    p, q = _link_probabilities(M, a, b)
    o = one(p)
    return p * (o - q), (o - p) * q, p * q, (o - p) * (o - q)
end

@inline _dyad(M::_Directed{:RBCM, :binary}, a::Int, b::Int) = _reciprocal_dyad(M, a, b)
@inline _dyad(M::_Directed{:CRWCM, :binary}, a::Int, b::Int) = _reciprocal_dyad(M, a, b)
@inline function _reciprocal_dyad(M::_Directed, a::Int, b::Int)
    @inbounds xy = M.par.x[a] * M.par.y[b]
    @inbounds yx = M.par.x[b] * M.par.y[a]
    @inbounds zz = M.par.z[a] * M.par.z[b]
    o = one(xy)
    D = o + xy + yx + zz
    return xy / D, yx / D, zz / D, o / D
end

@inline function _link_probabilities(M::_Directed, a::Int, b::Int)  # DBCM, DCReM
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

@inline function _link_probabilities(M::_Directed{:DECM}, a::Int, b::Int)
    return _decm_moments(M, a, b)[1], _decm_moments(M, b, a)[1]
end

# link probability from class a to class b, and the ratio of its geometric weight
@inline function _decm_moments(M::_Directed{:DECM}, a::Int, b::Int)
    @inbounds yy = M.par.y_out[a] * M.par.y_in[b]
    @inbounds xxyy = M.par.x_out[a] * M.par.x_in[b] * yy
    return xxyy / (one(yy) - yy + xxyy), yy
end

# ---- directed models: means, variances and covariance of the two directions -------------------------------
@inline function _entries(M::_Directed{K, :binary}, a::Int, b::Int) where {K}
    p⭢, p⭠, p⭤, p∅ = _dyad(M, a, b)
    # Cov(a_ij, a_ji) = P(both) - P(i→j)P(j→i) = p⭤p∅ - p⭢p⭠, which is zero for independent directions
    c = _correlated(M) ? p⭤ * p∅ - p⭢ * p⭠ : zero(p⭢)
    return p⭢ + p⭤, p⭠ + p⭤, (p⭢ + p⭤) * (p⭠ + p∅), (p⭠ + p⭤) * (p⭢ + p∅), c
end

@inline function _entries(M::_Directed{:DECM, :weighted}, a::Int, b::Int)
    μ₁, v₁ = _geometric_moments(_decm_moments(M, a, b)...)
    μ₂, v₂ = _geometric_moments(_decm_moments(M, b, a)...)
    return μ₁, μ₂, v₁, v₂, zero(μ₁)
end

@inline function _entries(M::_Directed{:DCReM, :weighted}, a::Int, b::Int)
    p, q = _link_probabilities(M, a, b)
    @inbounds μ₁, v₁ = _exponential_moments(p, M.par.θ_out[a] + M.par.θ_in[b])
    @inbounds μ₂, v₂ = _exponential_moments(q, M.par.θ_out[b] + M.par.θ_in[a])
    return μ₁, μ₂, v₁, v₂, zero(μ₁)
end

@inline function _entries(M::_Directed{:CRWCM, :weighted}, a::Int, b::Int)
    p⭢, p⭠, p⭤, _ = _reciprocal_dyad(M, a, b)
    o = one(p⭢)
    # mean weight given the state of the dyad. The rate of a block without links is arbitrary, hence the guards.
    @inbounds t⭢  = iszero(p⭢) ? zero(o) : o / (M.par.θ_out[a] + M.par.θ_in[b])
    @inbounds t⭠  = iszero(p⭠) ? zero(o) : o / (M.par.θ_out[b] + M.par.θ_in[a])
    @inbounds t⭤₁ = iszero(p⭤) ? zero(o) : o / (M.par.θ_rec_out[a] + M.par.θ_rec_in[b])
    @inbounds t⭤₂ = iszero(p⭤) ? zero(o) : o / (M.par.θ_rec_out[b] + M.par.θ_rec_in[a])
    μ₁, μ₂ = p⭢ * t⭢ + p⭤ * t⭤₁, p⭠ * t⭠ + p⭤ * t⭤₂
    return μ₁, μ₂, 2 * (p⭢ * t⭢^2 + p⭤ * t⭤₁^2) - μ₁^2, 2 * (p⭠ * t⭠^2 + p⭤ * t⭤₂^2) - μ₂^2, p⭤ * t⭤₁ * t⭤₂ - μ₁ * μ₂
end
