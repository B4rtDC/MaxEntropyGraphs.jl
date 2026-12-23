
"""
    UECM

Maximum entropy model for the Undirected Enhanced Configuration Model (UECM).

The object holds the maximum likelihood parameters of the model (θ = [α; β]), the expected adjacency matrix (Ĝ),
and the standard deviation of the elements of the adjacency matrix (σ).

The UECM constrains both the degree sequence and the (integer) strength sequence of an undirected weighted network.

Note: this requires that the weights only assume (non-negative) integer values.
"""
mutable struct UECM{T<:Union{Graphs.AbstractGraph, Nothing}, N<:Real} <: AbstractMaxEntropyModel
    "Graph type, can be any subtype of AbstractGraph, but will be converted to SimpleWeightedGraph for the computation" # can also be empty
    const G::T
    "Maximum likelihood parameters for reduced model"
    const θᵣ::Vector{N}
    "Exponentiated maximum likelihood parameters for reduced model ( xᵢ = exp(-αᵢ) )"
    const xᵣ::Vector{N}
    "Exponentiated maximum likelihood parameters for reduced model ( yᵢ = exp(-βᵢ) )"
    const yᵣ::Vector{N}
    "Degree sequence of the graph" # evaluate usefulness of this field later on
    const d::Vector{Int}
    "Reduced degree sequence of the graph"
    const dᵣ::Vector{Int}
    "Strength sequence of the graph"
    const s::Vector{Int}
    "Reduced strength sequence of the graph"
    const sᵣ::Vector{Int}
    "Frequency of each (degree, strength) pair in the graph"
    const f::Vector{Int}
    "Index of the first node of each class of the reduced sequence (gives the reduced sequence from the full one)"
    const d_ind::Vector{Int}
    "Class of each node (gives the full sequence from the reduced one)"
    const dᵣ_ind::Vector{Int}
    "Non-zero constraints"
    const nz::Vector{Int}
    "Expected adjacency matrix" # not always computed/required
    Ĝ::Union{Nothing, Matrix{N}}
    "Entry-wise standard deviation of the adjacency matrix" # not always computed/required
    σ::Union{Nothing, Matrix{N}}
    "Expected weighted adjacency matrix" # not always computed/required
    Ŵ::Union{Nothing, Matrix{N}}
    "Standard deviation of the expected weighted adjacency matrix" # not always computed/required
    σʷ::Union{Nothing, Matrix{N}}
    "Status indicators: parameters computed, expected adjacency matrix computed, standard deviation computed, etc."
    const status::Dict{Symbol, Any}
    "Function used to computed the log-likelihood of the (reduced) model"
    fun::Union{Nothing, Function}
end

Base.show(io::IO, m::UECM{T,N}) where {T,N} = print(io, """UECM{$(T), $(N)} ($(m.status[:N]) vertices, $(m.status[:d_unique]) unique {degree,strength} pairs, $(@sprintf("%.2f", m.status[:cᵣ])) compression ratio)""")

"""Return the reduced number of {degree, strength} pairs in the UECM network"""
Base.length(m::UECM) = length(m.dᵣ)



"""
    UECM(G::T; d::Vector, s::Vector, precision::Type{<:AbstractFloat}=Float64, kwargs...) where {T}

Constructor function for the `UECM` type.

By default and depending on the graph type `T`, the definition of degree from ``Graphs.jl`` and strength from ``SimpleWeightedGraphs`` is applied.
If you want to use a different definition of degree or strength, you can pass the vectors as keyword arguments.

If you want to generate a model directly from a degree and strength sequence without an underlying graph you can simply pass them as keyword arguments (`d` and `s`).
If you want to work from an adjacency/weight matrix, or edge list, you can use the (weighted) graph constructors from the ``JuliaGraphs`` ecosystem.

The strength sequence must be integer-valued (the UECM is defined for non-negative integer weights).

# Examples
```jldoctest UECM_creation
# generating a model from a weighted graph (here: the symmetrised rhesus macaques network)
julia> G = MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedGraph(MaxEntropyGraphs.rhesus_macaques());

julia> model = UECM(G)
UECM{SimpleWeightedGraphs.SimpleWeightedGraph{Int64, Float64}, Float64} (16 vertices, 16 unique {degree,strength} pairs, 1.00 compression ratio)

```
```jldoctest UECM_creation
# generating a model directly from a degree and strength sequence
julia> model = UECM(d=[1, 2, 2, 1], s=[3, 5, 4, 2])
UECM{Nothing, Float64} (4 vertices, 4 unique {degree,strength} pairs, 1.00 compression ratio)

```
```jldoctest UECM_creation
# generating a model with a different precision
julia> model = UECM(d=[1, 2, 2, 1], s=[3, 5, 4, 2], precision=Float32);

julia> MaxEntropyGraphs.precision(model)
Float32

```

The degree is taken from `Graphs.degree` and the strength from `MaxEntropyGraphs.strength` (the
`SimpleWeightedGraphs` weighted-degree).
"""
function UECM(G::T; d::Union{Nothing, Vector}=nothing, s::Union{Nothing, Vector}=nothing, precision::Type{<:AbstractFloat}=Float64, kwargs...) where {T}
    T <: Union{Graphs.AbstractGraph, Nothing} ? nothing : throw(TypeError(:UECM, "G must be a subtype of AbstractGraph or Nothing", Union{Graphs.AbstractGraph, Nothing}, T))
    # coherence checks
    if T <: Graphs.AbstractGraph # Graph specific checks
        if Graphs.is_directed(G)
            # The weights of i → j and j → i can be combined in several ways (sum, mean, maximum), and the
            # degrees and strengths must follow from the SAME choice. `Graphs.degree` and `strength` would mix
            # two different ones, so the choice is left to the user.
            (isnothing(d) || isnothing(s)) && throw(ArgumentError("The UECM model is undirected and cannot derive the degrees and strengths of a directed graph, because it does not know how to combine the weights of i → j and j → i. Pass an undirected graph, for example `SimpleWeightedGraph(A + transpose(A))` with `A` the weight matrix, or pass both `d` and `s`."))
            @warn "The graph is directed, the UECM model is undirected, the directional information will be lost"
        end

        Graphs.nv(G) == 0 ? throw(ArgumentError("The graph is empty")) : nothing
        Graphs.nv(G) == 1 ? throw(ArgumentError("The graph has only one vertex")) : nothing

        # no model can represent a self-loop, so drop them BEFORE deriving the constraints
        G = _strip_self_loops(G, :UECM, any(!isnothing, (d, s)))
        d = isnothing(d) ? Graphs.degree(G) : d
        s = isnothing(s) ? strength(G) : s

        Graphs.nv(G) != length(d) ? throw(DimensionMismatch("The number of vertices in the graph ($(Graphs.nv(G))) and the length of the degree sequence ($(length(d))) do not match")) : nothing
        Graphs.nv(G) != length(s) ? throw(DimensionMismatch("The number of vertices in the graph ($(Graphs.nv(G))) and the length of the strength sequence ($(length(s))) do not match")) : nothing
        length(d) != length(s) ? throw(DimensionMismatch("The dimensions of the degree ($(length(d))) and the strength sequence ($(length(s))) do not match")) : nothing
    end

    any(isnothing, (d, s)) && throw(_missing_sequence_error(:UECM, "`d` and `s`"))
    # coherence checks specific to the degree/strength sequence
    if any(iszero, d)
        @warn "The graph has vertices with zero degree, this may lead to convergence issues."
    end

    if any(iszero, s)
        @warn "The graph has vertices with zero strength, this may lead to convergence issues."
    end
    any(!isinteger, d) ? throw(DomainError("Some of the degree values are not integers, this is not allowed")) : nothing
    any(!isinteger, s) ? throw(DomainError("Some of the strength values are not integers, this is not allowed")) : nothing
    length(d) == 0 ? throw(ArgumentError("The degree sequence is empty")) : nothing
    length(d) == 1 ? throw(ArgumentError("The degree sequence has only one degree")) : nothing
    length(d) != length(s) ? throw(DimensionMismatch("The dimensions of the degree ($(length(d))) and the strength sequence ($(length(s))) do not match")) : nothing
    maximum(d) >= length(d) ? throw(DomainError("The maximum degree in the graph is greater or equal to the number of vertices, this is not allowed")) : nothing

    # field generation
    dsᵣ, d_ind , dᵣ_ind, f = np_unique_clone(collect(zip(d, s)), sorted=true)
    dᵣ = Int.([d[1] for d in dsᵣ])
    sᵣ = Int.([d[2] for d in dsᵣ])
    θᵣ = Vector{precision}(undef, 2*length(dᵣ))
    xᵣ = Vector{precision}(undef, length(dᵣ))
    yᵣ = Vector{precision}(undef, length(dᵣ))
    nz = findall(!iszero, dᵣ)
    status = Dict(  :params_computed=>false,        # are the parameters computed?
                    :G_computed=>false,             # is the expected adjacency matrix computed and stored?
                    :σ_computed=>false,             # is the standard deviation computed and stored?
                    :W_computed=>false,             # is the expected weighted adjacency matrix computed and stored?
                    :σʷ_computed=>false,            # is the weight standard deviation computed and stored?
                    :cᵣ => length(dᵣ)/length(d),    # compression ratio of the reduced model
                    :d_unique => length(dᵣ),        # number of unique {degree,strength} pairs in the reduced model
                    :N => length(d)                 # number of vertices in the original graph
                )

    return UECM{T,precision}(G, θᵣ, xᵣ, yᵣ, Int.(d), dᵣ, Int.(s), sᵣ, f, d_ind, dᵣ_ind, nz, nothing, nothing, nothing, nothing, status, nothing)
end

UECM(;d::Vector, s::Vector, precision::Type{<:AbstractFloat}=Float64, kwargs...) = UECM(nothing, d=d, s=s, precision=precision, kwargs...)



"""
    L_UECM_reduced(θ::Vector, d::Vector, s::Vector, F::Vector, n::Int=length(d))

Compute the log-likelihood of the reduced UECM model using the exponential formulation in order to maintain convexity.

# Arguments
- `θ`: the maximum likelihood parameters of the model (`θ = [α; β]`)
- `d`: the reduced degree sequence
- `s`: the reduced strength sequence
- `F`: the frequency of each `(degree, strength)` pair
- `n`: the number of unique `(degree, strength)` pairs (defaults to `length(d)`)

The function is numerically stabilised (`expm1`/`log1p`) so that the `1 - exp(-βᵢ-βⱼ)` denominator does not
suffer from catastrophic cancellation, and stays automatic-differentiation friendly.

# Examples
```jldoctest
julia> θ = [1.0, 2.0, 3.0, 4.0, 1.5, 2.5];

julia> d = [1, 2, 1]; s = [2, 3, 1]; F = [1, 1, 1];

julia> L_UECM_reduced(θ, d, s, F);

```
"""
function L_UECM_reduced(θ::AbstractVector, d::Vector, s::Vector, F::Vector, n::Int=length(d))
    # split the parameters
    α = @view θ[1:n]
    β = @view θ[n+1:end]
    # initiate
    res = zero(eltype(θ))
    # compute
    for i in eachindex(d)
        @inbounds αᵢ = α[i]; βᵢ = β[i]; Fᵢ = F[i]
        @inbounds res -= Fᵢ * (_linear_term(d[i], αᵢ) + _linear_term(s[i], βᵢ))
        # off-diagonal pairs (j < i): weight Fᵢ·F[j]
        acc = zero(eltype(θ))
        @inbounds for j in 1:i-1
            c1    = exp(-αᵢ - α[j])
            c2    = exp(-βᵢ - β[j])
            om_c2 = -expm1(-(βᵢ + β[j]))                # == 1 - c2, computed without cancellation
            # the UECM is only defined for yᵢyⱼ < 1 (i.e. om_c2 > 0). Returning NaN for the whole
            # out-of-domain region (om_c2 ≤ 0) makes the line search reject those steps, instead of
            # letting the optimiser escape to β → -∞ where the objective is spuriously unbounded.
            acc  += F[j] * (om_c2 > zero(om_c2) ? log1p(c1 * c2 / om_c2) : oftype(c1, NaN))
        end
        res -= Fᵢ * acc
        # diagonal self-pairs (within class i): Fᵢ·(Fᵢ-1)/2 pairs.
        # A SINGLETON class (Fᵢ == 1) has no same-class pair, so it carries no domain constraint on its
        # own βᵢ either — and the term must be SKIPPED rather than multiplied by its zero weight: the
        # out-of-domain branch below returns NaN, and `0 * NaN == NaN` would poison the whole sum, making
        # `L` non-finite on part of its own domain. (`L_DECM_reduced` already guards this way.)
        if Fᵢ > 1
            @inbounds begin
                c1    = exp(-2αᵢ)
                c2    = exp(-2βᵢ)
                om_c2 = -expm1(-2βᵢ)
                contrib = om_c2 > zero(om_c2) ? log1p(c1 * c2 / om_c2) : oftype(c1, NaN)
                res  -= Fᵢ * (Fᵢ - 1) * contrib * 0.5
            end
        end
    end

    return res
end

"""
    L_UECM_reduced(m::UECM)

Return the log-likelihood of the UECM model `m` based on the computed maximum likelihood parameters.

See also [`L_UECM_reduced(::AbstractVector, ::Vector, ::Vector, ::Vector)`](@ref)
"""
function L_UECM_reduced(m::UECM)
    if m.status[:params_computed]
        return L_UECM_reduced(m.θᵣ, m.dᵣ, m.sᵣ, m.f, m.status[:d_unique])
    else
        throw(ArgumentError("The parameters have not been computed yet"))
    end
end


"""
    ∇L_UECM_reduced!(∇L::AbstractVector, θ::AbstractVector, d::Vector, s::Vector, F::Vector, x::AbstractVector, y::AbstractVector, n=length(θ)÷2)

Compute the gradient of the log-likelihood of the reduced UECM model in a non-allocating manner.
The pre-allocated buffers `x` (`xᵢ = exp(-αᵢ)`) and `y` (`yᵢ = exp(-βᵢ)`) and the gradient `∇L` are updated in place.

The inner loop is branch-free (the diagonal correction is folded into the multiplier `F[j] - (i==j)`) so that it
vectorises (`@simd`).

See also [`∇L_UECM_reduced_minus!`](@ref).
"""
function ∇L_UECM_reduced!(∇L::AbstractVector, θ::AbstractVector, d::Vector, s::Vector, F::Vector, x::AbstractVector, y::AbstractVector, n=length(θ)÷2)
    α = @view θ[1:n]
    β = @view θ[n+1:end]
    @inbounds @simd for i in eachindex(α) # to avoid the allocation of exp.(-θ)
        x[i] = exp(-α[i])
        y[i] = exp(-β[i])
    end

    for i in eachindex(α)
        @inbounds xᵢ = x[i]
        @inbounds yᵢ = y[i]
        accα = zero(eltype(∇L))
        accβ = zero(eltype(∇L))
        @inbounds @simd for j in eachindex(α)
            c1    = xᵢ * x[j]
            c2    = yᵢ * y[j]
            denom = 1 + c1 * c2 - c2
            p     = (c1 * c2) / denom
            w     = F[j] - (i == j)                     # (F[j]-1) on the diagonal, F[j] elsewhere
            accα += p * w
            accβ += (p / (1 - c2)) * w
        end
        @inbounds ∇L[i]   = -F[i] * d[i] + F[i] * accα
        @inbounds ∇L[i+n] = -F[i] * s[i] + F[i] * accβ
    end

    return ∇L
end


"""
    ∇L_UECM_reduced_minus!(args...)

Compute minus the gradient of the log-likelihood of the reduced UECM model (used for the minimisation carried out by
`Optimization.jl`). Non-allocating: updates the pre-allocated buffers `x`, `y` and `∇L` in place.

See also [`∇L_UECM_reduced!`](@ref).
"""
function ∇L_UECM_reduced_minus!(∇L::AbstractVector, θ::AbstractVector, d::Vector, s::Vector, F::Vector, x::AbstractVector, y::AbstractVector, n=length(θ)÷2)
    α = @view θ[1:n]
    β = @view θ[n+1:end]
    @inbounds @simd for i in eachindex(α) # to avoid the allocation of exp.(-θ)
        x[i] = exp(-α[i])
        y[i] = exp(-β[i])
    end

    for i in eachindex(α)
        @inbounds xᵢ = x[i]
        @inbounds yᵢ = y[i]
        accα = zero(eltype(∇L))
        accβ = zero(eltype(∇L))
        @inbounds for j in eachindex(α)
            w     = F[j] - (i == j)
            iszero(w) && continue                 # singleton diagonal: no pair exists, and `1 - c2` may
                                                  # be ≤ 0 there, so `Inf * 0` must not be formed
            c1    = xᵢ * x[j]
            c2    = yᵢ * y[j]
            denom = 1 + c1 * c2 - c2
            p     = (c1 * c2) / denom
            accα += p * w
            accβ += (p / (1 - c2)) * w
        end
        @inbounds ∇L[i]   = F[i] * d[i] - F[i] * accα
        @inbounds ∇L[i+n] = F[i] * s[i] - F[i] * accβ
    end

    return ∇L
end


"""
    UECM_reduced_iter!(θ, d, s, F, x, y, G, nz, n=length(θ)÷2)

Compute the next fixed-point iteration for the reduced UECM model. The pre-allocated buffers `x`, `y` and `G` are
updated in place. Only the non-zero constraints `nz` are iterated.

**Note**: the fixed-point recipe is unstable for the UECM; `:BFGS`/`:Newton` are preferred (see [`solve_model!`](@ref)).
"""
function UECM_reduced_iter!(θ::AbstractVector, d::Vector, s::Vector, F::Vector, x::AbstractVector, y::AbstractVector, G::AbstractVector, nz::Vector, n=length(θ)÷2)
    α = @view θ[1:n]
    β = @view θ[n+1:end]
    @inbounds @simd for i in eachindex(α) # to avoid the allocation of exp.(-θ)
        x[i] = exp(-α[i])
        y[i] = exp(-β[i])
    end

    # compute
    for i in nz
        @inbounds xᵢ = x[i]
        @inbounds yᵢ = y[i]
        accα = zero(eltype(θ))
        accβ = zero(eltype(θ))
        @inbounds for j in nz
            c1    = xᵢ * x[j]
            c2    = yᵢ * y[j]
            denom = 1 + c1 * c2 - c2
            wj    = F[j] - (i == j)
            accα += (x[j] * c2) / denom * wj
            accβ += (c1 * y[j]) / ((1 - c2) * denom) * wj
        end
        @inbounds G[i]   = F[i] * accα
        @inbounds G[i+n] = F[i] * accβ
    end

    for i in nz
        @inbounds G[i]   = - log_nan(F[i] * d[i] / G[i])
        @inbounds G[i+n] = - log_nan(F[i] * s[i] / G[i+n])
    end

    for i in eachindex(G)
        @inbounds if iszero(G[i])
            G[i] = 1e8
        end
    end

    return G
end


"""
    _uecm_pair_k(i, u, x, y, F, live)

`(⟨kᵢ⟩, ∂⟨kᵢ⟩/∂xᵢ)` of the reduced UECM as a function of `xᵢ = u` alone, every other parameter frozen.
Only live classes contribute; a zero-weight pair is skipped rather than multiplied by its zero weight.
"""
@inline function _uecm_pair_k(i::Int, u::N, x::AbstractVector, y::AbstractVector, F::Vector, live::AbstractVector{Int}) where {N<:Real}
    val = zero(N); der = zero(N); yᵢ = y[i]
    @inbounds for j in live
        w = F[j] - (i == j); iszero(w) && continue
        if j == i                                    # same-class pair: BOTH factors are xᵢ
            t = yᵢ*yᵢ; den = one(N) - t + u*u*t
            val += w * u*u*t/den
            der += w * 2*u*t*(one(N) - t)/(den*den)
        else
            t = yᵢ*y[j]; c = x[j]*t; d₀ = one(N) - t; den = d₀ + c*u
            val += w * c*u/den
            der += w * c*d₀/(den*den)
        end
    end
    return (val, der)
end

"""
    _uecm_pair_s(i, v, x, y, F, live)

`(⟨sᵢ⟩, ∂⟨sᵢ⟩/∂yᵢ)` of the reduced UECM as a function of `yᵢ = v` alone, every other parameter frozen.
"""
@inline function _uecm_pair_s(i::Int, v::N, x::AbstractVector, y::AbstractVector, F::Vector, live::AbstractVector{Int}) where {N<:Real}
    val = zero(N); der = zero(N); xᵢ = x[i]
    @inbounds for j in live
        w = F[j] - (i == j); iszero(w) && continue
        g = (j == i) ? xᵢ*xᵢ : xᵢ*x[j]
        t, dtdv = (j == i) ? (v*v, 2v) : (v*y[j], y[j])
        D = (one(N) - t)*(one(N) - t + g*t)
        val += w * g*t/D
        der += w * dtdv * g*(one(N) - (one(N) - g)*t*t)/(D*D)
    end
    return (val, der)
end

"""
    _uecm_ybar(i, y, F, live)

Upper end of the feasible interval for `yᵢ`: the model needs `yᵢyⱼ < 1` over the pairs that exist, so
`ȳᵢ = minⱼ 1/yⱼ` over live `j ≠ i`, intersected with `1` when class `i` has a same-class pair.
"""
@inline function _uecm_ybar(i::Int, y::AbstractVector{N}, F::Vector, live::AbstractVector{Int}) where {N<:Real}
    b = N(Inf)
    @inbounds for j in live
        w = F[j] - (i == j); iszero(w) && continue
        b = min(b, j == i ? one(N) : inv(y[j]))
    end
    return b
end

"""
    _uecm_node(i, a, b, x, y, F, live)

`(⟨kᵢ⟩, ⟨sᵢ⟩)` and their Jacobian with respect to `(a, b) = (log xᵢ, log yᵢ)`, used by the two-dimensional
Newton polish. Log-space because the degenerate directions of this model are multiplicative.
"""
@inline function _uecm_node(i::Int, a::N, b::N, x::AbstractVector, y::AbstractVector, F::Vector, live::AbstractVector{Int}) where {N<:Real}
    xᵢ = exp(a); yᵢ = exp(b)
    k = zero(N); s = zero(N); ka = zero(N); kb = zero(N); sa = zero(N); sb = zero(N)
    @inbounds for j in live
        w = F[j] - (i == j); iszero(w) && continue
        if j == i
            g = xᵢ*xᵢ; t = yᵢ*yᵢ; dga = 2g; dtb = 2t
        else
            g = xᵢ*x[j]; t = yᵢ*y[j]; dga = g;  dtb = t
        end
        Q = one(N) - t + g*t; D = (one(N) - t)*Q; Q² = Q*Q
        k  += w * g*t/Q
        s  += w * g*t/D
        ka += w * dga * t*(one(N) - t)/Q²        # ∂p/∂g = t(1-t)/Q²
        kb += w * dtb * g/Q²                     # ∂p/∂t = g/Q²
        sa += w * dga * t/Q²                     # ∂(p/(1-t))/∂g = t/Q²
        sb += w * dtb * g*(one(N) - (one(N) - g)*t*t)/(D*D)
    end
    return (k, s, ka, kb, sa, sb)
end


"""
    _uecm_polish!(i, x, y, d, s, F, live, ȳ)

Safeguarded two-dimensional Newton step on class `i`'s own pair of constraints, in `(log xᵢ, log yᵢ)`.

The alternating one-dimensional solves converge for a well-posed problem but crawl along a **runaway
ridge** — a class with `sᵢ = dᵢ` (all its links carry weight 1) has its optimum at `xᵢ → ∞, yᵢ → 0`
*jointly*, a direction no single coordinate move can follow; measured rate `0.9998` per sweep, i.e. some
`7·10⁴` sweeps to reach `10⁻⁹`. Solving the class's two equations together follows that ridge directly.

Every trial point must stay inside the domain (`log yᵢ < log ȳᵢ`) **and** reduce this node's residual.
That per-node test is deliberately local — it is what lets the step travel far along a ridge — so it is
**not** a convergence guarantee on its own: near a runaway the node Jacobian is nearly singular and a step
that helps this node can wreck the others. The caller therefore accepts the whole polish pass only when it
lowers the *global* residual (see [`UECM_reduced_coordinate_iter!`](@ref)).
"""
function _uecm_polish!(i::Int, x::AbstractVector{N}, y::AbstractVector{N}, d::Vector, s::Vector,
                       F::Vector, live::AbstractVector{Int}, ȳ::N; maxit::Int=25) where {N<:Real}
    bmax = log(ȳ)
    a = clamp(log(x[i]), -N(_ECM_LOGCAP), N(_ECM_LOGCAP))
    b = min(clamp(log(y[i]), -N(_ECM_LOGCAP), N(_ECM_LOGCAP)), prevfloat(bmax))
    (isfinite(a) && isfinite(b)) || return nothing
    dᵢ = N(d[i]); sᵢ = N(s[i]); scale = max(one(N), dᵢ + sᵢ)
    moved = false
    for _ in 1:maxit
        k, sv, ka, kb, sa, sb = _uecm_node(i, a, b, x, y, F, live)
        r₁ = k - dᵢ; r₂ = sv - sᵢ; nr = hypot(r₁, r₂)
        nr < eps(N)*scale && break
        det = ka*sb - kb*sa
        (isfinite(det) && !iszero(det)) || break
        da = (-r₁*sb + r₂*kb)/det
        db = (-r₂*ka + r₁*sa)/det
        (isfinite(da) && isfinite(db)) || break
        τ = one(N); stepped = false
        for _ in 1:60
            aⁿ = a + τ*da; bⁿ = b + τ*db
            if -N(_ECM_LOGCAP) <= aⁿ <= N(_ECM_LOGCAP) && -N(_ECM_LOGCAP) <= bⁿ < min(N(_ECM_LOGCAP), bmax)
                k₂, s₂, _, _, _, _ = _uecm_node(i, aⁿ, bⁿ, x, y, F, live)
                if isfinite(k₂) && isfinite(s₂) && hypot(k₂ - dᵢ, s₂ - sᵢ) < nr
                    a = aⁿ; b = bⁿ; stepped = true; moved = true; break
                end
            end
            τ /= 2
        end
        stepped || break
    end
    if moved
        x[i] = exp(a); y[i] = exp(b)
    end
    return nothing
end


"""
    _uecm_constraint_residual(x, y, d, s, F, live)

`max(|⟨kᵢ⟩ - dᵢ|, |⟨sᵢ⟩ - sᵢ|)` over the live classes of the reduced UECM, at the current `(x, y)`.

This — not the sweep-to-sweep increment — is what the `:fixedpoint` driver converges on. A constraint at
the edge of its feasible range (a saturated degree, or `sᵢ = dᵢ`) has its optimum at an **infinite**
parameter, so the iterate travels along a ridge for as long as it is refined and the increment never
settles, while the residual it is chasing tends to zero. (The likelihood increases with every sweep; the
residual can rise temporarily.) Testing the increment there asks for a finite fixed point that does not exist.
"""
function _uecm_constraint_residual(x::AbstractVector{N}, y::AbstractVector{N}, d::Vector, s::Vector,
                                   F::Vector, live::AbstractVector{Int}) where {N<:Real}
    r = zero(N)
    @inbounds for i in live
        k, sv, _, _, _, _ = _uecm_node(i, log(x[i]), log(y[i]), x, y, F, live)
        r = max(r, abs(k - d[i]), abs(sv - s[i]))
    end
    return r
end

"""
    UECM_reduced_coordinate_iter!(θ, d, s, F, x, y, live, n=length(θ)÷2)

One sweep of **block coordinate ascent** on the reduced UECM log-likelihood. `θ` is updated in place and
returned; the buffers `x`, `y` are overwritten. This is the map behind `solve_model!(m, method=:fixedpoint)`.

# Why not the Picard recipe

The classical recipe (still available as [`UECM_reduced_iter!`](@ref)) writes `⟨kᵢ⟩ = xᵢ·Aᵢ` and
`⟨sᵢ⟩ = yᵢ·Bᵢ` and updates `xᵢ ← dᵢ/Aᵢ`, `yᵢ ← sᵢ/Bᵢ` with `Aᵢ`, `Bᵢ` frozen at the previous iterate. With
`g = xᵢxⱼ`, `t = yᵢyⱼ` and `D(t) = (1-t)(1-t+gt)`:

* `Aᵢ` is strictly **decreasing** in `xᵢ` (`∂/∂xᵢ [c/(d₀+cxᵢ)] = -c²/(d₀+cxᵢ)² < 0`), so the degree step
  *undershoots*: it always lands in `(xᵢ, xᵢ*)`. It is safe.
* `Bᵢ = Σⱼ wⱼ gⱼyⱼ/D(yᵢyⱼ)` is strictly **increasing** in `yᵢ` whenever `D'(0) = xᵢxⱼ - 2 < 0`, which
  holds throughout the sparse regime, so the strength step *overshoots* — and without bound: as `yᵢ → 0`,
  `Bᵢ → xᵢΣⱼ wⱼxⱼyⱼ`, giving `yᵢ ← sᵢ/(xᵢΣⱼ wⱼxⱼyⱼ) = O(1/(x²y))`.

The model is only defined for `yᵢyⱼ < 1`, and nothing in that recipe enforces it. From the `:strengths`
cold start on the symmetrised rhesus network the strength step overshoots its own root by a factor
`208`–`1383` on *every* class, leaving the domain on the first iteration; the optimum there sits at
`max yᵢyⱼ = 0.974`, so there is no slack to absorb it. Measured over 150 random weighted networks the
Picard/Anderson path converged on **0**.

# What this map does instead

Each class is solved **exactly**, one block at a time, which is possible because both blocks are monotone:

* `⟨kᵢ⟩(xᵢ)` increases from `0` to `Σⱼ wⱼ`, so a root exists iff `dᵢ` is below that ceiling (it is not
  for a saturated degree, which is a genuine runaway) and is unique;
* `⟨sᵢ⟩(yᵢ)` increases from `0` to `∞` on `(0, ȳᵢ)` — `d/dt [gt/D] = g(1-(1-g)t²)/D² > 0` for every
  `t ∈ (0,1)` and `g > 0` — so a root **always** exists, is unique, and is feasible by construction.

A two-dimensional Newton polish ([`_uecm_polish!`](@ref)) then follows runaway ridges that the
alternating solves only crawl along. Both steps are exact block maximisations of a concave objective, so
the sweep increases the likelihood monotonically and can never leave the domain.

See also [`_monotone_root`](@ref), [`UECM_reduced_iter!`](@ref) and `validation/uecm_decm_fixedpoint.md`.
"""
function UECM_reduced_coordinate_iter!(θ::AbstractVector{N}, d::Vector, s::Vector, F::Vector,
                                       x::AbstractVector{N}, y::AbstractVector{N},
                                       live::AbstractVector{Int}, n::Int=length(θ)÷2) where {N<:Real}
    @inbounds for i in live
        x[i] = exp(-θ[i]); y[i] = exp(-θ[i+n])
    end
    ceiling = sum(F) - 1                       # sup over xᵢ of ⟨kᵢ⟩ (every pair saturated)
    # Pass 1 — exact one-dimensional block solves. Each is the exact maximisation of a concave objective
    # in one coordinate, so this pass alone increases L monotonically and converges.
    @inbounds for i in live
        if d[i] < ceiling                      # else: saturated degree, xᵢ* = ∞ — left to the polish
            hi = max(x[i], N(1e-8))
            while _uecm_pair_k(i, hi, x, y, F, live)[1] < d[i] && hi < N(1e14)
                hi *= 4
            end
            x[i] = _monotone_root(u -> _uecm_pair_k(i, u, x, y, F, live), zero(N), hi, N(d[i]), x[i])
        end
        ȳ = _uecm_ybar(i, y, F, live)
        y[i] = _monotone_root(v -> _uecm_pair_s(i, v, x, y, F, live), zero(N), ȳ, N(s[i]), min(y[i], ȳ/2))
    end
    # Pass 2 — the Newton polish. Each node's step is accepted on that node's own residual, which is what
    # follows a runaway ridge quickly; but the PASS is then accepted only if it lowers the GLOBAL residual.
    # Without that safeguard a near-singular runaway Jacobian takes a huge step that improves one node and
    # wrecks the rest, the next node undoes it, and the sweep cycles indefinitely (measured: a global
    # residual bouncing around `4e-1` forever instead of converging).
    r_plain = _uecm_constraint_residual(x, y, d, s, F, live)
    x_plain = copy(x); y_plain = copy(y)
    @inbounds for i in live
        _uecm_polish!(i, x, y, d, s, F, live, _uecm_ybar(i, y, F, live))
    end
    if !(_uecm_constraint_residual(x, y, d, s, F, live) < r_plain)
        copyto!(x, x_plain); copyto!(y, y_plain)
    end
    @inbounds for i in live
        θ[i] = -log(x[i]); θ[i+n] = -log(y[i])
    end
    return θ
end


"""
    initial_guess(m::UECM; method::Symbol=:strengths)

Compute an initial guess `θ₀ = [α₀; β₀]` for the maximum likelihood parameters of the UECM model `m`.

The methods are described by the fitness values `x₀` and `y₀`, from which `α₀ = -log(x₀)` and `β₀ = -log(y₀)`:
- `:strengths` (default): `x₀ = dᵣ/(E+1)` with `E` the number of edges, `y₀ = sᵣ/(Σsᵣ+1)` with `Σsᵣ` the sum over the unique classes.
- `:strengths_minor`: `x₀ = 1/(dᵣ+1)` and `y₀ = 1/(sᵣ+1)`.
- `:random`: `x₀` and `y₀` drawn from ``U(0,1)``.
- `:uniform`: `x₀ = y₀ = 0.001`.
"""
function initial_guess(m::UECM; method::Symbol=:strengths)
    N = precision(m)
    if isequal(method, :strengths )
        isnothing(m.G) ? throw(ArgumentError("Cannot compute the number of edges because the model has no underlying graph (m.G == nothing)")) : nothing
        res = Vector{N}(-log.(vcat( m.dᵣ ./ (Graphs.ne(m.G) + 1),
                                    m.sᵣ ./ (sum(m.sᵣ) + 1)))) # will return Inf initial guesses for zero values
    elseif isequal(method, :strengths_minor)
        res = Vector{N}(-log.(vcat( ones(N, length(m.dᵣ)) ./ (m.dᵣ .+ 1),
                                    ones(N, length(m.sᵣ)) ./ (m.sᵣ .+ 1))))
    elseif isequal(method, :random)
        res =  Vector{N}(-log.(rand(N, 2*length(m.dᵣ))))
    elseif isequal(method, :uniform)
        res = Vector{N}(-log.(0.001 .* ones(N, 2*length(m.dᵣ))))
    else
        throw(ArgumentError("The initial guess method $(method) is not supported"))
    end

    return res
end


"""
    set_xᵣ!(m::UECM)

Set the value of xᵣ to exp(-αᵣ) for the UECM model `m`
"""
function set_xᵣ!(m::UECM)
    if m.status[:params_computed]
        αᵣ = @view m.θᵣ[1:m.status[:d_unique]]
        m.xᵣ .= exp.(-αᵣ)
    else
        throw(ArgumentError("The parameters have not been computed yet"))
    end
end

"""
    set_yᵣ!(m::UECM)

Set the value of yᵣ to exp(-βᵣ) for the UECM model `m`
"""
function set_yᵣ!(m::UECM)
    if m.status[:params_computed]
        βᵣ = @view m.θᵣ[m.status[:d_unique]+1:end]
        m.yᵣ .= exp.(-βᵣ)
    else
        throw(ArgumentError("The parameters have not been computed yet"))
    end
end


"""
    precision(m::UECM)

Determine the compute precision of the UECM model `m`.
"""
precision(m::UECM) = typeof(m).parameters[2]


"""
    f_UECM(xixj::T, yiyj::T) where {T}

Helper for the UECM model computing the expected adjacency entry `pᵢⱼ = (xᵢxⱼ·yᵢyⱼ)/(1 - yᵢyⱼ + xᵢxⱼ·yᵢyⱼ)` from the
products `xᵢxⱼ` and `yᵢyⱼ` of the maximum likelihood parameters.
"""
f_UECM(xixj::T, yiyj::T) where {T} = (xixj * yiyj) / (one(T) - yiyj + xixj * yiyj)


"""
    A(m::UECM, i::Int, j::Int)

Return the expected value of the adjacency matrix for the UECM model `m` at the node pair `(i,j)`.

❗ For performance reasons, the function does not check:
- if the node pair is valid.
- if the parameters of the model have been computed.
"""
function A(m::UECM, i::Int, j::Int)
    return i == j ? zero(precision(m)) : @inbounds f_UECM(m.xᵣ[m.dᵣ_ind[i]] * m.xᵣ[m.dᵣ_ind[j]], m.yᵣ[m.dᵣ_ind[i]] * m.yᵣ[m.dᵣ_ind[j]])
end


"""
    Ĝ(m::UECM)

Compute the expected **adjacency** matrix for the UECM model `m`.

Note: The expected weights can be computed separately with [`Ŵ`](@ref MaxEntropyGraphs.Ŵ).
"""
function Ĝ(m::UECM)
    # check if possible
    m.status[:params_computed] ? nothing : throw(ArgumentError("The parameters have not been computed yet"))

    # get network size => this is the full size
    n = m.status[:N]::Int
    # initiate G
    G = zeros(precision(m), n, n)
    # initiate x and y
    x = m.xᵣ[m.dᵣ_ind]
    y = m.yᵣ[m.dᵣ_ind]
    # compute G (symmetric, branch-free)
    for i = 1:n
        @simd for j = i+1:n
            @inbounds xixj = x[i]*x[j]
            @inbounds yiyj = y[i]*y[j]
            @inbounds pij  = (xixj * yiyj) / (1 - yiyj + xixj * yiyj)
            @inbounds G[i,j] = pij
            @inbounds G[j,i] = pij
        end
    end

    return G
end

"""
    set_Ĝ!(m::UECM)

Set the expected adjacency matrix for the UECM model `m`
"""
function set_Ĝ!(m::UECM)
    m.Ĝ = Ĝ(m)
    m.status[:G_computed] = true
    return m.Ĝ
end


"""
    Ŵ(m::UECM)

Compute the expected (unconditional) **weighted adjacency** matrix for the UECM model `m`, i.e.
`⟨wᵢⱼ⟩ = pᵢⱼ / (1 - yᵢyⱼ)`, so that `sum(Ŵ(m), dims=2) ≈ strength`.
"""
function Ŵ(m::UECM)
    # check if possible
    m.status[:params_computed] ? nothing : throw(ArgumentError("The parameters have not been computed yet"))

    # get network size => this is the full size
    n = m.status[:N]::Int
    # initiate W
    W = zeros(precision(m), n, n)
    # initiate x and y
    x = m.xᵣ[m.dᵣ_ind]
    y = m.yᵣ[m.dᵣ_ind]
    # compute W (symmetric, branch-free): unconditional expected weight
    for i = 1:n
        @simd for j = i+1:n
            @inbounds xixj = x[i]*x[j]
            @inbounds yiyj = y[i]*y[j]
            @inbounds pij  = (xixj * yiyj) / (1 - yiyj + xixj * yiyj)
            @inbounds wij  = pij / (1 - yiyj)
            @inbounds W[i,j] = wij
            @inbounds W[j,i] = wij
        end
    end

    return W
end

"""
    set_Ŵ!(m::UECM)

Set the expected weighted adjacency matrix for the UECM model `m`.
"""
function set_Ŵ!(m::UECM)
    m.Ŵ = Ŵ(m)
    m.status[:W_computed] = true
    return m.Ŵ
end


"""
    σˣ(m::UECM{T,N}) where {T,N}

Compute the standard deviation for the elements of the (binary) adjacency matrix for the UECM model `m`, i.e.
`sqrt(pᵢⱼ(1 - pᵢⱼ))` (the adjacency entries are Bernoulli distributed).

**Note:** this is the standard deviation of the *binary* layer; the standard deviation of the weights is
available via [`σʷ`](@ref MaxEntropyGraphs.σʷ). Read as "sigma star".
"""
function σˣ(m::UECM)
    # check if possible
    m.status[:params_computed] ? nothing : throw(ArgumentError("The parameters have not been computed yet"))
    # network size => full size
    n = m.status[:N]::Int
    # initiate σ
    σ = zeros(precision(m), n, n)
    # initiate x and y
    x = m.xᵣ[m.dᵣ_ind]
    y = m.yᵣ[m.dᵣ_ind]
    # compute σ (symmetric, branch-free)
    for i = 1:n
        @simd for j = i+1:n
            @inbounds xixj = x[i]*x[j]
            @inbounds yiyj = y[i]*y[j]
            @inbounds pij  = (xixj * yiyj) / (1 - yiyj + xixj * yiyj)
            @inbounds sij  = sqrt(pij * (1 - pij))
            @inbounds σ[i,j] = sij
            @inbounds σ[j,i] = sij
        end
    end

    return σ
end

"""
    set_σ!(m::UECM)

Set the standard deviation for the elements of the (binary) adjacency matrix for the UECM model `m`
"""
function set_σ!(m::UECM)
    m.σ = σˣ(m)
    m.status[:σ_computed] = true
    return m.σ
end


"""
    σʷ(m::UECM)

Compute the standard deviation for the elements of the **weighted** adjacency matrix for the UECM model `m`.
The weight `wᵢⱼ` follows a Bernoulli–geometric mixture: with `pᵢⱼ` the connection probability and
`yᵢyⱼ` the geometric parameter, ``⟨w_{ij}⟩ = p_{ij}/(1 - y_iy_j)``,
``⟨w_{ij}^2⟩ = p_{ij}(1 + y_iy_j)/(1 - y_iy_j)^2`` and

``Var(w_{ij}) = \\frac{p_{ij}(1 + y_iy_j - p_{ij})}{(1 - y_iy_j)^2}``

As the network is undirected, `wᵢⱼ` and `wⱼᵢ` denote the same random variable; the corresponding
covariance is accounted for by [`σₓ`](@ref MaxEntropyGraphs.σₓ).
"""
function σʷ(m::UECM)
    # check if possible
    m.status[:params_computed] ? nothing : throw(ArgumentError("The parameters have not been computed yet"))
    # network size => full size
    n = m.status[:N]::Int
    # initiate σ
    σ = zeros(precision(m), n, n)
    # initiate x and y
    x = m.xᵣ[m.dᵣ_ind]
    y = m.yᵣ[m.dᵣ_ind]
    # compute σ (symmetric, branch-free)
    for i = 1:n
        @simd for j = i+1:n
            @inbounds xixj = x[i]*x[j]
            @inbounds yiyj = y[i]*y[j]
            @inbounds pij  = (xixj * yiyj) / (1 - yiyj + xixj * yiyj)
            @inbounds sij  = sqrt(pij * (1 + yiyj - pij)) / (1 - yiyj)
            @inbounds σ[i,j] = sij
            @inbounds σ[j,i] = sij
        end
    end

    return σ
end

"""
    set_σʷ!(m::UECM)

Set the standard deviation for the elements of the weighted adjacency matrix for the UECM model `m`.
"""
function set_σʷ!(m::UECM)
    m.σʷ = σʷ(m)
    m.status[:σʷ_computed] = true
    return m.σʷ
end


"""
    σₓ(m::UECM, X::Function; layer::Symbol=:binary, gradient_method::Symbol=:ReverseDiff)

Compute the standard deviation of metric `X` for the UECM model `m` via error propagation (the delta
method of Squartini & Garlaschelli (2011), Eq. B.16).

# Arguments
- `layer::Symbol`:
    - `:binary` (default): propagate over the **binary adjacency matrix** — `X` is a function of the
      adjacency matrix, the gradient is evaluated at `m.Ĝ` and weighted by `m.σ` (requires `set_Ĝ!` and `set_σ!`).
    - `:weighted`: propagate over the **weighted adjacency matrix** — `X` is a function of the weight
      matrix, the gradient is evaluated at `m.Ŵ` and weighted by `m.σʷ` (requires `set_Ŵ!` and `set_σʷ!`).
- `gradient_method::Symbol`: `:ForwardDiff`, `:ReverseDiff` (default) or `:Zygote`.

As the network is undirected, the entries `(i,j)` and `(j,i)` of either layer denote the *same* random
variable, so the delta method over ordered pairs includes the within-dyad covariance cross-term
(`Cov(g_ij, g_ji) = σ²[g_ij]`). This makes the result independent of whether `X` is written using one or
both triangles of the matrix.

Metrics mixing the two layers (functions of both the adjacency and the weight matrix) are not supported
by this per-layer propagation; use ensemble sampling instead.
"""
function σₓ(m::UECM, X::Function; layer::Symbol=:binary, gradient_method::Symbol=:ReverseDiff)
    # checks
    if layer == :binary
        m.status[:G_computed] ? nothing : throw(ArgumentError("The expected values (m.Ĝ) must be computed for `m` before computing the standard deviation of metric `X`, see `set_Ĝ!`"))
        m.status[:σ_computed] ? nothing : throw(ArgumentError("The standard deviations (m.σ) must be computed for `m` before computing the standard deviation of metric `X`, see `set_σ!`"))
        M, S = m.Ĝ, m.σ
    elseif layer == :weighted
        m.status[:W_computed] ? nothing : throw(ArgumentError("The expected weights (m.Ŵ) must be computed for `m` before computing the standard deviation of metric `X`, see `set_Ŵ!`"))
        m.status[:σʷ_computed] ? nothing : throw(ArgumentError("The weight standard deviations (m.σʷ) must be computed for `m` before computing the standard deviation of metric `X`, see `set_σʷ!`"))
        M, S = m.Ŵ, m.σʷ
    else
        throw(ArgumentError("Invalid layer, only :binary and :weighted are accepted"))
    end

    # gradient
    if gradient_method == :ForwardDiff
        ∇X = ForwardDiff.gradient(X, M)
    elseif gradient_method == :ReverseDiff
        ∇X = ReverseDiff.gradient(X, M)
    elseif gradient_method == :Zygote
        ∇X = Zygote.gradient(X, M)[1]
    else
        throw(ArgumentError("Invalid gradient method, only :ForwardDiff, :ReverseDiff and :Zygote are accepted"))
    end

    # delta method over ordered pairs; g_ij ≡ g_ji (undirected), so Cov(g_ij, g_ji) = σ²[g_ij]:
    # σ²[X] = Σ σ²∇² + Σ σ²∇∇ᵀ = Σ σ² ∇ (∇ + ∇ᵀ), fused into a single broadcast
    return sqrt( sum(S .^ 2 .* ∇X .* (∇X .+ transpose(∇X))) )
end


"""
    degree(m::UECM, i::Int; method=:reduced)

Return the expected degree for node `i` of the UECM model `m`.

# Arguments
- `method::Symbol`:
    - `:reduced` (default) uses the reduced model parameters `xᵣ`/`yᵣ`.
    - `:full` uses all elements of the expected adjacency matrix.
    - `:adjacency` uses the precomputed adjacency matrix `m.Ĝ` of the model.
"""
function degree(m::UECM, i::Int; method::Symbol=:reduced)
    # check if possible
    m.status[:params_computed] ? nothing : throw(ArgumentError("The parameters have not been computed yet"))
    i > m.status[:N] ? throw(ArgumentError("Attempted to access node $i in a $(m.status[:N]) node graph")) : nothing

    if method == :reduced
        res = zero(precision(m))
        i_red = m.dᵣ_ind[i] # find matching index in reduced model
        for j in eachindex(m.xᵣ)
            @inbounds pij = f_UECM(m.xᵣ[i_red] * m.xᵣ[j], m.yᵣ[i_red] * m.yᵣ[j])
            if i_red ≠ j
                @inbounds res += pij * m.f[j]
            else
                @inbounds res += pij * (m.f[j] - 1) # subtract 1 because the diagonal is not counted
            end
        end
    elseif method == :full
        res = zero(precision(m))
        for j in eachindex(m.d)
            res += A(m, i, j)
        end
    elseif method == :adjacency
        m.status[:G_computed] ? nothing : throw(ArgumentError("The adjacency matrix has not been computed yet"))
        res = sum(@view m.Ĝ[i,:])
    else
        throw(ArgumentError("Unknown method $method"))
    end

    return res
end

"""
    degree(m::UECM[, v]; method=:reduced)

Return a vector corresponding to the expected degree of each node of the UECM model `m`. If `v` is specified, only
return degrees for nodes in `v`.
"""
degree(m::UECM, v::Vector{Int}=collect(1:m.status[:N]); method::Symbol=:reduced) = [degree(m, i, method=method) for i in v]


"""
    strength(m::UECM, i::Int; method=:reduced)

Return the expected (unconditional) strength for node `i` of the UECM model `m`, i.e. `Σⱼ pᵢⱼ/(1 - yᵢyⱼ)`.

# Arguments
- `method::Symbol`:
    - `:reduced` (default) uses the reduced model parameters `xᵣ`/`yᵣ`.
    - `:full` uses all node pairs.
    - `:adjacency` reuses the precomputed adjacency matrix `m.Ĝ` (plus the `yᵣ` parameters).
"""
function strength(m::UECM, i::Int; method::Symbol=:reduced)
    # check if possible
    m.status[:params_computed] ? nothing : throw(ArgumentError("The parameters have not been computed yet"))
    i > m.status[:N] ? throw(ArgumentError("Attempted to access node $i in a $(m.status[:N]) node graph")) : nothing

    if method == :reduced
        res = zero(precision(m))
        i_red = m.dᵣ_ind[i]
        for j in eachindex(m.xᵣ)
            @inbounds yiyj = m.yᵣ[i_red] * m.yᵣ[j]
            @inbounds wij  = f_UECM(m.xᵣ[i_red] * m.xᵣ[j], yiyj) / (1 - yiyj)
            if i_red ≠ j
                @inbounds res += wij * m.f[j]
            else
                @inbounds res += wij * (m.f[j] - 1)
            end
        end
    elseif method == :full
        res = zero(precision(m))
        for j in eachindex(m.d)
            if i ≠ j
                @inbounds yiyj = m.yᵣ[m.dᵣ_ind[i]] * m.yᵣ[m.dᵣ_ind[j]]
                res += A(m, i, j) / (1 - yiyj)
            end
        end
    elseif method == :adjacency
        m.status[:G_computed] ? nothing : throw(ArgumentError("The adjacency matrix has not been computed yet"))
        y = m.yᵣ[m.dᵣ_ind]
        res = zero(precision(m))
        for j in 1:m.status[:N]
            if i ≠ j
                @inbounds res += m.Ĝ[i,j] / (1 - y[i] * y[j])
            end
        end
    else
        throw(ArgumentError("Unknown method $method"))
    end

    return res
end

"""
    strength(m::UECM[, v]; method=:reduced)

Return a vector corresponding to the expected strength of each node of the UECM model `m`. If `v` is specified, only
return strengths for nodes in `v`.
"""
strength(m::UECM, v::Vector{Int}=collect(1:m.status[:N]); method::Symbol=:reduced) = [strength(m, i, method=method) for i in v]


# number of parameters, number of observations (node pairs) and log-likelihood for the information criteria
function _ic_inputs(m::UECM, identifiable::Bool)
    m.status[:params_computed] ? nothing : throw(ArgumentError("The parameters have not been computed yet"))
    N = m.status[:N]::Int
    # an α and a β per node: the UECM has no gauge freedom
    k = _n_parameters(2 * N, (m.d, m.s), 0, identifiable)
    return k, N * (N - 1) / 2, L_UECM_reduced(m)
end

"""
    AIC(m::UECM; identifiable::Bool=false)

Compute the Akaike Information Criterion (AIC) for the UECM model `m`. The parameters of the model must be computed
beforehand. The UECM has `2N` parameters (an ``\\alpha`` and a ``\\beta`` per node).

With `identifiable=true`, parameters that the data do not determine are left out: one for every constraint
that is zero, and one for every gauge direction. Parameters that diverge for another reason, such as a node
that is linked to all others, are still counted. The default counts them all.

See also [`AICc`](@ref MaxEntropyGraphs.AICc), [`L_UECM_reduced`](@ref MaxEntropyGraphs.L_UECM_reduced).
"""
AIC(m::UECM; identifiable::Bool=false) = _aic(_ic_inputs(m, identifiable)...)


"""
    AICc(m::UECM; identifiable::Bool=false)

Compute the corrected Akaike Information Criterion (AICc) for the UECM model `m`.

With `identifiable=true`, parameters that the data do not determine are left out: one for every constraint
that is zero, and one for every gauge direction. Parameters that diverge for another reason, such as a node
that is linked to all others, are still counted. The default counts them all.

See also [`AIC`](@ref MaxEntropyGraphs.AIC), [`L_UECM_reduced`](@ref MaxEntropyGraphs.L_UECM_reduced).
"""
AICc(m::UECM; identifiable::Bool=false) = _aicc(_ic_inputs(m, identifiable)...)


"""
    BIC(m::UECM; identifiable::Bool=false)

Compute the Bayesian Information Criterion (BIC) for the UECM model `m`.

With `identifiable=true`, parameters that the data do not determine are left out: one for every constraint
that is zero, and one for every gauge direction. Parameters that diverge for another reason, such as a node
that is linked to all others, are still counted. The default counts them all.

See also [`AIC`](@ref MaxEntropyGraphs.AIC), [`L_UECM_reduced`](@ref MaxEntropyGraphs.L_UECM_reduced).
"""
BIC(m::UECM; identifiable::Bool=false) = _bic(_ic_inputs(m, identifiable)...)


"""
    rand(m::UECM; precomputed=false, rng=Random.default_rng())

Generate a random weighted graph from the UECM model `m`.

# Arguments
- `precomputed::Bool`: not implemented yet for the UECM (the parameters are always used to generate the graph on the fly).
- `rng::AbstractRNG`: random number generator to use (defaults to `Random.default_rng()`).

# Examples
```jldoctest
julia> model = UECM(MaxEntropyGraphs.SimpleWeightedGraphs.SimpleWeightedGraph(MaxEntropyGraphs.rhesus_macaques())); # generate a UECM model

julia> solve_model!(model, method=:BFGS); # compute the maximum likelihood parameters

julia> sample = rand(model); # sample a random weighted graph

julia> typeof(sample)
SimpleWeightedGraphs.SimpleWeightedGraph{Int64, Int64}
```
"""
function rand(m::UECM; precomputed::Bool=false, rng::AbstractRNG=default_rng())
    if precomputed
        throw(ArgumentError("This function is not implemented yet for UECM models"))
    else
        # check if possible to use parameters
        m.status[:params_computed] ? nothing : throw(ArgumentError("The parameters have not been computed yet"))
        # generate x and y vectors
        x = m.xᵣ[m.dᵣ_ind]
        y = m.yᵣ[m.dᵣ_ind]
        # generate random graph edges
        sources = Vector{Int}();
        targets = Vector{Int}();
        weights = Vector{Int}();
        for i in 1:m.status[:N]
            for j in 1:i-1
                # check if edge exists
                @inbounds xixj = x[i]*x[j]
                @inbounds yiyj = y[i]*y[j]
                p_ij = (xixj * yiyj) / (1 - yiyj + xixj * yiyj)
                if rand(rng) ≤ p_ij
                    push!(sources, i)
                    push!(targets, j)
                    # weight = 1 + Geometric(1 - yᵢyⱼ); mean excess weight = yᵢyⱼ/(1 - yᵢyⱼ)
                    push!(weights, rand(rng, Geometric(1 - yiyj)) + 1)
                end
            end
        end

        if length(sources) ≠ 0
            G = SimpleWeightedGraphs.SimpleWeightedGraph(sources, targets, weights)
        else
            G = SimpleWeightedGraphs.SimpleWeightedGraph(m.status[:N])
        end

        # deal with edge case where no edges are generated for the last node(s) in the graph
        while Graphs.nv(G) < m.status[:N]
            Graphs.add_vertex!(G)
        end
        return G
    end
end

"""
    rand(m::UECM, n::Int; precomputed=false, rng=Random.default_rng())

Generate `n` random weighted graphs from the UECM model `m`. If multithreading is available, the graphs are generated
in parallel; per-sample seeds are drawn from `rng` so the result is reproducible and independent of the thread schedule.
"""
function rand(m::UECM, n::Int; precomputed::Bool=false, rng::AbstractRNG=default_rng())
    # pre-allocate
    res = Vector{SimpleWeightedGraphs.SimpleWeightedGraph}(undef, n)
    # per-sample seeds drawn from `rng` (reproducible, thread-schedule-independent)
    seeds = rand(rng, UInt64, n)
    # fill vector using threads
    Threads.@threads for i in 1:n
        res[i] = rand(m; precomputed=precomputed, rng=Xoshiro(seeds[i]))
    end

    return res
end



"""
    solve_model!(m::UECM; kwargs...)

Compute the likelihood maximising parameters of the UECM model `m`.

By default the parameters are computed using the BFGS method with the strength sequence as initial guess.

# Arguments
- `method::Symbol`: solution method, `:BFGS` (default) or any of :$(join(keys(MaxEntropyGraphs.optimization_methods), ", :", " and :")), plus `:fixedpoint`.
- `initial::Symbol`: initial guess, `:strengths` (default), `:strengths_minor`, `:random`, or `:uniform`.
- `maxiters::Int`: maximum number of iterations (defaults to 1000).
- `verbose::Bool`: show log messages (defaults to false).
- `ftol::Union{Real, Nothing}`: tolerance for the fixedpoint method (defaults to `nothing`, i.e. 1e-8). On this model it bounds the **constraint residual** — the largest absolute mismatch between an expected and an observed reduced degree or strength — rather than the parameter-space increment used by the binary models. (The weighted layers of the `CReM`, `DCReM` and `CRWCM` use `ftol` as a bound on the *relative* residual instead.) The increment is not a usable test here: a runaway constraint has no finite fixed point, so the iterate keeps moving while the residual it is chasing falls, and an orbit that cycles can dip under an increment threshold and report success at an arbitrary residual. ❗ It applies to the `:fixedpoint` method only, and so is **ignored on this model's default `:BFGS` path** (passing it there warns). Use [`constraint_residual`](@ref) to check any solve.
- `abstol`, `reltol`: absolute/relative tolerances for the optimisation methods (default `nothing`).
- `g_tol::Union{Number, Nothing}`: gradient tolerance for the gradient-based methods (maps to Optim's `g_abstol`, default `nothing`). The gradient of this model *is* its constraint residual (up to the multiplicities), and it is the tolerance to reach for on the default path, but `g_abstol` is a stopping criterion rather than a guarantee: Optim can also stop on its function or parameter convergence checks and report success without the gradient ever reaching `g_tol`. Verify what was actually achieved with [`constraint_residual`](@ref).
- `AD_method::Symbol`: autodiff method, any of :$(join(keys(MaxEntropyGraphs.AD_methods), ", :", " and :")) (defaults to `:AutoZygote`).
- `analytical_gradient::Bool`: use the analytical gradient instead of autodiff (defaults to `false`).

**Notes**
- `:fixedpoint` is **block coordinate ascent** ([`UECM_reduced_coordinate_iter!`](@ref)), not the Picard
  recipe that this model used up to `v0.7.0`. That recipe's strength step provably overshoots its own root
  without bound and left the model's domain on the first iteration from any cold start: measured over 150
  random weighted networks it converged on **0**. The replacement solves each block exactly and is feasible
  by construction; on the 100 of those networks that are **well posed** it converges on **98**, against 86
  for `:BFGS`, and it is both the most accurate and much the cheapest path — on a 250-vertex weighted
  network it reaches a degree/strength residual of `9·10⁻⁹` in `0.28 s`, against `1.4·10⁻⁵` in `57 s` for
  `:BFGS`. On the 50 networks carrying a **runaway** constraint (see *Conditioning* below) it reaches
  `ftol` on only 8; there the optimum is at an infinite parameter and `:BFGS` (38/50) is the method to
  use — `solve_model!` says so, naming the offending constraint, rather than failing silently. Such a
  solve runs the full `maxiters` before giving up, so lower it if you want the answer sooner.
  The legacy map is still exported as [`UECM_reduced_iter!`](@ref).
- the L-BFGS method is known to be unstable for this model and should not be used.
- **`:Newton` requires the default `initial = :strengths`.** The UECM likelihood lives where
  `βᵢ + βⱼ > 0` for every existing pair (see "The feasible set" below). The first-order methods protect the
  part of that condition that is a box (via `Fminbox`), but `Fminbox` does not accept `Newton`, so `:Newton`
  solves the constrained problem without that protection. From
  `:strengths` that is fine (residuals `1e-9`–`1e-14` on every network tested), but from a far start —
  `:uniform` sets `β = 6.9`, i.e. `y ≈ 1e-3`, against an optimum near `β ≈ 8e-3` — the Newton step
  overshoots past `β = 0`, where the objective is `NaN`, and the solve aborts with a `ConvergenceError`.
  That honest failure is deliberate: `IPNewton` with the box removes the failures but reports success
  far from the optimum instead (measured off by up to `5·10³` in `-L`), which is worse. See
  `validation/bicm_uecm_solver_geometry.md`.

**The feasible set**

The UECM is defined wherever every pair that exists has `yᵢyⱼ < 1`, i.e. `βᵢ + βⱼ > 0` — a *pairwise*
condition. The only per-coordinate case is the **same-class** pair, needing `2βᵢ > 0`, and a class of
multiplicity `Fᵢ = 1` has no same-class pair. The `Fminbox` used by the first-order methods therefore
floors only the `βᵢ` of classes with `Fᵢ ≥ 2` (see [`MaxEntropyGraphs._UECM_β_FLOOR`](@ref)); flooring
every class, as `v0.7.0` did, pinned singleton classes against a wall that is not part of the model and
reported `Success` from it (measured: 5 of 128 networks, degree/strength residual `0.17`–`2.31`).
`:fixedpoint` carries the exact feasible set and is unaffected either way.

**Conditioning**

Unlike the `DECM`, the UECM has **no gauge freedom**: its pair terms couple `αᵢ + αⱼ` within one block,
so a shift adds `2c` rather than cancelling, and the Hessian has no null directions. On clean data it is
well conditioned (`κ ≈ 250`–`7000`). It does share the `DECM`'s runaway constraints, though: a saturated
degree (`k = n-1`) drives `α → -∞`, and a node all of whose links carry weight `1` (`s = k`) drives
`β → +∞`. These are the conditions at a single node. The general one is that the constraints must lie strictly
inside the set of sequences that networks can realise. A group of nodes can also sit on its boundary, for example a
clique that holds all the links its members can have (a tight Erdős–Gallai inequality), and then several parameters
diverge together.

In the extreme where *every* weight is `1`, `s = k` holds for every node, the whole `β` block
is unidentifiable and the model degenerates to a [`UBCM`](@ref) — the strength sequence then carries no
information beyond the degree sequence.
"""
function solve_model!(m::UECM;  # common settings
                                method::Symbol=:BFGS,
                                initial::Symbol=:strengths,
                                maxiters::Int=1000,
                                verbose::Bool=false,
                                # NLsolve.jl specific settings (fixed point method)
                                ftol::Union{Real, Nothing}=nothing,
                                # optimisation.jl specific settings (optimisation methods)
                                abstol::Union{Number, Nothing}=nothing,
                                reltol::Union{Number, Nothing}=nothing,
                                g_tol::Union{Number, Nothing}=nothing,
                                AD_method::Symbol=:AutoZygote,
                                analytical_gradient::Bool=false)
    N = precision(m)
    N <: Union{Float16, Float32} && @warn "Solving in $(N) precision is experimental and may not converge; low precision is intended for storage. Consider Float64 for the solve." maxlog=1
    # `ftol` is accepted on every path but only ever reaches the fixed point solver: say so rather than
    # ignoring it silently (only when it was actually passed, so a default solve stays quiet)
    method ≠ :fixedpoint && !isnothing(ftol) && @warn _ftol_unused_msg(method) maxlog=1
    ftol = isnothing(ftol) ? _DEFAULT_FTOL : ftol
    # initial guess
    θ₀ = initial_guess(m, method=initial)
    # Dead channels (classes with a zero degree / zero strength): their parameter belongs at Inf, i.e.
    # x = exp(-θ) = 0, so the channel can never carry a link. Derive them from the DATA, not from
    # `isinf(θ₀)`: only the `:degrees`/`:strengths`-family guesses put an Inf there, so an initial guess
    # such as `:uniform` or `:random` left every dead channel finite and the solve then returned a
    # silently wrong fit (BiCM on a planted bipartite graph: degree residual 9.85, reported as Success).
    # The RBCM already derived this from the data; the other models did not.
    ind_inf = vcat(findall(iszero, m.dᵣ), length(m.dᵣ) .+ findall(iszero, m.sᵣ))
    # Neutralise them before solving: the optimisation branch hands θ₀ straight to Optim, and
    # Optim 2 aborts the whole solve on a non-finite iterate (`accept_step!`). Both branches restore
    # the Inf entries on `m.θᵣ` afterwards, so this only fixes where the solver *starts*.
    θ₀[ind_inf] .= zero(N);
    if method==:fixedpoint
        # Block coordinate ascent (`UECM_reduced_coordinate_iter!`), NOT the Picard/Anderson recipe: the
        # latter's strength step provably overshoots without bound and leaves the model's domain
        # (`yᵢyⱼ < 1`) on the very first iteration — 0 of 150 random weighted networks converged. The
        # coordinate map solves each block exactly, which is feasible by construction.
        nθ = length(m.dᵣ)
        x_buffer = zeros(N, nθ);           # buffer for x = exp(-α)
        y_buffer = zeros(N, nθ);           # buffer for y = exp(-β)
        θ = copy(θ₀); θ_prev = copy(θ₀)
        live = m.nz
        moving = vcat(live, nθ .+ live)    # the fixed-point increment is measured on live entries only
        iters = 0; converged = false; residual = N(Inf); best = N(Inf)
        for k in 1:maxiters
            UECM_reduced_coordinate_iter!(θ, m.dᵣ, m.sᵣ, m.f, x_buffer, y_buffer, live, nθ)
            residual = _uecm_constraint_residual(x_buffer, y_buffer, m.dᵣ, m.sᵣ, m.f, live)
            increment = zero(N)
            @inbounds for i in moving
                increment = max(increment, abs(θ[i] - θ_prev[i]))
            end
            copyto!(θ_prev, θ)
            iters = k
            best = min(best, residual)
            if !isfinite(residual)
                break
            elseif residual < ftol
                converged = true; break
            elseif iszero(increment)
                break                      # the sweep is a fixed point but the constraints are not met
            end
        end
        # mirrors the fields of the `NLsolve` result the other models' fixed-point paths return
        sol = (zero = θ, iterations = iters, residual = residual, converged = converged)
        if converged
            if verbose
                @info "Fixed point iteration converged after $(iters) iterations"
            end
            m.θᵣ .= θ;
            m.θᵣ[ind_inf] .= N(Inf);
            m.status[:params_computed] = true;
            set_xᵣ!(m);
            set_yᵣ!(m);
        else
            # Say WHY when the cause is structural, rather than leaving a bare failure.
            ceiling = sum(m.f) - 1
            offenders = Pair{String,Vector{Int}}[
                "saturated degree (k = N-1) ⇒ α → -∞" => findall(==(ceiling), m.dᵣ),
                "minimum strength (s = k) ⇒ β → +∞"   => findall(i -> !iszero(m.dᵣ[i]) && m.sᵣ[i] == m.dᵣ[i],
                                                                 eachindex(m.dᵣ))]
            any(!isempty, last.(offenders)) &&
                @warn _ecm_runaway_message("UECM", iters, best, ftol, offenders)
            throw(ConvergenceError(method, nothing))
        end
    else
        if analytical_gradient
            # initiate buffers
            x_buffer = zeros(N, length(m.dᵣ)); # buffer for x = exp(-α)
            y_buffer = zeros(N, length(m.sᵣ));  # buffer for y = exp(-β)
            # define gradient function for optimisation.jl
            grad! = (G, θ, p) -> ∇L_UECM_reduced_minus!(G, θ, m.dᵣ, m.sᵣ, m.f, x_buffer, y_buffer, length(m.dᵣ));
        end
        # define objective function and its AD method
        # `Newton` needs second derivatives. Given a first-order ADtype, OptimizationBase wraps it as
        # `SecondOrder(inner, AutoForwardDiff)` (it warns that it is doing so) — and with Zygote as the inner
        # backend that nested HVP path *aborts the process* (`signal 4: illegal instruction`, inside
        # DifferentiationInterface's `hvp!`) as soon as Symbolics is loaded into the same session, which the
        # package's own test suite does. ForwardDiff differentiates the Hessian directly, needs no nesting,
        # and is what the upstream warning recommends anyway, so second-order methods use it in place of the
        # Zygote default. An explicitly requested non-Zygote backend is honoured as given.
        AD_for_method = (method === :Newton && AD_method === :AutoZygote) ? :AutoForwardDiff : AD_method
        f = AD_for_method ∈ keys(AD_methods) ? Optimization.OptimizationFunction( (θ, p) -> - L_UECM_reduced(θ, m.dᵣ, m.sᵣ, m.f, length(m.dᵣ)),
                                                                                        AD_methods[AD_for_method],
                                                                                        grad = analytical_gradient ? grad! : nothing)                      : throw(ArgumentError("The AD method $(AD_method) is not supported (yet)"))

        # The UECM is only defined where `yᵢyⱼ < 1` over the pairs that EXIST, i.e. `βᵢ + βⱼ > 0`. Solving
        # the part of that which is a genuine box as a box-constrained problem keeps the iterates feasible:
        # we used to rely on the out-of-domain `NaN` to repel the line search, and Optim 2 (with
        # LineSearches 7.8) aborts the whole solve on a non-finite iterate instead of backtracking.
        #
        # The box is only the SAME-CLASS pair condition `2βᵢ > 0`, and a class of multiplicity `Fᵢ = 1` has
        # no same-class pair — so its `βᵢ` is unbounded below and must NOT be floored. Flooring every class
        # (as `v0.7.0` did) pinned singleton classes against a wall that is not part of the model: measured
        # on 5 of 128 random weighted networks whose optimum has a `βᵢ < 0`, `BFGS` stopped at the floor and
        # reported `Success` with a degree/strength residual of `0.17`–`2.31` (against `10⁻⁸` for the true
        # optimum, which also has the strictly larger likelihood). Singleton classes keep `-Inf` and are
        # held in the domain by the objective, exactly as the `DECM` does. See `_UECM_β_FLOOR` and
        # `validation/uecm_decm_fixedpoint.md`.
        #
        # `Fminbox` does not accept `Newton`, which converges unconstrained anyway, so bound only the
        # first-order methods.
        prob = if method === :Newton
            Optimization.OptimizationProblem(f, θ₀)
        else
            nθ = length(m.dᵣ)
            βlo = N[m.f[i] > 1 ? N(_UECM_β_FLOOR) : N(-Inf) for i in 1:nθ]
            # start strictly inside the box: `ind_inf` entries were zeroed above, which sits on the boundary
            @views θ₀[nθ+1:end] .= max.(θ₀[nθ+1:end], βlo)
            Optimization.OptimizationProblem(f, θ₀;
                                             lb = vcat(fill(N(-Inf), nθ), βlo),
                                             ub = fill(N(Inf), 2nθ))
        end
        # obtain solution
        method ∈ keys(optimization_methods) || throw(ArgumentError("The method $(method) is not supported (yet)"))
        # use the BackTracking-line-search variants (see `backtracking_optimization_methods` in
        # models.jl), falling back to the package-wide optimizer for any method without a BackTracking variant.
        opt = get(backtracking_optimization_methods, method, optimization_methods[method])
        # `maxiters` is forwarded (it was previously silently ignored); `g_tol` (when set) maps to
        # Optim's gradient tolerance so the solve can stop before over-converging.
        solve_kwargs = isnothing(g_tol) ? (; maxiters = maxiters, abstol = abstol, reltol = reltol) :
                                          (; maxiters = maxiters, abstol = abstol, reltol = reltol, g_abstol = g_tol)
        sol = Optimization.solve(prob, opt; solve_kwargs...)
        # check convergence
        if Optimization.SciMLBase.successful_retcode(sol.retcode)
            if verbose
                @info """$(method) optimisation converged after $(@sprintf("%1.2e", sol.stats.time)) seconds (Optimization.jl return code: $("$(sol.retcode)"))"""
            end
            m.θᵣ .= sol.u;
            m.θᵣ[ind_inf] .= N(Inf);
            m.status[:params_computed] = true;
            set_xᵣ!(m);
            set_yᵣ!(m);
        else
            throw(ConvergenceError(method, sol.retcode))
        end
    end

    return m, sol
end
