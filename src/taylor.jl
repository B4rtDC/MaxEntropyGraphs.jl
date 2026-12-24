########################################################################################################
# First-order propagation (σₓ) and an estimate of what it leaves out (taylor_error)
#
# Write ε = G - ⟨G⟩ for the deviation of the matrix of a random network from its expected value. The Taylor series of a
# metric around the expected matrix is
#
#   X(G) = X(⟨G⟩) + L + R,   L = Σ_ij ∂X/∂g_ij ε_ij  (first order),   R = all higher orders
#
# `σₓ` is the standard deviation of L, and `X(⟨G⟩)` the expected value up to first order. Both are exact for the linear part.
# `taylor_error` estimates the contribution of R to the expected value (the bias of X(⟨G⟩)) and to the standard deviation.
########################################################################################################

# ---- the moments that the expansion needs -----------------------------------------------------------------
# How the entries (i,j) and (j,i) depend on each other
struct _IndependentEntries end   # not at all (directed models without reciprocity, bipartite models)
struct _SameEntry end            # they are the same variable (undirected models)
# in the RBCM and the CRWCM: a matrix with the covariances

struct _Expansion{M<:AbstractMatrix, C}
    mean::M   # expected values
    sd::M     # standard deviations
    cov::C    # covariance of the entries (i,j) and (j,i)
end

function _expected_matrices(m, layer::Symbol)
    if layer === :binary
        m.status[:G_computed] ? nothing : throw(ArgumentError("The expected values (m.Ĝ) must be computed for `m` before computing the standard deviation of metric `X`, see `set_Ĝ!`"))
        m.status[:σ_computed] ? nothing : throw(ArgumentError("The standard deviations (m.σ) must be computed for `m` before computing the standard deviation of metric `X`, see `set_σ!`"))
        return m.Ĝ, m.σ
    elseif layer === :weighted && m isa Union{UECM, DECM, CReM, DCReM, CRWCM}
        m.status[:W_computed] ? nothing : throw(ArgumentError("The expected weights (m.Ŵ) must be computed for `m` before computing the standard deviation of metric `X`, see `set_Ŵ!`"))
        m.status[:σʷ_computed] ? nothing : throw(ArgumentError("The weight standard deviations (m.σʷ) must be computed for `m` before computing the standard deviation of metric `X`, see `set_σʷ!`"))
        return m.Ŵ, m.σʷ
    end
    throw(ArgumentError(m isa Union{UECM, DECM, CReM, DCReM, CRWCM} ? "Invalid layer, only :binary and :weighted are accepted" :
                                                                      "Invalid layer, the $(nameof(typeof(m))) only has a :binary layer"))
end

_expansion(m::Union{UBCM, UECM, CReM}, layer::Symbol) = _Expansion(_expected_matrices(m, layer)..., _SameEntry())
_expansion(m::Union{DBCM, DECM, DCReM, BiCM}, layer::Symbol) = _Expansion(_expected_matrices(m, layer)..., _IndependentEntries())
_expansion(m::RBCM, layer::Symbol) = _Expansion(_expected_matrices(m, layer)..., _cov_dyads(m))
_expansion(m::CRWCM, layer::Symbol) = _Expansion(_expected_matrices(m, layer)..., layer === :weighted ? _covʷ(m) : _cov_dyads(m))
function _expansion(m::DBiCM, layer::Symbol, channel::Symbol)
    layer === :binary || throw(ArgumentError("Invalid layer, the DBiCM only has a :binary layer"))
    m.status[:G_computed] ? nothing : throw(ArgumentError("The expected values (m.Ĝ⁺/m.Ĝ⁻) must be computed for `m` first, see `set_Ĝ!`"))
    m.status[:σ_computed] ? nothing : throw(ArgumentError("The standard deviations (m.σ⁺/m.σ⁻) must be computed for `m` first, see `set_σ!`"))
    channel === :both && return _Expansion(vcat(m.Ĝ⁺, m.Ĝ⁻), vcat(m.σ⁺, m.σ⁻), _IndependentEntries())
    return _channel_id(channel) === :plus ? _Expansion(m.Ĝ⁺, m.σ⁺, _IndependentEntries()) : _Expansion(m.Ĝ⁻, m.σ⁻, _IndependentEntries())
end

# ---- first order: shared by the σₓ methods of all models --------------------------------------------------
function _metric_gradient(X::Function, M::AbstractMatrix, gradient_method::Symbol)
    gradient_method === :ForwardDiff && return ForwardDiff.gradient(X, M)
    gradient_method === :ReverseDiff && return ReverseDiff.gradient(X, M)
    if gradient_method === :Zygote
        # Zygote evaluates `X` on the matrix itself, so a metric that works in place would change the model. The gradient of a
        # metric that does not depend on the entries (a constant, a count of entries above a threshold) is `nothing`.
        ∇X = Zygote.gradient(X, copy(M))[1]
        return isnothing(∇X) ? zero(M) : ∇X
    end
    throw(ArgumentError("Invalid gradient method, only :ForwardDiff, :ReverseDiff and :Zygote are accepted"))
end

# Variance of L = Σ_ij ∇_ij ε_ij. Different dyads are independent, so only the covariance within a dyad remains. All sums
# run over ordered pairs.
_linear_variance(e::_Expansion{<:Any, _IndependentEntries}, ∇X) = sum((e.sd .* ∇X) .^ 2)
# a_ij ≡ a_ji, so Cov(a_ij, a_ji) = σ²[a_ij] and σ²[X] = Σ σ²∇² + Σ σ²∇∇ᵀ = Σ σ² ∇ (∇ + ∇ᵀ), fused into a single broadcast
_linear_variance(e::_Expansion{<:Any, _SameEntry}, ∇X) = max(sum(e.sd .^ 2 .* ∇X .* (∇X .+ transpose(∇X))), 0)
function _linear_variance(e::_Expansion{<:Any, <:AbstractMatrix}, ∇X)
    own = sum((e.sd .* ∇X) .^ 2)
    total = own + sum(e.cov .* ∇X .* transpose(∇X))
    # The two parts cancel if the metric does not vary, such as a_ij - a_ji for a pair of nodes that only has reciprocated links.
    # What remains is rounding, and it can be negative.
    return total < 64 * eps(typeof(own)) * own ? zero(total) : total
end

_first_order_sigma(e::_Expansion, X::Function, gradient_method::Symbol) = sqrt(_linear_variance(e, _metric_gradient(X, e.mean, gradient_method)))

# ---- what the first order leaves out ------------------------------------------------------------------------
# the matrix of a sampled network, in the form in which the metric reads the expected matrix. The nodes of the two layers come
# from the model: in a sample some nodes have no links, so the layers cannot be derived from the sample itself.
_sample_matrix(m, G, layer::Symbol, channel) = layer === :weighted ? _weight_matrix(G) : _binary_matrix(G)
_sample_matrix(m::BiCM, G, layer::Symbol, channel) = _binary_matrix(G)[m.⊥nodes, m.⊤nodes]
function _sample_matrix(m::DBiCM, G, layer::Symbol, channel::Symbol)
    A = _binary_matrix(G)
    B⁺, B⁻ = A[m.⊥nodes, m.⊤nodes], permutedims(A[m.⊤nodes, m.⊥nodes])
    return channel === :both ? vcat(B⁺, B⁻) : _channel_id(channel) === :plus ? B⁺ : B⁻
end

# X and L for each sampled network
function _sample_expansion(m, X::Function, ∇X::AbstractMatrix, e::_Expansion, n::Int, layer::Symbol, channel, rng::AbstractRNG)
    x, l = Vector{Float64}(undef, n), Vector{Float64}(undef, n)
    # draw a few networks at a time (one per thread), as in `ensemble_zscores`. The seeds are those of `rand(m, n; rng=rng)`.
    seeds = rand(rng, UInt64, n)
    for part in Iterators.partition(1:n, Threads.nthreads())
        sample = Vector{Matrix{Float64}}(undef, length(part))
        Threads.@threads for i in eachindex(sample)
            A = _sample_matrix(m, rand(m; rng=Xoshiro(seeds[part[i]])), layer, channel)
            sample[i] = A
            l[part[i]] = sum(∇X .* (A .- e.mean))
        end
        # one by one, because `X` is a function of the user and may not be safe to run in parallel
        for (k, A) in zip(part, sample)
            x[k] = X(A)
        end
    end
    return x, l
end

# Mean and variance of X from a sample of X and L, given that L has mean zero and a known variance. This is regression on a
# control variate: the known moments of L replace the sampled ones, so only the scatter of X around the regression line
# contributes to the error of the estimates.
#
# The variance of X then contains β² times the known variance of L. This needs two conditions:
# - The sample contains the variation of L. A few rare links with a large derivative can dominate the known variance, and be
#   missing from the sample or have a smaller effect on X than the derivative suggests (√w at a small expected weight). The slope
#   comes from the other links, and multiplying it by the known variance is wrong. `represented` is true if the variance of L in
#   the sample agrees with the known one, within three standard errors. If not, the estimates are those of an ordinary sample.
# - X follows L. For normal variables the regression reduces the variance of the estimate of σ² by the factor 1 - R⁴, so there is
#   little to gain if L explains less than half of the variance (R² < 1/2), while the first problem is harder to detect. In that
#   case the ordinary sample variance is used, also if the first condition holds. The mean always benefits from the regression.
function _control_variate(x::Vector{Float64}, l::Vector{Float64}, var_l::Float64)
    n = length(x)
    x̄, l̄ = sum(x) / n, sum(l) / n
    dx, dl = x .- x̄, l .- l̄
    s_xx, s_ll = sum(abs2, dx), sum(abs2, dl)
    spread = sum(d -> (d^2 - s_ll / n)^2, dl) / (n - 1)      # variance of the squared deviations of L
    represented = s_ll > 0 && var_l > 0 && abs(s_ll / (n - 1) - var_l) <= 3 * sqrt(spread / n)
    # the ordinary sample
    μ, σ², R² = x̄, s_xx / (n - 1), 0.0
    μ_se = sqrt(σ² / n)
    u = abs2.(dx)
    if represented && !all(==(first(x)), x)
        β = sum(dx .* dl) / s_ll
        R² = β^2 * s_ll / s_xx
        r = dx .- β .* dl
        s_rr = sum(abs2, r) / (n - 2)
        μ = x̄ - β * l̄
        μ_se = sqrt(s_rr * (1 / n + l̄^2 / s_ll))
        if R² >= 0.5
            σ² = s_rr + β^2 * var_l
            # influence of a single network on σ²: its squared residual, and its effect on the slope
            u = abs2.(r) .+ (2β * var_l * n / s_ll) .* r .* dl
        end
    end
    σ²_se = sqrt(sum(abs2, u .- sum(u) / n) / (n - 1) / n)
    return (μ = μ, μ_se = μ_se, σ² = σ², σ²_se = σ²_se, R² = R², represented = represented)
end

# Random matrices with independent dyads, the standard deviations of the entries and the covariance within a dyad
_signs(rng::AbstractRNG, M::AbstractMatrix) = rand(rng, (-1.0, 1.0), size(M))
_probe(e::_Expansion{<:Any, _IndependentEntries}, rng::AbstractRNG) = _signs(rng, e.sd) .* e.sd
function _probe(e::_Expansion{<:Any, _SameEntry}, rng::AbstractRNG)
    s = _signs(rng, e.sd)
    return [(i < j ? s[i,j] : s[j,i]) * e.sd[i,j] for i in axes(s, 1), j in axes(s, 2)]
end
function _probe(e::_Expansion{<:Any, <:AbstractMatrix}, rng::AbstractRNG)
    # two signs per dyad, which are equal with probability (1 + ρ)/2. Their product then has the mean ρ, and the square of each entry
    # is constant, as in the other models.
    u, σ = rand(rng, size(e.sd)...), e.sd
    sign(i, j) = u[i,j] < 1/2 ? -1.0 : 1.0
    return [begin
                ρ = iszero(e.cov[i,j]) ? 0.0 : clamp(e.cov[i,j] / (σ[i,j] * σ[j,i]), -1.0, 1.0)
                σ[i,j] * (i <= j ? sign(i, j) : u[i,j] < (1 + ρ) / 2 ? sign(j, i) : -sign(j, i))
            end for i in axes(u, 1), j in axes(u, 2)]
end

# second derivative of t -> X(M + tZ) at t = 0, i.e. ΣΣ Z_e Z_f ∂²X/∂g_e∂g_f. The metric is evaluated once.
_curvature(X::Function, M::AbstractMatrix, Z::AbstractMatrix) = ForwardDiff.derivative(s -> ForwardDiff.derivative(t -> X(M .+ t .* Z), s), 0.0)

"""
    taylor_error(m::AbstractMaxEntropyModel, X::Function; method=:remainder, n=1000, layer=:binary,
                 channel=:to_top, gradient_method=:ReverseDiff, rng=Random.default_rng())

Estimate the error of the first-order (Taylor) approximation of the metric `X` under the model `m`.

`X(m.Ĝ)` and [`σₓ`](@ref) come from the Taylor series of `X` around the expected matrix, cut off after the first order. This function
estimates what the higher orders add to the expected value and to the standard deviation of `X`. The matrices of the
expected values and the standard deviations must be computed first, as for `σₓ`.

Returns a `NamedTuple` with the fields

- `plugin`: the first-order expected value `X(m.Ĝ)` (`X(m.Ŵ)` for the weighted layer).
- `bias`, `bias_se`: the estimate of `⟨X⟩ - plugin` and its standard error.
- `σ_delta`: the first-order standard deviation, equal to `σₓ(m, X)`.
- `σ`, `σ_se`: the estimate of the standard deviation of `X` and its standard error.
- `method`: the method that was used.

So `plugin + bias` is the corrected expected value, and `σ_delta / σ` shows how much `σₓ` is off.

# Arguments
- `X`: a function of a matrix that returns a number. It must accept the matrix of a network and the expected matrix.
- `method`:
    - `:remainder` (default): draws `n` networks and evaluates both `X` and its linear part ``L = \\sum_{ij} \\partial X/\\partial g_{ij} (g_{ij} - ⟨g_{ij}⟩)`` on each.
      The mean and the variance of ``L`` are known exactly, so only the difference between `X` and a multiple of ``L`` has to be estimated from the sample. All
      orders of the series are included. If `X` is almost linear, the estimates are much more precise than the mean and the standard deviation of the
      same sample. If ``L`` explains less than half of the variance, `σ` is the standard deviation of the sample.
    - `:second_order`: adds only the second order of the series, computed from the second derivative of `X` in `n` random directions. It
      draws no networks, and is meant as a quick check. `X` must accept a matrix of the dual numbers of ForwardDiff. Two things are missing from
      the result. It does not see values that the metric takes far from the expected matrix, such as `ANND = 0` for a node without links.
      And the standard deviation leaves out the squared deviation of a single dyad, both its variance and its covariance with ``L``. If the metric
      contains squares of entries or of degrees, `σ` can therefore be much too small: for the sum of the squared weights it is equal to `σ_delta`.
      The standard errors only measure the scatter over the random directions.
- `n`: the number of networks or random directions.
- `layer`: `:binary` or `:weighted`.
- `channel`: only for the [`DBiCM`](@ref), as in `σₓ`: `:to_top` (default), `:to_bottom` or `:both`.
- `gradient_method`: as in `σₓ`.
- `rng`: the random number generator.

The standard errors assume that `n` is large. If a few unusual networks dominate the variance, as for the sum of the squared weights or for a rare
pattern, `σ_se` is too small for a small sample: with `n = 1000`, the interval `σ ± 1.96σ_se` for the squared weights of the rhesus macaques network
under the [`CReM`](@ref) contains the exact value in about 87 % of the cases instead of 95 %. A sample can also miss these networks altogether. A warning is given if
the variance of ``L`` in the sample differs from its known value, and the estimates are then those of an ordinary sample.

For the metrics that [`metric_sigma`](@ref) supports with `method=:exact`, use that function: it gives the exact values without a sample. The same holds for
[`Vn_sigma`](@ref) and the motifs of the bipartite models. Note that [`metric_mean`](@ref) and [`metric_sigma`](@ref) can differ from `plugin` and `σ_delta`
in the [`RBCM`](@ref) and the [`CRWCM`](@ref), where they take the correlation between the two directions of a dyad into account.

# Examples
```jldoctest taylor_error_docs
julia> model = UBCM(MaxEntropyGraphs.Graphs.smallgraph(:karate));

julia> solve_model!(model); set_Ĝ!(model); set_σ!(model);

julia> res = taylor_error(model, A -> ANND(A, 12), rng=MaxEntropyGraphs.Xoshiro(161)); # a node with a single link

julia> round.((res.plugin, res.σ_delta), digits=2) # first order
(10.07, 5.46)

julia> -3.4 < res.bias < -2.0, 6.3 < res.σ < 7.3     # the expected value is about 7.3 and the standard deviation 6.8
(true, true)
```

See also: [`σₓ`](@ref), [`metric_sigma`](@ref), [`ensemble_zscores`](@ref)
"""
function taylor_error(m::AbstractMaxEntropyModel, X::Function; method::Symbol=:remainder, n::Int=1000, layer::Symbol=:binary,
                      channel::Union{Nothing, Symbol}=nothing, gradient_method::Symbol=:ReverseDiff, rng::AbstractRNG=default_rng())
    method === :remainder || method === :second_order || throw(ArgumentError("Invalid method $(repr(method)), only :remainder and :second_order are accepted"))
    n > 2 || throw(ArgumentError("`n` must be larger than two"))
    m isa DBiCM || isnothing(channel) || throw(ArgumentError("The `channel` keyword is only available for the DBiCM"))
    m isa DBiCM && isnothing(channel) && (channel = :to_top)      # the default of σₓ
    e = m isa DBiCM ? _expansion(m, layer, channel) : _expansion(m, layer)

    plugin = X(copy(e.mean))      # a copy, because `X` may work in place
    plugin isa Real || throw(ArgumentError("`taylor_error` needs a metric that returns a single number, got a $(typeof(plugin))"))
    ∇X = _metric_gradient(X, e.mean, gradient_method)
    var_l = Float64(_linear_variance(e, ∇X))

    if method === :remainder
        x, l = _sample_expansion(m, X, ∇X, e, n, layer, channel, rng)
        lost = count(!isfinite, x)
        lost > 0 && @warn "The metric is not finite for $(lost) of the $(n) sampled networks, so its mean and standard deviation are not defined."
        est = _control_variate(x, l, var_l)
        _warn_taylor_error(x, est, var_l, n)
        bias = est.μ - plugin
    else
        q = [_curvature(X, e.mean, _probe(e, rng)) / 2 for _ in 1:n]
        isfinite(var_l) && all(isfinite, q) || @warn "A derivative of the metric is not finite at the expected matrix, so the second-order estimates are not defined. $(_HINT_DERIVATIVE)"
        # L and the second-order term are uncorrelated (up to the terms of a single dyad), so their variances add up
        est = _control_variate(q, zeros(n), 0.0)
        est = (μ = est.μ, μ_se = est.μ_se, σ² = var_l + est.σ², σ²_se = est.σ²_se)
        bias = est.μ
    end
    σ = sqrt(est.σ²)
    N = precision(m)
    return (plugin = N(plugin), bias = N(bias), bias_se = N(est.μ_se), σ_delta = N(sqrt(var_l)), σ = N(σ),
            σ_se = N(iszero(σ) ? 0.0 : est.σ²_se / 2σ), method = method)
end

const _HINT_DERIVATIVE = "A frequent cause is a root or a division at an entry that is always zero, such as the diagonal: leave these entries out of the metric."

function _warn_taylor_error(x::Vector{Float64}, est, var_l::Float64, n::Int)
    constant = all(==(first(x)), x)
    if !isfinite(var_l)
        @warn "The gradient of the metric is not finite at the expected matrix, so `σₓ` is not defined. The estimates are those of an ordinary sample. $(_HINT_DERIVATIVE)"
    elseif iszero(var_l)
        constant || @warn "The first-order variance is zero, but the metric varies in the sample: `σₓ` contains no information about this metric. The estimates are those of an ordinary sample."
    elseif !est.represented || constant
        @warn "The variation in the $(n) sampled networks does not agree with the first-order variance. The metric or its derivative probably depends on links or patterns that are very rare, or almost certain. The estimates are those of an ordinary sample, which can miss rare networks: use a larger `n`."
    elseif est.R² < 0.1
        @warn "The linear part explains less than 10 % of the variance of the metric: the first-order results are not useful for this metric."
    end
    return nothing
end
