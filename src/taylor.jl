########################################################################################################
# First-order propagation: the standard deviation of a metric from its gradient, for all models (σₓ)
#
# Write ε = G - ⟨G⟩ for the deviation of the matrix of a random network from its expected value. `σₓ` is the standard deviation of the
# first-order term of the Taylor series of the metric around the expected matrix, L = Σ_ij ∂X/∂g_ij ε_ij.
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
