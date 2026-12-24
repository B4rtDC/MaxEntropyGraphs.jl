##################################################################################
# models.jl
#
# This file contains model types and methods for the MaxEntropyGraphs.jl package
##################################################################################


# solver function constants
const optimization_methods = Dict(  :LBFGS      => OptimizationOptimJL.LBFGS(),
                                    :BFGS       => OptimizationOptimJL.BFGS(),
                                    :Newton     => OptimizationOptimJL.Newton())

const AD_methods = Dict(:AutoZygote         => Optimization.AutoZygote(),
                        :AutoForwardDiff    => Optimization.AutoForwardDiff(),
                        :AutoReverseDiff    => Optimization.AutoReverseDiff(),
                        :AutoFiniteDiff     => Optimization.AutoFiniteDiff())

# The enhanced models (UECM/DECM) have a feasible region `yᵢyⱼ < 1` (`βᵢ + βⱼ > 0`); outside it the
# likelihood is not defined (it evaluates to `NaN`). The default HagerZhang / (Strong)Wolfe line searches
# cannot cope with that barrier and stall almost immediately, whereas a BackTracking line search (halve
# the step until the objective is finite and satisfies the Armijo condition) stays in the feasible
# interior and converges — this is exactly the backtracking recipe of Vallarano et al. (2021).
# The enhanced models therefore use these optimizer instances (the other models keep the package-wide
# `optimization_methods`, which work well for their unconstrained domain).
const backtracking_optimization_methods = Dict( :LBFGS  => OptimizationOptimJL.LBFGS( linesearch = OptimizationOptimJL.Optim.LineSearches.BackTracking()),
                                                :BFGS   => OptimizationOptimJL.BFGS(  linesearch = OptimizationOptimJL.Optim.LineSearches.BackTracking()),
                                                :Newton => OptimizationOptimJL.Newton(linesearch = OptimizationOptimJL.Optim.LineSearches.BackTracking()))


"""
    _DEFAULT_FTOL

Default value of the `ftol` keyword of the `solve_model!` methods, used when the caller leaves it at
`nothing` (see [`_ftol_unused_msg`](@ref) for when it does not apply at all).

It bounds the fixed-point increment. On the binary models and on the weighted `CReM`/`DCReM`/`CRWCM` layers
(solved in log-parameter space, see [`_logspace_fixedpoint`](@ref)) that increment is, to first order, the
**relative** constraint residual. On the `UECM` and the `DECM` it is the **absolute** constraint residual.
"""
const _DEFAULT_FTOL = 1e-8


"""
    _UECM_β_FLOOR

Lower bound imposed on the `β` entries of **degree/strength classes of multiplicity `Fᵢ ≥ 2`** when the
[`UECM`](@ref) is solved with a first-order method.

The UECM is defined wherever every pair that actually exists satisfies `yᵢyⱼ < 1`, i.e. `βᵢ + βⱼ > 0` — a
*pairwise* condition, not a per-coordinate one. The only per-coordinate case is the **same-class** pair,
which needs `2βᵢ > 0`; a class of multiplicity `Fᵢ = 1` contains a single vertex and therefore has no
same-class pair, so nothing in the model bounds the sign of its own `βᵢ`.

Applying this floor to every class — as versions up to `v0.7.0` did — is therefore too tight, and it is
not a harmless over-restriction: on 5 of 128 random weighted networks the ML optimum genuinely has a
`βᵢ < 0` on a singleton class, and a solver pinned at the floor reported `Success` with a degree/strength
residual between `0.17` and `2.31`. Singleton classes now get `-Inf` and are held inside the domain by
the objective itself (`L_UECM_reduced` returns `NaN` off it), exactly as the [`DECM`](@ref) does.

The value is deliberately tiny — a feasibility guard, not a regularisation, so it does not move a
well-posed solution. A class whose ML solution genuinely pushes `βᵢ` to the boundary will report that
`βᵢ` sitting at this floor.
"""
const _UECM_β_FLOOR = 1e-10


"""
    _ftol_unused_msg(method::Symbol)

Message warning that an explicitly passed `ftol` is silently ignored by the chosen solution `method`.

`ftol` is an `NLsolve` setting that only ever reaches the `:fixedpoint` path; the `Optimization.jl`
methods discard it without a trace. The `solve_model!` methods therefore default `ftol` to `nothing`, so
that an explicit value (worth warning about) can be told apart from an untouched default (never warn).
"""
_ftol_unused_msg(method::Symbol) = """`ftol` applies to the `:fixedpoint` method only and is ignored by `:$(method)`, so it has no effect on this solve. Use `g_tol` to bound the gradient instead, which for these models is the constraint residual (see `constraint_residual`)."""


"""
    _logspace_fixedpoint(FP!, θ₀, live, ftol, maxiters)

Solve the fixed point `θ = G(θ)` of the (in-place, buffer-returning) map `FP!` in **log-parameter**
space, i.e. solve `u = log(G(exp(u)))` for `u = log(θ)` over the index set `live`, and return the
`(θ, sol)` pair with `θ` back in linear space.

This is the recipe used by the weighted `CReM`/`DCReM`/`CRWCM` layers, whose maps all satisfy
``G_i = θ_i⟨x_i⟩/x_i`` exactly (`x` being the constrained sequence). That identity makes the log-space
increment

```
log(G(exp(u)))_i - u_i = log(⟨x_i⟩/x_i)
```

which is (to first order) the **relative** constraint residual ``⟨x_i⟩/x_i - 1``. `NLsolve`'s `ftol`
bounds the infinity norm of that increment, so in log space `ftol` becomes a relative constraint
tolerance: it is invariant under a rescaling of the weights, unlike the linear-space increment
``|G_i - θ_i| = (θ_i/x_i)|⟨x_i⟩ - x_i|``, whose conversion factor ``x_i/θ_i`` grows as the square of the
weight scale. Working in `u` keeps the iterates feasible, but it also means that only solutions with `θ > 0` can be
found, while the models require no more than positive sums of two rates. [`_solve_rates`](@ref) deals with the others.

Entries outside `live` are **dead channels** (a zero constrained value, for which `log(θ₀) = -Inf` is not
a usable starting point). They are held at their `θ₀` value throughout and returned unchanged, leaving
the caller to pin them to their analytical optimum. The caller is responsible for `live` covering every
index whose value influences the live rows of `FP!`.
"""
function _logspace_fixedpoint(FP!, θ₀::Vector{N}, live::AbstractVector{<:Integer}, ftol::Real, maxiters::Int) where {N}
    θ = copy(θ₀)                    # working parameter vector (dead channels keep their θ₀ value)
    u₀ = N[log(θ₀[i]) for i in live]
    G_log = similar(u₀)             # returned buffer of the log-space map
    FP_log = function (u::Vector)
        @inbounds for (k, i) in enumerate(live)
            θ[i] = exp(u[k])
        end
        G = FP!(θ)
        @inbounds for (k, i) in enumerate(live)
            G_log[k] = log(G[i])
        end
        return G_log
    end
    sol = NLsolve.fixedpoint(FP_log, u₀, method=:anderson, ftol=ftol, iterations=maxiters)
    θ_sol = copy(θ₀)
    @inbounds for (k, i) in enumerate(live)
        θ_sol[i] = exp(sol.zero[k])
    end

    return θ_sol, sol
end


"""
    _rate_root(w, b, s, t₀, gap)

Solve ``\\sum_k w_k/(t + b_k) = s`` for the only root with `t + b[k] > 0` wherever `w[k] > 0`. The start `t₀` may
be any number and `gap` is a buffer. Entries with `w[k] = 0` are ignored. Returns `Inf` if all of them are zero.

The left-hand side decreases from `+∞` to `0` on the domain `t > -b_min`, so the root exists and is unique for every
`s > 0`. It is found in the variable ``u = \\log(t + b_{min})``, the logarithm of the distance to the edge of the
domain, by Newton steps on ``\\log(\\cdot) = \\log(s)`` that are safeguarded by bisection. That distance can be many
orders of magnitude smaller than `t` itself, for a pair of nodes with a very large weight, so an absolute tolerance on
`t` would not do. The bracket is exact: every denominator is at least the distance, which gives the upper end, and
the term with the smallest `b` alone gives the lower end.
"""
function _rate_root(w::AbstractVector{N}, b::AbstractVector{N}, s::N, t₀::N, gap::AbstractVector{N}) where {N<:Real}
    b_min = N(Inf); w_min = zero(N); w_sum = zero(N)
    @inbounds for k in eachindex(w, b)
        iszero(w[k]) && continue
        w_sum += w[k]
        if b[k] < b_min
            b_min = b[k]; w_min = w[k]
        end
    end
    iszero(w_sum) && return N(Inf)
    @inbounds for k in eachindex(w, b)
        gap[k] = iszero(w[k]) ? N(Inf) : b[k] - b_min
    end
    lo = log(w_min / s); hi = log(w_sum / s); target = log(s)
    u = t₀ + b_min > 0 ? clamp(log(t₀ + b_min), lo, hi) : hi
    for _ in 1:100
        δ = exp(u); value = zero(N); slope = zero(N)
        @inbounds @simd for k in eachindex(w, gap)
            r = 1 / (δ + gap[k])
            value += w[k] * r
            slope += w[k] * r * r
        end
        mismatch = log(value) - target
        abs(mismatch) <= 4 * eps(N) && break
        mismatch > 0 ? (lo = u) : (hi = u)
        hi - lo <= 2 * eps(N) * max(one(N), abs(u)) && break
        step = u + mismatch * value / (δ * slope)
        u = lo < step < hi ? step : (lo + hi) / 2
    end

    t = exp(u) - b_min

    # the distance can be too small to be stored next to `b_min`: stay strictly inside the domain
    return t + b_min > 0 ? t : nextfloat(-b_min)
end


# Limits of `_accelerated_ascent!`: when the Newton steps start, and when they are given up.
const _ASCENT_SWEEPS = 50
const _ASCENT_REJECTIONS = 3
const _ASCENT_PATIENCE = 10


"""
    _accelerated_ascent!(x, sweep!, state, newton!, weight, ftol, maxiters)

Repeat the exact block update `sweep!(x)` until the constraints are met. `state(x)` returns the log-likelihood, an
estimate of its rounding error and the largest relative constraint residual. `newton!(x)` takes one damped Newton step on
all parameters together and returns whether it succeeded. Returns `(converged, iterations, residual)`, with the solution
in `x`.

A sweep maximises the likelihood over one parameter (or one block) at a time, so it never decreases the likelihood. It can
be slow: if a hub carries most of the weight of its neighbour, the data determine the sum of the two rates well but their
difference hardly, and thousands of sweeps are needed. Two measures deal with this:

1. The sweeps are combined with Anderson acceleration (memory 5). The least-squares problem is weighted by the strengths
   (`weight`), so that a change counts relative to the size of the parameter it belongs to. An extrapolation that decreases
   the likelihood is discarded. The history of the good points is kept: without it, the next two sweeps lead to the same
   bad extrapolation again. The extrapolated point need not lie inside the domain of the likelihood: an exact update is
   defined for all real values of the other parameters and returns a point inside the domain.
2. If $(_ASCENT_REJECTIONS) extrapolations have been discarded, or after $(_ASCENT_SWEEPS) sweeps, every sweep is preceded by a
   Newton step. It uses the curvature in all directions, so the slow direction is no obstacle, but it needs a matrix with
   one row and column per node and a factorisation of it. This is why it is not used from the start. If neither the
   likelihood nor the residual improves in $(_ASCENT_PATIENCE) iterations with a Newton step, the accelerated sweeps continue until
   `maxiters`. This happens for networks with link probabilities that are zero or one up to rounding.

`performance/robustness/rates.jl` compares the result with the other solvers.
"""
function _accelerated_ascent!(x::Vector{N}, sweep!, state, newton!, weight::AbstractVector, ftol::Real, maxiters::Int) where {N<:Real}
    start = copy(x)                 # the point where the current sweep starts
    good  = copy(x)                 # the last sweep that did not decrease the likelihood
    points = Vector{Vector{N}}(); changes = Vector{Vector{N}}()
    L_good = N(-Inf); best = N(Inf); iteration = 0

    # accelerated sweeps, until `limit` iterations have been done or `patience` extrapolations have been discarded
    accelerate! = function (limit, patience)
        empty!(points); empty!(changes); L_good = N(-Inf)
        while iteration < min(limit, maxiters) && patience > 0
            iteration += 1
            copyto!(start, x)
            sweep!(x)
            L, rounding, residual = state(x)
            residual <= ftol && return true
            best = min(best, residual)
            if !(L >= L_good - rounding)
                isempty(points) && break        # not even a plain sweep gives a finite likelihood
                copyto!(x, good); L_good = N(-Inf); patience -= 1
                continue
            end
            L_good = L; copyto!(good, x)
            push!(points, copy(x)); push!(changes, weight .* (x .- start))
            if length(points) > 6
                popfirst!(points); popfirst!(changes)
            end
            length(points) == 1 && continue
            Δc = reduce(hcat, [changes[k+1] .- changes[k] for k in 1:length(changes)-1])
            Δp = reduce(hcat, [points[k+1] .- points[k] for k in 1:length(points)-1])
            scale = [max(maximum(abs, c), floatmin(N)) for c in eachcol(Δc)]
            if all(isfinite, Δc)
                # The pseudo-inverse also deals with the gauge direction of the directed models. `Float64` is accurate
                # enough for the coefficients, and `LinearAlgebra` has no pseudo-inverse for `BigFloat`.
                inverse = pinv(Float64.(Δc ./ scale'); rtol=max(Float64(eps(N)), eps(Float64))^(3/4))
                x .-= Δp * (N.(inverse * Float64.(changes[end])) ./ scale)
            end
            all(isfinite, x) || copyto!(x, good)
        end
        copyto!(x, good)
        return false
    end

    # Newton steps and plain sweeps in turn, until neither the likelihood nor the residual improves
    newton_steps! = function ()
        L_best = N(-Inf); idle = 0
        while iteration < maxiters && idle < _ASCENT_PATIENCE
            iteration += 1; idle += 1
            for step! in (newton!, sweep!)
                step!(x) === false && continue
                L, rounding, residual = state(x)
                residual <= ftol && return true
                if L > L_best + rounding || residual < best / 2
                    idle = 0
                end
                L_best = max(L, L_best); best = min(best, residual)
            end
        end
        copyto!(good, x)
        return false
    end

    converged = accelerate!(_ASCENT_SWEEPS, _ASCENT_REJECTIONS) || newton_steps!() || accelerate!(maxiters, maxiters)

    return converged, iteration, converged ? state(x)[3] : best
end


"""
    _newton_step!(x, H, g, state, damping)

Move `x` along the Newton direction `H \\ g`, with `g` the gradient of the log-likelihood and `H` minus its Hessian (both
triangles filled, overwritten). The step is halved until the likelihood `state(x)[1]` increases enough. Returns `false`, with
`x` unchanged, if there is no such step.

`H` is positive semi-definite. It is scaled to a unit diagonal, which makes the step independent of the unit of the
weights, and `damping` times the largest element of the scaled gradient is added to the diagonal. This deals with directions in
which the likelihood is constant (a constant added to all out-rates and subtracted from all in-rates) or almost constant (the
network falls apart into components, up to links with a very small probability). An undamped step moves so far in these
directions that the differences between the rates are lost by rounding. The convergence stays fast, because the gradient
goes to zero.
"""
function _newton_step!(x::Vector{N}, H::Matrix{N}, g::Vector{N}, state, damping::Real) where {N<:Real}
    n = length(x)
    L, _, _ = state(x)
    scale = N[1 / sqrt(H[i, i]) for i in 1:n]
    (isfinite(L) && all(isfinite, scale) && all(isfinite, g)) || return false
    H .*= scale .* scale'
    ridge₀ = N(damping) * maximum(abs, scale .* g)
    for ridge in (ridge₀ + 4 * eps(N), ridge₀ + 64 * n * eps(N))
        @inbounds for j in 1:n
            for i in 1:j-1
                H[i, j] = H[j, i]       # a failed factorisation has overwritten the upper triangle
            end
            H[j, j] = 1 + ridge
        end
        F = cholesky!(Symmetric(H, :U), check=false)
        issuccess(F) || continue
        direction = scale .* (F \ (scale .* g))
        gain = dot(g, direction)
        (all(isfinite, direction) && gain >= 0) || continue
        x₀ = copy(x); λ = one(N)
        for _ in 1:60
            x .= x₀ .+ λ .* direction
            L_new, rounding, _ = state(x)
            L_new >= L + N(1e-4) * λ * gain - rounding && return true
            λ /= 2
        end
        copyto!(x, x₀)
    end
    return false
end


"""
    _unreachable_strengths(s, ftol)
    _unreachable_strengths(s_out, s_in, ftol)

Return a message if no network has the given strengths up to a relative error of `ftol`, and `nothing` otherwise.

Every link adds its weight to the strength of both of its nodes, so no node can have a larger strength than all others
together. In a directed network, the out-strengths and the in-strengths must also have the same sum. Strengths that
come from a network always satisfy this. Strengths that the user supplies may not, and the likelihood then has no maximum.
"""
function _unreachable_strengths(s::AbstractVector, ftol::Real)
    ftol = max(ftol, 16 * eps(float(eltype(s))))    # the sums are rounded, which matters for `Float32`
    total = sum(s)
    nodes = findall(sᵢ -> 2 * sᵢ - total > ftol * total, s)
    return isempty(nodes) ? nothing : "No network has these strengths: node $(only(nodes)) has a larger strength than all other nodes together."
end

function _unreachable_strengths(s_out::AbstractVector, s_in::AbstractVector, ftol::Real)
    ftol = max(ftol, 16 * eps(float(eltype(s_out))))
    total_out = sum(s_out); total_in = sum(s_in); total = total_out + total_in
    abs(total_out - total_in) > ftol * total && return "No network has these strengths: the out-strengths sum to $(total_out) and the in-strengths to $(total_in)."
    nodes = findall(i -> s_out[i] + s_in[i] - total / 2 > ftol * total, eachindex(s_out, s_in))
    return isempty(nodes) ? nothing : "No network without self-loops has these strengths: the out- and in-strength of node $(first(nodes)) together exceed the total weight of the network."
end


"""
    _check_strengths(model, degree => strength...)

Throw an `ArgumentError` if a node has links but no strength, or a strength but no links.

Such a pair of constraints has no solution: a link has a positive weight. The constructors only warn about zero values,
because a node without links in one direction is fine in the directed models.
"""
function _check_strengths(model::Symbol, sequences::Pair...)
    for (d, s) in sequences
        nodes = findall(i -> iszero(d[i]) != iszero(s[i]), eachindex(d, s))
        isempty(nodes) || throw(ArgumentError("The $(model) model has no solution: node(s) $(join(nodes, ", ")) have links but zero strength in the same direction, or a strength but no links."))
    end
    return nothing
end


"""
    _rate_ascent!(θ, s, p, ftol, maxiters)

Solve ``\\sum_{j ≠ i} p_{ij}/(θ_i + θ_j) = s_i`` for all `i` (the `CReM`) with exact updates of one node at a time. See
[`_accelerated_ascent!`](@ref). `p(i, j)` returns the probability of a link and must be zero for `i == j`.
"""
function _rate_ascent!(θ::Vector{N}, s::Vector{N}, p::P, ftol::Real, maxiters::Int) where {N<:Real, P}
    unreachable = any(iszero, s) ? "Node(s) $(join(findall(iszero, s), ", ")) have no links. Remove them from the network, or use a gradient-based method." :
                                   _unreachable_strengths(s, ftol)
    isnothing(unreachable) || (@warn unreachable; return false, 0, N(Inf))
    n = length(θ); w = zeros(N, n); gap = zeros(N, n)
    sweep! = function (θ)
        for i in 1:n
            @inbounds for j in 1:n
                w[j] = p(i, j)
            end
            θ[i] = _rate_root(w, θ, s[i], θ[i], gap)
        end
    end
    state = function (θ)
        L = zero(N); size = zero(N); residual = zero(N)     # `size`: sum of the absolute values of all terms of `L`
        @inbounds for i in 1:n
            expected = zero(N); acc = zero(N)
            for j in 1:n
                pij = p(i, j)
                iszero(pij) && continue
                expected += pij / (θ[i] + θ[j])
                if j < i
                    term = pij * log_nan(θ[i] + θ[j])
                    acc += term; size += abs(term)
                end
            end
            L += acc - θ[i] * s[i]
            size += abs(θ[i] * s[i])
            residual = max(residual, abs(expected / s[i] - 1))
        end
        return L, (8 + sqrt(N(n))) * eps(N) * size, residual
    end
    newton! = function (θ)
        H = zeros(N, n, n); g = copy(s)
        @inbounds for j in 1:n, i in 1:n
            pij = p(i, j)
            iszero(pij) && continue
            expected = pij / (θ[i] + θ[j])
            H[i, j] = expected / (θ[i] + θ[j])
            H[j, j] += H[i, j]
            g[j] -= expected
        end
        g .*= -1
        return _newton_step!(θ, H, g, state, 1e-8)
    end

    return _accelerated_ascent!(θ, sweep!, state, newton!, s, ftol, maxiters)
end


"""
    _rate_ascent!(θ_out, θ_in, s_out, s_in, p, ftol, maxiters)

Solve ``\\sum_{j} p_{ij}/(θ^{out}_i + θ^{in}_j) = s^{out}_i`` for all `i` and ``\\sum_{i} p_{ij}/(θ^{out}_i + θ^{in}_j) =
s^{in}_j`` for all `j` (the `DCReM` and each block of the `CRWCM`). The out-rates do not appear in each other's
equations, so all of them are updated exactly for given in-rates, and the other way around. Only entries with a
positive strength are solved for. The other rates are left as they are. See [`_accelerated_ascent!`](@ref).
"""
function _rate_ascent!(θ_out::AbstractVector{N}, θ_in::AbstractVector{N}, s_out::Vector{N}, s_in::Vector{N}, p::P,
                       ftol::Real, maxiters::Int) where {N<:Real, P}
    unreachable = _unreachable_strengths(s_out, s_in, ftol)
    isnothing(unreachable) || (@warn unreachable; return false, 0, N(Inf))
    rows = findall(!iszero, s_out); cols = findall(!iszero, s_in)
    a = θ_out[rows]; b = θ_in[cols]     # `a` follows from `b`, which is the state of the iteration
    sr = s_out[rows]; sc = s_in[cols]
    w_row = zeros(N, length(cols)); gap_row = zeros(N, length(cols))
    w_col = zeros(N, length(rows)); gap_col = zeros(N, length(rows))
    update_rows! = function (b)
        for k in eachindex(rows)
            @inbounds for l in eachindex(cols)
                w_row[l] = p(rows[k], cols[l])
            end
            a[k] = _rate_root(w_row, b, sr[k], a[k], gap_row)
        end
    end
    sweep! = function (b)
        update_rows!(b)
        for l in eachindex(cols)
            @inbounds for k in eachindex(rows)
                w_col[k] = p(rows[k], cols[l])
            end
            b[l] = _rate_root(w_col, a, sc[l], b[l], gap_col)
        end
    end
    expected_in = zeros(N, length(cols))
    state = function (b)
        L = zero(N); size = zero(N); residual = zero(N)     # `size`: sum of the absolute values of all terms of `L`
        expected_in .= zero(N)
        @inbounds for k in eachindex(rows)
            expected = zero(N); acc = zero(N)
            for l in eachindex(cols)
                pkl = p(rows[k], cols[l])
                iszero(pkl) && continue
                expected += pkl / (a[k] + b[l])
                expected_in[l] += pkl / (a[k] + b[l])
                term = pkl * log_nan(a[k] + b[l])
                acc += term; size += abs(term)
            end
            L += acc - a[k] * sr[k]
            size += abs(a[k] * sr[k])
            residual = max(residual, abs(expected / sr[k] - 1))
        end
        @inbounds for l in eachindex(cols)
            L -= b[l] * sc[l]
            size += abs(b[l] * sc[l])
            residual = max(residual, abs(expected_in[l] / sc[l] - 1))
        end
        return L, (8 + sqrt(N(length(rows) + length(cols)))) * eps(N) * size, residual
    end
    # Newton step on the likelihood as a function of `b` alone, with the optimal `a` for every `b`. This function is concave
    # as well. Minus its Hessian is the Schur complement of the diagonal block of `a`, a matrix with zero row sums: the
    # diagonal follows from the other elements, all of the same sign, without loss of precision.
    newton! = function (b)
        update_rows!(b)
        C = zeros(N, length(rows), length(cols)); g = .-sc
        @inbounds for l in eachindex(cols), k in eachindex(rows)
            pkl = p(rows[k], cols[l])
            iszero(pkl) && continue
            expected = pkl / (a[k] + b[l])
            g[l] += expected
            C[k, l] = expected / (a[k] + b[l])
        end
        C ./= sqrt.(sum(C, dims=2))
        H = transpose(C) * C
        @inbounds for l in eachindex(cols)
            H[l, l] = zero(N)
            H[l, l] = sum(@view H[:, l])
            for k in eachindex(cols)
                k == l || (H[k, l] = -H[k, l])
            end
        end
        done = _newton_step!(b, H, g, b -> (update_rows!(b); state(b)), 1e-3)
        done || update_rows!(b)
        return done
    end
    result = _accelerated_ascent!(b, sweep!, state, newton!, sc, ftol, maxiters)
    θ_out[rows] .= a; θ_in[cols] .= b

    return result
end


"""
    _solve_binary_layer!(model; kwargs...)

Solve the binary layer `model` of a two-step model. If that fails, explain which layer failed and what can help, and throw the
original error.
"""
function _solve_binary_layer!(model; method::Symbol, kwargs...)
    try
        solve_model!(model; method=method, kwargs...)
    catch e
        if e isa ConvergenceError || _anderson_broke(e)
            isolated = model isa UBCM ? findall(iszero, model.d) : Int[]
            advice = !isempty(isolated) ? " Node(s) $(join(isolated, ", ")) have no links: remove them from the network." :
                     method == :fixedpoint ? " Try `method_conditional = :BFGS`." : ""
            @warn "The binary layer ($(nameof(typeof(model)))) could not be solved, so the weighted layer was not attempted.$(advice)"
        end
        rethrow()
    end
    return model
end


"""
    _solve_rates(FP!, ascent!, θ₀, live, ftol, maxiters, verbose)

Solve the weighted layer of the `CReM`, `DCReM` or `CRWCM` with `method = :fixedpoint`, and return `(θ, sol, converged)`.

The first attempt is [`_logspace_fixedpoint`](@ref) on the map `FP!`. It is fast, but it iterates on `log(θ)` and can
only reach solutions in which every rate is positive. The model requires no more than positive **sums** ``θ_i + θ_j``,
and a node whose strength is large compared to that of its neighbours has a negative rate. This is common in networks
with heterogeneous weights, and the first attempt then fails within a few dozen evaluations. In that case
`ascent!(θ)` solves the same equations without the restriction, see [`_rate_ascent!`](@ref).
"""
function _solve_rates(FP!, ascent!, θ₀::Vector{N}, live::AbstractVector{<:Integer}, ftol::Real, maxiters::Int, verbose::Bool) where {N}
    attempt = try
        _logspace_fixedpoint(FP!, θ₀, live, ftol, maxiters)
    catch e
        _anderson_broke(e) || rethrow()
        nothing
    end
    if !isnothing(attempt) && NLsolve.converged(attempt[2])
        verbose && @info "Fixed point iteration converged after $(attempt[2].iterations) iterations"
        return attempt[1], attempt[2], true
    end
    verbose && @info "No solution with positive rates found; continuing with block coordinate ascent, which allows negative rates"
    θ = copy(θ₀)
    converged, iterations, residual = ascent!(θ)
    if converged
        verbose && @info "Block coordinate ascent converged after $(iterations) sweeps"
    elseif iterations > 0       # otherwise the ascent has explained why it did not start
        @warn """`:fixedpoint` stopped after $(iterations) sweeps with a relative strength residual of $(residual) (ftol = $(ftol)).
        If this residual is acceptable, use a larger `ftol`. Otherwise, try a larger `maxiters` or `method = :BFGS`.
        The usual cause is a binary layer that is nearly deterministic, i.e., with link probabilities that are zero or one up to rounding: it may be impossible to represent the solution."""
    end

    # same fields as the solution of the UECM and the DECM, which are solved by block coordinate ascent as well
    θ[setdiff(eachindex(θ), live)] .= N(Inf)
    return θ, (zero = θ, iterations = iterations, residual = residual, converged = converged), converged
end


"""
    _ECM_LOGCAP

Cap on `|log x|` and `|log y|` inside the `UECM`/`DECM` `:fixedpoint` block solvers.

A degenerate constraint (a saturated degree, or a class whose links all carry weight 1) puts the optimum
at an infinite parameter, and the two-dimensional Newton polish will march towards it. `exp(±80)` is
`10^±35`, which keeps every pair product `xᵢxⱼ·yᵢyⱼ` representable in `Float64` while being far enough
out that the constraint it is chasing is already satisfied to well below `eps()`.
"""
const _ECM_LOGCAP = 80.0


"""
    _monotone_root(φ, lo, hi, target, v0; maxit)

Solve `φ(v) = target` for a function that is **strictly increasing** on `(lo, hi)` and brackets the
target there, using Newton steps safeguarded by bisection. `φ` returns the tuple `(value, derivative)`.

Used by the `UECM`/`DECM` `:fixedpoint` solvers for the one-dimensional block updates, where the
monotonicity and the bracket are both established analytically (see `UECM_reduced_coordinate_iter!`).
Because every accepted iterate stays inside the initial bracket, the returned root is feasible by
construction — which is the property the Picard recipe those solvers replaced did not have.
"""
function _monotone_root(φ, lo::N, hi::N, target::N, v0::N; maxit::Int=100) where {N<:Real}
    lo < hi || return lo
    v = clamp(v0, nextfloat(lo), prevfloat(hi))
    for _ in 1:maxit
        val, der = φ(v)
        (!isfinite(val) || val > target) ? (hi = v) : (lo = v)
        hi - lo <= eps(N) * max(one(N), abs(hi)) && break
        vn = (isfinite(der) && der > zero(N)) ? v - (val - target) / der : (lo + hi) / 2
        v = (lo < vn < hi) ? vn : (lo + hi) / 2
    end
    return (lo + hi) / 2
end


"""
    AbstractMaxEntropyModel

An abstract type for a MaxEntropyModel. Each model has one or more structural constraints  
that are fixed while the rest of the network is completely random. 
"""
abstract type AbstractMaxEntropyModel end


"""
    ConvergenceError

Exception thrown when the optimisation method does not converge. 

When using and optimisation method from the `Optimisation.jl` framework, the return code of the optimisation method is stored in the `retcode` field.
When using the fixed point iteration method, the `retcode` field is set to `nothing`.

Models that are solved in several independent pieces (such as the two channels of a `DBiCM`) set the
optional `context` field to name the piece that failed; it is `nothing` otherwise.
"""
struct ConvergenceError <: Exception
    method::Symbol
    retcode::Any  # Optimization.jl return code, or `nothing` for the fixed-point method
    context::Union{Nothing, String}  # which sub-problem failed, for models solved in several pieces
end

ConvergenceError(method::Symbol, retcode) = ConvergenceError(method, retcode, nothing)

Base.showerror(io::IO, e::ConvergenceError) = print(io, """method `$(e.method)` did not converge$(isnothing(e.context) ? "" : " for channel $(e.context)")$(isnothing(e.retcode) ? "" : " (Optimization.jl return code: $(e.retcode))")""")


"""
    _ecm_runaway_message(model, iters, residual, ftol, offenders)

Message explaining a `UECM`/`DECM` `:fixedpoint` non-convergence caused by a **runaway constraint**.

A constraint at the edge of its feasible range — a saturated degree (`k = N-1`), or a node whose links all
carry weight `1` (`s = k`) — has its maximum-likelihood parameter at `±∞`. The block-coordinate map
approaches such a point only geometrically (measured rate `0.9998` per sweep), so it cannot reach `ftol`
in any practical number of sweeps, and raising `maxiters` does not help. The gradient methods do reach a
usable answer on these networks, because they are free to travel a long way in `θ` per step.

`offenders` is a list of `description => indices` pairs, already restricted to the classes at fault.
"""
function _ecm_runaway_message(model::AbstractString, iters::Int, residual::Real, ftol::Real,
                              offenders::Vector{<:Pair{<:AbstractString,<:AbstractVector}})
    lines = ["`:fixedpoint` stopped after $(iters) sweeps; best constraint residual reached was $(residual) (ftol = $(ftol)).",
             "This $(model) has a runaway constraint, whose maximum-likelihood parameter is infinite:"]
    for (what, idx) in offenders
        isempty(idx) && continue
        push!(lines, "  • $(what): reduced class(es) $(idx)")
    end
    push!(lines, "The fixed point approaches an infinite parameter only geometrically, so it does not settle")
    push!(lines, "at `ftol`, and raising `maxiters` will not help — it only makes the failure slower. Use")
    push!(lines, "`method = :BFGS` for this network; if the best residual above is good enough for your")
    push!(lines, "purpose, a looser `ftol` will accept it.")
    return join(lines, "\n")
end


# Largest relative constraint residual of a solution found by a gradient-based method: above the first value there is a warning (and
# for the UECM and the DECM a second attempt), above the second value the solution is rejected.
const _RESIDUAL_WARN  = 1e-3
const _RESIDUAL_ERROR = 1e-1


"""
    _rejected(residual, strict)

Whether a solution with this largest relative constraint residual is unusable. With `strict = false` (the caller has set a tolerance of
the optimiser) a large residual can be intended, so only a value that is not finite is rejected.
"""
_rejected(residual::Real, strict::Bool) = !isfinite(residual) || (strict && residual > _RESIDUAL_ERROR)


"""
    _report_residual(residual, method, retcode, strict; hint)

Throw a [`ConvergenceError`](@ref MaxEntropyGraphs.ConvergenceError), with a warning, if a solution is [`_rejected`](@ref), and give a warning if its
largest relative constraint residual is above $(_RESIDUAL_WARN).
"""
function _report_residual(residual::Real, method::Symbol, retcode, strict::Bool; hint::String="Another method can work better: `:fixedpoint`, or a gradient-based one with `analytical_gradient = true`.")
    value = @sprintf("%.1e", residual)
    if _rejected(residual, strict)
        # `Inf` stands for a failure that the solver itself reported
        isinf(residual) || @warn "$(method) stopped at a point that does not reproduce the constraints: the largest relative residual is $(value). The solution is rejected. $(hint)"
        throw(ConvergenceError(method, retcode))
    end
    residual > _RESIDUAL_WARN && @warn "$(method) stopped at a point that does not reproduce the constraints well: the largest relative residual is $(value) (see `constraint_residual`). $(hint)"
    return nothing
end


"""
    _overflows(a, b, f)

Whether `exp(-(a[i] + b[j]))` is too large for a floating-point number, for a pair of classes `i` and `j` that exists. The link is then certain, but
its probability `x / (1 + x)` is computed as `NaN`. `f` contains the number of nodes per class: a class of one node has no pair with itself. Use
`nothing` if `a` and `b` belong to different layers.
"""
function _overflows(a::AbstractVector{N}, b::AbstractVector{N}, f::Union{Nothing, AbstractVector{Int}}) where {N<:Real}
    (isempty(a) || isempty(b)) && return false
    limit = -log(floatmax(N)); lowest = (minimum(a), minimum(b))
    any(<(limit), lowest) && return true
    sum(lowest) < limit || return false
    return any(a[i] + b[j] < limit && (isnothing(f) || i != j || f[i] > 1) for i in eachindex(a), j in eachindex(b))
end

# Whether the parameters `m.θᵣ` give link probabilities that cannot be computed. One method for each binary model.
_links_overflow(::AbstractMaxEntropyModel) = false

"Warning for a solution that is rejected because of [`_overflows`](@ref)"
_warn_overflow(method::Symbol) = @warn "$(method) stopped at parameters that are so large that the probability of some links cannot be computed. The solution is rejected. The usual cause is a network in which many links are certain (a nested network), so that the parameters are infinite. A larger tolerance (`g_tol`, or `ftol` with `:fixedpoint`) stops the solver earlier."


"""
    _store_checked!(store!, m, θ, sol, method, strict, verbose)

Store the solution `sol` of a gradient-based method in the parameters `θ` of the model `m`, by calling `store!()`, and compare it with the
constraints (see [`_report_residual`](@ref)). The return code of an optimiser says why it stopped, not that the solution is correct: with parameters that
overflow, or with very small or large weights, it can report success for a wrong one. A solution with link probabilities that cannot be computed is
rejected as well. If the solution is rejected, `θ` is restored.
"""
function _store_checked!(store!, m::AbstractMaxEntropyModel, θ::AbstractVector, sol, method::Symbol, strict::Bool, verbose::Bool)
    Optimization.SciMLBase.successful_retcode(sol.retcode) || throw(ConvergenceError(method, sol.retcode))
    before = (copy(θ), m.status[:params_computed])
    store!()
    m.status[:params_computed] = true
    residual = constraint_residual(m, relative=true); overflow = _links_overflow(m)
    if overflow || _rejected(residual, strict)
        θ .= before[1]; m.status[:params_computed] = before[2]
    end
    overflow && (_warn_overflow(method); throw(ConvergenceError(method, sol.retcode)))
    _report_residual(residual, method, sol.retcode, strict)
    verbose && @info """$(method) optimisation converged after $(@sprintf("%1.2e", sol.stats.time)) seconds (Optimization.jl return code: $("$(sol.retcode)"))"""
    return nothing
end


# part of the docstring of `solve_model!` for the UECM and the DECM
const _ECM_CHECK_NOTE = """
- **The solution of a gradient-based method is checked against the constraints.** With very large weights (from about ``10^6``) the
  parameters of the strengths are millions of times smaller than those of the degrees. A step of the optimiser can then leave the domain of the
  model, and the optimiser can report success for a wrong solution. If the largest relative residual is above `$(_RESIDUAL_WARN)`,
  `solve_model!` therefore solves the model once more, with the strength parameters in units of one over the mean weight and from a better starting point. It keeps the better solution. This works for weights up to
  about ``10^{11}``, or ``10^9`` if the weights differ by many orders of magnitude. Each of the two attempts can use `maxiters` iterations. If the residual is still above `$(_RESIDUAL_WARN)` there is a warning, and above
  `$(_RESIDUAL_ERROR)` a `ConvergenceError`. If you set `abstol`, `reltol` or `g_tol` yourself, a finite residual only leads to the
  warning. After a second attempt the field `u` of the returned solution contains the scaled parameters. The parameters in the model are always the
  unscaled ones. `:fixedpoint` has an absolute tolerance and does not reach it for weights of this size: it throws a `ConvergenceError`.
"""


"""
    _in_units(objective, gradient!, unit, n)

The functions `objective(θ, p)` and `gradient!(G, θ, p)` (or `nothing`) in terms of `u`, with `θ = u` for the first `n` parameters and
`θ = unit * u` for the others. For `unit = 1` they are returned unchanged.
"""
function _in_units(objective, gradient!, unit::Real, n::Int)
    isone(unit) && return objective, gradient!
    to_θ(u) = vcat(u[1:n], unit .* u[n+1:end])
    return (u, p) -> objective(to_θ(u), p),
           isnothing(gradient!) ? nothing : (G, u, p) -> (gradient!(G, to_θ(u), p); @views G[n+1:end] .*= unit; G)
end


"""
    _solve_enhanced!(m, attempt, θ₀, start, unit, ind_inf, method, strict, verbose)

Solve the [`UECM`](@ref) or the [`DECM`](@ref) with a gradient-based method, check the result against the constraints and store it in `m`.
Returns the solution of `Optimization.jl`.

`attempt(θ₀, unit)` runs the optimiser from `θ₀` with the strength parameters (the second half of `θ`) measured in `unit`s, so that
`θ = unit * u` there. The first attempt has `unit = 1`. Its return code is not enough to accept it. The parameters of the strengths are of
the order of one over the mean weight, whereas those of the degrees are of order one. With weights of ``10^7`` the gradient is about
``10^9``. Once the strength parameters are small, a step of that size leaves the domain of the likelihood, and the line search gives up after 52
halvings, when the step is still too long. The box-constrained solver then restarts from the same point, sees no change, takes this for
convergence and reports success, although the residuals are large.

So the constraints are always checked. If the largest relative residual is above $(_RESIDUAL_WARN), or the first attempt failed, a second attempt starts from
`start` with `unit` equal to one over the mean weight. All parameters are then of order one, at the start and at the solution, for any scale of
the weights. Both changes are needed: in the new units, the default starting point is very far away. The better one of the two solutions is kept. There is a warning if its residual is still above $(_RESIDUAL_WARN), and a [`ConvergenceError`](@ref MaxEntropyGraphs.ConvergenceError) if it is above $(_RESIDUAL_ERROR) or not finite. A failed
solve leaves `m` as it was.

With `strict = false` (the caller has set a tolerance of the optimiser) a large residual can be intended: the second attempt only starts if the
residual is above $(_RESIDUAL_ERROR), and a finite residual gives a warning but no error. Each attempt can use the full number of iterations.
"""
function _solve_enhanced!(m::AbstractMaxEntropyModel, attempt, θ₀::Vector{N}, start::Vector{N}, unit::N, ind_inf::Vector{Int}, method::Symbol, strict::Bool, verbose::Bool) where {N<:Real}
    n = length(θ₀) ÷ 2
    before = (copy(m.θᵣ), m.status[:params_computed])
    # store a solution in the model, return its largest relative constraint residual (`Inf` if the solver reports a failure)
    store! = function (sol, unit)
        Optimization.SciMLBase.successful_retcode(sol.retcode) || return N(Inf)
        m.θᵣ .= sol.u
        m.θᵣ[n+1:end] .*= unit                    # `@views` before this line is a syntax error on Julia 1.10
        m.θᵣ[ind_inf] .= N(Inf)
        m.status[:params_computed] = true
        return constraint_residual(m, relative=true)
    end
    better(a, b) = isfinite(a) && !(a >= b)       # also if b is NaN

    sol = attempt(θ₀, one(N)); scale = one(N); residual = store!(sol, scale)
    if !(residual <= (strict ? _RESIDUAL_WARN : _RESIDUAL_ERROR))       # also if it is NaN
        verbose && @info "$(method) did not reproduce the constraints (largest relative residual: $(residual)); second attempt with the strength parameters in units of one over the mean weight"
        second = attempt(start, unit); residual₂ = store!(second, unit)
        if better(residual₂, residual)
            sol, scale, residual = second, unit, residual₂
        end
    end
    if _rejected(residual, strict)
        m.θᵣ .= before[1]; m.status[:params_computed] = before[2]
    else
        store!(sol, scale)
        set_xᵣ!(m)
        set_yᵣ!(m)
    end
    _report_residual(residual, method, sol.retcode, strict; hint="A possible cause is a parameter that is infinite, for example for a node with only links of weight 1 or with a link to every other node.")
    verbose && @info """$(method) optimisation converged after $(@sprintf("%1.2e", sol.stats.time)) seconds (Optimization.jl return code: $("$(sol.retcode)"))"""

    return sol
end


"""
    softplus(x)

Numerically stable evaluation of `log(1 + exp(x))` (the softplus function).

Computed as `x + log1p(exp(-x))` for positive `x` and as `log1p(exp(x))` otherwise. Both are
mathematically identical to `log(1 + exp(x))`, but they avoid overflow for large positive `x` (hub
nodes / strongly attached vertices) and precision loss for large negative `x`. This matters in
particular for low-precision (`Float32`/`Float16`) solves. The derivative is the logistic sigmoid
`1 / (1 + exp(-x))`, matching the analytical gradients used by the models.

The branch is deliberate. The branch-free form `max(x, 0) + log1p(exp(-abs(x)))` has the same value, but
at exactly `x = 0` automatic differentiation combines the tie rules of `max` and `abs` and returns `-1/2`
or `0` instead of `1/2`. Nodes of degree 1 start at `θ = 0`, so `x = 0` is a common starting point.
"""
@inline softplus(x::Real) = x > zero(x) ? x + log1p(exp(-x)) : log1p(exp(x))


"""
    log1pexpsum(a, b, c)

Numerically stable evaluation of `log(1 + exp(a) + exp(b) + exp(c))` (a four-term log-sum-exp with an
implicit unit term). This is the analog of `softplus` for the RBCM's dyadic normaliser:
``\\ln D_{ij} = \\ln(1 + x_iy_j + x_jy_i + z_iz_j) =`` `log1pexpsum(-(αᵢ+βⱼ), -(αⱼ+βᵢ), -(γᵢ+γⱼ))`.

Computed by factoring out `m = max(0, a, b, c)`, which avoids overflow for large positive arguments and
degrades gracefully for `-Inf` arguments (channels pinned at their analytical optimum contribute an exact
zero: `exp(-Inf) = 0`, and `m ≥ 0` remains finite).
"""
@inline function log1pexpsum(a::T, b::T, c::T) where {T<:Real}
    m = max(zero(T), a, b, c)
    return m + log(exp(-m) + exp(a - m) + exp(b - m) + exp(c - m))
end


# the two ways in which the internal least-squares of the accelerator can fail (see `_anderson_memory_ladder`)
# (a singular triangular system gives a `LAPACKException` up to Julia 1.10, and a `SingularException` in later versions)
_anderson_broke(e) = e isa NLsolve.IsFiniteException || e isa SingularException || e isa LAPACKException

"""
    _anderson_memory_ladder(FP!, θ₀; ftol, maxiters, verbose=false, damped_fallback=false)

Run `NLsolve.fixedpoint` on the Anderson-accelerated map `FP!`, retrying down a ladder of shorter
memories (default → `m=2` → `m=1`) whenever the accelerator fails on its own internal linear
algebra or does not converge, and finally with half a step and no memory. Returns the `NLsolve`
solution object. Shared by every model whose `:fixedpoint` path is Anderson-accelerated: `UBCM`, `DBCM`, `RBCM`, `BiCM` and `DBiCM`.

Two distinct failures land here, and the ladder answers both. The accelerator's least-squares can
emit `NaN` (NLsolve reports `IsFiniteException`) or be reported outright singular
(`SingularException`); both are caught, because both were measured, and both are
cured by keeping less history.

WHY: a bipartite fixed-point map is *gauge-equivariant*. With `g = (1…1, -1…-1)` over the live
entries, `G(θ + c·g) = G(θ) + c·g` exactly — the shift leaves every product `xᵢ·yⱼ` alone and
multiplies the inner sum by `e^c`, which the outer `-log` turns back into `+c`. Two consequences:
`g` is an eigenvector of the Jacobian with eigenvalue **exactly 1** (measured `‖J·g - g‖ ≈ 2e-16`,
next eigenvalue `|λ-1| ≈ 0.06`), and the residual `G(θ) - θ` is completely **blind** to the gauge
component. The residual Jacobian is therefore singular along `g` by construction — measured
`rank = 8` of `9` on a small model.

Anderson acceleration solves a least-squares problem built from residual *differences*, and every
one of those lies in `gᗮ`. The more history it keeps, the sooner that system is rank-deficient and
its internal solve emits `NaN`, which NLsolve reports as an `IsFiniteException`. Measured over 183
random bipartite graphs, failures rise monotonically with the memory: 0 at `m=0`, 2 at `m=2`, 25 at
the default, 75 at `m=20` — and *every* failure is that `NaN`, never a failure to converge in time.

So the remedy is to shrink the least-squares, not to damp it. Damping (`beta=0.5`), which is what
`UBCM` does for its own — different — overflow problem, makes this one WORSE (148/183 against
158/183 for the plain path). Stepping the memory down does work, and `m=0` is plain Picard, which
has no least-squares at all and so cannot hit this failure mode. Measured on the same 183 graphs:
this ladder solves 183/183 in 4551 total iterations, against 10413 for always-Picard (robust but
slow) and 158/183 for the accelerated path alone.

A model with `n` independent gauge directions makes the least-squares rank-deficient by `n`, which
is a *different* regime from the one measured above. The `DBiCM` therefore solves its two channels
separately, so that each call here sees exactly one gauge direction.

The gauge is sufficient but **not necessary**. The `DBCM` and the `RBCM` share it, because their
likelihood sees the out- and in-parameters only through the sums `αᵢ + βⱼ`. The `UBCM` has no gauge
freedom at all, and its map still breaks the accelerator's least-squares on denser inputs: over 147
well-posed random undirected graphs from the shipped default `(:fixedpoint, :degrees)`, the plain
accelerated path failed on **34** — 30 `IsFiniteException` and 4 `SingularException`, never a
timeout — and **all 34** were rescued by a shorter memory (33 at `m=2`, 1 at Picard). The failure
rate tracks density rather than size: 0 of 120 at `p = 0.10`, 13 at `p = 0.20`, 51 at `p = 0.35`,
63 at `p = 0.55`. So the ladder is the remedy for ill-conditioning of that least-squares generally,
and the gauge is just the one case where the rank deficiency is exact and provable.

`damped_fallback=true` appends one further rung, `m=5, beta=0.5`. That is the `UBCM`'s pre-existing
remedy for a *different* problem — `exp` overflow at very large scale, first seen on a 250k-node
graph — and it is kept as a last resort there rather than dropped, even though damping is measurably
the wrong answer to the rank-deficiency above (148/183 against 158/183 for doing nothing at all).

**Up to v0.8.1 the third rung was `m=0`**, and a rung was only left after a breakdown, not if it did not converge. For very dense networks this
matters: the eigenvalues of the recipe are close to 1 there, the default memory breaks and `m=2` can wander. On 100 random graphs with 100 nodes and link
probability 0.95, 48 of which have a finite solution, the sequence above solves all 48 and the old one 5. `m=0` solved no network that `m=1` did not solve.
Networks with a node that is linked to all others gain as well: a network has no finite solution then, but a short memory extrapolates far enough to reach `ftol`.
On the wheel and star graphs with 5 to 60 nodes the old sequence failed for 10 of 112, this one for none.

**The last rung: half a step without acceleration** (`m=0, beta=0.5`). The full step can cycle. In the `RBCM` of a network in
which all nodes have the same three degrees, the recipe has an eigenvalue of exactly -1: it jumps between two points for ever,
while the gauge usually breaks the accelerator for a memory of 2 or more. There `m=1` still works, but without a guarantee. Half a step has a guarantee, for all five models. Their
log-likelihoods are sums of ``k \\ln x`` minus ``\\ln(1+u)`` for every pair, where ``u`` is a sum of products ``x y`` of two
fitnesses. The logarithm lies below its tangent, and each product satisfies
``xy \\le \\tfrac12(x^2 y_0/x_0 + y^2 x_0/y_0)``, both with equality at the current point ``x_0, y_0``. This gives a lower bound of the
likelihood in which the parameters are separated. Its maximum is ``x^2 = x_0 \\cdot G(x_0)``, with ``G`` the recipe, which is
half a step in ``θ = -\\ln x``. So the likelihood never decreases (a minorise-maximise algorithm), and all eigenvalues
``(1+λ)/2`` lie between 0 and 1. It is slower than the accelerated path, which is why it comes last. If there is no finite solution
it does not converge either, see [`_no_finite_solution_message`](@ref).
"""
function _anderson_memory_ladder(FP!, θ₀::Vector; ftol::Real, maxiters::Int,
                                 verbose::Bool=false, damped_fallback::Bool=false)
    solve(; settings...) = NLsolve.fixedpoint(FP!, θ₀; method=:anderson, ftol=ftol, iterations=maxiters, settings...)
    rungs = Pair{NamedTuple, String}[(;)      => "",
                                     (; m=2)  => "Anderson acceleration did not converge; retrying with a shorter memory (m=2)",
                                     (; m=1)  => "still no convergence; retrying with the shortest memory (m=1)"]
    damped_fallback && push!(rungs, (; m=5, beta=0.5) => "still no convergence; damped mixing (m=5, beta=0.5)")
    push!(rungs, (; m=0, beta=0.5) => "still no convergence; last resort, half a step of the plain iteration (m=0, beta=0.5), which never decreases the likelihood")
    for (k, (settings, message)) in enumerate(rungs)
        verbose && !isempty(message) && @info message
        sol = try
            solve(; settings...)
        catch e
            _anderson_broke(e) || rethrow()
            k == length(rungs) && throw(ConvergenceError(:fixedpoint, nothing))
            continue
        end
        (NLsolve.converged(sol) || k == length(rungs)) && return sol
    end
end


"""
    _tight_degrees(d::AbstractVector)

Return the smallest `a` for which the `a` nodes with the largest degrees meet the Erdős–Gallai inequality with equality,
``\\sum_{i \\le a} d_i = a(a-1) + \\sum_{i > a} \\min(d_i, a)``, and `nothing` if there is none.

With equality every network with these degrees contains all links between the `a` nodes, and the nodes with a degree below
`a` are linked to them only. The probabilities of these pairs are 1 and 0, so that the UBCM has no finite solution. A node
that is linked to all others is the case `a = 1`.
"""
function _tight_degrees(d::AbstractVector)
    k = sort(d, rev=true); n = length(k)
    tail = reverse(cumsum(reverse(k)))      # tail[i] = k[i] + ... + k[n]
    head = 0; larger = n                    # `larger`: the number of nodes with a degree above a
    for a in 1:n-1
        head += k[a]
        while larger > 0 && k[larger] <= a
            larger -= 1
        end
        first_small = max(larger, a) + 1    # outside the group: min(k, a) = a up to here, and k from here on
        head == a * (a - 1) + a * (first_small - a - 1) + (first_small <= n ? tail[first_small] : 0) && return a
    end
    return nothing
end


"""
    _tight_degrees(k::AbstractVector, d::AbstractVector)

The same for a bipartite network with degrees `k` and `d` in its two layers (the Gale–Ryser inequality): the smallest `a` for which
the `a` nodes with the largest degrees in the first layer have ``\\sum_{i \\le a} k_i = \\sum_j \\min(d_j, a)``. They are then linked to
all nodes of the second layer with a degree of `a` or more, and the nodes with a smaller degree are linked to them only.
"""
function _tight_degrees(k::AbstractVector, d::AbstractVector)
    k = sort(filter(>(0), k), rev=true); d = filter(>(0), d)
    head = 0
    for a in 1:length(k)-1
        head += k[a]
        head == sum(min(dⱼ, a) for dⱼ in d) && return a
    end
    # the whole layer meets the inequality with equality for every network, unless a node of the other layer is linked to all of it
    return !isempty(d) && maximum(d) == length(k) ? length(k) : nothing
end


"""
    _saturated(own::AbstractVector, partner::AbstractVector)

Nodes with a link to every other node that can receive one: `own[i]` equals the number of nodes `j ≠ i` with `partner[j] > 0`.
"""
function _saturated(own::AbstractVector, partner::AbstractVector)
    n = count(>(0), partner)
    return findall(i -> own[i] > 0 && own[i] == n - (partner[i] > 0), eachindex(own, partner))
end


# part of the docstring of `solve_model!` for the binary models
const _BINARY_FIXEDPOINT_NOTE = """
!!! note "When `:fixedpoint` does not converge"
    If the accelerated iteration fails, the solver repeats it with a shorter memory, and finally with half a step and without acceleration.
    The last variant never decreases the likelihood and converges for every network with a finite solution, although it can need more than `maxiters`
    iterations. Some constraints have no finite solution, because they make links certain or impossible. The simplest example is a
    node that is linked to all other nodes, such as the hub of a wheel or star graph: its parameter is infinite. The solver usually stops at a large value for which
    the constraints are met. If many links are certain, it can approach the limit too slowly to reach `ftol`. In that case `solve_model!` gives a warning that describes these links, where it can identify them, and throws a
    `ConvergenceError`. Then try `method = :BFGS`, or `:fixedpoint` with a larger `ftol`, for example `1e-3`.

    The solution of a gradient-based method is compared with the constraints. If the largest relative residual (see [`constraint_residual`](@ref)) is above
    $(_RESIDUAL_WARN) there is a warning, and above $(_RESIDUAL_ERROR) a `ConvergenceError`. If you set `abstol`, `reltol` or `g_tol` yourself, a finite residual only leads
    to the warning.
"""


"""
    _no_finite_solution_message(model, sol, ftol, causes)

Message for a binary model whose `:fixedpoint` solve did not converge. `sol` is the result of
[`_anderson_memory_ladder`](@ref) and `causes` a list of descriptions of links that the constraints make certain.

The last rung of the ladder converges for every network with a finite solution. If it does not, the reason is almost always
that there is none: a node that is linked to all others, for example, needs an infinite parameter. The plain iteration approaches it
slowly (the error decreases as the inverse of the number of iterations), and the acceleration does not always help enough to reach `ftol`. The exception is a very dense
network, which can need more than `maxiters` iterations. With `complete = true`, an empty list of `causes` means that a finite solution exists.
"""
function _no_finite_solution_message(model::AbstractString, sol, ftol::Real, causes::Vector{String}; complete::Bool=false)
    lines = ["`:fixedpoint` did not converge for this $(model): after $(sol.iterations) iterations the largest relative error of a constraint is about $(@sprintf("%.1e", sol.residual_norm)) (ftol = $(ftol))."]
    if isempty(causes) && complete
        push!(lines, "A finite solution exists, but more iterations are necessary to find it (`maxiters`).")
    elseif isempty(causes)
        push!(lines, "Either it needs more iterations (`maxiters`), or some links are certain or impossible for the given constraints, so that parameters are infinite.")
    else
        push!(lines, "The constraints make some links certain, so that parameters are infinite and the fixed point approaches them very slowly:")
        append!(lines, "  • " .* causes)
    end
    push!(lines, "Try `method = :BFGS`, or a larger `ftol`, for example 1e-3.")
    return join(lines, "\n")
end


"The cause in words, for the result `a` of [`_tight_degrees`](@ref) for a bipartite network"
_tight_layer_cause(a) = isnothing(a) ? String[] :
    ["the $(a) node$(a == 1 ? "" : "s") with the largest degree$(a == 1 ? "" : "s") in the ⊥ layer $(a == 1 ? "is" : "are") linked to all nodes of the ⊤ layer with at least $(a) link$(a == 1 ? "" : "s"), and nodes with fewer links are linked to $(a == 1 ? "it" : "them") only"]


"Description of the nodes `idx` for a message, with at most ten of them"
_node_list(idx) = "node$(length(idx) == 1 ? "" : "s") " * join(first(idx, 10), ", ") * (length(idx) > 10 ? ", … ($(length(idx)) in total)" : "")


"""
    _strip_self_loops(G, model::Symbol, explicit::Bool)

Return the graph `G` without its self-loops, which none of the models can represent: every one of them is
defined over pairs of *distinct* nodes. The input graph is never modified. A copy is made only when there
is something to remove, and a warning tells the user that the model does not describe the graph they
passed. With `explicit = true` (the user supplied constraint sequences) the warning adds that those
sequences are used as given.
"""
function _strip_self_loops(G::Graphs.AbstractGraph, model::Symbol, explicit::Bool)
    loops = [v for v in Graphs.vertices(G) if Graphs.has_edge(G, v, v)]
    isempty(loops) && return G
    @warn "The graph has $(length(loops)) self-loop(s), which the $(model) model cannot represent; they are ignored." *
          (explicit ? " The degree/strength sequences you passed are used as given, make sure that they do not count self-loops." : "")
    H = copy(G)
    for v in loops
        Graphs.rem_edge!(H, v, v)
    end
    return H
end


"""
    _skeleton_degree(G::Graphs.AbstractGraph)

Degree sequence of the undirected skeleton of `G`: the number of distinct neighbours of each vertex. On a
directed graph `Graphs.degree` is the in-degree plus the out-degree, which counts a reciprocated pair twice.
"""
_skeleton_degree(G::Graphs.AbstractGraph) = Graphs.is_directed(G) ? [length(Graphs.all_neighbors(G, v)) for v in Graphs.vertices(G)] : Graphs.degree(G)


"""
    _missing_sequence_error(model::Symbol, names::String)

The error thrown when a model is built without a graph and without (all of) its constraint sequences.
"""
_missing_sequence_error(model::Symbol, names::String) = ArgumentError("The $(model) model needs $(names) when no graph is given")


##############################################################################################
# Model selection: shared by the AIC, AICc and BIC methods of all the models
##############################################################################################

"""
    _linear_term(c, θ)

The product `c * θ` of a constraint and its parameter, with the convention that a constraint equal to zero
contributes nothing if its parameter is infinite. That is where the optimum lies, and `0 * Inf` would turn the
likelihood into `NaN`. For a finite parameter, as during a solve, it is the plain product, so that automatic
differentiation always sees a dependence on `θ`.
"""
_linear_term(c::Real, θ::Real) = iszero(c) && isinf(θ) ? zero(θ) : c * θ

"""
    _n_parameters(k::Int, constraints::Tuple, gauges::Int, identifiable::Bool)

The number of parameters that enters an information criterion.

- `k`: the nominal count, one parameter per constraint.
- `constraints`: the full constraint sequences.
- `gauges`: the number of directions along which the parameters can shift without changing the model.
- `identifiable`: if `false`, return `k`. If `true`, leave out the parameters that the data do not determine:
  a constraint equal to zero sends its parameter to infinity instead of fixing a value, and every gauge
  direction removes one more.

The second count is an upper bound of the number of identifiable parameters. Parameters also diverge when a node
is linked to all others or, in the UECM and the DECM, when all its links have weight 1. Those are not detected: that
would require the rank of the covariance matrix of the constraints.

The nominal count overstates the complexity of a network with many zero constraints, so a warning is given
when they make up more than a quarter of the total.
"""
function _n_parameters(k::Int, constraints::Tuple, gauges::Int, identifiable::Bool)
    dead = sum(s -> count(iszero, s), constraints)::Int
    identifiable && return k - dead - gauges
    if dead > k / 4
        @warn "$(dead) of the $(k) constraints are zero. Their parameters are not determined by the data, but they do count as parameters. Consider `identifiable=true`."
    end
    return k
end

function _aic(k::Real, n::Real, L::Real)
    if n/k < 40
        @warn """The number of observations is small with respect to the number of parameters (n/k < 40). Consider using the corrected AIC (AICc) instead."""
    end
    return 2*k - 2*L
end

function _aicc(k::Real, n::Real, L::Real)
    # the correction has a pole at n = k + 1; beyond it, it would turn into a reward for extra parameters
    if n <= k + 1
        @warn "The corrected AIC is not defined when the number of observations (n = $(n)) does not exceed the number of parameters plus one (k = $(k)). Returning Inf."
        return Inf
    end
    return 2*k - 2*L + (2*k*(k+1)) / (n - k - 1)
end

_bic(k::Real, n::Real, L::Real) = k * log(n) - 2*L
