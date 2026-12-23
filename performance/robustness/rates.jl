# Solver study for the weighted layer of the CReM, DCReM and CRWCM.
#
# The main sweep (sweep.jl) uses integer weights between 1 and 8, for which failures are rare. The hard cases are
# networks with heterogeneous weights: a node whose strength is large compared to that of its neighbours has a
# NEGATIVE rate, which only the sums θ_i + θ_j > 0 allow for. This script measures what each method does with them.
#
# Usage:
#   julia --project=. robustness/rates.jl
#
# Environment variables:
#   ROB_NGRAPHS  graphs per setting (default: 20)
#   ROB_METHODS  space-separated subset of fixedpoint BFGS LBFGS Newton (default: "fixedpoint BFGS"). Newton takes
#                about half an hour, because its Hessian is computed by automatic differentiation: use fewer graphs.
#   ROB_FAMILY   only the families whose name contains this text (default: all)
#   ROB_OUT      output path (default: robustness/results/rates_julia-<version>_<timestamp>.json)
#
# The residual is the largest RELATIVE strength mismatch, because the weights span many orders of magnitude.

using Dates, JSON, Logging, Printf, Statistics
include(joinpath(@__DIR__, "corpus.jl"))
include(joinpath(@__DIR__, "residual.jl"))

const ACCURATE = 1e-6

"Weight matrix with log-normal node fitnesses (width `σ`), a ring link added where a node has no links."
function heavy_weights(rng, n, density, σ; directed::Bool)
    a = exp.(σ .* randn(rng, n)); b = directed ? exp.(σ .* randn(rng, n)) : a
    W = zeros(n, n)
    for i in 1:n, j in 1:n
        (i == j || (!directed && j < i) || rand(rng) >= density) && continue
        W[i, j] = a[i] * b[j] * randexp(rng)
    end
    directed || (W .+= transpose(W))
    for i in 1:n
        j = mod1(i + 1, n)
        if iszero(sum(@view W[i, :])) || iszero(sum(@view W[:, j]))
            W[i, j] = 1; directed || (W[j, i] = 1)
        end
    end
    return W
end

"A hub linked to all other nodes, plus one weak link between two of them."
function hub_weights(rng, n; directed::Bool)
    W = zeros(n, n)
    for i in 2:n
        W[1, i] = randexp(rng); W[i, 1] = directed ? randexp(rng) : W[1, i]
    end
    W[2, 3] = W[3, 2] = 1e-3
    return W
end

"A network with moderate weights, except for one hub: it is linked to half of the nodes, with weights `factor` times larger."
function strong_hub_weights(rng, n, factor; directed::Bool)
    W = heavy_weights(rng, n, 0.3, 0.5; directed = directed)
    for j in 2:n
        rand(rng) < 0.5 && (W[1, j] = randexp(rng))
        directed ? (rand(rng) < 0.5 && (W[j, 1] = randexp(rng))) : (W[j, 1] = W[1, j])
    end
    W[1, :] .*= factor; W[:, 1] .*= factor
    return W
end

"A small dense network with weights that are uniform on a logarithmic scale over 8 orders of magnitude."
function log_uniform_weights(rng, n; directed::Bool)
    W = [i != j && (j == mod1(i + 1, n) || rand(rng) < 0.6) ? 10.0^(8 * rand(rng) - 4) : 0.0 for i in 1:n, j in 1:n]
    return directed ? W : max.(W, transpose(W))
end

"Heavy weights in which the first node has no incoming links and the last node no outgoing links."
function source_sink_weights(rng, n, density, σ)
    W = heavy_weights(rng, n, density, σ; directed = true)
    W[:, 1] .= 0; W[n, :] .= 0
    for i in 2:n-1      # keep every other node connected in both directions
        iszero(sum(@view W[i, :])) && (W[i, n] = 1)
        iszero(sum(@view W[:, i])) && (W[1, i] = 1)
    end
    iszero(sum(@view W[1, :])) && (W[1, 2] = 1)
    iszero(sum(@view W[:, n])) && (W[2, n] = 1)
    return W
end

const FAMILIES = [
    ("log-normal, σ = 1",           (rng, n, dir) -> heavy_weights(rng, n, 0.3, 1.0; directed = dir), (10, 40)),
    ("log-normal, σ = 2",           (rng, n, dir) -> heavy_weights(rng, n, 0.3, 2.0; directed = dir), (10, 40)),
    ("log-normal, σ = 4",           (rng, n, dir) -> heavy_weights(rng, n, 0.3, 4.0; directed = dir), (10, 40)),
    ("log-normal, σ = 2, × 10^12",  (rng, n, dir) -> 1e12 .* heavy_weights(rng, n, 0.3, 2.0; directed = dir), (10, 40)),
    ("hub and one weak link",       (rng, n, dir) -> hub_weights(rng, n; directed = dir), (6, 10)),
    ("strong hub, × 10^4",          (rng, n, dir) -> strong_hub_weights(rng, n, 1e4; directed = dir), (50, 200)),
    ("log-uniform, 8 decades",      (rng, n, dir) -> log_uniform_weights(rng, n; directed = dir), (5, 8)),
    ("source and sink, σ = 2",      (rng, n, dir) -> dir ? source_sink_weights(rng, n, 0.3, 2.0) : nothing, (10, 40)),
]

const MODELS = [(:CReM, W -> MEG.CReM(SWG.SimpleWeightedGraph(W)), false),
                (:DCReM, W -> MEG.DCReM(SWG.SimpleWeightedDiGraph(W)), true),
                (:CRWCM, W -> MEG.CRWCM(SWG.SimpleWeightedDiGraph(W)), true)]

quietly(f) = with_logger(f, ConsoleLogger(stderr, Logging.Error))

"Solve one network. The binary layer always uses its default, so that only the weighted layer is compared. If the binary layer fails, the error is \"binary layer\"."
function solve_rates(build, W, method)
    m = quietly(() -> build(W))
    kw = method === :Newton ? (AD_method = :AutoForwardDiff,) :
         method === :fixedpoint ? NamedTuple() : (analytical_gradient = true,)
    t0 = time()
    sol, err = try
        quietly(() -> MEG.solve_model!(m; method = method, kw...))[2], ""
    catch e
        nothing, m.status[:conditional_params_computed] ? string(nameof(typeof(e))) : "binary layer"
    end
    res = isempty(err) ? float(MEG.constraint_residual(m, relative = true)) : Inf
    return (residual = res, iterations = isempty(err) ? solve_iterations(sol) : -1, seconds = time() - t0,
            ascent = sol isa NamedTuple, negative = isempty(err) && any(<(0), m.θ), error = err)
end

function main()
    ngraphs = parse(Int, get(ENV, "ROB_NGRAPHS", "20"))
    methods = Symbol.(split(get(ENV, "ROB_METHODS", "fixedpoint BFGS")))
    families = filter(f -> occursin(get(ENV, "ROB_FAMILY", ""), f[1]), FAMILIES)
    rows = Dict{String,Any}[]
    println("| model | networks | method | solved | reported as solved, but wrong | failed | iterations (median, max) |")
    println("| --- | --- | --- | --- | --- | --- | --- |")
    for (model, build, directed) in MODELS, (family, draw, sizes) in families, method in methods
        cell = []
        for n in sizes, seed in 1:ngraphs
            W = draw(Xoshiro(1000n + seed), n, directed)
            isnothing(W) && continue
            r = solve_rates(build, W, method)
            r.error == "binary layer" || push!(cell, r)     # no information about the weighted layer
            push!(rows, Dict{String,Any}("model" => string(model), "family" => family, "n" => n, "seed" => seed,
                "method" => string(method), "residual" => isfinite(r.residual) ? r.residual : nothing, "iterations" => r.iterations, "seconds" => r.seconds,
                "ascent" => r.ascent, "negative" => r.negative, "error" => r.error))
        end
        isempty(cell) && continue
        good = count(r -> r.residual < ACCURATE, cell); failed = count(r -> !isempty(r.error), cell)
        its = [r.iterations for r in cell if r.residual < ACCURATE]
        @printf("| %s | %s | `:%s` | %d/%d | %d | %d | %s |\n", model, family, method, good, length(cell),
                length(cell) - good - failed, failed, isempty(its) ? "-" : "$(round(Int, median(its))), $(maximum(its))")
    end
    outdir = joinpath(@__DIR__, "results"); mkpath(outdir)
    stamp = Dates.format(now(), "yyyymmdd-HHMMSS")
    outfile = get(ENV, "ROB_OUT", joinpath(outdir, "rates_julia-$(VERSION)_$(stamp).json"))
    open(outfile, "w") do io
        JSON.print(io, Dict("meta" => Dict("julia" => string(VERSION), "timestamp" => string(now()), "ngraphs" => ngraphs,
                            "package_version" => string(pkgversion(MaxEntropyGraphs))), "rows" => rows))
    end
    @info "wrote" outfile rows = length(rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
