# Shared by the scripts numbers/chNN.jl. Each script computes the numbers of one chapter with the package and writes
#   generated/chNN.tex         one \defval{chNN:name}{text} per number, used as \val{chNN:name}
#   generated/chNN-name.dat    tables for the figures (pgfplots)
using MaxEntropyGraphs, Printf
using MaxEntropyGraphs: Graphs, SimpleWeightedGraphs, Xoshiro

const GENERATED = mkpath(joinpath(@__DIR__, "..", "generated"))
const VALUES = Pair{String, String}[]
chapter = ""     # set by `numbers`

"Text of a number for LaTeX: a fixed number of decimals, and a thin space between thousands"
function tex(x::Real; digits::Int=2)
    s = x isa Integer ? string(abs(x)) : Printf.format(Printf.Format("%.$(digits)f"), abs(x))
    whole, rest = occursin('.', s) ? split(s, '.') : (s, "")
    groups = length(whole) > 4 ? replace(whole, r"(?<=\d)(?=(\d{3})+$)" => "\\,") : whole
    negative = x < 0 && any(c -> c in '1':'9', s)     # no "-0.00"
    return string(negative ? "-" : "", groups, isempty(rest) ? "" : "." * rest)
end
"Text in scientific notation, e.g. 1.2 × 10⁻⁷"
function texsci(x::Real; digits::Int=1)
    m, e = split(Printf.format(Printf.Format("%.$(digits)e"), x), 'e')
    return "$m \\times 10^{$(parse(Int, e))}"
end

"Define \\val{chNN:name}. Numbers can be used in text and in formulas."
val!(name::String, x::Real; digits::Int=2) = val!(name, tex(x; digits=digits))
function val!(name::String, text::String)
    any(p -> first(p) == name, VALUES) && error("The number $name is defined twice")
    push!(VALUES, name => text)
    println(rpad("$(chapter):$name", 45), text)
end

"Write the columns of a named tuple of vectors as a table for pgfplots"
function table!(name::String, columns::NamedTuple)
    open(joinpath(GENERATED, "$(chapter)-$(name).dat"), "w") do io
        println(io, join(keys(columns), " "))
        foreach(row -> println(io, join(row, " ")), zip(columns...))
    end
end

"Run `f` and write its numbers to generated/chNN.tex"
function numbers(f::Function, name::String)
    global chapter = name
    empty!(VALUES)
    f()
    file = joinpath(GENERATED, "$name.tex")
    open(file * ".tmp", "w") do io
        println(io, "% written by numbers/$name.jl, do not edit")
        foreach(((k, v),) -> println(io, "\\defval{$name:$k}{$v}"), VALUES)
    end
    mv(file * ".tmp", file; force=true)
end

"Histogram of integer or real values as (left edge, relative frequency), closed with a last edge for `ybar interval`"
function histogram(values, edges)
    counts = [count(v -> edges[i] <= v < edges[i+1], values) for i in 1:length(edges)-1]
    return (x = collect(edges), y = [counts; 0] ./ length(values))
end

# ---- the example networks ----------------------------------------------------------------------------
karate() = Graphs.smallgraph(:karate)                                    # undirected, binary
function chesapeake()                                                    # directed, binary; without its self-loop
    G = chesapeakebay()
    foreach(v -> Graphs.has_edge(G, v, v) && Graphs.rem_edge!(G, v, v), Graphs.vertices(G))
    return G
end
rhesus() = rhesus_macaques()                                             # directed, integer weights
rhesus_binary() = Graphs.SimpleDiGraph(rhesus())
rhesus_undirected() = SimpleWeightedGraphs.SimpleWeightedGraph(rhesus()) # undirected, integer weights
# `corporateclub()` is the bipartite example

const FALLBACKS = Ref(0)     # how often the default method was not enough

"""
Solve a model for a sampled network. A few of the many samples have a node that is linked to (almost) all others, so that a parameter is (almost)
infinite. The default method can then fail, and which method succeeds can depend on the processor. The last attempt has a relative error of the
constraints of at most 1e-4.
"""
function fitted(Model, G)
    for (attempt, options) in enumerate(((;), (method=:BFGS, analytical_gradient=true), (ftol=1e-4,)))
        m = Model(G)
        try
            Base.CoreLogging.with_logger(() -> solve_model!(m; options...), Base.CoreLogging.NullLogger())
            attempt > 1 && (FALLBACKS[] += 1)
            return m
        catch e
            println("$(nameof(Model)) with $(Graphs.ne(G)) links, attempt $attempt: ", sprint(showerror, e))
        end
    end
    error("a sampled network could not be solved: ", collect(Graphs.edges(G)))
end

"Solve the model and compute all matrices that σₓ needs"
function solved(m)
    m isa Union{UECM, DECM} ? solve_model!(m, method=:BFGS, analytical_gradient=true) : solve_model!(m)
    set_Ĝ!(m); set_σ!(m)
    m isa Union{UECM, DECM, CReM, DCReM, CRWCM} && (set_Ŵ!(m); set_σʷ!(m))
    return m
end
