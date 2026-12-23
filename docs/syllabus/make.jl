# Build the syllabus: compute the numbers of all chapters, then compile the PDF with tectonic.
#
#   julia --project=docs/syllabus docs/syllabus/make.jl                 everything, to docs/syllabus/build/syllabus.pdf
#   julia --project=docs/syllabus docs/syllabus/make.jl 3 4             a draft with only chapters 3 and 4
#   julia --project=docs/syllabus docs/syllabus/make.jl --no-numbers    use the numbers in docs/syllabus/generated
#
# The environment variable SYLLABUS_OUT sets another output folder.
using tectonic_jll, Pkg

const HERE = @__DIR__
const OUT = mkpath(get(ENV, "SYLLABUS_OUT", joinpath(HERE, "build")))
selected = [lpad(a, 2, '0') for a in ARGS if all(isdigit, a)]
const chapters = isempty(selected) ? lpad.(1:11, 2, '0') : selected

if !("--no-numbers" in ARGS)
    # the chapters are independent of each other, so some of them run at the same time (each needs 1 to 2.5 GB)
    println("Julia $(VERSION) on $(first(Sys.cpu_info()).model)")     # rounding, and so the path of a solver, depends on the processor
    failed = String[]
    asyncmap(chapters; ntasks=max(1, Sys.CPU_THREADS ÷ 2)) do c
        log = joinpath(OUT, "numbers-ch$c.log")
        cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no $(joinpath(HERE, "numbers", "ch$c.jl"))`
        # one stream for both: two streams to the same file overwrite each other
        ok = open(io -> success(pipeline(cmd; stdout=io, stderr=io)), log, "w")
        ok || push!(failed, log)
    end
    # show why
    foreach(log -> println(stderr, "---- ", log, "\n", join(last(readlines(log), 40), "\n")), failed)
    isempty(failed) || error("The numbers of some chapters could not be computed, see " * join(failed, ", "))
    # the versions that produced the numbers, for the preface
    package = only(d for d in values(Pkg.dependencies()) if d.name == "MaxEntropyGraphs").version
    write(joinpath(mkpath(joinpath(HERE, "generated")), "build.tex"),
          "\\defval{build:package}{$package}\n\\defval{build:julia}{$(VERSION.major).$(VERSION.minor)}\n")
end

# LaTeX reads the chapters relative to this folder, so the driver file of a draft is written here
name = isempty(selected) ? "syllabus" : "draft-" * join(selected, "-")
driver = joinpath(HERE, name * ".tex")
includeonly = isempty(selected) ? "" : "\\includeonly{" * join(["chapters/ch$c" for c in selected], ",") * ",chapters/solutions}\n" *
                                    "\\def\\draftchapters{" * join(selected, ",") * "}\n"
write(driver, includeonly * "\\input{main}\n")
compiled = success(pipeline(Cmd(`$(tectonic_jll.tectonic()) -X compile $driver --outdir $OUT --keep-logs`; dir=HERE); stdout=stdout, stderr=stderr))
rm(driver)
compiled || (println(stderr, "LaTeX stopped at the error above, see ", joinpath(OUT, name * ".log")); exit(1))
undefined = filter(l -> occursin(r"undefined|multiply defined", l), readlines(joinpath(OUT, name * ".log")))
isempty(undefined) || @warn "LaTeX reports problems with references" * (isempty(selected) ? "" : " (normal in a draft: other chapters are missing)") undefined
isempty(selected) && !isempty(undefined) && exit(1)
println("Written: ", joinpath(OUT, name * ".pdf"))
