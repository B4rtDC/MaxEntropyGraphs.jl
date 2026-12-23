# Syllabus

*Maximum-entropy null models for networks*: the theory behind the models of this package, how they are solved, and how to use them to judge whether a property of a network is significant. Written for Master and PhD students. It starts from basic probability and calculus and has worked examples, exercises and solutions.

## Build the PDF

```bash
julia --project=docs/syllabus -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs/syllabus docs/syllabus/make.jl
```

The result is `docs/syllabus/build/syllabus.pdf`. No LaTeX installation is needed: the build uses [tectonic](https://tectonic-typesetting.github.io), which Julia installs and which downloads the LaTeX packages on the first run.

To work on some chapters only, name them. Numbers that were computed before can be reused:

```bash
julia --project=docs/syllabus docs/syllabus/make.jl 3 4
julia --project=docs/syllabus docs/syllabus/make.jl 3 4 --no-numbers
```

## Files

| File | Content |
|---|---|
| `main.tex`, `preamble.tex` | order of the chapters; layout, environments and notation |
| `chapters/chNN.tex`, `solutions/chNN.tex` | the text and the solutions of its exercises |
| `numbers/chNN.jl` | computes the numbers and the data of the figures of a chapter |
| `numbers/common.jl` | shared functions and the example networks |
| `references.bib` | references that are not in `paper.bib` |

## Numbers in the text

Results in the text are not typed by hand. `numbers/ch03.jl` computes them with the package and writes them to `generated/ch03.tex`:

```julia
include("common.jl")
numbers("ch03") do
    m = solved(UBCM(karate()))
    val!("wedges", metric_mean(m, wedges); digits=1)     # used in the text as \val{ch03:wedges}
end
```

A number that is used but not computed stops the build. Small numbers that a reader can check by hand are typed in the text. The script of the chapter must then check them with `@assert`, and so must every sentence that depends on a number, such as "none of the networks".
