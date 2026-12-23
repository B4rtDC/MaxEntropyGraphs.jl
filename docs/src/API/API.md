## Index

```@index
Pages = ["API.md"]
```

## Global
```@docs
MaxEntropyGraphs
AbstractMaxEntropyModel
MaxEntropyGraphs.ConvergenceError
MaxEntropyGraphs._monotone_root

```

## Convergence diagnostics
A solved model reproduces its imposed constraints only up to the solver's stopping rule, and the
meaning of the tolerances depends on the method and the model. For the `:fixedpoint` method, `ftol` bounds the
*relative* constraint residual (to first order), except for the `UECM` and `DECM`, where it bounds the *absolute*
residual (since `v0.8.0`). For the gradient-based methods, `g_tol` is a stopping criterion rather than a guarantee.
`constraint_residual` reports what a solve actually achieved, in the units of the constraints themselves.

With a relative tolerance, the absolute residual grows in proportion to the constraints: for the two-step weighted
models (`CReM`, `DCReM`, `CRWCM`) it is bounded by roughly `ftol * max(sᵢ)`. Use `constraint_residual(m, relative=true)`
for a value that does not depend on the scale of the weights.

```@docs
constraint_residual
```

## Utility fuctions
Some specific utility functions are made available:

```@docs
MaxEntropyGraphs.log_nan
MaxEntropyGraphs.np_unique_clone
```


## Small graph constructors
```@docs
MaxEntropyGraphs.taro_exchange
MaxEntropyGraphs.rhesus_macaques
MaxEntropyGraphs.chesapeakebay
MaxEntropyGraphs.everglades
MaxEntropyGraphs.florida
MaxEntropyGraphs.littlerock
MaxEntropyGraphs.maspalomas
MaxEntropyGraphs.stmarks
MaxEntropyGraphs.parse_konect
MaxEntropyGraphs.readpajek
MaxEntropyGraphs.corporateclub
```



## Graph metrics
```@docs
MaxEntropyGraphs.degree
MaxEntropyGraphs.outdegree
MaxEntropyGraphs.indegree
MaxEntropyGraphs.strength
MaxEntropyGraphs.outstrength
MaxEntropyGraphs.instrength
MaxEntropyGraphs.ANND
MaxEntropyGraphs.ANND_out
MaxEntropyGraphs.ANND_in
MaxEntropyGraphs.wedges
MaxEntropyGraphs.triangles
MaxEntropyGraphs.squares
MaxEntropyGraphs.a⭢
MaxEntropyGraphs.a⭠
MaxEntropyGraphs.a⭤
MaxEntropyGraphs.a̲
MaxEntropyGraphs.M1
MaxEntropyGraphs.M2
MaxEntropyGraphs.M3
MaxEntropyGraphs.M4
MaxEntropyGraphs.M5
MaxEntropyGraphs.M6
MaxEntropyGraphs.M7
MaxEntropyGraphs.M8
MaxEntropyGraphs.M9
MaxEntropyGraphs.M10
MaxEntropyGraphs.M11
MaxEntropyGraphs.M12
MaxEntropyGraphs.M13
MaxEntropyGraphs.motifs
MaxEntropyGraphs.V_motifs
MaxEntropyGraphs.V_PB_parameters
```

## Reciprocity metrics
```@docs
MaxEntropyGraphs.reciprocity
MaxEntropyGraphs.weighted_reciprocity
MaxEntropyGraphs.nonreciprocated_outdegree
MaxEntropyGraphs.nonreciprocated_indegree
MaxEntropyGraphs.reciprocated_degree
MaxEntropyGraphs.nonreciprocated_outstrength
MaxEntropyGraphs.nonreciprocated_instrength
MaxEntropyGraphs.reciprocated_outstrength
MaxEntropyGraphs.reciprocated_instrength
```

## Triadic fluxes, intensities and sampling-based significance
```@docs
MaxEntropyGraphs.motif_fluxes
MaxEntropyGraphs.motif_flux
MaxEntropyGraphs.motif_intensities
MaxEntropyGraphs.ensemble_zscores
MaxEntropyGraphs.motif_zscores
MaxEntropyGraphs.flux_zscores
```


