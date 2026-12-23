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
