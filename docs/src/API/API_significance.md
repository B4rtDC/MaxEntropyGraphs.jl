# Significance

The functions that compute the expected value and the standard deviation of a metric under a model, and compare the observed network with the model. The standard deviation from stored matrices, `σₓ`, is documented with each model.

## Index
```@index
Pages = ["API_significance.md"]
```

## Expected value and standard deviation without matrices
See [Without matrices](@ref matrix_free) for the background.
```@docs
metric_mean
metric_sigma
metric_zscore
```

## Sampling
```@docs
MaxEntropyGraphs.ensemble_zscores
MaxEntropyGraphs.motif_zscores
MaxEntropyGraphs.flux_zscores
```
