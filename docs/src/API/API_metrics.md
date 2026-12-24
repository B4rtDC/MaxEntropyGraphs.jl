# Metrics

The functions that compute metrics of a network. Most of them also accept a model and then return the expected value.

## Index
```@index
Pages = ["API_metrics.md"]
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
MaxEntropyGraphs.reciprocated_links
MaxEntropyGraphs.weighted_reciprocity
MaxEntropyGraphs.nonreciprocated_outdegree
MaxEntropyGraphs.nonreciprocated_indegree
MaxEntropyGraphs.reciprocated_degree
MaxEntropyGraphs.nonreciprocated_outstrength
MaxEntropyGraphs.nonreciprocated_instrength
MaxEntropyGraphs.reciprocated_outstrength
MaxEntropyGraphs.reciprocated_instrength
```

## Triadic fluxes and intensities
```@docs
MaxEntropyGraphs.motif_fluxes
MaxEntropyGraphs.motif_flux
MaxEntropyGraphs.motif_intensities
```
