# API reference

Every exported name of SmoreFit.jl, and the two unexported functions a custom gate extends.

!!! tierbrief
    Types that appear in the signatures and are not listed here (`AbstractSurrogateModel`, `AbstractCMData`, `CMData`, `SMFitProblem`, `ProfileLikelihood`, `ProfileLikelihoodResult`, `AbstractCMSample`, `GridCMSample`, `AbstractCIInterpolator`, `LinearCIInterp`, `AbstractLoss`, `GaussianNLL`) belong to SmoreBase.jl; see its [API reference](https://drbergman-lab.github.io/SmoreBase.jl/stable/api/).

```@meta
CurrentModule = SmoreFit
```

## Building a posterior

```@docs
buildPosterior
```

## The result

```@docs
CMPosteriorResult
posteriorSamples
posteriorWeights
acceptedGrid
scoreGrid
```

## Interior queries

```@docs
posteriorScore
inPosterior
```

## Gates and the elbow threshold

```@docs
AbstractGate
NullGate
IdentifiabilityMatchGate
applyGate
openSides
elbowThreshold
```

## Extension interface

!!! tierbrief
    Not exported: call and extend these with the `SmoreFit.` prefix. [A custom gate](extend/custom_gate.md) shows how.

```@docs
gateScores
gateInterior
```

## Index

```@index
```
