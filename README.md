# SmoreFit.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://drbergman-lab.github.io/SmoreFit.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://drbergman-lab.github.io/SmoreFit.jl/dev/)
[![Build Status](https://github.com/drbergman-lab/SmoreFit.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/drbergman-lab/SmoreFit.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/drbergman-lab/SmoreFit.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/drbergman-lab/SmoreFit.jl)

SmoreFit.jl finds the complex model (CM) parameter sets that are consistent with data. It starts from a surrogate model (SM) that [SmoreBase.jl](https://github.com/drbergman-lab/SmoreBase.jl) has fitted and profiled against the CM output at each CM parameter set, fits and profiles the same SM against the data, and scores every CM parameter set by how well the confidence region of its SM parameters agrees with the data's. The CM itself is not run again.

It is the step of the [Smore.jl](https://github.com/drbergman-lab/Smore.jl) pipeline where data enter: CM output and data → fit the SM (SmoreBase.jl) → profile the SM parameters (SmoreBase.jl) → posterior on CM parameters (SmoreFit.jl) or sensitivity (SmoreGSA.jl).

Documentation: <https://drbergman-lab.github.io/SmoreFit.jl/stable/>

## Installation

SmoreFit.jl requires Julia 1.10.10 or later. It is registered in the [BergmanLabRegistry](https://github.com/drbergman-lab/BergmanLabRegistry), which you add once per Julia installation. In the Julia REPL, press `]` to reach the `pkg>` prompt, then run the lines below. The first line is needed only on a new Julia installation, which does not yet have Julia's General registry.

```
pkg> registry add General
pkg> registry add https://github.com/drbergman-lab/BergmanLabRegistry
pkg> add SmoreBase SmoreFit
```

`add Smore` instead installs [Smore.jl](https://github.com/drbergman-lab/Smore.jl), which brings SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together (`using Smore` loads all three); SmoreFit.jl can also be installed on its own, as above, with SmoreBase.jl next to it because the Quick start below loads both.

## Quick start

Logistic growth is the SM, with SM parameters `r` and `K`. A function stands in for the CM: it has two CM parameters, a division rate and a death rate, and is evaluated on a 3 × 3 grid of CM parameter sets. The data are its output at the middle one.

```julia
using SmoreBase, SmoreFit

# SM: logistic growth in closed form, SM parameters p = [r, K], initial value 0.01
logistic(t, p, _) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
sm       = CustomSurrogateModel(fn = logistic)
sm_prior = ParameterPrior([0.01, 0.5], [2.0, 12.0]; names = ["r", "K"])
t        = collect(0.0:4.0:20.0)

# Stand-in for a CM with two parameters, a division rate and a death rate
cmOutput(division, death) = vec(logistic(t, [division - death, 8 * (1 - death / division)], nothing))

# CM output on a 3 × 3 grid of CM parameter sets, and the SM profiled against each of them
cm_sample  = GridCMSample([0.5, 0.6, 0.7], [0.0, 0.1, 0.2]; names = ["division", "death"])
μ          = reduce(hcat, [cmOutput(d, δ) for (d, δ) in eachrow(cm_sample.params)])
cm_data    = CMData(μ = μ, σ = fill(0.3, size(μ)), times = t, cm_param_sets = 9)
uq_results = quantifyUncertainty(ProfileLikelihood(), SMFitProblem(sm, cm_data, sm_prior))

# The data: same container, one CM parameter set
data = CMData(μ = cmOutput(0.6, 0.1), σ = fill(0.5, length(t)), times = t)

post = buildPosterior(sm, data, uq_results, cm_sample)
posteriorSamples(post)   # accepted CM parameter sets: division, death
# 3×2 Matrix{Float64}:
#  0.5  0.0
#  0.6  0.1
#  0.7  0.2
```

The other ways of reading the result:

```julia
post.scores              # the score of every CM parameter set, in [0, 1]
post.accepted            # which ones are accepted
posteriorWeights(post)   # the scores as weights that sum to 1
acceptedGrid(post)       # post.accepted on the 3 × 3 CM grid
scoreGrid(post)          # the scores on the CM grid

posteriorScore(post, [0.65, 0.15])   # the score at a CM point between the CM parameter sets
inPosterior(post, [0.65, 0.15])      # is that point in the posterior?

# An accepted set without a hand-picked threshold: the identifiability gate and the elbow threshold
gated = buildPosterior(sm, data, uq_results, cm_sample;
                       gate = IdentifiabilityMatchGate(), min_score = :elbow)
gated.gate_pass          # which CM parameter sets pass the gate
gated.min_score          # the elbow threshold that was used
```

## What is in the package

| Task | Functions and keywords | Guide |
|---|---|---|
| build the posterior | `buildPosterior` | [Building a posterior](https://drbergman-lab.github.io/SmoreFit.jl/stable/man/posterior/) |
| choose how confidence regions are compared | `bridge = :box_overlap`, `:data_trace_in_box` or `:symmetric_trace`; `box_score = :jaccard` or `:data_normalized` | [Bridges and box scores](https://drbergman-lab.github.io/SmoreFit.jl/stable/man/bridges/) |
| drop CM parameter sets whose confidence intervals (CIs) have a different shape from the data's, and pick the threshold from the scores | `gate = IdentifiabilityMatchGate()`, `min_score = :elbow`, `applyGate`, `elbowThreshold`, `openSides` | [Identifiability gate and elbow threshold](https://drbergman-lab.github.io/SmoreFit.jl/stable/man/gate/) |
| read the result | `CMPosteriorResult`, `posteriorSamples`, `posteriorWeights`, `acceptedGrid`, `scoreGrid` | [The result object](https://drbergman-lab.github.io/SmoreFit.jl/stable/man/results/) |
| ask about CM points between the CM parameter sets | `posteriorScore`, `inPosterior` | [Interior queries](https://drbergman-lab.github.io/SmoreFit.jl/stable/man/interior/) |
| add a gate of your own | `AbstractGate`, `SmoreFit.gateScores`, `SmoreFit.gateInterior` | [A custom gate](https://drbergman-lab.github.io/SmoreFit.jl/stable/extend/custom_gate/) |

Every exported name is documented in the [API reference](https://drbergman-lab.github.io/SmoreFit.jl/stable/api/).

## Related packages

- [Smore.jl](https://github.com/drbergman-lab/Smore.jl) loads SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together.
- [SmoreBase.jl](https://github.com/drbergman-lab/SmoreBase.jl) has the data containers and SMs, fits the SM and profiles its parameters.
- [SmoreGSA.jl](https://github.com/drbergman-lab/SmoreGSA.jl) does global sensitivity analysis through the SM.
- [SmoreExamples.jl](https://github.com/drbergman-lab/SmoreExamples.jl) holds runnable notebooks.

## Background

- [PRD.md](PRD.md): behavioral spec and acceptance criteria.
- [AGENTS.md](AGENTS.md): commands, layout and invariants for people and agents changing the code.

---

## Implementation Status

> For Claude Code sessions: this section is the authoritative record of what has been built. Update it as features are completed. See [PRD.md](PRD.md) for behavioral specifications.

### Complete

- [x] `buildPosterior`: the posterior on CM parameters, given data and the SM profiles from
  SmoreBase.jl. Profiles the SM against the data, then compares those profiles with the
  profiles of each CM parameter set through one of three bridges (`:box_overlap`,
  `:data_trace_in_box`, `:symmetric_trace`), with `:box_overlap` scored as Jaccard or
  data-normalized via `box_score`. Returns a grid-aware `CMPosteriorResult`
  (`posteriorSamples`, `posteriorWeights`, `acceptedGrid`, `scoreGrid`). The data are a
  `CMData` with one CM parameter set; the CM parameter sets use the shared `AbstractCMSample`
  types. Dispatches on either `(sm, data, …)` or an `SMFitProblem` already in hand.
- [x] Interior queries: `inPosterior(post, θ_cm)` and `posteriorScore(post, θ_cm)` (with a
  matrix form and a `min_score` override). Interpolates the CI bounds of the CM parameter sets
  across the CM grid via `LinearCIInterp` and evaluates the bridge against the data profile.
  `GridCMSample` with `:box_overlap` or `:data_trace_in_box` only; other configurations error.
- [x] Gates and elbow threshold: `AbstractGate` with `NullGate` (default) and
  `IdentifiabilityMatchGate` (CI shape must match the data's). The gate is chosen in
  `buildPosterior`; the result stores `scores` and `gate_pass`, and every read of the
  posterior (grid scores, weights, acceptance, elbow, interior queries) treats a failing
  CM parameter set as score 0. `applyGate(post)` reports the gate's result; `elbowThreshold`
  (from the sorted positive scores) via `min_score = :elbow`; `openSides`.
  `CMPosteriorResult{I,G}` carries the interpolator and gate types.
- [x] Documentation site: tiered guide pages, API reference, architecture page and generated
  journal under `docs/`; every exported name has a doctest.

### Not implemented

- Interior queries for CM parameter sets that are not a regular grid, and for `:symmetric_trace`.
- A diagnostic that says where more CM parameter sets are needed for interior queries.
- The other items under "Future directions" in [PRD.md](PRD.md).
