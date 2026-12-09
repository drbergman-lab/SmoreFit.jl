```@meta
CurrentModule = SmoreFit
```

# SmoreFit.jl

SmoreFit.jl finds the complex model (CM) parameter sets that are consistent with data, by comparing confidence regions of surrogate model (SM) parameters.

!!! tierbrief
    [`buildPosterior`](@ref) takes the SM, the data, and the SM-parameter profiles of every CM parameter set, and returns the posterior on CM parameters: a score for each CM parameter set and the set of accepted ones.

!!! tierfull
    SmoreFit.jl is the step of the Smore.jl pipeline where data enter: **CM output and data → fit the SM (SmoreBase.jl) → profile the SM parameters (SmoreBase.jl) → posterior on CM parameters (SmoreFit.jl) or sensitivity (SmoreGSA.jl)**.

    The CM is typically slow, for example an agent-based model, so it is run only at a chosen set of CM parameter sets. SmoreBase.jl fits a fast SM to the CM output at each of them and profiles the SM parameters, which gives a confidence region in SM-parameter space per CM parameter set. SmoreFit.jl fits and profiles the same SM against the data, which gives one more region in the same space, and scores each CM parameter set by how well its region agrees with the data's. The CM itself is not run again.

## Installation

SmoreFit.jl requires Julia 1.10.10 or later. It is registered in the [BergmanLabRegistry](https://github.com/drbergman-lab/BergmanLabRegistry), which you add once per Julia installation. In the Julia REPL, press `]` to reach the `pkg>` prompt, then run the lines below. The first line is needed only on a new Julia installation, which does not yet have Julia's General registry.

```
pkg> registry add General
pkg> registry add https://github.com/drbergman-lab/BergmanLabRegistry
pkg> add SmoreBase SmoreFit
```

`add Smore` instead installs [Smore.jl](https://drbergman-lab.github.io/Smore.jl/stable/), which brings SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together (`using Smore` loads all three); SmoreFit.jl can also be installed on its own, as above, with [SmoreBase.jl](https://drbergman-lab.github.io/SmoreBase.jl/stable/) next to it because SmoreFit.jl works on SmoreBase.jl's types (`using SmoreBase, SmoreFit`).

## First example

!!! tierbrief
    Logistic growth as the SM, a function standing in for the CM on a 3 × 3 grid of CM parameter sets, and data generated at the middle one. The result is the accepted CM parameter sets, one per row.

!!! tierfull
    The stand-in CM has two CM parameters, a division rate and a death rate, and returns the mean population over time; its SD is set to 0.3. `quantifyUncertainty` (SmoreBase.jl) fits the SM to the CM output at each of the nine CM parameter sets and profiles its two SM parameters, `r` and `K`. The data go into the same kind of container as the CM output, with one CM parameter set. [Building a posterior](man/posterior.md) walks through the same steps on a larger grid, with the SM written as an ODE.

```jldoctest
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

# output

3×2 Matrix{Float64}:
 0.5  0.0
 0.6  0.1
 0.7  0.2
```

## Where next

| To | Read |
|---|---|
| build a posterior step by step, with every keyword | [Building a posterior](man/posterior.md) |
| choose how regions are compared | [Bridges and box scores](man/bridges.md) |
| get an accepted set without a hand-picked threshold | [Identifiability gate and elbow threshold](man/gate.md) |
| read scores, weights and accepted CM parameter sets | [The result object](man/results.md) |
| ask about CM points between the CM parameter sets | [Interior queries](man/interior.md) |
| add a gate of your own | [A custom gate](extend/custom_gate.md) |
| look up a function | [API reference](api.md) |

## Related packages

| Package | What it does |
|---|---|
| [Smore.jl](https://drbergman-lab.github.io/Smore.jl/stable/) | loads SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together; start here for the whole pipeline |
| [SmoreBase.jl](https://drbergman-lab.github.io/SmoreBase.jl/stable/) | data containers, SMs, fitting the SM and profiling its parameters; SmoreFit.jl works on its types |
| [SmoreGSA.jl](https://drbergman-lab.github.io/SmoreGSA.jl/stable/) | global sensitivity analysis: how sensitive the CM output is to each CM parameter, computed through the SM |
| [SmoreExamples.jl](https://drbergman-lab.github.io/SmoreExamples.jl/stable/) | runnable notebooks |
