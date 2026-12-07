# Building a posterior

Score every complex model (CM) parameter set against data, and keep the ones that agree, with [`buildPosterior`](@ref).

!!! tierbrief
    `buildPosterior` needs four things: the surrogate model (SM), the data, one profile-likelihood result per CM parameter set, and the CM parameter sets themselves. This page makes all four for a small logistic-growth example and then calls it.

!!! tierfull
    SmoreFit.jl never runs the CM. It compares confidence regions of the SM parameters: one region per CM parameter set, computed beforehand with SmoreBase.jl from the CM output, and one region for the data, which `buildPosterior` computes itself by fitting and profiling the same SM against the data. A CM parameter set whose region agrees with the data's region is consistent with the data. How agreement is scored is the subject of [Bridges and box scores](bridges.md).

## What goes in

| Input | Type | What it is |
|---|---|---|
| `sm` | `AbstractSurrogateModel` | the SM that was fitted to the CM output |
| `data` | `AbstractCMData` holding one CM parameter set | the data, in the same kind of container as CM output |
| `uq_results` | `Vector{<:ProfileLikelihoodResult}` | one profile result per CM parameter set, from SmoreBase.jl's `quantifyUncertainty` |
| `cm_sample` | `AbstractCMSample`, or a matrix | the CM parameter sets; row `i` belongs to `uq_results[i]` |

!!! tierfull
    The pairing of profiles and CM parameter sets is by position only: `uq_results[i]` must be the profile of the CM output at row `i` of `cm_sample.params`. Nothing in a profile result records which CM parameter set it came from, so keeping the two in the same order is up to the caller.

## The SM

!!! tierbrief
    The SM is logistic growth, `du/dt = r·u·(1 − u/K)`, with SM parameters `r` and `K` and a prior range for each.

```@example posterior
using SmoreBase, SmoreFit, OrdinaryDiffEq

sm = ODESurrogateModel(
    ode_fn = (du, u, p, t) -> (du[1] = p[1] * u[1] * (1 - u[1] / p[2])),
    y0     = [0.01],
    solver = Tsit5(),
)
sm_prior = ParameterPrior([0.01, 0.5], [2.0, 12.0]; names = ["r", "K"])
nothing # hide
```

## The CM output

!!! tierbrief
    A function stands in for the CM. It has two CM parameters, a division rate and a death rate, and is evaluated on a 9 × 7 grid of CM parameter sets.

!!! tierfull
    A real CM would be run several times at each CM parameter set, and the mean and SD of its output over those runs would go into the `CMData`. Here `cmOutput` returns the mean population directly: a population that divides at rate `division`, dies at rate `death` and competes for space grows logistically with `r = division − death` and `K = 8·(1 − death/division)`. The SD is set to 0.3 at every time. The CM parameters and the SM parameters are different quantities, which is the situation SmoreFit.jl is for.

```@example posterior
t = collect(0.0:4.0:20.0)

function cmOutput(division, death)          # stands in for a CM
    r, K = division - death, 8 * (1 - death / division)
    return K ./ (1 .+ (K / 0.01 - 1) .* exp.(-r .* t))
end

cm_sample = GridCMSample(
    [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8],    # division rate
    [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3];               # death rate
    names = ["division", "death"],
)

μ       = reduce(hcat, [cmOutput(division, death) for (division, death) in eachrow(cm_sample.params)])
cm_data = CMData(μ = μ, σ = fill(0.3, size(μ)), times = t, cm_param_sets = size(μ, 2))
size(μ)                                      # times × CM parameter sets
```

## Profile the SM against each CM parameter set

!!! tierbrief
    SmoreBase.jl fits the SM to the CM output at every CM parameter set and profiles each fit. The result, `uq_results`, has one entry per CM parameter set, in the row order of `cm_sample.params`.

```@example posterior
cm_problem = SMFitProblem(sm, cm_data, sm_prior)
cm_fit     = fitSurrogate(cm_problem, [0.5, 5.0])
uq_results = quantifyUncertainty(ProfileLikelihood(), cm_problem, cm_fit)
length(uq_results)
```

## The data

!!! tierbrief
    The data go into the same kind of container as the CM output, a `CMData`, with one CM parameter set instead of many.

!!! tierfull
    Leaving out the `cm_param_sets` keyword gives a container whose CM-parameter-set dimension has size one, which is what `buildPosterior` requires. Any `AbstractCMData` with `n_cm_param_sets(data) == 1` is accepted. In this example the data are the output of the stand-in CM at division rate 0.6 and death rate 0.1, with a larger SD than the CM output has.

```@example posterior
data = CMData(μ = cmOutput(0.6, 0.1), σ = fill(0.5, length(t)), times = t)
n_cm_param_sets(data)
```

## Build the posterior

!!! tierbrief
    `buildPosterior` fits and profiles the SM against the data, scores every CM parameter set, and returns a [`CMPosteriorResult`](@ref). In the grids below, rows are division rates and columns are death rates.

!!! tierfull
    With the defaults, every CM parameter set whose score is above 0 is accepted. The scores themselves show how the accepted CM parameter sets differ: the highest lie along the diagonal where `division − death` equals the 0.5 of the data. [Identifiability gate and elbow threshold](gate.md) shows how to keep only those, and [The result object](results.md) lists everything the result holds.

```@example posterior
post = buildPosterior(sm, data, uq_results, cm_sample)
acceptedGrid(post)
```

```@example posterior
round.(scoreGrid(post); digits = 2)
```

!!! tierjournal "2026-05-22 — The data are a one-parameter-set CMData, paired with CM parameter sets by row"
    Decided: the data use the existing `CMData` container with a single CM parameter set, so no new type is needed. `uq_results` and the CM parameter sets are paired by row order, as in SmoreGSA.jl's `runSensitivity`.

    Why: a `ProfileLikelihoodResult` does not record its CM parameter set, and SmoreBase.jl cannot attach it, because `CMData` holds only summary statistics and never the CM's input parameters. A struct bundling the two was not added.

    Source: `progress.md`, session of 2026-05-22 (file removed 2026-11-12, pull request #18).

## Passing an `SMFitProblem` or a matrix

!!! tierbrief
    `buildPosterior` also takes the SM, data, SM prior and loss bundled as an `SMFitProblem`, and takes the CM parameter sets as a plain matrix.

!!! tierfull
    The `(sm, data, ...)` methods build the problem themselves, with the SM prior taken from `uq_results[1].fit_result.prior` and the loss from the `loss` keyword. The two forms give the same posterior when the problem holds that SM prior and that loss. A matrix of CM parameter sets, one per row, is wrapped with SmoreBase.jl's `CMSample`, which gives a `GridCMSample` if the rows form a regular grid and a `ScatteredCMSample` otherwise; its columns are named with `cm_names`.

```@example posterior
problem      = SMFitProblem(sm, data, sm_prior)
post_problem = buildPosterior(problem, uq_results, cm_sample)
post_problem.scores == post.scores
```

```@example posterior
post_matrix = buildPosterior(sm, data, uq_results, cm_sample.params; cm_names = ["division", "death"])
post_matrix.cm_sample isa GridCMSample
```

!!! tierjournal "2026-07-02 — CM parameter names come from the CM sample, not from a CM prior"
    Decided: `buildPosterior` takes no CM prior. Names default to `cm_sample.names`, with a `cm_names` keyword to override them; the matrix methods pass `cm_names` on to `CMSample`.

    Rejected: keeping the CM prior as an optional override next to `cm_names`. Two keywords for one job, and SmoreFit.jl never used the prior's distributions (SmoreGSA.jl's `runSensitivity` does, and keeps its CM prior).

    Later the same day a length check on `cm_names` was added, after review found that a wrong length would mislabel the posterior without an error.

    Source: `progress.md`, sessions of 2026-07-02; pull request #9.

## Keywords

| Keyword | Default | What it sets |
|---|---|---|
| `cm_names` | `cm_sample.names`; for a matrix, `"cm_1"`, `"cm_2"`, ... | the CM parameter names, one per CM parameter |
| `bridge` | `:box_overlap` | how the two regions are compared: `:box_overlap`, `:data_trace_in_box` or `:symmetric_trace` ([Bridges and box scores](bridges.md)) |
| `box_score` | `:jaccard` | the score of `:box_overlap`: `:jaccard` or `:data_normalized` ([Bridges and box scores](bridges.md)) |
| `profile_options` | `ProfileLikelihood()` | the settings of the data-side profile |
| `p0` | `nothing` | starting values for the data fit; `nothing` uses the mean of the CM parameter sets' best-fit SM parameters |
| `loss` | `GaussianNLL()` | the loss of the data fit; `(sm, data, ...)` methods only, the `problem` methods use `problem.loss` |
| `gate` | `NullGate()` | which CM parameter sets may count at all ([Identifiability gate and elbow threshold](gate.md)) |
| `min_score` | `0.0` | acceptance threshold: a number, or `:elbow` ([Identifiability gate and elbow threshold](gate.md)) |
| `interp` | `LinearCIInterp()` | how CI bounds are interpolated between CM parameter sets ([Interior queries](interior.md)) |

!!! tierfull
    **The data-side profile does not copy the CM side's settings.** `profile_options` defaults to `ProfileLikelihood()`: 50 points per SM parameter, a 95% confidence level, and the SM prior range as the profile range. If `uq_results` was computed with another `confidence_level` or with `bounds`, pass the same values here, so that both regions are built the same way. The number of points changes where a CI end is found between profile points, so it changes the scores as well.

    **Acceptance.** A CM parameter set is accepted when it passes the gate and its score is greater than `min_score`. With the default `0.0`, any overlap at all is enough.

```@example posterior
options = ProfileLikelihood(n_points = 30)
post30  = buildPosterior(sm, data, uq_results, cm_sample; profile_options = options, p0 = [0.5, 6.0])
post30.data_profiles.method.n_points
```

## What is checked

| Condition | Error |
|---|---|
| `data` holds more than one CM parameter set | `ArgumentError` |
| `length(uq_results)` differs from the number of rows of `cm_sample.params` | `ArgumentError` |
| `cm_names` does not have one name per CM parameter | `ArgumentError` |
| `bridge` is not one of the three bridges | `ArgumentError` |
| `box_score` is not `:jaccard` or `:data_normalized` | `ArgumentError` |
| `min_score` is a symbol other than `:elbow` | `ArgumentError` |
| the CM parameter sets form a grid and `interp` is not `LinearCIInterp()` | error from SmoreBase.jl |

```@example posterior
try
    buildPosterior(sm, cm_data, uq_results, cm_sample)   # cm_data holds 63 CM parameter sets
catch err
    showerror(stdout, err)
end
```

```@example posterior
Core.eval(Main, :(SMOREFIT_DOCS_EXAMPLE = $((; sm, sm_prior, t, cmOutput, cm_sample, cm_data, cm_problem, cm_fit, uq_results, data, post)))) # hide
nothing # hide
```
