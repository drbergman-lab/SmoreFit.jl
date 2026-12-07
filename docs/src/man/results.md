# The result object

Read a [`CMPosteriorResult`](@ref): which complex model (CM) parameter sets are accepted, their scores and weights, and what the posterior was built from. The code continues from [Building a posterior](posterior.md), where `sm`, `data`, `uq_results`, `cm_sample` and `post` are built.

!!! tierbrief
    [`buildPosterior`](@ref) returns a `CMPosteriorResult`. Per-CM-parameter-set values are fields; the views built from them are functions.

!!! tierfull
    The result keeps both a yes/no answer (`accepted`) and a graded one (`scores`) for every CM parameter set, so which view of the posterior to use is decided when it is read, not when it is built.

    The posterior read on this page, `final`, is built with the identifiability gate and the elbow threshold, as in [Identifiability gate and elbow threshold](gate.md).

```@setup results
using SmoreBase, SmoreFit, OrdinaryDiffEq
(; sm, sm_prior, t, cmOutput, cm_sample, cm_data, uq_results, data, post) = Main.SMOREFIT_DOCS_EXAMPLE
```

```@example results
final = buildPosterior(sm, data, uq_results, cm_sample;
                       gate = IdentifiabilityMatchGate(), min_score = :elbow)
typeof(final)
```

## Fields and functions

| What | How to read it | Kind | Value |
|---|---|---|---|
| bridge score of each CM parameter set | `post.scores` | field | `Vector{Float64}`, in `[0, 1]` |
| which CM parameter sets pass the gate | `post.gate_pass` | field | `BitVector` |
| which CM parameter sets are accepted | `post.accepted` | field | `BitVector`, `gate_pass .& (scores .> min_score)` |
| the acceptance threshold | `post.min_score` | field | `Float64` |
| the accepted CM parameter sets | [`posteriorSamples`](@ref)`(post)` | function | `Matrix{Float64}`, one row each |
| a weight for each CM parameter set | [`posteriorWeights`](@ref)`(post)` | function | `Vector{Float64}`, sums to 1 |
| `accepted` on the CM grid | [`acceptedGrid`](@ref)`(post)` | function | `Array{Bool}` |
| the scores on the CM grid, 0 where the gate fails | [`scoreGrid`](@ref)`(post)` | function | `Array{Float64}` |

!!! tierfull
    The vectors have one entry per CM parameter set, in the row order of `post.cm_sample.params`. `post.scores` is the bridge's score before gating: a CM parameter set that fails the gate keeps its score there. The functions apply the gate.

## One entry per CM parameter set

!!! tierbrief
    `scores`, `gate_pass` and `accepted` line up with the rows of `post.cm_sample.params`.

```@example results
i = findfirst(==([0.6, 0.1]), eachrow(final.cm_sample.params))   # the CM parameter set that generated the data
(score = final.scores[i], passes_gate = final.gate_pass[i], accepted = final.accepted[i])
```

```@example results
final.accepted == (final.gate_pass .& (final.scores .> final.min_score))
```

## Accepted CM parameter sets and weights

!!! tierbrief
    [`posteriorSamples`](@ref) returns the accepted CM parameter sets, one per row, with columns in the order of `post.cm_names`. [`posteriorWeights`](@ref) returns the gated scores divided by their sum.

!!! tierfull
    These are two different posteriors. `posteriorSamples` is the accepted set, each member counting the same; it depends on `min_score`. `posteriorWeights` is a discrete distribution over all the CM parameter sets; it does not depend on `min_score`, so a CM parameter set below the threshold still has a positive weight if it passes the gate and its score is positive. If no score is positive, every weight is 0.

```@example results
final.cm_names
```

```@example results
posteriorSamples(final)
```

```@example results
w = posteriorWeights(final)
(sum = sum(w), positive = count(w .> 0), accepted = count(final.accepted))
```

## On the CM grid

!!! tierbrief
    [`acceptedGrid`](@ref) and [`scoreGrid`](@ref) arrange the values on the grid of CM parameter sets: entry `[i, j]` belongs to the `i`-th value of the first CM parameter and the `j`-th value of the second.

!!! tierfull
    Both need the CM parameter sets to be a `GridCMSample`; for any other layout they throw an error. The values along each dimension are `post.cm_sample.axes`. `scoreGrid` has 0 where a CM parameter set fails the gate, so it differs from `post.scores` there.

```@example results
final.cm_sample.axes
```

```@example results
acceptedGrid(final)
```

```@example results
round.(scoreGrid(final); digits = 2)
```

!!! tierjournal "2026-05-22 — The result keeps the CM sample, so it can be read on the grid"
    Decided: `CMPosteriorResult` stores the `AbstractCMSample` it was built on, and `acceptedGrid` and `scoreGrid` reshape onto the CM grid. Interpolating to interior CM points needs the same grid structure. The CM sample types were moved from SmoreGSA.jl into SmoreBase.jl at the same time, so that both packages share them.

    Source: `progress.md`, session of 2026-05-22 (file removed 2026-11-12, pull request #18).

!!! tierjournal "2026-07-02 — No stored posterior mode; `min_score` instead of a tolerance"
    Decided: the `posterior` keyword and field (`:accept` or `:graded`) were removed. They were validated and stored, but no computation read them: `posteriorSamples` always used `accepted` and `posteriorWeights` always used `scores`. The threshold keyword and field were named `min_score`, because a lower value accepts more CM parameter sets, the opposite of what "tolerance" suggests.

    Source: `progress.md`, session of 2026-07-02; pull request #10.

## What built the posterior

!!! tierbrief
    The result records the settings and inputs it was built from, so a posterior can be understood without the call that made it.

!!! tierfull
    - `post.bridge`, `post.box_score`, `post.gate`, `post.min_score` and `post.interp` are the keywords of `buildPosterior` as used. `post.min_score` holds the elbow threshold when `min_score = :elbow` was asked for.
    - `post.data_problem` is the `SMFitProblem` the SM was fitted to and profiled against on the data side, including the loss.
    - `post.data_profiles` is the data's profile result. Its `method` field holds the data-side profile settings, and `post.data_profiles.fit_result.initial_parameters` the starting values of the data fit.
    - `post.uq_results` holds the CM-side profile results that were passed in; each has its own `method`.
    - `post.lb_table` and `post.ub_table` hold the CI bounds of every CM parameter set, one row per CM parameter set and one column per SM parameter, with an open side at the edge of the profile range.
    - `post.get_bounds` interpolates those two tables to any point within the range of the CM grid; it is `nothing` when the CM parameter sets are not a grid. See [Interior queries](interior.md).

```@example results
(final.bridge, final.box_score, final.gate, final.min_score, final.interp)
```

```@example results
final.data_profiles.method
```

```@example results
final.data_profiles.fit_result.initial_parameters      # starting values of the data fit: r, K
```

```@example results
size(final.lb_table), final.get_bounds
```

!!! tierdev
    `CMPosteriorResult{I,G}` has the interpolator type and the gate type as parameters. `get_bounds` can be rebuilt from stored fields with the internal `SmoreBase._buildBoundsInterpolant(post.cm_sample, post.lb_table, post.ub_table, post.interp)`. The data-side box and trace are not stored; the internal `SmoreFit._profileBox(post.data_profiles)` and `SmoreFit._profileTrace(post.data_profiles)` recompute them. The struct has no custom `show` method, so displaying a result prints every field.

!!! tierjournal "2026-11-19 — The result records what built it (v0.7.0)"
    Decided: `CMPosteriorResult` gained `data_problem` and `interp`. Profile settings are not duplicated on the posterior: they are read from the profile results, `post.data_profiles.method` and `post.uq_results[i].method`, which SmoreBase.jl 0.5.2 records. The data-side box and trace are deliberately not stored or made public.

    Source: pull request #19, merged 2026-11-19; `PRD.md`.
