# Interior queries

Ask whether a complex model (CM) point that lies between the CM parameter sets is in the posterior, with [`posteriorScore`](@ref) and [`inPosterior`](@ref). The code continues from [Building a posterior](posterior.md), where `sm`, `data`, `uq_results`, `cm_sample` and `post` are built.

!!! tierbrief
    `posteriorScore(post, θ_cm)` returns the score at any point inside the grid of CM parameter sets, and `inPosterior(post, θ_cm)` compares it with the posterior's threshold. Nothing is simulated or fitted again.

!!! tierfull
    The CM output is known only at the CM parameter sets, so between them the result interpolates. What is interpolated is the confidence-interval (CI) bounds of the surrogate model (SM) parameters: the box of each CM parameter set is known, the box at the query point is read off by interpolating across the CM grid, and that box is scored against the data's profile with the same bridge, box score and gate the posterior was built with. At a CM parameter set, the query reproduces the gated score there, the entry of `scoreGrid(post)`: `post.scores` where the CM parameter set passes the gate, and 0 where it fails, whatever `post.scores` holds.

    The posterior queried on this page, `final`, is built with the identifiability gate and the elbow threshold, as in [Identifiability gate and elbow threshold](gate.md); `post` has neither.

```@setup interior
using SmoreBase, SmoreFit, OrdinaryDiffEq
(; sm, sm_prior, t, cmOutput, cm_sample, cm_data, uq_results, data, post) = Main.SMOREFIT_DOCS_EXAMPLE
```

```@example interior
final = buildPosterior(sm, data, uq_results, cm_sample;
                       gate = IdentifiabilityMatchGate(), min_score = :elbow)
final.min_score
```

## One point

!!! tierbrief
    A point is a vector with one value per CM parameter, in the order of `post.cm_names`: here a division rate and a death rate.

```@example interior
posteriorScore(final, [0.625, 0.125])        # halfway between two CM parameter sets
```

```@example interior
inPosterior(final, [0.625, 0.125])           # score > final.min_score
```

```@example interior
i = findfirst(==([0.6, 0.1]), eachrow(cm_sample.params))
posteriorScore(final, [0.6, 0.1]) ≈ final.scores[i]      # at a CM parameter set
```

## Many points

!!! tierbrief
    Pass a matrix with one point per row to get one answer per row. The `min_score` keyword of `inPosterior` overrides the posterior's threshold for that call.

!!! tierfull
    `inPosterior` is `posteriorScore(post, θ_cm) > min_score`, with `min_score` defaulting to `post.min_score`: the value given to `buildPosterior`, or the elbow threshold it found when `min_score = :elbow` was asked for. The override takes a number.

```@example interior
queries = [0.625 0.125; 0.6 0.125; 0.475 0.275]
posteriorScore(final, queries)
```

```@example interior
inPosterior(final, queries)
```

```@example interior
inPosterior(final, queries; min_score = 0.3)
```

## When they are available

| Requirement | Otherwise |
|---|---|
| the CM parameter sets are a `GridCMSample` | `ArgumentError` |
| the bridge is `:box_overlap` or `:data_trace_in_box` | `ArgumentError` for `:symmetric_trace` |
| the point lies within the range of the grid in every CM parameter | `BoundsError` |
| the gate's type has a `SmoreFit.gateInterior` method (both built-in gates do) | `ArgumentError` |

!!! tierfull
    `:symmetric_trace` needs the trace of the CM parameter set as well as its box, and a trace cannot be interpolated the way a box can. A set of CM parameter sets that is not a regular grid has no interpolant: SmoreBase.jl implements CI-bound interpolation for a grid (`LinearCIInterp()`, the default of the `interp` keyword of [`buildPosterior`](@ref)) and not yet for scattered points. Points outside the grid are not extrapolated.

```@example interior
scattered = buildPosterior(sm, data, uq_results, ScatteredCMSample(cm_sample.params))
try
    posteriorScore(scattered, [0.6, 0.1])
catch err
    showerror(stdout, err)
end
```

## With a gate

!!! tierbrief
    Interior queries apply the posterior's gate: a point that fails it scores 0.

!!! tierfull
    At an interior point there is no profile to look at, so the identifiability gate reads the CI shape off the interpolated box. A side counts as open when its interpolated bound is at the edge of the profile range, and as bounded when it lies strictly inside. The profile range of an SM parameter is its prior range, or the range given as `ProfileLikelihood(bounds = ...)` if the profiles of the CM output were run with one. The point passes if every side has the same shape as the data's.

    In the example, the point below lies among CM parameter sets whose CI for `K` is open above. Without a gate the bridge gives it a small positive score; with the identifiability gate it scores 0.

```@example interior
(without_gate = posteriorScore(post, [0.425, 0.225]), with_gate = posteriorScore(final, [0.425, 0.225]))
```

!!! tierdev
    The gate enters through `SmoreFit.gateInterior(post.gate, score, lb, ub, post)`, called by `posteriorScore` in `src/interior.jl`. For `IdentifiabilityMatchGate` the profile range is taken from the first CM-side profile result, `post.uq_results[1]`, by `SmoreFit._profileRange` in `src/gate_elbow.jl`. A gate type without a `gateInterior` method makes interior queries throw; see [A custom gate](../extend/custom_gate.md).

!!! tierjournal "2026-11-27 — Interior queries apply the gate, using the edge of the profile range"
    Decided: at an interior point a side of the interpolated box is open when its bound is at or beyond the edge of the profile range. An open CI bound is stored at the edge of whichever range the profile used, so that is the edge the gate compares against; at a CM parameter set this reproduces the grid score. The range is the SM prior range unless the profiles were run with `ProfileLikelihood(bounds = ...)`. SmoreBase.jl was not changed.

    Source: pull request #20, merged 2026-11-27.

## CM sampling density

!!! tierbrief
    An interior score is only as good as the interpolation of the CI bounds between neighbouring CM parameter sets. Where it is poor, the remedy is more CM parameter sets.

!!! tierfull
    Linear interpolation of the bounds is reliable when the boxes of neighbouring CM parameter sets overlap each other in SM-parameter space, that is, when a CI bound moves by only a fraction of the CI's own width from one CM parameter set to the next. Three things make that movement large compared with the width: SM parameters that depend steeply on the CM parameters, tight CIs, and coarse spacing of the CM parameter sets. The interpolation cannot tell them apart, and in each case the interpolated box can miss the data's box, so that an interior query returns 0 close to a CM parameter set that is accepted. The spacing is the one of the three a user controls: add CM parameter sets where the bounds change fast.

    SmoreFit.jl has no diagnostic for this yet. A direct check is to leave CM parameter sets out, build the posterior on the rest, and compare the interior scores at the left-out CM parameter sets with the scores they get when included. The example keeps every second division rate and every second death rate.

```@example interior
keep   = [d in (0.4, 0.5, 0.6, 0.7, 0.8) && δ in (0.0, 0.1, 0.2, 0.3) for (d, δ) in eachrow(cm_sample.params)]
coarse = buildPosterior(sm, data, uq_results[keep],
                        GridCMSample(cm_sample.params[keep, :]; names = cm_sample.names))
left_out = cm_sample.params[.!keep, :]
maximum(abs.(posteriorScore(coarse, left_out) .- post.scores[.!keep]))   # largest error at a left-out CM parameter set
```

!!! tierjournal "2026-05-24 — Interior queries by interpolating CI bounds; refinement diagnostic left for later"
    Decided: interior CM points are scored by interpolating the per-CM-parameter-set CI bounds across the CM grid and running the bridge on the interpolated box, for a grid layout and the two bridges that need only the CM-side box.

    Open: a refinement diagnostic that reports, per grid edge, how far the bound moves relative to the CI width (and a curvature variant for axes with three or more points), so that users can add CM parameter sets where flagged. Also open: interpolating the whole profile curve instead of only its two bounds.

    Source: commit `7395c0c` (2026-05-24); `PRD.md`, "Future directions".
