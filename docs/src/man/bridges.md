# Bridges and box scores

Choose how the confidence region of a complex model (CM) parameter set is compared with the data's, with the `bridge` and `box_score` keywords of [`buildPosterior`](@ref).

!!! tierbrief
    A bridge turns two profile-likelihood results, one for a CM parameter set and one for the data, into a score between 0 and 1. There are three bridges; the default, `:box_overlap`, has two ways of scoring.

!!! tierfull
    Both the CM output and the data are seen through the same surrogate model (SM), so each gives a confidence region in the same space, the space of the SM parameters. A CM parameter set is consistent with the data to the extent that the two regions agree. Profiles describe a region one SM parameter at a time, so the region itself is not available; the bridges work on two summaries of it, the box and the trace.

    The examples continue from [Building a posterior](posterior.md): `sm`, `data`, `uq_results`, `cm_sample` and `post` are the objects built there.

```@setup bridges
using SmoreBase, SmoreFit, OrdinaryDiffEq
(; sm, sm_prior, t, cmOutput, cm_sample, cm_data, uq_results, data, post) = Main.SMOREFIT_DOCS_EXAMPLE
```

## Boxes and traces

!!! tierbrief
    The box of a profile result is the product of the confidence intervals (CIs) of the SM parameters. Its trace is the set of points the profiles pass through while inside those CIs.

!!! tierfull
    **Box.** One interval per SM parameter, from the lower to the upper end of its CI. Where a CI side is open, the box extends to the edge of the profile range on that side (the SM prior range, unless the profile was run with `ProfileLikelihood(bounds = ...)`), so the box is always bounded.

    **Trace.** Each SM parameter's profile is a path through SM-parameter space: at every profile point the profiled SM parameter is held at a value and the others are re-optimized. The trace keeps the points whose profile log-likelihood is at or above the CI threshold and pools them over all SM parameters. Each point is a full SM-parameter vector.

    The CM-side boxes are stored on the result as `post.lb_table` and `post.ub_table`, one row per CM parameter set and one column per SM parameter. The data-side CI ends are on the data's profile result, `post.data_profiles`.

```@example bridges
i = findfirst(==([0.6, 0.1]), eachrow(cm_sample.params))   # the CM parameter set that generated the data
(lower = post.lb_table[i, :], upper = post.ub_table[i, :])
```

```@example bridges
[(pc.parameter_name, pc.ci_lower, pc.ci_upper) for pc in post.data_profiles.profiles]
```

!!! tierdev
    The box and the trace of a profile result are computed by the internal functions `SmoreFit._profileBox` and `SmoreFit._profileTrace` in `src/bridge.jl`. `_profileBox` takes the edge of the profile range from the first and last entries of `ProfileCurve.profile_values`, so it relies on SmoreBase.jl sweeping each profile over the whole profile range.

!!! tierjournal "2026-05-22 — Marginal CIs from SmoreBase.jl; an open side ends at the edge of the swept range"
    Decided: the regions are built from SmoreBase.jl's `ProfileCurve.ci_lower` and `ci_upper` as they are, which use a χ² threshold with one degree of freedom per profile. Thresholds are not recomputed here. A `nothing` bound becomes the edge of the swept range rather than ±Inf, so that the prior still bounds a direction in which the SM parameter is not identified.

    Rejected: the MATLAB SMoRe ParS choice of a χ² threshold with as many degrees of freedom as SM parameters, applied to one-dimensional profiles. A joint cutoff applied to a profile in which one SM parameter is held fixed is not a valid confidence statement.

    Source: `progress.md`, session of 2026-05-22 (file removed 2026-11-12, pull request #18); `PRD.md`.

## The three bridges

| `bridge` | Score of a CM parameter set | Interior queries |
|---|---|---|
| `:box_overlap` (default) | overlap of its box with the data's box, scored as `box_score` says | yes |
| `:data_trace_in_box` | fraction of the data's trace points that lie inside its box | yes |
| `:symmetric_trace` | the larger of two fractions: the data's trace points inside its box, and its trace points inside the data's box | no |

!!! tierbrief
    All three give 0 when the two regions are disjoint and a number up to 1 otherwise. In the grids below, rows are division rates and columns are death rates.

!!! tierfull
    The trace bridges count points. The points are the profile's grid points, so a trace fraction changes with the number of points per profile and with the way the SM is parameterized.

    `:data_trace_in_box` scores 1 for any CM parameter set whose box contains the whole of the data's trace, however large that box is. In this example that happens at the three CM parameter sets where `division − death` is 0.2: growth is so slow there that the CM output hardly limits the SM parameters, the CI of `K` is open on both sides, and the box spans the whole prior range of `K`. The default `:box_overlap` with `box_score = :jaccard` scores the same CM parameter sets close to 0, and the [identifiability gate](gate.md) removes them whatever the bridge.

    Only the box of a CM parameter set can be interpolated between CM parameter sets, so [interior queries](interior.md) are available for the two bridges that use nothing else from the CM side.

```@example bridges
trace = buildPosterior(sm, data, uq_results, cm_sample; bridge = :data_trace_in_box)
round.(scoreGrid(trace); digits = 2)
```

```@example bridges
symmetric = buildPosterior(sm, data, uq_results, cm_sample; bridge = :symmetric_trace)
round.(scoreGrid(symmetric); digits = 2)
```

!!! tierjournal "2026-05-22 — Three bridges"
    Decided: one `bridge` keyword with three values, `:box_overlap`, `:data_trace_in_box` (the `all_profiles` method of MATLAB SMoRe ParS) and `:symmetric_trace`.

    Rejected: porting the six `acceptance_method` variants of MATLAB SMoRe ParS's `acceptSampledABMParameters.m` as they were.

    Open: a trace fraction depends on how the profile points are spaced, so the graded value is a proxy. The session notes name an arc-length (Jacobian-weighted) integral along the trace as the principled replacement, and a distance between the two traces as a further idea; neither is built.

    Source: `progress.md`, session of 2026-05-22 (file removed 2026-11-12, pull request #18); `PRD.md`, "Future directions".

## Box score

| `box_score` | Score under `:box_overlap` |
|---|---|
| `:jaccard` (default) | volume of the overlap ÷ volume of the union of the two boxes |
| `:data_normalized` | volume of the overlap ÷ volume of the data's box |

!!! tierbrief
    `box_score` sets how `:box_overlap` turns the overlap of two boxes into a score. The trace bridges ignore it.

!!! tierfull
    A volume is the product of the box's widths, each in the units of its SM parameter. Boxes that are disjoint in any one SM parameter score 0 under both.

    **`:jaccard`** is symmetric in the two boxes and reaches 1 only when they are identical. A box that is much wider or much narrower than the other scores low even when one contains the other. In the example the data have a larger SD than the CM output, so the data's box is the wider one, and the CM parameter set that generated the data scores well below 1.

    **`:data_normalized`** asks how much of the data's box is covered. A CM parameter set whose box contains the data's box scores 1 however wide it is, which rewards a CM parameter set for having an open CI. That is why it is not the default.

    A box with zero width in some SM parameter has zero volume and scores 0 under `:jaccard`. SmoreBase.jl warns when a profile gives a zero-width CI.

```@example bridges
normalized = buildPosterior(sm, data, uq_results, cm_sample; box_score = :data_normalized)
round.(scoreGrid(normalized); digits = 2)
```

```@example bridges
round.(scoreGrid(post); digits = 2)      # the default, box_score = :jaccard
```

!!! tierdev
    The scores are `SmoreFit._boxJaccardScore` and `SmoreFit._boxOverlapScore` in `src/bridge.jl`. The Jaccard score is computed as `1 / (V_cm/V_∩ + V_data/V_∩ − 1)` from per-dimension width ratios, so that many SM parameters or extreme widths cannot underflow or overflow it into `NaN`; a ratio that overflows gives 0. `_boxOverlapScore` treats a zero-width data dimension as a point: factor 1 if the CM box contains it, score 0 otherwise. The result stores the choice as `post.box_score`, and interior queries read it from there.

!!! tierjournal "2026-11-12 — Jaccard box score added (v0.5.1), then made the default (v0.6.0)"
    Problem: the data-normalized score is not symmetric, although the README and docstrings of the time said it was, and it gives a CM box that contains the data box a score of 1.0 however large that box is. Open CIs make this common, because an open side is stretched to the edge of the swept range. In the Tier 1 study for the bridge paper, all 27 false accepts with an open CI scored 1.0; as Jaccard they score at most 0.006, and the bridge's rank agreement with both ground truths goes from negative to 0.74–0.93.

    Decided: v0.5.1 added `box_score` with `:jaccard` and `:data_normalized`, kept the data-normalized default and warned once that it would change. v0.6.0 made `:jaccard` the default and removed the warning. SmoreFit.jl's own zero-width-CI warning from v0.5.1 was removed in v0.6.0, because SmoreBase.jl 0.5.1 warns at the source.

    Source: pull requests #16 and #17, both merged 2026-11-12.
