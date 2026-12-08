# Identifiability gate and elbow threshold

Turn bridge scores into an accepted set of complex model (CM) parameter sets without choosing a threshold by hand: `gate = IdentifiabilityMatchGate()` and `min_score = :elbow` in [`buildPosterior`](@ref). The code continues from [Building a posterior](posterior.md), where `sm`, `data`, `uq_results`, `cm_sample` and `post` are built.

!!! tierbrief
    The identifiability gate removes CM parameter sets whose confidence intervals (CIs) have a different shape from the data's. The elbow threshold then picks the cut-off from the scores themselves.

!!! tierfull
    The two are independent: either can be used without the other. The gate looks only at which CI sides are open and never at the scores; the elbow threshold looks only at the scores. Without either, `buildPosterior` uses the gate `NullGate()`, which passes every CM parameter set, and the threshold 0.

```@setup gate
using SmoreBase, SmoreFit, OrdinaryDiffEq
(; sm, sm_prior, t, cmOutput, cm_sample, cm_data, uq_results, data, post) = Main.SMOREFIT_DOCS_EXAMPLE
```

## Open and bounded CI sides

!!! tierbrief
    [`openSides`](@ref) reports, for one profile result, which sides of each surrogate model (SM) parameter's CI are open: one row per SM parameter, columns for the lower and the upper side.

!!! tierfull
    A CI side is open when the profile does not cross the CI threshold on that side anywhere in the profile range; SmoreBase.jl then reports the bound as `nothing`. Otherwise the side is bounded. An open side means the CM output (or the data) does not limit the SM parameter in that direction.

    In the example, the data limit both `r` and `K` on both sides. The CM parameter set with division rate 0.4 and death rate 0.2 grows too slowly to come near its plateau within the observed times: its CI for `K` is open on both sides, and its CI for `r` is open below. The grid shows which CM parameter sets have at least one open side; rows are division rates and columns are death rates.

```@example gate
openSides(post.data_profiles)
```

```@example gate
i = findfirst(==([0.4, 0.2]), eachrow(cm_sample.params))
openSides(uq_results[i])
```

```@example gate
reshapeToGrid(cm_sample, [any(openSides(uq)) for uq in uq_results])
```

## The identifiability gate

!!! tierbrief
    With `gate = IdentifiabilityMatchGate()`, a CM parameter set passes only if every CI side has the data's shape: bounded where the data's is bounded, open where the data's is open. A CM parameter set that fails counts as score 0 and is never accepted.

!!! tierfull
    An open side stretches the box of a CM parameter set to the edge of the profile range, and a box that wide can score high for its width alone (see [Bridges and box scores](bridges.md)). The gate removes such CM parameter sets by the shape of their CIs, before any score is looked at. It works in both directions: where the data's CI is open on some side, a CM parameter set must be open on that side too.

    The gate is a property of the posterior. It is chosen once, in `buildPosterior`, stored as `post.gate`, and applied by everything that reads the posterior: `post.accepted`, [`scoreGrid`](@ref), [`posteriorWeights`](@ref), the elbow threshold and [interior queries](interior.md). `post.gate_pass` records which CM parameter sets pass. `post.scores` keeps the bridge's score of every CM parameter set, including those that fail; the scores of the ones that pass are `post.scores[post.gate_pass]`.

    Under `:data_trace_in_box`, `:symmetric_trace` and `box_score = :data_normalized`, a CM parameter set with an open side can score 1 for the width of its box alone; under the default `box_score = :jaccard` the same width lowers the score instead.

```@example gate
(post.gate, all(post.gate_pass))          # post was built with the default gate, which passes everything
```

```@example gate
gated = buildPosterior(sm, data, uq_results, cm_sample; gate = IdentifiabilityMatchGate())
reshapeToGrid(cm_sample, gated.gate_pass)
```

```@example gate
trace       = buildPosterior(sm, data, uq_results, cm_sample; bridge = :data_trace_in_box)
trace_gated = buildPosterior(sm, data, uq_results, cm_sample; bridge = :data_trace_in_box,
                             gate = IdentifiabilityMatchGate())
(without_gate = count(trace.accepted), with_gate = count(trace_gated.accepted))
```

```@example gate
maximum(trace_gated.scores[.!trace_gated.gate_pass])    # bridge scores of failing CM parameter sets are kept
```

!!! tierdev
    The default gate is `NullGate()`, under which every entry of `gate_pass` is `true`. The gate is a type parameter of the result, `CMPosteriorResult{I,G}`. The rule on open and bounded flags is `SmoreFit._matchShapes` in `src/gate_elbow.jl`; the gate types are in `src/types/gates.jl`.

## What the gate did

!!! tierbrief
    [`applyGate`](@ref) returns the gate's result in full: the gated scores, the pass flags and, for the identifiability gate, which sides differ from the data's.

!!! tierfull
    `mismatch[i, j, 1]` is `true` when CM parameter set `i` differs from the data on the lower side of SM parameter `j`, and `mismatch[i, j, 2]` on the upper side. Counting over the first dimension gives the number of failures for each SM parameter (rows) and side (columns).

    `applyGate(gate, post)` evaluates another gate on the same scores without changing `post`. Use it to see what a gate would do before building a posterior with it.

```@example gate
g = applyGate(gated)
count(.!g.pass)                                    # CM parameter sets that fail
```

```@example gate
dropdims(count(g.mismatch; dims = 1); dims = 1)    # rows: r, K; columns: lower, upper
```

```@example gate
count(applyGate(IdentifiabilityMatchGate(), post).pass) == count(gated.gate_pass)   # post itself has the default gate
```

## The elbow threshold

!!! tierbrief
    [`elbowThreshold`](@ref) takes a set of scores and returns the threshold at their elbow: the point where the sorted scores turn from a few high ones to many low ones.

!!! tierfull
    Sort the positive scores from highest to lowest and plot them against rank, with both axes scaled to run from 0 to 1. Join the first and last points with a straight line. The elbow is the point farthest below that line, and the elbow threshold is its score. A CM parameter set is accepted when its score is greater than the threshold, so the elbow point itself is rejected, and CM parameter sets with equal scores are accepted or rejected together.

    When fewer than three scores are positive, or no point lies below the line, the threshold is 0 and `note` says why; every positive score is then accepted.

    The function returns a named tuple: `tau` is the threshold, `rank` the position of the elbow among the sorted positive scores, and `n_positive` their number.

```@example gate
passing = gated.scores[gated.gate_pass]
round.(sort(filter(>(0), passing); rev = true); digits = 3)
```

```@example gate
e = elbowThreshold(passing)
```

## Gate and elbow together

!!! tierbrief
    `min_score = :elbow` applies the elbow threshold to the scores that pass the gate and stores it as `post.min_score`.

!!! tierfull
    With the default `NullGate()`, `min_score = :elbow` takes the elbow of all the scores. The stored threshold is also the default threshold of [`inPosterior`](@ref), so interior queries use the same cut-off as the CM parameter sets.

```@example gate
final = buildPosterior(sm, data, uq_results, cm_sample;
                       gate = IdentifiabilityMatchGate(), min_score = :elbow)
final.min_score == e.tau
```

```@example gate
acceptedGrid(final)
```

```@example gate
posteriorSamples(final)        # division, death
```

!!! tierjournal "2026-11-27 — Gate and elbow threshold moved into the package (v0.8.0)"
    Decided: the two score filters prototyped for the bridge paper became part of `buildPosterior`, so the paper notebook calls the package instead of a script. The definitions were copied from the prototype unchanged. The gate lives on the posterior, chosen once; the result stores the bridge's scores and a pass mask rather than zeroed scores, and everything that reads scores along the CM grid treats a failing CM parameter set as 0. `min_score = :elbow` stores the resolved threshold, so `inPosterior` uses it by default.

    Rejected: an `applyGate` method that takes a new score vector. Scores computed outside the package are gated by indexing with `post.gate_pass`.

    Source: pull request #20, merged 2026-11-27.
