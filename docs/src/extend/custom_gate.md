# A custom gate

Add a gate of your own by subtyping [`AbstractGate`](@ref) and defining one method, or two if interior queries should work with it.

!!! tierbrief
    A gate decides which complex model (CM) parameter sets may count at all, before any threshold. Pass an instance as `gate` to [`buildPosterior`](@ref).

!!! tierfull
    SmoreFit.jl has two gates: [`NullGate`](@ref), which passes everything, and [`IdentifiabilityMatchGate`](@ref). A gate of your own sees the bridge scores, the profile results of every CM parameter set, and the profile result of the data, and says which CM parameter sets pass.

    The examples continue from [Building a posterior](../man/posterior.md): `sm`, `data`, `uq_results`, `cm_sample` and `post` are the objects built there.

```@setup customgate
using SmoreBase, SmoreFit, OrdinaryDiffEq
(; sm, sm_prior, t, cmOutput, cm_sample, cm_data, uq_results, data, post) = Main.SMOREFIT_DOCS_EXAMPLE
```

## The methods to define

| Method | Needed for | Returns |
|---|---|---|
| `SmoreFit.gateScores(gate::MyGate, scores, uq_results, data_profiles)` | `buildPosterior`, [`applyGate`](@ref) | a named tuple with `scores` (`Vector{Float64}`, 0 where a CM parameter set fails) and `pass` (`BitVector`), one entry per CM parameter set |
| `SmoreFit.gateInterior(gate::MyGate, score, lb, ub, post)` | [`posteriorScore`](@ref), [`inPosterior`](@ref) | the gated score of one interior CM point, a `Float64` |

!!! tierbrief
    Neither function is exported, so define the methods with the `SmoreFit.` prefix. `gateScores` is required; `gateInterior` only if [interior queries](../man/interior.md) are wanted.

!!! tierfull
    **`gateScores` arguments.** `scores` holds one bridge score per CM parameter set; `uq_results` the CM parameter sets' profile results, in the same order; `data_profiles` the profile result of the data. The named tuple may carry further fields, which `applyGate` hands back to the caller (the identifiability gate adds `mismatch` this way).

    **`gateInterior` arguments.** `score` is the bridge score of the interior point; `lb` and `ub` are the interpolated lower and upper CI bounds there, one entry per surrogate model (SM) parameter; `post` is the posterior being queried.

    See [`SmoreFit.gateScores`](@ref) and [`SmoreFit.gateInterior`](@ref) in the API reference.

## Example: every CI side bounded

!!! tierbrief
    `BoundedGate` passes a CM parameter set only when no side of any SM parameter's confidence interval (CI) is open, whatever the data's CI looks like.

```@example customgate
struct BoundedGate <: AbstractGate end

function SmoreFit.gateScores(::BoundedGate, scores, uq_results, data_profiles)
    pass = BitVector(.!any.(openSides.(uq_results)))
    return (scores = ifelse.(pass, Float64.(scores), 0.0), pass = pass)
end
nothing # hide
```

## Using it

!!! tierbrief
    [`applyGate`](@ref) tries the gate on an existing posterior without changing it. `buildPosterior` with `gate = BoundedGate()` builds a posterior that has it.

```@example customgate
count(applyGate(BoundedGate(), post).pass)       # how many CM parameter sets would pass
```

```@example customgate
bounded = buildPosterior(sm, data, uq_results, cm_sample; gate = BoundedGate(), min_score = :elbow)
typeof(bounded)
```

```@example customgate
acceptedGrid(bounded)
```

!!! tierdev
    Of the named tuple, `buildPosterior` reads only `pass`, and throws a `DimensionMismatch` if it does not have one entry per CM parameter set. `post.scores` always holds the bridge's scores; a gate cannot change them, it can only fail a CM parameter set, which then counts as score 0. The `scores` entry of the tuple is what `applyGate` returns. The gate instance is stored as `post.gate`, and its type is the second type parameter of `CMPosteriorResult{I,G}`. The built-in methods are in `src/gate_elbow.jl`, and the test suite defines a gate of its own (`_KeepFirstGate` in `test/runtests.jl`).

## Interior queries

!!! tierbrief
    Without a `gateInterior` method, interior queries on a posterior with the new gate throw an `ArgumentError`. The method gates the score of one interior point from its interpolated box.

!!! tierfull
    At an interior point there are no profiles, only the interpolated CI bounds `lb` and `ub`. The built-in identifiability gate treats a bound at the edge of the profile range as an open side, and the example does the same: the point passes when every bound lies strictly inside the profile range. The profile range is the SM prior range, or the range given as `ProfileLikelihood(bounds = ...)` when the profiles were run with one; both are on the stored profile results.

```@example customgate
try
    posteriorScore(bounded, [0.625, 0.125])
catch err
    showerror(stdout, err)
end
```

```@example customgate
function SmoreFit.gateInterior(::BoundedGate, score, lb, ub, post)
    uq     = post.uq_results[1]
    range  = uq.method.bounds === nothing ? uq.fit_result.prior : uq.method.bounds   # the profile range
    lo, hi = minimum.(range.distributions), maximum.(range.distributions)
    return all(lb .> lo) && all(ub .< hi) ? Float64(score) : 0.0
end

posteriorScore(bounded, [0.625 0.125; 0.425 0.225])
```

!!! tierdev
    `posteriorScore` returns the value of `gateInterior` as the score of the point, without further checks. To keep interior scores consistent with the scores at the CM parameter sets, return either `score` or `0.0`, and make the rule agree with `gateScores` at a CM parameter set.

!!! tierjournal "2026-11-27 — Gates are types with two unexported extension functions"
    Decided: gates subtype `AbstractGate`; a new gate adds a method of the unexported `SmoreFit.gateScores`, plus `SmoreFit.gateInterior` for interior queries. The gate's type is a parameter of `CMPosteriorResult{I,G}`, next to the interpolator's.

    Source: pull request #20, merged 2026-11-27.
