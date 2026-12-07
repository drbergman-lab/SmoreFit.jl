# SmoreFit

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://drbergman-lab.github.io/SmoreFit.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://drbergman-lab.github.io/SmoreFit.jl/dev/)
[![Build Status](https://github.com/drbergman-lab/SmoreFit.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/drbergman-lab/SmoreFit.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/drbergman-lab/SmoreFit.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/drbergman-lab/SmoreFit.jl)

Posterior inference on complex model (CM) parameter space for the [Smore](https://github.com/drbergman-lab/Smore.jl) surrogate modeling ecosystem. SmoreFit takes a fitted surrogate model (SM) from [SmoreBase.jl](https://github.com/drbergman-lab/SmoreBase.jl) and real-world observational data, and builds a posterior over CM parameters.

---

## Installation

SmoreFit requires Julia 1.10.10 or later. It is registered in the [BergmanLabRegistry](https://github.com/drbergman-lab/BergmanLabRegistry), which you add once per Julia installation together with Julia's General registry (Julia adds General by itself only when no other registry is installed). In the Julia REPL, press `]` to enter the package manager, then run:

```
pkg> registry add General
pkg> registry add https://github.com/drbergman-lab/BergmanLabRegistry
pkg> add SmoreBase SmoreFit
```

`add Smore` instead installs [Smore.jl](https://github.com/drbergman-lab/Smore.jl), which brings SmoreBase.jl, SmoreFit.jl and SmoreGSA.jl together (`using Smore` loads all three); SmoreFit.jl can also be installed on its own, as above, with SmoreBase.jl next to it because the Usage below loads both.

## How it works

The Smore pipeline produces, for each CM param_set, a **profile likelihood** of the surrogate model's parameters fit to the CM-generated data. SmoreFit then profiles the *same* surrogate against the **real observational data**, putting both in the same SM-parameter space, and bridges the two — a cm_param_set is in the posterior iff its SM-parameter confidence region overlaps the data's.

## Usage

```julia
using SmoreBase, SmoreFit

# Inputs you already have from the upstream pipeline:
#   sm         :: AbstractSurrogateModel             — the SM used for CM param_set profiling
#   data       :: CMData (n_cm_param_sets == 1)         — real observational data
#   uq_results :: Vector{ProfileLikelihoodResult}    — one per cm_param_set (from quantifyUncertainty)
#   cm_params  :: Matrix [n_cm_param_sets × n_cm_params]    — row-aligned with uq_results

post = buildPosterior(sm, data, uq_results, cm_params)
# CM parameter names default to auto-generated "cm_1", ...; pass `cm_names = [...]` to override,
# or attach names to a GridCMSample/ScatteredCMSample up front and pass that instead of cm_params.

posteriorSamples(post)   # accepted CM parameter vectors (the posterior as a sample set)
posteriorWeights(post)   # scores normalized to a discrete graded posterior
acceptedGrid(post)       # accepted reshaped onto the CM grid (GridCMSample only)
scoreGrid(post)          # scores reshaped onto the CM grid
```

### If you already hold an `SMFitProblem`

`buildPosterior` also dispatches on `SMFitProblem` directly — convenient when the SM, real data, SM prior, and loss are already bundled:

```julia
problem = SMFitProblem(sm, data, sm_prior)
post    = buildPosterior(problem, uq_results, cm_params)
```

The `problem` form uses `problem.loss`; the `(sm, data, …)` form takes a `loss` kwarg (default `GaussianNLL()`).

### Bridge methods

`bridge::Symbol` selects how the two SM-parameter confidence regions are compared:

| Bridge | Score |
|---|---|
| `:box_overlap` *(default)* | Overlap of the two hyper-rectangles (per-parameter marginal χ²(1) CIs), scored per `box_score` (below). |
| `:data_trace_in_box` | Fraction of data profile trace points (in-CI portion) that lie inside the CM box. |
| `:symmetric_trace` | Max of the two-way trace-in-box fractions. |

A `nothing` CI bound (unidentified on that side) falls back to the edge of the prior range — *not* ±Inf — so the prior still bounds the region.

#### Box score

`box_score::Symbol` selects how `:box_overlap` scores the overlap (the trace bridges ignore it). Volumes are products of widths in the SM parameters' native coordinates.

| `box_score` | Score |
|---|---|
| `:jaccard` *(default)* | Overlap volume ÷ volume of the union of the two boxes (Jaccard index). Symmetric; 1 only for identical boxes. |
| `:data_normalized` | Overlap volume ÷ data-box volume. Not symmetric: a CM box containing the data box scores 1 however large it is. |

The default is `:jaccard` (since v0.6; earlier versions used `:data_normalized`). The data-normalized score rewards width — an open CI stretched to the edge of the prior range contains the data box and scores 1 — while Jaccard penalizes it. To reproduce pre-v0.6 scores:

```julia
post = buildPosterior(sm, data, uq_results, cm_params; box_score = :data_normalized)
```

The chosen score is stored on the result (`post.box_score`) and reused by interior queries.

### Posterior representation

Both views are always available on `CMPosteriorResult` — which one to use is a choice made when
you call the accessor:

- `posteriorSamples(post)` — hard accept/reject: passes the gate and `score > min_score`; the accepted CM vectors.
- `posteriorWeights(post)` — the scores kept as a continuous graded posterior, normalized to sum to one (0 where a CM param_set fails the gate).

The scores are `post.scores`; `scoreGrid(post)` gives them on the CM grid with 0 where the gate fails.

### Identifiability gate and elbow threshold

Two filters turn raw bridge scores into an accepted set without a hand-picked threshold:

- **Identifiability gate** — each side of each SM parameter's CI is either bounded or open (the profile never crossed its threshold inside the prior range). A CM param_set passes if its CI has the same shape as the data's CI on every side: bounded where the data's is bounded, open where the data's is open. A CM param_set that fails scores 0.
- **Elbow threshold** — sort the positive scores from high to low, join the first and last with a straight line, and take the score of the point farthest below that line as τ_elbow; accept `score > τ_elbow`. Tied scores share one fate. With fewer than three positive scores, or no point below the line, τ_elbow = 0.

```julia
post = buildPosterior(sm, data, uq_results, cm_params;
                      gate = IdentifiabilityMatchGate(), min_score = :elbow)
post.scores       # the bridge's score of every CM param_set
post.gate_pass    # which CM param_sets pass the gate
post.min_score    # τ_elbow, from the scores that pass
post.accepted     # passes the gate and scores above τ_elbow
```

**A posterior has one gate.** It is chosen in `buildPosterior`, stored as `post.gate`, and used by everything that reads the posterior afterwards. A CM param_set that fails it counts as score 0: in `scoreGrid`, in `posteriorWeights`, in `accepted`, in the elbow and in interior queries. The scores of the CM param_sets that pass are `post.scores[post.gate_pass]`.

```julia
g = applyGate(post)          # the gate's result in full: (scores, pass, mismatch)
count(.!g.pass)              # how many CM param_sets fail
dropdims(count(g.mismatch; dims = 1); dims = 1)   # failures per SM parameter (rows) and side (columns)

applyGate(NullGate(), post)  # special case: what a different gate would do; post is unchanged
openSides(uq_results[1])     # [n_sm_params × 2]: row = SM parameter, columns = (lower, upper); true = open
elbowThreshold(post.scores[post.gate_pass])   # (tau, rank, n_positive, note)
```

**Gates are types.** `gate` takes any `AbstractGate`; the default `NullGate()` passes everything. The gate is a type parameter of `CMPosteriorResult{I,G}`, alongside the interpolator. To add a gate, subtype `AbstractGate` and define the unexported `SmoreFit.gateScores(gate, scores, uq_results, data_profiles)`; define `SmoreFit.gateInterior(gate, score, lb, ub, post)` as well if interior queries should work with it.

**Interior queries apply the same gate.** For `IdentifiabilityMatchGate`, a side of the interpolated box counts as open when its bound sits at the edge of the profile range, and as bounded when it lies strictly inside.

The profile range of an SM parameter is normally its prior range. If the profiles were run with `ProfileLikelihood(bounds = ...)`, it is that range instead: SmoreBase needs `bounds` when the prior is unbounded (for example a Normal), and `bounds` can also narrow a finite prior range.

### Interior CM-point queries

The result stores the CM param_sets' `uq_results` and a prebuilt CI-bound interpolator over the CM grid, so you can query any interior CM point without re-running anything:

```julia
posteriorScore(post, [θ1, θ2])                    # score ∈ [0,1] at one interior point
inPosterior(post, [θ1, θ2])                       # Bool, using post.min_score
inPosterior(post, queries; min_score = 0.05)      # batch + threshold override; queries is [N × n_cm_params]
```

Interior queries require a `GridCMSample` layout and `bridge ∈ (:box_overlap, :data_trace_in_box)`; `:symmetric_trace` and scattered layouts raise a clear `ArgumentError`. The interpolator is selected via the `interp` kwarg on `buildPosterior` (default `LinearCIInterp()`).

> **Note on CM param_set sampling density.** Linear bound interpolation is reliable when consecutive
> CM param_sets' CIs overlap each other *in SM-parameter space* — equivalently, when the bound surface
> moves only a fraction of its own width between adjacent cm_param_sets. The relevant
> dimensionless ratio compares SM-space quantities top and bottom: how far the bound shifts
> (an SM-parameter quantity, with the CM step folded into the finite-difference numerator)
> versus how wide the CI is (also an SM-parameter quantity). Three different things make that
> ratio large — a steep manifold, tight CIs, or coarse CM param_set spacing — and the interpolator
> can't distinguish them; in each case the interpolated box jumps past the data box, and
> interior queries can return zero even near a cm_param_set that *is* in the posterior. The
> only knob the user controls is param_set density, so the corrective action is the same in all
> three: add cm_param_sets where the geometry is changing fast. A refinement diagnostic that
> surfaces this is a planned next step.

## Background

- [PRD.md](PRD.md) — behavioral spec and acceptance criteria.

---

## Implementation Status

> For Claude Code sessions: this section is the authoritative record of what has been built. Update it as features are completed. See [PRD.md](PRD.md) for behavioral specifications.

### Complete

- [x] `buildPosterior` — posterior on CM parameter space given real-world data + SM UQ from
  SmoreBase. Profiles the SM against the data, then bridges those profiles against the
  per-cm_param_set CM profiles via one of three selectable methods (`:box_overlap`,
  `:data_trace_in_box`, `:symmetric_trace`), with `:box_overlap` scored as Jaccard or
  data-normalized via `box_score`. Returns a grid-aware `CMPosteriorResult`
  (`posteriorSamples`, `posteriorWeights`, `acceptedGrid`, `scoreGrid`). Real data is a
  single-param-set `CMData`; CM parameter locations use the shared `AbstractCMSample` types.
  Dispatches on either `(sm, data, …)` or an `SMFitProblem` already in hand.
- [x] Interior CM-point queries — `inPosterior(post, θ_cm)` and `posteriorScore(post, θ_cm)`
  (with batch + `min_score` override). Interpolates the per-cm_param_set SM-parameter CI bounds across
  the CM grid via `LinearCIInterp` and evaluates the chosen bridge against the data profile.
  `GridCMSample` + `:box_overlap` / `:data_trace_in_box` only; other configurations error.
- [x] Gates and elbow threshold — `AbstractGate` with `NullGate` (default) and
  `IdentifiabilityMatchGate` (CI shape must match the data's). The gate is chosen in
  `buildPosterior`; the result stores `scores` and `gate_pass`, and every read of the
  posterior (grid scores, weights, acceptance, elbow, interior queries) treats a failing
  cm_param_set as score 0. `applyGate(post)` reports the gate's result; `elbowThreshold`
  (τ_elbow from the sorted positive scores) via `min_score = :elbow`; `openSides`.
  `CMPosteriorResult{I,G}` carries the interpolator and gate types.
