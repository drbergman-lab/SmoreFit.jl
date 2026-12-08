# Architecture

Where each piece of SmoreFit.jl lives, how one [`buildPosterior`](@ref) call flows through it, and what has to stay true when it is changed.

## Module map

| Path | What lives there |
|---|---|
| `src/SmoreFit.jl` | the module: `using SmoreBase, Distributions, Statistics`, the `include`s in dependency order, and every `export` |
| `src/types/gates.jl` | `AbstractGate`, `NullGate`, `IdentifiabilityMatchGate` (types and docstrings only) |
| `src/types/posterior_result.jl` | `CMPosteriorResult{I,G}`; `_gatedScores`; `posteriorSamples`, `posteriorWeights`, `acceptedGrid`, `scoreGrid` |
| `src/bridge.jl` | the regions and the scores: `_profileBox`, `_profileTrace`, `_fractionInBox`, `_boxOverlapScore`, `_boxJaccardScore`, `_validateBoxScore`, `_boxScore`, `_consistencyBox`, `_consistency` |
| `src/data_profiles.jl` | the data side: `_profileAgainstData` (fit, then profile), `_cmParamSetMLE`, `_meanCmParamSetMLE` (the default `p0`) |
| `src/posterior.jl` | `buildPosterior`: one method that does the work and three that convert their arguments and call it |
| `src/interior.jl` | `_requireInteriorSupport`, `posteriorScore`, `inPosterior` |
| `src/gate_elbow.jl` | `openSides`, `applyGate`, `gateScores`, `_matchShapes`, `gateInterior`, `_profileRange`, `elbowThreshold` |
| `test/runtests.jl` | the whole test suite, one file |
| `docs/make.jl` | the docs build; runs `docs/journal.jl` first |
| `docs/journal.jl` | collects the `!!! tierjournal` blocks into `docs/src/dev/journal.md` and warns when tier blocks are out of order |
| `docs/doctest_setup.jl` | the small posterior that the docstring doctests start from |
| `docs/src/` | the pages: `index.md`, `man/`, `extend/`, `api.md`, `dev/` |

Exported names have no underscore prefix; internal helpers are `_camelCase`. `gateScores` and `gateInterior` are the exception: they have no underscore and are not exported, because users extend them (see [A custom gate](../extend/custom_gate.md)).

## One call, start to finish

`buildPosterior(sm, data, uq_results, cm_params)` with a matrix of CM parameter sets:

1. `src/posterior.jl`, matrix method: wraps the matrix with SmoreBase.jl's `CMSample(cm_params; names = cm_names)` and calls the `cm_sample` method.
2. `(sm, data, ...)` method: builds `SMFitProblem(sm, data, uq_results[1].fit_result.prior; loss)` and calls the `problem` method.
3. `problem` method, validation: one CM parameter set in `problem.data`; `length(uq_results)` equals the number of rows of `cm_sample.params`; `cm_names` has one name per CM parameter; `bridge`, `box_score` and a symbol `min_score` are known values.
4. Data side: `p0` defaults to `_meanCmParamSetMLE(uq_results)`; `_profileAgainstData` (`src/data_profiles.jl`) calls `fitSurrogate(problem, p0)` and then `quantifyUncertainty(profile_options, problem, fit, 1)`.
5. Scores: `_consistency(uq, data_plr, bridge, box_score)` for each CM parameter set (`src/bridge.jl`). The box bridges go through `_consistencyBox`; `:symmetric_trace` is computed in `_consistency` itself.
6. Gate: `gateScores(gate, scores, uq_results, data_plr).pass` becomes `gate_pass` (`src/gate_elbow.jl`).
7. Threshold: `min_score`, or `elbowThreshold(scores[gate_pass]).tau` for `:elbow`. Then `accepted = gate_pass .& (scores .> threshold)`.
8. CI tables: `lb_table` and `ub_table` from `_profileBox` of each entry of `uq_results`.
9. Interpolant: for a `GridCMSample`, `SmoreBase._buildBoundsInterpolant(cm_sample, lb_table, ub_table, interp)`; otherwise `nothing`.
10. The `CMPosteriorResult` is constructed positionally from all of the above.

An interior query, `posteriorScore(post, θ_cm)` (`src/interior.jl`): `_requireInteriorSupport(post)`; `lb, ub = post.get_bounds(θ_cm)`; `_consistencyBox(lb, ub, post)` scores the interpolated box with `post.data_profiles`, `post.bridge` and `post.box_score`; `gateInterior(post.gate, score, lb, ub, post)` gates it.

## What is used from SmoreBase.jl

| Kind | Names |
|---|---|
| public functions | `fitSurrogate`, `quantifyUncertainty`, `CMSample`, `reshapeToGrid`, `n_cm_param_sets` |
| public types | `SMFitProblem`, `ProfileLikelihood`, `ProfileLikelihoodResult`, `AbstractSurrogateModel`, `AbstractCMData`, `AbstractLoss`, `GaussianNLL`, `ParameterPrior`, `AbstractCMSample`, `GridCMSample`, `AbstractCIInterpolator`, `LinearCIInterp` |
| fields read | of `ProfileLikelihoodResult`: `profiles`, `fit_result.prior`, `method.bounds`; of `ProfileCurve`: `profile_values`, `log_likelihoods`, `optimal_parameters`, `ci_lower`, `ci_upper`, `threshold`; of a CM sample: `params`, `names`, and `axes` through `reshapeToGrid` |
| internal functions | `SmoreBase._buildBoundsInterpolant`, `SmoreBase._lowerBounds`, `SmoreBase._upperBounds` |

The three internal functions are not part of SmoreBase.jl's exported interface, so a SmoreBase.jl release can change them. `Project.toml` allows SmoreBase.jl from 0.5.2 up to, not including, 0.6.

## Invariants

- **Row alignment.** Entry `i` of `uq_results`, `scores`, `gate_pass` and `accepted`, and row `i` of `cm_sample.params`, `lb_table` and `ub_table`, all describe the same CM parameter set. Nothing checks this beyond the lengths; breaking it mislabels the posterior without an error.
- **`accepted == gate_pass .& (scores .> min_score)`.** Stored, not recomputed, so anything that changes one of the three after construction has to change `accepted` as well.
- **`scores` is never zeroed.** It holds the bridge's score, also for CM parameter sets that fail the gate. Every read that needs gated scores goes through `_gatedScores` (`src/types/posterior_result.jl`). Code that reads `post.scores` directly sees the scores before gating.
- **An interior query at a CM parameter set reproduces its gated score** (`post.scores` where the gate passes, 0 where it fails; not `post.scores` itself). This holds because interior queries take the bridge, box score and gate from `post` (`_consistencyBox(lb, ub, post)`, `gateInterior(post.gate, ...)`). A new setting that affects scores has to be stored on the result and read from there. The test suite checks it for both box bridges, both box scores and the identifiability gate.
- **An open CI side is stored at the edge of the profile range.** `_profileBox` writes it there; `gateInterior(::IdentifiabilityMatchGate, ...)` recognizes an open side at an interior point by comparing with `_profileRange`. Change one and the other breaks.
- **Field order of `CMPosteriorResult`.** `buildPosterior` constructs it positionally. Adding, removing or reordering a field changes the constructor and breaks results saved from an earlier version.

!!! tierjournal "2026-07-02 — A local variable named like a SmoreBase.jl function shadows it for the whole function"
    During the rename of "cohort" to `cm_param_set` (following SmoreBase.jl), a local variable in `buildPosterior` came to be called `n_cm_param_sets`. Julia scopes a local over the whole function body, so the earlier call `n_cm_param_sets(problem.data)` became an `UndefVarError`. The local is now `n_ps`, the name SmoreBase.jl uses for the same quantity.

    Source: `progress.md`, session of 2026-07-02 (file removed 2026-11-12, pull request #18); pull request #9.

## Tests

```
julia --project=. -e 'using Pkg; Pkg.test()'
```

The suite is one file, `test/runtests.jl`, with four top-level test sets: `"buildPosterior"` (bridges, outputs, `cm_names`, the `SMFitProblem` methods, default `p0`, interior queries, provenance, box scores, gate and elbow, validation), `"identifiability-match rule on CI shapes"`, `"elbowThreshold"`, and `"gate + elbow on a 3 × 4 grid"`. There is no switch for running one of them: the command runs the whole file.

The fixtures use a closed-form logistic `CustomSurrogateModel`, so the tests need no ODE solver.

## Docs

```
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Run both from the repository root. `docs/Manifest.toml` and `docs/build/` are git-ignored. On Julia 1.13 the `Pkg.develop` step writes a `[sources]` entry with an absolute path into `docs/Project.toml`; leave it out of commits.

### How the docs examples are wired

- **Docstrings.** The `jldoctest` blocks that need a posterior name `docs/doctest_setup.jl` in their `setup = ...`. That file is the example of the `buildPosterior` docstring, of the README's Quick start and of `docs/src/index.md`; the four are kept in step by hand. Each doctest block runs the file again in a fresh module, so its functions compile again: about 2 s per block.
- **Guide pages.** `docs/src/man/posterior.md` builds the larger example (an `ODESurrogateModel`, 63 CM parameter sets) in visible `@example` blocks. Its last block, hidden, stores the objects in `Main.SMOREFIT_DOCS_EXAMPLE`. The other guide pages and `extend/custom_gate.md` start with an `@setup` block that reads them back, so the fits and profiles run once per build. `expandfirst = ["man/posterior.md"]` in `docs/make.jl` makes that page run before the others; without it they fail with an `UndefVarError`.
- **Journal.** `docs/journal.jl` rewrites `docs/src/dev/journal.md` from the `!!! tierjournal` blocks on every build. Edit the blocks, not that file, and commit the regenerated file.
- **Tier selector.** `docs/src/assets/tiers.css` and `tiers.js` are shared by the five Smore docs sites. The second `NAV_GATES` entry in `tiers.js` matches `/dev/architecture`, not `/dev/`, because Documenter deploys the development version of the site under `/dev/`; for the same reason `docs/src/dev/` holds only this page and the journal.

CI builds and deploys the site in the `docs` job of `.github/workflows/CI.yml`, which then also runs `doctest(SmoreFit)`.

!!! tierjournal "2026-12-07 — Documentation pass: tiered pages, checked examples"
    Decided: the docs site moved from a single page with an `@autodocs` dump to tiered guide pages, an API reference, this page and a generated journal; every exported name has a doctest. One guide page builds the shared example and hands it to the others through a global in `Main`, to keep the build to one set of fits.

    Rejected: repeating the fits in a setup file included by every page. It ran the same fits twice (once visibly, once hidden) and kept two copies of the example code.

    Source: branch `feature/docs-pass`, 2026-12-07.

!!! tierjournal "2026-11-12 — progress.md removed"
    Decided: the session journal `progress.md` and the workflow steps that maintained it were dropped. Its dated entries are the source of most of the journal entries from May and July 2026 on these pages.

    Source: pull request #18, merged 2026-11-12.

## Where to make a change

| Change | Where |
|---|---|
| a new gate | the type in `src/types/gates.jl`; `gateScores` and `gateInterior` methods in `src/gate_elbow.jl`; `export` in `src/SmoreFit.jl`. `IdentifiabilityMatchGate` is the worked case: its `gateScores` method builds the open/bounded flags and hands them to `_matchShapes` |
| a new bridge | a branch in `_consistency` or `_consistencyBox` (`src/bridge.jl`); the list of valid symbols in `buildPosterior` (`src/posterior.jl`); `_requireInteriorSupport` (`src/interior.jl`) if it can be computed from a CM-side box alone |
| a new box score | `_validateBoxScore` and `_boxScore` in `src/bridge.jl` |
| a new stored setting | a field of `CMPosteriorResult` (`src/types/posterior_result.jl`) and the positional constructor call at the end of `buildPosterior` |
| the data-side fit or profile | `_profileAgainstData` in `src/data_profiles.jl` |
| interpolation between CM parameter sets | SmoreBase.jl (`src/types/ci_interp.jl` there); SmoreFit.jl only calls `_buildBoundsInterpolant` |

!!! tierjournal "2026-05-19 — Where SmoreFit.jl sits"
    Decided: SmoreBase.jl fits the SM to CM output and quantifies the uncertainty of the SM parameters; SmoreFit.jl is the step where data enter, and consumes SmoreBase.jl's types rather than defining its own. Implementation was deferred until the SmoreBase.jl pipeline had been validated end to end in SmoreExamples.jl.

    Source: `progress.md`, session of 2026-05-19 (file removed 2026-11-12, pull request #18).
