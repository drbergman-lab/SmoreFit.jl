# AGENTS.md — SmoreFit.jl

Operational notes for agents and people changing this repository: what is where, the commands that work, what must not break, and what looks wrong but is deliberate. Workflow rules (design brief, branching, when to commit, naming conventions, definition of done) are in [CLAUDE.md](CLAUDE.md) and are not repeated here. The behavioural specification is [PRD.md](PRD.md).

## What the package does

SmoreFit.jl builds a posterior on complex model (CM) parameters. Input: a surrogate model (SM), data, one SmoreBase.jl `ProfileLikelihoodResult` per CM parameter set, and the CM parameter sets. It fits and profiles the SM against the data, scores every CM parameter set by how well its SM-parameter confidence region agrees with the data's, applies a gate and a threshold, and returns a `CMPosteriorResult`.

Entry points, all exported from `src/SmoreFit.jl`:

| Name | File |
|---|---|
| `buildPosterior` (4 methods) | `src/posterior.jl` |
| `CMPosteriorResult`, `posteriorSamples`, `posteriorWeights`, `acceptedGrid`, `scoreGrid` | `src/types/posterior_result.jl` |
| `posteriorScore`, `inPosterior` | `src/interior.jl` |
| `AbstractGate`, `NullGate`, `IdentifiabilityMatchGate` | `src/types/gates.jl` |
| `applyGate`, `elbowThreshold`, `openSides` | `src/gate_elbow.jl` |

Not exported, but public as an extension interface: `SmoreFit.gateScores` and `SmoreFit.gateInterior` (`src/gate_elbow.jl`).

Internal: bridge scores in `src/bridge.jl`; the data-side fit and profile in `src/data_profiles.jl`. The full module map and the path of one call are in `docs/src/dev/architecture.md`.

## Commands

Run all of them from the repository root.

```
# tests (one file, test/runtests.jl; there is no way to select a single test set)
julia --project=. -e 'using Pkg; Pkg.test()'

# docs: set up once, then build (runs the doctests and every @example block)
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl

# doctests only, as the CI docs job runs them
julia --project=docs -e 'using Documenter: DocMeta, doctest; using SmoreFit; DocMeta.setdocmeta!(SmoreFit, :DocTestSetup, :(using SmoreFit); recursive=true); doctest(SmoreFit)'
```

The shell may set `JULIA_PROJECT`; always pass `--project=...` explicitly. A clean docs build prints one warning, `Skipping deployment`, when run outside CI.

## Layout

```
Project.toml              deps: SmoreBase, Distributions, Statistics
src/SmoreFit.jl           module, includes, exports
src/types/gates.jl        gate types
src/types/posterior_result.jl   result struct and its read functions
src/bridge.jl             boxes, traces, scores (internal)
src/data_profiles.jl      data-side fit and profile, default p0 (internal)
src/posterior.jl          buildPosterior
src/interior.jl           posteriorScore, inPosterior
src/gate_elbow.jl         openSides, applyGate, gateScores, gateInterior, elbowThreshold
test/runtests.jl          whole test suite
docs/Project.toml         docs environment: Documenter, DocumenterTiers (the depth selector), OrdinaryDiffEq, SmoreBase, SmoreFit
docs/make.jl              docs build; tierAssets(@__DIR__) checks the tier blocks and writes the selector's assets
docs/doctest_setup.jl     the posterior that docstring doctests start from
docs/src/                 index.md, man/, extend/, api.md, dev/
docs/src/assets/          tiers.css, tiers.js: written by tierAssets on every build, git-ignored
.github/workflows/CI.yml  tests (Julia 1.10, lts, pre) and the docs build and deploy
```

## Invariants

- Entry `i` of `uq_results`, `post.scores`, `post.gate_pass`, `post.accepted`, and row `i` of `post.cm_sample.params`, `post.lb_table`, `post.ub_table` describe the same CM parameter set. Only lengths are checked.
- `post.accepted == post.gate_pass .& (post.scores .> post.min_score)`.
- `post.scores` holds the bridge's scores and is never zeroed. Gated scores come from `_gatedScores` (`src/types/posterior_result.jl`); use it for anything that needs one gated score per CM parameter set.
- An interior query at a CM parameter set reproduces its stored (gated) score. Interior queries therefore read the bridge, box score and gate from `post`. A new setting that affects scores must be stored on `CMPosteriorResult` and read from there.
- `_profileBox` stores an open CI side at the edge of the profile range, and `gateInterior(::IdentifiabilityMatchGate, ...)` detects open sides at interior points by comparing with `_profileRange`. The two must agree.
- `buildPosterior` constructs `CMPosteriorResult` positionally. Changing the fields changes that call and breaks results saved by earlier versions.

## Documentation rules

- Pages follow the tier markup in `docs/src/`: `!!! tierbrief`, `!!! tierfull`, the code, `!!! tierdev`, in that order within a section. Never put a code block inside a tier block. No history (dates, decisions, version changes) on the pages.
- The depth selector comes from DocumenterTiers.jl (<https://github.com/drbergman-lab/DocumenterTiers.jl>), a dependency of the docs environment. `tierAssets(@__DIR__)` in `docs/make.jl` warns when tier blocks are out of order (brief, full, dev) or use an unknown tier name, writes `docs/src/assets/tiers.css` and `tiers.js`, and returns them as the site's assets. Do not add copies of the selector's files to this repository; a change to the selector is made in DocumenterTiers.jl.
- `docs/src/dev/architecture.md` is hidden from the sidebar below Dev depth by the default `gates` keyword of `tierAssets` (`"dev/architecture" => :dev`). Another Dev-only page needs its own entry in `gates`; without one it shows at every depth. A `gates` keyword passed in `docs/make.jl` is used instead of the default, so it lists `"dev/architecture" => :dev` as well.
- Terms: "complex model (CM)", "surrogate model (SM)", "CM parameter set", "prior range", "confidence interval (CI)", "open" and "bounded" CI sides, "identifiability gate", "elbow threshold". Package names carry ".jl" in prose.
- Every example runs: `jldoctest` in docstrings, `@example` on guide pages. The quick-start code exists in four places that must stay identical: `docs/doctest_setup.jl`, the `buildPosterior` docstring, `README.md` and `docs/src/index.md`.
- `docs/src/man/posterior.md` builds the guide example and stores it in `Main.SMOREFIT_DOCS_EXAMPLE`; the other guide pages read it in an `@setup` block. `expandfirst` in `docs/make.jl` makes that page run first.
- Other Smore docs sites link to these paths: `man/posterior.md`, `man/bridges.md`, `man/gate.md`, `man/results.md`, `man/interior.md`, `extend/custom_gate.md`, `api.md`. Do not rename them.

## Sharp edges

- **CLAUDE.md is out of date in two places.** Its "Project Overview" says "Status: not yet implemented" and its "Repository Structure" shows a stub. The package is implemented; the layout above is the current one.
- **`gateScores` and `gateInterior` have no underscore and are not exported.** Deliberate: users extend them, so they are public, but they are not meant to be called in ordinary use.
- **`buildPosterior` reads only `pass` from a gate's result.** The `scores` entry of the named tuple is what `applyGate` returns; it does not change `post.scores`.
- **The data-side profile does not inherit the CM side's settings.** `profile_options` defaults to `ProfileLikelihood()` whatever `uq_results[i].method` holds.
- **Scores depend on the number of profile points**, because a CI end is found between profile points.
- **Interior queries outside the range of the CM grid throw a `BoundsError`** from the interpolant, not an `ArgumentError`.
- **`acceptedGrid` returns an `Array{Bool}`, not a `BitArray`**; `openSides` returns a `BitMatrix`.
- **`CMPosteriorResult` has no `show` method.** Displaying one prints every field; end REPL lines with `;`.
- **`elbowThreshold` compares floating-point numbers with 0.** A point that lies exactly on the line can come out a rounding error below it: `elbowThreshold([0.9, 0.6, 0.3])` returns `tau = 0.6`.
- **SmoreBase.jl internals are called directly:** `SmoreBase._buildBoundsInterpolant`, `SmoreBase._lowerBounds`, `SmoreBase._upperBounds`.
- **A `CMData` whose number of times equals its number of CM parameter sets needs `dim_order`** (a SmoreBase.jl rule); examples avoid that case.
- **Julia 1.13 writes a `[sources]` entry with an absolute path into `docs/Project.toml`** during `Pkg.develop`. Do not commit it.
- **A local variable named like an imported SmoreBase.jl function shadows it for the whole function body** (for example `n_cm_param_sets`); `buildPosterior` uses `n_ps` for that reason.
