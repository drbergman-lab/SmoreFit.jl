# AGENTS.md — SmoreFit.jl

Notes for agents and people changing this repository: the working rules, what is where, the commands that work, what must not break, and what looks wrong but is deliberate.

## Read first

- [README.md](README.md): project overview and **Roadmap** (what remains).
- [PRD.md](PRD.md): behavioral specification for every feature — acceptance criteria and edge cases.

Start any feature session by reading the relevant PRD entry and the Roadmap section of `README.md`.

## Working rules

### Scope

All SmoreFit feature work belongs here. For work on:
- Core types, SM fitting, UQ → `SmoreBase.jl`
- Global sensitivity analysis → `SmoreGSA.jl`
- Worked examples → `SmoreExamples.jl` (do **not** add model-specific code here)

### Worktree sessions

When a session is launched inside a git worktree (primary working directory ends with `.claude/worktrees/<name>`), **all file reads and writes must use paths rooted at the worktree, not the main repo root.** The main repo may appear as an "Additional working directory" in the environment block — ignore it for file edits.

### Git

Branching:
- Never modify `main` directly.
- Default base branch is `main` unless specified otherwise.
- Branch names: `feature/<short-desc>`.
- After merging, delete the feature branch.

**Never stage or commit without explicit instruction.**
The human reviews diffs and stages files themselves. Do not run `git add`, `git stage`, or `git commit` unless the human explicitly asks you to. You may run read-only git commands (`git status`, `git diff`, `git log`, `git branch`) freely.

### Required workflow for any change

1. Generate a **design brief** in the assistant response **before any code changes**.
2. Wait for human approval.
   1. Update PRD.md to include new feature or changes.
3. Create the feature branch: `git checkout -b feature/<desc>`.
4. Implement in the feature branch only.
5. Remove the feature from the [README.md](README.md) Roadmap when it is complete.
6. Trim PRD.md to reflect final implementation before merging.
7. Tell the human the branch is ready; they will review, stage, and commit.

**Design brief template:**
```
# Design Brief: [Feature/Refactor Name]

## Motivation
[1-2 sentences: why is this change needed?]

## Scope
- **Files affected:** `src/...`
- **New files:** (if applicable)
- **Breaking changes:** Yes/No

## Proposed Architecture
[2-3 paragraphs or diagram]

## Testing Strategy
- Unit tests for: [list]
- Integration tests: [if applicable]

## Estimated Effort
- Lines of code: ~[estimate]
- Risk level: Low / Medium / High
```

### Definition of done

A feature is complete when **all** of the following are true:

1. **Tests pass:** `julia --project=. -e 'using Pkg; Pkg.test()'` runs green.
2. **Docstrings written:** Every exported function has a docstring with description, arguments, return value, and at least one example.
3. **README updated:** the Roadmap no longer lists the feature.
4. **PRD reflects reality:** If implementation deviated, update the PRD entry.
5. **No regressions:** Full test suite has no new failures.

### Naming conventions

- **Functions:** `camelCase` (e.g., `buildPosterior`)
  - `camelCase` distinguishes function calls from variable/field names, consistent with ModelManager.jl
- **Internal helpers:** `_camelCase` prefix
- **Types / Structs:** `PascalCase` (e.g., `CMPosteriorResult`)
- **Constants / module-level refs:** `snake_case` for internal refs; `SCREAMING_SNAKE_CASE` for env vars
- **Files:** `snake_case.jl`
- **Exported vs internal:** public API exported from `src/SmoreFit.jl`; internal helpers prefixed `_`

Package entrypoint: `src/SmoreFit.jl` — add `include(...)` and update `export` when adding new source files.

### Julia environment

- Do not edit `Manifest.toml` or add/bump dependencies without explicit approval.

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
- `SmoreBase.ciBox` stores an open CI side at the edge of the profile range, and `gateInterior(::IdentifiabilityMatchGate, ...)` detects open sides at interior points by comparing with `_profileRange`. The two must agree.
- `buildPosterior` constructs `CMPosteriorResult` positionally. Changing the fields changes that call and breaks results saved by earlier versions.

## Documentation rules

- Pages follow the tier markup in `docs/src/`: `!!! tierbrief`, `!!! tierfull`, the code, `!!! tierdev`, in that order within a section. Never put a code block inside a tier block. No history (dates, decisions, version changes) on the pages.
- Docstrings in `src/` have no tier blocks: the REPL would print them literally. Detail that a page would put in a `tierfull` block goes under a final `# Extended help` heading (which `?name` leaves out and `??name` shows), and notes for maintainers under `## Developer notes` inside it.
- The depth selector comes from DocumenterTiers.jl (<https://github.com/drbergman-lab/DocumenterTiers.jl>), a dependency of the docs environment. `tierAssets(@__DIR__)` in `docs/make.jl` warns when tier blocks are out of order (brief, full, dev) or use an unknown tier name, writes `docs/src/assets/tiers.css` and `tiers.js`, and returns them as the site's assets. Do not add copies of the selector's files to this repository; a change to the selector is made in DocumenterTiers.jl.
- `docs/src/dev/architecture.md` is hidden from the sidebar below Dev depth by the default `gates` keyword of `tierAssets` (`"dev/architecture" => :dev`). Another Dev-only page needs its own entry in `gates`; without one it shows at every depth. A `gates` keyword passed in `docs/make.jl` is used instead of the default, so it lists `"dev/architecture" => :dev` as well.
- Terms: "complex model (CM)", "surrogate model (SM)", "CM parameter set", "prior range", "confidence interval (CI)", "open" and "bounded" CI sides, "identifiability gate", "elbow threshold". Package names carry ".jl" in prose.
- Every example runs: `jldoctest` in docstrings, `@example` on guide pages. The quick-start code exists in four places that must stay identical: `docs/doctest_setup.jl`, the `buildPosterior` docstring, `README.md` and `docs/src/index.md`.
- `docs/src/man/posterior.md` builds the guide example and stores it in `Main.SMOREFIT_DOCS_EXAMPLE`; the other guide pages read it in an `@setup` block. `expandfirst` in `docs/make.jl` makes that page run first.
- Other Smore docs sites link to these paths: `man/posterior.md`, `man/bridges.md`, `man/gate.md`, `man/results.md`, `man/interior.md`, `extend/custom_gate.md`, `api.md`. Do not rename them.

## Sharp edges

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
