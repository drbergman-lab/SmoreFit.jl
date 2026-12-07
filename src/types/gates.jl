"""
    AbstractGate

Supertype of the gates of a posterior. A gate decides, before any threshold is applied, which
CM parameter sets may count at all: a CM parameter set that fails the gate counts as score 0
and is never accepted.

A posterior has one gate. It is chosen in [`buildPosterior`](@ref) (`gate = ...`), stored as
`post.gate`, and used by everything that reads the posterior afterwards. [`applyGate`](@ref)
reports what it did.

Built-in gates: [`NullGate`](@ref) (no gating, the default) and
[`IdentifiabilityMatchGate`](@ref).

# Adding a gate
Subtype `AbstractGate` and add methods of two functions. Neither is exported, so define them
with the `SmoreFit.` prefix.

- [`SmoreFit.gateScores`](@ref) is required. `SmoreFit.gateScores(gate, scores, uq_results,
  data_profiles)` returns a named tuple with at least `scores` (`Vector{Float64}`, 0 where a
  CM parameter set fails) and `pass` (a `BitVector`).
- [`SmoreFit.gateInterior`](@ref) is needed only for interior queries
  ([`posteriorScore`](@ref), [`inPosterior`](@ref)). `SmoreFit.gateInterior(gate, score, lb,
  ub, post)` returns the gated score of one interior CM point as a `Float64`. Without it,
  interior queries on a posterior built with that gate throw an `ArgumentError`.

# Examples
A gate that passes a CM parameter set only when every side of every SM parameter's confidence
interval is bounded. `post` is the posterior built in the [`buildPosterior`](@ref) example.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> struct BoundedGate <: AbstractGate end

julia> function SmoreFit.gateScores(::BoundedGate, scores, uq_results, data_profiles)
           pass = BitVector(.!any.(openSides.(uq_results)))
           return (scores = ifelse.(pass, Float64.(scores), 0.0), pass = pass)
       end;

julia> findall(.!applyGate(BoundedGate(), post).pass)   # the CM parameter sets that fail
1-element Vector{Int64}:
 7
```
"""
abstract type AbstractGate end

"""
    NullGate()

The gate that lets every CM parameter set through: every entry of `post.gate_pass` is `true`
and the scores count as the bridge computed them. The default `gate` of
[`buildPosterior`](@ref).

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example, which sets no `gate`.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> post.gate
NullGate()

julia> all(post.gate_pass)
true
```
"""
struct NullGate <: AbstractGate end

"""
    IdentifiabilityMatchGate()

The identifiability gate. Each side of each SM parameter's confidence interval (CI) is either
bounded or open (see [`openSides`](@ref)). A CM parameter set passes if, on every side of every
SM parameter, its CI has the same shape as the data's CI: bounded where the data's is bounded,
open where the data's is open. A CM parameter set that fails counts as score 0.

The gate uses only the CI shapes, never the scores, so it is the same for every bridge.

At an interior CM point (see [`posteriorScore`](@ref)) the CI shape is read off the
interpolated box: a side is open if the interpolated bound sits at the edge of the profile
range, and bounded if it lies strictly inside.

The **profile range** of an SM parameter is the range its profile covers:
- normally, the SM prior range;
- if the profiles were run with `ProfileLikelihood(bounds = ...)`, that range instead. SmoreBase.jl
  needs `bounds` when the prior is unbounded (for example a Normal), because a profile needs a
  finite range; `bounds` can also narrow a finite prior range.

# Examples
`sm`, `data`, `uq_results` and `cm_sample` are those of the [`buildPosterior`](@ref) example.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> gated = buildPosterior(sm, data, uq_results, cm_sample; gate = IdentifiabilityMatchGate());

julia> findall(.!gated.gate_pass)        # one CM parameter set fails the gate
1-element Vector{Int64}:
 7

julia> openSides(uq_results[7])          # its CI for K (row 2) is open above (column 2)
2×2 BitMatrix:
 0  0
 0  1

julia> openSides(gated.data_profiles)    # the data's CI is bounded on every side
2×2 BitMatrix:
 0  0
 0  0
```
"""
struct IdentifiabilityMatchGate <: AbstractGate end
