"""
    CMPosteriorResult{I<:AbstractCIInterpolator,G<:AbstractGate}

The posterior on CM parameters returned by [`buildPosterior`](@ref): for every CM parameter
set, its consistency score with the data, whether it passes the gate, and whether it is
accepted, together with everything that produced those three.

Build one with [`buildPosterior`](@ref). The type has no compact display: showing one prints
every field, all profiles included, so end a REPL line that returns one with `;`.

# Fields
One entry per CM parameter set, in the row order of `cm_sample.params`:
- `scores::Vector{Float64}`: the bridge's consistency score, in `[0, 1]`. A CM parameter set
  that fails the gate keeps its bridge score here; it counts as score 0 wherever a score is
  used ([`scoreGrid`](@ref), [`posteriorWeights`](@ref), `accepted`, the elbow threshold).
- `gate_pass::BitVector`: `true` where the CM parameter set passes `gate` (all `true` under
  [`NullGate`](@ref)).
- `accepted::BitVector`: `gate_pass .& (scores .> min_score)`.
- `uq_results::Vector{ProfileLikelihoodResult}`: the CM-side profiles passed to
  `buildPosterior`. Each `uq_results[i].method` holds the profile settings it was computed
  with.

The CM parameter sets:
- `cm_sample::AbstractCMSample`: the CM parameter sets, one per row of `cm_sample.params`. A
  `GridCMSample` also carries the grid `axes`.
- `cm_names::Vector{String}`: the CM parameter names.

The settings `buildPosterior` was called with:
- `bridge::Symbol`: `:box_overlap`, `:data_trace_in_box` or `:symmetric_trace`.
- `box_score::Symbol`: `:jaccard` or `:data_normalized`. Stored for every bridge and used only
  by `:box_overlap`; interior queries reuse it.
- `gate::G`: the posterior's [`AbstractGate`](@ref) ([`NullGate`](@ref) when none was asked
  for). Interior queries and [`applyGate`](@ref) use it.
- `min_score::Float64`: the threshold used for `accepted`, and the default threshold of
  [`inPosterior`](@ref). When `buildPosterior` was called with `min_score = :elbow`, this is
  the resulting elbow threshold.
- `interp::I`: the `AbstractCIInterpolator` passed as `interp` (stored for every layout).

The data side:
- `data_problem::SMFitProblem`: the problem (`sm`, `data`, SM `prior`, `loss`) that the SM was
  fitted to and profiled against; for the `(sm, data, ...)` methods, the problem they build.
- `data_profiles::ProfileLikelihoodResult`: the SM profiled against the data.
  `data_profiles.method` holds the settings (`buildPosterior`'s `profile_options`), and
  `data_profiles.fit_result.initial_parameters` the starting values of the data fit (`p0`).

For interior queries:
- `lb_table`, `ub_table`: `Matrix{Float64}`, `[n_cm_param_sets × n_sm_params]`, the lower and
  upper CI bounds of each CM parameter set. An open side holds the edge of the profile range
  (see [`IdentifiabilityMatchGate`](@ref)).
- `get_bounds`: a callable `θ_cm -> (lb, ub)` that interpolates the two tables across the CM
  grid (a `SmoreBase.CIBoundsInterpolant`) when `cm_sample` is a `GridCMSample`; `nothing` for
  any other layout.

# Reading the posterior
`accepted`, `scores`, `gate_pass` and `min_score` are fields, read as `post.accepted` and so
on. The functions [`posteriorSamples`](@ref), [`posteriorWeights`](@ref),
[`acceptedGrid`](@ref) and [`scoreGrid`](@ref) give the views built from them, and
[`posteriorScore`](@ref) and [`inPosterior`](@ref) answer for CM points between the CM
parameter sets.

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> typeof(post)
CMPosteriorResult{LinearCIInterp, NullGate}

julia> post.cm_names
2-element Vector{String}:
 "division"
 "death"

julia> findall(post.accepted)      # rows of post.cm_sample.params
3-element Vector{Int64}:
 1
 5
 9

julia> (post.bridge, post.box_score, post.min_score)
(:box_overlap, :jaccard, 0.0)
```

# Extended help

## Developer notes

For anyone working on SmoreFit.jl: `get_bounds` can be rebuilt from stored fields:
`SmoreBase._buildBoundsInterpolant(post.cm_sample, post.lb_table, post.ub_table, post.interp)`.
The data-side box and trace that the bridges compare against are not stored; they are
`SmoreFit._profileBox(post.data_profiles)` and `SmoreFit._profileTrace(post.data_profiles)`.
All three are internal functions.
"""
struct CMPosteriorResult{I<:AbstractCIInterpolator,G<:AbstractGate}
    cm_sample      :: AbstractCMSample
    cm_names       :: Vector{String}
    accepted       :: BitVector
    scores     :: Vector{Float64}
    bridge         :: Symbol
    min_score      :: Float64
    data_problem   :: SMFitProblem
    data_profiles  :: ProfileLikelihoodResult
    uq_results     :: Vector{ProfileLikelihoodResult}
    lb_table       :: Matrix{Float64}
    ub_table       :: Matrix{Float64}
    interp         :: I
    get_bounds     :: Union{Nothing,Function}
    box_score      :: Symbol
    gate           :: G
    gate_pass      :: BitVector
end

# Scores aligned with the CM param_sets, with 0 where a CM param_set fails the gate. Internal:
# everything that needs one score per CM param_set goes through this.
_gatedScores(r::CMPosteriorResult) = ifelse.(r.gate_pass, r.scores, 0.0)

"""
    posteriorSamples(post::CMPosteriorResult) -> Matrix{Float64}

Return the accepted CM parameter sets, one per row: the rows of `post.cm_sample.params` where
`post.accepted` is `true`, as `[n_accepted × n_cm_params]`. This is the posterior as an
unweighted set of CM parameter sets; the columns are named by `post.cm_names`.

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> posteriorSamples(post)
3×2 Matrix{Float64}:
 0.5  0.0
 0.6  0.1
 0.7  0.2
```
"""
posteriorSamples(r::CMPosteriorResult) = r.cm_sample.params[r.accepted, :]

"""
    posteriorWeights(post::CMPosteriorResult) -> Vector{Float64}

Return one weight per CM parameter set: the scores, with 0 where a CM parameter set fails the
gate, divided by their sum. This is the posterior as a discrete distribution over the CM
parameter sets, in the row order of `post.cm_sample.params`.

The weights do not depend on `post.min_score`: a CM parameter set that passes the gate has a
positive weight whenever its score is positive. If no CM parameter set has a positive score,
every weight is 0.

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> w = posteriorWeights(post);

julia> sum(w) ≈ 1
true

julia> findall(w .> 0)
3-element Vector{Int64}:
 1
 5
 9

julia> argmax(w)                   # the CM parameter set that generated the data
5
```
"""
function posteriorWeights(r::CMPosteriorResult)
    scores = _gatedScores(r)
    s = sum(scores)
    s == 0 && return zeros(Float64, length(scores))
    return scores ./ s
end

"""
    acceptedGrid(post::CMPosteriorResult) -> Array{Bool}

Return `post.accepted` arranged on the CM parameter grid: an array of size
`length.(post.cm_sample.axes)` whose entry `[i, j, ...]` belongs to the CM parameter set with
values `axes[1][i]`, `axes[2][j]`, ... .

Defined when `post.cm_sample` is a `GridCMSample`; any other layout throws an error.

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example; rows are the three
division rates, columns the three death rates.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> acceptedGrid(post)
3×3 Matrix{Bool}:
 1  0  0
 0  1  0
 0  0  1
```
"""
acceptedGrid(r::CMPosteriorResult) = reshapeToGrid(r.cm_sample, r.accepted)

"""
    scoreGrid(post::CMPosteriorResult) -> Array{Float64}

Return the scores arranged on the CM parameter grid, with 0 where a CM parameter set fails the
gate: an array of size `length.(post.cm_sample.axes)`, laid out as in [`acceptedGrid`](@ref).

Defined when `post.cm_sample` is a `GridCMSample`; any other layout throws an error.

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> S = scoreGrid(post);

julia> size(S)
(3, 3)

julia> S[2, 2] == post.scores[5]   # division = 0.6, death = 0.1
true

julia> findall(S .> 0)
3-element Vector{CartesianIndex{2}}:
 CartesianIndex(1, 1)
 CartesianIndex(2, 2)
 CartesianIndex(3, 3)
```
"""
scoreGrid(r::CMPosteriorResult) = reshapeToGrid(r.cm_sample, _gatedScores(r))
