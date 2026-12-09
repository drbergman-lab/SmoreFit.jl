# Interior CM-point queries on CMPosteriorResult.
#
# The CM param_sets define a posterior at the sampled CM points. For an interior CM point (not
# among the CM param_sets), we interpolate the per-cm_param_set SM-parameter CI bounds across the CM grid via
# SmoreBase's `_buildBoundsInterpolant`, then evaluate the chosen bridge against the data
# profile at the interpolated box. v1 supports `GridCMSample` + `:box_overlap` /
# `:data_trace_in_box` only; `:symmetric_trace` and non-grid layouts error clearly.

function _requireInteriorSupport(post::CMPosteriorResult)
    post.cm_sample isa GridCMSample || throw(ArgumentError(
        "interior queries require a GridCMSample layout, got $(typeof(post.cm_sample))"
    ))
    post.bridge in (:box_overlap, :data_trace_in_box) || throw(ArgumentError(
        "interior queries are not supported for bridge :$(post.bridge); " *
        "use :box_overlap or :data_trace_in_box"
    ))
    post.get_bounds === nothing && throw(ArgumentError(
        "this CMPosteriorResult has no bounds interpolator (was it built with a non-grid layout?)"
    ))
    return nothing
end

# Score a CM-side box with the bridge settings `post` was built with (data profile, bridge,
# box_score), so interior queries at a sampled CM point reproduce its stored score.
# `buildPosterior` calls the five-argument method directly, since `post` doesn't exist yet.
_consistencyBox(cm_lo, cm_hi, post::CMPosteriorResult) =
    _consistencyBox(cm_lo, cm_hi, post.data_profiles, post.bridge, post.box_score)

"""
    posteriorScore(post::CMPosteriorResult, θ_cm::AbstractVector) -> Float64
    posteriorScore(post::CMPosteriorResult, queries::AbstractMatrix) -> Vector{Float64}

Return the consistency score at a CM point that need not be one of the CM parameter sets.

The CI bounds of the CM parameter sets are interpolated to `θ_cm` across the CM grid
(`post.get_bounds`), and the interpolated box is scored against the data's profile with the
settings `post` was built with: the same bridge, the same `box_score` and the same gate. A
point that fails the gate scores 0. At a CM parameter set the result reproduces its stored score
(`scoreGrid(post)` there).

`θ_cm` holds one value per CM parameter, in the order of `post.cm_names`. In the matrix form
`queries[k, :]` is the `k`-th point and the result has one score per row.

Available when `post.cm_sample` is a `GridCMSample` and `post.bridge` is `:box_overlap` or
`:data_trace_in_box`, for points inside the range of the grid.

# Throws
- `ArgumentError` for any other layout, for `:symmetric_trace`, and for a gate type without a
  [`SmoreFit.gateInterior`](@ref) method.
- `BoundsError` for a point outside the range of the CM grid.

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example, on a grid of division
rates `0.5, 0.6, 0.7` and death rates `0.0, 0.1, 0.2`.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> posteriorScore(post, [0.6, 0.1]) == post.scores[5]    # at a CM parameter set
true

julia> posteriorScore(post, [0.65, 0.15]) > 0                # between CM parameter sets
true

julia> posteriorScore(post, [0.65 0.15; 0.6 0.2]) .> 0       # two points at once
2-element BitVector:
 1
 0
```
"""
function posteriorScore(post::CMPosteriorResult, θ_cm::AbstractVector)
    _requireInteriorSupport(post)
    lb, ub = post.get_bounds(θ_cm)
    return gateInterior(post.gate, _consistencyBox(lb, ub, post), lb, ub, post)
end

function posteriorScore(post::CMPosteriorResult, queries::AbstractMatrix)
    _requireInteriorSupport(post)
    n = size(queries, 1)
    out = Vector{Float64}(undef, n)
    for k in 1:n
        lb, ub = post.get_bounds(@view queries[k, :])
        out[k] = gateInterior(post.gate, _consistencyBox(lb, ub, post), lb, ub, post)
    end
    return out
end

"""
    inPosterior(post::CMPosteriorResult, θ_cm::AbstractVector; min_score = post.min_score) -> Bool
    inPosterior(post::CMPosteriorResult, queries::AbstractMatrix; min_score = post.min_score) -> BitVector

Return whether a CM point that need not be one of the CM parameter sets is in the posterior:
`posteriorScore(post, θ_cm) > min_score`. In the matrix form `queries[k, :]` is the `k`-th
point and the result has one entry per row.

# Keyword arguments
- `min_score::Real = post.min_score`: the threshold. The default is the one `post` was built
  with, which is the elbow threshold if `buildPosterior` was called with `min_score = :elbow`.

Available under the same conditions as [`posteriorScore`](@ref), and throws the same errors.

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> inPosterior(post, [0.65, 0.15])
true

julia> inPosterior(post, [0.65 0.15; 0.6 0.2])
2-element BitVector:
 1
 0

julia> inPosterior(post, [0.65, 0.15]; min_score = 0.9)
false
```
"""
function inPosterior(
    post::CMPosteriorResult,
    θ_cm::AbstractVector;
    min_score::Real = post.min_score,
)
    return posteriorScore(post, θ_cm) > min_score
end

function inPosterior(
    post::CMPosteriorResult,
    queries::AbstractMatrix;
    min_score::Real = post.min_score,
)
    return BitVector(posteriorScore(post, queries) .> min_score)
end
