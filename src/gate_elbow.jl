# The two filters applied to bridge scores before a posterior is read off them:
#   gateScores       scores + a gate → which CM param_sets pass (a failing one counts as score 0)
#   elbowThreshold   scores → τ_elbow (accept score > τ_elbow)
# `buildPosterior` applies them via `gate` and `min_score = :elbow`; `applyGate` reports a
# posterior's gate result. Gate types are in types/gates.jl.

"""
    openSides(plr::ProfileLikelihoodResult) -> BitMatrix
    openSides(lower, upper) -> BitMatrix

Return which sides of each SM parameter's confidence interval (CI) are open, as
`[n_sm_params × 2]`: row `j` is SM parameter `j`, column 1 its lower side, column 2 its upper
side; `true` means open, `false` bounded.

A side is open when the profile does not cross the CI threshold on that side within the
profile range, which SmoreBase.jl reports as a `nothing` bound (`ProfileCurve.ci_lower`,
`ProfileCurve.ci_upper`). The second form takes the bounds directly, one entry per SM
parameter in each of `lower` and `upper`; `nothing` and `missing` both count as open. It
throws a `DimensionMismatch` if the two differ in length.

# Examples
```jldoctest
julia> using SmoreFit

julia> open = openSides([0.1, 5.0], [0.3, nothing])   # the second SM parameter is open above
2×2 BitMatrix:
 0  0
 0  1

julia> open[2, 2]
true

julia> any(open)
true
```

With a profile result, here the seventh of the `uq_results` of the [`buildPosterior`](@ref)
example:

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> openSides(uq_results[7])
2×2 BitMatrix:
 0  0
 0  1
```
"""
openSides(plr::ProfileLikelihoodResult) =
    openSides([pc.ci_lower for pc in plr.profiles], [pc.ci_upper for pc in plr.profiles])

function openSides(lower, upper)
    length(lower) == length(upper) || throw(DimensionMismatch(
        "lower has $(length(lower)) entries, upper has $(length(upper))"
    ))
    isOpen(x) = x === nothing || x === missing
    return BitMatrix([isOpen(side[j]) for j in eachindex(lower), side in (lower, upper)])
end

"""
    applyGate(post::CMPosteriorResult) -> NamedTuple
    applyGate(gate::AbstractGate, post::CMPosteriorResult) -> NamedTuple

Return what a gate does to the scores of a posterior.

`applyGate(post)` uses the posterior's own gate, `post.gate`: the one chosen in
[`buildPosterior`](@ref) and already reflected in `post.gate_pass`, `post.accepted`,
[`scoreGrid`](@ref) and [`posteriorWeights`](@ref). Call it to see the gate's result in full.

`applyGate(gate, post)` evaluates a different gate on the same scores, to compare gates. It
leaves `post` unchanged; to build a posterior with another gate, call `buildPosterior` again.

# Returns
A named tuple with
- `scores`: `Vector{Float64}`, one score per CM parameter set, 0 where it fails the gate;
- `pass`: `BitVector`, `true` where the CM parameter set passes;

and, for [`IdentifiabilityMatchGate`](@ref),
- `mismatch`: `BitArray`, `[n_cm_param_sets × n_sm_params × 2]`. `mismatch[i, j, 1]` is `true`
  when CM parameter set `i` differs from the data on the lower side of SM parameter `j`, and
  `mismatch[i, j, 2]` on the upper side (the layout of [`openSides`](@ref), one slice per CM
  parameter set).

A gate type added by a user returns whatever its [`SmoreFit.gateScores`](@ref) method returns.

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example, with the default
[`NullGate`](@ref).

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> all(applyGate(post).pass)                    # its own gate passes everything
true

julia> g = applyGate(IdentifiabilityMatchGate(), post);   # what another gate would do

julia> findall(.!g.pass)
1-element Vector{Int64}:
 7

julia> g.mismatch[7, :, :]                          # CM parameter set 7: K differs on its upper side
2×2 BitMatrix:
 0  0
 0  1

julia> dropdims(count(g.mismatch; dims = 1); dims = 1)   # failures per SM parameter and side
2×2 Matrix{Int64}:
 0  0
 0  1
```
"""
applyGate(post::CMPosteriorResult) = applyGate(post.gate, post)

applyGate(gate::AbstractGate, post::CMPosteriorResult) =
    gateScores(gate, post.scores, post.uq_results, post.data_profiles)

"""
    SmoreFit.gateScores(gate::AbstractGate, scores, uq_results, data_profiles) -> NamedTuple

Evaluate `gate` on the bridge scores of all CM parameter sets. Not exported.
[`buildPosterior`](@ref) and [`applyGate`](@ref) call it, and it is the method to add for a
new gate type (see [`AbstractGate`](@ref)).

# Arguments
- `gate`: the gate.
- `scores`: one bridge score per CM parameter set.
- `uq_results`: the CM parameter sets' profile results, in the same order.
- `data_profiles`: the profile result of the data.

# Returns
A named tuple with at least
- `scores`: `Vector{Float64}`, the scores with 0 where a CM parameter set fails;
- `pass`: a `BitVector`, `true` where it passes.

The built-in methods throw a `DimensionMismatch` if `scores` and `uq_results` differ in
length. The method for [`IdentifiabilityMatchGate`](@ref) also returns `mismatch` (see
[`applyGate`](@ref)).

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> g = SmoreFit.gateScores(IdentifiabilityMatchGate(), post.scores, post.uq_results, post.data_profiles);

julia> keys(g)
(:scores, :pass, :mismatch)

julia> count(g.pass)
8
```
"""
function gateScores(
    ::NullGate,
    scores::AbstractVector{<:Real},
    uq_results::AbstractVector{<:ProfileLikelihoodResult},
    ::ProfileLikelihoodResult,
)
    _checkAligned(scores, uq_results)
    return (scores = Float64.(scores), pass = trues(length(scores)))
end

function gateScores(
    ::IdentifiabilityMatchGate,
    scores::AbstractVector{<:Real},
    uq_results::AbstractVector{<:ProfileLikelihoodResult},
    data_profiles::ProfileLikelihoodResult,
)
    _checkAligned(scores, uq_results)
    open_data = openSides(data_profiles)
    open_grid = falses(length(uq_results), size(open_data)...)
    for (i, uq) in enumerate(uq_results)
        sides = openSides(uq)
        size(sides) == size(open_data) || throw(DimensionMismatch(
            "uq_results[$i] has $(size(sides, 1)) SM parameters, the data profile has $(size(open_data, 1))"
        ))
        open_grid[i, :, :] = sides
    end
    return _matchShapes(scores, open_grid, open_data)
end

# The identifiability-match rule on open/bounded flags: `open_data` is the data's `openSides`
# matrix [n_sm_params × 2]; `open_grid` is [n_cm_param_sets × n_sm_params × 2], one such matrix
# per CM param_set.
function _matchShapes(
    scores::AbstractVector{<:Real},
    open_grid::AbstractArray{Bool,3},
    open_data::AbstractMatrix{Bool},
)
    size(open_grid) == (length(scores), size(open_data)...) || throw(DimensionMismatch(
        "open_grid is $(join(size(open_grid), " × ")); expected $(join((length(scores), size(open_data)...), " × "))"
    ))
    mismatch = BitArray(open_grid .!= reshape(open_data, 1, size(open_data)...))
    pass     = BitVector(.!vec(any(mismatch; dims = (2, 3))))
    gated    = Float64[pass[i] ? scores[i] : 0.0 for i in eachindex(pass)]
    return (scores = gated, pass = pass, mismatch = mismatch)
end

_checkAligned(scores, uq_results) = length(uq_results) == length(scores) || throw(DimensionMismatch(
    "length(uq_results)=$(length(uq_results)) must equal length(scores)=$(length(scores))"
))

"""
    SmoreFit.gateInterior(gate::AbstractGate, score, lb, ub, post::CMPosteriorResult) -> Float64

Gate the `score` of one interior CM point, whose SM-parameter box `[lb, ub]` was interpolated
across the CM grid of `post`. Not exported. [`posteriorScore`](@ref) calls it with
`post.gate`; add a method for a new gate type to make interior queries work with it (see
[`AbstractGate`](@ref)).

- The method for [`NullGate`](@ref) returns `score`.
- The method for [`IdentifiabilityMatchGate`](@ref) treats a side of the interpolated box as
  open when its bound is at (or beyond) the edge of the profile range and as bounded when it
  is strictly inside, and returns `score` if every side has the data's shape, else `0.0`. The
  profile range is defined in the [`IdentifiabilityMatchGate`](@ref) docstring.
- For any other gate type the fallback method throws an `ArgumentError`.

# Examples
`post` is the posterior built in the [`buildPosterior`](@ref) example.

```jldoctest; setup = :(using SmoreFit; include(joinpath(pkgdir(SmoreFit), "docs", "doctest_setup.jl")))
julia> lb, ub = post.get_bounds([0.65, 0.15]);       # interpolated CI bounds of r and K

julia> SmoreFit.gateInterior(NullGate(), 0.3, lb, ub, post)
0.3

julia> SmoreFit.gateInterior(IdentifiabilityMatchGate(), 0.3, lb, ub, post)   # every side bounded, as the data's
0.3
```
"""
gateInterior(gate::AbstractGate, score, lb, ub, post) = throw(ArgumentError(
    "interior queries are not supported for gate $(typeof(gate)); add a method of SmoreFit.gateInterior"
))

gateInterior(::NullGate, score, lb, ub, post) = Float64(score)

function gateInterior(::IdentifiabilityMatchGate, score, lb, ub, post)
    lo, hi    = _profileRange(post.uq_results[1])
    open_data = openSides(post.data_profiles)
    for j in eachindex(lb)
        (lb[j] <= lo[j]) == open_data[j, 1] || return 0.0   # lower side: same shape as the data's?
        (ub[j] >= hi[j]) == open_data[j, 2] || return 0.0   # upper side
    end
    return Float64(score)
end

# The profile range of each SM parameter: the range its profile covers, known up front.
# - Normally it is the SM prior range.
# - SmoreBase cannot build a profile over an unbounded prior (for example a Normal), so
#   `ProfileLikelihood(bounds = ParameterPrior(lower, upper))` gives the profile a finite range.
#   `bounds` can also be set to narrow a finite prior range. When it is set, it is the profile range.
# An open CI bound is stored at the edge of the profile range (`SmoreBase.ciBox`), so that edge is
# what tells an open side from a bounded one.
function _profileRange(uq::ProfileLikelihoodResult)
    range = uq.method.bounds === nothing ? uq.fit_result.prior : uq.method.bounds
    return SmoreBase._lowerBounds(range), SmoreBase._upperBounds(range)
end

"""
    elbowThreshold(scores::AbstractVector{<:Real}) -> (tau, rank, n_positive, note)

Return the elbow threshold of a set of scores; a CM parameter set is accepted when its score is
greater than `tau`.

Sort the positive scores from highest to lowest, `s[1] ≥ … ≥ s[n]`, and scale rank and score to
`[0, 1]` (`x = (rank − 1)/(n − 1)`, `y = (s − s[n])/(s[1] − s[n])`). Join the first and last
points with a straight line; the elbow is the point farthest below that line, and the elbow
threshold is its score. The elbow point itself is therefore rejected, and because the threshold
is a score value, CM parameter sets with tied scores are accepted or rejected together.

If fewer than three scores are positive, or no point lies below the line (including when all
positive scores are equal), the threshold is 0, which accepts every positive score.

`buildPosterior(...; min_score = :elbow)` applies this to the scores that pass the gate,
`post.scores[post.gate_pass]`, and stores `tau` as `post.min_score`.

# Returns
A named tuple:
- `tau`: the elbow threshold;
- `rank`: the elbow's rank among the sorted positive scores (0 when the threshold was set to 0);
- `n_positive`: the number of positive scores;
- `note`: why the threshold was set to 0 (`""` otherwise).

# Examples
```jldoctest
julia> using SmoreFit

julia> elbowThreshold([0.9, 0.8, 0.75, 0.2, 0.1, 0.05])
(tau = 0.2, rank = 4, n_positive = 6, note = "")

julia> elbowThreshold([0.5, 0.2])
(tau = 0.0, rank = 0, n_positive = 2, note = "fewer than three positive scores")
```
"""
function elbowThreshold(scores::AbstractVector{<:Real})
    s = sort!(Float64[x for x in scores if x > 0]; rev = true)
    n = length(s)
    n < 3 && return (tau = 0.0, rank = 0, n_positive = n, note = "fewer than three positive scores")
    s[1] == s[n] && return (tau = 0.0, rank = 0, n_positive = n,
                            note = "no point below the line (all positive scores equal)")
    x = (0:n - 1) ./ (n - 1)
    y = (s .- s[n]) ./ (s[1] - s[n])
    below = (1 .- x) .- y                 # distance below the line, up to a constant factor
    maximum(below) > 0 || return (tau = 0.0, rank = 0, n_positive = n, note = "no point below the line")
    r = argmax(below)
    return (tau = s[r], rank = r, n_positive = n, note = "")
end
