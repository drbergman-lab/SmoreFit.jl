"""
    buildPosterior(sm, data, uq_results, cm_sample; loss = GaussianNLL(), kwargs...) -> CMPosteriorResult
    buildPosterior(sm, data, uq_results, cm_params::AbstractMatrix; loss = GaussianNLL(), kwargs...)
    buildPosterior(problem::SMFitProblem, uq_results, cm_sample; kwargs...)
    buildPosterior(problem::SMFitProblem, uq_results, cm_params::AbstractMatrix; kwargs...)

Build the posterior on complex model (CM) parameters: score every CM parameter set by how well
the confidence region of its surrogate model (SM) parameters agrees with the data's, and
accept the ones that pass the gate and score above `min_score`.

Two sets of SM-parameter profiles are compared.

1. **CM side, passed in.** `uq_results[i]` is the profile-likelihood result of the SM fitted
   to the CM output at CM parameter set `i` (from SmoreBase.jl's `quantifyUncertainty`). These
   are used as they are.
2. **Data side, computed here.** The SM is fitted to `data` and profiled, with
   `profile_options`.

Each CM parameter set then gets a score in `[0, 1]` from the `bridge`, a pass or fail from the
`gate`, and is accepted if it passes and its score is greater than `min_score`.

# Arguments
- `sm::AbstractSurrogateModel`: the SM that `uq_results` was computed with.
- `data::AbstractCMData`: the data, in the same kind of container as CM output (for example a
  `CMData`), holding exactly one CM parameter set: `n_cm_param_sets(data) == 1`.
- `problem::SMFitProblem`: in place of `sm` and `data`, a problem that bundles the SM, the
  data, the SM prior and the loss. The `(sm, data, ...)` methods build
  `SMFitProblem(sm, data, uq_results[1].fit_result.prior; loss = loss)` and call this form.
- `uq_results::Vector{<:ProfileLikelihoodResult}`: one result per CM parameter set.
- `cm_sample::AbstractCMSample`: the CM parameter sets; row `i` of `cm_sample.params` belongs
  to `uq_results[i]`. A matrix `cm_params`, `[n_cm_param_sets × n_cm_params]`, is wrapped
  with SmoreBase.jl's `CMSample(cm_params; names = cm_names)`, which gives a `GridCMSample` when
  the rows form a regular grid and a `ScatteredCMSample` otherwise.

# Keyword arguments
- `cm_names`: the CM parameter names, a `Vector{String}` with one entry per CM parameter.
  Default: `cm_sample.names`. For the matrix methods the default is `nothing`, which gives
  `"cm_1"`, `"cm_2"`, ... .
- `bridge::Symbol = :box_overlap`: how the two confidence regions are compared.
  - `:box_overlap`: overlap of the two boxes, scored as `box_score` says. A box is the
    product of the SM parameters' confidence intervals (CIs), with an open side replaced by
    the edge of the profile range (see [`IdentifiabilityMatchGate`](@ref)).
  - `:data_trace_in_box`: the fraction of the data's trace points that lie inside the CM
    parameter set's box. A trace is the set of points, pooled over the SM parameters'
    profiles, whose profile log-likelihood is at or above the CI threshold; each point is a
    full SM-parameter vector.
  - `:symmetric_trace`: the larger of that fraction and the fraction of the CM parameter
    set's trace points that lie inside the data's box.
- `box_score::Symbol = :jaccard`: the score of `:box_overlap`; the trace bridges ignore it.
  - `:jaccard`: overlap volume ÷ volume of the union of the two boxes. Symmetric in the two
    boxes, and 1 only for identical boxes, so a CM box much wider than the data box (for
    example one with an open CI side) scores low even when it contains the data box.
  - `:data_normalized`: overlap volume ÷ data-box volume. A CM box that contains the data
    box scores 1 however wide it is.
- `profile_options::ProfileLikelihood = ProfileLikelihood()`: the settings of the data-side
  profile. The settings of `uq_results` are not copied: to compare regions built the same
  way, pass the `confidence_level` and `bounds` that `uq_results` was computed with.
- `p0 = nothing`: starting values for the data fit, a vector of `n_sm_params` values or a
  `1 × n_sm_params` matrix. Default: the mean, over the CM parameter sets, of their best-fit
  SM parameters.
- `loss::AbstractLoss = GaussianNLL()`: the loss of the data fit. Accepted by the
  `(sm, data, ...)` methods only; the `problem` methods use `problem.loss`.
- `gate::AbstractGate = NullGate()`: the posterior's gate. A CM parameter set that fails it
  counts as score 0 and is never accepted. [`IdentifiabilityMatchGate`](@ref) fails every CM
  parameter set whose CI shape (bounded or open, per SM parameter and side) differs from the
  data's.
- `min_score::Union{Real,Symbol} = 0.0`: a CM parameter set is accepted if it passes the gate
  and its score is greater than this. `:elbow` sets it to the [`elbowThreshold`](@ref) of
  the scores that pass the gate. The value used is stored as `post.min_score` and is the
  default threshold of [`inPosterior`](@ref).
- `interp::AbstractCIInterpolator = LinearCIInterp()`: how the CI bounds are interpolated
  between CM parameter sets for interior queries ([`posteriorScore`](@ref),
  [`inPosterior`](@ref)). Used when `cm_sample` is a `GridCMSample`, for which
  `LinearCIInterp()` is the one method SmoreBase.jl implements (any other value throws); for
  any other layout no interpolant is built and `interp` is only stored.

# Returns
A [`CMPosteriorResult`](@ref). Read it with [`posteriorSamples`](@ref) (the accepted CM
parameter sets), [`posteriorWeights`](@ref) (normalized scores), [`acceptedGrid`](@ref) and
[`scoreGrid`](@ref) (both on the CM grid), or its fields (`post.scores`, `post.gate_pass`,
`post.accepted`, `post.min_score`).

# Throws
- `ArgumentError` if `data` holds more than one CM parameter set, if `uq_results` and
  `cm_sample` differ in length, if `cm_names` has the wrong length, or for an unknown
  `bridge`, `box_score` or `min_score` symbol.
- `ErrorException` (from SmoreBase.jl) if `cm_sample` is a `GridCMSample` and `interp` is
  not `LinearCIInterp()`.
- `DimensionMismatch` if the gate's `SmoreFit.gateScores` method returns a `pass` without one
  entry per CM parameter set.

# Examples
Logistic growth as the SM, with SM parameters `r` and `K`. A function stands in for the CM: it
has two CM parameters, a division rate and a death rate, and returns the mean population over
time. The data are the output at division rate 0.6 and death rate 0.1.

```jldoctest
julia> using SmoreBase, SmoreFit

julia> logistic(t, p, _) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1);

julia> sm = CustomSurrogateModel(fn = logistic);

julia> sm_prior = ParameterPrior([0.01, 0.5], [2.0, 12.0]; names = ["r", "K"]);

julia> t = collect(0.0:4.0:20.0);

julia> cmOutput(division, death) = vec(logistic(t, [division - death, 8 * (1 - death / division)], nothing));

julia> cm_sample = GridCMSample([0.5, 0.6, 0.7], [0.0, 0.1, 0.2]; names = ["division", "death"]);

julia> μ = reduce(hcat, [cmOutput(d, δ) for (d, δ) in eachrow(cm_sample.params)]);

julia> cm_data = CMData(μ = μ, σ = fill(0.3, size(μ)), times = t, cm_param_sets = 9);

julia> uq_results = quantifyUncertainty(ProfileLikelihood(), SMFitProblem(sm, cm_data, sm_prior));

julia> data = CMData(μ = cmOutput(0.6, 0.1), σ = fill(0.5, length(t)), times = t);

julia> post = buildPosterior(sm, data, uq_results, cm_sample);

julia> posteriorSamples(post)      # the accepted CM parameter sets: division, death
3×2 Matrix{Float64}:
 0.5  0.0
 0.6  0.1
 0.7  0.2

julia> gated = buildPosterior(sm, data, uq_results, cm_sample;
                              gate = IdentifiabilityMatchGate(), min_score = :elbow);

julia> count(gated.gate_pass)      # CM parameter sets that pass the gate, out of 9
8
```

# Extended help

## Developer notes

For anyone adding a gate type: of the named tuple a gate's `SmoreFit.gateScores` method
returns, `buildPosterior` reads only `pass`, and throws a `DimensionMismatch` if it does not
have one entry per CM parameter set. `post.scores` is always the bridge's score.
"""
function buildPosterior(
    problem::SMFitProblem,
    uq_results::Vector{<:ProfileLikelihoodResult},
    cm_sample::AbstractCMSample;
    cm_names::Vector{String} = cm_sample.names,
    bridge::Symbol = :box_overlap,
    box_score::Symbol = :jaccard,
    profile_options::ProfileLikelihood = ProfileLikelihood(),
    p0 = nothing,
    gate::AbstractGate = NullGate(),
    min_score::Union{Real,Symbol} = 0.0,
    interp::AbstractCIInterpolator = LinearCIInterp(),
)
    n_cm_param_sets(problem.data) == 1 || throw(ArgumentError(
        "`problem.data` must have a single param set (n_cm_param_sets == 1), got $(n_cm_param_sets(problem.data))"
    ))
    n_ps = size(cm_sample.params, 1)
    length(uq_results) == n_ps || throw(ArgumentError(
        "length(uq_results)=$(length(uq_results)) must equal the number of cm_param_sets $n_ps"
    ))
    n_cm = size(cm_sample.params, 2)
    length(cm_names) == n_cm || throw(ArgumentError(
        "length(cm_names)=$(length(cm_names)) must equal the number of CM parameters $n_cm"
    ))
    bridge in (:box_overlap, :data_trace_in_box, :symmetric_trace) || throw(ArgumentError(
        "unknown bridge :$bridge; expected :box_overlap, :data_trace_in_box, or :symmetric_trace"
    ))
    _validateBoxScore(box_score)
    min_score isa Symbol && min_score !== :elbow && throw(ArgumentError(
        "unknown min_score :$min_score; expected a number or :elbow"
    ))

    p0_eff   = p0 === nothing ? _meanCmParamSetMLE(uq_results) : p0
    data_plr = _profileAgainstData(problem, p0_eff, profile_options)

    scores   = Float64[_consistency(uq, data_plr, bridge, box_score) for uq in uq_results]
    gate_pass = BitVector(gateScores(gate, scores, uq_results, data_plr).pass)
    length(gate_pass) == n_ps || throw(DimensionMismatch(
        "gateScores for $(typeof(gate)) returned $(length(gate_pass)) pass flags for $n_ps cm_param_sets"
    ))
    threshold = min_score === :elbow ? elbowThreshold(scores[gate_pass]).tau : Float64(min_score)
    accepted  = gate_pass .& (scores .> threshold)

    # Per-cm_param_set SM-parameter CI tables, used both to build the grid bounds interpolant for
    # interior queries and stored for later inspection / re-analysis. Uses the same prior-edge
    # fallback for `nothing` CI bounds as the `:box_overlap` bridge does internally.
    n_sm      = length(uq_results[1].profiles)
    lb_table  = Matrix{Float64}(undef, n_ps, n_sm)
    ub_table  = Matrix{Float64}(undef, n_ps, n_sm)
    for (i, uq) in enumerate(uq_results)
        lo, hi = _profileBox(uq)
        lb_table[i, :] = lo
        ub_table[i, :] = hi
    end

    # Interior queries only make sense on a grid layout (and the v1 supported bridges); for
    # other layouts we skip building the interpolator, and the interior API errors clearly.
    get_bounds = if cm_sample isa GridCMSample
        SmoreBase._buildBoundsInterpolant(cm_sample, lb_table, ub_table, interp)
    else
        nothing
    end

    return CMPosteriorResult(
        cm_sample, cm_names, accepted, scores, bridge,
        threshold, problem, data_plr,
        Vector{ProfileLikelihoodResult}(uq_results), lb_table, ub_table, interp, get_bounds,
        box_score, gate, gate_pass,
    )
end

# problem + raw cm_params matrix
function buildPosterior(
    problem::SMFitProblem,
    uq_results::Vector{<:ProfileLikelihoodResult},
    cm_params::AbstractMatrix;
    cm_names::Union{Nothing,Vector{String}} = nothing,
    kwargs...,
)
    return buildPosterior(problem, uq_results, CMSample(cm_params; names = cm_names); kwargs...)
end

# sm + data convenience: build the SMFitProblem (using uq_results' SM prior) and delegate.
function buildPosterior(
    sm::AbstractSurrogateModel,
    data::AbstractCMData,
    uq_results::Vector{<:ProfileLikelihoodResult},
    cm_sample::AbstractCMSample;
    loss::AbstractLoss = GaussianNLL(),
    kwargs...,
)
    sm_prior = uq_results[1].fit_result.prior
    problem  = SMFitProblem(sm, data, sm_prior; loss = loss)
    return buildPosterior(problem, uq_results, cm_sample; kwargs...)
end

# sm + data + raw cm_params matrix
function buildPosterior(
    sm::AbstractSurrogateModel,
    data::AbstractCMData,
    uq_results::Vector{<:ProfileLikelihoodResult},
    cm_params::AbstractMatrix;
    cm_names::Union{Nothing,Vector{String}} = nothing,
    kwargs...,
)
    return buildPosterior(sm, data, uq_results, CMSample(cm_params; names = cm_names); kwargs...)
end
