# Setup for the `jldoctest` blocks in SmoreFit's docstrings (src/) that start from an existing
# posterior. Each of those blocks names this file in its `setup = ...` and then uses the
# variables defined here.
#
# The code is the example in the `buildPosterior` docstring (src/posterior.jl), the Quick start
# in README.md and the first example in docs/src/index.md. Keep the four in step.

using SmoreBase, SmoreFit

# SM: logistic growth in closed form, SM parameters p = [r, K], initial value 0.01
logistic(t, p, _) = reshape(p[2] ./ (1 .+ (p[2] / 0.01 - 1) .* exp.(-p[1] .* t)), :, 1)
sm       = CustomSurrogateModel(fn = logistic)
sm_prior = ParameterPrior([0.01, 0.5], [2.0, 12.0]; names = ["r", "K"])
t        = collect(0.0:4.0:20.0)

# Stand-in for a CM with two parameters, a division rate and a death rate
cmOutput(division, death) = vec(logistic(t, [division - death, 8 * (1 - death / division)], nothing))

# CM output on a 3 × 3 grid of CM parameter sets, and the SM profiled against each of them
cm_sample  = GridCMSample([0.5, 0.6, 0.7], [0.0, 0.1, 0.2]; names = ["division", "death"])
μ          = reduce(hcat, [cmOutput(d, δ) for (d, δ) in eachrow(cm_sample.params)])
cm_data    = CMData(μ = μ, σ = fill(0.3, size(μ)), times = t, cm_param_sets = 9)
uq_results = quantifyUncertainty(ProfileLikelihood(), SMFitProblem(sm, cm_data, sm_prior))

# The data: same container, one CM parameter set
data = CMData(μ = cmOutput(0.6, 0.1), σ = fill(0.5, length(t)), times = t)

post = buildPosterior(sm, data, uq_results, cm_sample)
