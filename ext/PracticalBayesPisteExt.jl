module PracticalBayesPisteExt

# The gradients of `AutoPBForwardDiff` and of ADTypes' `AutoPiste`, activated by
# `import Piste`.
#
# WHY THIS IS AN EXTENSION RATHER THAN A HARD DEPENDENCY
# ------------------------------------------------------
# `AutoPBForwardDiff` exists to make models trimmable, and `juliac --trim`
# requires Julia 1.12+. A user on 1.10 (still the LTS, and a version this
# package supports) can never trim anything, so they should not be made to
# install an AD engine they cannot use.
#
# The backend TYPE stays in the package proper (`src/forwarddiff.jl`), so
# `AutoPBForwardDiff` can always be named and `chunksize` always works; only the
# method that actually differentiates lives here.

using PracticalBayes
using PracticalBayes: LogDensityFunction, Model, Layout, AutoPBForwardDiff,
                      chunksize, _PBFDObjective, _reject_value
using ADTypes: AutoPiste, ForwardMode, ReverseMode
using Piste: value_and_gradient!, rev_value_and_gradient!, GradientWorkspace,
             ReverseWorkspace, pickchunk
import LogDensityProblems

# Same contract as every other backend in `logdensity.jl` — returns
# `(value, gradient)` with the same `reject_errors` semantics — so a sampler
# cannot tell which backend it is talking to.
function LogDensityProblems.logdensity_and_gradient(
    f::LogDensityFunction{M,L,S,<:AutoPBForwardDiff}, θ::AbstractVector
) where {M<:Model,L<:Layout,S<:NamedTuple}
    g = similar(θ)
    obj = _PBFDObjective(f.model, f.layout, f.store)
    # The chunk width is a TYPE parameter, recovered here as a `Val` so it stays
    # a compile-time constant all the way into Piste's inner loops. That is a
    # large part of why this trims: a runtime-valued chunk width is one of the
    # things that stops ForwardDiff from surviving the trimmer.
    chunk = Val(chunksize(f.adtype))
    if f.reject_errors
        try
            return value_and_gradient!(g, obj, θ, chunk)
        catch e
            e isa Union{InterruptException,OutOfMemoryError} && rethrow()
            # A zero gradient at `-Inf` is a safe "go nowhere" signal for any
            # sampler that checks the density before trusting the gradient.
            return _reject_value(θ), zeros(eltype(θ), length(θ))
        end
    end
    return value_and_gradient!(g, obj, θ, chunk)
end

# `AutoPiste`: reverse mode records one run of the model on a tape and sweeps it
# back once, whatever the number of parameters; forward mode is the same engine
# as above, with a reused buffer. The workspace is the `prep` slot of the
# LogDensityFunction, so a Gibbs block keeps one for the whole run.
PracticalBayes._piste_prep(::AutoPiste{ReverseMode}, θ0) = ReverseWorkspace(length(θ0))
PracticalBayes._piste_prep(::AutoPiste{ForwardMode,nothing}, θ0) =
    GradientWorkspace(θ0, pickchunk(length(θ0)))
PracticalBayes._piste_prep(::AutoPiste{ForwardMode,C}, θ0) where {C} = GradientWorkspace(θ0, Val(C))

_piste_gradient!(g, obj, θ, ws::ReverseWorkspace) = rev_value_and_gradient!(g, obj, θ, ws)
_piste_gradient!(g, obj, θ, ws::GradientWorkspace{N}) where {N} =
    value_and_gradient!(g, obj, θ, Val(N), ws)

function LogDensityProblems.logdensity_and_gradient(
    f::LogDensityFunction{M,L,S,<:AutoPiste}, θ::AbstractVector
) where {M<:Model,L<:Layout,S<:NamedTuple}
    g = similar(θ)
    obj = _PBFDObjective(f.model, f.layout, f.store)
    if f.reject_errors
        try
            return _piste_gradient!(g, obj, θ, f.prep)
        catch e
            e isa Union{InterruptException,OutOfMemoryError} && rethrow()
            return _reject_value(θ), zeros(eltype(θ), length(θ))
        end
    end
    return _piste_gradient!(g, obj, θ, f.prep)
end

end # module
