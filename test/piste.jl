# ADTypes' `AutoPiste` as a PracticalBayes backend, in both modes. Piste tests its
# own derivative rules; here each gradient is compared with ForwardDiff through
# `LogDensityFunction`, `Gibbs` and `sample`.

using Distributions: Normal, Exponential, MvNormal, Gamma, Beta, Poisson
using LinearAlgebra: I
using ADTypes: ADTypes, AutoForwardDiff, AutoPiste
using Random: Xoshiro
using Statistics: mean
import LogDensityProblems
import Piste

const PISTE_REVERSE = AutoPiste(; mode=ADTypes.ReverseMode())
const PISTE_BACKENDS = (PISTE_REVERSE, AutoPiste(), AutoPiste(; chunksize=3))

# Constrained parameters of several kinds, an indexed family, and powers of and by
# a parameter, so it is not a GLM and the closed form never steps in.
@model function _piste_model(y, t)
    a ~ Normal(0, 1)
    s ~ Exponential(1)
    p ~ Beta(2, 3)
    g ~ Gamma(2, 1)
    z ~ filldist(Normal(0, 1), 3)
    for i in eachindex(y)
        y[i] ~ Normal(a + z[mod1(i, 3)] * p^t[i] + t[i]^g, s)
    end
end

function _piste_setup()
    rng = Xoshiro(3)
    t = rand(rng, 30)
    m = _piste_model(randn(rng, 30) .+ t, t)
    layout, θ0, store0 = build_layout(m; rng=Xoshiro(4))
    return m, layout, θ0, store0
end

@testset "piste.jl: AutoPiste agrees with ForwardDiff" begin
    m, layout, θ0, store0 = _piste_setup()
    ref = LogDensityFunction(m, layout, store0, AutoForwardDiff(); θ0=θ0)
    for ad in PISTE_BACKENDS
        f = LogDensityFunction(m, layout, store0, ad; θ0=θ0)
        @test f.adtype === ad
        @test LogDensityProblems.capabilities(typeof(f)) isa LogDensityProblems.LogDensityOrder{1}
        # several points from one object: the workspace is reused between calls
        for k in 1:4
            θ = θ0 .+ 0.3 .* randn(Xoshiro(k), length(θ0))
            v, g = LogDensityProblems.logdensity_and_gradient(f, θ)
            vref, gref = LogDensityProblems.logdensity_and_gradient(ref, θ)
            @test v ≈ vref rtol=1e-12
            @test g ≈ gref rtol=1e-10
        end
        # a later call must not overwrite a gradient already handed out
        _, g1 = LogDensityProblems.logdensity_and_gradient(f, θ0)
        kept = copy(g1)
        LogDensityProblems.logdensity_and_gradient(f, θ0 .+ 1)
        @test g1 == kept
        @test @inferred(LogDensityProblems.logdensity_and_gradient(f, θ0)) isa Tuple{Float64,Vector{Float64}}
    end
end

@testset "piste.jl: Float32 stays Float32" begin
    # Reverse mode takes any model. Forward mode needs one that stays in Float32
    # throughout, as `_fd_test_model` does: Piste has no sum of a Float32 and a
    # Float64 dual.
    X = randn(Xoshiro(1), Float32, 40, 3)
    glm = _fd_test_model(X, vec(sum(X; dims=2)))
    m, _, _, _ = _piste_setup()
    for (model, ads) in ((m, (PISTE_REVERSE,)), (glm, PISTE_BACKENDS)), ad in ads
        layout, θ0, store0 = build_layout(model; rng=Xoshiro(4))
        grad(ad, θ) = LogDensityProblems.logdensity_and_gradient(
            LogDensityFunction(model, layout, store0, ad; θ0=θ, closed_form=false), θ)
        _, gref = grad(AutoForwardDiff(), θ0)
        v, g = grad(ad, Float32.(θ0))
        @test v isa Float32
        @test g isa Vector{Float32}
        @test g ≈ gref rtol=1e-3
    end
end

@model function _piste_throws(y)
    a ~ Normal(0, 1)
    a > 5 && error("outside the model's range")
    y ~ Normal(a, 1)
end

@testset "piste.jl: errors in the model" begin
    m = _piste_throws(0.3)
    layout, θ0, store0 = build_layout(m)
    for ad in PISTE_BACKENDS
        @test_throws ErrorException LogDensityProblems.logdensity_and_gradient(
            LogDensityFunction(m, layout, store0, ad; θ0=θ0), [6.0])
        f = LogDensityFunction(m, layout, store0, ad; θ0=θ0, reject_errors=true)
        @test LogDensityProblems.logdensity_and_gradient(f, [6.0]) == (-Inf, [0.0])
        # and the same object still works afterwards
        @test LogDensityProblems.logdensity_and_gradient(f, [1.0])[2] ≈ [-1.7]
    end
end

@testset "piste.jl: the closed form still replaces it for a GLM" begin
    X = randn(Xoshiro(1), 40, 3)
    m = _fd_test_model(X, vec(sum(X; dims=2)))
    layout, θ0, store0 = build_layout(m)
    @test LogDensityFunction(m, layout, store0, PISTE_REVERSE; θ0=θ0).adtype isa GradMode
    f = LogDensityFunction(m, layout, store0, PISTE_REVERSE; θ0=θ0, closed_form=false)
    ref = LogDensityFunction(m, layout, store0, AutoForwardDiff(); θ0=θ0, closed_form=false)
    @test f.adtype === PISTE_REVERSE
    @test LogDensityProblems.logdensity_and_gradient(f, θ0)[2] ≈
          LogDensityProblems.logdensity_and_gradient(ref, θ0)[2]
end

@testset "piste.jl: same chain as ForwardDiff, alone and in Gibbs" begin
    m, _, _, _ = _piste_setup()
    draws(spl, ad; kw...) = sample(Xoshiro(8), m, spl, 60; adtype=ad, n_adapts=30,
        discard_initial=30, progress=false, init=(; a=0.1, s=1.0, p=0.4, g=1.2, z=zeros(3)), kw...)
    for spl in (HMC(0.02, 5), Gibbs((:a, :z) => HMC(0.02, 5), (:s, :p, :g) => HMC(0.02, 5)))
        ref = draws(spl, AutoForwardDiff())
        for ad in (PISTE_REVERSE, AutoPiste())
            chn = draws(spl, ad)
            for n in (:a, :s, :p, :g)
                @test vec(chn[n]) ≈ vec(ref[n]) rtol=1e-6
            end
        end
    end
    # each chain makes its own workspace
    chains = sample(Xoshiro(8), m, HMC(0.02, 5), MCMCThreads(), 40, 3;
                    adtype=PISTE_REVERSE, n_adapts=0, progress=false)
    @test size(chains[:a]) == (40, 3)
    @test all(isfinite, chains[:a])
end
