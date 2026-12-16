using Test
using PracticalBayes

@testset "PracticalBayes.jl" begin
    include("compiler.jl")
    include("layout.jl")
    include("logdensity.jl")
    include("distributions.jl")
    include("ad_backends.jl")
    include("forwarddiff.jl")
    include("piste.jl")
    include("optimize.jl")
    include("gibbs.jl")
    include("check_depends.jl")
    include("dot_loglik_kernels.jl")
    include("gradmode_recognize.jl")
    include("gradmode_wiring.jl")
    include("sample.jl")
    include("samplers.jl")
    include("particle_gibbs.jl")
    include("turing_compat.jl")
    include("jittered_nsteps.jl")
    include("warm_start.jl")
    include("predict.jl")
    include("indexed_observe.jl")
    include("turing_comparison.jl")
    include("gpu/cuda.jl")
    include("gpu/cuda_backends.jl")
end
