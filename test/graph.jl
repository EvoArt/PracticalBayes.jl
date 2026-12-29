# The variables of a model and what they depend on, from its source.

using Distributions: Normal, Exponential, Gamma
using PracticalBayes: model_graph
using StateDiagramsSVG: visualize_model, svg

@model function _g_radon(x, y, g, n)
    μ ~ Normal(0, 10)
    τ ~ Exponential(1)
    α = Vector{paramtype(__mode__)}(undef, n)
    for j in 1:n
        α[j] ~ Normal(μ, τ)
    end
    β ~ Normal(0, 5)
    σ ~ Exponential(1)
    η = α[g] .+ β .* x
    y .~ Normal.(η, σ)
    R := β / σ
    @addlogprob! -abs(R) depends=(:β, :σ)
end
@model function _g_walk(y)
    a ~ Normal(0, 1)
    x = Vector{paramtype(__mode__)}(undef, length(y))
    x[1] ~ Normal(0, 1)
    for t in 2:length(y)
        x[t] ~ Normal(a * x[t-1], 1)
    end
    for t in eachindex(y)
        y[t] ~ Normal(x[t], 1)
    end
end

@model function _g_priors(p, y)
    a ~ p.a
    y ~ Normal(a, 1)
end

@testset "model graph" begin
    x, y, g = randn(10), randn(10), rand(1:3, 10)
    m = _g_radon(x, y, g, 3)
    gr = model_graph(m)
    kind = Dict(n.id => n.kind for n in gr.nodes)
    @test gr.name == "_g_radon"
    @test kind[:α] == :parameter && kind[:y] == :observed && kind[:R] == :derived && kind[:x] == :data
    @test !haskey(kind, :η) && !haskey(kind, :n)              # passed through; a count
    parents(to) = Set(first(e) for e in gr.edges if last(e) == to)
    @test parents(:α) == Set([:μ, :τ])
    @test parents(:y) == Set([:α, :β, :σ, :x, :g])
    @test parents(:R) == Set([:β, :σ])
    term = only(n for n in gr.nodes if n.kind == :term)
    @test term.detail == "-(abs(R))" && parents(term.id) == Set([:R])
    @test only(n for n in gr.nodes if n.id == :α).detail == "Normal(μ, τ)"
    @test !any(n -> n.kind == :data, model_graph(m; data=false).nodes)

    # an argument left missing is a parameter, and conditioning makes data
    @test only(n for n in model_graph(_g_radon(x, fill(missing, 10), g, 3)).nodes if n.id == :y).kind == :parameter
    @test only(n for n in model_graph(m | (; σ=1.0)).nodes if n.id == :σ).kind == :observed

    # a distribution passed in is written out
    args = (; p=(; a=Normal(0, 2)), q=Gamma(2, 1), n=3, e=Exponential(1 / 3))
    text(x) = PracticalBayes._source_text(PracticalBayes._with_priors(x, args))
    @test text(:(p.a)) == "Normal(0.0, 2.0)" && text(:q) == "Gamma(2.0, 1.0)"
    @test text(:(PracticalBayes.filldist(p.a, n))) == "filldist(Normal(0.0, 2.0), n)"
    @test text(:(p.b + n)) == "p.b + n" && text(:e) == "Exponential(0.3333)"
    joined(p) = Set(model_graph(_g_priors(p, 1.0)).edges)
    @test joined((; a=Normal(0, 2))) == Set([:a => :y])
    @test joined((; a=[Normal(0, 2)])) == Set([:p => :a, :a => :y])

    walk = model_graph(_g_walk(y))
    @test count(n -> n.id == :x, walk.nodes) == 1
    @test Set(walk.edges) == Set([:a => :x, :x => :y])         # not x to itself
end

@testset "drawing a model" begin
    d = visualize_model(_g_radon(randn(4), randn(4), [1, 1, 2, 2], 2))
    @test occursin("Normal(μ, τ)", svg(d)) && d.title == "_g_radon"
    @test_throws ArgumentError visualize_model(_g_walk(randn(3)); nonsense=1)
end
