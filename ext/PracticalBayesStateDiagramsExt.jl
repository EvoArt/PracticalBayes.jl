module PracticalBayesStateDiagramsExt

using PracticalBayes: PracticalBayes, Model, model_graph, graph_component
import StateDiagramsSVG: StateDiagramsSVG, visualize_model, graph_diagram

"""
    visualize_model(model::Model; data=true, parts=true, title=<its name>, per_row=6) -> Diagram

Draw the variables of `model` and what each depends on: parameters (white), observed data
(shaded), other data (square), and [`@addlogprob!`](@ref) terms. The model is not run. See
[`model_graph`](@ref) for what is left out.

- `data=false` leaves out arguments that are not observed.
- `parts=false` draws the variables even when an argument, such as the data of an
  epidemic model, has a drawing of its own.
"""
function visualize_model(m::Model; parts::Bool=true, data::Bool=true, title=nothing, per_row=6, kwargs...)
    if parts
        for a in values(m.args)
            c = graph_component(a)
            c === nothing || return visualize_model(m, c; (title === nothing ? (;) : (; title))..., kwargs...)
        end
    end
    isempty(kwargs) || throw(ArgumentError("visualize_model: unknown keyword(s) " * join(keys(kwargs), ", ")))
    g = model_graph(m; data)
    nodes = [(; n.id, n.label, n.kind, detail=clip(n.detail, 38)) for n in g.nodes]
    graph_diagram(nodes, g.edges; title=something(title, g.name), per_row)
end

clip(s, n) = length(s) <= n ? s : first(s, n - 1) * "…"

end
