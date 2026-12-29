# The variables of a model and what each depends on, read off the source that `@model`
# keeps. Drawn by ext/PracticalBayesStateDiagramsExt.jl.

_without_lines(x) = x
_without_lines(x::Expr) =
    Expr(x.head, map(_without_lines, filter(a -> !(a isa LineNumberNode), x.args))...)

_source_text(x) = replace(string(MacroTools.striplines(x)), r"\s+" => " ")

struct _GraphSite
    kind::Symbol           # :tilde, :derived (`z := ...`), :assign or :term
    name::Symbol
    label::String          # the left side as written
    text::String           # the right side
    expr::Any
    deps::Set{Symbol}      # every name on the right side, whatever it is
    fields::Dict{Symbol,Any}   # for `p = (; a, b = f(c))`: the expression of each field
end

# Names read by an expression. Loop variables and functions are in here too; the caller
# keeps the ones it knows.
_names!(out, x) = out
_names!(out, x::Symbol) = push!(out, x)
function _names!(out, x::Expr)
    if x.head == :. && length(x.args) == 2
        _names!(out, x.args[1])
        x.args[2] isa Expr && _names!(out, x.args[2])        # f.(a, b)
    elseif x.head == :kw
        _names!(out, x.args[2])
    elseif x.head == :macrocall
        foreach(a -> _names!(out, a), x.args[2:end])
    else
        foreach(a -> _names!(out, a), x.args)
    end
    out
end
_names(x) = _names!(Set{Symbol}(), x)

_base_name(x::Symbol) = x
_base_name(x::Expr) = x.head in (:ref, :., :(::)) ? _base_name(x.args[1]) : nothing
_base_name(x) = nothing

function _tuple_fields(x)
    out = Dict{Symbol,Any}()
    x isa Expr && x.head == :tuple || return out
    entries = Any[]
    for a in x.args
        a isa Expr && a.head == :parameters ? append!(entries, a.args) : push!(entries, a)
    end
    for a in entries
        if a isa Symbol
            out[a] = a
        elseif a isa Expr && a.head in (:kw, :(=)) && a.args[1] isa Symbol
            out[a.args[1]] = a.args[2]
        elseif a isa Expr && a.head == :. && a.args[2] isa QuoteNode
            out[a.args[2].value] = a
        end
    end
    out
end

function _graph_sites(body)
    sites = _GraphSite[]
    site(kind, lhs, rhs) = begin
        name = _base_name(lhs)
        name === nothing || push!(sites, _GraphSite(kind, name, _source_text(lhs), _source_text(rhs), rhs, _names(rhs), _tuple_fields(rhs)))
    end
    walk(x) = nothing
    function walk(x::Expr)
        if x.head == :call && length(x.args) == 3 && x.args[1] in (:~, :.~)
            site(:tilde, x.args[2], x.args[3])
        elseif x.head == :(:=)
            site(:derived, x.args[1], x.args[2])
        elseif x.head in (:(=), :.=) && !(x.args[1] isa Expr && x.args[1].head == :call)
            lhs, rhs = x.args
            if lhs isa Expr && lhs.head == :tuple
                foreach(l -> site(:assign, l, rhs), lhs.args)
            else
                site(:assign, lhs, rhs)
            end
        elseif length(x.args) == 2 && endswith(String(x.head), "=") && !(x.head in (:(==), :kw, :<=, :>=))
            site(:assign, x.args[1], Expr(:call, :+, x.args...))        # a += b
        elseif x.head == :macrocall && _macro_name(x.args[1]) === Symbol("@addlogprob!")
            args = [a for a in x.args[2:end] if !(a isa LineNumberNode || a isa Nothing) &&
                                                !(a isa Expr && a.head in (:(=), :kw, :parameters))]
            isempty(args) || push!(sites, _GraphSite(:term, Symbol("term ", length(sites) + 1), "log density",
                                                     _source_text(args[1]), args[1], _names(args[1]), Dict{Symbol,Any}()))
        elseif x.head == :for
            walk(x.args[2])                  # not the ranges, which look like assignments
        elseif !(x.head in (:->, :function, :let))
            foreach(walk, x.args)
        end
        nothing
    end
    walk(body)
    sites
end
_macro_name(x::Symbol) = x
_macro_name(x::GlobalRef) = x.name
_macro_name(x::Expr) = x.head == :. && x.args[2] isa QuoteNode ? x.args[2].value : nothing
_macro_name(x) = nothing

# The right side with any distribution passed in, as `d` or `priors.d`, written out.
_with_priors(x, args) = x
_with_priors(x::Symbol, args) = haskey(args, x) ? _show_prior(args[x], x) : x
function _with_priors(x::Expr, args)
    if x.head == :. && length(x.args) == 2 && x.args[2] isa QuoteNode
        a, f = x.args[1], x.args[2].value
        a isa Symbol && a in (:Distributions, :PracticalBayes, :Bijectors) && return f
        a isa Symbol && haskey(args, a) && hasproperty(args[a], f) && return _show_prior(getproperty(args[a], f), x)
        return x
    end
    x.head == :call && return Expr(:call, _with_priors_f(x.args[1], args), map(a -> _with_priors(a, args), x.args[2:end])...)
    Expr(x.head, map(a -> _with_priors(a, args), x.args)...)
end
_with_priors_f(f, args) = f isa Symbol ? f : _with_priors(f, args)
_show_prior(v, x) = x
# "Gamma{Float64}(α=2.0, θ=1.0)" as Gamma(2.0, 1.0)
_show_prior(d::Distributions.Distribution, x) = something(try
    e = Meta.parse(replace(sprint(show, d), r"\{[^{}()]*\}" => ""); raise=false)
    e isa Expr && e.head == :call ?
        _short(Expr(:call, map(a -> a isa Expr && a.head in (:kw, :(=)) ? a.args[2] : a, e.args)...)) : nothing
catch
    nothing
end, x)
_short(x) = x
_short(x::AbstractFloat) = round(x; sigdigits=4)
_short(x::Expr) = Expr(x.head, map(_short, x.args)...)

_is_missing(v) = v === missing || (v isa AbstractArray && !isempty(v) && all(ismissing, v))

# Worth a node: data of some size. Not counts, options or functions.
_is_data(v) = !(v isa Union{Number,AbstractString,Symbol,Nothing,Type,TypeWrap,Function}) && isempty(methods(v))

"""
    model_graph(model; data=true) -> (; name, nodes, edges)

The variables of `model` and what each depends on, from its source. `nodes` are
`(; id, label, detail, kind)`, with `kind` one of `:parameter`, `:observed`, `:derived`
(`z := ...`), `:term` (an [`@addlogprob!`](@ref)) and `:data`; `edges` are `from => to` pairs.

An ordinary assignment gets no node: what it depends on is passed on to what uses it.
Elements of an indexed family (`x[i] ~ ...`) share a node, and an edge that would close a
loop, as when two families read each other's past, is left out. `data=false` leaves out the
arguments that are not observed.
"""
function model_graph(m::Model; data::Bool=true)
    source = _model_info(m.f).source
    source === nothing && throw(ArgumentError("model_graph: this model was not made by `@model`"))
    sites = _graph_sites(source.body)
    shown = Set(s.name for s in sites if s.kind !== :assign)
    given = Dict{Symbol,Set{Symbol}}()                    # what each plain assignment reads
    for s in sites
        s.kind === :assign && !(s.name in shown) && union!(get!(given, s.name, Set{Symbol}()), s.deps)
    end
    # Names that are nodes, looking through assignments.
    function resolve!(out, name, seen)
        name in seen && return out
        push!(seen, name)
        if name in shown || (haskey(m.args, name) && !haskey(given, name))
            push!(out, name)
        elseif haskey(given, name)
            foreach(n -> resolve!(out, n, seen), given[name])
        end
        out
    end

    nodes = NamedTuple{(:id, :label, :detail, :kind),Tuple{Symbol,String,String,Symbol}}[]
    found = Pair{Symbol,Symbol}[]
    for name in unique(s.name for s in sites if s.kind !== :assign)
        mine = [s for s in sites if s.name == name && s.kind !== :assign]
        kind = mine[1].kind === :term ? :term : mine[1].kind === :derived ? :derived :
               haskey(m.conditioned, name) || (haskey(m.args, name) && !_is_missing(m.args[name])) ? :observed :
               :parameter
        push!(nodes, (; id=name, label=mine[1].label, detail=join(unique(_source_text(_with_priors(s.expr, m.args)) for s in mine), "; "), kind))
        # a prior written out no longer needs the argument it came in
        for s in mine, dep in sort!(collect(intersect(s.deps, _names(_with_priors(s.expr, m.args)))))
            append!(found, d => name for d in sort!(collect(resolve!(Set{Symbol}(), dep, Set{Symbol}()))) if d != name)
        end
    end
    unique!(found)
    ids = Set(n.id for n in nodes)
    for (k, v) in pairs(m.args)
        k in ids && continue
        if data && _is_data(v) && any(e -> first(e) == k, found)
            push!(nodes, (; id=k, label=String(k), detail="", kind=:data)); push!(ids, k)
        end
    end
    edges = Pair{Symbol,Symbol}[]
    for e in found
        first(e) in ids && !_leads_to(edges, last(e), first(e)) && push!(edges, e)
    end
    (; name=String(source.name), nodes, edges)
end

function _leads_to(edges, a, b)
    a == b && return true
    any(e -> first(e) == a && _leads_to(edges, last(e), b), edges)
end

"""
    graph_component(arg)

For packages whose data describe a model of their own: return `arg` to have
`visualize_model(model)` call `visualize_model(model, arg)` when `arg` is one of the model's
arguments. `nothing` by default.
"""
graph_component(arg) = nothing
