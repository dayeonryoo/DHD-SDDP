"""
    ConditionalQuadrature(; node, child_probabilities, noise_terms)

Rule that gives, at stage `t` and Markov state `θ`, the node `node(t, θ)`
whose joint subproblem is used, with the probabilities
`child_probabilities(t, θ)` of its children and its noise terms
`noise_terms(t, θ)`, which keep the probabilities of the trained ones.

Train with `refine_at_similar_nodes = true` so the nodes of a stage share their
cuts; otherwise `node` also chooses whose cuts are used.
"""
struct ConditionalQuadrature{N,P,W}
    node::N
    child_probabilities::P
    noise_terms::W
end

function ConditionalQuadrature(; node, child_probabilities, noise_terms)
    return ConditionalQuadrature(node, child_probabilities, noise_terms)
end

"Recourse copy of a node in the joint subproblem of its child."
struct RealizedCopy
    variables::Dict{JuMP.VariableRef,JuMP.VariableRef}
    rows::Vector{JuMP.ConstraintRef}
    # The incoming states of the child that were fixed, and their values.
    fixed::Dict{JuMP.VariableRef,Float64}
end

function RealizedCopy()
    return RealizedCopy(
        Dict{JuMP.VariableRef,JuMP.VariableRef}(),
        JuMP.ConstraintRef[],
        Dict{JuMP.VariableRef,Float64}(),
    )
end

"Add to `c` the recourse of `node`, with `state` and `here_and_now` fixed, in
the joint subproblem of `host`, and pass its outgoing state to `host`."
function _add_realized_copy!(
    c::RealizedCopy,
    host::Node,
    node::Node,
    state::Dict{Symbol,Float64},
    here_and_now::Dict{JuMP.VariableRef,Float64},
)
    joint = host.dhd.joint
    # Any recourse copy has the template variables and recourse rows.
    template = first(node.dhd.recourse_copies)
    for x in keys(template.variables)
        c.variables[x] =
            @variable(joint, base_name = "$(JuMP.name(x))#realized")
    end
    for (key, s) in node.states
        JuMP.fix(c.variables[s.in], state[key])
    end
    for u in node.here_and_now
        JuMP.fix(c.variables[u], here_and_now[u])
    end
    for (con, _) in template.rows
        obj = JuMP.constraint_object(con)
        f = _copy_to_joint(node, obj.func, c.variables)
        push!(c.rows, @constraint(joint, f in obj.set))
    end
    for (key, s) in host.states
        x = host.dhd.first_stage[s.in]
        if JuMP.is_fixed(x)
            c.fixed[x] = JuMP.fix_value(x)
            JuMP.unfix(x)
        end
        out = c.variables[node.states[key].out]
        push!(c.rows, @constraint(joint, x == out))
    end
    return c
end

"Delete the realized copy `c` from the joint subproblem of `host`."
function _delete_realized_copy!(host::Node, c::RealizedCopy)
    joint = host.dhd.joint
    for row in c.rows
        JuMP.delete(joint, row)
    end
    JuMP.delete(joint, collect(values(c.variables)))
    for (x, value) in c.fixed
        JuMP.fix(x, value)
    end
    return
end

"Return the value of the template variable or expression `x` in the realized
copy."
function _realized_value(x::JuMP.AbstractJuMPScalar, variables)
    return JuMP.value(v -> JuMP.value(variables[v]), x)
end

function _realized_value(x::State{JuMP.VariableRef}, variables)
    return State(
        _realized_value(x.in, variables),
        _realized_value(x.out, variables),
    )
end

"Return the values of the variables named `names` in the subproblem of `node`."
function _recorded_values(value::Function, node::Node, names::Vector{Symbol})
    recorded = Dict{Symbol,Any}()
    for key in names
        if !haskey(node.subproblem.obj_dict, key)
            error(
                "No variable named $(key) exists in the subproblem of node $(node.index).",
            )
        end
        recorded[key] = value(node.subproblem[key])
    end
    return recorded
end

"Solve the recourse of `node` once `noise` and its child `host` are revealed,
together with the joint subproblem of `host`."
function _solve_lookahead(
    model::PolicyGraph,
    node::Node,
    host::Node,
    state::Dict{Symbol,Float64},
    here_and_now::Dict{JuMP.VariableRef,Float64},
    noise,
    names::Vector{Symbol};
    child_probabilities,
    noise_terms,
)
    j = _child_position(node, host.index)
    if j === nothing
        error("Node $(host.index) is not a child of node $(node.index).")
    end
    return _with_joint_overrides(host; child_probabilities, noise_terms) do
        _parameterize_copy!(node, noise, j)
        _check_first_stage_unchanged(node)
        joint = host.dhd.joint
        c = RealizedCopy()
        try
            _add_realized_copy!(c, host, node, state, here_and_now)
            stage_objective =
                _copy_to_joint(node, node.stage_objective, c.variables)
            JuMP.set_objective_function(
                joint,
                JuMP.objective_function(joint) + stage_objective,
            )
            _optimize_joint!(model, host; require_dual = false)
            return (
                here_and_now = Dict{JuMP.VariableRef,Float64}(
                    u => JuMP.value(host.dhd.first_stage[u]) for
                    u in host.here_and_now
                ),
                state = _projected_state(node, c.variables),
                objective = JuMP.objective_value(joint),
                stage_objective = _value(stage_objective),
                values = _recorded_values(node, names) do x
                    return _realized_value.(x, Ref(c.variables))
                end,
            )
        finally
            _set_joint_objective!(host)
            _delete_realized_copy!(host, c)
        end
    end
end

"Return the DHD node of stage `t` that `rule` uses at θ."
function _conditional_node(model::PolicyGraph, rule, t::Int, θ)
    index = rule.node(t, θ)
    if !haskey(model.nodes, index)
        error("Node $(index) does not exist.")
    end
    node = model[index]
    if !is_dhd(node)
        error(
            "`SDDP.simulate_conditional` needs DHD nodes, but node $(index) has no here-and-now variables.",
        )
    end
    return node
end

"Return the child probabilities and noise terms of `node` at θ in stage `t`."
function _conditional_overrides(rule, node::Node, t::Int, θ)
    return (
        child_probabilities = isempty(node.children) ? nothing :
                              rule.child_probabilities(t, θ),
        noise_terms = rule.noise_terms(t, θ),
    )
end

"Return the record of one stage from its solve `ret`."
function _conditional_record(node, θ, noise, ret)
    store = Dict{Symbol,Any}(
        :node_index => node.index,
        :markov_state => θ,
        :noise_term => noise,
        :stage_objective => ret.stage_objective,
        :bellman_term => ret.objective - ret.stage_objective,
    )
    return merge!(store, ret.values)
end

"Simulate one path of `(θ, noise)` pairs from `state`."
function _simulate_conditional(
    model::PolicyGraph{T},
    rule::ConditionalQuadrature,
    path::Vector,
    names::Vector{Symbol},
    state::Dict{Symbol,Float64},
) where {T}
    if isempty(path)
        error("The path is empty.")
    end
    simulation = Dict{Symbol,Any}[]
    θ, noise = path[1]
    node = _conditional_node(model, rule, 1, θ)
    if !any(child -> child.term == node.index, model.root_children)
        error("Node $(node.index) is not a child of the root node.")
    end
    here_and_now =
        solve_joint_subproblem(
            model,
            node,
            state;
            duality_handler = nothing,
            _conditional_overrides(rule, node, 1, θ)...,
        ).here_and_now
    for t in 1:length(path)-1
        θ_next, noise_next = path[t+1]
        host = _conditional_node(model, rule, t + 1, θ_next)
        ret = _solve_lookahead(
            model,
            node,
            host,
            state,
            here_and_now,
            noise,
            names;
            _conditional_overrides(rule, host, t + 1, θ_next)...,
        )
        push!(simulation, _conditional_record(node, θ, noise, ret))
        state, here_and_now = ret.state, ret.here_and_now
        node, θ, noise = host, θ_next, noise_next
    end
    if !isempty(node.children)
        error("The path ends at node $(node.index), which is not a leaf.")
    end
    ret = solve_recourse_subproblem(
        model,
        node,
        state,
        here_and_now,
        noise,
        nothing,
        Tuple{T,Any}[],
    )
    values = _recorded_values(x -> JuMP.value.(x), node, names)
    push!(
        simulation,
        _conditional_record(node, θ, noise, merge(ret, (; values))),
    )
    return simulation
end

"""
    simulate_conditional(
        model::PolicyGraph,
        rule::ConditionalQuadrature,
        paths::Vector{<:Vector},
        variables::Vector{Symbol} = Symbol[];
        incoming_state::Dict{String,Float64} = _initial_state(model),
    )

Simulate the DHD policy of `model` on `paths`, each a vector of `(θ, noise)`
pairs, one per stage, ending at a leaf, deciding at each stage by a one-step
lookahead at θ given by `rule`.

Each stage records `:node_index`, `:markov_state`, `:noise_term`,
`:stage_objective`, `:bellman_term` (the value of the next stage's joint
subproblem) and `variables`.
"""
function simulate_conditional(
    model::PolicyGraph,
    rule::ConditionalQuadrature,
    paths::Vector{<:Vector},
    variables::Vector{Symbol} = Symbol[];
    incoming_state::Dict{String,Float64} = _initial_state(model),
)
    state = Dict{Symbol,Float64}(Symbol(k) => v for (k, v) in incoming_state)
    return [
        _simulate_conditional(model, rule, path, variables, state) for
        path in paths
    ]
end
