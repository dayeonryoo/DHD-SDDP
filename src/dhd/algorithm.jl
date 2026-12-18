"Attach the node's optimizer to the joint subproblem if it has none."
function _initialize_joint_solver(node::Node)
    if !is_dhd(node)
        return
    end
    joint = node.dhd.joint
    if JuMP.mode(joint) == JuMP.DIRECT
        return
    elseif MOI.Utilities.state(JuMP.backend(joint)) != MOIU.NO_OPTIMIZER
        return
    end
    JuMP.set_optimizer(joint, node.optimizer)
    JuMP.set_silent(joint)
    return
end

"Drop the optimizer of the joint subproblem."
function _uninitialize_joint_solver(node::Node)
    if !is_dhd(node)
        return
    end
    joint = node.dhd.joint
    if JuMP.mode(joint) == JuMP.DIRECT
        return
    elseif MOI.Utilities.state(JuMP.backend(joint)) != MOIU.NO_OPTIMIZER
        MOI.Utilities.drop_optimizer(joint)
    end
    return
end

"Return true if `joint` has a primal solution, and a dual one if required."
function _has_joint_solution(joint::JuMP.Model; require_dual::Bool)
    ok = (JuMP.FEASIBLE_POINT, JuMP.NEARLY_FEASIBLE_POINT)
    if !(JuMP.primal_status(joint) in ok)
        return false
    end
    return !require_dual || (JuMP.dual_status(joint) in ok)
end

"Solve the joint subproblem, and retry once from scratch if it has no solution."
function _optimize_joint!(model::PolicyGraph, node::Node; require_dual::Bool)
    joint = node.dhd.joint
    JuMP.optimize!(joint)
    lock(model.lock) do
        model.ext[:total_solves] = get(model.ext, :total_solves, 0) + 1
        return
    end
    if JuMP.termination_status(joint) == MOI.INTERRUPTED
        throw(InterruptException())
    end
    if _has_joint_solution(joint; require_dual)
        return
    end
    # Retrying once from scratch.
    model.ext[:numerical_issue] = true
    if JuMP.mode(joint) != JuMP.DIRECT
        MOI.Utilities.reset_optimizer(joint)
        JuMP.optimize!(joint)
    end
    # If retrying fails, write the cuts and the joint subproblem to files, as
    # `attempt_numerical_recovery` does for the subproblem of an HD node.
    if !_has_joint_solution(joint; require_dual)
        filename = "model_infeasible_node_$(node.index).cuts.json"
        @info "Writing cuts to the file `$filename`"
        write_cuts_to_file(model, filename)
        _write_joint_subproblem_to_file(
            node,
            "joint_subproblem_$(node.index).mof.json",
        )
    end
    return
end

"Write the joint subproblem of `node` to `filename`, and error since it has no
solution."
function _write_joint_subproblem_to_file(node::Node, filename::String)
    joint = node.dhd.joint
    file = MOI.FileFormats.Model(; filename = filename)
    MOI.copy_to(file, JuMP.backend(joint))
    MOI.write_to_file(file, filename)
    return error(
        "Unable to solve the joint subproblem of node $(node.index).\n\n",
        "  Termination status : $(JuMP.termination_status(joint))\n",
        "  Primal status      : $(JuMP.primal_status(joint))\n",
        "  Dual status        : $(JuMP.dual_status(joint)).\n\n",
        "The joint subproblem was written to `$(filename)`.\n\n",
        "There are two common causes of this error:\n",
        "  1) you have a mistake in your formulation, or you violated\n",
        "     the assumption of relatively complete recourse\n",
        "  2) the solver encountered numerical issues\n\n",
        "See https://odow.github.io/SDDP.jl/stable/tutorial/warnings/ for more information.",
    )
end

"Return no duals when no duality handler is given."
_joint_duals(::Node, ::Nothing) = Dict{Symbol,Float64}()

"Return the duals of the fixed incoming states in the joint subproblem."
function _joint_duals(node::Node, ::ContinuousConicDuality)
    joint = node.dhd.joint
    sign = JuMP.objective_sense(joint) == MOI.MIN_SENSE ? 1 : -1
    return Dict{Symbol,Float64}(
        name => sign * JuMP.dual(JuMP.FixRef(node.dhd.first_stage[state.in]))
        for (name, state) in node.states
    )
end

"LagrangianDuality, StrengthenedConicDuality, FixedDiscreteDuality,
BadnitDuality."
function _joint_duals(::Node, handler::AbstractDualityHandler)
    return error(
        "`SDDP.$(nameof(typeof(handler)))` is not supported for DHD nodes yet.",
    )
end

"""
    solve_joint_subproblem(
        model::PolicyGraph,
        node::Node,
        state::Dict{Symbol,Float64};
        duality_handler::Union{Nothing,AbstractDualityHandler},
        child_probabilities::Union{Nothing,AbstractVector} = nothing,
        noise_terms::Union{Nothing,AbstractVector} = nothing,
    )

Solve the joint subproblem of `node` at `state`, with the trained child
probabilities and noise terms unless others (a.k.a. overrides) are given.
"""
function solve_joint_subproblem(
    model::PolicyGraph,
    node::Node,
    state::Dict{Symbol,Float64};
    duality_handler::Union{Nothing,AbstractDualityHandler},
    child_probabilities::Union{Nothing,AbstractVector} = nothing,
    noise_terms::Union{Nothing,AbstractVector} = nothing,
)
    return _with_joint_overrides(node; child_probabilities, noise_terms) do
        # Fix x.in.
        for (name, value) in state
            JuMP.fix(node.dhd.first_stage[node.states[name].in], value)
        end
        _optimize_joint!(
            model,
            node;
            require_dual = duality_handler !== nothing,
        )
        here_and_now = Dict{JuMP.VariableRef,Float64}(
            u => JuMP.value(node.dhd.first_stage[u]) for u in node.here_and_now
        )
        return (
            here_and_now = here_and_now,
            objective = JuMP.objective_value(node.dhd.joint),
            duals = _joint_duals(node, duality_handler),
        )
    end
end

"Run `f()` on the joint subproblem of `node` with the given child probabilities
and noise terms, and restore the trained ones afterwards."
function _with_joint_overrides(
    f::Function,
    node::Node;
    child_probabilities::Union{Nothing,AbstractVector} = nothing,
    noise_terms::Union{Nothing,AbstractVector} = nothing,
)
    if node.pre_optimize_hook !== nothing || node.post_optimize_hook !== nothing
        error("Optimize hooks are not supported for DHD nodes yet.")
    end
    _initialize_solver(node; throw_error = false)
    try
        if noise_terms !== nothing
            _reparameterize_recourse_copies!(node, noise_terms)
        end
        if child_probabilities !== nothing
            _set_child_probabilities!(node, child_probabilities)
        end
        return f()
    finally
        if noise_terms !== nothing
            _reparameterize_recourse_copies!(
                node,
                [n.term for n in node.noise_terms],
            )
        end
        if child_probabilities !== nothing
            _set_joint_objective!(node)
        end
    end
end

"Fix the here-and-now variables of the template at the given values."
function _fix_here_and_now!(
    node::Node,
    here_and_now::Dict{JuMP.VariableRef,Float64},
)
    for (u, value) in here_and_now
        JuMP.fix(u, value; force = true)
    end
    return
end

"Return the position of the child node `child` in `node.children`, or of the
only child if `child` is nothing, or nothing if there is none."
function _child_position(node::Node, child)
    if child === nothing
        return length(node.children) == 1 ? 1 : nothing
    end
    return findfirst(c -> c.term == child, node.children)
end

"Prepare the template of `node` for the recourse solve
once the child node `child`, or nothing, is revealed."
function _prepare_recourse!(node::Node, child)
    j = _child_position(node, child)
    if child !== nothing && j === nothing
        error("Node $child is not a child of node $(node.index).")
    end
    if node.parameterize_child !== nothing && !isempty(node.children)
        if j === nothing
            error(
                "The recourse of node $(node.index) depends on its child, so the child must be given.",
            )
        end
        node.parameterize_child(node.children[j].term)
        # The hook may have changed the stage objective.
        set_objective(node)
    end
    _check_first_stage_unchanged(node)
    link = node.dhd.template_link
    if link !== nothing
        p = node.dhd.link_probabilities
        for (i, V) in enumerate(node.bellman_function.local_thetas)
            # θ ≥ θ_j once child j is revealed, and θ ≥ ∑ p_i θ_i if no child is
            # given.
            w = j === nothing ? p[i] : (i == j ? 1.0 : 0.0)
            JuMP.set_normalized_coefficient(link, V.theta, -w)
        end
    end
    return
end

"The node after position `depth` of `scenario_path`, or nothing at its end."
function _next_node(scenario_path, depth::Int)
    return depth < length(scenario_path) ? scenario_path[depth+1][1] : nothing
end

"Solve the recourse subproblem of `node` with the here-and-now values fixed,
after `noise` and the child node `child` are revealed."
function solve_recourse_subproblem(
    model::PolicyGraph,
    node::Node,
    state::Dict{Symbol,Float64},
    here_and_now::Dict{JuMP.VariableRef,Float64},
    noise,
    child,
    scenario_path,
)
    _fix_here_and_now!(node, here_and_now)
    return solve_subproblem(
        model,
        node,
        state,
        noise,
        scenario_path;
        duality_handler = nothing,
        dhd_child = child,
    )
end

"Return the recourse copy of `node` for `noise` and the child node `child`, or
nothing if no copy with positive probability matches."
function _matching_recourse_copy(node::Node, noise, child)
    j = _child_position(node, child)
    p = [c.probability for c in node.children]
    k = findfirst(node.dhd.recourse_copies) do c
        return c.child == j && c.noise.term == noise && _copy_weight(c, p) > 0
    end
    return k === nothing ? nothing : node.dhd.recourse_copies[k]
end

"Return the outgoing state of `node` from the copies `variables` of the template
variables, projecting each state onto its bounds as `get_outgoing_state` does."
function _projected_state(
    node::Node,
    variables::Dict{JuMP.VariableRef,JuMP.VariableRef},
)
    state = Dict{Symbol,Float64}()
    for (name, s) in node.states
        value = JuMP.value(variables[s.out])
        if JuMP.has_upper_bound(s.out)
            value = min(value, JuMP.upper_bound(s.out))
        end
        if JuMP.has_lower_bound(s.out)
            value = max(value, JuMP.lower_bound(s.out))
        end
        state[name] = value
    end
    return state
end

"Read the outgoing state and stage cost of the recourse copy `c` from the joint
solution."
function _recourse_copy_result(node::Node, c::RecourseCopy)
    state = _projected_state(node, c.variables)
    stage_objective = _value(c.stage_objective)
    return (
        state = state,
        duals = Dict{Symbol,Float64}(),
        objective = stage_objective + JuMP.value(c.theta),
        stage_objective = stage_objective,
    )
end

"Solve the joint subproblem, then the recourse subproblem for `noise` and the
child node `child`, or read the recourse from the joint solution if
`recourse_from_joint` and a copy matches."
function solve_dhd_node(
    model::PolicyGraph,
    node::Node,
    state::Dict{Symbol,Float64},
    noise,
    child,
    scenario_path;
    recourse_from_joint::Bool = false,
)
    joint =
        solve_joint_subproblem(model, node, state; duality_handler = nothing)
    if recourse_from_joint
        c = _matching_recourse_copy(node, noise, child)
        if c !== nothing
            return _recourse_copy_result(node, c)
        end
    end
    return solve_recourse_subproblem(
        model,
        node,
        state,
        joint.here_and_now,
        noise,
        child,
        scenario_path,
    )
end

"Solve `node` at `state` and `noise`: one solve for an HD node, or a joint solve
and then a recourse solve that sees the next node `child` for a DHD node."
function _solve_node(
    model::PolicyGraph,
    node::Node,
    state::Dict{Symbol,Float64},
    noise,
    scenario_path;
    duality_handler::Union{Nothing,AbstractDualityHandler},
    child = nothing,
    recourse_from_joint::Bool = false,
)
    if is_dhd(node)
        return solve_dhd_node(
            model,
            node,
            state,
            noise,
            child,
            scenario_path;
            recourse_from_joint,
        )
    end
    return solve_subproblem(
        model,
        node,
        state,
        noise,
        scenario_path;
        duality_handler = duality_handler,
    )
end

"Add one joint solve of the DHD child `child_node` to `items` in the backward
pass, since the child's noise is inside its joint subproblem."
function _solve_dhd_child!(
    items::BackwardPassItems,
    model::PolicyGraph,
    child_node::Node,
    probability::Float64,
    outgoing_state::Dict{Symbol,Float64},
    belief::Float64,
    duality_handler::Union{Nothing,AbstractDualityHandler},
)
    @_timeit_threadsafe model.timer_output "solve_subproblem" begin
        ret = solve_joint_subproblem(
            model,
            child_node,
            outgoing_state;
            duality_handler = duality_handler,
        )
    end
    push!(items.duals, ret.duals)
    push!(items.supports, Noise(nothing, 1.0))
    push!(items.nodes, child_node.index)
    push!(items.probability, probability)
    push!(items.objectives, ret.objective)
    push!(items.belief, belief)
    return
end

"""
    RealizedChildSampler()

Backward sampler that, at a DHD node with more than one child, solves only the
child on the forward path, and otherwise acts as `SDDP.CompleteSampler`.
"""
struct RealizedChildSampler <: AbstractBackwardSamplingScheme end

function sample_backward_noise_terms(::RealizedChildSampler, node::Node)
    return node.noise_terms
end

"Solve only the child of the DHD `node` on the forward path and add its cut at
`node` and the nodes with the same children, or return false if the backward
pass must solve every child."
function _refine_at_realized_child!(
    cuts::Dict,
    model::PolicyGraph{T},
    options::Options,
    node::Node{T},
    scenario_path::Vector,
    index::Int,
    outgoing_state::Dict{Symbol,Float64},
) where {T}
    if !(options.backward_sampling_scheme isa RealizedChildSampler) ||
       !_needs_per_child_cuts(node) ||
       index == length(scenario_path)
        return false
    end
    child = scenario_path[index+1][1]
    child_node = model[child]
    items = BackwardPassItems(T, Noise)
    lock(child_node.lock)
    try
        _solve_dhd_child!(
            items,
            model,
            child_node,
            1.0,
            outgoing_state,
            1.0,
            options.duality_handler,
        )
    finally
        unlock(child_node.lock)
    end
    targets = [node.index]
    if options.refine_at_similar_nodes
        append!(targets, options.similar_children[node.index])
    end
    # The cuts of every target share one copy of the duals.
    duals = copy(only(items.duals))
    for target in targets
        other = model[target]
        # A node that needs every child keeps only the cuts it has.
        if !_needs_per_child_cuts(other)
            continue
        end
        lock(other.lock)
        try
            _add_realized_child_cut!(
                other,
                child,
                only(items.objectives),
                duals,
                outgoing_state,
            )
        finally
            unlock(other.lock)
        end
        push!(cuts[target], nothing)
    end
    return true
end

"Add the value of the DHD root child `node` to the lower bound from one joint
solve, since its noise is inside its joint subproblem."
function _add_dhd_bound!(
    objectives::Vector{Float64},
    probabilities::Vector{Float64},
    noise_supports::Vector,
    model::PolicyGraph,
    node::Node,
    probability::Float64,
    root_state::Dict{Symbol,Float64},
)
    ret = solve_joint_subproblem(
        model,
        node,
        root_state;
        duality_handler = nothing,
    )
    push!(objectives, ret.objective)
    push!(probabilities, probability)
    push!(noise_supports, nothing)
    return
end

"Error if `model` has DHD nodes and `simulate` is given a duality handler."
function _throw_if_dhd_duality_handler(model::PolicyGraph, duality_handler)
    if duality_handler !== nothing && any(is_dhd, values(model.nodes))
        error(
            "`SDDP.simulate` does not support a `duality_handler` for DHD nodes yet.",
        )
    end
    return
end

"Error if a DHD node and a node with the same children list them in different
orders."
function _throw_if_children_out_of_order(model::PolicyGraph)
    # A shared multi-cut on local cost-to-go i goes to the copies of child i, so
    # child i must be the same.
    for (index, others) in get_same_children(model), other in others
        if !is_dhd(model[index]) && !is_dhd(model[other])
            continue
        end
        terms = [c.term for c in model[index].children]
        if terms != [c.term for c in model[other].children]
            error(
                "Nodes $index and $other have the same children in different orders.",
            )
        end
    end
    return
end

"Error if `train` is given an option that DHD nodes do not support yet."
function _throw_if_dhd_train_options(
    model::PolicyGraph;
    refine_at_similar_nodes,
    risk_measure,
    root_node_risk_measure,
    forward_pass,
    forward_pass_resampling_probability,
    backward_sampling_scheme,
    duality_handler,
    parallel_scheme,
)
    if !any(is_dhd, values(model.nodes))
        return
    end
    risk_measures = values(to_nodal_form(model, risk_measure))
    samplers = Union{CompleteSampler,RealizedChildSampler}
    supported = [
        "risk_measure" => all(r -> r isa Expectation, risk_measures),
        "root_node_risk_measure" => root_node_risk_measure isa Expectation,
        "forward_pass" => forward_pass isa DefaultForwardPass,
        "forward_pass_resampling_probability" =>
            forward_pass_resampling_probability === nothing,
        "backward_sampling_scheme" => backward_sampling_scheme isa samplers,
        "duality_handler" => duality_handler isa ContinuousConicDuality,
        "parallel_scheme" => parallel_scheme isa Serial,
    ]
    for (name, ok) in supported
        if !ok
            error(
                "`SDDP.train` does not support this `$name` for DHD nodes yet.",
            )
        end
    end
    if any(node -> (is_dhd(node) && node.has_integrality), values(model.nodes))
        error(
            "`SDDP.train` does not support integer variables in DHD nodes yet.",
        )
    end
    if refine_at_similar_nodes
        _throw_if_children_out_of_order(model)
    end
    return
end
