"Probability of copy `c` when the children have probabilities `p`."
function _copy_weight(c::RecourseCopy, p::AbstractVector)
    return (c.child === nothing ? 1.0 : p[c.child]) * c.noise.probability
end

"Set the joint objective: ∑_(j, l) p_j q_l (stage cost + cost-to-go)."
function _set_joint_objective!(
    node::Node,
    p::AbstractVector = [child.probability for child in node.children],
)
    JuMP.set_objective_function(
        node.dhd.joint,
        sum(
            _copy_weight(c, p) * (c.stage_objective + c.theta) for
            c in node.dhd.recourse_copies
        ),
    )
    return
end

"Add a cost-to-go variable to each recourse copy and set the joint objective."
function _initialize_dhd_bellman_function!(node::Node)
    if !is_dhd(node)
        return
    end
    Θ = bellman_term(node.bellman_function)
    joint = node.dhd.joint
    for (l, c) in enumerate(node.dhd.recourse_copies)
        c.theta = @variable(joint, base_name = "Θ#$l")
        if JuMP.has_lower_bound(Θ)
            JuMP.set_lower_bound(c.theta, JuMP.lower_bound(Θ))
        end
        if JuMP.has_upper_bound(Θ)
            JuMP.set_upper_bound(c.theta, JuMP.upper_bound(Θ))
        end
    end

    _set_joint_objective!(node)
    return
end

"Add `cut` to the recourse copies of the joint subproblem that use the
cost-to-go `V`."
function _add_cut_to_recourse_copies!(V::ConvexApproximation, cut::Cut)
    node = get_node(JuMP.owner_model(V.theta))
    if !is_dhd(node)
        return
    end
    # The global cost-to-go, or the local one of child j under multi-cut.
    j = findfirst(L -> L === V, node.bellman_function.local_thetas)
    if j === nothing && _needs_per_child_cuts(node)
        error(
            "DHD node $(node.index) has more than one child, so it needs a cut for each child.",
        )
    elseif j !== nothing && j > length(node.children)
        error(
            "Local cost-to-go $j of DHD node $(node.index) does not match a child.",
        )
    end
    joint = node.dhd.joint
    is_min = JuMP.objective_sense(joint) == MOI.MIN_SENSE
    rows = JuMP.ConstraintRef[]
    for c in node.dhd.recourse_copies
        if j !== nothing && c.child != j
            continue # Copy c sees another child.
        end
        expr = @expression(
            joint,
            c.theta - sum(
                cut.coefficients[k] * c.variables[x] for (k, x) in V.states
            )
        )
        row = if is_min
            @constraint(joint, expr >= cut.intercept)
        else
            @constraint(joint, expr <= cut.intercept)
        end
        push!(rows, row)
    end
    node.dhd.cut_constraints[cut] = rows
    return
end

"Add the cut of the child node `child`, which keeps `duals` without copying
them, to its local cost-to-go at the DHD `node`, and the row θ ≥ ∑ p_j θ_j if it
is missing."
function _add_realized_child_cut!(
    node::Node,
    child,
    objective::Float64,
    duals::Dict{Symbol,Float64},
    state::Dict{Symbol,Float64},
)
    bellman_function = node.bellman_function
    _add_locals_if_necessary(node, bellman_function, length(node.children))
    j = _child_position(node, child)
    _add_cut(
        bellman_function.local_thetas[j],
        objective,
        duals,
        state,
        nothing,
        nothing,
    )
    p = [c.probability for c in node.children]
    _add_multi_cut_link!(node, p, JuMP.AffExpr(0.0), 0.0)
    return
end

"Delete the rows of `cut` from each recourse copy of the joint subproblem."
function _delete_cut_from_recourse_copies!(V::ConvexApproximation, cut::Cut)
    node = get_node(JuMP.owner_model(V.theta))
    if !is_dhd(node)
        return
    end
    rows = pop!(node.dhd.cut_constraints, cut)
    for row in rows
        JuMP.delete(node.dhd.joint, row)
    end
    return
end

"Keep the template's row `link`, θ ≥ ∑ p_i θ_i, since each recourse copy already
sees its own child."
function _add_link_to_recourse_copies!(
    node::Node,
    p::Vector{Float64},
    link::JuMP.ConstraintRef,
)
    if !is_dhd(node)
        return
    elseif !isempty(node.dhd.link_probabilities)
        error(
            "DHD node $(node.index) already has a multi-cut link: DHD nodes " *
            "support multi-cut only with the expectation.",
        )
    end
    q = [child.probability for child in node.children]
    if length(p) != length(q) || !isapprox(p, q; atol = 1e-8)
        error(
            "The multi-cut probabilities $p of DHD node $(node.index) are not " *
            "its child probabilities $q: DHD nodes support multi-cut only " *
            "with the expectation.",
        )
    end
    node.dhd.template_link = link
    append!(node.dhd.link_probabilities, p)
    return
end

"Weight the copies of child j by p[j] in the joint objective."
function _set_child_probabilities!(node::Node, p::AbstractVector)
    if length(p) != length(node.children)
        error(
            "Expected one probability for each of the $(length(node.children)) children.",
        )
    elseif any(<(0), p) || !isapprox(sum(p), 1.0; atol = 1e-8)
        error("The child probabilities $p must be non-negative and sum to 1.")
    end
    _set_joint_objective!(node, p)
    return
end
