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
            _copy_weight(c, p) * (c.stage_objective + c.theta)
            for c in node.dhd.recourse_copies
        ),
    )
    return
end

"Return the local cost-to-go `i` of copy `c`, adding the copy's local variables if needed."
function _local_theta!(node::Node, c::RecourseCopy, i::Int)
    for V in node.bellman_function.local_thetas[length(c.local_thetas)+1:end]
        k = length(c.local_thetas) + 1
        θ = @variable(node.dhd.joint, base_name = "$(JuMP.name(c.theta))[$k]")
        if JuMP.has_lower_bound(V.theta)
            JuMP.set_lower_bound(θ, JuMP.lower_bound(V.theta))
        end
        if JuMP.has_upper_bound(V.theta)
            JuMP.set_upper_bound(θ, JuMP.upper_bound(V.theta))
        end
        push!(c.local_thetas, θ)
    end
    return c.local_thetas[i]
end

"Add a cost-to-go variable to each recourse copy and set the joint objective."
function _initialize_dhd_bellman_function!(node::Node)
    if !is_dhd(node)
        return
    end
    if _needs_per_child_cuts(node)
        # Copy (j, l) needs the cost-to-go of child j.
        node.bellman_function.cut_type = MULTI_CUT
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

"Add `cut` to the recourse copies of the joint subproblem. that use the cost-to-go `V`."
function _add_cut_to_recourse_copies!(V::ConvexApproximation, cut::Cut)
    node = get_node(JuMP.owner_model(V.theta))
    if !is_dhd(node)
        return
    end
    # The global cost-to-go, or the local one of child j under multi-cut.
    j = findfirst(L -> L === V, node.bellman_function.local_thetas)
    per_child = _needs_per_child_cuts(node)
    if per_child && j === nothing
        error("DHD node $(node.index) has more than one child, so it needs a cut for each child.")
    end
    joint = node.dhd.joint
    is_min = JuMP.objective_sense(joint) == MOI.MIN_SENSE
    rows = JuMP.ConstraintRef[]
    for c in node.dhd.recourse_copies
        if per_child && c.child != j
            continue # Copy c sees another child.
        end
        θ = (per_child || j === nothing) ? c.theta : _local_theta!(node, c, j)
        expr = @expression(
            joint,
            θ -
            sum(cut.coefficients[k] * c.variables[x] for (k, x) in V.states)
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

"Delete the rows of `cut`from each recourse copy of the joint subproblem."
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

"Add the row θ ≥ ∑ p_i θ_i to each recourse copy, or
keep the template's row `link` at a node with more than one child."
function _add_link_to_recourse_copies!(node::Node, p::Vector{Float64}, link::JuMP.ConstraintRef)
    if !is_dhd(node)
        return
    elseif !isempty(node.dhd.link_probabilities)
        error("DHD nodes support multi-cut only with the expectation.")
    end
    if _needs_per_child_cuts(node)
        if !isapprox(p, [child.probability for child in node.children]; atol = 1e-8)
            error("DHD nodes support multi-cut only with the expectation.")
        end
        node.dhd.template_link = link
    else
        joint = node.dhd.joint
        is_min = JuMP.objective_sense(joint) == MOI.MIN_SENSE
        for c in node.dhd.recourse_copies
            expr = @expression(
                joint,
                c.theta - sum(p[j] * _local_theta!(node, c, j) for j in eachindex(p))
            )
            c.link = is_min ? @constraint(joint, expr >= 0) : @constraint(joint, expr <= 0)
        end
    end
    append!(node.dhd.link_probabilities, p)
    return
end

"Weight the copies of child j by p[j] in the joint objective."
function _set_child_probabilities!(model::PolicyGraph, node::Node, p::AbstractVector)
    if length(p) != length(node.children)
        error("Expected one probability for each of the $(length(node.children)) children.")
    elseif !all(child -> is_dhd(model[child.term]), node.children)
        error("Reweighting needs every child to be a DHD node.")
    end
    _set_joint_objective!(node, p)
    return
end
