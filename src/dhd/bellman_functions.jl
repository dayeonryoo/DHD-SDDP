"Set the joint objective to the expected stage cost plus cost-to-go of the recourse copies."
function _set_joint_objective!(node::Node)
    JuMP.set_objective_function(
        node.dhd.joint,
        sum(
            c.noise.probability * (c.stage_objective + c.theta)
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

"Add `cut` to each recourse copy of the joint subproblem."
function _add_cut_to_recourse_copies!(V::ConvexApproximation, cut::Cut)
    node = get_node(JuMP.owner_model(V.theta))
    if !is_dhd(node)
        return
    end
    # The global cost-to-go, or the local one of a child under multi-cut.
    i = findfirst(L -> L === V, node.bellman_function.local_thetas)
    joint = node.dhd.joint
    is_min = JuMP.objective_sense(joint) == MOI.MIN_SENSE
    rows = JuMP.ConstraintRef[]
    for c in node.dhd.recourse_copies
        θ = i === nothing ? c.theta : _local_theta!(node, c, i)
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

"Add the row θ ≥ ∑ p_i θ_i of `_add_multi_cut` to each recourse copy of the joint subproblem."
function _add_link_to_recourse_copies!(node::Node, p::Vector{Float64})
    if !is_dhd(node)
        return
    elseif !isempty(node.dhd.link_probabilities)
        error("DHD nodes support multi-cut only with the expectation.")
    end
    joint = node.dhd.joint
    is_min = JuMP.objective_sense(joint) == MOI.MIN_SENSE
    for c in node.dhd.recourse_copies
        expr = @expression(
            joint,
            c.theta - sum(p[i] * _local_theta!(node, c, i) for i in eachindex(p))
        )
        c.link = is_min ? @constraint(joint, expr >= 0) : @constraint(joint, expr <= 0)
    end
    append!(node.dhd.link_probabilities, p)
    return
end

"Weight the local cost-to-go of child i by p[i] in each recourse copy of the joint subproblem."
function _set_child_probabilities!(model::PolicyGraph, node::Node, p::AbstractVector)
    if isempty(node.dhd.link_probabilities)
        error("Train with `cut_type = SDDP.MULTI_CUT` to reweight the children.")
    elseif !(length(p) == length(node.children) == length(node.dhd.link_probabilities))
        error("Expected one probability for each of the $(length(node.children)) children.")
    elseif !all(child -> is_dhd(model[child.term]), node.children)
        error("Reweighting needs every child to be a DHD node.")
    end
    for c in node.dhd.recourse_copies, i in eachindex(p)
        JuMP.set_normalized_coefficient(c.link, c.local_thetas[i], -p[i])
    end
    return
end
