"Restore the bounds of the here-and-now variables of `node`, which a recourse
solve fixes."
function _restore_here_and_now_bounds!(node::Node)
    if !is_dhd(node)
        return
    end
    for (u, b) in node.dhd.here_and_now_bounds
        if b.fixed !== nothing
            JuMP.fix(u, b.fixed; force = true)
            continue
        elseif JuMP.is_fixed(u)
            JuMP.unfix(u)
        end
        if b.lower !== nothing
            JuMP.set_lower_bound(u, b.lower)
        end
        if b.upper !== nothing
            JuMP.set_upper_bound(u, b.upper)
        end
    end
    return
end

"Make siblings from the same DHD node share their here-and-now values."
function _add_non_anticipativity_constraints(
    model::JuMP.Model,
    siblings::Vector{ScenarioTreeNode{T}},
) where {T}
    groups = Dict{T,Vector{ScenarioTreeNode{T}}}()
    for child in siblings
        push!(get!(groups, child.node.index, ScenarioTreeNode{T}[]), child)
    end
    for group in values(groups)
        first_child = first(group)
        for child in group[2:end]
            for (u, dest) in child.here_and_now
                @constraint(model, dest == first_child.here_and_now[u])
            end
        end
    end
    return
end
