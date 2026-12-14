"One recourse copy in the joint model: its noise and child, variable map, rows,
stage cost and cost-to-go."
mutable struct RecourseCopy
    noise::Noise
    # Index of the noise term in node.noise_terms.
    noise_index::Int
    # Index of the child in node.children, or nothing at a leaf.
    child::Union{Nothing,Int}
    variables::Dict{JuMP.VariableRef,JuMP.VariableRef}
    # Each recourse row of the template and its copy in the joint model.
    rows::Vector{Pair{JuMP.ConstraintRef,JuMP.ConstraintRef}}
    stage_objective::Any
    theta::Union{Nothing,JuMP.VariableRef}
end

"Joint subproblem of a DHD node."
mutable struct DHDData
    joint::JuMP.Model
    first_stage::Dict{JuMP.VariableRef,JuMP.VariableRef}
    first_stage_constraints::Dict{JuMP.ConstraintRef,Any}
    recourse_copies::Vector{RecourseCopy}
    cut_constraints::Dict{Cut,Vector{JuMP.ConstraintRef}}
    # Multi-cut: the trained probabilities p_i.
    link_probabilities::Vector{Float64}
    # Multi-cut: the template's row θ ≥ ∑ p_i θ_i.
    template_link::Union{Nothing,JuMP.ConstraintRef}
    # The bounds of each here-and-now variable, which a recourse solve fixes.
    here_and_now_bounds::Dict{JuMP.VariableRef,Any}
end

"Return the bounds and fixed value of `x`, with nothing for each one it lacks."
function _bounds(x::JuMP.VariableRef)
    return (
        lower = JuMP.has_lower_bound(x) ? JuMP.lower_bound(x) : nothing,
        upper = JuMP.has_upper_bound(x) ? JuMP.upper_bound(x) : nothing,
        fixed = JuMP.is_fixed(x) ? JuMP.fix_value(x) : nothing,
    )
end

"Return true if `node` has here-and-now variables."
is_dhd(node::Node) = node.dhd !== nothing

"Return true if the DHD `node` has more than one child, so each copy needs its
own child's cost-to-go."
_needs_per_child_cuts(node::Node) = is_dhd(node) && length(node.children) > 1

"Error unless the children of the DHD `node` are DHD nodes with probabilities
summing to 1."
function _check_dhd_children(model::PolicyGraph, node::Node)
    if isempty(node.children)
        return
    end
    total = sum(child.probability for child in node.children)
    if !isapprox(total, 1.0; atol = 1e-8)
        error(
            "The child probabilities of DHD node $(node.index) sum to $total, not 1.",
        )
    end
    for child in node.children
        # Here-and-now variables, since the children are not expanded yet.
        if isempty(model[child.term].here_and_now)
            error(
                "DHD node $(node.index) has the HD child $(child.term), but the children of a DHD node must be DHD nodes.",
            )
        end
    end
    return
end

"Pairs (child, noise) of the recourse copies of `node`, with child = nothing at
a leaf."
function _copy_indices(node::Node)
    children =
        isempty(node.children) ? [nothing] : collect(eachindex(node.children))
    return [(j, l) for j in children for l in eachindex(node.noise_terms)]
end

"Parameterize the template for the noise `term` and, if given, the child at
position `child`."
function _parameterize_copy!(node::Node, term, child::Union{Nothing,Int})
    node.parameterize(term)
    if child !== nothing && node.parameterize_child !== nothing
        node.parameterize_child(node.children[child].term)
    end
    return
end

"Error if `model` has DHD nodes since `fname` does not support them yet."
function _throw_if_dhd(model::PolicyGraph, fname::String)
    if any(is_dhd, values(model.nodes))
        error("`SDDP.$fname` does not support DHD nodes yet.")
    end
    return
end

"Return true if `f` contains only first-stage variables."
_is_first_stage(f::Real, first_stage) = true

_is_first_stage(f::JuMP.VariableRef, first_stage) = haskey(first_stage, f)

function _is_first_stage(f::JuMP.GenericAffExpr, first_stage)
    return all(haskey(first_stage, x) for x in keys(f.terms))
end

function _is_first_stage(f::JuMP.GenericQuadExpr, first_stage)
    return _is_first_stage(f.aff, first_stage) && all(
        haskey(first_stage, p.a) && haskey(first_stage, p.b) for
        p in keys(f.terms)
    )
end

function _is_first_stage(f::AbstractVector, first_stage)
    return all(_is_first_stage(fi, first_stage) for fi in f)
end

_is_first_stage(f::Any, first_stage) = false

"Return true if the joint subproblem can copy `f`: a number, variable, affine or
quadratic expression, or a vector of these."
function _is_copyable(
    f::Union{Real,JuMP.VariableRef,JuMP.GenericAffExpr,JuMP.GenericQuadExpr},
)
    return true
end

_is_copyable(f::Vector) = all(_is_copyable, f)

_is_copyable(f::Any) = false

"Copy `f` into the joint subproblem of `node` with `variables`, or error if `f`
is nonlinear."
function _copy_to_joint(node::Node, f, variables)
    if !_is_copyable(f)
        error(
            "DHD node $(node.index) has the nonlinear function `$f`, but DHD " *
            "nodes support only affine and quadratic functions.",
        )
    end
    return copy_and_replace_variables(f, variables)
end

"Error if `parameterize` changed a first-stage constraint."
function _check_unchanged(con, obj, first_stage_constraints)
    old = get(first_stage_constraints, con, nothing)
    if old === nothing || !isequal(old.func, obj.func) || old.set != obj.set
        error(
            "`parameterize` must not modify `$con`: it contains only " *
            "here-and-now variables and incoming states.",
        )
    end
    return
end

"Error if `parameterize` changed a first-stage row recorded when the joint
subproblem was built."
function _check_first_stage_unchanged(node::Node)
    for con in keys(node.dhd.first_stage_constraints)
        # Bounds and fixings are changed at every solve.
        if !(JuMP.index(con) isa MOI.ConstraintIndex{MOI.VariableIndex})
            _check_unchanged(
                con,
                JuMP.constraint_object(con),
                node.dhd.first_stage_constraints,
            )
        end
    end
    return
end

"Return the rows of the template that have a recourse variable for some child
and noise term."
function _recourse_rows(node::Node, first_stage)
    rows = Set{JuMP.ConstraintRef}()
    for (j, l) in _copy_indices(node)
        _parameterize_copy!(node, node.noise_terms[l].term, j)
        for (F, S) in JuMP.list_of_constraint_types(node.subproblem)
            for con in JuMP.all_constraints(node.subproblem, F, S)
                if !_is_first_stage(
                    JuMP.constraint_object(con).func,
                    first_stage,
                )
                    push!(rows, con)
                end
            end
        end
    end
    return rows
end

"Expand the HD `node` to a DHD model if it has here-and-now variables,
by building a joint subproblem with recourse copies for each noise term."
function _expand_to_dhd!(node::Node, optimizer, direct_mode::Bool)
    if isempty(node.here_and_now)
        if node.parameterize_child !== nothing
            error(
                "`SDDP.parameterize_child` needs here-and-now variables in node $(node.index).",
            )
        end
        return
    end
    if node.objective_state !== nothing
        error("Objective states are not supported for DHD nodes.")
    elseif JuMP.nonlinear_model(node.subproblem) !== nothing
        # Its constraints are not listed by all_constraints, so they would be
        # lost.
        error(
            "DHD node $(node.index) uses the legacy nonlinear interface, but " *
            "DHD nodes support only affine and quadratic functions.",
        )
    end

    template = node.subproblem
    _check_dhd_children(template.ext[:sddp_policy_graph], node)
    joint = construct_subproblem(optimizer, direct_mode)
    joint.ext[:sddp_policy_graph] = template.ext[:sddp_policy_graph]
    joint.ext[:sddp_node] = node
    JuMP.set_objective_sense(joint, JuMP.objective_sense(template))

    # First-stage variables are copied to the joint model.
    first_stage = Dict{JuMP.VariableRef,JuMP.VariableRef}()
    for state in values(node.states)
        first_stage[state.in] = @variable(joint, base_name = name(state.in))
    end
    for u in node.here_and_now
        first_stage[u] = @variable(joint, base_name = name(u))
    end

    # A row is first-stage if it has no recourse variable for any child and
    # noise term.
    recourse_rows = _recourse_rows(node, first_stage)

    # Recourse copies are created for each child and noise term.
    first_stage_constraints = Dict{JuMP.ConstraintRef,Any}()
    recourse_copies = RecourseCopy[]
    for (k, (j, l)) in enumerate(_copy_indices(node))
        noise = node.noise_terms[l]
        _parameterize_copy!(node, noise.term, j)
        variables = copy(first_stage)
        rows = Pair{JuMP.ConstraintRef,JuMP.ConstraintRef}[]
        for x in JuMP.all_variables(template)
            if !haskey(variables, x)
                variables[x] = @variable(joint, base_name = "$(name(x))#$k")
            end
        end
        for (F, S) in JuMP.list_of_constraint_types(template)
            for con in JuMP.all_constraints(template, F, S)
                obj = JuMP.constraint_object(con)
                is_first_stage = !(con in recourse_rows)
                if is_first_stage
                    if k > 1
                        _check_unchanged(con, obj, first_stage_constraints)
                        continue
                    else
                        first_stage_constraints[con] = obj
                    end
                end
                f = _copy_to_joint(node, obj.func, variables)
                row = @constraint(joint, f in obj.set)
                if !is_first_stage
                    push!(rows, con => row)
                end
            end
        end
        C = _copy_to_joint(node, node.stage_objective, variables)
        push!(
            recourse_copies,
            RecourseCopy(noise, l, j, variables, rows, C, nothing),
        )
    end

    node.dhd = DHDData(
        joint,
        first_stage,
        first_stage_constraints,
        recourse_copies,
        Dict{Cut,Vector{JuMP.ConstraintRef}}(),
        Float64[],
        nothing,
        Dict{JuMP.VariableRef,Any}(u => _bounds(u) for u in node.here_and_now),
    )
    return
end

"Parameterize each recourse copy of the joint subproblem with its term in
`terms`, one per noise term of the node."
function _reparameterize_recourse_copies!(node::Node, terms::AbstractVector)
    if length(terms) != length(node.noise_terms)
        error(
            "Expected $(length(node.noise_terms)) noise terms, one per noise " *
            "term of the node, but got $(length(terms)).",
        )
    end
    for c in node.dhd.recourse_copies
        _parameterize_copy!(node, terms[c.noise_index], c.child)
        _check_first_stage_unchanged(node)
        for (k, (con, row)) in enumerate(c.rows)
            c.rows[k] = con => _copy_row!(node, con, row, c.variables)
        end
        c.stage_objective =
            _copy_to_joint(node, node.stage_objective, c.variables)
    end
    _set_joint_objective!(node)
    return
end

"Copy the template row `con` into the joint row `row` and return the joint row."
function _copy_row!(node::Node, con, row, variables)
    joint = node.dhd.joint
    obj = JuMP.constraint_object(con)
    f = _copy_to_joint(node, obj.func, variables)
    if f isa JuMP.GenericAffExpr &&
       obj.set isa Union{MOI.EqualTo,MOI.GreaterThan,MOI.LessThan}
        # Change an affine row in place, so the solver keeps its model.
        for x in keys(JuMP.constraint_object(row).func.terms)
            if !haskey(f.terms, x)
                JuMP.set_normalized_coefficient(row, x, 0.0)
            end
        end
        for (x, a) in f.terms
            JuMP.set_normalized_coefficient(row, x, a)
        end
        JuMP.set_normalized_rhs(row, MOI.constant(obj.set))
        return row
    elseif f isa JuMP.VariableRef
        # Change a bound or fixed value in place.
        MOI.set(joint, MOI.ConstraintSet(), row, obj.set)
        return row
    end
    # Replace any other row, such as a cone.
    JuMP.delete(joint, row)
    return @constraint(joint, f in obj.set)
end
