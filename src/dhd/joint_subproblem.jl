"One noise copy in the joint model: its noise, variable map, rows, stage cost and cost-to-go."
mutable struct RecourseCopy
    noise::Noise
    variables::Dict{JuMP.VariableRef,JuMP.VariableRef}
    # Each recourse row of the template and its copy in the joint model.
    rows::Vector{Pair{JuMP.ConstraintRef,JuMP.ConstraintRef}}
    stage_objective::Any
    theta::Union{Nothing,JuMP.VariableRef}
    # Multi-cut: one cost-to-go per child and the row θ ≥ ∑ p_i θ_i.
    local_thetas::Vector{JuMP.VariableRef}
    link::Union{Nothing,JuMP.ConstraintRef}
end

"Joint subproblem of a DHD node."
struct DHDData
    joint::JuMP.Model
    first_stage::Dict{JuMP.VariableRef,JuMP.VariableRef}
    first_stage_constraints::Dict{JuMP.ConstraintRef,Any}
    recourse_copies::Vector{RecourseCopy}
    cut_constraints::Dict{Cut,Vector{JuMP.ConstraintRef}}
    # Multi-cut: the trained probabilities p_i of the link rows.
    link_probabilities::Vector{Float64}
end

"Return true if `node` has here-and-now variables."
is_dhd(node::Node) = node.dhd !== nothing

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

"Error if `parameterize` changed a first-stage row of the template of `node`."
function _check_first_stage_unchanged(node::Node)
    template = node.subproblem
    for (F, S) in JuMP.list_of_constraint_types(template)
        if F == JuMP.VariableRef
            continue # Bounds and fixings are changed at every solve.
        end
        for con in JuMP.all_constraints(template, F, S)
            obj = JuMP.constraint_object(con)
            if _is_first_stage(obj.func, node.dhd.first_stage)
                _check_unchanged(con, obj, node.dhd.first_stage_constraints)
            end
        end
    end
    return
end

"Error if `parameterize` changed a first-stage row recorded when the joint subproblem was built."
function _check_recorded_first_stage_unchanged(node::Node)
    # Cheaper than `_check_first_stage_unchanged` which reads every cut of the template.
    for con in keys(node.dhd.first_stage_constraints)
        if !(JuMP.index(con) isa MOI.ConstraintIndex{MOI.VariableIndex})
            obj = JuMP.constraint_object(con)
            _check_unchanged(con, obj, node.dhd.first_stage_constraints)
        end
    end
    return
end

"Expand the HD `node` to a DHD model if it has here-and-now variables,
by building a joint subproblem with recourse copies for each noise term."
function _expand_to_dhd!(node::Node, optimizer, direct_mode::Bool)
    if isempty(node.here_and_now)
        return
    end
    if node.objective_state !== nothing
        error("Objective states are not supported for DHD nodes.")
    end

    template = node.subproblem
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

    # Recourse copies are created for each noise term.
    first_stage_constraints = Dict{JuMP.ConstraintRef,Any}()
    recourse_copies = RecourseCopy[]
    for (k, noise) in enumerate(node.noise_terms)
        node.parameterize(noise.term)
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
                if _is_first_stage(obj.func, first_stage)
                    if k > 1
                        _check_unchanged(con, obj, first_stage_constraints)
                        continue
                    else
                        first_stage_constraints[con] = obj
                    end
                end
                f = copy_and_replace_variables(obj.func, variables)
                row = @constraint(joint, f in obj.set)
                if !_is_first_stage(obj.func, first_stage)
                    push!(rows, con => row)
                end
            end
        end
        C = copy_and_replace_variables(node.stage_objective, variables)
        push!(recourse_copies, RecourseCopy(
            noise,
            variables,
            rows,
            C,
            nothing,
            JuMP.VariableRef[],
            nothing,
        ))
    end

    node.dhd = DHDData(
        joint,
        first_stage,
        first_stage_constraints,
        recourse_copies,
        Dict{Cut,Vector{JuMP.ConstraintRef}}(),
        Float64[],
    )
    return
end

"Parameterize each recourse copy of the joint subproblem with its term in `terms`."
function _reparameterize_recourse_copies!(node::Node, terms::AbstractVector)
    copies = node.dhd.recourse_copies
    if length(terms) != length(copies)
        error(
            "Expected $(length(copies)) noise terms, one per recourse copy, " *
            "but got $(length(terms))."
        )
    end
    joint = node.dhd.joint
    for (c, term) in zip(copies, terms)
        node.parameterize(term)
        _check_recorded_first_stage_unchanged(node)
        for (k, (con, row)) in enumerate(c.rows)
            c.rows[k] = con => _copy_row!(joint, con, row, c.variables)
        end
        c.stage_objective = copy_and_replace_variables(node.stage_objective, c.variables)
    end
    _set_joint_objective!(node)
    return
end

"Copy the template row `con` into the joint row `row` and return the joint row."
function _copy_row!(joint::JuMP.Model, con, row, variables)
    obj = JuMP.constraint_object(con)
    f = copy_and_replace_variables(obj.func, variables)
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
