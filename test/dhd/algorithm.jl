module TestDHDAlgorithm

using SDDP
using Test
import HiGHS
import Random

function runtests()
    for name in names(@__MODULE__; all = true)
        if startswith("$(name)", "test_")
            @testset "$(name)" begin
                getfield(@__MODULE__, name)()
            end
        end
    end
    return
end

"Simple hydro from the examples with `stages` DHD stages, or its DH-aug twin,
with the costs negated if `sense = :Max`."
function _simple_hydro(;
    stages::Int = 2,
    dhd::Bool = true,
    Ω = [2.0, 3.0],
    voll = 500,
    sense = :Min,
    direct_mode = false,
)
    s = sense == :Min ? 1 : -1
    return SDDP.LinearPolicyGraph(;
        stages = dhd ? stages : stages + 1,
        sense = sense,
        lower_bound = sense == :Min ? 0.0 : -Inf,
        upper_bound = sense == :Min ? Inf : 0.0,
        optimizer = HiGHS.Optimizer,
        direct_mode = direct_mode,
    ) do sp, t
        @variable(sp, 0 <= x_storage <= 8, SDDP.State, initial_value = 6)
        if dhd
            @variable(sp, 0 <= u_thermal <= 9, SDDP.HereAndNow)
            thermal = u_thermal
        else
            @variable(sp, 0 <= u_thermal <= 9, SDDP.State, initial_value = 0)
            thermal = u_thermal.in
            if t == 1
                @constraint(sp, x_storage.out == x_storage.in)
                @stageobjective(sp, 0.0)
                return
            end
        end
        @variable(sp, u_hydro >= 0)
        @variable(sp, u_spill >= 0)
        @variable(sp, u_unmet_demand >= 0)
        @variable(sp, w_inflow)
        SDDP.parameterize(ω -> fix(w_inflow, ω), sp, Ω)
        @constraint(sp, thermal + u_hydro == 9 - u_unmet_demand)
        @constraint(
            sp,
            x_storage.out == x_storage.in - u_hydro - u_spill + w_inflow
        )
        @stageobjective(sp, s * (voll * u_unmet_demand + 20 * thermal))
    end
end

"Add the exact stage 2 cost-to-go as a cut at node 1."
function _add_exact_cut(model; sense = :Min)
    s = sense == :Min ? 1 : -1
    SDDP._add_cut(
        model[1].bellman_function.global_theta,
        s * 140.0,
        Dict(:x_storage => -s * 20.0),
        Dict(:x_storage => 0.0),
        nothing,
        nothing,
    )
    return
end

function test_joint_optimizer_attached()
    model = _simple_hydro()
    node = model[1]
    joint = node.dhd.joint
    @test MOI.Utilities.state(backend(joint)) == MOI.Utilities.NO_OPTIMIZER
    SDDP._initialize_solver(node; throw_error = false)
    @test solver_name(joint) == "HiGHS"
    SDDP._uninitialize_solver(model; throw_error = false)
    @test MOI.Utilities.state(backend(joint)) == MOI.Utilities.NO_OPTIMIZER
    return
end

function test_solve_joint_with_exact_cut()
    model = _simple_hydro()
    _add_exact_cut(model)
    node = model[1]
    result = SDDP.solve_joint_subproblem(
        model,
        node,
        Dict(:x_storage => 6.0);
        duality_handler = SDDP.ContinuousConicDuality(),
    )
    @test result.objective ≈ 150
    u = result.here_and_now[node.subproblem[:u_thermal]]
    @test 1 - 1e-6 <= u <= 7 + 1e-6
    @test result.duals[:x_storage] ≈ -20
    return
end

function test_solve_joint_leaf()
    model = _simple_hydro()
    node = model[2]
    handler = SDDP.ContinuousConicDuality()
    # Below 7, one more unit of storage saves 20 of thermal.
    result = SDDP.solve_joint_subproblem(
        model,
        node,
        Dict(:x_storage => 6.0);
        duality_handler = handler,
    )
    @test result.objective ≈ 20
    @test result.duals[:x_storage] ≈ -20
    # Above 7, no thermal is needed.
    result = SDDP.solve_joint_subproblem(
        model,
        node,
        Dict(:x_storage => 8.0);
        duality_handler = handler,
    )
    @test result.objective ≈ 0 atol = 1e-6
    @test result.duals[:x_storage] ≈ 0 atol = 1e-6
    return
end

function test_solve_joint_without_duals()
    model = _simple_hydro()
    _add_exact_cut(model)
    result = SDDP.solve_joint_subproblem(
        model,
        model[1],
        Dict(:x_storage => 6.0);
        duality_handler = nothing,
    )
    @test result.objective ≈ 150
    @test isempty(result.duals)
    return
end

function test_solve_joint_max_dual_sign()
    model = _simple_hydro(; sense = :Max)
    _add_exact_cut(model; sense = :Max)
    result = SDDP.solve_joint_subproblem(
        model,
        model[1],
        Dict(:x_storage => 6.0);
        duality_handler = SDDP.ContinuousConicDuality(),
    )
    @test result.objective ≈ -150
    @test result.duals[:x_storage] ≈ 20
    return
end

function test_solve_joint_counts_solves()
    model = _simple_hydro()
    before = get(model.ext, :total_solves, 0)
    SDDP.solve_joint_subproblem(
        model,
        model[2],
        Dict(:x_storage => 6.0);
        duality_handler = nothing,
    )
    @test model.ext[:total_solves] == before + 1
    return
end

function test_solve_joint_infeasible_error()
    model = _simple_hydro()
    # Storage cannot stay non-negative when it starts at -10.
    @test_throws(
        "Unable to solve the joint subproblem of node 2.\n\n" *
        "  Termination status : INFEASIBLE\n",
        SDDP.solve_joint_subproblem(
            model,
            model[2],
            Dict(:x_storage => -10.0);
            duality_handler = nothing,
        ),
    )
    @test model.ext[:numerical_issue]
    # As for an HD node, the cuts and the failing subproblem are written.
    for filename in
        ("model_infeasible_node_2.cuts.json", "joint_subproblem_2.mof.json")
        @test isfile(filename)
        rm(filename)
    end
    return
end

function test_solve_joint_unsupported_duality_handler()
    model = _simple_hydro()
    @test_throws(
        ErrorException(
            "`SDDP.LagrangianDuality` is not supported for DHD nodes yet.",
        ),
        SDDP.solve_joint_subproblem(
            model,
            model[2],
            Dict(:x_storage => 6.0);
            duality_handler = SDDP.LagrangianDuality(),
        ),
    )
    return
end

function test_recourse_fixes_here_and_now()
    model = _simple_hydro()
    _add_exact_cut(model)
    node = model[1]
    # x = 6, h = 9 - u, x' = x - h + w, θ = 140 - 20x'
    u = node.subproblem[:u_thermal]
    path = Tuple{Int,Any}[(1, 2.0)]
    # Dry (w = 2):
    #   1 ≤ u ≤ 8, x' = u - 1, stage cost = 20u, θ = 160 - 20u, objective = 160
    result = SDDP.solve_recourse_subproblem(
        model,
        node,
        Dict(:x_storage => 6.0),
        Dict(u => 4.0),
        2.0,
        nothing,
        path,
    )
    @test is_fixed(u)
    @test !has_lower_bound(u) && !has_upper_bound(u)
    @test value(u) ≈ 4
    @test result.state[:x_storage] ≈ 3
    @test result.stage_objective ≈ 80
    @test result.objective ≈ 160
    # Wet (w = 3):
    #   0 ≤ u ≤ 7, x' = u, stage cost = 20u, θ = 140 - 20u, objective = 140
    result = SDDP.solve_recourse_subproblem(
        model,
        node,
        Dict(:x_storage => 6.0),
        Dict(u => 6.0),
        3.0,
        nothing,
        path,
    )
    @test value(u) ≈ 6
    @test result.state[:x_storage] ≈ 6
    @test result.stage_objective ≈ 120
    @test result.objective ≈ 140
    return
end

function test_recourse_first_stage_changed_error()
    model = SDDP.LinearPolicyGraph(;
        stages = 1,
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, t
        @variable(sp, x >= 0, SDDP.State, initial_value = 0.0)
        @variable(sp, u >= 0, SDDP.HereAndNow)
        @variable(sp, w)
        @constraint(sp, capacity, u <= 4) # First-stage constraint.
        @constraint(sp, x.out == x.in + u - w)
        # The in-sample noises never change the capacity.
        Ω = [(w = 1.0, capacity = 4.0), (w = 2.0, capacity = 4.0)]
        SDDP.parameterize(sp, Ω) do ω
            fix(w, ω.w)
            set_normalized_rhs(capacity, ω.capacity)
            return
        end
        @stageobjective(sp, u)
    end
    node = model[1]
    here_and_now = Dict(node.subproblem[:u] => 3.0)
    state, path = Dict(:x => 0.0), Tuple{Int,Any}[]
    # An unseen noise that leaves the capacity unchanged is fine.
    result = SDDP.solve_recourse_subproblem(
        model,
        node,
        state,
        here_and_now,
        (w = 0.5, capacity = 4.0),
        nothing,
        path,
    )
    @test result.state[:x] ≈ 2.5 # x' = 0 + 3 - 0.5.
    # An unseen noise that changes the capacity should give an error.
    @test_throws(
        "`parameterize` must not modify ",
        SDDP.solve_recourse_subproblem(
            model,
            node,
            state,
            here_and_now,
            (w = 0.5, capacity = 3.0), # although feasible.
            nothing,
            path,
        )
    )
    return
end

function test_solve_dhd_node()
    model = _simple_hydro()
    _add_exact_cut(model)
    node = model[1]
    for (w, objective) in [(2.0, 160.0), (3.0, 140.0)]
        result = SDDP.solve_dhd_node(
            model,
            node,
            Dict(:x_storage => 6.0),
            w,
            nothing,
            Tuple{Int,Any}[(1, w)],
        )
        # The recourse uses the commitment from the joint solve.
        u = value(node.subproblem[:u_thermal])
        @test u ≈ value(node.dhd.first_stage[node.subproblem[:u_thermal]])
        @test 1 - 1e-6 <= u <= 7 + 1e-6
        @test result.state[:x_storage] ≈ u + w - 3
        @test result.stage_objective ≈ 20 * u
        @test result.objective ≈ objective
    end
    return
end

function test_solve_dhd_node_counts_solves()
    model = _simple_hydro()
    before = get(model.ext, :total_solves, 0)
    SDDP.solve_dhd_node(
        model,
        model[2],
        Dict(:x_storage => 6.0),
        2.0,
        nothing,
        Tuple{Int,Any}[(2, 2.0)],
    )
    # One joint solve and one recourse solve.
    @test model.ext[:total_solves] == before + 2
    return
end

function test_calculate_bound_without_cuts()
    model = _simple_hydro()
    # With only θ ≥ 0, node 1 commits u = 1 to cover the dry case.
    @test SDDP.calculate_bound(model) ≈ 20
    return
end

function test_calculate_bound_with_exact_cuts()
    model = _simple_hydro()
    _add_exact_cut(model)
    @test SDDP.calculate_bound(model) ≈ 150
    # V_1(x) = 270 - 20x near x = 6 (initial storage)
    @test SDDP.calculate_bound(model, Dict(:x_storage => 4.0)) ≈ 190
    return
end

function test_calculate_bound_max()
    model = _simple_hydro(; sense = :Max)
    _add_exact_cut(model; sense = :Max)
    @test SDDP.calculate_bound(model) ≈ -150
    return
end

function test_calculate_bound_one_solve_per_root_child()
    model = _simple_hydro()
    before = get(model.ext, :total_solves, 0)
    SDDP.calculate_bound(model)
    # One joint solve; an HD node would be solved once per noise.
    @test model.ext[:total_solves] == before + 1
    return
end

function test_calculate_bound_weights_root_children()
    graph = SDDP.Graph(0, [1, 2], [(0 => 1, 0.3), (0 => 2, 0.7)])
    model = SDDP.PolicyGraph(
        graph;
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, node
        @variable(sp, 0 <= x_storage <= 8, SDDP.State, initial_value = 6.0)
        @variable(sp, 0 <= u_thermal <= 9, SDDP.HereAndNow)
        @variable(sp, u_hydro >= 0)
        @variable(sp, u_spill >= 0)
        @variable(sp, u_unmet_demand >= 0)
        @variable(sp, w_inflow)
        SDDP.parameterize(ω -> fix(w_inflow, ω), sp, [2.0, 3.0])
        @constraint(sp, u_thermal + u_hydro == 9 - u_unmet_demand)
        @constraint(
            sp,
            x_storage.out == x_storage.in - u_hydro - u_spill + w_inflow
        )
        # Thermal costs 20 at node 1 and 40 at node 2.
        @stageobjective(sp, 500 * u_unmet_demand + 20 * node * u_thermal)
    end
    # Both nodes are leaved (θ = 0) and commit u = 1 at x = 6.
    @test SDDP.calculate_bound(model) ≈ 34 # = 0.3 * 20 + 0.7 * 40.
    return
end

"Value of the here-and-now variable `name` of `node` in the joint solution."
function _committed(node, name)
    return value(node.dhd.first_stage[node.subproblem[name]])
end

function test_forward_pass_path_cost()
    model = _simple_hydro()
    _add_exact_cut(model)
    options = SDDP.Options(model, model.initial_root_state)
    for _ in 1:10
        result = SDDP.forward_pass(model, options, SDDP.DefaultForwardPass())
        @test length(result.sampled_states) == 2
        w = result.scenario_path[1][2]
        u = _committed(model[1], :u_thermal)
        @test 1 - 1e-6 <= u <= 7 + 1e-6
        @test result.sampled_states[1][:x_storage] ≈ u + w - 3
        # Thermal covers 18 - (6 + w + 2) over both stages at 20 per unit.
        @test result.cumulative_value ≈ 20 * (10 - w)
    end
    return
end

"Run one forward pass in which both stages see the inflow `w`."
function _forward_pass(model, w)
    options = SDDP.Options(
        model,
        model.initial_root_state;
        sampling_scheme = SDDP.Historical([(1, w), (2, w)]),
    )
    return SDDP.forward_pass(model, options, SDDP.DefaultForwardPass())
end

function test_forward_pass_commits_before_noise()
    model = _simple_hydro()
    _add_exact_cut(model)
    _forward_pass(model, 2.0)
    u_dry = _committed(model[1], :u_thermal)
    _forward_pass(model, 3.0)
    u_wet = _committed(model[1], :u_thermal)
    # The commitment is made before the inflow is known.
    @test u_dry ≈ u_wet
    return
end

function test_forward_pass_without_cuts()
    model = _simple_hydro()
    result = _forward_pass(model, 2.0)
    # With only θ ≥ 0, stage 1 commits u1 = 1 and uses all 8 units of water.
    @test _committed(model[1], :u_thermal) ≈ 1
    @test result.sampled_states[1][:x_storage] ≈ 0 atol = 1e-6
    # Stage 2 then commits u2 = 7 at 20 per unit.
    @test _committed(model[2], :u_thermal) ≈ 7
    @test result.cumulative_value ≈ 160 # = 20u1 + 20u2 = path cost.
    return
end

function test_forward_pass_counts_solve()
    model = _simple_hydro()
    options = SDDP.Options(model, model.initial_root_state)
    before = get(model.ext, :total_solves, 0)
    SDDP.forward_pass(model, options, SDDP.DefaultForwardPass())
    # Two nodes, each with a joint solve only.
    @test model.ext[:total_solves] == before + 2
    return
end

function test_forward_pass_noise_outside_support()
    model = _simple_hydro()
    _add_exact_cut(model)
    before = get(model.ext, :total_solves, 0)
    # No recourse copy has the inflow 2.5, so each node solves its recourse.
    result = _forward_pass(model, 2.5)
    @test model.ext[:total_solves] == before + 4
    @test result.cumulative_value ≈ 20 * (10 - 2.5)
    return
end

"Run the backward pass along `path` with the trial point `x` at every node."
function _backward_pass(model, x; path = [(1, 2.0)], kwargs...)
    # `train` sets single cuts; the default of a BellmanFunction is multi-cut.
    for node in values(model.nodes)
        node.bellman_function.cut_type =
            SDDP._needs_per_child_cuts(node) ? SDDP.MULTI_CUT : SDDP.SINGLE_CUT
    end
    options = SDDP.Options(model, model.initial_root_state; kwargs...)
    return SDDP.backward_pass(
        model,
        options,
        Tuple{Int,Float64}[path...],
        [Dict(:x_storage => x) for _ in path],
        NTuple{0,Float64}[],
        Tuple{Int,Dict{Int,Float64}}[],
    )
end

function test_backward_pass_builds_exact_cut()
    model = _simple_hydro()
    _backward_pass(model, 6.0)
    # θ ≥ 140 - 20x'.
    cut = only(model[1].bellman_function.global_theta.cuts)
    @test cut.intercept ≈ 140
    @test cut.coefficients[:x_storage] ≈ -20
    @test length(model[1].dhd.cut_constraints[cut]) == 2
    @test SDDP.calculate_bound(model) ≈ 150
    return
end

function test_backward_pass_flat_cut()
    model = _simple_hydro()
    _backward_pass(model, 8.0)
    # With storage > 7, V is flat at 0, so the cut is θ ≥ 0.
    cut = only(model[1].bellman_function.global_theta.cuts)
    @test cut.intercept ≈ 0 atol = 1e-6
    @test cut.coefficients[:x_storage] ≈ 0 atol = 1e-6
    @test SDDP.calculate_bound(model) ≈ 20
    return
end

function test_backward_pass_max()
    model = _simple_hydro(; sense = :Max)
    _backward_pass(model, 6.0)
    # θ ≤ -140 + 20x'.
    cut = only(model[1].bellman_function.global_theta.cuts)
    @test cut.intercept ≈ -140
    @test cut.coefficients[:x_storage] ≈ 20
    @test length(model[1].dhd.cut_constraints[cut]) == 2
    @test SDDP.calculate_bound(model) ≈ -150
    return
end

function test_backward_pass_one_solve_per_child()
    model = _simple_hydro()
    before = get(model.ext, :total_solves, 0)
    _backward_pass(model, 6.0)
    # One joint solve; an HD child would be solved once per noise.
    @test model.ext[:total_solves] == before + 1
    return
end

"Node 1 with children 2 (probability 0.3) and 3 (0.7), where node 1 is HD
unless `dhd_root`."
function _three_node_model(; dhd_root::Bool = true)
    graph =
        SDDP.Graph(0, [1, 2, 3], [(0 => 1, 1.0), (1 => 2, 0.3), (1 => 3, 0.7)])
    return SDDP.PolicyGraph(
        graph;
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, node
        @variable(sp, 0 <= x_storage <= 8, SDDP.State, initial_value = 6)
        if node == 1 && !dhd_root
            @variable(sp, 0 <= u_thermal <= 9)
        else
            @variable(sp, 0 <= u_thermal <= 9, SDDP.HereAndNow)
        end
        @variable(sp, u_hydro >= 0)
        @variable(sp, u_spill >= 0)
        @variable(sp, u_unmet_demand >= 0)
        @variable(sp, w_inflow)
        SDDP.parameterize(ω -> fix(w_inflow, ω), sp, [2.0, 3.0])
        @constraint(sp, u_thermal + u_hydro == 9 - u_unmet_demand)
        @constraint(
            sp,
            x_storage.out == x_storage.in - u_hydro - u_spill + w_inflow
        )
        # Thermal costs 40 at node 3 and 20 elsewhere.
        cost = node === 3 ? 40 : 20
        @stageobjective(sp, 500 * u_unmet_demand + cost * u_thermal)
    end
end

function test_backward_pass_weights_children()
    model = _three_node_model()
    _backward_pass(model, 6.0)
    # One cut per child at x = 6: V = 20, λ = -20 (node 2) and V = 40, λ = -40
    # (node 3).
    node = model[1]
    cut_2, cut_3 = (only(V.cuts) for V in node.bellman_function.local_thetas)
    @test cut_2.intercept ≈ 140 && cut_2.coefficients[:x_storage] ≈ -20
    @test cut_3.intercept ≈ 280 && cut_3.coefficients[:x_storage] ≈ -40
    @test node.dhd.link_probabilities ≈ [0.3, 0.7]
    return
end

function test_realized_child_backward_pass()
    model = _three_node_model()
    before = get(model.ext, :total_solves, 0)
    _backward_pass(
        model,
        6.0;
        path = [(1, 2.0), (3, 2.0)],
        backward_sampling_scheme = SDDP.RealizedChildSampler(),
    )
    # Only node 3, the child on the path, is solved and gets a cut.
    @test model.ext[:total_solves] == before + 1
    node = model[1]
    V_2, V_3 = node.bellman_function.local_thetas
    @test isempty(V_2.cuts)
    cut = only(V_3.cuts)
    @test cut.intercept ≈ 280 && cut.coefficients[:x_storage] ≈ -40
    # The cut goes to the copies of node 3, one per noise term.
    @test length(node.dhd.cut_constraints[cut]) == 2
    @test node.dhd.link_probabilities ≈ [0.3, 0.7]
    return
end

function test_realized_child_without_next_node()
    model = _three_node_model()
    before = get(model.ext, :total_solves, 0)
    # The path ends at node 1, so every child is solved.
    _backward_pass(
        model,
        6.0;
        backward_sampling_scheme = SDDP.RealizedChildSampler(),
    )
    @test model.ext[:total_solves] == before + 2
    node = model[1]
    cut_2, cut_3 = (only(V.cuts) for V in node.bellman_function.local_thetas)
    @test cut_2.intercept ≈ 140 && cut_3.intercept ≈ 280
    return
end

function test_realized_child_hd_parent()
    model = _three_node_model(; dhd_root = false)
    before = get(model.ext, :total_solves, 0)
    _backward_pass(
        model,
        6.0;
        path = [(1, 2.0), (3, 2.0)],
        backward_sampling_scheme = SDDP.RealizedChildSampler(),
    )
    # An HD parent averages over its children, so it solves both:
    # θ ≥ 0.3 (140 - 20x) + 0.7 (280 - 40x) = 238 - 34x.
    @test model.ext[:total_solves] == before + 2
    cut = only(model[1].bellman_function.global_theta.cuts)
    @test cut.intercept ≈ 238 && cut.coefficients[:x_storage] ≈ -34
    return
end

function test_simulate_dhd()
    model = _simple_hydro()
    _add_exact_cut(model)
    sims = SDDP.simulate(model, 10, [:u_thermal, :x_storage])
    for sim in sims
        @test length(sim) == 2
        w = sim[1][:noise_term]
        # The here-and-now values are recorded from the fixed template.
        @test 1 - 1e-6 <= sim[1][:u_thermal] <= 7 + 1e-6
        x = sim[1][:x_storage].out
        @test sim[2][:u_thermal] ≈ 7 - x
        # θ = 140 - 20x' at stage 1, and 0 at stage 2 (leaf).
        @test sim[1][:bellman_term] ≈ 140 - 20 * x
        @test sim[2][:bellman_term] ≈ 0 atol = 1e-6
        @test sum(s[:stage_objective] for s in sim) ≈ 20 * (10 - w)
    end
    return
end

function test_simulate_dhd_duality_handler_error()
    model = _simple_hydro()
    @test_throws(
        ErrorException(
            "`SDDP.simulate` does not support a `duality_handler` for DHD nodes yet.",
        ),
        SDDP.simulate(
            model,
            1;
            duality_handler = SDDP.ContinuousConicDuality(),
        )
    )
    return
end

function test_decision_rule_dhd()
    model = _simple_hydro()
    rule = SDDP.DecisionRule(model; node = 2)
    for w in (2.0, 3.0)
        result = SDDP.evaluate(
            rule;
            incoming_state = Dict(:x_storage => 3.0),
            noise = w,
            controls_to_record = [:u_thermal, :u_hydro],
        )
        # The commitment is u_thermal = max(0, 7 - x) = 4 at x = 3 for both
        # noises.
        # u_hydro = 9 - u_thermal = 5, and the stage cost is 20 * u_thermal.
        @test result.controls[:u_thermal] ≈ 4
        @test result.controls[:u_hydro] ≈ 5
        @test result.stage_objective ≈ 80
    end
    return
end

function test_train_dhd()
    model = _simple_hydro()
    SDDP.train(model; iteration_limit = 2, print_level = 0)
    @test SDDP.termination_status(model) == :iteration_limit
    # The first trial point is below 7, so one iteration finds the exact cut.
    log = model.most_recent_training_results.log
    @test log[1].bound ≈ 150
    @test SDDP.calculate_bound(model) ≈ 150
    sims = SDDP.simulate(model, 10)
    for sim in sims
        w = sim[1][:noise_term]
        @test sum(s[:stage_objective] for s in sim) ≈ 20 * (10 - w)
    end
    return
end

function test_train_unsupported_options()
    model = _simple_hydro()
    for kwargs in [
        (risk_measure = SDDP.AVaR(0.5),),
        (root_node_risk_measure = SDDP.WorstCase(),),
        (forward_pass = SDDP.RevisitingForwardPass(),),
        (forward_pass_resampling_probability = 0.1,),
        (backward_sampling_scheme = SDDP.MonteCarloSampler(1),),
        (duality_handler = SDDP.LagrangianDuality(),),
        (parallel_scheme = SDDP.Threaded(),),
    ]
        name = only(keys(kwargs))
        @test_throws(
            ErrorException(
                "`SDDP.train` does not support this `$name` for DHD nodes yet.",
            ),
            SDDP.train(model; iteration_limit = 1, print_level = 0, kwargs...),
        )
    end
    return
end

function test_train_integer_error()
    model1 = SDDP.LinearPolicyGraph(;
        stages = 1,
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, t
        @variable(sp, x >= 0, SDDP.State, initial_value = 0.0)
        @variable(sp, 0 <= u <= 1, Int, SDDP.HereAndNow)
        @stageobjective(sp, u)
    end
    @test_throws(
        ErrorException(
            "`SDDP.train` does not support integer variables in DHD nodes yet.",
        ),
        SDDP.train(model1; iteration_limit = 1, print_level = 0),
    )
    model2 = SDDP.LinearPolicyGraph(;
        stages = 1,
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, t
        @variable(sp, x >= 0, Int, SDDP.State, initial_value = 0.0)
        @variable(sp, 0 <= u <= 1, SDDP.HereAndNow)
        @stageobjective(sp, u)
    end
    @test_throws(
        ErrorException(
            "`SDDP.train` does not support integer variables in DHD nodes yet.",
        ),
        SDDP.train(model2; iteration_limit = 1, print_level = 0),
    )
    return
end

"Exact optimum of the DH-aug twin from its deterministic equivalent."
function _dh_aug_optimum(; kwargs...)
    model = _simple_hydro(; dhd = false, kwargs...)
    det = SDDP.deterministic_equivalent(model, HiGHS.Optimizer)
    set_silent(det)
    optimize!(det)
    return objective_value(det)
end

"Expected cost of the policy in `model` over every equally likely inflow path."
function _policy_cost(model, Ω, stages)
    total = 0.0
    paths = Iterators.product(ntuple(_ -> Ω, stages)...) # Ω × Ω × Ω × Ω
    for w in paths
        path = [(t, w[t]) for t in 1:stages]
        scheme = SDDP.Historical(path)
        sim = only(SDDP.simulate(model, 1; sampling_scheme = scheme))
        total += sum(s[:stage_objective] for s in sim)
    end
    return total / length(paths)
end

function test_train_matches_dh_aug()
    # The tutorial's decision-hazard model has the documented optimum $410.
    @test _dh_aug_optimum(; stages = 4) ≈ 410
    # The tutorial's model, and a variant where unmet demand is cheaper.
    for (Ω, voll) in [([2.0, 3.0], 500), ([0.0, 2.0, 4.0], 50)]
        exact = _dh_aug_optimum(; stages = 4, Ω, voll)
        model = _simple_hydro(; stages = 4, dhd = true, Ω, voll)
        SDDP.train(model; iteration_limit = 30, print_level = 0)
        @test SDDP.calculate_bound(model) ≈ exact
        @test _policy_cost(model, Ω, 4) ≈ exact
    end
    return
end

function test_solve_joint_noise_terms()
    model = _simple_hydro()
    node, x = model[2], Dict(:x_storage => 6.0)
    solve(; kwargs...) = SDDP.solve_joint_subproblem(
        model,
        node,
        x;
        duality_handler = nothing,
        kwargs...,
    )
    # No inflow: 3 units of thermal at 20.
    @test solve(; noise_terms = [0.0, 0.0]).objective ≈ 60
    # Inflow of 5: hydro covers the demand.
    @test solve(; noise_terms = [5.0, 5.0]).objective ≈ 0 atol = 1e-6
    # The trained noise is restored.
    @test solve().objective ≈ 20
    @test_throws(
        ErrorException(
            "Expected 2 noise terms, one per noise term of the node, but got 1.",
        ),
        solve(; noise_terms = [0.0]),
    )
    return
end

"Buy u at price 1 at stage 1, or the shortfall to 5 at price c[i] at child i."
function _two_child_model(; c = [0.5, 2.0])
    return SDDP.MarkovianPolicyGraph(;
        transition_matrices = [ones(1, 1), [0.5 0.5]],
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, node
        t, i = node
        @variable(sp, x >= 0, SDDP.State, initial_value = 0.0)
        @variable(sp, 0 <= u <= 10, SDDP.HereAndNow)
        @constraint(sp, x.out == x.in + u)
        if t == 1
            @stageobjective(sp, u)
        else
            @constraint(sp, x.in + u >= 5)
            @stageobjective(sp, c[i] * u)
        end
    end
end

function test_train_multi_cut()
    model = _two_child_model()
    SDDP.train(
        model;
        iteration_limit = 2,
        print_level = 0,
        cut_type = SDDP.MULTI_CUT,
    )
    # Average price 1.25 > 1, so buy 5 at stage 1.
    @test SDDP.calculate_bound(model) ≈ 5
    node = model[(1, 1)]
    @test node.dhd.link_probabilities == [0.5, 0.5]
    @test [c.child for c in node.dhd.recourse_copies] == [1, 2]
    @test node.dhd.template_link !== nothing
    return
end

function test_train_realized_child_sampler()
    Random.seed!(1)
    model = _two_child_model()
    SDDP.train(
        model;
        iteration_limit = 20,
        print_level = 0,
        backward_sampling_scheme = SDDP.RealizedChildSampler(),
    )
    # Both children were sampled, so both have cuts and the bound is exact.
    @test SDDP.calculate_bound(model) ≈ 5
    node = model[(1, 1)]
    @test all(V -> !isempty(V.cuts), node.bellman_function.local_thetas)
    @test node.dhd.link_probabilities == [0.5, 0.5]
    return
end

function test_train_multi_cut_one_child()
    model = _simple_hydro()
    SDDP.train(
        model;
        iteration_limit = 2,
        print_level = 0,
        cut_type = SDDP.MULTI_CUT,
    )
    node = model[1]
    @test node.bellman_function.cut_type == SDDP.MULTI_CUT
    @test node.dhd.link_probabilities == [1.0]
    # The same bound and policy as with single cuts.
    @test SDDP.calculate_bound(model) ≈ 150
    for sim in SDDP.simulate(model, 10)
        w = sim[1][:noise_term]
        @test sum(s[:stage_objective] for s in sim) ≈ 20 * (10 - w)
    end
    return
end

function test_solve_joint_child_probabilities()
    model = _two_child_model()
    SDDP.train(
        model;
        iteration_limit = 2,
        print_level = 0,
        cut_type = SDDP.MULTI_CUT,
    )
    node, x = model[(1, 1)], Dict(:x => 0.0)
    u = node.subproblem[:u]
    solve(; kwargs...) = SDDP.solve_joint_subproblem(
        model,
        node,
        x;
        duality_handler = nothing,
        kwargs...,
    )
    # Only the cheap child: wait and buy 5 at 0.5.
    ret = solve(; child_probabilities = [1.0, 0.0])
    @test ret.objective ≈ 2.5
    @test ret.here_and_now[u] ≈ 0 atol = 1e-6
    # The trained probabilities are restored.
    ret = solve()
    @test ret.objective ≈ 5
    @test ret.here_and_now[u] ≈ 5
    @test_throws(
        ErrorException("Expected one probability for each of the 2 children."),
        solve(; child_probabilities = [1.0]),
    )
    for p in ([0.5, 0.6], [1.5, -0.5])
        @test_throws(
            ErrorException(
                "The child probabilities $p must be non-negative and sum to 1.",
            ),
            solve(; child_probabilities = p),
        )
    end
    return
end

function test_optimize_hook_error()
    model = _simple_hydro()
    SDDP.pre_optimize_hook((args...) -> nothing, model[1])
    @test_throws(
        ErrorException("Optimize hooks are not supported for DHD nodes yet."),
        SDDP.calculate_bound(model),
    )
    return
end

function test_train_after_reading_multi_cuts()
    model = _two_child_model()
    SDDP.train(
        model;
        iteration_limit = 2,
        print_level = 0,
        cut_type = SDDP.MULTI_CUT,
    )
    filename = tempname()
    SDDP.write_cuts_to_file(model, filename)
    new_model = _two_child_model()
    SDDP.read_cuts_from_file(new_model, filename)
    rm(filename)
    node = new_model[(1, 1)]
    @test node.bellman_function.risk_set_cuts == Set([[0.5, 0.5]])
    # Training again keeps the single link read from the file.
    SDDP.train(
        new_model;
        iteration_limit = 1,
        print_level = 0,
        cut_type = SDDP.MULTI_CUT,
        add_to_existing_cuts = true,
    )
    @test node.bellman_function.risk_set_cuts == Set([[0.5, 0.5]])
    @test node.dhd.link_probabilities == [0.5, 0.5]
    @test SDDP.calculate_bound(new_model) ≈ 5
    return
end

"Nodes 1 and 2 list the children 3 and 4 in different orders; 1 and 2 are DHD if
`dhd_parents`."
function _children_order_model(; dhd_parents::Bool)
    graph = SDDP.Graph(0)
    for i in 1:4
        SDDP.add_node(graph, i)
    end
    SDDP.add_edge(graph, 0 => 1, 0.5)
    SDDP.add_edge(graph, 0 => 2, 0.5)
    SDDP.add_edge(graph, 1 => 3, 0.5)
    SDDP.add_edge(graph, 1 => 4, 0.5)
    SDDP.add_edge(graph, 2 => 4, 0.5)
    SDDP.add_edge(graph, 2 => 3, 0.5)
    return SDDP.PolicyGraph(
        graph;
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, node
        @variable(sp, x >= 0, SDDP.State, initial_value = 0.0)
        if dhd_parents || node >= 3
            @variable(sp, 0 <= u <= 1, SDDP.HereAndNow)
        else
            @variable(sp, 0 <= u <= 1)
        end
        @constraint(sp, x.out == x.in + u)
        @stageobjective(sp, u)
    end
end

function test_train_multi_cut_children_order_error()
    for cut_type in (SDDP.SINGLE_CUT, SDDP.MULTI_CUT)
        model = _children_order_model(; dhd_parents = true)
        @test_throws(
            "have the same children in different orders.",
            SDDP.train(model; iteration_limit = 1, print_level = 0, cut_type),
        )
        # Without shared cuts, each node's cuts follow its own children.
        model = _children_order_model(; dhd_parents = true)
        SDDP.train(
            model;
            iteration_limit = 1,
            print_level = 0,
            cut_type,
            refine_at_similar_nodes = false,
        )
        @test SDDP.termination_status(model) == :iteration_limit
        # HD nodes 1 and 2 share cuts as in SDDP.jl.
        model = _children_order_model(; dhd_parents = false)
        SDDP.train(model; iteration_limit = 1, print_level = 0, cut_type)
        @test SDDP.termination_status(model) == :iteration_limit
    end
    return
end

"Buy u at price 1 at stage 1, sell s back at sell[i] once child i is seen,
and buy the shortfall to 5 at c[i] at child i. Without `hook`, s sells at sell[1]."
function _child_model(; sell = [0.8, 0.8], c = [0.5, 2.0], hook = true)
    return SDDP.MarkovianPolicyGraph(;
        transition_matrices = [ones(1, 1), [0.5 0.5]],
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, node
        t, i = node
        @variable(sp, x >= 0, SDDP.State, initial_value = 0.0)
        @variable(sp, 0 <= u <= 10, SDDP.HereAndNow)
        if t == 1
            @variable(sp, s >= 0)
            @constraint(sp, x.out == x.in + u - s)
            if hook
                # Placeholder; the hook sets the selling price for each child.
                @stageobjective(sp, u)
                SDDP.parameterize_child(sp) do child
                    # Replace the stage objective with u - sell[j] * s.
                    @stageobjective(sp, u - sell[child[2]] * s)
                end
            else
                @stageobjective(sp, u - sell[1] * s)
            end
        else
            @constraint(sp, x.out == x.in + u)
            @constraint(sp, x.in + u >= 5)
            @stageobjective(sp, c[i] * u)
        end
    end
end

function test_copies_per_child()
    node = _child_model(; sell = [0.0, 0.8])[(1, 1)]
    copies = node.dhd.recourse_copies
    @test [(c.child, c.noise_index) for c in copies] == [(1, 1), (2, 1)]
    s = node.subproblem[:s]
    # The hook set each copy's selling price, and the objective weights each
    # copy by p_j q_l.
    prices = [coefficient(c.stage_objective, c.variables[s]) for c in copies]
    @test prices == [0.0, -0.8]
    f = objective_function(node.dhd.joint)
    @test all(coefficient(f, c.theta) == 0.5 for c in copies)
    return
end

function test_train_recourse_sees_child()
    model = _child_model()
    SDDP.train(model; iteration_limit = 3, print_level = 0)
    @test SDDP.calculate_bound(model) ≈ 4.25
    for (i, x_out, θ) in [(1, 0.0, 2.5), (2, 5.0, 0.0)]
        path = [((1, 1), nothing), ((2, i), nothing)]
        sim = only(
            SDDP.simulate(
                model,
                1,
                [:x, :u];
                sampling_scheme = SDDP.Historical(path),
            ),
        )
        @test sim[1][:u] ≈ 5
        @test sim[1][:x].out ≈ x_out
        # θ equals the cost-to-go of the realized child.
        @test sim[1][:bellman_term] ≈ θ atol = 1e-6
    end
    return
end

function test_parameterize_child_changes_value()
    model = _child_model(; sell = [0.0, 0.8])
    SDDP.train(model; iteration_limit = 3, print_level = 0)
    @test SDDP.calculate_bound(model) ≈ 5
    # Selling at 0 never pays, so child 1 keeps its stock.
    path = [((1, 1), nothing), ((2, 1), nothing)]
    sim = only(
        SDDP.simulate(model, 1, [:x]; sampling_scheme = SDDP.Historical(path)),
    )
    @test sim[1][:x].out ≈ 5
    return
end

function test_per_child_cuts_go_to_their_copies()
    model = _child_model()
    SDDP.train(model; iteration_limit = 1, print_level = 0)
    node = model[(1, 1)]
    @test node.bellman_function.cut_type == SDDP.MULTI_CUT
    x_out = node.subproblem[:x].out
    for (i, V) in enumerate(node.bellman_function.local_thetas)
        cut = only(V.cuts)
        copies = filter(c -> c.child == i, node.dhd.recourse_copies)
        rows = node.dhd.cut_constraints[cut]
        @test length(rows) == length(copies) == 1
        for (c, row) in zip(copies, rows)
            f = constraint_object(row).func # θ_c - β x'_c ≥ α.
            @test coefficient(f, c.theta) == 1.0
            @test coefficient(f, c.variables[x_out]) == -cut.coefficients[:x]
        end
    end
    return
end

function test_global_cut_on_two_child_node_error()
    node = _child_model()[(1, 1)]
    @test_throws(
        ErrorException(
            "DHD node (1, 1) has more than one child, so it needs a cut for each child.",
        ),
        SDDP._add_cut(
            node.bellman_function.global_theta,
            0.0,
            Dict(:x => 0.0),
            Dict(:x => 0.0),
            nothing,
            nothing,
        ),
    )
    return
end

function test_forward_pass_reads_child_copy()
    model = _child_model()
    SDDP.train(model; iteration_limit = 3, print_level = 0)
    for (i, x_out) in [(1, 0.0), (2, 5.0)]
        options = SDDP.Options(
            model,
            model.initial_root_state;
            sampling_scheme = SDDP.Historical([
                ((1, 1), nothing),
                ((2, i), nothing),
            ]),
        )
        before = model.ext[:total_solves]
        result = SDDP.forward_pass(model, options, SDDP.DefaultForwardPass())
        # The copy of child (2, i) gives the outgoing state without a recourse
        # solve.
        @test model.ext[:total_solves] == before + 2
        @test result.sampled_states[1][:x] ≈ x_out
    end
    return
end

function test_decision_rule_dhd_child()
    model = _child_model()
    SDDP.train(model; iteration_limit = 3, print_level = 0)
    rule = SDDP.DecisionRule(model; node = (1, 1))
    for (i, x_out) in [(1, 0.0), (2, 5.0)]
        ret = SDDP.evaluate(
            rule;
            incoming_state = Dict(:x => 0.0),
            child = (2, i),
        )
        @test ret.outgoing_state[:x] ≈ x_out
    end
    # The hook needs the child.
    @test_throws(
        ErrorException(
            "The recourse of node (1, 1) depends on its child, so the child " *
            "must be given.",
        ),
        SDDP.evaluate(rule; incoming_state = Dict(:x => 0.0)),
    )
    @test_throws(
        ErrorException("Node (3, 1) is not a child of node (1, 1)."),
        SDDP.evaluate(rule; incoming_state = Dict(:x => 0.0), child = (3, 1)),
    )
    return
end

function test_decision_rule_dhd_without_child()
    model = _child_model(; hook = false)
    SDDP.train(model; iteration_limit = 3, print_level = 0)
    rule = SDDP.DecisionRule(model; node = (1, 1))
    x = Dict(:x => 0.0)
    # Child 1 buys at 0.5 < 0.8, so selling all 5 units pays.
    ret = SDDP.evaluate(rule; incoming_state = x, child = (2, 1))
    @test ret.outgoing_state[:x] ≈ 0 atol = 1e-6
    # Without a child, θ ≥ 0.5 θ_1 + 0.5 θ_2 values a unit at 1.25 > 0.8, so
    # keep it.
    @test SDDP.evaluate(rule; incoming_state = x).outgoing_state[:x] ≈ 5
    return
end

function test_train_hd_parent()
    # Thermal is chosen after the inflow at stage 1, and before it at stages 2
    # and 3.
    function build()
        return SDDP.LinearPolicyGraph(;
            stages = 3,
            lower_bound = 0.0,
            optimizer = HiGHS.Optimizer,
        ) do sp, t
            @variable(sp, 0 <= x_storage <= 8, SDDP.State, initial_value = 6)
            if t == 1
                @variable(sp, 0 <= u_thermal <= 9)
            else
                @variable(sp, 0 <= u_thermal <= 9, SDDP.HereAndNow)
            end
            @variable(sp, u_hydro >= 0)
            @variable(sp, u_spill >= 0)
            @variable(sp, u_unmet_demand >= 0)
            @variable(sp, w_inflow)
            SDDP.parameterize(ω -> fix(w_inflow, ω), sp, [0.0, 2.0, 4.0])
            @constraint(sp, u_thermal + u_hydro == 9 - u_unmet_demand)
            @constraint(
                sp,
                x_storage.out == x_storage.in - u_hydro - u_spill + w_inflow
            )
            @stageobjective(sp, 50 * u_unmet_demand + 20 * u_thermal)
        end
    end
    model = build()
    @test !SDDP.is_dhd(model[1]) &&
          SDDP.is_dhd(model[2]) &&
          SDDP.is_dhd(model[3])
    det = SDDP.deterministic_equivalent(build(), HiGHS.Optimizer)
    set_silent(det)
    optimize!(det)
    SDDP.train(model; iteration_limit = 30, print_level = 0)
    @test SDDP.calculate_bound(model) ≈ objective_value(det)
    @test _policy_cost(model, [0.0, 2.0, 4.0], 3) ≈ objective_value(det)
    return
end

function test_train_direct_mode()
    model = _simple_hydro(; direct_mode = true)
    @test mode(model[1].dhd.joint) == DIRECT
    SDDP.train(model; iteration_limit = 2, print_level = 0)
    @test SDDP.calculate_bound(model) ≈ 150
    for sim in SDDP.simulate(model, 10)
        w = sim[1][:noise_term]
        @test sum(s[:stage_objective] for s in sim) ≈ 20 * (10 - w)
    end
    return
end

end # module

TestDHDAlgorithm.runtests()
