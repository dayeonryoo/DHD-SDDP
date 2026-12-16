module TestDHDSimulate

using SDDP
using Test
import HiGHS
import Clarabel

module Hydro
include(joinpath(@__DIR__, "..", "..", "examples", "hydro_models.jl"))
end

module Portfolio
include(joinpath(@__DIR__, "..", "..", "examples", "portfolio_models.jl"))
end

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

"Buy u at price 1 at stage 1, sell s back at sell[i] once child i is seen, and
buy the shortfall to 5 at c[i] at child i, with the costs negated if
`sense = :Max` and the net purchase in the expression `net`."
function _child_model(; sell = [0.8, 0.8], c = [0.5, 2.0], sense = :Min)
    k = sense == :Min ? 1 : -1
    return SDDP.MarkovianPolicyGraph(;
        transition_matrices = [ones(1, 1), [0.5 0.5]],
        sense,
        lower_bound = sense == :Min ? 0.0 : -Inf,
        upper_bound = sense == :Min ? Inf : 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, node
        t, i = node
        @variable(sp, x >= 0, SDDP.State, initial_value = 0.0)
        @variable(sp, 0 <= u <= 10, SDDP.HereAndNow)
        if t == 1
            @variable(sp, s >= 0)
            @expression(sp, net, u - s)
            @constraint(sp, x.out == x.in + u - s)
            @stageobjective(sp, k * u)
            SDDP.parameterize_child(sp) do child
                @stageobjective(sp, k * (u - sell[child[2]] * s))
            end
        else
            @expression(sp, net, u)
            @constraint(sp, x.out == x.in + u)
            @constraint(sp, x.in + u >= 5)
            @stageobjective(sp, k * c[i] * u)
        end
    end
end

"Rule for `_child_model`, where θ is the index of the node in its stage."
function _child_rule()
    return SDDP.ConditionalQuadrature(;
        node = (t, i) -> (t, i),
        child_probabilities = (t, i) -> [0.5, 0.5],
        noise_terms = (t, i) -> [nothing],
    )
end

"Rule for the Markovian hydro, where θ is the climate."
function _hydro_rule()
    return SDDP.ConditionalQuadrature(;
        node = (t, m) -> (t, m),
        child_probabilities = (t, m) -> Hydro.MARKOV_TRANSITION[m, :],
        noise_terms = (t, m) -> Hydro.MARKOV_INFLOW[m],
    )
end

"Rule for the portfolio at the log rate y, using the nearest rate node."
function _portfolio_rule(Y, Ω, N)
    return SDDP.ConditionalQuadrature(;
        node = (t, y) -> (t, argmin(abs.(Y[t] .- y))),
        child_probabilities = (t, y) -> Portfolio.conditional_weights(y, t, N),
        noise_terms = (t, y) ->
            [(R = ω, A = Portfolio.money_growth(y)) for ω in Ω],
    )
end

"Realized portfolio noise for the return r at the log rate y."
_portfolio_noise(r, y) = (R = [r], A = Portfolio.money_growth(y))

"Number of variables and constraints in the joint subproblem of each node."
function _counts(model)
    return Dict(
        index => (
            num_variables(node.dhd.joint),
            num_constraints(
                node.dhd.joint;
                count_variable_in_set_constraints = true,
            ),
        ) for (index, node) in model.nodes
    )
end

"Every path of the acyclic graph of `model`, as `(node, noise)` pairs."
function _all_paths(model::SDDP.PolicyGraph{T}) where {T}
    paths = Vector{Tuple{T,Any}}[]
    function visit(children, path)
        for child in children
            node = model[child.term]
            for noise in node.noise_terms
                next_path = vcat(path, [(child.term, noise.term)])
                if isempty(node.children)
                    push!(paths, next_path)
                else
                    visit(node.children, next_path)
                end
            end
        end
        return
    end
    visit(model.root_children, Tuple{T,Any}[])
    return paths
end

"Probability of the `(node, noise)` path in `model`."
function _path_probability(model, path)
    first_node = path[1][1]
    p = only(c.probability for c in model.root_children if c.term == first_node)
    for (k, (index, noise)) in enumerate(path)
        node = model[index]
        p *= only(n.probability for n in node.noise_terms if n.term == noise)
        if k < length(path)
            next_node = path[k+1][1]
            p *= only(
                c.probability for c in node.children if c.term == next_node
            )
        end
    end
    return p
end

function test_lookahead_sees_host_cost()
    for (sense, k) in [(:Min, 1), (:Max, -1)]
        model = _child_model(; sense)
        SDDP.train(model; iteration_limit = 3, print_level = 0)
        # Child 1 buys back at 0.5, so selling at 0.8 pays; child 2 buys at 2.
        for (i, x_out, costs) in [(1, 0.0, [1.0, 2.5]), (2, 5.0, [5.0, 0.0])]
            path = [(1, nothing), (i, nothing)]
            sim = only(
                SDDP.simulate_conditional(
                    model,
                    _child_rule(),
                    [path],
                    [:x, :u, :net],
                ),
            )
            @test [s[:node_index] for s in sim] == [(1, 1), (2, i)]
            @test sim[1][:u] ≈ 5
            @test sim[1][:x].out ≈ x_out atol = 1e-6
            @test [s[:net] for s in sim] ≈ [x_out, 5 - x_out] atol = 1e-6
            @test [s[:stage_objective] for s in sim] ≈ k * costs atol = 1e-6
            @test sim[1][:bellman_term] ≈ k * costs[2] atol = 1e-6
        end
    end
    return
end

function test_child_hook_sees_host()
    # Both children buy back at 2, so only the selling price set by the hook
    # tells them apart.
    model = _child_model(; sell = [3.0, 0.0], c = [2.0, 2.0])
    SDDP.train(model; iteration_limit = 5, print_level = 0)
    simulate_child(i) = only(
        SDDP.simulate_conditional(
            model,
            _child_rule(),
            [[(1, nothing), (i, nothing)]],
            [:x, :u],
        ),
    )
    sim = simulate_child(1)
    @test sim[1][:u] ≈ 10
    @test sim[1][:x].out ≈ 0 atol = 1e-6
    @test [s[:stage_objective] for s in sim] ≈ [-20.0, 10.0] atol = 1e-6
    sim = simulate_child(2)
    @test sim[1][:x].out >= 5 - 1e-6
    @test [s[:stage_objective] for s in sim] ≈ [10.0, 0.0] atol = 1e-6
    return
end

function test_records()
    model = Hydro.markovian_hydro_dhd()
    SDDP.train(model; iteration_limit = 10, print_level = 0)
    path = [(1, 1.0), (2, 3.0), (2, 4.0)]
    sim = only(
        SDDP.simulate_conditional(
            model,
            _hydro_rule(),
            [path],
            [:x_storage, :u_thermal],
        ),
    )
    keys_needed = [
        :node_index,
        :markov_state,
        :noise_term,
        :stage_objective,
        :bellman_term,
        :x_storage,
        :u_thermal,
    ]
    for (t, s) in enumerate(sim)
        @test all(haskey(s, key) for key in keys_needed)
        @test s[:node_index] == (t, path[t][1])
        @test s[:markov_state] == path[t][1]
        @test s[:noise_term] == path[t][2]
    end
    @test sim[1][:x_storage].in == Hydro.SIMPLE_STORAGE_0
    for t in 1:length(sim)-1
        @test sim[t+1][:x_storage].in ≈ sim[t][:x_storage].out
    end
    @test sim[end][:bellman_term] ≈ 0 atol = 1e-9
    sim = only(
        SDDP.simulate_conditional(
            model,
            _hydro_rule(),
            [path],
            [:x_storage];
            incoming_state = Dict("x_storage" => 2.0),
        ),
    )
    @test sim[1][:x_storage].in == 2.0
    return
end

function test_bellman_term_is_lookahead_value()
    model = Hydro.markovian_hydro_dhd()
    SDDP.train(model; iteration_limit = 5, print_level = 0)
    rule = _hydro_rule()
    paths = [
        [(1, 1.0), (1, 2.0), (2, 3.0)],
        [(2, 4.0), (1, 1.0), (1, 2.0)],
    ]
    for sim in SDDP.simulate_conditional(model, rule, paths, [:x_storage])
        for t in 1:length(sim)-1
            m = sim[t+1][:markov_state]
            host = model[sim[t+1][:node_index]]
            joint = SDDP.solve_joint_subproblem(
                model,
                host,
                Dict(:x_storage => sim[t][:x_storage].out);
                duality_handler = nothing,
                child_probabilities = isempty(host.children) ? nothing :
                                      rule.child_probabilities(t + 1, m),
                noise_terms = rule.noise_terms(t + 1, m),
            )
            @test sim[t][:bellman_term] ≈ joint.objective rtol = 1e-6
        end
    end
    return
end

"Value of the joint subproblem of each node at the storage 4."
function _joint_values(model)
    return Dict(
        index => SDDP.solve_joint_subproblem(
            model,
            node,
            Dict(:x_storage => 4.0);
            duality_handler = nothing,
        ).objective for (index, node) in model.nodes
    )
end

function test_joint_restored()
    model = Hydro.markovian_hydro_dhd()
    SDDP.train(model; iteration_limit = 5, print_level = 0)
    # Child probabilities and inflows away from the trained ones.
    rule = SDDP.ConditionalQuadrature(;
        node = (t, m) -> (t, m),
        child_probabilities = (t, m) -> [0.95, 0.05],
        noise_terms = (t, m) -> 0.5 .* Hydro.MARKOV_INFLOW[m],
    )
    counts, objectives = _counts(model), _joint_values(model)
    function check_restored()
        @test _counts(model) == counts
        new = _joint_values(model)
        @test all(isapprox(new[i], v; atol = 1e-8) for (i, v) in objectives)
        return
    end
    SDDP.simulate_conditional(model, rule, [[(1, 1.0), (2, 1.5), (2, 2.0)]])
    check_restored()
    # Storage cannot stay non-negative after an inflow of -100 at stage 2.
    @test_throws(
        "Unable to solve the joint subproblem of node (3, 1).\n\n" *
        "  Termination status : INFEASIBLE\n",
        SDDP.simulate_conditional(
            model,
            rule,
            [[(1, 1.0), (1, -100.0), (1, 1.0)]],
        ),
    )
    for filename in (
        "model_infeasible_node_(3, 1).cuts.json",
        "joint_subproblem_(3, 1).mof.json",
    )
        @test isfile(filename)
        rm(filename)
    end
    check_restored()
    bound = SDDP.calculate_bound(model)
    SDDP.train(
        model;
        iteration_limit = 1,
        print_level = 0,
        add_to_existing_cuts = true,
    )
    @test SDDP.calculate_bound(model) >= bound - 1e-6
    return
end

function test_errors()
    model = Hydro.markovian_hydro_dhd()
    rule = _hydro_rule()
    path = [(1, 1.0), (1, 1.0), (1, 1.0)]
    simulate_path(rule, path) = SDDP.simulate_conditional(model, rule, [path])
    function rule_with(;
        node = rule.node,
        child_probabilities = rule.child_probabilities,
        noise_terms = rule.noise_terms,
    )
        return SDDP.ConditionalQuadrature(;
            node,
            child_probabilities,
            noise_terms,
        )
    end
    @test_throws ErrorException("The path is empty.") simulate_path(rule, [])
    @test_throws(
        ErrorException("The path ends at node (2, 1), which is not a leaf."),
        simulate_path(rule, path[1:2]),
    )
    @test_throws(
        ErrorException("Node (5, 1) does not exist."),
        simulate_path(rule_with(; node = (t, m) -> (5, m)), path),
    )
    @test_throws(
        ErrorException("Node (2, 1) is not a child of the root node."),
        simulate_path(rule_with(; node = (t, m) -> (t + 1, m)), path),
    )
    @test_throws(
        ErrorException("Node (3, 1) is not a child of node (1, 1)."),
        simulate_path(rule_with(; node = (t, m) -> (t == 1 ? 1 : 3, m)), path),
    )
    @test_throws(
        ErrorException("Expected one probability for each of the 2 children."),
        simulate_path(rule_with(; child_probabilities = (t, m) -> [1.0]), path),
    )
    @test_throws(
        ErrorException(
            "Expected 2 noise terms, one per noise term of the node, but got 1.",
        ),
        simulate_path(rule_with(; noise_terms = (t, m) -> [1.0]), path),
    )
    @test_throws(
        ErrorException(
            "No variable named y exists in the subproblem of node (1, 1).",
        ),
        SDDP.simulate_conditional(model, rule, [path], [:y]),
    )
    hd = SDDP.LinearPolicyGraph(;
        stages = 2,
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, _
        @variable(sp, x >= 0, SDDP.State, initial_value = 0.0)
        @stageobjective(sp, x.out)
    end
    hd_rule = SDDP.ConditionalQuadrature(;
        node = (t, θ) -> t,
        child_probabilities = (t, θ) -> [1.0],
        noise_terms = (t, θ) -> [nothing],
    )
    @test_throws(
        ErrorException(
            "`SDDP.simulate_conditional` needs DHD nodes, but node 1 has no here-and-now variables.",
        ),
        SDDP.simulate_conditional(hd, hd_rule, [[(0, nothing), (0, nothing)]]),
    )
    return
end

function test_one_stage()
    # Buy u at 1 before the demand d, and the shortfall at 3 after it.
    model = SDDP.LinearPolicyGraph(;
        stages = 1,
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, _
        @variable(sp, x >= 0, SDDP.State, initial_value = 0.0)
        @variable(sp, 0 <= u <= 10, SDDP.HereAndNow)
        @variable(sp, shortfall >= 0)
        @variable(sp, d)
        SDDP.parameterize(ω -> fix(d, ω), sp, [2.0, 4.0])
        @constraint(sp, x.out == x.in + u + shortfall - d)
        @stageobjective(sp, u + 3 * shortfall)
    end
    # Demands of 1 and 3 replace the trained 2 and 4, so u is 3, not 4.
    rule = SDDP.ConditionalQuadrature(;
        node = (t, θ) -> 1,
        child_probabilities = (t, θ) -> Float64[],
        noise_terms = (t, θ) -> [1.0, 3.0],
    )
    path = [(nothing, 2.0)]
    sim = only(SDDP.simulate_conditional(model, rule, [path], [:u, :x]))
    @test sim[1][:u] ≈ 3
    @test sim[1][:x].out ≈ 1
    @test sim[1][:stage_objective] ≈ 3
    @test sim[1][:bellman_term] ≈ 0 atol = 1e-9
    return
end

function test_portfolio_last_stage_off_grid()
    T, N, M = 2, 3, 5
    rates = Portfolio.tauchen_hussey(T, N)
    Y, _ = rates
    Ω, P = Portfolio.gbm_returns(M)
    model = Portfolio.portfolio_markov_dhd(;
        T,
        N,
        M,
        rates,
        returns = (Ω, P),
        tangents = nothing,
        optimizer = Clarabel.Optimizer,
    )
    ρ, y1 = Portfolio.RHO, only(Y[1])
    r1, r2 = 0.05, -0.03
    rule = _portfolio_rule(Y, Ω, N)
    # Off the grid between two nodes and beyond the last one.
    for y2 in ((Y[2][1] + Y[2][2]) / 2, Y[2][end] + 0.3)
        path = [(y1, _portfolio_noise(r1, y1)), (y2, _portfolio_noise(r2, y2))]
        sim = only(SDDP.simulate_conditional(model, rule, [path], [:x, :u]))
        A1, A2 = Portfolio.money_growth(y1), Portfolio.money_growth(y2)
        x0, u1 = Portfolio.WEALTH_0, only(sim[1][:u])
        X1 = A1 * x0 + (1 + r1 - A1) * u1
        @test sim[1][:x].out ≈ X1 rtol = 1e-6
        # The last stage is a one-period problem at the growth factor A2.
        c, U = Portfolio.one_period_optimum([1 .+ R .- A2 for R in Ω], P)
        @test sim[1][:bellman_term] ≈ c * exp(-ρ * A2 * X1) / ρ rtol = 1e-6
        @test only(sim[2][:u]) ≈ only(U) rtol = 1e-3
        X2 = A2 * X1 + (1 + r2 - A2) * only(sim[2][:u])
        @test sim[2][:x].out ≈ X2 rtol = 1e-6
        @test sim[2][:stage_objective] ≈ exp(-ρ * X2) / ρ rtol = 1e-6
    end
    return
end

function test_portfolio_matches_joint_solves()
    T, N, M = 3, 3, 3
    rates = Portfolio.tauchen_hussey(T, N)
    Y, _ = rates
    Ω, P = Portfolio.gbm_returns(M)
    model = Portfolio.portfolio_markov_dhd(;
        T,
        N,
        M,
        rates,
        returns = (Ω, P),
        tangents = nothing,
        optimizer = Clarabel.Optimizer,
    )
    SDDP.train(model; iteration_limit = 30, print_level = 0)
    rule = _portfolio_rule(Y, Ω, N)
    y = [only(Y[1]), (Y[2][1] + Y[2][2]) / 2, Y[3][3] + 0.2]
    r = [0.04, -0.02, 0.03]
    path = [(y[t], _portfolio_noise(r[t], y[t])) for t in 1:T]
    sim = only(SDDP.simulate_conditional(model, rule, [path], [:x, :u]))
    for t in 1:T
        A = Portfolio.money_growth(y[t])
        # The realized recourse moves wealth with the realized return and rate.
        x, u = sim[t][:x], only(sim[t][:u])
        @test x.out ≈ A * x.in + (1 + r[t] - A) * u rtol = 1e-6
    end
    for t in 1:T-1
        host = model[sim[t+1][:node_index]]
        joint = SDDP.solve_joint_subproblem(
            model,
            host,
            Dict(:x => sim[t][:x].out);
            duality_handler = nothing,
            child_probabilities = isempty(host.children) ? nothing :
                                  rule.child_probabilities(t + 1, y[t+1]),
            noise_terms = rule.noise_terms(t + 1, y[t+1]),
        )
        @test sim[t][:bellman_term] ≈ joint.objective rtol = 1e-6
        u = only(values(joint.here_and_now))
        @test only(sim[t+1][:u]) ≈ u atol = 1e-3
    end
    # The last stage is a one-period problem at the off-grid rate, whose
    # holdings differ from those at the nearest grid rate.
    holdings = map((y[T], Y[T][3])) do z
        A = Portfolio.money_growth(z)
        _, U = Portfolio.one_period_optimum([1 .+ R .- A for R in Ω], P)
        return only(U)
    end
    @test only(sim[T][:u]) ≈ holdings[1] rtol = 1e-3
    @test !isapprox(holdings[1], holdings[2]; rtol = 1e-2)
    return
end

function test_markovian_hydro_grid_paths_optimal()
    det = SDDP.deterministic_equivalent(
        Hydro.markovian_hydro_split(),
        HiGHS.Optimizer,
    )
    set_silent(det)
    optimize!(det)
    exact = objective_value(det)
    for refine_at_similar_nodes in (true, false)
        model = Hydro.markovian_hydro_dhd()
        SDDP.train(
            model;
            iteration_limit = 30,
            print_level = 0,
            refine_at_similar_nodes,
        )
        paths = _all_paths(model)
        sims = SDDP.simulate_conditional(
            model,
            _hydro_rule(),
            [[(index[2], noise) for (index, noise) in p] for p in paths],
        )
        cost = sum(
            _path_probability(model, p) * sum(s[:stage_objective] for s in sim)
            for (p, sim) in zip(paths, sims)
        )
        @test cost ≈ exact rtol = 1e-6
    end
    return
end

end # module

TestDHDSimulate.runtests()
