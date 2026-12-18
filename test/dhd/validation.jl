module TestDHDValidation

using SDDP
using Test
import HiGHS
import Clarabel
import Random

module Hydro
include(joinpath(@__DIR__, "..", "..", "examples", "hydro_models.jl"))
end

module Batteries
include(joinpath(@__DIR__, "..", "..", "examples", "batteries_models.jl"))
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

"Exact optimum of `model` from its deterministic equivalent."
function _exact(model; optimizer = HiGHS.Optimizer)
    det = SDDP.deterministic_equivalent(model, optimizer)
    set_silent(det)
    optimize!(det)
    return objective_value(det)
end

"Expected cost of the policy in `model` over every path of its acyclic graph."
function _policy_cost(model::SDDP.PolicyGraph{T}) where {T}
    return _path_cost(model, model.root_children, Tuple{T,Any}[], 1.0)
end

"Expected cost of the paths that continue `path`, which has `probability`."
function _path_cost(model, children, path, probability)
    total = 0.0
    for child in children
        node = model[child.term]
        for noise in node.noise_terms
            p = probability * child.probability * noise.probability
            next_path = vcat(path, [(child.term, noise.term)])
            if isempty(node.children)
                scheme = SDDP.Historical(next_path)
                sim = only(SDDP.simulate(model, 1; sampling_scheme = scheme))
                total += p * sum(s[:stage_objective] for s in sim)
            else
                total += _path_cost(model, node.children, next_path, p)
            end
        end
    end
    return total
end

"Check that `dhd()` matches `reference()` and that training finds the optimum."
function _validate(
    dhd,
    reference;
    iteration_limit,
    optimizer = HiGHS.Optimizer,
    kwargs...,
)
    exact = _exact(reference(); optimizer)
    @test _exact(dhd(); optimizer) ≈ exact rtol = 1e-6
    model = dhd()
    SDDP.train(model; iteration_limit, print_level = 0, kwargs...)
    @test SDDP.calculate_bound(model) ≈ exact rtol = 1e-6
    @test _policy_cost(model) ≈ exact rtol = 1e-6
    return exact
end

"Every sequence of noise terms over T stages, as `(node, noise)` pairs."
function _all_paths(Ω, T)
    return vec([
        collect(enumerate(ω)) for ω in Iterators.product(fill(Ω, T)...)
    ])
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

function test_simple_hydro()
    exact = _validate(
        () -> Hydro.simple_hydro_dhd(),
        () -> Hydro.simple_hydro_dh_aug();
        iteration_limit = 10,
    )
    @test exact ≈ 410 # Documented optimum from the tutorial.
    return
end

function test_seasonal_hydro()
    years = 2
    _validate(
        () -> Hydro.seasonal_hydro_dhd(; years),
        () -> Hydro.seasonal_hydro_dh_aug(; years);
        iteration_limit = 150,
    )
    return
end

function test_batteries()
    T, Ω = 6, [-4.0, 0.0, 4.0]
    _validate(
        () -> Batteries.batteries_dhd(; T, Ω),
        () -> Batteries.batteries_dh_aug(; T, Ω);
        iteration_limit = 300,
    )
    return
end

function _markovian_hydro_split_optimum()
    det = SDDP.deterministic_equivalent(
        Hydro.markovian_hydro_split(),
        HiGHS.Optimizer,
    )
    set_silent(det)
    optimize!(det)
    return objective_value(det)
end

function test_markovian_hydro()
    # Train with and without sharing cuts between with the same children;
    # by default, cut sharing is on.
    for refine_at_similar_nodes in (true, false)
        exact = _validate(
            () -> Hydro.markovian_hydro_dhd(),
            () -> Hydro.markovian_hydro_split();
            iteration_limit = 30,
            refine_at_similar_nodes,
        )
        @test exact ≈ _markovian_hydro_split_optimum()
    end
    return
end

function test_markovian_hydro_cut_sharing()
    # Shared cuts give every node of a stage its exact cut in one iteration.
    model = Hydro.markovian_hydro_dhd()
    SDDP.train(model; iteration_limit = 1, print_level = 0)
    @test SDDP.calculate_bound(model) ≈ _markovian_hydro_split_optimum() rtol =
        1e-6
    return
end

function test_markovian_hydro_realized_child()
    Random.seed!(1)
    model = Hydro.markovian_hydro_dhd()
    sampler = SDDP.RealizedChildSampler()
    SDDP.train(
        model;
        iteration_limit = 1,
        print_level = 0,
        backward_sampling_scheme = sampler,
    )
    # One iteration gives each stage one cut, on the realized child, and both
    # nodes of the stage share it.
    for t in 1:2
        V_1, V_2 = (model[(t, m)].bellman_function.local_thetas for m in 1:2)
        @test sort(length.(getfield.(V_1, :cuts))) == [0, 1]
        j = findfirst(V -> !isempty(V.cuts), V_1)
        @test isempty(V_2[3-j].cuts)
        cut_1, cut_2 = only(V_1[j].cuts), only(V_2[j].cuts)
        @test cut_1.intercept ≈ cut_2.intercept
        @test cut_1.coefficients[:x_storage] ≈ cut_2.coefficients[:x_storage]
    end
    SDDP.train(
        model;
        iteration_limit = 30,
        print_level = 0,
        backward_sampling_scheme = sampler,
        add_to_existing_cuts = true,
    )
    @test SDDP.calculate_bound(model) ≈ _markovian_hydro_split_optimum() rtol =
        1e-6
    return
end

function test_portfolio_quadrature()
    # Probabilities sum to one and mean return matches exp(μ Δt) - 1.
    Ω, P = Portfolio.gbm_returns(10)
    μ, Δt = only(Portfolio.MU), Portfolio.DT
    @test sum(P) ≈ 1
    @test sum(P .* first.(Ω)) ≈ exp(μ * Δt) - 1 rtol = 1e-10
    # No arbitrage.
    Ω, _ = Portfolio.gbm_returns(2)
    @test minimum(first.(Ω)) < 0 < maximum(first.(Ω))
    # Log-returns of two correlated assets have the exact mean and covariance.
    μ, σ, C = [0.08, 0.05], [0.2, 0.15], [1 0.5; 0.5 1]
    Ω, P = Portfolio.gbm_returns(3; μ, σ, C)
    Y = [log.(1 .+ R) for R in Ω]
    ȳ = sum(P .* Y)
    cov = sum(P[k] * (Y[k] - ȳ) * (Y[k] - ȳ)' for k in eachindex(P))
    @test length(Ω) == 9
    @test ȳ ≈ (μ .- σ .^ 2 ./ 2) .* Δt atol = 1e-12
    @test cov ≈ Δt .* σ .* C .* σ' atol = 1e-12
end

function test_portfolio_one_period_references()
    ρ, U_MAX = Portfolio.RHO, Portfolio.U_MAX
    # Newton matches the closed form for two equally likely returns.
    Ω, P = Portfolio.gbm_returns(2)
    R_m, R_p = only.(Ω)
    _, U = Portfolio.one_period_optimum(Ω, P)
    @test only(U) ≈ log(-R_p / R_m) / (ρ * (R_p - R_m)) rtol = 1e-10
    # Newton's minimum matches a fine grid search, and investing beats U = 0.
    Ω, P = Portfolio.gbm_returns(5)
    m, U = Portfolio.one_period_optimum(Ω, P)
    f(U) = sum(p * exp(-ρ * only(R) * U) for (R, p) in zip(Ω, P))
    grid = range(-U_MAX, U_MAX; length = 400_001)
    @test minimum(f, grid) ≈ m rtol = 1e-8
    @test m < 1
    # Two correlated assets: Newton's minimizer is stable.
    Ω2, P2 = Portfolio.gbm_returns(
        3;
        μ = [0.08, 0.05],
        σ = [0.2, 0.15],
        C = [1 0.5; 0.5 1],
    )
    m2, U2 = Portfolio.one_period_optimum(Ω2, P2)
    f2(U) = sum(p * exp(-ρ * (R' * U)) for (R, p) in zip(Ω2, P2))
    @test all(
        f2(U2 + d) >= m2 for d in ([1e-3, 0], [-1e-3, 0], [0, 1e-3], [0, -1e-3])
    )
    # The tangent loss lies below exp(ρ u) / ρ and touches it at each tangent
    # point.
    @test all(
        Portfolio.tangent_loss(u) <= exp(ρ * u) / ρ + 1e-12 for u in -3:0.01:3
    )
    @test all(
        Portfolio.tangent_loss(a) ≈ exp(ρ * a) / ρ for a in Portfolio.TANGENTS
    )
    for X in -1.0:0.5:1.0
        v, U_lp = Portfolio.one_period_lp_optimum(Ω, P, X)
        f_lp(U) = sum(
            p * Portfolio.tangent_loss(-X - only(R) * U) for
            (R, p) in zip(Ω, P)
        )
        # The breakpoint minimum is exact, so a grid can only match it from
        # above.
        @test f_lp(U_lp) ≈ v
        @test minimum(f_lp, grid) >= v - 1e-12
        @test minimum(f_lp, grid) ≈ v atol = 1e-4
        # The tangent loss is below the exponential loss, so its optimum is too.
        @test v <= m * exp(-ρ * X) / ρ
    end
    return
end

function test_portfolio_lp_last_node()
    # With T = 1, the joint subproblem is the whole one-period problem, with no
    # cuts.
    Ω, P = Portfolio.gbm_returns(5)
    model = Portfolio.portfolio_dhd(; T = 1, returns = (Ω, P))
    node = model[1]
    @test length(node.dhd.recourse_copies) == length(Ω)
    v(X) = first(Portfolio.one_period_lp_optimum(Ω, P, X))
    for X in -1.0:0.5:1.0
        joint = SDDP.solve_joint_subproblem(
            model,
            node,
            Dict(:x => X);
            duality_handler = SDDP.ContinuousConicDuality(),
        )
        # The joint value is the exact one-period minimum.
        @test joint.objective ≈ v(X) rtol = 1e-8
        # The commited holding attains that minimum.
        u = only(values(joint.here_and_now)) # Might not be unique here.
        f_lp(U) = sum(
            p * Portfolio.tangent_loss(-X - only(R) * U) for
            (R, p) in zip(Ω, P)
        )
        @test f_lp(u) ≈ v(X) rtol = 1e-8
        @test abs(u) < Portfolio.U_MAX
        # The dual of x.in lies between the left and right slopes of v, i.e.
        # subgradient.
        h = 1e-6
        @test (v(X) - v(X - h)) / h - 1e-6 <=
              joint.duals[:x] <=
              (v(X + h) - v(X)) / h + 1e-6
    end
    @test SDDP.calculate_bound(model) ≈ v(Portfolio.WEALTH_0) rtol = 1e-8
    return
end

function test_portfolio_lp_dh_aug()
    Ω, P = Portfolio.gbm_returns(5)
    optima = Float64[]
    for T in 1:3
        dhd = _exact(Portfolio.portfolio_dhd(; T, returns = (Ω, P)))
        dh_aug = _exact(Portfolio.portfolio_dh_aug(; T, returns = (Ω, P)))
        @test dhd ≈ dh_aug rtol = 1e-6
        push!(optima, dhd)
    end
    # With one period, both match the breakpoint reference.
    @test optima[1] ≈
          first(Portfolio.one_period_lp_optimum(Ω, P, Portfolio.WEALTH_0))
    # More periods can never hurt.
    @test optima[3] <= optima[2] <= optima[1]
    return
end

function test_portfolio_lp()
    T, n = 3, 3
    _validate(
        () -> Portfolio.portfolio_dhd(; T, n),
        () -> Portfolio.portfolio_dh_aug(; T, n);
        iteration_limit = 200,
    )
    return
end

function test_portfolio_lp_below_exp()
    T, n = 3, 5
    Ω, P = Portfolio.gbm_returns(n)
    m, _ = Portfolio.one_period_optimum(Ω, P)
    exp_value = Portfolio.exact_value(T, m)
    # Each tangent set contains the previous one, so the tangent loss can only
    # rise.
    tangent_sets = [Portfolio.TANGENTS, collect(-3:0.25:3), collect(-3:0.05:3)]
    optima = [
        # Deterministic equivalent of DHD model.
        _exact(Portfolio.portfolio_dhd(; T, returns = (Ω, P), tangents)) for
        tangents in tangent_sets
    ]
    @test optima[1] <= optima[2] <= optima[3]
    @test optima[3] <= exp_value # Tangents are upper bounded by exact function.
    @test optima[3] ≈ exp_value rtol = 1e-3 # Close enough with fine tangents.
    return
end

function test_portfolio_exp_last_node()
    # With T = 1, the joint subproblem is the whole one-period problem, with no
    # cuts.
    Ω, P = Portfolio.gbm_returns(5)
    model = Portfolio.portfolio_dhd(;
        T = 1,
        returns = (Ω, P),
        tangents = nothing,
        optimizer = Clarabel.Optimizer,
        # Clarabel has limited accuracy so rtol below are large.
    )
    node = model[1]
    m, U = Portfolio.one_period_optimum(Ω, P)
    for X in -1.0:0.5:1.0
        joint = SDDP.solve_joint_subproblem(
            model,
            node,
            Dict(:x => X);
            duality_handler = SDDP.ContinuousConicDuality(),
        )
        v = Portfolio.exact_value(1, m; w = X)
        # The joint value is the exact one-period minimum.
        @test joint.objective ≈ v rtol = 1e-6
        # The commited holding is the same for every wealth.
        @test only(values(joint.here_and_now)) ≈ only(U) rtol = 1e-3
        # The dual of x.in is the slope of m exp(-ρ X) / ρ.
        @test joint.duals[:x] ≈ -Portfolio.RHO * v rtol = 1e-4
    end
    @test SDDP.calculate_bound(model) ≈ Portfolio.exact_value(1, m) rtol = 1e-6
    return
end

function test_portfolio_exp_deterministic_equivalent()
    Ω, P = Portfolio.gbm_returns(5)
    m, _ = Portfolio.one_period_optimum(Ω, P)
    for T in 1:3, build in (Portfolio.portfolio_dhd, Portfolio.portfolio_dh_aug)
        model = build(; T, returns = (Ω, P), tangents = nothing)
        @test _exact(model; optimizer = Clarabel.Optimizer) ≈
              Portfolio.exact_value(T, m) rtol = 1e-6
    end
    return
end

function test_portfolio_exp_train_default_sampling()
    T = 3
    Ω, P = Portfolio.gbm_returns(5)
    m, _ = Portfolio.one_period_optimum(Ω, P)
    exact = Portfolio.exact_value(T, m)
    model = Portfolio.portfolio_dhd(;
        T,
        returns = (Ω, P),
        tangents = nothing,
        optimizer = Clarabel.Optimizer,
    )
    SDDP.train(model; iteration_limit = 50, print_level = 0)
    # Every node's cost-to-go lies below the closed form.
    for t in 1:T, X in -1.0:0.5:1.0
        joint = SDDP.solve_joint_subproblem(
            model,
            model[t],
            Dict(:x => X);
            duality_handler = nothing,
        )
        @test joint.objective <=
              Portfolio.exact_value(T - t + 1, m; w = X) * (1 + 1e-6)
    end
    # The bound cannot exceed the optimum, and no policy can beat it.
    bound, cost = SDDP.calculate_bound(model), _policy_cost(model)
    @test bound <= exact * (1 + 1e-6)
    @test cost >= exact * (1 + 1e-6)
    # Training has made progress although random paths rarely reach the tails.
    @test bound ≈ exact rtol = 1e-2
    return
end

function test_portfolio_exp_train_historical_sampling()
    T, n = 3, 3
    Ω, P = Portfolio.gbm_returns(n)
    m, _ = Portfolio.one_period_optimum(Ω, P)
    # Forward pass goes through every path for better accuracy.
    paths = _all_paths(Ω, T)
    kwargs = (;
        T,
        returns = (Ω, P),
        tangents = nothing,
        optimizer = Clarabel.Optimizer,
    )
    exact = _validate(
        () -> Portfolio.portfolio_dhd(; kwargs...),
        () -> Portfolio.portfolio_dh_aug(; kwargs...);
        iteration_limit = 5 * length(paths),
        optimizer = Clarabel.Optimizer,
        sampling_scheme = SDDP.Historical(paths),
    )
    @test exact ≈ Portfolio.exact_value(T, m) rtol = 1e-6
    return
end

function test_portfolio_two_assets()
    T = 2
    returns = Portfolio.gbm_returns(
        3;
        μ = [0.08, 0.05],
        σ = [0.2, 0.15],
        C = [1.0 0.5; 0.5 1.0],
    )
    # Tangent loss: training finds the DH-aug optimum.
    _validate(
        () -> Portfolio.portfolio_dhd(; T, returns),
        () -> Portfolio.portfolio_dh_aug(; T, returns);
        iteration_limit = 300,
    )
    # Exponential_loss: trainig finds the DH-aug optimum, which is Newton's
    # closed form.
    m, _ = Portfolio.one_period_optimum(returns...)
    paths = _all_paths(first(returns), T)
    kwargs = (; T, returns, tangents = nothing, optimizer = Clarabel.Optimizer)
    exact = _validate(
        () -> Portfolio.portfolio_dhd(; kwargs...),
        () -> Portfolio.portfolio_dh_aug(; kwargs...);
        iteration_limit = 2 * length(paths),
        optimizer = Clarabel.Optimizer,
        sampling_scheme = SDDP.Historical(paths),
    )
    @test exact ≈ Portfolio.exact_value(T, m) rtol = 1e-6
    return
end

function test_portfolio_out_of_sample()
    # Recourse solve uses the observed (might be out-of-sample) noise.
    T, n = 3, 3
    μ, σ, Δt = only(Portfolio.MU), only(Portfolio.SIGMA), Portfolio.DT
    Ω, _ = Portfolio.gbm_returns(n)
    model = Portfolio.portfolio_dhd(; T, n) # Using tangent loss.
    exact = _exact(model)
    # 100 continuous lognormal returns per node, drawn once.
    function lognormal_sampler()
        return SDDP.OutOfSampleMonteCarlo(
            model;
            use_insample_transition = true,
        ) do node
            return [
                SDDP.Noise(
                    [exp((μ - σ^2 / 2) * Δt + σ * sqrt(Δt) * randn()) - 1],
                    0.01, # Probability.
                ) for _ in 1:100
            ]
        end
    end
    # Forward passes on out-of-sample returns still give valid cuts because
    # the backward pass still always uses the in-sample copies.
    SDDP.train(
        model;
        iteration_limit = 100,
        print_level = 0,
        sampling_scheme = lognormal_sampler(),
    )
    bound = SDDP.calculate_bound(model)
    @test bound <= exact * (1 + 1e-6)
    @test bound ≈ exact rtol = 1e-2
    for t in 1:T, X in -1.0:0.5:1.0
        joint = SDDP.solve_joint_subproblem(
            model,
            model[t],
            Dict(:x => X);
            duality_handler = nothing,
        )
        V = _exact(Portfolio.portfolio_dhd(; T = T - t + 1, n, w = X))
        @test joint.objective <= V * (1 + 1e-6)
    end
    # Simulate the policy on fresh returns that no joint subproblem has seen.
    sims = SDDP.simulate(
        model,
        20,
        [:x, :u];
        sampling_scheme = lognormal_sampler(),
    )
    for sim in sims
        for s in sim
            R, u, x = only(s[:noise_term]), only(s[:u]), s[:x]
            @test s[:noise_term] ∉ Ω
            # The holding is the joint decision at x.in, made before R is seen.
            joint = SDDP.solve_joint_subproblem(
                model,
                model[s[:node_index]],
                Dict(:x => x.in);
                duality_handler = nothing,
            )
            @test u ≈ only(values(joint.here_and_now)) atol = 1e-9
            # The recourse moves wealth with the realized return.
            @test x.out ≈ x.in + R * u atol = 1e-9
        end
        # The terminal cost is the loss at the realized final wealth.
        x_T = sim[end][:x].out
        @test sim[end][:stage_objective] ≈ Portfolio.tangent_loss(-x_T) atol =
            1e-9
    end
    return
end

"Train the exponential-loss portfolio and read its cuts into a new model."
function _cut_file_models(T)
    Ω, P = Portfolio.gbm_returns(5)
    build() = Portfolio.portfolio_dhd(;
        T,
        returns = (Ω, P),
        tangents = nothing,
        optimizer = Clarabel.Optimizer,
    )
    model = build()
    Random.seed!(1)
    # 20 iterations leave some cuts inactive at node 1.
    SDDP.train(model; iteration_limit = 20, print_level = 0)
    filename = tempname()
    SDDP.write_cuts_to_file(model, filename)
    new_model = build()
    SDDP.read_cuts_from_file(new_model, filename)
    rm(filename)
    return model, new_model
end

function test_portfolio_exp_cut_file_round_trip()
    T = 3
    model, new_model = _cut_file_models(T)
    # Objective of the joint subproblem at node t of model m from wealth X.
    function joint_objective(m, t, X)
        joint = SDDP.solve_joint_subproblem(
            m,
            m[t],
            Dict(:x => X);
            duality_handler = nothing,
        )
        return joint.objective
    end
    for t in 1:T
        V = model[t].bellman_function.global_theta
        new_V = new_model[t].bellman_function.global_theta
        @test length(new_V.cuts) == length(V.cuts) # All cuts.
        @test length(new_model[t].dhd.cut_constraints) == # Active cuts.
              length(model[t].dhd.cut_constraints)
        for X in -1.0:0.5:1.0
            @test joint_objective(new_model, t, X) ≈
                  joint_objective(model, t, X) rtol = 1e-6
        end
    end
    @test SDDP.calculate_bound(new_model) ≈ SDDP.calculate_bound(model) rtol =
        1e-6
    return
end

function test_portfolio_exp_continue_from_cut_file()
    model, new_model = _cut_file_models(3)
    loaded_bound = SDDP.calculate_bound(new_model)
    # The same seed makes both models sample the same paths.
    Random.seed!(2)
    SDDP.train( # Continuing the previously trained model.
        model;
        iteration_limit = 30,
        print_level = 0,
        add_to_existing_cuts = true,
    )
    Random.seed!(2)
    SDDP.train( # Training a fresh model with loaded cuts.
        new_model;
        iteration_limit = 30,
        print_level = 0,
    )
    log = model.most_recent_training_results.log
    new_log = new_model.most_recent_training_results.log
    for (l, new_l) in zip(log, new_log)
        @test new_l.bound ≈ l.bound rtol = 1e-6
    end
    # Training starts from the loaded cuts, not from scratch.
    @test new_log[1].bound >= loaded_bound * (1 - 1e-6)
    return
end

function test_portfolio_markov_tauchen_hussey()
    T, N = 4, 5
    y0, μ = Portfolio.RATE_Y0, Portfolio.RATE_MU
    a, σ = Portfolio.RATE_A, Portfolio.RATE_SIGMA
    Y, transitions = Portfolio.tauchen_hussey(T, N)
    _, λ = Portfolio.gausshermite(N)
    w = λ ./ sqrt(π)
    @test length(Y) == length(transitions) == T
    @test Y[1] == [y0]
    # Rows sum to one, and the first move from y0 has the GH weights.
    @test all(sum(P; dims = 2) ≈ ones(size(P, 1)) for P in transitions)
    @test vec(transitions[2]) ≈ w rtol = 1e-12
    # The weighted nodes have the mean and variance of the marginal of y.
    for t in 2:T
        m = μ + a^(t - 1) * (y0 - μ)
        v = σ^2 * (1 - a^(2 * (t - 1))) / (1 - a^2)
        @test sum(w .* Y[t]) ≈ m rtol = 1e-12
        @test sum(w .* (Y[t] .- m) .^ 2) ≈ v rtol = 1e-10
    end
    # With many nodes, the conditional mean is that of the AR(1).
    Y, transitions = Portfolio.tauchen_hussey(3, 21)
    for j in (6, 11, 16)
        @test sum(transitions[3][j, :] .* Y[3]) ≈ μ + a * (Y[2][j] - μ) rtol =
            1e-8
    end
    # With a = 0, y is i.i.d. and every row is the weights.
    _, transitions = Portfolio.tauchen_hussey(T, N; a = 0.0)
    @test all(P[j, :] ≈ w for P in transitions[2:end] for j in 1:size(P, 1))
    # With one node, the rate path is the deterministic mean.
    Y, transitions = Portfolio.tauchen_hussey(T, 1)
    @test only.(Y) ≈ [μ + a^(t - 1) * (y0 - μ) for t in 1:T]
    @test all(only(P) == 1.0 for P in transitions)
    return
end

function test_portfolio_markov_deterministic_rate()
    # With one rate node per stage, the optimum has a closed form for any T.
    T, M = 3, 5
    returns = Portfolio.gbm_returns(M)
    rates = Portfolio.tauchen_hussey(T, 1)
    A = [Portfolio.money_growth(only(y)) for y in first(rates)]
    for w in (0.0, 0.5)
        exact = Portfolio.optimum_with_deterministic_rate(A, returns...; w)
        kwargs = (;
            T,
            M,
            rates,
            returns,
            w,
            tangents = nothing,
            optimizer = Clarabel.Optimizer,
        )
        for build in
            (Portfolio.portfolio_markov_dhd, Portfolio.portfolio_markov_split)
            @test _exact(build(; kwargs...); optimizer = Clarabel.Optimizer) ≈
                  exact rtol = 1e-6
        end
    end
    return
end

function test_portfolio_markov_last_node()
    # At the last stage, the joint subproblem has no cuts, and its value depends
    # on the rate.
    T, N, M = 3, 3, 5
    Ω, P = Portfolio.gbm_returns(M)
    rates = Portfolio.tauchen_hussey(T, N)
    model = Portfolio.portfolio_markov_dhd(;
        T,
        N,
        M,
        rates,
        returns = (Ω, P),
        tangents = nothing,
        optimizer = Clarabel.Optimizer,
    )
    ρ = Portfolio.RHO
    holdings = Float64[]
    for j in 1:N
        A = Portfolio.money_growth(rates[1][T][j])
        # One period with excess returns 1 + R - A.
        c, U = Portfolio.one_period_optimum([1 .+ R .- A for R in Ω], P)
        for X in -1.0:0.5:1.0
            joint = SDDP.solve_joint_subproblem(
                model,
                model[(T, j)],
                Dict(:x => X);
                duality_handler = SDDP.ContinuousConicDuality(),
            )
            v = c * exp(-ρ * A * X) / ρ
            @test joint.objective ≈ v rtol = 1e-6
            @test only(values(joint.here_and_now)) ≈ only(U) rtol = 1e-3
            @test joint.duals[:x] ≈ -ρ * A * v rtol = 1e-4
        end
        push!(holdings, only(U))
    end
    # A higher rate leaves a smaller excess return, so less is held in the
    # stock.
    @test issorted(holdings; rev = true)
    return
end

function test_portfolio_markov_two_periods()
    T, N, M = 2, 3, 5
    returns = Portfolio.gbm_returns(M)
    rates = Portfolio.tauchen_hussey(T, N)
    kwargs = (;
        T,
        M,
        rates,
        returns,
        tangents = nothing,
        optimizer = Clarabel.Optimizer,
    )
    for w in (0.0, 0.5)
        exact, _ = Portfolio.two_period_optimum(rates, returns; w)
        for build in
            (Portfolio.portfolio_markov_dhd, Portfolio.portfolio_markov_split)
            @test _exact(
                build(; kwargs..., w);
                optimizer = Clarabel.Optimizer,
            ) ≈ exact rtol = 1e-6
        end
    end
    # Training on every path finds the optimum and its first holding.
    exact, U = Portfolio.two_period_optimum(rates, returns)
    model = Portfolio.portfolio_markov_dhd(; kwargs...)
    paths = _all_paths(model)
    SDDP.train(
        model;
        iteration_limit = 3 * length(paths),
        print_level = 0,
        sampling_scheme = SDDP.Historical(paths),
    )
    @test SDDP.calculate_bound(model) ≈ exact rtol = 1e-6
    joint = SDDP.solve_joint_subproblem(
        model,
        model[(1, 1)],
        Dict(:x => Portfolio.WEALTH_0);
        duality_handler = nothing,
    )
    @test only(values(joint.here_and_now)) ≈ only(U) rtol = 1e-3
    return
end

function test_portfolio_markov_lp()
    Random.seed!(1)
    T, N, M = 3, 3, 3
    _validate(
        () -> Portfolio.portfolio_markov_dhd(; T, N, M),
        () -> Portfolio.portfolio_markov_split(; T, N, M);
        iteration_limit = 1500,
    )
    return
end

function test_portfolio_markov_exp()
    T, N, M = 2, 3, 3
    kwargs = (; T, N, M, tangents = nothing, optimizer = Clarabel.Optimizer)
    # Forward pass goes through every path for better accuracy.
    paths = _all_paths(Portfolio.portfolio_markov_dhd(; kwargs...))
    _validate(
        () -> Portfolio.portfolio_markov_dhd(; kwargs...),
        () -> Portfolio.portfolio_markov_split(; kwargs...);
        iteration_limit = 5 * length(paths),
        optimizer = Clarabel.Optimizer,
        sampling_scheme = SDDP.Historical(paths),
    )
    return
end

function test_markovian_hydro_multi_cut()
    for refine_at_similar_nodes in (true, false)
        exact = _validate(
            () -> Hydro.markovian_hydro_dhd(),
            () -> Hydro.markovian_hydro_split();
            iteration_limit = 30,
            refine_at_similar_nodes,
            cut_type = SDDP.MULTI_CUT,
        )
        @test exact ≈ _markovian_hydro_split_optimum()
    end
    return
end

function test_portfolio_markov_lp_multi_cut()
    Random.seed!(1)
    T, N, M = 3, 3, 3
    for refine_at_similar_nodes in (true, false)
        _validate(
            () -> Portfolio.portfolio_markov_dhd(; T, N, M),
            () -> Portfolio.portfolio_markov_split(; T, N, M);
            iteration_limit = 1500,
            refine_at_similar_nodes,
            cut_type = SDDP.MULTI_CUT,
        )
    end
    return
end

function test_portfolio_markov_multi_cut_reweighting()
    T, N, M = 3, 3, 3
    Y, transitions = Portfolio.tauchen_hussey(T, N)
    Ω, _ = Portfolio.gbm_returns(M)
    model = Portfolio.portfolio_markov_dhd(; T, N, M)
    SDDP.train(
        model;
        iteration_limit = 200,
        print_level = 0,
        cut_type = SDDP.MULTI_CUT,
    )
    function solve(j; kwargs...)
        return SDDP.solve_joint_subproblem(
            model,
            model[(2, j)],
            Dict(:x => 0.1);
            duality_handler = nothing,
            kwargs...,
        ).objective
    end
    # The trained probabilities and growth factor reproduce the default joint
    # solve.
    for j in 1:N
        A = Portfolio.money_growth(Y[2][j])
        noise_terms = [(R = ω, A) for ω in Ω]
        @test solve(
            j;
            child_probabilities = transitions[3][j, :],
            noise_terms,
        ) ≈ solve(j) rtol = 1e-8
    end
    # Shared cuts give every parent the same problem at an off-grid rate.
    y = (Y[2][1] + Y[2][2]) / 2
    A = Portfolio.money_growth(y)
    p = Portfolio.conditional_weights(y, 2, N)
    noise_terms = [(R = ω, A) for ω in Ω]
    values = [solve(j; child_probabilities = p, noise_terms) for j in 1:N]
    @test all(v -> v ≈ values[1], values)
    # The off-grid rate changes the value.
    @test !(values[1] ≈ solve(1))
    return
end

end # module

TestDHDValidation.runtests()
