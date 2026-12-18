# Out-of-sample simulation of the trained DHD policy for the portfolio with a
# Markovian short rate. Rates and stock returns are drawn from the continuous
# model, and on the same paths, we compare the conditional-quadrature policy
# and the nearest-node policy. Both are measured against a near-optimal policy
# that applies conditional quadrature to the exact Bellman functions of a fine
# discretization. POLICIES chooses which policies are simulated.

import MosekTools
import Printf
import Random
import SDDP
using Statistics: mean, std

module Portfolio
include(joinpath(@__DIR__, "portfolio_models.jl"))
end

const T, N, M = 5, 5, 5
"Number of out-of-sample paths on which every policy is simulated."
const SIMULATE_PATHS = 10_000
const ITERATION_LIMIT = 1000
# Rate and return nodes of the fine discretization used by the near-optimal policy.
const N_REF, M_REF = 20, 20
const ρ = Portfolio.RHO
const U_MAX = Portfolio.U_MAX
"Parameters of a log short rate volatile enough for the rate nodes N to matter."
const VOLATILE_RATE = (σ = 0.5, a = 0.95)
"Wealth grid on which the trained Bellman functions are tabulated."
const XGRID = range(-3.0, 3.0; length = 601)
"Every policy that report can simulate."
const ALL_POLICIES = [
    "near-optimal",
    "nearest node (tables)",
    "nearest node (SDDP.simulate)",
    "conditional (lookahead)",
]
"Policies to simulate, reported in this order with losses compared to the first; comment out any to skip it."
const POLICIES = [
    "conditional (lookahead)",
    "nearest node (SDDP.simulate)",
]

"Train the DHD model on the rate discretization `rates`, passing `kwargs` to SDDP.train."
function train_dhd(rates; seed = 1, kwargs...)
    Random.seed!(seed)
    optimizer = SDDP.JuMP.optimizer_with_attributes(
        MosekTools.Optimizer,
        "MSK_IPAR_NUM_THREADS" => 1,
    )
    model = Portfolio.portfolio_markov_dhd(;
        T,
        N,
        M,
        rates,
        tangents = nothing,
        optimizer,
    )
    SDDP.train(
        model;
        iteration_limit = ITERATION_LIMIT,
        print_level = 1,
        log_file = joinpath(@__DIR__, "markov_portfolio_out_of_sample.log"),
        kwargs...,
    )
    return model
end

"Log short rates y[s, t] at the stages and gross stock returns g[s, t] over their periods, on SIMULATE_PATHS paths."
function sample_paths(;
    seed = 1,
    y0 = Portfolio.RATE_Y0,
    μ = Portfolio.RATE_MU,
    a = Portfolio.RATE_A,
    σ = Portfolio.RATE_SIGMA,
)
    rng = Random.MersenneTwister(seed)
    y = fill(y0, SIMULATE_PATHS, T)
    for t in 2:T
        y[:, t] = μ .+ a .* (y[:, t-1] .- μ) .+ σ .* randn(rng, SIMULATE_PATHS)
    end
    μ_S, σ_S, Δt = Portfolio.MU[1], Portfolio.SIGMA[1], Portfolio.DT
    g = exp.((μ_S - σ_S^2 / 2) * Δt .+ σ_S * sqrt(Δt) .* randn(rng, SIMULATE_PATHS, T))
    return y, g
end

"Index of the rate node of stage t closest to the log rate y."
nearest_node(Y, t, y) = argmin(abs.(Y[t] .- y))

"Noise of stage t on path s: the stock return and the growth factor at the realized rate."
realized_noise(y, g, s, t) = (R = [g[s, t] - 1], A = Portfolio.money_growth(y[s, t]))

"Final wealth on each path and seconds of the nearest-node policy, simulated with SDDP.simulate and timed after one path compiles it."
function nearest_node_wealth(model, Y, y, g)
    paths = [
        [((t, nearest_node(Y, t, y[s, t])), realized_noise(y, g, s, t)) for t in 1:T]
        for s in axes(y, 1)
    ]
    function simulate_paths(paths)
        return SDDP.simulate(
            model,
            length(paths),
            [:x];
            sampling_scheme = SDDP.Historical(paths),
        )
    end
    simulate_paths(paths[1:1])
    r = @timed simulate_paths(paths)
    return [simulation[end][:x].out for simulation in r.value], r.time
end

"Values and slopes on XGRID of the trained Bellman function of each node of stages 2, ..., T."
function bellman_tables(model, Y)
    tables = Dict{Tuple{Int,Int},Tuple{Vector{Float64},Vector{Float64}}}()
    for t in 2:T, i in eachindex(Y[t])
        values, slopes = Float64[], Float64[]
        for x in XGRID
            ret = SDDP.solve_joint_subproblem(
                model,
                model[(t, i)],
                Dict(:x => x);
                duality_handler = SDDP.ContinuousConicDuality(),
            )
            push!(values, ret.objective)
            push!(slopes, ret.duals[:x])
        end
        tables[(t, i)] = (values, slopes)
    end
    return tables
end

"Cubic Hermite interpolant of a table at x, extended linearly beyond XGRID and floored at 0."
function interpolate((values, slopes), x)
    x0, h = first(XGRID), step(XGRID)
    if x <= x0
        return values[1] + slopes[1] * (x - x0)
    elseif x >= last(XGRID)
        return max(values[end] + slopes[end] * (x - last(XGRID)), 0.0)
    end
    m = min(floor(Int, (x - x0) / h) + 1, length(XGRID) - 1)
    s = (x - XGRID[m]) / h
    return (2s^3 - 3s^2 + 1) * values[m] + (s^3 - 2s^2 + s) * h * slopes[m] +
           (3s^2 - 2s^3) * values[m+1] + (s^3 - s^2) * h * slopes[m+1]
end

"Expected cost of holding u at stage t, with growth factor A, wealth x and weights p over the next rate nodes."
function expected_cost(tables, returns, t, A, p, x, u)
    Ω, q = returns
    cost = 0.0
    for k in eachindex(Ω)
        x_next = A * x + (1 + Ω[k][1] - A) * u
        if t == T
            cost += q[k] * exp(-ρ * x_next) / ρ
        else
            cost += q[k] * sum(p[i] * interpolate(tables[(t+1, i)], x_next) for i in eachindex(p))
        end
    end
    return cost
end

"Minimizer of a convex function on [-U_MAX, U_MAX] by golden-section search."
function golden_section(f)
    r = (sqrt(5) - 1) / 2
    lo, hi = -U_MAX, U_MAX
    a, b = hi - r * (hi - lo), lo + r * (hi - lo)
    fa, fb = f(a), f(b)
    while hi - lo > 1e-9
        if fa < fb
            hi, b, fb = b, a, fa
            a = hi - r * (hi - lo)
            fa = f(a)
        else
            lo, a, fa = a, b, fb
            b = lo + r * (hi - lo)
            fb = f(b)
        end
    end
    return (lo + hi) / 2
end

"Holding that minimizes the expected cost at stage t, with growth factor A, wealth x and weights p over the next rate nodes."
function table_holding(tables, returns, t, A, p, x)
    return golden_section(u -> expected_cost(tables, returns, t, A, p, x, u))
end

"Holding at stage t, log rate y and wealth x when the nearest rate node stands in for y."
function nearest_node_holding(tables, returns, rates, t, y, x)
    Y, transitions = rates
    j = nearest_node(Y, t, y)
    p = t < T ? transitions[t+1][j, :] : Float64[]
    return table_holding(tables, returns, t, Portfolio.money_growth(Y[t][j]), p, x)
end

"Final wealth, holdings and seconds of the nearest-node policy on tables of the trained Bellman functions, including the time to tabulate them."
function tables_wealth(model, rates, returns, y, g)
    Y, _ = rates
    t_tables = @elapsed tables = bellman_tables(model, Y)
    # Check that the tables reproduce the trained Bellman functions between grid points.
    Printf.@printf("  tables vs joint solves between grid points: %.1e\n", interpolation_error(model, tables))
    X, U, seconds = timed_policy_wealth(y, g) do t, y_t, x
        return nearest_node_holding(tables, returns, rates, t, y_t, x)
    end
    return X, U, t_tables + seconds
end

"Final wealth, holdings and seconds of the conditional-quadrature policy by a one-step lookahead on the cost-to-go of each child, simulated with SDDP.simulate_conditional and timed after one path compiles it."
function lookahead_wealth(model, rates, returns, y, g; rate...)
    Y, _ = rates
    Ω, _ = returns
    # With shared cuts every node of stage t gives the same lookahead once the weights and A are set.
    rule = SDDP.ConditionalQuadrature(;
        node = (t, y_t) -> (t, nearest_node(Y, t, y_t)),
        child_probabilities = (t, y_t) -> Portfolio.conditional_weights(y_t, t, N; rate...),
        noise_terms = (t, y_t) -> [(R = ω, A = Portfolio.money_growth(y_t)) for ω in Ω],
    )
    paths = [[(y[s, t], realized_noise(y, g, s, t)) for t in 1:T] for s in axes(y, 1)]
    SDDP.simulate_conditional(model, rule, paths[1:1], [:x, :u])
    r = @timed SDDP.simulate_conditional(model, rule, paths, [:x, :u])
    X = [simulation[end][:x].out for simulation in r.value]
    U = [only(simulation[t][:u]) for simulation in r.value, t in 1:T]
    return X, U, r.time
end

"Final wealth and holdings on each path when the holding at stage t is holding(t, y, x)."
function policy_wealth(holding, y, g)
    X, U = zeros(size(y, 1)), zeros(size(y))
    for s in axes(y, 1)
        x = Portfolio.WEALTH_0
        for t in 1:T
            U[s, t] = holding(t, y[s, t], x)
            A = Portfolio.money_growth(y[s, t])
            x = A * x + (g[s, t] - A) * U[s, t]
        end
        X[s] = x
    end
    return X, U
end

"Final wealth, holdings and seconds under `holding`, timed after one path compiles it."
function timed_policy_wealth(holding, y, g)
    policy_wealth(holding, y[1:1, :], g[1:1, :])
    r = @timed policy_wealth(holding, y, g)
    return r.value..., r.time
end

"Holding of the near-optimal policy at stage t, log rate y and wealth x, by conditional quadrature on the exact Bellman functions of the discretization d."
function near_optimal_holding(d, t, y, x; rate...)
    a = Portfolio.money_growth(y)
    if t == T
        # The last stage is a one-period problem at the realized growth factor.
        return first(Portfolio.last_stage_optimum(d.g .- a, d.q; iteration_limit = 1000))
    end
    p = Portfolio.conditional_weights(y, t, length(d.A[t+1]); rate...)
    u, _ = Portfolio.minimize_1d(u -> Portfolio.expected_cost(d, t, a, p, x, u))
    return u
end

"Final wealth, holdings and seconds of the near-optimal policy on the discretization d, including its stage-1 holding."
function near_optimal_wealth(d, y, g; rate...)
    # Every path starts at the same wealth and rate, so the stage-1 holding is computed once.
    @assert all(==(y[1, 1]), y[:, 1])
    setup = @elapsed u_1 = near_optimal_holding(d, 1, y[1, 1], Portfolio.WEALTH_0; rate...)
    X, U, seconds = timed_policy_wealth(y, g) do t, y_t, x
        return t == 1 ? u_1 : near_optimal_holding(d, t, y_t, x; rate...)
    end
    return X, U, setup + seconds
end

"Largest relative error of the tables against joint solves at wealths in [-1, 1] between grid points."
function interpolation_error(model, tables)
    err = 0.0
    for ((t, i), table) in tables, x in range(-1.0, 1.0; length = 97)
        ret = SDDP.solve_joint_subproblem(
            model,
            model[(t, i)],
            Dict(:x => x);
            duality_handler = nothing,
        )
        err = max(err, abs(interpolate(table, x) - ret.objective) / ret.objective)
    end
    return err
end

"Exponential loss of the final wealths X."
loss(X) = exp.(-ρ .* X) ./ ρ

"Mean ± two standard errors of x."
mean_and_error(x) = (mean(x), 2 * std(x) / sqrt(length(x)))

"Print the mean loss of each policy and its paired difference from the first policy."
function print_losses(losses)
    reference, baseline = first(losses)
    for (policy, L) in losses
        Printf.@printf("    %-29s mean loss %.6f ± %.6f", policy, mean_and_error(L)...)
        if L !== baseline
            Printf.@printf(", minus %s %.2e ± %.2e", reference, mean_and_error(L .- baseline)...)
        end
        println()
    end
    return
end

"Train if a policy needs it, simulate `policies` on the same paths and print the comparison for the rate parameters `rate`."
function report(name; policies = POLICIES, rate...)
    unknown = setdiff(policies, ALL_POLICIES)
    if isempty(policies) || !isempty(unknown)
        throw(ArgumentError("choose one or more policies from $ALL_POLICIES, not $policies"))
    end
    println("\n== $name, T = $T, N = $N, M = $M ==")
    rates = Portfolio.tauchen_hussey(T, N; rate...)
    Y, transitions = rates
    returns = Portfolio.gbm_returns(M)
    # Every policy but near-optimal reads the trained model.
    needs_model = any(!=("near-optimal"), policies)
    if needs_model
        t_train = @elapsed model = train_dhd(rates)
        Printf.@printf(
            "  lower bound after %d iterations: %.8f\n",
            ITERATION_LIMIT,
            SDDP.calculate_bound(model),
        )
    end
    # Check that the weights reproduce the transition rows at the nodes.
    weight_error = maximum(
        maximum(abs.(Portfolio.conditional_weights(Y[t][j], t, N; rate...) .- transitions[t+1][j, :]))
        for t in 1:T-1 for j in eachindex(Y[t])
    )
    Printf.@printf("  weights at the nodes vs transition rows: %.1e\n", weight_error)
    y, g = sample_paths(; rate...)
    # Final wealth, holdings (nothing if not recorded) and seconds of each policy, by name.
    results = Dict{String,Any}()
    if "near-optimal" in policies
        t_discretization = @elapsed d = Portfolio.discretization(T, N_REF, M_REF; rate...)
        X, U, seconds = near_optimal_wealth(d, y, g; rate...)
        results["near-optimal"] = (; X, U, seconds = t_discretization + seconds)
        # Check that the near-optimal holdings barely move on a coarser discretization.
        d_coarse = Portfolio.discretization(T, 15, 15; rate...)
        _, U_coarse, _ = near_optimal_wealth(d_coarse, y, g; rate...)
        Printf.@printf(
            "  near-optimal holdings vs N = M = 15: %.1e\n",
            maximum(abs.(U_coarse .- U)),
        )
        # Check that the near-optimal policy realizes its value.
        Printf.@printf(
            "  near-optimal value %.6f, its mean loss %.6f ± %.6f\n",
            first(Portfolio.bellman(d, 1, 1, Portfolio.WEALTH_0)),
            mean_and_error(loss(X))...,
        )
    end
    if "nearest node (tables)" in policies
        X, U, seconds = tables_wealth(model, rates, returns, y, g)
        results["nearest node (tables)"] = (; X, U, seconds)
    end
    if "nearest node (SDDP.simulate)" in policies
        X, seconds = nearest_node_wealth(model, Y, y, g)
        results["nearest node (SDDP.simulate)"] = (; X, U = nothing, seconds)
    end
    if "conditional (lookahead)" in policies
        X, U, seconds = lookahead_wealth(model, rates, returns, y, g; rate...)
        results["conditional (lookahead)"] = (; X, U, seconds)
    end
    # Compare the holdings of each policy with the near-optimal ones on the same paths.
    compared = filter(p -> p != "near-optimal" && results[p].U !== nothing, policies)
    if "near-optimal" in policies && !isempty(compared)
        U_optimal = results["near-optimal"].U
        println("  mean |holding - near-optimal| at stages 1..T:")
        for policy in compared
            Printf.@printf("    %-29s", policy)
            for t in 1:T
                Printf.@printf(" %.4f", mean(abs.(results[policy].U[:, t] .- U_optimal[:, t])))
            end
            println()
        end
    end
    if needs_model
        Printf.@printf("  training time (s): %.1f, for every policy but near-optimal\n", t_train)
    end
    # Simulation times include the setup of each policy, such as its tables, but not training.
    println("  simulation time (s) of $SIMULATE_PATHS paths:")
    for policy in policies
        Printf.@printf("    %-29s %.2f\n", policy, results[policy].seconds)
    end
    println("  $SIMULATE_PATHS paths:")
    print_losses([policy => loss(results[policy].X) for policy in policies])
    return
end

# report("default rate")
report("volatile rate $VOLATILE_RATE"; VOLATILE_RATE...)
