# Out-of-sample simulation of the trained DHD policy for the portfolio with a
# Markovian short rate. Rates and stock returns are drawn from the continuous
# model, and on the same paths the nearest-node policy is compared with the
# conditional-quadrature policy, evaluated from interpolated Bellman functions
# and from the multi-cut cost-to-go of each child.

import MosekTools
import Printf
import Random
import SDDP
using Statistics: mean, std

module Portfolio
include(joinpath(@__DIR__, "portfolio_models.jl"))
end

const T, N, M = 3, 3, 5
"Number of out-of-sample paths for the policies evaluated from the Bellman tables."
const PATHS = 200_000
"Number of those paths also simulated with SDDP.simulate and the multi-cut policy, which are much slower."
const SIMULATE_PATHS = 10_000
const ITERATION_LIMIT = 1000
const ρ = Portfolio.RHO
const U_MAX = Portfolio.U_MAX
"Parameters of a log short rate volatile enough for the rate nodes N to matter."
const VOLATILE_RATE = (σ = 0.5, a = 0.95)
"Wealth grid on which the trained Bellman functions are tabulated."
const XGRID = range(-3.0, 3.0; length = 601)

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
        print_level = 0,
        log_file = joinpath(@__DIR__, "markov_portfolio_out_of_sample.log"),
        kwargs...,
    )
    return model
end

"Log short rates y[s, t] at the stages and gross stock returns g[s, t] over their periods, on PATHS paths."
function sample_paths(;
    seed = 1,
    y0 = Portfolio.RATE_Y0,
    μ = Portfolio.RATE_MU,
    a = Portfolio.RATE_A,
    σ = Portfolio.RATE_SIGMA,
)
    rng = Random.MersenneTwister(seed)
    y = fill(y0, PATHS, T)
    for t in 2:T
        y[:, t] = μ .+ a .* (y[:, t-1] .- μ) .+ σ .* randn(rng, PATHS)
    end
    μ_S, σ_S, Δt = Portfolio.MU[1], Portfolio.SIGMA[1], Portfolio.DT
    g = exp.((μ_S - σ_S^2 / 2) * Δt .+ σ_S * sqrt(Δt) .* randn(rng, PATHS, T))
    return y, g
end

"Index of the rate node of stage t closest to the log rate y."
nearest_node(Y, t, y) = argmin(abs.(Y[t] .- y))

"Final wealth on each path under the nearest-node policy, simulated with SDDP.simulate."
function nearest_node_wealth(model, Y, y, g)
    paths = [
        [
            (
                (t, nearest_node(Y, t, y[s, t])),
                (R = [g[s, t] - 1], A = Portfolio.money_growth(y[s, t])),
            ) for t in 1:T
        ] for s in axes(y, 1)
    ]
    simulations = SDDP.simulate(
        model,
        length(paths),
        [:x];
        sampling_scheme = SDDP.Historical(paths),
    )
    return [simulation[end][:x].out for simulation in simulations]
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

"Holding of the conditional-quadrature policy at stage t, log rate y and wealth x."
function conditional_quadrature_holding(tables, returns, t, y, x; rate...)
    p = t < T ? Portfolio.conditional_weights(y, t, N; rate...) : Float64[]
    return table_holding(tables, returns, t, Portfolio.money_growth(y), p, x)
end

"Holding at stage t, log rate y and wealth x when the nearest rate node stands in for y."
function nearest_node_holding(tables, returns, rates, t, y, x)
    Y, transitions = rates
    j = nearest_node(Y, t, y)
    p = t < T ? transitions[t+1][j, :] : Float64[]
    return table_holding(tables, returns, t, Portfolio.money_growth(Y[t][j]), p, x)
end

"Holding of the conditional-quadrature policy at stage t, log rate y and wealth x, from the multi-cut cost-to-go of each child."
function multi_cut_holding(model, rates, returns, t, y, x; rate...)
    Y, _ = rates
    Ω, _ = returns
    p = t < T ? Portfolio.conditional_weights(y, t, N; rate...) : nothing
    A = Portfolio.money_growth(y)
    # With shared cuts every node of stage t gives the same problem once p and A are set.
    ret = SDDP.solve_joint_subproblem(
        model,
        model[(t, nearest_node(Y, t, y))],
        Dict(:x => x);
        duality_handler = nothing,
        child_probabilities = p,
        noise_terms = [(R = ω, A) for ω in Ω],
    )
    return only(values(ret.here_and_now))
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

"Final wealth, holdings and milliseconds per path under `holding`, timed after one path compiles it."
function timed_policy_wealth(holding, y, g)
    policy_wealth(holding, y[1:1, :], g[1:1, :])
    r = @timed policy_wealth(holding, y, g)
    return r.value..., 1000 * r.time / size(y, 1)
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

"Train, simulate the policies on the same paths and print the comparison for the rate parameters `rate`."
function report(name; rate...)
    println("\n== $name, T = $T, N = $N, M = $M ==")
    rates = Portfolio.tauchen_hussey(T, N; rate...)
    Y, transitions = rates
    returns = Portfolio.gbm_returns(M)
    model = train_dhd(rates)
    model_multi_cut = train_dhd(rates; cut_type = SDDP.MULTI_CUT)
    Printf.@printf(
        "  lower bound after %d iterations: single-cut %.8f, multi-cut %.8f\n",
        ITERATION_LIMIT,
        SDDP.calculate_bound(model),
        SDDP.calculate_bound(model_multi_cut),
    )
    tables = bellman_tables(model, Y)
    # Check that the weights reproduce the transition rows at the nodes.
    weight_error = maximum(
        maximum(abs.(Portfolio.conditional_weights(Y[t][j], t, N; rate...) .- transitions[t+1][j, :]))
        for t in 1:T-1 for j in eachindex(Y[t])
    )
    Printf.@printf("  weights at the nodes vs transition rows: %.1e\n", weight_error)
    # Check that the tables reproduce the trained Bellman functions between grid points.
    Printf.@printf("  tables vs joint solves between grid points: %.1e\n", interpolation_error(model, tables))
    y, g = sample_paths(; rate...)
    first_paths = 1:SIMULATE_PATHS
    X_nearest, U_nearest, ms_nearest = timed_policy_wealth(y, g) do t, y_t, x
        return nearest_node_holding(tables, returns, rates, t, y_t, x)
    end
    X_conditional, U_conditional, ms_conditional = timed_policy_wealth(y, g) do t, y_t, x
        return conditional_quadrature_holding(tables, returns, t, y_t, x; rate...)
    end
    X_multi_cut, U_multi_cut, ms_multi_cut =
        timed_policy_wealth(y[first_paths, :], g[first_paths, :]) do t, y_t, x
            return multi_cut_holding(model_multi_cut, rates, returns, t, y_t, x; rate...)
        end
    # Compare the holdings of two policies on the same paths.
    holding_gap(U, V) = mean(abs.(U[first_paths, 2:end] .- V[first_paths, 2:end]))
    Printf.@printf(
        "  mean |holding difference| from nearest node (tables) at stages 2..T: conditional (multi-cut) %.4f, conditional (tables) %.4f\n",
        holding_gap(U_multi_cut, U_nearest),
        holding_gap(U_conditional, U_nearest),
    )
    Printf.@printf(
        "  mean |holding difference| between conditional (multi-cut) and conditional (tables) at stages 2..T: %.4f\n",
        holding_gap(U_multi_cut, U_conditional),
    )
    Printf.@printf(
        "  ms per path: nearest node (tables) %.3f, conditional (tables) %.3f, conditional (multi-cut) %.1f\n",
        ms_nearest,
        ms_conditional,
        ms_multi_cut,
    )
    X_simulate = nearest_node_wealth(model, Y, y[first_paths, :], g[first_paths, :])
    loss(X) = exp.(-ρ .* X) ./ ρ
    println("  first $SIMULATE_PATHS paths:")
    print_losses([
        "nearest node (tables)" => loss(X_nearest[first_paths]),
        "nearest node (SDDP.simulate)" => loss(X_simulate),
        "conditional (multi-cut)" => loss(X_multi_cut),
        "conditional (tables)" => loss(X_conditional[first_paths]),
    ])
    println("  all $PATHS paths:")
    print_losses([
        "nearest node (tables)" => loss(X_nearest),
        "conditional (tables)" => loss(X_conditional),
    ])
    return
end

report("default rate")
report("volatile rate $VOLATILE_RATE"; VOLATILE_RATE...)
