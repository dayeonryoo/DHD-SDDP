# Discretization error of the portfolio with a Markovian short rate and the
# exponential loss at T = 3. The exact value of each (N, M) discretization,
# from applying the Bellman recursion directly, is computed by nested Newton
# solves and compared with a fine reference.

import Clarabel
import Printf
import SDDP

module Portfolio
include(joinpath(@__DIR__, "portfolio_models.jl"))
end

const T = 3
"Numbers of rate nodes N and return nodes M that are swept."
const SIZES = [2, 3, 5, 7]
# Fine discretization whose value stands in for the continuous problem.
const N_REF, M_REF = 20, 20
"Relative gap at which an SDDP run counts as converged."
const TOL = 1e-4
const ρ = Portfolio.RHO
const U_MAX = Portfolio.U_MAX
"Parameters of a log short rate volatile enough for the rate nodes N to matter."
const VOLATILE_RATE = (σ = 0.5, a = 0.95)

"Minimize a convex function of u on [-U_MAX, U_MAX] by Newton's method with bisection."
function minimize_1d(f)
    lo, hi, u = -U_MAX, U_MAX, 0.0
    for _ in 1:200
        out = f(u) # (value, slope, curvature, ...) at u.
        _, slope, curvature = out
        if slope > 0
            hi = u
        else
            lo = u
        end
        u_new = u - slope / curvature
        if !(lo < u_new < hi)
            u_new = (lo + hi) / 2 # Bisect when Newton leaves the bracket.
        end
        if abs(u_new - u) <= 1e-13 * (1 + abs(u)) || hi - lo <= 1e-13
            return u, out
        end
        u = u_new
    end
    return error("Newton's method did not converge.")
end

"Minimum over u of E[exp(-ρ e u)] for the excess returns e with probabilities q."
function last_stage_constant(e, q)
    f(u) = (
        sum(q .* exp.(-ρ .* e .* u)),
        -ρ * sum(q .* e .* exp.(-ρ .* e .* u)),
        ρ^2 * sum(q .* e .* e .* exp.(-ρ .* e .* u))
    )
    _, out = minimize_1d(f)
    return first(out)
end

"Growth factors, transitions, gross returns, probabilities and last-stage constants of the (N, M) model."
function discretization(N, M; rate...)
    Y, transitions = Portfolio.tauchen_hussey(T, N; rate...)
    Ω, q = Portfolio.gbm_returns(M)
    A = [Portfolio.money_growth.(y) for y in Y]
    g = [1 + R[1] for R in Ω]
    c = [last_stage_constant(g .- a, q) for a in A[T]]
    return (; A, transitions, g, q, c)
end

"Expected cost-to-go at node (t, j) and its derivatives in u and x, for wealth x and holding u."
function expected_cost(d, t, j, x, u)
    a, P = d.A[t][j], d.transitions[t+1]
    f = f_u = f_uu = f_x = f_xx = f_xu = 0.0
    for k in eachindex(d.g), i in axes(P, 2)
        p, e = d.q[k] * P[j, i], d.g[k] - a
        v, v_x, v_xx = bellman(d, t + 1, i, a * x + e * u)
        f += p * v
        f_u += p * e * v_x
        f_uu += p * e * e * v_xx
        f_x += p * a * v_x
        f_xx += p * a * a * v_xx
        f_xu += p * a * e * v_xx
    end
    return f, f_u, f_uu, f_x, f_xx, f_xu
end

"Value, slope and curvature in x of the Bellman function at node (t, j) and wealth x."
function bellman(d, t, j, x)
    a = d.A[t][j]
    if t == T
        v = d.c[j] * exp(-ρ * a * x) / ρ
        return v, -ρ * a * v, (ρ * a)^2 * v
    end
    u_opt, out = minimize_1d(u -> expected_cost(d, t, j, x, u))
    v, _, f_uu, f_x, f_xx, f_xu = out
    # At a bound, u does not move with x, so the u-term of the curvature drops.
    at_bound = U_MAX - abs(u_opt) < 1e-9
    return v, f_x, at_bound ? f_xx : f_xx - f_xu^2 / f_uu
end

"Exact optimal value of the problem discretized with N rate nodes and M return nodes."
function discretized_value(N, M; rate...)
    return first(bellman(discretization(N, M; rate...), 1, 1, Portfolio.WEALTH_0))
end

"Optimal value of the deterministic equivalent of the split model, solved with Clarabel."
function deterministic_equivalent_value(N, M; rate...)
    model = Portfolio.portfolio_markov_split(;
        T, N, M, rates = Portfolio.tauchen_hussey(T, N; rate...),
        tangents = nothing, optimizer = Clarabel.Optimizer)
    det = SDDP.deterministic_equivalent(model, Clarabel.Optimizer)
    SDDP.JuMP.set_silent(det)
    SDDP.JuMP.optimize!(det)
    return SDDP.JuMP.objective_value(det)
end

"Print the checks and the sweep of N and M for the log short rate with parameters `rate`."
function report(name; rate...)
    println("\n== $name ==")
    # Check if the reference converges and the recursion solves the same problem as the SDDP models.
    reference = discretized_value(N_REF, M_REF; rate...)
    Printf.@printf("reference V(%d, %d) = %.10f\n", N_REF, M_REF, reference)
    Printf.@printf(
        "  relative change from V(15, 15): %.1e\n",
        abs(discretized_value(15, 15; rate...) - reference) / reference,
    )
    for (N, M) in [(3, 3), (3, 2)]
        Printf.@printf(
            "  (N, M) = (%d, %d): recursion %.8f, deterministic equivalent %.8f\n",
            N,
            M,
            discretized_value(N, M; rate...),
            deterministic_equivalent_value(N, M; rate...),
        )
    end
    # Sweep N and M.
    println("relative error |V(N, M) - V_ref| / V_ref at T = $T, * marks errors above $TOL")
    Printf.@printf("%7s", "N \\ M")
    for M in SIZES
        Printf.@printf("%10d", M)
    end
    println()
    for N in SIZES
        Printf.@printf("%7d", N)
        for M in SIZES
            err = abs(discretized_value(N, M; rate...) - reference) / reference
            Printf.@printf("%9.1e%s", err, err > TOL ? "*" : " ")
        end
        println()
    end
    return
end

report("default rate")
report("volatile rate $VOLATILE_RATE"; VOLATILE_RATE...)
