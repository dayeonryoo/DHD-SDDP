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
"Parameters of a log short rate volatile enough for the rate nodes N to matter."
const VOLATILE_RATE = (σ = 0.5, a = 0.95)

"Exact optimal value of the problem discretized with N rate nodes and M return nodes."
function discretized_value(N, M; rate...)
    d = Portfolio.discretization(T, N, M; rate...)
    return first(Portfolio.bellman(d, 1, 1, Portfolio.WEALTH_0))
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
