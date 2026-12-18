# Compare how fast SDDP converges on the DHD and split-HD formulations of
# the portfolio with a Markovian short rate and the exponential loss, solved
# with MOSEK, and how long the deterministic equivalent takes. The optimum has
# no closed form, so it is taken from the deterministic equivalent of the split
# model when that can be formed, and otherwise from the best lower bound of any
# run. For every seed we record the iteration and time at which the lower bound
# first comes within a relative gap TOL of it.

import MosekTools
import Printf
import Random
import SDDP
using Statistics: median

module Portfolio
include(joinpath(@__DIR__, "portfolio_models.jl"))
end

# Periods, rate nodes per stage and stock-return nodes.
const T, N, M = 5, 5, 5
"Relative gap to the optimum at which a run counts as converged."
const TOL = 1e-4
const SEEDS = 1:2
"Iterations per run, fewer for DHD since each of its iterations costs more."
const ITERATION_LIMITS = Dict("DHD" => 500, "split-HD" => 8000)
"Seconds after which the gaps of both formulations are compared."
const TIME_BUDGETS = [5.0, 60.0, 120.0, 180.0, 300.0]
"Seconds allowed to form the deterministic equivalent."
const DET_TIME_LIMIT = 60.0
"Most subproblem copies for which the deterministic equivalent is attempted, since a larger tree exhausts memory first."
const DET_MAX_COPIES = 1e6

"Train a new model from `build` and return it."
function train_model(build; seed, iteration_limit, print_level)
    Random.seed!(seed)
    model = build()
    SDDP.train(
        model;
        iteration_limit,
        print_level,
        log_file = joinpath(@__DIR__, "compare_markov_portfolio_dhd_split.log"),
    )
    return model
end

"Number of subproblem copies in the deterministic equivalent of `model`, which has no DHD nodes."
function scenario_tree_size(model)
    copies = Dict{Any,Float64}()
    function count(index)
        if !haskey(copies, index)
            node = model[index]
            below = sum((count(child.term) for child in node.children); init = 0.0)
            copies[index] = length(node.noise_terms) * (1 + below)
        end
        return copies[index]
    end
    return sum(count(child.term) for child in model.root_children)
end

"Optimum of `model` from its deterministic equivalent with the seconds to form and solve it, or a reason it was not formed."
function exact_optimum(model, optimizer)
    copies = scenario_tree_size(model)
    if copies > DET_MAX_COPIES
        return (; copies, value = nothing, reason = "not attempted")
    end
    det = nothing
    form_seconds = @elapsed try
        det = SDDP.deterministic_equivalent(model, optimizer; time_limit = DET_TIME_LIMIT)
    catch err
        if !(err isa ErrorException && occursin("Time limit exceeded", err.msg))
            rethrow()
        end
    end
    if det === nothing
        return (; copies, value = nothing, reason = "not formed within $DET_TIME_LIMIT s")
    end
    SDDP.JuMP.set_silent(det)
    solve_seconds = @elapsed SDDP.JuMP.optimize!(det)
    value = SDDP.JuMP.objective_value(det)
    return (; copies, value, form_seconds, solve_seconds)
end

"Median of `x`, or NaN if no run reached the gap."
median_or_nan(x) = isempty(x) ? NaN : median(x)

"Maximum of `x`, or NaN if no run reached the gap."
maximum_or_nan(x) = isempty(x) ? NaN : maximum(x)

"Relative gap between the bound in `l` and `optimum`."
relative_gap(l, optimum) = (optimum - l.bound) / abs(optimum)

"Committed holding: a here-and-now value in DHD, an outgoing state in the split model."
holding(u::Real) = u
holding(u::SDDP.State) = u.out

"Holdings that `model` commits at its first node, before any return is seen."
first_holdings(model) = holding.(only(SDDP.simulate(model, 1, [:u]))[1][:u])

optimizer = SDDP.JuMP.optimizer_with_attributes(
    MosekTools.Optimizer,
    "MSK_IPAR_NUM_THREADS" => 1, # Single thread.
)
kwargs = (; T, N, M, tangents = nothing, optimizer)

# Warm up on a small model so that compilation does not count towards the timings.
println("Warming up the deterministic equivalent...")
exact_optimum(Portfolio.portfolio_markov_split(; kwargs..., T = 2), optimizer)
det = exact_optimum(Portfolio.portfolio_markov_split(; kwargs...), optimizer)
if det.value === nothing
    Printf.@printf("Deterministic equivalent: %.1e subproblem copies, %s\n", det.copies, det.reason)
else
    Printf.@printf(
        "Deterministic equivalent: %.1e subproblem copies, formed in %.1f s and solved in %.1f s\n",
        det.copies,
        det.form_seconds,
        det.solve_seconds,
    )
end

runs = []
for (formulation, build) in [
    ("DHD", () -> Portfolio.portfolio_markov_dhd(; kwargs...)),
    ("split-HD", () -> Portfolio.portfolio_markov_split(; kwargs...)),
]
    model = build()
    states, nodes = length(first(values(model.nodes)).states), length(model.nodes)
    iteration_limit = ITERATION_LIMITS[formulation]
    # Warm up so that compilation does not count towards the timings.
    println("Warming up $formulation...")
    train_model(build; seed = 0, iteration_limit = 2, print_level = 0)
    logs, holdings = [], Float64[]
    for seed in SEEDS
        println("Training $formulation with seed $seed...")
        trained = train_model(build; seed, iteration_limit, print_level = 1)
        push!(logs, trained.most_recent_training_results.log)
        push!(holdings, only(first_holdings(trained)))
    end
    push!(runs, (; formulation, states, nodes, iteration_limit, logs, holdings))
end

# Without the deterministic equivalent, the best lower bound of any run stands in for the optimum.
optimum = something(det.value, maximum(l.bound for run in runs for log in run.logs for l in log))
println(
    "T = $T, N = $N, M = $M, ",
    det.value === nothing ? "best lower bound" : "exact optimum",
    " = $optimum, tol = $TOL, $(length(SEEDS)) seeds",
)

summaries = []
for run in runs
    iterations, seconds, ms_to_tol = Int[], Float64[], Float64[]
    solves_per_iteration, ms_per_iteration, train_seconds = Float64[], Float64[], Float64[]
    final_gaps = Float64[]
    budget_gaps = [Float64[] for _ in TIME_BUDGETS]
    for log in run.logs
        push!(solves_per_iteration, log[end].total_solves / length(log))
        push!(ms_per_iteration, 1000 * log[end].time / length(log))
        push!(train_seconds, log[end].time)
        i = findfirst(l -> relative_gap(l, optimum) <= TOL, log)
        if i !== nothing
            push!(iterations, i)
            push!(seconds, log[i].time)
            push!(ms_to_tol, 1000 * log[i].time / i)
        end
        push!(final_gaps, relative_gap(log[end], optimum))
        for (k, budget) in enumerate(TIME_BUDGETS)
            # The last bound available when the budget runs out.
            k_last = findlast(l -> l.time <= budget, log)
            push!(budget_gaps[k], k_last === nothing ? NaN : relative_gap(log[k_last], optimum))
        end
    end
    println(
        "$(run.formulation): $(run.states) states, $(run.nodes) nodes, ",
        "$(run.iteration_limit) iterations per run",
    )
    Printf.@printf(
        "  per iteration: %.0f solves, %.1f ms over the run, %.1f ms until tol\n",
        median(solves_per_iteration),
        median(ms_per_iteration),
        median_or_nan(ms_to_tol),
    )
    Printf.@printf(
        "  tol reached by %d/%d seeds: median %g it and %.1f s, worst %g it and %.1f s\n",
        length(iterations),
        length(SEEDS),
        median_or_nan(iterations),
        median_or_nan(seconds),
        maximum_or_nan(iterations),
        maximum_or_nan(seconds),
    )
    Printf.@printf(
        "  gap after %d iterations: median %.1e, worst %.1e\n",
        run.iteration_limit,
        median(final_gaps),
        maximum(final_gaps),
    )
    for (k, budget) in enumerate(TIME_BUDGETS)
        Printf.@printf("  gap after %g s: median %.1e\n", budget, median(budget_gaps[k]))
    end
    Printf.@printf(
        "  first-stage holding: median %.6f, range %.1e\n",
        median(run.holdings),
        maximum(run.holdings) - minimum(run.holdings),
    )
    push!(
        summaries,
        (; run.formulation, run.iteration_limit, seconds, train_seconds, reached = length(iterations)),
    )
end

println("Time to solve with T = $T:")
if det.value === nothing
    Printf.@printf(
        "  deterministic equivalent: %s, %.1e subproblem copies\n",
        det.reason,
        det.copies,
    )
else
    Printf.@printf(
        "  deterministic equivalent: %.1f s (%.1f s to form, %.1f s to solve)\n",
        det.form_seconds + det.solve_seconds,
        det.form_seconds,
        det.solve_seconds,
    )
end
for s in summaries
    Printf.@printf(
        "  %s: median %.1f s to tol (%d/%d seeds), median %.1f s for %d iterations\n",
        s.formulation,
        median_or_nan(s.seconds),
        s.reached,
        length(SEEDS),
        median(s.train_seconds),
        s.iteration_limit,
    )
end
