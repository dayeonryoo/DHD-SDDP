# Compare CompleteSampler and RealizedChildSampler on the Markov portfolio (LP).
# Usage: julia --project=examples compare_samplers.jl [iterations] [seeds]

import Printf
import Random
import SDDP

module Portfolio
include(joinpath(@__DIR__, "portfolio_models.jl"))
end

const T, N, M = 5, 5, 5
const ITERATION_LIMITS = Dict("complete" => 300, "realized" => 3000)
const SEEDS = 1:1
const TOLERANCES = (1e-2, 1e-3, 1e-4)

function train_log(sampler, seed, rate, iteration_limit)
    Random.seed!(seed)
    rates = Portfolio.tauchen_hussey(T, N; rate...)
    model = Portfolio.portfolio_markov_dhd(; T, N, M, rates)
    SDDP.train(
        model;
        iteration_limit,
        print_level = 0,
        backward_sampling_scheme = sampler,
    )
    return model.most_recent_training_results.log
end

"First log entry whose bound is within `tol` (relative) of `ref`, or nothing."
function first_within(log, ref, tol)
    k = findfirst(l -> l.bound >= ref - tol * abs(ref), log)
    return k === nothing ? nothing : log[k]
end

fmt(x::Nothing) = "      —"
fmt(l) = Printf.@sprintf("%4d it %6.2fs %6d solves", l.iteration, l.time, l.total_solves)

function compare(name, rate)
    println("\n== $name, T = $T, N = $N, M = $M ==")
    samplers = [
        "complete" => SDDP.CompleteSampler(),
        "realized" => SDDP.RealizedChildSampler(),
    ]
    # Warm up compilation so the first timed run is fair.
    for (_, s) in samplers
        Random.seed!(0)
        m = Portfolio.portfolio_markov_dhd(; T, N, M)
        SDDP.train(m; iteration_limit = 2, print_level = 0, backward_sampling_scheme = s)
    end
    logs = Dict((k, seed) => train_log(s, seed, rate, ITERATION_LIMITS[k])
                for (k, s) in samplers, seed in SEEDS)
    ref = maximum(last(l).bound for l in values(logs))
    Printf.@printf("reference bound (best final bound) = %.8f\n", ref)
    for seed in SEEDS, (k, _) in samplers
        log = logs[(k, seed)]
        Printf.@printf(
            "seed %d %-8s final %.8f  %6.2fs %6d solves\n",
            seed, k, last(log).bound, last(log).time, last(log).total_solves,
        )
        for tol in TOLERANCES
            println("    within $(tol): ", fmt(first_within(log, ref, tol)))
        end
    end
    return
end

# compare("default rate", (;))
compare("volatile rate", (σ = 0.5, a = 0.95))
