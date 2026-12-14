module TestDHDDeterministicEquivalent

using SDDP
using Test
import HiGHS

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

"Simple hydro from the examples with `stages` DHD stages, or its DH-aug twin."
function _simple_hydro(; stages::Int, dhd::Bool, Ω = [2.0, 3.0], voll = 500)
    return SDDP.LinearPolicyGraph(;
        stages = dhd ? stages : stages + 1,
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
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
        @stageobjective(sp, voll * u_unmet_demand + 20 * thermal)
    end
end

"Solve the deterministic equivalent of `model` and return the JuMP model."
function _solve_deterministic_equivalent(model)
    det = SDDP.deterministic_equivalent(model, HiGHS.Optimizer)
    set_silent(det)
    optimize!(det)
    return det
end

function test_one_stage()
    model = _simple_hydro(; stages = 1, dhd = true)
    det = _solve_deterministic_equivalent(model)
    # The one-stage joint subproblem at x = 6 commits u = 1.
    @test objective_value(det) ≈ 20
    ret = SDDP.solve_joint_subproblem(
        model,
        model[1],
        Dict(:x_storage => 6.0);
        duality_handler = nothing,
    )
    @test objective_value(det) ≈ ret.objective
    return
end

function test_two_stages()
    model = _simple_hydro(; stages = 2, dhd = true)
    det = _solve_deterministic_equivalent(model)
    @test objective_value(det) ≈ 150
    return
end

function test_siblings_share_here_and_now()
    model = _simple_hydro(; stages = 2, dhd = true)
    det = _solve_deterministic_equivalent(model)
    # Node 1 is copied once per inflow, but it commits a single value.
    copies = filter(x -> name(x) == "u_thermal#1", all_variables(det))
    @test length(copies) == 2
    @test value(copies[1]) ≈ value(copies[2])
    F, S = AffExpr, MOI.EqualTo{Float64}
    # 2 equality constraints in each of 6 tree nodes: 2 * 6.
    # 4 linking constraints (node 2's x.in == node 1's x.out).
    # Non-anticipativity for root and each node-1 copy: 3.
    @test num_constraints(det, F, S) == 2 * 6 + 4 + 3.0
    return
end

function test_matches_dh_aug()
    for (Ω, voll) in [([2.0, 3.0], 500), ([0.0, 2.0, 4.0], 50)]
        dhd = _simple_hydro(; stages = 4, dhd = true, Ω, voll)
        dh_aug = _simple_hydro(; stages = 4, dhd = false, Ω, voll)
        @test objective_value(_solve_deterministic_equivalent(dhd)) ≈
              objective_value(_solve_deterministic_equivalent(dh_aug))
    end
    # The tutorial's decision-hazard model has optimum = 410.
    det =
        _solve_deterministic_equivalent(_simple_hydro(; stages = 4, dhd = true))
    @test objective_value(det) ≈ 410
    return
end

function test_after_simulate()
    model = _simple_hydro(; stages = 2, dhd = true)
    SDDP.simulate(model, 1)
    u = model[1].subproblem[:u_thermal]
    @test is_fixed(u) # by the recourse solve.
    det = _solve_deterministic_equivalent(model)
    # The bounds of u are restored, so the optimum is that of a fresh model.
    @test !is_fixed(u) && lower_bound(u) == 0 && upper_bound(u) == 9
    @test objective_value(det) ≈ 150
    return
end

function test_hd_after_simulate()
    # Thermal costs 20 at stage 1 and 40 at stage 2, so keeping water pays.
    function build()
        return SDDP.LinearPolicyGraph(;
            stages = 2,
            lower_bound = 0.0,
            optimizer = HiGHS.Optimizer,
        ) do sp, t
            @variable(sp, 0 <= x <= 8, SDDP.State, initial_value = 6)
            @variable(sp, 0 <= thermal <= 9)
            @variable(sp, hydro >= 0)
            @variable(sp, spill >= 0)
            @variable(sp, w)
            SDDP.parameterize(ω -> fix(w, ω), sp, [2.0, 3.0])
            @constraint(sp, thermal + hydro == 9)
            @constraint(sp, x.out == x.in - hydro - spill + w)
            @stageobjective(sp, 20 * t * thermal)
        end
    end
    fresh = objective_value(_solve_deterministic_equivalent(build()))
    # Without cuts, the simulation empties the reservoir at stage 1, and fixes
    # x.in of stage 2 at 0.
    model = build()
    SDDP.simulate(model, 1)
    @test fix_value(model[2].subproblem[:x].in) == 0
    @test objective_value(_solve_deterministic_equivalent(model)) ≈ fresh
    @test !is_fixed(model[2].subproblem[:x].in)
    return
end

function test_fixed_here_and_now()
    # u is fixed in the builder, so it stays fixed at 3 after a simulation.
    model = SDDP.LinearPolicyGraph(;
        stages = 1,
        lower_bound = 0.0,
        optimizer = HiGHS.Optimizer,
    ) do sp, t
        @variable(sp, x >= 0, SDDP.State, initial_value = 0.0)
        @variable(sp, u == 3, SDDP.HereAndNow)
        @variable(sp, w)
        @constraint(sp, x.out == x.in + u - w)
        SDDP.parameterize(ω -> fix(w, ω), sp, [1.0, 2.0])
        @stageobjective(sp, u + x.out)
    end
    SDDP.simulate(model, 1)
    det = _solve_deterministic_equivalent(model)
    @test fix_value(model[1].subproblem[:u]) == 3
    # u = 3, and x' = 3 - w is 2 or 1.
    @test objective_value(det) ≈ 3 + 1.5
    return
end

"Buy u at price 1 at stage 1, sell s back at sell[i] once child i is seen,
and buy the shortfall to 5 at c[i] at child i."
function _child_model(; sell = [0.8, 0.8], c = [0.5, 2.0])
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
            # Placeholder; the hook sets the selling price for each child.
            @stageobjective(sp, u)
            SDDP.parameterize_child(sp) do child
                # Replace the stage objective with u - sell[j] * s.
                @stageobjective(sp, u - sell[child[2]] * s)
            end
        else
            @constraint(sp, x.out == x.in + u)
            @constraint(sp, x.in + u >= 5)
            @stageobjective(sp, c[i] * u)
        end
    end
end

function test_recourse_sees_child()
    for (sell, value) in [([0.8, 0.8], 4.25), ([0.0, 0.8], 5.0)]
        det =
            SDDP.deterministic_equivalent(_child_model(; sell), HiGHS.Optimizer)
        set_silent(det)
        optimize!(det)
        @test objective_value(det) ≈ value
    end
    return
end

end # module

TestDHDDeterministicEquivalent.runtests()
