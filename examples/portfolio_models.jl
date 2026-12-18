# J assets whose prices follow geometric Brownian motions, observed
# at times t = 0, ..., T. Holdings u are committed before the return
# R is seen, and wealth moves as x' = x + R ⋅ u. The terminal loss is
# exp(-ρ x_T) / ρ, or a few of its tangents floored at 0. The model
# has no recourse decision.

using SDDP
import LinearAlgebra
using FastGaussQuadrature: gausshermite
import HiGHS

const MU = [0.08]        # drift per year
const SIGMA = [0.2]      # volatility per year
const CORR = ones(1, 1)  # correlation of the Brownian motions
const DT = 0.25          # years per period
const RHO = 1.0          # risk aversion
const WEALTH_0 = 0.0     # initial wealth w
const U_MAX = 20.0       # box on holdings, never binding at the optimum
"Points u_i where the loss exp(ρu)/ρ is replaced by its tangent."
const TANGENTS = [-1.0, -0.5, 0.0, 0.5, 1.0]

"Gauss-Hermite returns and probabilities of one period, with n nodes per asset."
function gbm_returns(
    n::Int;
    μ::Vector{Float64} = MU,
    σ::Vector{Float64} = SIGMA,
    C::Matrix{Float64} = CORR,
    Δt::Float64 = DT,
)
    # N(0, 1) nodes z with probability p.
    z, p = gausshermite(n; normalize = true)
    L = LinearAlgebra.cholesky(C).L
    Ω, P = Vector{Float64}[], Float64[]
    # Looping over the tensor grid.
    for idx in Iterators.product(ntuple(_ -> 1:n, length(μ))...)
        Z = L * [z[i] for i in idx] # Correlation.
        # R_j per asset.
        push!(Ω, @. exp((μ - σ^2 / 2) * Δt + σ * sqrt(Δt) * Z) - 1)
        push!(P, prod(p[i] for i in idx))
    end
    return Ω, P
end

"Minimize E[exp(-ρ R ⋅ U)] by Newton's method."
function one_period_optimum(
    Ω::Vector{Vector{Float64}},
    P::Vector{Float64};
    ρ::Float64 = RHO
)
    f(U) = sum(p * exp(-ρ * (R' * U)) for (R, p) in zip(Ω, P))
    U = zeros(length(first(Ω)))
    for _ in 1:50
        # Each scenario's weighted contribution.
        e = [p * exp(-ρ * (R' * U)) for (R, p) in zip(Ω, P)]
        g = -ρ * sum(e .* Ω) # Gradient.
        if LinearAlgebra.norm(g) < 1e-12
            return sum(e), U # Return the mimimum and the minimizer.
        end
        H = ρ^2 * sum(e[k] * Ω[k] * Ω[k]' for k in eachindex(Ω)) # Hessian.
        Δ = -(H \ g) # Solution of the linear system H Δ = g.
        s = 1.0
        while f(U + s * Δ) > (1 + 1e-14) * sum(e)
            s /= 2 # Linesearch.
        end
        U += s * Δ
    end
    return error("Newton's method did not converge.")
end

"Optimal value of the T-period problem whose one-period minimum is m."
function exact_value(T::Int, m::Float64; ρ::Float64 = RHO, w::Float64 = WEALTH_0)
    return m^T * exp(-ρ * w) / ρ
end

"Tangents of exp(ρ u) / ρ at the points `tangents`, floored at 0."
function tangent_loss(u::Float64; ρ::Float64 = RHO, tangents::Vector{Float64} = TANGENTS)
    return max(0.0, maximum(exp(ρ * a) * (1 / ρ + u - a) for a in tangents))
end

"Kinks of tangent loss: the zero of each tangent and where two tangents cross."
function tangent_kinks(; ρ::Float64 = RHO, tangents::Vector{Float64} = TANGENTS)
    kinks = [a - 1 / ρ for a in tangents] # Crossing zero.
    for a in tangents, b in tangents
        if a < b
            ea, eb = exp(ρ * a), exp(ρ * b)
            push!(kinks, (b * eb - a * ea) / (eb - ea) - 1 / ρ) # Pairwise crossing.
        end
    end
    return kinks
end

"Minimize E[tangent_loss(-X - R U)] over |U| <= U_max for one asset."
function one_period_lp_optimum(
    Ω::Vector{Vector{Float64}},
    P::Vector{Float64},
    X::Float64;
    ρ::Float64 = RHO,
    tangents::Vector{Float64} = TANGENTS,
)
    # Convex and piecewise linear on [-U_MAX, U_MAX].
    f(U) = sum(p * tangent_loss(-X - only(R) * U; ρ, tangents) for (R, p) in zip(Ω, P))
    candidates = [-U_MAX, U_MAX]
    for b in tangent_kinks(; ρ, tangents), R in Ω
        U = -(X + b) / only(R) # Hitting a kink `b`.
        if abs(U) <= U_MAX
            push!(candidates, U)
        end
    end
    value, i = findmin(f, candidates)
    return value, candidates[i]
end

"Add the terminal loss of x.out as a stage cost at node T."
function _terminal_cost!(sp, x, ρ, tangents)
    if tangents === nothing # Exponential loss.
        @variable(sp, z) # z ≥ exp(-ρ X_T) / ρ
        @constraint(sp, [-ρ * x.out, 1.0, ρ * z] in MOI.ExponentialCone())
    else # Tangent loss.
        @variable(sp, z >= 0)
        for a in tangents
            @constraint(sp, z >= exp(ρ * a) * (1 / ρ - x.out - a))
        end
    end
    @stageobjective(sp, z)
    return
end

"DHD model in which node t commits the holdings u before the return R of t is seen."
function portfolio_dhd(;
    T::Int = 3,
    n::Int = 5,
    returns = gbm_returns(n),
    ρ::Float64 = RHO,
    w::Float64 = WEALTH_0,
    tangents::Union{Nothing,Vector{Float64}} = TANGENTS,
    optimizer = HiGHS.Optimizer
)
    Ω, P = returns
    J = length(first(Ω))
    return SDDP.LinearPolicyGraph(;
        stages = T,
        sense = :Min,
        lower_bound = 0.0,
        optimizer,
    ) do sp, t
        @variable(sp, x, SDDP.State, initial_value = w)
        @variable(sp, -U_MAX <= u[1:J] <= U_MAX, SDDP.HereAndNow)
        @constraint(sp, wealth, x.out == x.in + sum(u))
        SDDP.parameterize(sp, Ω, P) do R
            for j in 1:J
                # x.out - x.in - ∑_j R_j u_j = 0.
                set_normalized_coefficient(wealth, u[j], -R[j])
            end
            return
        end
        # The loss is charged once at the end.
        if t == T
            _terminal_cost!(sp, x, ρ, tangents)
        else
            @stageobjective(sp, 0.0)
        end
        return
    end
end

"DH-aug model: the holdings u are a state variable commited one node before."
function portfolio_dh_aug(;
    T::Int = 3,
    n::Int = 5,
    returns = gbm_returns(n),
    ρ::Float64 = RHO,
    w::Float64 = WEALTH_0,
    tangents::Union{Nothing,Vector{Float64}} = TANGENTS,
    optimizer = HiGHS.Optimizer,
)
    Ω, P = returns
    J = length(first(Ω))
    return SDDP.LinearPolicyGraph(;
        stages = T + 1,
        sense = :Min,
        lower_bound = 0.0,
        optimizer,
    ) do sp, node
        @variable(sp, x, SDDP.State, initial_value = w)
        @variable(sp, -U_MAX <= u[1:J] <= U_MAX, SDDP.State, initial_value = 0.0)
        if node == 1
            @constraint(sp, x.out == x.in)
            @stageobjective(sp, 0.0)
        else
            @constraint(sp, wealth, x.out == x.in + sum(u[j].in for j in 1:J))
            SDDP.parameterize(sp, Ω, P) do R
                for j in 1:J
                    set_normalized_coefficient(wealth, u[j].in, -R[j])
                end
                return
            end
            if node == T + 1
                _terminal_cost!(sp, x, ρ, tangents)
            else
                @stageobjective(sp, 0.0)
            end
        end
        return
    end
end

# ===========================================================================
# Markovian short rate
# ===========================================================================
# A money market account whose log short rate y = log r follows the AR(1)
#   y_{t+1} = μ + a (y_t - μ) + σ ε_{t+1},
# and stocks as above (GBM). With u the amounts held in the stocks, wealth
# moves as x' = A (x - ∑u) + ∑(1 + R) u, where A = exp(r Δt) is known when
# u is committed. Node (t, j) of the Markovian policy graph is time t - 1
# at the j-th rate node.

const RATE_Y0 = log(0.02)    # initial log short rate
const RATE_MU = log(0.03)    # long-run mean of the log short rate
const RATE_A = 0.9           # persistence of the log short rate per period
const RATE_SIGMA = 0.1       # volatility of the log short rate per period

"Density of N(m, v) at y."
normal_pdf(y, m, v) = exp(-(y - m)^2 / (2 * v)) / sqrt(2 * π * v)

"Mean and variance of the log short rate at stage t, i.e. at time t - 1."
function rate_marginal(
    t::Int;
    y0::Float64 = RATE_Y0,
    μ::Float64 = RATE_MU,
    a::Float64 = RATE_A,
    σ::Float64 = RATE_SIGMA,
)
    m, v = y0, 0.0
    for _ in 1:t-1
        m, v = μ + a * (m - μ), σ^2 + a^2 * v
    end
    return m, v
end

"Tauchen-Hussey weights over the N rate nodes of stage t + 1, given the log rate y at stage t."
function conditional_weights(
    y::Float64,
    t::Int,
    N::Int;
    y0::Float64 = RATE_Y0,
    μ::Float64 = RATE_MU,
    a::Float64 = RATE_A,
    σ::Float64 = RATE_SIGMA,
)
    z, λ = gausshermite(N)
    m, v = rate_marginal(t + 1; y0, μ, a, σ)
    nodes = m .+ sqrt(2 * v) .* z
    p = [
        normal_pdf(nodes[i], μ + a * (y - μ), σ^2) / normal_pdf(nodes[i], m, v) *
        λ[i] / sqrt(π) for i in 1:N
    ]
    return p ./ sum(p)
end

"Tauchen-Hussey nodes of the log short rate at each stage and the transition matrices between them."
function tauchen_hussey(
    T::Int,
    N::Int;
    y0::Float64 = RATE_Y0,
    μ::Float64 = RATE_MU,
    a::Float64 = RATE_A,
    σ::Float64 = RATE_SIGMA,
)
    z, _ = gausshermite(N)
    Y = [[y0]] # Y[t] holds the nodes at time t - 1.
    transitions = [ones(1, 1)]
    for t in 1:T-1
        m, v = rate_marginal(t + 1; y0, μ, a, σ)
        push!(Y, m .+ sqrt(2 * v) .* z)
        rows = [conditional_weights(y, t, N; y0, μ, a, σ)' for y in Y[t]]
        push!(transitions, reduce(vcat, rows))
    end
    return Y, transitions
end

"Growth factor exp(r Δt) of the money market account at log short rate y."
money_growth(y::Float64; Δt::Float64 = DT) = exp(exp(y) * Δt)

"Add the wealth equation x' = A (x - Σu) + Σ(1 + R) u, with R, and A if given, set by `parameterize`."
function _markov_wealth!(sp, x, u, A, Ω, P)
    @constraint(sp, wealth, x.out == A * x.in + sum(u))
    SDDP.parameterize(sp, Ω, P) do ω
        # An out-of-sample noise (R = ..., A = ...) also carries the realized growth factor.
        R, A_ω = ω isa NamedTuple ? (ω.R, ω.A) : (ω, A)
        set_normalized_coefficient(wealth, x.in, -A_ω)
        for i in eachindex(u)
            set_normalized_coefficient(wealth, u[i], -(1 + R[i] - A_ω))
        end
        return
    end
    return
end

"DHD model in which node (t, j) commits the stock holdings u at rate node j, before the stock return is seen."
function portfolio_markov_dhd(;
    T::Int = 3,
    N::Int = 3,
    M::Int = 3,
    rates = tauchen_hussey(T, N),
    returns = gbm_returns(M),
    ρ::Float64 = RHO,
    w::Float64 = WEALTH_0,
    tangents::Union{Nothing,Vector{Float64}} = TANGENTS,
    optimizer = HiGHS.Optimizer,
)
    Y, transitions = rates
    Ω, P = returns
    J = length(first(Ω))
    return SDDP.MarkovianPolicyGraph(;
        transition_matrices = transitions,
        sense = :Min,
        lower_bound = 0.0,
        optimizer,
    ) do sp, node
        t, j = node
        @variable(sp, x, SDDP.State, initial_value = w)
        @variable(sp, -U_MAX <= u[1:J] <= U_MAX, SDDP.HereAndNow)
        _markov_wealth!(sp, x, u, money_growth(Y[t][j]), Ω, P)
        if t == length(Y)
            _terminal_cost!(sp, x, ρ, tangents)
        else
            @stageobjective(sp, 0.0)
        end
        return
    end
end

"Equivalent HD model with a commit node and a recourse node per Markov node."
function portfolio_markov_split(;
    T::Int = 3,
    N::Int = 3,
    M::Int = 3,
    rates = tauchen_hussey(T, N),
    returns = gbm_returns(M),
    ρ::Float64 = RHO,
    w::Float64 = WEALTH_0,
    tangents::Union{Nothing,Vector{Float64}} = TANGENTS,
    optimizer = HiGHS.Optimizer,
)
    Y, transitions = rates
    Ω, P = returns
    J = length(first(Ω))
    graph = SDDP.Graph((0, 0, :root))
    for t in eachindex(Y), j in eachindex(Y[t]), step in (:commit, :return)
        SDDP.add_node(graph, (t, j, step))
    end
    SDDP.add_edge(graph, (0, 0, :root) => (1, 1, :commit), 1.0)
    for t in eachindex(Y), j in eachindex(Y[t])
        SDDP.add_edge(graph, (t, j, :commit) => (t, j, :return), 1.0)
        if t < length(Y)
            for i in eachindex(Y[t+1])
                SDDP.add_edge(
                    graph,
                    (t, j, :return) => (t + 1, i, :commit),
                    transitions[t+1][j, i],
                )
            end
        end
    end
    return SDDP.PolicyGraph(
        graph;
        sense = :Min,
        lower_bound = 0.0,
        optimizer,
    ) do sp, node
        t, j, step = node
        @variable(sp, x, SDDP.State, initial_value = w)
        @variable(sp, -U_MAX <= u[1:J] <= U_MAX, SDDP.State, initial_value = 0.0)
        if step == :commit
            @constraint(sp, x.out == x.in)
            @stageobjective(sp, 0.0)
        else
            _markov_wealth!(sp, x, [u[i].in for i in 1:J], money_growth(Y[t][j]), Ω, P)
            if t == length(Y)
                _terminal_cost!(sp, x, ρ, tangents)
            else
                @stageobjective(sp, 0.0)
            end
        end
        return
    end
end

"Optimal value when the rate path is deterministic, with growth factor A[t] in period t."
function optimum_with_deterministic_rate(
    A::Vector{Float64},
    Ω::Vector{Vector{Float64}},
    P::Vector{Float64};
    ρ::Float64 = RHO,
    w::Float64 = WEALTH_0,
)
    # c_t = min E[exp(-ρ (1 + R - A_t) ⋅ U)] over U.
    c = [first(one_period_optimum([1 .+ R .- a for R in Ω], P; ρ)) for a in A]
    return prod(c) * exp(-ρ * prod(A) * w) / ρ
end

"Optimal value and first-period holdings of the two-period Markov-rate problem."
function two_period_optimum(
    rates,
    returns;
    ρ::Float64 = RHO,
    w::Float64 = WEALTH_0,
)
    Y, transitions = rates
    Ω, P = returns
    @assert length(Y) == 2
    A0, A1 = money_growth(only(Y[1])), money_growth.(Y[2])
    p = transitions[2][1, :]
    # The second period at rate node i is worth c_i exp(-ρ A1_i x) / ρ.
    c = [first(one_period_optimum([1 .+ R .- a for R in Ω], P; ρ)) for a in A1]
    # The first period minimizes a sum of exponentials in u:
    #   ∑_{k,i} P_k p_i c_i exp(-ρ A1_i (A0 w + (1 + R_k - A0) ⋅ u)) / ρ.
    pairs = [(k, i) for k in eachindex(Ω) for i in eachindex(A1)]
    Ω2 = [A1[i] .* (1 .+ Ω[k] .- A0) for (k, i) in pairs]
    P2 = [P[k] * p[i] * c[i] * exp(-ρ * A1[i] * A0 * w) for (k, i) in pairs]
    m, U = one_period_optimum(Ω2, P2; ρ)
    return m  / ρ, U
end

# The Markov-rate problem discretized with N rate nodes and M return nodes,
# solved exactly by applying the Bellman recursion with nested Newton solves.

"Minimize a convex function of u on [-U_MAX, U_MAX] by Newton's method with bisection."
function minimize_1d(f; iteration_limit = 200)
    lo, hi, u = -U_MAX, U_MAX, 0.0
    for _ in 1:iteration_limit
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

"Minimizer and minimum over u of E[exp(-ρ e u)] for the excess returns e with probabilities q."
function last_stage_optimum(e, q; iteration_limit = 200)
    f(u) = (
        sum(q .* exp.(-RHO .* e .* u)),
        -RHO * sum(q .* e .* exp.(-RHO .* e .* u)),
        RHO^2 * sum(q .* e .* e .* exp.(-RHO .* e .* u))
    )
    u, out = minimize_1d(f; iteration_limit)
    return u, first(out)
end

"Growth factors, transitions, gross returns, probabilities and last-stage constants of the (N, M) model with T stages."
function discretization(T, N, M; rate...)
    Y, transitions = tauchen_hussey(T, N; rate...)
    Ω, q = gbm_returns(M)
    A = [money_growth.(y) for y in Y]
    g = [1 + R[1] for R in Ω]
    c = [last(last_stage_optimum(g .- a, q)) for a in A[T]]
    return (; A, transitions, g, q, c)
end

"Expected cost-to-go at stage t and its derivatives in u and x, for growth factor a, weights p over the rate nodes of stage t + 1, wealth x and holding u."
function expected_cost(d, t, a, p, x, u)
    f = f_u = f_uu = f_x = f_xx = f_xu = 0.0
    for k in eachindex(d.g), i in eachindex(p)
        w, e = d.q[k] * p[i], d.g[k] - a
        v, v_x, v_xx = bellman(d, t + 1, i, a * x + e * u)
        f += w * v
        f_u += w * e * v_x
        f_uu += w * e * e * v_xx
        f_x += w * a * v_x
        f_xx += w * a * a * v_xx
        f_xu += w * a * e * v_xx
    end
    return f, f_u, f_uu, f_x, f_xx, f_xu
end

"Value, slope and curvature in x of the Bellman function at node (t, j) and wealth x."
function bellman(d, t, j, x)
    a = d.A[t][j]
    if t == length(d.A)
        v = d.c[j] * exp(-RHO * a * x) / RHO
        return v, -RHO * a * v, (RHO * a)^2 * v
    end
    p = view(d.transitions[t+1], j, :)
    u_opt, out = minimize_1d(u -> expected_cost(d, t, a, p, x, u))
    v, _, f_uu, f_x, f_xx, f_xu = out
    # At a bound, u does not move with x, so the u-term of the curvature drops.
    at_bound = U_MAX - abs(u_opt) < 1e-9
    return v, f_x, at_bound ? f_xx : f_xx - f_xu^2 / f_uu
end
