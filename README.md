# DHD-SDDP
Extension of SDDP.jl to decision-hazard-decision formulation

## Origin

This repository is a fork of [SDDP.jl](https://github.com/odow/SDDP.jl),
imported at commit
[`14d9d805`](https://github.com/odow/SDDP.jl/commit/14d9d805) (v1.15.0) and
distributed under the same MPL-2.0 license (see `LICENSE.md`). The package keeps
the name `SDDP` and its UUID, so code written for SDDP.jl runs unchanged.
Nodes without here-and-now variables follow the original hazard-decision code
path.

To see every change made on top of SDDP.jl, diff against the commit that
imported it.

## Decision-hazard-decision nodes

Tag a control that must be chosen before the noise of its node is observed:

```julia
@variable(sp, 0 <= u_thermal <= 9, SDDP.HereAndNow)
```

A node with here-and-now variables becomes a decision-hazard-decision (DHD)
node: its here-and-now controls are chosen against every noise of the node, and
its other controls after the noise is observed. The cost-to-go functions stay
in the space of the original state variables. The children of a DHD node must
be DHD nodes, while an HD node may have DHD children.

Supported for DHD nodes:

- `SDDP.train` with the expectation, single or multi-cuts, `DefaultForwardPass`,
  `CompleteSampler`, `ContinuousConicDuality` and `Serial`; a DHD node with
  more than one child always uses multi-cuts, one cost-to-go per child
- `SDDP.simulate`, `SDDP.calculate_bound`, `SDDP.DecisionRule` and
  `SDDP.evaluate`
- `SDDP.deterministic_equivalent`, also after a simulation: it unfixes the
  incoming states and restores the here-and-now bounds that solves fix
- writing, reading and re-adding cuts

Markovian policy graphs are supported and validated on finite horizons. In a
DHD node, the Markov state is known before the here-and-now controls are
chosen, and the next Markov state is revealed with the noise, before the other
controls are chosen, so the joint subproblem has a recourse copy for each pair
of child and noise term. The augmented-DH formulation commits one stage ahead,
before the next Markov state is known, so it is not equivalent on these
graphs.

The following raise an error for DHD nodes: other risk measures, other forward
passes, forward-pass resampling, other backward samplers, duality handlers and
parallel schemes, integer variables, objective and belief states, optimize
hooks, a `duality_handler` in `SDDP.simulate`, `SDDP.write_to_file` and
`SDDP.Inner.inner_dp`.

### Recourse that depends on the child

`SDDP.parameterize_child` changes the recourse of a DHD node for each child,
such as each next Markov state. Its function receives the index of the child
node, and may change the stage objective and any row that contains a recourse
variable:

```julia
SDDP.parameterize_child(sp) do child
    t, markov_state = child
    @stageobjective(sp, u - price[markov_state] * s)
end
```

`SDDP.train` and `SDDP.simulate` give the recourse the sampled child.
`SDDP.evaluate(rule; incoming_state, noise, child)` gives it `child`, which can
be omitted at a node with one child. At a node with more than one child,
omitting it uses the expected cost-to-go over the children, and is an error if
the node uses `SDDP.parameterize_child`.

### Solving the joint subproblem

`SDDP.solve_joint_subproblem(model, node, state; duality_handler)` solves the
joint subproblem of a DHD node at the incoming state `state`. It returns the
here-and-now controls, the objective and, with `ContinuousConicDuality`, the
duals of the incoming states. For out-of-sample studies, `child_probabilities`
reweights the children, and `noise_terms` replaces the noise, one term per noise
term of the node with the same probabilities. Both apply to this solve only:

```julia
ret = SDDP.solve_joint_subproblem(
    model,
    model[(t, i)],
    Dict(:x => x);
    duality_handler = nothing,
    child_probabilities = p,
    noise_terms = [(R = ω, A) for ω in Ω],
)
ret.here_and_now
```

### Limitations

- The joint subproblem is copied from the subproblem when the policy graph is
  built, so later changes to the subproblem, such as new bounds or rows, do not
  reach it.
- `SDDP.parameterize` and `SDDP.parameterize_child` must not change rows that
  contain only here-and-now variables and incoming states.
- The child probabilities of a DHD node must sum to 1, so discounted graphs,
  such as `SDDP.UnicyclicGraph` with a discount factor below 1, are not
  supported.
- Nonlinear constraints and stage objectives in a DHD node raise an error when
  the policy graph is built.

## Layout

```
src/            SDDP.jl source; DHD-specific code lives in src/dhd/
test/           SDDP.jl tests, used as a regression suite and unchanged, except
                that runtests.jl no longer runs docs/src/examples, which the
                fork does not include;
                DHD tests live in test/dhd/: one file per src/dhd/ file, and
                validation.jl, which checks the examples against their
                augmented-DH or split HD equivalents
examples/       hydro and battery models in HD, augmented-DH and DHD form,
                a Markovian hydro model in DHD and split HD form, and a script
                that compares DHD and augmented-DH training;
                portfolio models in DHD, augmented-DH and split HD form,
                scripts that compare their training, and scripts that measure
                the discretization error and the out-of-sample cost of the
                portfolio with a Markovian short rate
```

## Usage

The `test/` and `examples/` environments load this fork through
`[sources] SDDP = {path = ".."}` (requires Julia 1.11 or later). Outside these
environments, `using SDDP` loads the registered package.

Run the full test suite from inside `test/`, since `runtests.jl` runs every file
under the working directory:

```
cd test && julia --project=. runtests.jl
```

Run a single test file:

```
julia --project=test test/dhd/algorithm.jl
```

Compare DHD and augmented-DH training on the examples:

```
julia --project=examples examples/compare_dhd_dh_aug.jl
```
