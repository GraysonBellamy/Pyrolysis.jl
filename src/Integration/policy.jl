# ============================================================================
# Integrator policy
# ============================================================================

"""
	IntegratorPolicy{Alg}

An integrator together with the two policies that are part of its contract:

- `restart`: the step size after an event that modifies the state —
  `:solver_chosen` keeps the integrator's own proposal, `:forced_dt` proposes
  `restart_dt`, `:heuristic` proposes the integrator's initial step at the
  state the event left: 1e-6 s on a layout with algebraic rows (a moving mesh,
  radiation rows), with no right-hand side evaluated, and elsewhere an estimate
  that evaluates one right-hand side beside the one the event has evaluated;
- `observer_flag`: what a per-step observer does with the integrator's
  derivative-discontinuity flag, which the callback machinery raises before
  every callback — `:keep` leaves it raised (the integrator re-evaluates the
  derivative at the accepted state), `:clear` clears it (a read-only observer
  is then numerically inert).
"""
struct IntegratorPolicy{Alg}
    alg::Alg
    restart::Symbol
    observer_flag::Symbol
    restart_dt::Float64
    function IntegratorPolicy(
        alg::Alg,
        restart::Symbol,
        observer_flag::Symbol,
        restart_dt::Real,
    ) where {Alg}
        restart in (:solver_chosen, :forced_dt, :heuristic) ||
            throw(ArgumentError("restart must be :solver_chosen, :forced_dt or :heuristic"))
        observer_flag in (:keep, :clear) ||
            throw(ArgumentError("observer_flag must be :keep or :clear"))
        return new{Alg}(alg, restart, observer_flag, Float64(restart_dt))
    end
end

"""
	DT_AFTER_EVENT

The restart step [s] a `:forced_dt` policy proposes after an event that
modifies the state.
"""
const DT_AFTER_EVENT = 1e-6

"""
	kencarp4_policy([linear_solver])

`KenCarp4` with the raw (unsmoothed) error estimate, the observer flag kept and
the solver-chosen restart. The Jacobian is the colored one. Without a
`linear_solver`, the mesh's [`default_linear_solver`](@ref), chosen when the
integrator is built.
"""
kencarp4_policy(linsolve = MeshDefaultSolver()) = IntegratorPolicy(
    KenCarp4(autodiff = AutoFiniteDiff(), linsolve = linsolve, smooth_est = false),
    :solver_chosen,
    :keep,
    DT_AFTER_EVENT,
)

"""
	rodas5p_policy([linear_solver]; restart = :heuristic)

`Rodas5P`, a Rosenbrock method that evaluates the exact colored Jacobian and
the time derivative of the right-hand side at every step, with any restart. The
derivative in time is zero for a residual that does not read the time and a
finite difference otherwise. It rebuilds its Jacobian every step, so the
observer flag changes nothing; the policy clears it. Without a `linear_solver`,
the mesh's [`default_linear_solver`](@ref), chosen when the integrator is built.
"""
rodas5p_policy(linsolve = MeshDefaultSolver(); restart::Symbol = :heuristic) =
    IntegratorPolicy(
        Rodas5P(autodiff = AutoFiniteDiff(), linsolve = linsolve),
        restart,
        :clear,
        DT_AFTER_EVENT,
    )

"""
	fbdf_policy([linear_solver])

`FBDF`, the variable-order backward-differentiation method, with the observer
flag cleared (with it raised the method restarts at order one on every step),
a forced small restart step after an event, where it restarts at order one, and
Newton's stopping constant at 1e-4. The method refreshes its Jacobian only after
a Newton failure, and a chord iteration slowed by a thinning cell converges
without failing; at the default constant what it leaves in one gas row feeds
back through the predictor and holds the step near 1e-5 s. Without a
`linear_solver`, the mesh's [`default_linear_solver`](@ref), chosen when the
integrator is built.
"""
fbdf_policy(linsolve = MeshDefaultSolver()) = IntegratorPolicy(
    FBDF(
        autodiff = AutoFiniteDiff(),
        linsolve = linsolve,
        nlsolve = NLNewton(κ = 1 // 10000),
    ),
    :forced_dt,
    :clear,
    DT_AFTER_EVENT,
)

"""
	default_policy([linear_solver])

The default integrator: [`rodas5p_policy`](@ref) with the heuristic restart.
"""
default_policy(linsolve = MeshDefaultSolver()) = rodas5p_policy(linsolve)

"""
	apply_observer_flag!(integrator, policy)

Leave or clear the derivative-discontinuity flag after a per-step observer,
as the policy says.
"""
@inline apply_observer_flag!(integrator, policy::IntegratorPolicy) =
    policy.observer_flag === :clear ? derivative_discontinuity!(integrator, false) : nothing
