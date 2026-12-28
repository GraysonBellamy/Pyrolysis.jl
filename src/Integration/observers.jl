# ============================================================================
# Read-only observers: the progress bar and the conservation recorder
# ============================================================================

# The progress bar, advanced after every accepted step to the percentage of
# the time span covered, under the policy's flag rule.
function _progress_observer(policy, tspan)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    bar = Progress(100; desc = "Solving: ", showspeed = true)
    shown = Ref(0)
    return DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> begin
            p = floor(Int, 100 * (integrator.t - t0) / (t1 - t0))
            if p > shown[]
                ProgressMeter.update!(bar, p)
                shown[] = p
            end
            apply_observer_flag!(integrator, policy)
            return nothing
        end;
        save_positions = (false, false),
        finalize = (c, u, t, integrator) -> ProgressMeter.finish!(bar),
    )
end

# The dense output of a method whose interpolant is the cubic Hermite of the
# step's ends and their derivatives held as its FSAL pair (`k == [fsalfirst,
# fsallast]`, KenCarp4) leaves the trajectory between the step's ends in two
# ways. It starts from `fsalfirst`, which the integrator re-evaluates as `f(uₙ)`
# after every step whose callbacks leave the derivative-discontinuity flag
# raised; in a stiff direction that evaluation carries the stage solve's
# residual amplified by `|hλ|`, and the interpolant spreads it over the step.
# And the Hermite covers the differential rows only: the algebraic rows are
# interpolated linearly between the ends, off the values their constraints give
# at the interpolated differential rows (the cross section off its law of the
# interpolated conversion history). Inside a long step the pore gas of the
# surface cell then lies far from its quasi-steady inventory, or the pore
# volume off the cross section's, and the face flux with them, though the
# step's ends do not. The saved states inside a step and the points where a
# recorder reads the interpolant start from the method's own derivative at `uₙ`, the
# previous step's `fsallast`, wherever no event moved or modified the state
# there, and take their algebraic rows from their constraints (`algebraic`, in
# a workspace of its own); the saved states of a step an event ends or
# modifies keep the integrator's own interpolant. The integrator's interpolant
# is restored after each reading, so the trajectory is unchanged.
const _AlgebraicWrapper = FunctionWrapper{Nothing,Tuple{_StateVector,Float64}}

mutable struct MethodDerivative
    k::Vector{Float64}
    swap::Vector{Float64}
    valid::Bool
    events::Int
    algebraic::_AlgebraicWrapper
end

MethodDerivative(u0::AbstractVector, algebraic::_AlgebraicWrapper) =
    MethodDerivative(zeros(length(u0)), zeros(length(u0)), false, 0, algebraic)

# The algebraic rows of a state at time `t` from their constraints given its
# differential rows (`_consistent_algebraic!`), in a workspace of its own. Where
# a residual of that solve raises a transport failure, the rows it has not
# reached keep the interpolant's values, and the reader's own evaluation of the
# state meets the failure again.
function _algebraic_rows(def::ResidualDefinition, T0)
    ws = ResidualWorkspace(def, T0)
    return _AlgebraicWrapper((u, t) -> begin
        try
            _consistent_algebraic!(u, def, ws, t)
        catch failure
            failure isa TransportFailure || rethrow()
        end
        return nothing
    end)
end

# Whether the integrator's interpolant is the Hermite of its FSAL pair.
@inline _hermite_fsal(integrator) =
    length(integrator.k) == 2 &&
    integrator.k[1] === integrator.fsalfirst &&
    integrator.k[2] === integrator.fsallast

# The state at `τ` on the current step's interpolant, under a Hermite of the
# FSAL pair started from the method's derivative where it is known and with
# its algebraic rows from their constraints; the integrator's own left as it
# was.
function _interpolated(integrator, d::MethodDerivative, τ)
    _hermite_fsal(integrator) || return integrator(τ)
    k = integrator.k[1]
    d.valid && (copyto!(d.swap, k); copyto!(k, d.k))
    u = integrator(τ)
    d.valid && copyto!(k, d.swap)
    d.algebraic(u, τ)
    return u
end

# After the step's callbacks: the states the step saved inside it (before its
# first discrete callback, on the integrator's interpolant) again by
# `_interpolated`, unless an event ended or modified the step (a continuous
# callback fired, which also rebuilds the interpolant, or a deactivation,
# `events` those so far); then the step's end derivative as the next step's
# start, valid on the same terms.
function _resave_step!(integrator, d::MethodDerivative, events::Int)
    _hermite_fsal(integrator) || return nothing
    intact = integrator.event_last_time == 0 && events == d.events
    if intact
        sol = integrator.sol
        for i = integrator.saveiter:-1:1
            τ = sol.t[i]
            τ > integrator.tprev || break
            τ < integrator.t && copyto!(sol.u[i], _interpolated(integrator, d, τ))
        end
    end
    copyto!(d.k, integrator.k[2])
    d.valid = intact
    d.events = events
    return nothing
end

# The three-point Gauss–Legendre nodes and weights on [−1, 1].
const _GAUSS3 = ((-sqrt(3 / 5), 5 / 9), (0.0, 8 / 9), (sqrt(3 / 5), 5 / 9))

const _RatesWrapper = FunctionWrapper{Nothing,Tuple{Vector{Float64},_StateVector,Float64}}
const _SlopesWrapper = FunctionWrapper{
    Nothing,
    Tuple{Matrix{Float64},_StateVector,Float64,Vector{_StateVector}},
}
const _SpeciesWrapper = FunctionWrapper{Vector{Float64},Tuple{_StateVector,Float64}}
const _PairWrapper = FunctionWrapper{NTuple{2,Float64},Tuple{_StateVector,Float64}}
const _ScalarWrapper = FunctionWrapper{Float64,Tuple{_StateVector}}

# The rates the recorder integrates, read from the residual `ws` holds with
# element type `T`: the live region's enthalpy rate and mass outflow
# (`ledger_rates`), then for each gas species `ids[g]` its production in the
# live cells, and the mass the live boundary faces let out and let in.
function _recorded_rates!(R::AbstractVector{T}, def::ResidualDefinition, ws, ids) where {T}
    ds, c = buffers(ws, def, T)
    R[1], R[2] = ledger_rates(def, c, ds)
    topo = def.setup.topology
    ng = length(ids)
    for (g, j) in enumerate(ids)
        R[2+g] = sum(
            (c.S_mass[j, i] for i in eachindex(ds.active) if ds.active[i]);
            init = zero(T),
        )
        R[2+ng+g] = zero(T)
        R[2+2ng+g] = zero(T)
        for f0 = 1:n_faces(topo)
            topo.faces[f0].cells[2] == 0 || continue
            f = live_face(topo, ds.active, f0)
            f == 0 && continue
            N =
                Outputs._outward_sign(topo, ds.active, f) *
                c.F_mass[j, f] *
                ds.geometry.face_area[f]
            # What the face lets out and what it lets in, chosen by the flux's
            # value: a flux of zero adds the constant zero to both, whatever
            # derivatives it carries.
            v = ForwardDiff.value(N)
            R[2+ng+g] += v <= 0 ? zero(T) : N
            R[2+2ng+g] += v >= 0 ? zero(T) : -N
        end
    end
    return R
end

# The tag of the dual numbers that carry a step's stage increments. A
# derivative the residual takes of them (a `ForwardDiff.Tag`) is the outer
# dual of the two, as under the colored Jacobian's tag.
struct _StageTag end
ForwardDiff.:≺(::Type{_StageTag}, ::Type{<:ForwardDiff.Tag}) = true
ForwardDiff.:≺(::Type{<:ForwardDiff.Tag}, ::Type{_StageTag}) = false

# The derivatives of the recorded rates at `(u, t)` along each stage increment
# `ks[i]`, into column `i` of `G`: one residual in dual numbers whose partials
# are the increments.
function _recorded_slopes!(G, u, t, ks, def, ws, ids, ::Val{N}) where {N}
    D = ForwardDiff.Dual{_StageTag,Float64,N}
    x = [D(u[j], ForwardDiff.Partials(ntuple(i -> ks[i][j], Val(N)))) for j in eachindex(u)]
    residual!(similar(x), x, def, t, ws)
    R = _recorded_rates!(Vector{D}(undef, size(G, 1)), def, ws, ids)
    for i = 1:N, m in axes(G, 1)
        G[m, i] = ForwardDiff.partials(R[m], i)
    end
    return nothing
end

# A conservation recorder bound to a set-up problem: the recorded rates at a
# state, their derivative in time there and their derivatives along given
# directions, each from a residual evaluation, and the live region's
# inventories, from the mapped state alone, all in a workspace of its own so the
# integrator's is untouched; the
# conditions of the events that can end a step early (those of `_crossings`),
# each crossing zero downward; the integrals of the step
# read last, whole and up to such a crossing; and whether the live
# inventories are linear in the state (the inventory form).
struct _BoundRecorder
    rec::ConservationRecorder
    rates::_RatesWrapper
    time_rates::_RatesWrapper
    slopes::_SlopesWrapper
    inventories::_PairWrapper
    crossings::Vector{_ScalarWrapper}
    species_inventories::_SpeciesWrapper
    whole::Vector{Float64}
    part::Vector{Float64}
    linear::Bool
end

function _BoundRecorder(rec::ConservationRecorder, cp::PreparedProblem, crossings)
    def = cp.def
    ws = ResidualWorkspace(def, cp.T0)
    ext = _extension(def)
    du = zeros(length(cp.u0))
    ids = gas_component_indices(def.setup.material.components)
    n = 2 + 3length(ids)
    rates = _RatesWrapper((R, u, t) -> begin
        residual!(du, u, def, t, ws)
        _recorded_rates!(R, def, ws, ids)
        return nothing
    end)
    # The derivative in time the integrator's own takes (`_time_derivative`):
    # zero for a residual that does not read the time, otherwise the
    # difference of `_time_step`, both residuals started from the same
    # temperatures.
    reads = _reads_time(cp)
    t_start, t_end = Float64.(cp.problem.tspan)
    ahead, here, warm = zeros(n), zeros(n), copy(ws.T_warm)
    time_rates = _RatesWrapper((Rt, u, t) -> begin
        if reads
            h = _time_step(t, t_start, t_end)
            copyto!(warm, ws.T_warm)
            rates(ahead, u, t + h)
            copyto!(ws.T_warm, warm)
            rates(here, u, t)
            copyto!(ws.T_warm, warm)
            @. Rt = (ahead - here) / h
        else
            fill!(Rt, 0.0)
        end
        return nothing
    end)
    slopes = _SlopesWrapper(
        (G, u, t, ks) -> begin
            _recorded_slopes!(G, u, t, ks, def, ws, ids, Val(length(ks)))
            return nothing
        end,
    )
    inventories = _PairWrapper((u, t) -> begin
        ds, _ = buffers(ws, def, Float64)
        derive!(ds, u, def.layout, def.setup)
        return live_inventories(def, ext, ds, u)
    end)
    species_inventories = _SpeciesWrapper(
        (u, t) -> begin
            ds, _ = buffers(ws, def, Float64)
            derive!(ds, u, def.layout, def.setup)
            [
                sum((ds.m[j, i] for i in eachindex(ds.active) if ds.active[i]); init = 0.0) for j in ids
            ]
        end,
    )
    rec.species = [def.setup.material.components[j].name for j in ids]
    rec.species_production = zeros(length(ids))
    rec.species_escape = zeros(length(ids))
    rec.species_ingress = zeros(length(ids))
    rec.species_initial = species_inventories(cp.u0, Float64(cp.problem.tspan[1]))
    rec.species_final = copy(rec.species_initial)
    rec.step_species = zeros(3length(ids))
    rec.cut_species = copy(rec.step_species)
    rec.mass_outflow, rec.energy_inflow, rec.steps = 0.0, 0.0, 0
    rec.reading, rec.cut, rec.failed = false, NaN, false
    t0 = Float64(cp.problem.tspan[1])
    rec.t_done = t0
    rec.initial = rec.final = inventories(cp.u0, t0)
    return _BoundRecorder(
        rec,
        rates,
        time_rates,
        slopes,
        inventories,
        collect(_ScalarWrapper, crossings),
        species_inventories,
        zeros(n),
        zeros(n),
        energy_state(def.layout) isa EnthalpyState,
    )
end

# The integrals of the recorded rates over the step the integrator just took,
# into `b.whole`, and up to `cut` inside it (unless `cut` is NaN) into
# `b.part`. A Runge–Kutta or Rosenbrock step changes a linear function of the
# state by the method's own quadrature of that function's rate over the
# step's stages, which an interpolant of the step does not reproduce between
# its ends. In the inventory form every live inventory is linear in the state
# and its rate a sum of the residual's rows, so where the recorder reads the
# method's stages (`_stage_integrals!`: KenCarp4 and Rodas5P) it integrates the
# rates by that quadrature and the ledgers close to the stage solves'
# residuals. In the temperature form the energy inventory is not linear in
# the state: no reading closes its ledger, which falls with the tolerance at
# the method's order, and under the default Rodas5P the stage quadrature is no
# closer to it than the interpolant across the decks measured. There, and
# under any other method, the recorder reads the step's interpolant as the
# saved states do (`_interpolated`) by three-point Gauss–Legendre quadrature.
function _step_integrals!(b::_BoundRecorder, d::MethodDerivative, integrator, cut)
    b.linear && _stage_integrals!(b, integrator, integrator.cache, cut) && return nothing
    _gauss_integrals!(b.whole, b, d, integrator, integrator.tprev, integrator.t)
    isnan(cut) || _gauss_integrals!(b.part, b, d, integrator, integrator.tprev, cut)
    return nothing
end

function _gauss_integrals!(out, b::_BoundRecorder, d::MethodDerivative, integrator, t0, t1)
    fill!(out, 0.0)
    r = similar(out)
    for (x, w) in _GAUSS3
        τ = (t0 + t1) / 2 + (t1 - t0) / 2 * x
        b.rates(r, _interpolated(integrator, d, τ), τ)
        out[1] += w * r[1]
        out[2] += w * r[2]
        for m = 3:length(out)
            out[m] += (w * (t1 - t0) / 2) * r[m]
        end
    end
    out[1] *= (t1 - t0) / 2
    out[2] *= (t1 - t0) / 2
    return out
end

_stage_integrals!(b::_BoundRecorder, integrator, cache, cut) = false

# KenCarp4, stiffly accurate with an explicit first stage, steps by
# `uₙ₊₁ = uₙ + Σᵢ aₛᵢ zᵢ` over its stage states `Y₁ = uₙ`,
# `Yᵢ = uₙ + Σⱼ≤ᵢ aᵢⱼ zⱼ`, `Yₛ = uₙ₊₁`, each increment `zᵢ = h f(Yᵢ)` to the
# tolerance of its Newton solve; the rates are integrated as `h Σᵢ aₛᵢ R(Yᵢ)`.
# Up to a crossing the integral follows the cubic Hermite the integrator
# places the state there by, with the rates at the step's ends as its
# derivatives.
function _stage_integrals!(b::_BoundRecorder, integrator, cache::ESDIRKIMEXCache, cut)
    tab = cache.tab
    integrator.alg isa KenCarp4 &&
    tab.explicit_first_stage &&
    tab.stiffly_accurate &&
    _hermite_fsal(integrator) || return false
    s = tab.s
    t0 = integrator.tprev
    h = integrator.t - t0
    n = length(b.whole)
    R = zeros(n, s)
    r = zeros(n)
    Y = similar(integrator.u)
    for i = 1:s
        if i == 1
            copyto!(Y, integrator.uprev)
        elseif i == s
            copyto!(Y, integrator.u)
        else
            copyto!(Y, integrator.uprev)
            for j = 1:i
                @. Y += tab.Ai[i, j] * cache.zs[j]
            end
        end
        b.rates(r, Y, t0 + tab.c[i] * h)
        R[:, i] .= r
    end
    for m = 1:n
        b.whole[m] = h * sum(tab.Ai[s, i] * R[m, i] for i = 1:s)
    end
    if !isnan(cut)
        θ = (cut - t0) / h
        for m = 1:n
            Q = b.whole[m]
            b.part[m] =
                θ * Q +
                θ * (θ - 1) * ((1 - 2θ) * Q + (θ - 1) * h * R[m, 1] + θ * h * R[m, s])
        end
    end
    return true
end

# Rodas5P solves each stage `(M/(hγ) − J) kᵢ = f(Uᵢ) + h dᵢ ∂ₜf + Σⱼ<ᵢ (cᵢⱼ/h) M kⱼ`
# at `Uᵢ = uₙ + Σⱼ<ᵢ aᵢⱼ kⱼ`, `J` and `∂ₜf` taken at `(uₙ, tₙ)`, and steps by
# `uₙ₊₁ = uₙ + Σᵢ bᵢ kᵢ`. The integral of the rates is what the same stages
# give a differential row `Q' = R` appended to the system, with its Jacobian
# row `∂R/∂u` exact (`slopes`, in dual numbers) and its derivative in time the
# integrator's difference (`time_rates`):
# `eᵢ = hγ (R(Uᵢ) + h dᵢ ∂ₜR + Σⱼ<ᵢ (cᵢⱼ/h) eⱼ + ∂R/∂u·kᵢ)`, the step's integral
# `Σᵢ bᵢ eᵢ`. Where `R` is a sum of the residual's rows, the appended row is
# that sum of the state's rows plus a constant, to the round-off of the linear
# solves. Up to a crossing the integral follows the method's dense output, the
# rows `H` the integrator builds the state's from.
function _stage_integrals!(
    b::_BoundRecorder,
    integrator,
    cache::RosenbrockMutableCache,
    cut,
)
    tab = cache.tab
    integrator.alg isa Rodas5P && size(tab.H, 1) == 3 || return false
    ks = cache.ks
    s = length(ks)
    t0 = integrator.tprev
    h = integrator.t - t0
    n = length(b.whole)
    G, e = zeros(n, s), zeros(n, s)
    Rt, r = zeros(n), zeros(n)
    b.time_rates(Rt, integrator.uprev, t0)
    b.slopes(G, integrator.uprev, t0, ks)
    U = similar(integrator.u)
    for i = 1:s
        copyto!(U, integrator.uprev)
        for j = 1:(i-1)
            @. U += tab.A[i, j] * ks[j]
        end
        b.rates(r, U, t0 + tab.c[i] * h)
        for m = 1:n
            acc = r[m] + h * tab.d[i] * Rt[m] + G[m, i]
            for j = 1:(i-1)
                acc += tab.C[i, j] / h * e[m, j]
            end
            e[m, i] = h * tab.gamma * acc
        end
    end
    for m = 1:n
        b.whole[m] = sum(tab.b[i] * e[m, i] for i = 1:s)
    end
    if !isnan(cut)
        θ = (cut - t0) / h
        for m = 1:n
            q1, q2, q3 = (sum(tab.H[j, i] * e[m, i] for i = 1:s) for j = 1:3)
            b.part[m] = θ * b.whole[m] + θ * (1 - θ) * (q1 + θ * (q2 + θ * q3))
        end
    end
    return true
end

# Reads the step that just ended, once, before its events: where an event
# condition first crosses zero inside it, found by bisection on the
# integrator's interpolant (the one the events locate their roots on), and
# the step's integrals, whole and up to that crossing. A residual that raises
# a `TransportFailure` at a state the integrals read (a stage or a point of the
# interpolant, which the integrator's own evaluations need not include)
# leaves both integrals `NaN`, so that the ledger is unknown from that step
# on, with a warning the first time.
function _read_step!(b::_BoundRecorder, d::MethodDerivative, u, t, integrator)
    rec = b.rec
    (t == integrator.t > integrator.tprev) || return nothing
    rec.reading && integrator.tprev == rec.tprev && return nothing
    rec.reading, rec.t, rec.tprev = true, t, integrator.tprev
    rec.cut = NaN
    for g in b.crossings
        (g(u) <= 0 && g(integrator.uprev) > 0) || continue
        lo, hi = integrator.tprev, t
        for _ = 1:60
            mid = (lo + hi) / 2
            g(integrator(mid)) > 0 ? (lo = mid) : (hi = mid)
        end
        (isnan(rec.cut) || hi < rec.cut) && (rec.cut = hi)
    end
    try
        _step_integrals!(b, d, integrator, rec.cut)
    catch err
        err isa TransportFailure || rethrow()
        fill!(b.whole, NaN)
        fill!(b.part, NaN)
        rec.failed ||
            @warn "integrate(): the conservation ledger is unknown from t = $(integrator.tprev) on: the residual inside the step to t = $t raised $(sprint(showerror, err))"
        rec.failed = true
    end
    species = 3:length(b.whole)
    rec.step = (b.whole[1], b.whole[2])
    copyto!(rec.step_species, view(b.whole, species))
    if !isnan(rec.cut)
        rec.to_cut = (b.part[1], b.part[2])
        copyto!(rec.cut_species, view(b.part, species))
    end
    return nothing
end

# Commits the step after its events: its whole integrals when it ran to its
# end, those up to the crossing when an event ended it there, `NaN` when
# neither accounts for it; then the inventories after it.
function _commit_step!(b::_BoundRecorder, integrator)
    rec = b.rec
    t = integrator.t
    on = rec.reading && integrator.tprev == rec.t_done
    if on && t == rec.t
        add = rec.step
        sp=rec.step_species
    elseif on && t < rec.t && !isnan(rec.cut) && isapprox(t, rec.cut; rtol = 1e-10)
        add = rec.to_cut
        sp=rec.cut_species
    else
        add = (NaN, NaN)
        sp=fill(NaN, length(rec.step_species))
    end
    ng=length(rec.species)
    rec.species_production .+= @view sp[1:ng]
    rec.species_escape .+= @view sp[(ng+1):2ng]
    rec.species_ingress .+= @view sp[(2ng+1):3ng]
    rec.species_final=b.species_inventories(integrator.u, t)
    rec.energy_inflow += add[1]
    rec.mass_outflow += add[2]
    rec.steps += 1
    rec.t_done, rec.reading = t, false
    rec.final = b.inventories(integrator.u, t)
    return nothing
end

# The reader: a continuous callback whose condition never crosses zero, so it
# sees every step's end before the step's events and never fires.
_reader(b::_BoundRecorder, d::MethodDerivative) = ContinuousCallback(
    (u, t, integrator) -> (_read_step!(b, d, u, t, integrator); 1.0),
    integrator -> nothing;
    save_positions = (false, false),
    interp_points = 0,
)

# The recorders among a solve's `callback`, and the rest of it.
_split_recorders(::Nothing) = (ConservationRecorder[], nothing)
_split_recorders(rec::ConservationRecorder) = ([rec], nothing)
_split_recorders(callback) = (ConservationRecorder[], callback)
function _split_recorders(callbacks::Tuple)
    recs = ConservationRecorder[c for c in callbacks if c isa ConservationRecorder]
    rest = Tuple(c for c in callbacks if !(c isa ConservationRecorder))
    return recs,
    isempty(rest) ? nothing : length(rest) == 1 ? only(rest) : CallbackSet(rest...)
end
