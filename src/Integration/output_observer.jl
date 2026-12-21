# ============================================================================
# The outputs of a solve on a mesh of more than one dimension
# ============================================================================

# A schedule of times, read as the integrator reads `saveat`: a spacing `Δ`
# is every `t₀ + kΔ` up to the end and the start; a vector is its times inside
# the span, and the start where it lists it; an empty vector is every accepted
# step and the start.
struct _Schedule
    times::Vector{Float64}
    start::Bool
    every::Bool
end

function _Schedule(s, tspan)
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    if s isa Number
        Δ = abs(Float64(s))
        return _Schedule(collect(Float64, (t0+Δ):Δ:t1), true, false)
    end
    v = unique!(sort!(collect(Float64, s)))
    isempty(v) && return _Schedule(Float64[], true, true)
    return _Schedule(filter(t -> t0 < t <= t1, v), t0 in v, false)
end

# The number of times a schedule records on a span that ends at `t1`, the end
# counted once whether or not the schedule lists it; `nothing` for every
# accepted step.
_count(s::_Schedule, t1) =
    s.every ? nothing :
    length(s.times) + s.start + (isempty(s.times) || last(s.times) != Float64(t1))

# The output observer: the series at the output times, each from one residual
# evaluation in a definition and a workspace of its own, and the states at
# the snapshot times. Its definition's thermal boundary kernel has boundary
# states of its own, so nothing it evaluates is read by the integrator's
# evaluations.
mutable struct _OutputObserver{Dd<:ResidualDefinition,W<:ResidualWorkspace,C}
    def::Dd
    ws::W
    du::Vector{Float64}
    ctx::C
    output::_Schedule
    snapshot::_Schedule
    store::SnapshotStore
    series::Outputs._Series
    t::Vector{Float64}
    next_output::Int
    next_snapshot::Int
end

# The bytes a store of `count` snapshots of `S` rows holds.
_store_bytes(count, S) = 8.0 * count * (S + 1)
const _STORE_REPORT = 1e9

function _report_store(count, S)
    bytes = _store_bytes(count, S)
    bytes > _STORE_REPORT &&
        @info "integrate(): the snapshots hold $(round(bytes / 1e9; digits = 2)) GB ($count states of $S rows)"
    return nothing
end

function _OutputObserver(
    cp::PreparedProblem,
    saveat,
    snapshots,
    snapshot_file,
    surface,
    back,
    outflow,
    probes::Vector{ProbeLocation},
)
    def = Outputs._observer_definition(cp.def)
    tspan = cp.problem.tspan
    output = _Schedule(saveat, tspan)
    snapshot = snapshots === nothing ? output : _Schedule(snapshots, tspan)
    count = _count(snapshot, tspan[2])
    S = state_length(def.layout)
    count === nothing || _report_store(count, S)
    store = SnapshotStore(def; file = snapshot_file)
    surface, back = series_tags(def.setup.topology; surface, back)
    ctx = Outputs._SeriesContext(def, surface, back, outflow, probes)
    capacity = something(_count(output, tspan[2]), 64)
    return _OutputObserver(
        def,
        ResidualWorkspace(def, cp.T0),
        zeros(S),
        ctx,
        output,
        snapshot,
        store,
        Outputs._Series(ctx, def.setup.material, 0, 0, capacity),
        Float64[],
        1,
        1,
    )
end

# One entry of every series at the state `u` at time `t`. A residual that
# raises a `TransportFailure` there leaves that entry unknown, with a warning
# naming the time.
function _record_output!(o::_OutputObserver, u, t)
    k = length(o.t) + 1
    n = length(o.series.mass_loss_rate)
    k > n && (o.series = Outputs._resized(o.series, o.ctx, o.def.setup.material, n, 2n))
    try
        residual!(o.du, u, o.def, t, o.ws)
        Outputs._reduce!(o.series, k, u, t, o.def, o.ws, o.ctx)
    catch err
        err isa TransportFailure || rethrow()
        Outputs._unknown_entry!(o.series, k)
        @warn "integrate(): the outputs at t = $t are unknown: the residual there raised $(sprint(showerror, err))"
    end
    push!(o.t, Float64(t))
    return nothing
end

# The start, where the schedules include it.
function _start!(o::_OutputObserver, u0, t0)
    o.output.start && _record_output!(o, u0, t0)
    o.snapshot.start && take_snapshot!(o.store, t0, u0)
    return nothing
end
_start!(::Nothing, u0, t0) = nothing

# Whether the step ending at `t` reaches no time of schedule `s` from its
# `next` one.
_none_due(s::_Schedule, next::Int, t) =
    !s.every && (next > length(s.times) || s.times[next] > t)

# The times of schedule `s` from its `next` one that the step ending at `t`
# reaches: the step's end for every accepted step.
function _due(s::_Schedule, next::Int, t)
    s.every && return [Float64(t)]
    last = next - 1
    while last < length(s.times) && s.times[last+1] <= t
        last += 1
    end
    return s.times[next:last]
end

# The output and snapshot times of the step that just ended, `(tprev, t]`,
# each at the state the saving driver would save: on an intact step whose
# interpolant is the Hermite of its FSAL pair the method's own re-read
# (`_interpolated`), on any other step, one a stop event ended included, the
# integrator's interpolant, and at the step's end its state. The states inside
# the step are read once each, latest first, as `_resave_step!` re-reads a
# step's saved states (the algebraic rows' solve starts from the last one's),
# and recorded in time order.
function _observe_outputs!(o::_OutputObserver, integrator, d::MethodDerivative, events::Int)
    t = integrator.t
    _none_due(o.output, o.next_output, t) &&
        _none_due(o.snapshot, o.next_snapshot, t) &&
        return nothing
    outputs = _due(o.output, o.next_output, t)
    snapshots = _due(o.snapshot, o.next_snapshot, t)
    o.output.every || (o.next_output += length(outputs))
    o.snapshot.every || (o.next_snapshot += length(snapshots))
    times = unique!(sort!(vcat(outputs, snapshots)))
    isempty(times) && return nothing
    intact =
        _hermite_fsal(integrator) && integrator.event_last_time == 0 && events == d.events
    states = Vector{Vector{Float64}}(undef, length(times))
    for j in reverse(eachindex(times))
        τ = times[j]
        states[j] =
            τ == t ? integrator.u : intact ? _interpolated(integrator, d, τ) : integrator(τ)
    end
    for (τ, u) in zip(times, states)
        τ in outputs && _record_output!(o, u, τ)
        τ in snapshots && take_snapshot!(o.store, τ, u)
    end
    return nothing
end
_observe_outputs!(::Nothing, integrator, d, events) = nothing

# The state the solve ended on, where it is not recorded yet; then the store's
# file is closed and the size of a store of every step reported.
function _finish!(o::_OutputObserver, t_end, u_end)
    (isempty(o.t) || last(o.t) < t_end) && _record_output!(o, u_end, t_end)
    times = snapshot_times(o.store)
    (isempty(times) || last(times) < t_end) && take_snapshot!(o.store, t_end, u_end)
    close_snapshots!(o.store)
    o.snapshot.every && _report_store(length(times), o.store.length)
    return nothing
end
_finish!(::Nothing, t_end, u_end) = nothing

# The keywords the integrator saves by: on a line every output time
# (`saveat`), the solution reconstructed from the saved states afterwards; on
# a mesh of more dimensions the end state only, the observer keeping the rest.
_saving(::Nothing, saveat) =
    (; saveat = saveat isa Number ? Float64(saveat) : collect(Float64, saveat))
_saving(::_OutputObserver, saveat) = (; save_everystep = false, save_start = false)

"""
	snapshot(store::SnapshotStore, prepared::PreparedProblem, k) -> NamedTuple

The fields of snapshot `k` of `store` through the state mapping of the set-up
problem `prepared`: a store read back with [`open_snapshots`](@ref), without a
solution. The fields are those of [`snapshot`](@ref)`(sol, k)`.
"""
Outputs.snapshot(store::SnapshotStore, cp::PreparedProblem, k::Integer) =
    snapshot(store, cp.def, k)

"""
	open_snapshots(path, prepared::PreparedProblem) -> SnapshotStore

The store the snapshot file at `path` holds, refused unless it was written by
a solve of the problem `prepared` sets up.
"""
Outputs.open_snapshots(path::AbstractString, cp::PreparedProblem) =
    open_snapshots(path, cp.def)
