# ============================================================================
# The integrator's domain test: admissibility and constraint accuracy
# ============================================================================

"""
	inadmissible(u, layout, setup, abstol; pore_gas = true) -> Bool

Whether the state `u` lies outside the physical domain: a live component mass
more negative than its absolute tolerance, a live cell at or below absolute
zero ([`below_absolute_zero`](@ref)), or on a moving mesh a live cell that is
not valid, the Jacobian determinant of its map not positive at one of its
corners ([`invalid_corner`](@ref Pyrolysis.Meshes.invalid_corner); on a line,
crossed nodes), on a moving meridian section a node whose radius lies below
minus its position tolerance, or a non-positive cross-section area. Read from the raw
state, never through a guard: the trial temperatures keep a state outside the
domain evaluable, and this test keeps it from being accepted.

Each live cell is held to its own tolerances, a merge's receiver included:
it holds the merged cells' masses against its own `abstol`, which is what the
domain test holds every later proposal to ([`DomainCheck`](@ref)), so a state
after an event that this test accepts is one the integrator can continue
from. With `pore_gas = false` the masses of the gases in the pores are left
out: the domain test judges those by a gas's negative inventory over the mesh
([`DomainCheck`](@ref)), which an event does not raise.
"""
function inadmissible(
    u::AbstractVector,
    layout::StateLayout{NC},
    setup,
    abstol::Vector{Float64};
    pore_gas::Bool = true,
) where {NC}
    topo = setup.topology
    gases = _pore_gases(setup.material.components, setup.gas)
    @inbounds for i = 1:n_cells(layout)
        layout.mask[energy_index(layout, i)] || continue
        for j = 1:NC
            pore_gas || !(gases[j] && holds_gas(setup.mask, i)) || continue
            k = mass_index(layout, i, j)
            u[k] < -abstol[k] && return true
        end
        if is_moving(layout)
            invalid_corner(_state_corners(u, layout, topo, i)) == 0 || return true
        end
    end
    _negative_radius(u, layout, topo, abstol) == 0 || return true
    has_chi(layout) && u[area_index(layout)] <= 0 && return true
    return below_absolute_zero(u, layout, setup) != 0
end

# Which components are gases that move through the pores, one flag each. The
# components differ in type, so the loops over the cells read these flags:
# indexing the tuple of components at run time would dispatch at every cell.
@inline _pore_gases(components::Tuple, ::NoGasTransport) = map(_ -> false, components)
@inline _pore_gases(components::Tuple, ::GasTransport) = map(is_gas, components)

# The corner positions of cell `i` in the state `u` of a moving mesh.
@inline _state_corners(u, layout::StateLayout, topo::MeshTopology{D}, i::Int) where {D} =
    map(
        nd -> SVector{D}(ntuple(k -> u[position_index(layout, nd, k)], Val(D))),
        topo.cells[i].nodes,
    )

# The first node of a moving meridian section whose radius in `u` lies below
# minus its radial position tolerance, or zero. A node on the axis is held at
# `r = 0` by its row, and a factorisation can leave it a rounding below, which
# the tolerance admits. Zero on every other mesh, whose validity is its cells'
# corners alone.
_negative_radius(u, layout::StateLayout, topo::MeshTopology, abstol) = 0
function _negative_radius(u, layout::StateLayout, topo::MeshTopology{2,Cylindrical}, abstol)
    is_moving(layout) || return 0
    @inbounds for nd = 1:n_nodes(topo)
        k = position_index(layout, nd, 1)
        u[k] < -abstol[k] && return nd
    end
    return 0
end

# On a moving meridian section where no live cell of `u` is invalid (that
# cell is named instead), the domain monitor records the first node beyond its
# radial tolerance: the outcome `:invalid_cell` and a message naming the node
# and its radius. Nothing on every other mesh.
_record_negative_radius!(m, u, layout::StateLayout, topo::MeshTopology, abstol) = nothing
function _record_negative_radius!(
    m,
    u,
    layout::StateLayout,
    topo::MeshTopology{2,Cylindrical},
    abstol,
)
    nd = _negative_radius(u, layout, topo, abstol)
    nd == 0 && return nothing
    for i = 1:n_cells(layout)
        layout.mask[energy_index(layout, i)] || continue
        invalid_corner(_state_corners(u, layout, topo, i)) == 0 || return nothing
    end
    m.outcome = :invalid_cell
    m.message =
        "node $nd lies at the negative radius $(u[position_index(layout, nd, 1)]), " *
        "beyond its position tolerance"
    return nothing
end

# On a mesh of more than one dimension, the domain monitor records the first
# live cell of `u` that is not valid and its corner, as it records a cell at or
# below absolute zero: the outcome `:invalid_cell` and a message naming them. A
# line's crossed nodes are reported as they are, with no outcome.
_record_invalid_cell!(m, u, layout, topo::MeshTopology{1}) = nothing
function _record_invalid_cell!(m, u, layout, topo::MeshTopology)
    is_moving(layout) || return nothing
    for i = 1:n_cells(layout)
        layout.mask[energy_index(layout, i)] || continue
        a = invalid_corner(_state_corners(u, layout, topo, i))
        a == 0 && continue
        m.outcome = :invalid_cell
        m.message =
            "cell $i is not valid: the Jacobian of its map is not positive at its " *
            "corner node $(topo.cells[i].nodes[a])"
        return nothing
    end
    return nothing
end

"""
	below_absolute_zero(u, layout, setup) -> Int

The first live cell of the state `u` whose temperature is at or below
absolute zero, or zero when there is none: its energy state at or below that
of zero kelvin at its masses, the relation the caloric inversion inverts
([`energy_state_value`](@ref)), read from the raw state without inverting it.
"""
function below_absolute_zero(u::AbstractVector, layout::StateLayout{NC}, setup) where {NC}
    energy = energy_state(layout)
    @inbounds for i = 1:n_cells(layout)
        k = energy_index(layout, i)
        layout.mask[k] || continue
        m = ntuple(j -> u[mass_index(layout, i, j)], Val(NC))
        u[k] <= energy_state_value(energy, setup, 0.0, m, i) && return i
    end
    return 0
end

"""
	ConstraintMonitor

What the domain test saw: the largest scaled constraint residual of the last
proposed state it tested (`last`) and of every accepted one (`largest`), the
steps it rejected on admissibility or on a constraint (`rejections`), the
current run of consecutive constraint rejections, the live cell at or below
absolute zero in the last proposal if it was rejected for one (`cold`, zero
otherwise) and its time, and, once the solve cannot go on, the diagnostic the
step observer ends it with. `transport` counts the evaluations of the residual
and of its Jacobian that raised a `TransportFailure`: each refused its step,
unless a Newton iteration started again past it, or ended the solve where it
tested a fixed step or the state a deactivation left; `transport_message` and
`transport_t` describe the last of them.
"""
mutable struct ConstraintMonitor
    last::Float64
    largest::Float64
    rejections::Int
    consecutive::Int
    cold::Int
    cold_t::Float64
    failed::Bool
    message::String
    outcome::Symbol
    transport::Int
    transport_message::String
    transport_t::Float64
end

ConstraintMonitor() =
    ConstraintMonitor(0.0, 0.0, 0, 0, 0, NaN, false, "", :none, 0, "", NaN)

# An evaluation of the residual or of its Jacobian raised a transport failure.
function _transport_failed!(m::ConstraintMonitor, failure::TransportFailure, t)
    m.transport += 1
    m.transport_message = sprint(showerror, failure)
    m.transport_t = Float64(t)
    return m
end

"""
	MAX_CONSTRAINT_REJECTIONS

Consecutive steps rejected on a constraint residual, the pore volume, a gas
below zero or a boundary pressure after which the solve ends with
`ReturnCode.Failure`.
"""
const MAX_CONSTRAINT_REJECTIONS = 50

# Whether the integrator's error test accepts its current proposal.
const _ErrorTestWrapper = FunctionWrapper{Bool,Tuple{}}

"""
	DomainCheck(cp::PreparedProblem; max_consecutive = MAX_CONSTRAINT_REJECTIONS)

The integrator's `isoutofdomain` test. A proposed state is rejected, and the
step shrunk by the controller's minimum factor, when

- it is [`inadmissible`](@ref), the gases in the pores apart, a live cell at
  or below absolute zero included (recorded in the monitor, so a solve that
  cannot pass it says so);
- a gas-bearing cell lacks resolved physical pore volume above twice the
  divisor floor plus its mass/thermal/geometry uncertainty;
- a gas mass of such a cell lies below zero by more than its share of the
  pressure tolerance, at the proposed state or at the initial one (its
  absolute tolerance), and the gas's negative inventory, its negative masses
  summed over the mesh, exceeds the smaller of the inventory of the state the
  step starts from, plus a hundredth of itself (or `rtol`, where that is
  larger), and the sum of the gas's absolute tolerances. The pressure of a
  fixed negative mass falls as its cell heats or its pores close, and gas
  crosses to the cells where it is lowest, so a cell can pass its limit without
  an error of any step, and no smaller step would keep it from there; the
  inventory does not grow by any of it;
- a reconstructed boundary pressure is negative;
- the residual's evaluation raises a `TransportFailure`, a face's transport
  solve having no qualified root there;
- an algebraic row's residual exceeds `rtol · S + a`, with `S` its own
  equation's scale and `a` the absolute tolerance of its unknown in the
  residual's units ([`constraint_residual`](@ref)), or is not finite.

The test reads only the proposals the integrator's error test accepts, once
bound to the integrator ([`bind_error_test!`](@ref)): the integrator evaluates
it after the error estimate, and a step it rejects is cut by the controller's
smallest factor, so a proposal the error test rejects is left to that test
and its controller's own cut. The residual is evaluated once per tested
state. After more than `max_consecutive` consecutive rejections on the pore
volume, a gas below zero, the boundary pressure or a constraint the state is
accepted and the monitor marked failed, and the step observer ends the solve.

The end of the declared transport domain is not a rejection: the solve ends
there, at the crossing located by an event on [`transport_margin`](@ref),
which each evaluation stores with the residual it remembers.
"""
struct DomainCheck{D<:ResidualDefinition,W<:ResidualWorkspace,M<:DerivedState,A<:Tuple}
    def::D
    ws::W
    du::Vector{Float64}
    state::Vector{Float64}
    time::Base.RefValue{Float64}
    abstol::Vector{Float64}
    reltol::Float64
    balance_cell::Vector{Int}
    max_consecutive::Int
    monitor::ConstraintMonitor
    error_test::Base.RefValue{_ErrorTestWrapper}
    gas::Vector{Int}
    gas_masses::Vector{Float64}
    evaluations::Base.RefValue{Int}
    margin::Base.RefValue{Tuple{Float64,Int}}
    read_state::Vector{Float64}
    read_valid::Base.RefValue{Bool}
    read_margin::Base.RefValue{Tuple{Float64,Int}}
    mapped::M
    materials::A
    accepted::Base.RefValue{Vector{Float64}}
end

# The gas components' indices and molar masses. The components differ in type, so
# the per-cell loops read these plain vectors: indexing the tuple at run time would
# dispatch at every cell.
function _gas_data(material)
    comps = material.components
    gas = collect(Int, gas_component_indices(comps))
    return gas, Float64[molar_mass(comps[j]) for j in gas]
end

function DomainCheck(cp; max_consecutive::Int = MAX_CONSTRAINT_REJECTIONS)
    def = cp.def
    layout = def.layout
    balance = zeros(Int, n_nodes(layout))
    cl = def.closure
    if cl isa BalanceRowClosure && !(cl.correction isa PrescribedCorrection)
        for k in cl.order
            balance[cl.row_node[k]] = k
        end
    end
    gas, gas_masses = _gas_data(def.setup.material)
    return DomainCheck(
        def,
        cp.ws,
        zeros(state_length(layout)),
        zeros(state_length(layout)),
        Ref(NaN),
        cp.abstol,
        cp.reltol,
        balance,
        max_consecutive,
        ConstraintMonitor(),
        Ref(_ErrorTestWrapper(() -> true)),
        gas,
        gas_masses,
        Ref(0),
        Ref((Inf, 0)),
        zeros(state_length(layout)),
        Ref(false),
        Ref((Inf, 0)),
        DerivedState{Float64}(layout, def.setup, copy(cp.ws.T_warm)),
        domain_materials(
            cp.problem.material,
            def.setup.material,
            def.setup.topology,
            _gas_frames(def.kernels),
        ),
        Ref(Float64[]),
    )
end

# The gas transport's table of frames at the faces: `nothing` where gas does
# not move or each cell has one set of coefficients.
function _gas_frames(kernels)
    transport = find_kernel(GasTransportKernel, kernels)
    return transport === nothing ? nothing : transport.frames
end

"""
	domain_materials(given, material, topology, frames = nothing) -> Tuple

The materials along which a cell's transport domain is read
([`transport_domain`](@ref)): `material`, the set-up material, and on a mesh of
more than one dimension the material along each axis of `given`, the problem's
material ([`along_axis`](@ref)), whose coefficients enter a flux and whose
transport-matrix membership ([`participates_in_transport`](@ref)) differs from
that of every material before it. Each axis mixes its coefficients over its own
members, so the domain ends where it ends along any such axis. `frames` is the
gas transport's table of frames at the faces: an axis normal to the mesh's
directions at every face (the depth of a planar section along a material axis)
carries a weight of zero at every face, its coefficients enter no flux, and the
domain is not read along it; without a table, along all three.
"""
function domain_materials(
    given::Material,
    material::Material,
    topology::MeshTopology,
    frames = nothing,
)
    topology isa MeshTopology{1} && return (material,)
    members(m) = map(participates_in_transport, m.components)
    out = Any[material]
    for a in _flux_axes(frames)
        along = along_axis(given, a)
        any(m -> members(m) == members(along), out) || push!(out, along)
    end
    return Tuple(out)
end

"""
	evaluate!(check::DomainCheck, u, t) -> du

The residual at `(u, t)` into the check's buffer, remembered with the state's
[`transport_margin`](@ref): the state an accepted step ends on is the state the
next step starts from, whose right-hand side the integrator asks for again, and
a rejected step asks for it once more ([`reuse!`](@ref)); the transport
domain's event reads the margin there ([`domain_margin`](@ref)).
"""
function evaluate!(check::DomainCheck, u, t)
    check.evaluations[] += 1
    residual!(check.du, u, check.def, t, check.ws)
    copyto!(check.state, u)
    check.time[] = t
    check.margin[] = transport_margin(check, check.ws.derived, check.def.setup.gas)
    return check.du
end

"""
	transport_margin(check, ds, gas) -> (margin, cell)

The smallest margin of a live cell of the derived state `ds` that holds gas
to the end of the declared transport domain ([`transport_domain`](@ref)), and that cell: with
`hi = blend[2]`, the matrix occupancy's `(q − hi)/hi`, and with an endpoint the
larger of that and `(s_max − s)/hi`, `s` the skeletal occupancy and `s_max` the
endpoint's `max_skeletal_occupancy`; a cell's margin is the smallest over the
materials its domain is read along ([`domain_materials`](@ref)). Continuous in
the state, and negative exactly where the domain has ended; `(Inf, 0)` without
gas transport.
"""
transport_margin(check::DomainCheck, ds::DerivedState, ::NoGasTransport) = (Inf, 0)
function transport_margin(
    check::DomainCheck,
    ds::DerivedState{NC},
    model::GasTransport,
) where {NC}
    mask = check.def.setup.mask
    margin, cell = Inf, 0
    for i = 1:n_cells(check.def.layout)
        ds.active[i] || continue
        holds_gas(mask, i) || continue
        ξ = ntuple(j -> ds.m[j, i] / ds.V[i], Val(NC))
        x = mapreduce(
            material -> _domain_margin(transport_domain(ξ, ds.T[i], material), model),
            min,
            check.materials,
        )
        x < margin && ((margin, cell) = (x, i))
    end
    return margin, cell
end

# The margin of a cell's transport domain `domain` to its end under `model`.
function _domain_margin(domain, model::GasTransport)
    hi = model.blend[2]
    endpoint = model.endpoint
    x = (domain.q - hi) / hi
    endpoint === nothing ||
        (x = max(x, (endpoint.max_skeletal_occupancy - domain.skeletal) / hi))
    return x
end

"""
	domain_margin(check, u) -> (margin, cell)

The [`transport_margin`](@ref) of the state `u`, which depends on the state
alone: the one [`evaluate!`](@ref) stored when `u` is the state it remembers
(the end of a step the domain test accepted), the one read last when `u` is
that state (the start of the next step), and otherwise mapped from `u`
([`derive!`](@ref)) into the check's own derived state, whose caloric inversion
starts from temperatures of its own: a read leaves the residual's workspace as
it was, so the trajectory of a solve that does not cross is the one without
the transport domain's event.
"""
function domain_margin(check::DomainCheck, u)
    check.def.setup.gas isa NoGasTransport && return (Inf, 0)
    check.read_valid[] && u == check.read_state && return check.read_margin[]
    margin = if !isnan(check.time[]) && u == check.state
        check.margin[]
    else
        derive!(check.mapped, u, check.def.layout, check.def.setup)
        transport_margin(check, check.mapped, check.def.setup.gas)
    end
    copyto!(check.read_state, u)
    check.read_valid[] = true
    check.read_margin[] = margin
    return margin
end

"""
	reuse!(du, check::DomainCheck, u, t) -> Bool

Copy into `du` the residual [`evaluate!`](@ref) remembers, when it is that of
`(u, t)`.
"""
@inline function reuse!(du, check::DomainCheck, u, t)
    (t == check.time[] && u == check.state) || return false
    copyto!(du, check.du)
    return true
end

"""
	evaluate_right_hand_side!(du, check::DomainCheck, u, t) -> du

The residual at `(u, t)` into `du`, evaluated and counted: the check's
`evaluations` are the solve's right-hand sides, its own included. A stage of a
step can reach a state where a face's transport solve has no qualified root;
that `TransportFailure` is recorded and `du` filled with NaN, so the linear solve
that reads it fails and the integrator refuses the step ([`StructuredKLU`](@ref)
and its siblings return `Infeasible`; under a linear solver that returns no
failure the step's error estimate is not finite, and the error test rejects it,
`bind_pressure_norm!`). No flux of a failed solve is assembled.
"""
@inline function evaluate_right_hand_side!(du, check::DomainCheck, u, t)
    check.evaluations[] += 1
    try
        residual!(du, u, check.def, t, check.ws)
    catch failure
        failure isa TransportFailure || rethrow()
        _transport_failed!(check.monitor, failure, t)
        fill!(du, NaN)
    end
    return du
end

"""
	evaluate_jacobian!(J, check::DomainCheck, cj, u, t) -> J

The Jacobian at `(u, t)` into `J`. Its dual numbers can lose a face's transport
root at a state whose residual keeps it. That `TransportFailure` is recorded as
the residual's is, and `J` is left with NaN on its stored diagonal and zero
elsewhere: the linear solve with it fails, so the integrator refuses the step, and
the default one evaluates the Jacobian again when it takes the step again. The
other entries are zero because a structured linear solve keeps, for the rest
of the solve, a place for every entry that has once counted, and a NaN counts.
"""
function evaluate_jacobian!(J, check::DomainCheck, cj, u, t)
    try
        jacobian!(J, cj, u, t)
    catch failure
        failure isa TransportFailure || rethrow()
        _transport_failed!(check.monitor, failure, t)
        fill!(nonzeros(J), 0.0)
        for col in axes(J, 2), k in nzrange(J, col)
            rowvals(J)[k] == col && (nonzeros(J)[k] = NaN)
        end
    end
    return J
end

"""
	right_hand_side!(du, check::DomainCheck, u, t) -> du

The residual at `(u, t)` into `du`: the one [`evaluate!`](@ref) remembers when it
can serve ([`reuse!`](@ref)), otherwise [`evaluate_right_hand_side!`](@ref).
"""
@inline function right_hand_side!(du, check::DomainCheck, u, t)
    reuse!(du, check, u, t) && return du
    return evaluate_right_hand_side!(du, check, u, t)
end

"""
	forget!(check::DomainCheck) -> check

Drop the remembered residual and the transport margin read last: an event has
changed the residual itself, or the live cells, which it can do without
moving the state.
"""
forget!(check::DomainCheck) = (check.time[] = NaN; check.read_valid[] = false; check)

"""
	bind_error_test!(check::DomainCheck, integrator) -> check

Read the error test of `integrator` (`accept_step_controller`) before
testing a proposal, and the state its step starts from; unbound, every
proposal is tested, as after a state with no gas below zero.
"""
function bind_error_test!(check::DomainCheck, integrator)
    check.error_test[] = _ErrorTestWrapper(
        () -> OrdinaryDiffEqCore.accept_step_controller(integrator, integrator.alg),
    )
    check.accepted[] = integrator.uprev
    return check
end

function (check::DomainCheck)(u, p, t)
    check.error_test[]() || return false
    layout, setup = check.def.layout, check.def.setup
    m = check.monitor
    if inadmissible(u, layout, setup, check.abstol; pore_gas = false)
        m.cold = below_absolute_zero(u, layout, setup)
        m.cold_t = t
        _record_invalid_cell!(m, u, layout, setup.topology)
        _record_negative_radius!(m, u, layout, setup.topology, check.abstol)
        return _reject!(m)
    end
    m.cold = 0
    try
        evaluate!(check, u, t)
    catch failure
        failure isa TransportFailure || rethrow()
        # The buffer holds part of this state's residual, not the remembered one.
        forget!(check)
        _transport_failed!(m, failure, t)
        return _reject!(m)
    end
    ds, c = check.ws.derived, check.ws.contributions
    if _porosity_out(check, ds, setup.gas) || _negative_gas_out(check, ds, setup.gas)
        m.consecutive+=1
        if m.consecutive>check.max_consecutive
            m.failed=true
            return false
        end
        return _reject!(m)
    end
    if any(x->x<0, c.surface_pressure_raw)
        m.outcome=:negative_surface_pressure
        m.message="the reconstructed boundary pressure is negative"
        m.consecutive+=1
        if m.consecutive>check.max_consecutive
            m.failed=true
            return false
        end
        return _reject!(m)
    end
    m.outcome=:none
    r = constraint_residual(check, ds, c, t)
    isfinite(r) || return _reject!(m)
    m.last = r
    if r > 1
        m.consecutive += 1
        if m.consecutive > check.max_consecutive
            m.failed = true
            m.message =
                "a constraint residual stayed above its tolerance for $(m.consecutive) " *
                "consecutive steps at t = $t (scaled residual $r)"
            return false
        end
        return _reject!(m)
    end
    m.consecutive = 0
    return false
end

@inline function _reject!(m::ConstraintMonitor)
    m.rejections += 1
    return true
end

# Physical pore volume must lie above the guard identity region with a
# resolved uncertainty margin. This includes mass, caloric and geometry errors.
# A cell that holds no gas has no pore state to check.
@inline _porosity_out(
    check::DomainCheck,
    ds::DerivedState{NC},
    ::NoGasTransport,
) where {NC} = false
# The size of the derivative of a cell's volume `V` in the cross-section area `A` of
# a variable cross section, which is the sensitivity of the measure the area gives the
# mesh ([`lateral_measure`](@ref)): a line's volume goes as the area; a planar
# section's as its depth, the area's square root, so by half a line's; a meridian
# section's not at all, its measure being the wedge angle and its radii, whose
# tolerances the margin takes with the node positions, carrying the law.
@inline _area_sensitivity(::MeshTopology{1}, V, A) = abs(V / A)
@inline function _area_sensitivity(topo::MeshTopology, V, A)
    measure(a) = measure_value(lateral_measure(topo, a))
    return abs(V * ForwardDiff.derivative(measure, A) / measure(A))
end
function _pore_margin(check, ds, i)
    setup=check.def.setup
    layout=check.def.layout
    mat=setup.material
    NC=n_components(mat)
    V=ds.V[i]
    T=ds.T[i]
    δT=check.abstol[energy_index(layout, i)]+check.reltol*abs(ds.T[i])
    if energy_state(layout) isa EnthalpyState
        δE=check.abstol[energy_index(layout, i)]+check.reltol*abs(
            sum(j->ds.m[j, i]*ds.h[j, i], 1:NC),
        )
        δT=(
            δE+sum(
                j->abs(ds.h[j, i])*(
                    check.abstol[mass_index(layout, i, j)]+check.reltol*abs(ds.m[j, i])
                ),
                1:NC,
            )
        )/ds.cp_sum[i]
    end
    δV=0.0
    if is_moving(layout)
        topo=setup.topology
        D=dimension(layout)
        for f in topo.cells[i].faces
            displacement=0.0
            for nd in topo.faces[f].nodes
                displacement=max(
                    displacement,
                    sqrt(sum(
                        # positions carry no relative share, as in the
                        # error norm (`_origin_free_rms`)
                        k->check.abstol[position_index(layout, nd, k)]^2,
                        1:D,
                    )),
                )
            end
            δV+=ds.geometry.face_area[f]*displacement
        end
        has_chi(layout) && (
            δV+=_area_sensitivity(topo, V, ds.A[])*(
                check.abstol[area_index(layout)]+check.reltol*abs(ds.A[])
            )
        )
    end
    δφ, skeleton=_skeleton_margin(mat.components, check, ds, i, 1, T, V, δT, 0.0, 0.0)
    return δφ+abs(skeleton/V^2)*δV
end

# The mass and thermal uncertainty of cell `i`'s skeletal fraction and the
# volume its skeleton holds, by recursion over the components, which differ in
# type.
@inline _skeleton_margin(::Tuple{}, check, ds, i, j, T, V, δT, δφ, skeleton) =
    (δφ, skeleton)
@inline function _skeleton_margin(cs::Tuple, check, ds, i, j, T, V, δT, δφ, skeleton)
    comp=first(cs)
    if !is_gas(comp)
        ρ=get_intrinsic_density(comp, T)
        dρ=ForwardDiff.derivative(z->get_intrinsic_density(comp, z), T)
        m=ds.m[j, i]
        k=mass_index(check.def.layout, i, j)
        skeleton+=m/ρ
        δφ+=(check.abstol[k]+check.reltol*abs(m))/(ρ*V)+abs(m*dρ/(ρ^2*V))*δT
    end
    return _skeleton_margin(Base.tail(cs), check, ds, i, j+1, T, V, δT, δφ, skeleton)
end
function _porosity_out(check::DomainCheck, ds::DerivedState{NC}, ::GasTransport) where {NC}
    layout=check.def.layout
    mat=check.def.setup.material
    mask=check.def.setup.mask
    for i = 1:n_cells(layout)
        ds.active[i] || continue
        holds_gas(mask, i) || continue
        ξ=ntuple(j->ds.m[j, i]/ds.V[i], Val(NC))
        φ=1-skeletal_volume_fraction(ξ, ds.T[i], mat)
        δφ=_pore_margin(check, ds, i)
        if φ<2Physics.POROSITY_FLOOR+δφ || φ>1+δφ
            check.monitor.outcome=:pore_closure
            check.monitor.message="cell $i: raw porosity $φ is outside the resolved pore domain (uncertainty $δφ)"
            return true
        end
    end
    return false
end

# Whether the state `ds` holds a gas too far below zero: in a cell the mass lies
# below minus its share of the pressure tolerance, at this state or at the initial
# one, and the gas's negative inventory over the mesh exceeds the smaller of that of
# the state the step starts from, plus a hundredth of itself (or the relative
# tolerance, where that is larger), and the sum of the gas's absolute tolerances. An
# exchange between cells, an open face, the relative flux of a moving mesh, a reaction
# and a merge do not raise the inventory. A phase change whose liquid lies below zero,
# a prescribed outflow and a mass sink can, and are refused as a step's error is.
@inline _negative_gas_out(check::DomainCheck, ds::DerivedState, ::NoGasTransport) = false
function _negative_gas_out(
    check::DomainCheck,
    ds::DerivedState{NC},
    ::GasTransport,
) where {NC}
    layout=check.def.layout
    mat=check.def.setup.material
    mask=check.def.setup.mask
    accepted=check.accepted[]
    ng=length(check.gas)
    for k = 1:ng
        j=check.gas[k]
        before=after=allowed=0.0
        # A dead cell holds no mass; its tolerance stays in the sum, since a merge
        # leaves the inventory as it is.
        for i = 1:n_cells(layout)
            holds_gas(mask, i) || continue
            row=mass_index(layout, i, j)
            allowed+=check.abstol[row]
            isempty(accepted) || (before-=min(accepted[row], 0.0))
            ds.active[i] && (after-=min(ds.m[j, i], 0.0))
        end
        after>min(before*(1+max(check.reltol, 1e-2)), allowed) || continue
        for i = 1:n_cells(layout)
            ds.active[i] && holds_gas(mask, i) && ds.m[j, i]<0 || continue
            ξ=ntuple(c->ds.m[c, i]/ds.V[i], Val(NC))
            φ=1-skeletal_volume_fraction(ξ, ds.T[i], mat)
            budget=check.def.setup.reference.pressure_tolerance/ng*check.gas_masses[k]*φ*ds.V[i]/(
                R_GAS*ds.T[i]
            )
            if ds.m[j, i]<-min(budget, check.abstol[mass_index(layout, i, j)])
                check.monitor.outcome=:negative_gas_pressure
                check.monitor.message="cell $i: gas :$(mat.components[j].name) lies below zero by more than its pressure tolerance"
                return true
            end
        end
    end
    return false
end

"""
	constraint_residual(check, ds, c, t) -> Float64

The largest scaled residual `|r| / (rtol · S + a)` over the live algebraic
rows, at the derived state `ds` and contributions `c` of the residual just
evaluated into `check.du`, `S` the row's own equation scale and `a` the
absolute tolerance of its unknown in the residual's units. The closure's
rows, by closure:

- on a line, a balance row of cell `k`: `S = |θₖ| Vₖ + |θ_A| Vₖ + Σ_f A_f |w_f| + Σ_f A_f |c_f|`,
  the last the sweep of the node corrections, `a` the velocity tolerance of
  its node times its face area; the pinned node's row and a
  prescribed-velocity row: `S = |wₙ|`, `a` the node's velocity tolerance;
- on a mesh of more dimensions, a prescribed velocity's row: `S = |w|`, `a` its
  tolerance;
- the potential closure's multiplier row of each live cell `k`:
  `S = (|θₖ| + |θ_A|) Vₖ + Σ_f Σ_q |s_{q,f} · w_q|`, `a` the multiplier's
  tolerance times the row's derivative in its own multiplier,
  `Σ_n |P_n Σ_f σ s_{q(n),f}|² / W_n` over the cell's nodes `n` of positive
  lumped volume `W_n`, `P_n` the projection on the node's free subspace, times
  the cell's weight where the cells are weighted; where that is not positive and
  finite, the velocity
  tolerance of the cell's size, the multiplier's tolerance over the cell's
  size, times the sum of its face areas.

Besides the closure's: a radiation row: `S` its own flux; `a` its
tolerance; the area row: `S = |A|`; the lateral-rate row: `S = |θ_A|` plus
the volume-weighted mean `|θ|`; `a` their tolerances.

A value above one fails the check.
"""
function constraint_residual(check::DomainCheck, ds, c, t)
    layout = check.def.layout
    du, tol, rtol = check.du, check.abstol, check.reltol
    mask = layout.mask
    worst = _closure_residual(check, check.def.closure, check.def.setup.topology, ds, c)
    @inbounds for f = 1:n_nodes(layout), k = 1:radiation_rows(layout)
        row = radiation_index(layout, f, k)
        mask[row] || continue
        worst = max(worst, abs(du[row]) / (rtol * abs(ds.q[k, f]) + tol[row]))
    end
    if has_chi(layout)
        A = area_index(layout)
        worst = max(worst, abs(du[A]) / (rtol * abs(ds.A[]) + tol[A]))
        L = lateral_rate_index(layout)
        θ̄ = sum(i -> abs(c.θ[i]) * ds.V_eval[i], 1:n_cells(layout)) / sum(ds.V_eval)
        worst = max(worst, abs(du[L]) / (rtol * (abs(ds.θ_A[]) + θ̄) + tol[L]))
    end
    return worst
end

"""
	_closure_residual(check, closure, topology, ds, c) -> Float64

The largest scaled residual of the closure's rows ([`constraint_residual`](@ref)):
zero on a fixed mesh.
"""
_closure_residual(check::DomainCheck, ::Nothing, topo, ds, c) = 0.0

function _closure_residual(
    check::DomainCheck,
    ::BalanceRowClosure,
    topo::MeshTopology{1},
    ds,
    c,
)
    layout = check.def.layout
    du, tol, rtol = check.du, check.abstol, check.reltol
    mask = layout.mask
    worst = 0.0
    g = ds.geometry
    @inbounds for nd = 1:n_nodes(layout)
        row = velocity_index(layout, nd)
        mask[row] || continue
        k = check.balance_cell[nd]
        if k == 0
            S, a = abs(ds.w[nd]), tol[row]
        else
            S = (abs(c.θ[k]) + abs(ds.θ_A[])) * ds.V_eval[k]
            for f in topo.cells[k].faces
                S += g.face_area[f] * abs(ds.w[topo.faces[f].nodes[1]])
            end
            for f in topo.cells[k].faces
                S += g.face_area[f] * abs(ds.c[topo.faces[f].nodes[1]])
            end
            # The face at node `nd` (face `f` sits at node `f` in 1D).
            a = tol[row] * g.face_area[nd]
        end
        worst = max(worst, abs(du[row]) / (rtol * S + a))
    end
    return worst
end

# The scale of the volume balance of cell `k` of a mesh of more than one
# dimension at the node velocities `w`: `(|θₖ| + |θ_A|) Vₖ + Σ_f Σ_q |s_{q,f} · w_q|`.
@inline function _balance_scale(ds, c, topo::MeshTopology{D}, k::Int) where {D}
    g = ds.geometry
    S = (abs(c.θ[k]) + abs(ds.θ_A[])) * ds.V_eval[k]
    @inbounds for f in topo.cells[k].faces
        nodes = topo.faces[f].nodes
        for q in eachindex(nodes)
            S += abs(dot(g.face_sweep[q, f], Closures._node_vector(ds.w, Val(D), nodes[q])))
        end
    end
    return S
end

# A prescribed mesh velocity's rows, each a velocity component against its
# prescribed value.
function _closure_residual(
    check::DomainCheck,
    ::BalanceRowClosure,
    topo::MeshTopology{D},
    ds,
    c,
) where {D}
    layout = check.def.layout
    du, tol, rtol = check.du, check.abstol, check.reltol
    mask = layout.mask
    worst = 0.0
    @inbounds for nd = 1:n_nodes(layout), k = 1:D
        row = velocity_index(layout, nd, k)
        mask[row] || continue
        worst = max(worst, abs(du[row]) / (rtol * abs(ds.w[D*(nd-1)+k]) + tol[row]))
    end
    return worst
end

function _closure_residual(
    check::DomainCheck,
    cl::PotentialClosure,
    topo::MeshTopology{D},
    ds,
    c,
) where {D}
    layout = check.def.layout
    du, tol, rtol = check.du, check.abstol, check.reltol
    mask = layout.mask
    worst = 0.0
    g = ds.geometry
    thickness = check.def.setup.reference.thickness
    @inbounds for i = 1:n_cells(layout)
        row = multiplier_index(layout, i)
        mask[row] || continue
        S = _balance_scale(ds, c, topo, i)
        slope = Closures._multiplier_slope(cl, topo, g, ds.active, i)
        a = if slope > 0 && isfinite(slope)
            tol[row] * slope
        else
            perimeter = zero(eltype(g.face_area))
            for f in topo.cells[i].faces
                perimeter += g.face_area[f]
            end
            tol[row] / thickness[i] * perimeter
        end
        worst = max(worst, abs(du[row]) / (rtol * S + a))
    end
    return worst
end
