using Test
using ForwardDiff
using LinearAlgebra
using StaticArrays
using Pyrolysis
using Pyrolysis.Properties: guarded_harmonic_mean
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Assembly
using Pyrolysis.Assembly: residual!, buffers
using Pyrolysis.Kernels: GasTransportKernel, ThermalBoundaryKernel, find_kernel, face_peclet
using Pyrolysis.Kernels: conducted_flux
using Pyrolysis.Kernels: RadiativeTransferKernel, contribute!, reset!
using Pyrolysis.Materials: RADIATIVE_TRANSFER
using Pyrolysis.Outputs: ledger_rates
using Pyrolysis: Integration
using Pyrolysis.Integration: setup
using OrdinaryDiffEq: ODEFunction, ODEProblem
import OrdinaryDiffEq
using OrdinaryDiffEqSDIRK: KenCarp4

# The char-layer column of V-CPL-06 with a reaction heat: a reactive band low
# in a hot, gas-permeable matrix gasifies, and the gas diffuses up through the
# hot layer to leave through a film at the top (wall transfer), picking up a few
# hundred kelvin on the way. Under Darcy transport the band sits against an
# adiabatic, sealed back and the pores start above the ambient pressure,
# falling toward the pressure vent at the top, so the gas flows up through
# every face throughout: the first-order upwind switch of the advective flux
# is a kink at zero velocity, where fixed steps at a converged Newton
# tolerance fail on either core, and a face through which the flow reverses
# would test that instead of the ledger. With `stretched` the cells grow by a
# fifth from the top down, so every face weighs its two cells unequally.
function _column(n; darcy::Bool, stretched::Bool = false)
    L = 0.01
    matrix = SolidComponent(
        :matrix,
        ρ = 2000.0,
        c = (800.0, 0.4),
        k = 1.0,
        λ = 1e-4,
        κ = darcy ? 1e-13 : 0.0,
        ρ_intrinsic = 2600.0,
    )
    fuel = SolidComponent(
        :fuel,
        ρ = 2000.0,
        c = 1000.0,
        k = 1.0,
        λ = 1e-4,
        ρ_intrinsic = 2600.0,
    )
    gas = GaseousComponent(:gas, M = 0.05, c = (900.0, 0.3), k = 0.02)
    rxn = Reaction(:gasify, 2 => 3; A = 9.3e3, E = 8.0e4, h = 3e5)
    # Parallel permeability keeps the persistent matrix conducting as the
    # impermeable fuel disappears; this fixture exercises the energy ledger.
    mat = Material(
        name = :column,
        components = (matrix, fuel, gas),
        reactions = (rxn,),
        mixing = MaterialMixing(κ = PARALLEL),
    )
    vent =
        darcy ?
        AmbientGasBC(GasReservoir(P = 101325.0, T = 900.0, mole_fractions = (gas = 1.0,))) :
        AmbientGasBC(GasReservoir(P = 0.0, T = 300.0))
    z_band = darcy ? 0.1 : 0.3
    band(z) = 100.0 * exp(-((z / L - z_band) / 0.08)^2)
    T0(z) = 550.0 + 3e4 * z
    P0(z) = 101325.0 * (1.3 - 0.3 * z / L)
    gas0(z) =
        darcy ?
        background_gas_concentration(mat, 3, (400.0, band(z), 0.0), T0(z); P = P0(z)) : 0.05
    return PyrolysisProblem(
        mesh = stretched ? stretched_mesh(L, n, 1.2) : uniform_mesh(L, n),
        material = mat,
        bc_set = BoundaryConditionSet(
            thermal = (
                top = ConvectiveBC(h = 1000.0, T_inf = 900.0),
                bottom = darcy ? AdiabaticBC() : ConvectiveBC(h = 1000.0, T_inf = 300.0),
            ),
            mass = (top = vent, bottom = ImpermeableBC()),
        ),
        T_initial = T0,
        ξ_initial = [z -> 400.0, band, gas0],
        tspan = (0.0, 20.0),
    )
end

# The total-enthalpy rate the inventories imply: what enters through the
# boundary faces (conduction or the boundary condition, and the enthalpy the
# boundary mass fluxes carry), the reaction heat and the formation terms.
function _ledger_rate(def, c, ds)
    topo = def.setup.topology
    g = ds.geometry
    L = zero(eltype(c.F_energy))
    for f = 1:n_faces(topo)
        topo.faces[f].cells[2] == 0 && (L -= c.F_energy[f] * g.face_area[f])
    end
    for i = 1:n_cells(topo), j in axes(c.S_mass, 1)
        L += c.S_mass[j, i] * ds.h[j, i]
    end
    return L + sum(c.S_energy)
end

# The total enthalpy the inventories hold: the H inventories themselves in the
# inventory form, Σᵢ Σⱼ mᵢⱼ hⱼ(Tᵢ) in the temperature form.
_enthalpy(def, ws, u) = _enthalpy(energy_state(def.layout), def, ws, u)
_enthalpy(::EnthalpyState, def, ws, u) =
    sum(u[energy_index(def.layout, i)] for i = 1:n_cells(def.layout))
function _enthalpy(::TemperatureState, def, ws, u)
    ds = ws.derived
    derive!(ds, u, def.layout, def.setup)
    return sum(ds.m[j, i] * ds.h[j, i] for j in axes(ds.m, 1), i in axes(ds.m, 2))
end

@testset "energy row term by term against the ledger: $(darcy ? "Darcy" : "wall"), $energy form, $mesh mesh" for darcy in
                                                                                                                 (
        false,
        true,
    ),
    energy in (:temperature, :enthalpy),
    mesh in (:uniform, :stretched)

    cp = setup(_column(10; darcy, stretched = mesh === :stretched); energy_state = energy)
    def, ws = cp.def, cp.ws
    layout, topo = def.layout, def.setup.topology
    laws = def.setup.laws
    kernel = only(k for k in def.kernels if k isa GasTransportKernel)
    thermal = find_kernel(ThermalBoundaryKernel, def.kernels)
    u = copy(cp.u0)
    du = zeros(length(u))
    residual!(du, u, def, 3.0, ws)
    ds, c = buffers(ws, def, Float64)
    g = ds.geometry
    @test maximum(abs, c.F_mass) > 0

    # Every face flux is conduction (Fourier between cells, the condition's
    # flux conducted out of the cell on the boundary) plus the enthalpy its
    # mass flux carries at the face temperature: the distance-weighted one
    # between cells, the surface temperature on the boundary. Conduction
    # outweighs the gas flux across every interior face, so the gas transport
    # adds no conductivity of its own.
    carried = zeros(n_faces(topo))
    conducted = zeros(n_faces(topo))
    weights = Float64[]
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        if nb == 0
            T_f = c.T_face[f]
            conducted[f] = -conducted_flux(thermal, c, ds, topo, f)
        else
            d_o = center_to_face_distance(g, topo, f, o)
            d_n = center_to_face_distance(g, topo, f, nb)
            push!(weights, d_o / d_n)
            T_f = (d_n * ds.T[o] + d_o * ds.T[nb]) / (d_o + d_n)
            @test face_peclet(kernel, ds, topo, f).diffusion == 0
            k_f = guarded_harmonic_mean(ds.k[o], ds.k[nb], d_o, d_n)
            conducted[f] = -k_f * (ds.T[nb] - ds.T[o]) / (d_o + d_n)
        end
        carried[f] = sum(c.F_mass[:, f] .* component_enthalpies(laws, T_f))
        @test c.F_energy[f] - carried[f] ≈ conducted[f] rtol = 1e-12
    end
    # The stretched mesh weighs every face's two cells unequally.
    @test (mesh === :stretched) == all(w -> abs(w - 1) > 0.1, weights)
    # The carried term is not small here, so a double count or an omission
    # would show.
    @test maximum(abs, carried) > 1e-3 * maximum(abs, conducted)
    # At the top the surface runs off the cell temperature and the gas leaves
    # carrying a fair share of the face's energy flux, so enthalpy taken at
    # the cell temperature would show.
    top = only(boundary_faces(topo, :top))
    @test abs(c.T_face[top] - ds.T[topo.faces[top].cells[1]]) > 1
    @test abs(carried[top]) > 1e-3 * abs(conducted[top])

    for i = 1:n_cells(layout)
        faces = topo.cells[i].faces
        σ(f) = topo.faces[f].cells[1] == i ? -1.0 : 1.0
        cond = sum(σ(f) * conducted[f] * g.face_area[f] for f in faces)
        carr = sum(σ(f) * carried[f] * g.face_area[f] for f in faces)
        formation = sum(c.S_mass[j, i] * ds.h[j, i] for j = 1:3)
        expected = cond + carr + c.S_energy[i] + formation
        dm = [du[mass_index(layout, i, j)] for j = 1:3]
        rate =
            energy === :enthalpy ? du[energy_index(layout, i)] :
            ds.cp_sum[i] * du[energy_index(layout, i)] + sum(dm .* ds.h[:, i])
        scale = abs(cond) + abs(carr) + abs(c.S_energy[i]) + abs(formation)
        @test abs(rate - expected) <= 1e-11 * scale
    end
end

# A 2 cm × 1 cm planar slab of `nx × nz` cells of reacting wood, or of an inert
# solid, heated on top, its bottom adiabatic and its sides adiabatic unless
# `sides` gives their condition. The wood and the char conduct by `k`
# [W/(m·K)], along the axes of `orientation` where `k` gives a law per axis.
function _planar(;
    nx = 4,
    nz = 8,
    transform = identity,
    top = RadiativeFluxBC(5e4) +
          RadiativeBC(T_inf = 300.0) +
          ConvectiveBC(h = 10.0, T_inf = 300.0),
    sides = AdiabaticBC(),
    inert = false,
    k = (0.15, 0.08),
    orientation = nothing,
)
    material =
        inert ?
        Material(
            name = :inert,
            components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
        ) :
        Material(
            name = :wood,
            components = (
                SolidComponent(
                    :wood,
                    ρ_intrinsic = 1500.0,
                    λ = 0.0,
                    ρ = 500.0,
                    c = 1500.0,
                    k = k[1],
                    ε = 0.9,
                ),
                SolidComponent(
                    :char,
                    ρ_intrinsic = 1800.0,
                    λ = 0.0,
                    ρ = 150.0,
                    c = 1100.0,
                    k = k[2],
                    ε = 0.95,
                ),
                GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
            ),
            reactions = (
                Reaction(
                    :pyrolysis,
                    1 => (2, 3);
                    A = 1e10,
                    E = 1.5e5,
                    h = -3e5,
                    yields = (0.25, 0.75),
                ),
            ),
        )
    return PyrolysisProblem(;
        mesh = box_mesh(
            range(0.0, 0.02; length = nx + 1),
            collect(range(0.0, 0.01; length = nz + 1));
            transform,
        ),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = top, bottom = AdiabaticBC(), left = sides, right = sides),
        ),
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = inert ? [x -> 800.0] : [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 2.0),
        orientation,
    )
end

# The interior nodes moved off the rectangle's lines, the boundary kept.
_distorted(x) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)
# The wood's and the char's conductivities four times as large along the
# first material axis as along the other two, which share one law; the gas
# conducts alike along every axis.
const _GRAINED = (PerAxis(0.6, 0.15, 0.15), PerAxis(0.32, 0.08, 0.08))
# A frame turned by θ about the direction a section does not resolve: a planar
# section's depth, a meridian section's azimuth.
_turned(θ) = @SMatrix [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0]
# A mesh velocity turning the slab about its centre, its sense alternating.
_swirl(x, t) = 1e-4 * SVector(-(x[2] - 0.005), x[1] - 0.01) * sin(2π * t)

# Heat through three tags, a flux that varies along the top; the cross term of
# the face fluxes on distorted cells of a wood and char whose axes are turned
# by 30° in the section; a moving metric with the reaction's strain rates
# under the potential closure and under the column closure, of one column and
# of four; a prescribed mesh velocity over a solid at rest, whose faces carry
# mass and its enthalpy.
const _PLANAR_DECKS = (
    "open sides" => (
        () -> _planar(
            top = RadiativeFluxBC(
                AtFace((x, t) -> 5e4 * (1 - 0.3abs(x[1] - 0.01) / 0.01)),
            ) + RadiativeBC(T_inf = 300.0),
            sides = ConvectiveBC(h = 15.0, T_inf = 300.0),
        ),
        (;),
    ),
    "distorted cells, the material's axes turned by 30°" => (
        () -> _planar(
            nx = 5,
            nz = 4,
            transform = _distorted,
            k = _GRAINED,
            orientation = _turned(π / 6),
        ),
        (;),
    ),
    "potential closure" => (
        () -> _planar(),
        (; use_ale = true, closure = :potential, slip = (:left => 1, :right => 1)),
    ),
    "column closure, one column" =>
        (() -> _planar(nx = 1), (; use_ale = true, closure = :column)),
    "column closure" => (() -> _planar(), (; use_ale = true, closure = :column)),
    "prescribed velocity" => (
        () -> _planar(inert = true, top = HeatFluxBC(2e4)),
        (; use_ale = true, correction = PrescribedCorrection(_swirl)),
    ),
)

# The time of the evaluation: the swirl at 0.95 of its peak.
const _T_PLANAR = 0.3

# Physical and trial states of a planar problem or a meridian section: its
# start, a mixed profile, a hot state, a perturbation of every unknown (the
# nodes by a twentieth of the smallest extent along each axis, so no cell
# inverts; a node on the axis of a meridian section keeps its zero radius),
# every mass and temperature negative. The correction of a prescribed mesh
# velocity is the state's node velocity, so the nodes move with the field at
# the evaluation time.
function _planar_states(cp)
    L, s = cp.def.layout, cp.def.setup
    topo = s.topology
    n = n_cells(L)
    NC = n_components(L)
    cell(T, ξ) = begin
        u = copy(cp.u0)
        for i = 1:n
            m = ξ(i)[1:NC] .* s.reference.volume[i]
            for j = 1:NC
                u[mass_index(L, i, j)] = m[j]
            end
            u[energy_index(L, i)] = energy_state_value(energy_state(L), s, T(i), m, i)
        end
        u
    end
    inert = NC == 1
    perturbed = cp.u0 .* (1 .+ 0.2 .* sin.(1:length(cp.u0)))
    if is_moving(L)
        x = reduce(vcat, cp.problem.mesh.positions)
        h = reduce(
            (a, b) -> min.(a, b),
            (cell_extents(cell_corners(x, topo, i)) for i = 1:n),
        )
        on_axis = Set(nd for f in axis_faces(topo) for nd in topo.faces[f].nodes)
        for nd = 1:n_nodes(L), k = 1:2
            r = position_index(L, nd, k)
            perturbed[r] = k == 1 && nd in on_axis ? cp.u0[r] : cp.u0[r] + 0.05h[k] * sin(r)
        end
    end
    states = (;
        start = copy(cp.u0),
        mixed = cell(
            i -> 450.0 + 300.0 * i / n,
            inert ? (i -> (800.0 * (0.4 + 0.5i / n),)) :
            (i -> (450.0 * (0.4 + 0.5i / n), 20.0 + 60.0i / n, 0.3)),
        ),
        hot = cell(i -> 950.0, inert ? (i -> (800.0,)) : (i -> (300.0, 40.0, 1.0))),
        perturbed,
        negative = cell(
            i -> -300.0 - i,
            inert ? (i -> (-800.0,)) : (i -> (-450.0, -15.0i, -0.5)),
        ),
    )
    closure = cp.def.closure
    correction =
        is_moving(L) && hasproperty(closure, :correction) ? closure.correction : nothing
    if correction isa PrescribedCorrection
        for u in states, nd = 1:n_nodes(L)
            w = correction.w(
                SVector(u[position_index(L, nd, 1)], u[position_index(L, nd, 2)]),
                _T_PLANAR,
            )
            u[velocity_index(L, nd, 1)], u[velocity_index(L, nd, 2)] = w
        end
    end
    return states
end

# Each cell's rows against its faces and sources: with `σ_f = −1` on the
# faces the cell owns and `+1` on the others, its enthalpy rate is
# `Σ_f σ_f F_energy A_f + S_energy + Σ_j S_mass h_j` and each component's mass
# rate `Σ_f σ_f F_mass A_f + S_mass`; their sums over the cells are the
# ledger's rates, the interior faces cancelling.
@testset "the cell rows of a planar mesh against their faces and the ledger: $(deck), $(energy) form" for (
        deck,
        (build, options),
    ) in _PLANAR_DECKS,
    energy in (:temperature, :enthalpy)

    cp = setup(build(); energy_state = energy, options...)
    def, ws = cp.def, cp.ws
    L, topo = def.layout, def.setup.topology
    NC = n_components(L)
    for (state, u) in pairs(_planar_states(cp))
        du = zeros(length(u))
        residual!(du, u, def, _T_PLANAR, ws)
        @test all(isfinite, du)
        ds, c = buffers(ws, def, Float64)
        A = ds.geometry.face_area
        flux(f) = c.F_energy[f] * A[f]
        Σrate, Σmass = 0.0, 0.0
        for i = 1:n_cells(L)
            σ(f) = topo.faces[f].cells[1] == i ? -1.0 : 1.0
            faces = topo.cells[i].faces
            formation = sum(c.S_mass[j, i] * ds.h[j, i] for j = 1:NC)
            expected = sum(σ(f) * flux(f) for f in faces) + c.S_energy[i] + formation
            dm = [du[mass_index(L, i, j)] for j = 1:NC]
            rate =
                energy === :enthalpy ? du[energy_index(L, i)] :
                ds.cp_sum[i] * du[energy_index(L, i)] + sum(dm .* ds.h[:, i])
            scale =
                sum(f -> abs(flux(f)), faces) +
                abs(c.S_energy[i]) +
                sum(j -> abs(c.S_mass[j, i] * ds.h[j, i]), 1:NC)
            # The temperature form divides by the heat capacity and the test
            # multiplies back.
            @test abs(rate - expected) <= (energy === :enthalpy ? 1e-12 : 1e-11) * scale
            for j = 1:NC
                terms = [σ(f) * c.F_mass[j, f] * A[f] for f in faces]
                @test abs(dm[j] - (sum(terms) + c.S_mass[j, i])) <=
                      1e-12 * (sum(abs, terms) + abs(c.S_mass[j, i]))
            end
            Σrate += rate
            Σmass += sum(dm)
        end
        E, outflow = ledger_rates(def, c, ds)
        sources = sum(
            abs(c.S_energy[i]) + sum(j -> abs(c.S_mass[j, i] * ds.h[j, i]), 1:NC) for
            i = 1:n_cells(L)
        )
        @test abs(Σrate - E) <= 1e-12 * (sum(f -> abs(flux(f)), 1:n_faces(topo)) + sources)
        # A reaction's mass sources cancel in a cell to round-off only.
        carried = sum(abs(c.F_mass[j, f] * A[f]) for f = 1:n_faces(topo) for j = 1:NC)
        produced = sum(abs(c.S_mass[j, i]) for i = 1:n_cells(L) for j = 1:NC)
        @test abs(Σmass + outflow) <= 1e-12 * (carried + produced)
        state === :negative && continue
        if deck == "open sides"
            # Each heated tag carries a share of the boundary's heat, so a sign
            # error on a side shows.
            total = sum(abs(flux(f)) for f = 1:n_faces(topo) if topo.faces[f].cells[2] == 0)
            for tag in (:top, :left, :right)
                @test sum(f -> abs(flux(f)), boundary_faces(topo, tag)) >= 1e-3 * total
            end
        elseif deck == "prescribed velocity"
            @test maximum(abs, c.F_mass) > 0
        end
    end
end

# Converged solves: the Newton tolerance of the fixed steps, with the core's
# own per-row absolute tolerances at the same relative tolerance.
const _LEDGER_RELTOL = 1e-12

# The solve augmented with the ledger integral E(t) and the integrated mass
# outflow O(t) of `ledger_rates`, so the integrator's own quadrature accounts
# for them: Σ H(t) − E(t) is a linear invariant of the inventory form, exact
# to round-off at every step, and converges at the integrator's order in the
# temperature form; Σ m(t) + O(t) is a linear invariant of both forms, the
# masses being states in each.
function _ledger_defect(cp, dt, t_end)
    def, ws = cp.def, cp.ws
    layout = def.layout
    n = length(cp.u0)
    function rhs!(dv, v, p, t)
        u = view(v, 1:n)
        du = view(dv, 1:n)
        residual!(du, u, def, t, ws)
        ds, c = buffers(ws, def, eltype(v))
        dv[n+1] = _ledger_rate(def, c, ds)
        dv[n+2] = ledger_rates(def, c, ds)[2]
        return nothing
    end
    function jac!(J, v, p, t)
        ForwardDiff.jacobian!(J, (dv, x) -> rhs!(dv, x, p, t), zeros(n + 2), v)
        return nothing
    end
    v0 = vcat(cp.u0, 0.0, 0.0)
    f = ODEFunction(rhs!; jac = jac!)
    sol = OrdinaryDiffEq.solve(
        ODEProblem(f, v0, (0.0, t_end)),
        KenCarp4(autodiff = OrdinaryDiffEq.AutoFiniteDiff());
        adaptive = false,
        dt,
        reltol = _LEDGER_RELTOL,
        abstol = vcat(cp.abstol, 1e-6, 1e-6),
    )
    H0 = _enthalpy(def, ws, cp.u0)
    defect = maximum(abs(_enthalpy(def, ws, v[1:n]) - H0 - v[n+1]) for v in sol.u)
    scale = maximum(abs(v[n+1]) for v in sol.u)
    masses =
        [mass_index(layout, i, j) for i = 1:n_cells(layout), j = 1:n_components(layout)]
    M0 = sum(cp.u0[masses])
    mass = (
        defect = maximum(abs(sum(v[masses]) - M0 + v[n+2]) for v in sol.u),
        outflow = maximum(abs(v[n+2]) for v in sol.u),
        initial = M0,
    )
    return sol.retcode, defect, scale, mass
end

@testset "energy ledger over a solve: $(darcy ? "Darcy" : "wall")" for darcy in
                                                                       (false, true)
    t_end = 10.0
    steps = (0.0125, 0.00625, 0.003125, 0.0015625)
    tols = (reltol = _LEDGER_RELTOL, abstol = _LEDGER_RELTOL, pressure_tolerance = 1e-6)
    retcode, defect, scale, mass = _ledger_defect(
        setup(_column(10; darcy); energy_state = :enthalpy, tols...),
        steps[1],
        t_end,
    )
    @test retcode == OrdinaryDiffEq.ReturnCode.Success
    @test scale > 1e5
    @test defect <= 1e-13 * scale
    # The mass rows close against the outflow the recorder integrates, to the
    # round-off of the inventory; the outflow is far above that.
    @test mass.outflow > 1e-4 * mass.initial
    @test mass.defect <= 1e-13 * mass.initial

    defects = Float64[]
    for dt in steps
        retcode, defect, _, mass = _ledger_defect(
            setup(_column(10; darcy); energy_state = :temperature, tols...),
            dt,
            t_end,
        )
        @test retcode == OrdinaryDiffEq.ReturnCode.Success
        @test mass.defect <= 1e-13 * mass.initial
        push!(defects, defect)
    end
    orders = log2.(defects[1:(end-1)] ./ defects[2:end])
    @info "temperature-form ledger defect ($(darcy ? "Darcy" : "wall"))" defects orders
    @test all(>(0), defects)
    @test issorted(defects; rev = true)
    # Fourth-order integration need not approach its asymptotic order
    # monotonically. Gas-row tolerances must resolve this small energy
    # defect as well as the temperature and condensed-mass rows.
    @test all(>=(2), orders)
    @test orders[end] >= 2.9
end

# A semi-transparent decomposing slab under radiative transfer, its emissivity
# falling with temperature: heated on its exposed face by a diffuse or a
# collimated flux beside surroundings at 300 K, its back a mirror or open to
# surroundings at 300 K. Its radiation rows are algebraic, so the solver's own
# adaptive solve carries it.
function _radiating_column(; distribution = Diffuse(), back = :mirror)
    solid = SolidComponent(
        :solid,
        ρ = 800.0,
        φ = 0.3,
        c = 1200.0,
        k = 0.4,
        ε = (0.95, -1.5e-4),
        α = 0.5,
        λ = 1e-6,
    )
    gas = GaseousComponent(:gas, M = 0.03, c = 1000.0, k = 0.02)
    rxn = Reaction(:gasify, 1 => 2; A = 1e8, E = 1.2e5, h = 1e5)
    return PyrolysisProblem(
        mesh = uniform_mesh(0.01, 12),
        material = Material(name = :slab, components = (solid, gas), reactions = (rxn,)),
        bc_set = BoundaryConditionSet(
            thermal = (
                top = RadiativeFluxBC(4e4; distribution) +
                      RadiativeBC(T_inf = 300.0) +
                      ConvectiveBC(h = 10.0, T_inf = 300.0),
                bottom = back === :mirror ? AdiabaticBC() : RadiativeBC(T_inf = 300.0),
            ),
            mass = (
                top = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
                bottom = ImpermeableBC(),
            ),
        ),
        T_initial = z -> 300.0,
        ξ_initial = [z -> 800.0, z -> 0.0],
        tspan = (0.0, 60.0),
        output_times = collect(0.0:5.0:60.0),
    )
end

# The radiation the live cells absorb, per unit area, from the radiative
# transfer kernel alone at the state `u`.
function _absorbed_by_cells(def, ws, u, t)
    layout, topo = def.layout, def.setup.topology
    kernel = find_kernel(RadiativeTransferKernel, def.kernels)
    ds, c = buffers(ws, def, Float64)
    derive!(ds, u, layout, def.setup)
    reset!(c)
    contribute!(c, kernel, ds, topo, def.setup.material, t)
    S = sum(c.S_energy[i] for i = 1:n_cells(topo) if ds.active[i]; init = 0.0)
    return S / ds.geometry.face_area[1]
end

# At every saved state, the interpolated ones among them, what crosses the
# exposed face inward less what crosses it outward less what leaves through the
# back is what the cells absorb.
@testset "the cells absorb the radiation crossing the faces: $(nameof(typeof(distribution))) heater, $(back) back, moving = $(moving)" for distribution in
                                                                                                                                           (
        Diffuse(),
        Collimated(),
    ),
    back in (:mirror, :open),
    moving in (false, true)

    sol = Integration.solve(
        _radiating_column(; distribution, back);
        use_ale = moving,
        radiation_model = RADIATIVE_TRANSFER,
        abstol = 1e-8,
        reltol = 1e-6,
    )
    @test sol.retcode === :Success
    def = sol.definition
    ws = ResidualWorkspace(def, fill(300.0, n_cells(def.setup.topology)))
    x = sol.extras
    scale = maximum(x.radiation_absorbed)
    worst = 0.0
    for (k, (t, u)) in enumerate(zip(sol.t, sol.raw_solution.u))
        crossing = x.radiation_absorbed[k] - x.radiation_emitted[k] - x.radiation_back[k]
        worst = max(worst, abs(_absorbed_by_cells(def, ws, u, t) - crossing))
    end
    @info "radiation crossing against the cell sources" distribution back moving worst scale
    @test worst <= 1e-12 * scale
    if back === :mirror
        @test maximum(abs, x.radiation_back) <= 1e-12 * scale
    else
        @test all(>(0), x.radiation_back[2:end])
    end
end

# The ledger of the live region closes with the radiation the cells absorb in
# its sources, which carry most of what enters.
@testset "energy ledger under radiative transfer: $(nameof(typeof(distribution))) heater, $(energy) form" for distribution in
                                                                                                              (
        Diffuse(),
        Collimated(),
    ),
    energy in (:temperature, :enthalpy)

    rec = ConservationRecorder()
    sol = Integration.solve(
        _radiating_column(; distribution, back = :open);
        use_ale = true,
        energy_state = energy,
        radiation_model = RADIATIVE_TRANSFER,
        callback = rec,
        abstol = 1e-8,
        reltol = 1e-6,
    )
    @test sol.retcode === :Success
    audit = conservation_audit(sol, rec)
    x = sol.extras
    net = x.radiation_absorbed .- x.radiation_emitted .- x.radiation_back
    A = x.cross_section_area_history
    radiative = sum(
        (net[k-1] * A[k-1] + net[k] * A[k]) * (sol.t[k] - sol.t[k-1]) / 2 for
        k = 2:length(sol.t)
    )
    @info "energy ledger under radiative transfer" distribution energy audit.energy audit.mass radiative
    @test abs(audit.energy.relative) <= 1e-6
    @test abs(audit.mass.defect) <= 1e-8 * audit.mass.initial
    @test audit.mass.inflow < 0
    @test radiative >= 0.5 * audit.energy.inflow > 0
end

# A meridian section of `nr × nz` cells, `[r0, r0 + 1 cm] × [0, 1 cm]` revolved
# over the full turn, from the axis where `r0 = 0`: the material of `_planar`
# (its conductivities `k` along the axes of `orientation`) under the
# conditions `thermal`, the bottom adiabatic.
const _R_MERIDIAN = 0.01
function _meridian(;
    nr = 4,
    nz = 8,
    r0 = 0.0,
    transform = identity,
    thermal,
    inert = false,
    k = (0.15, 0.08),
    orientation = nothing,
)
    return PyrolysisProblem(;
        mesh = box_mesh(
            collect(range(r0, r0 + _R_MERIDIAN; length = nr + 1)),
            collect(range(0.0, 0.01; length = nz + 1));
            transform,
            coordinates = Cylindrical(),
        ),
        material = _planar(; inert, k).material,
        bc_set = BoundaryConditionSet(; thermal),
        T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
        ξ_initial = inert ? [x -> 800.0] : [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 2.0),
        orientation,
    )
end

# A radiant flux falling with the radius on the top, a convective side.
_flux_map() =
    RadiativeFluxBC(AtFace((x, t) -> 5e4 * (1 - 0.3x[1] / _R_MERIDIAN))) +
    RadiativeBC(T_inf = 300.0)
_heated() = (top = _flux_map(), right = ConvectiveBC(h = 15.0, T_inf = 300.0))

# The interior nodes moved off the rectangle's lines; the radial displacement
# vanishes on the axis, so the axis stays a line of nodes at r = 0.
_distorted_meridian(x) = SVector(
    x[1] + 0.0015sin(π * x[1] / _R_MERIDIAN) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / _R_MERIDIAN),
)
# The material's axes along r and z at the axis faces, and turned about the
# azimuth by an angle that grows with the radius to 30° at 2 mm, the width of
# the first column of five: the turn is exactly zero on the axis, whose radial
# direction is then a principal direction for the axis's mirror datum.
_turning_from_axis(x) = _turned(π / 6 * min(1.0, x[1] / 0.002))
# A mesh velocity whose radial component vanishes on the axis, its sense
# alternating.
_swirl_meridian(x, t) =
    1e-4 * SVector(-(x[2] - 0.005) * x[1] / _R_MERIDIAN, x[1] - 0.005) * sin(2π * t)

# Heat through two tags whose face areas grow with the radius, and the axis;
# the cross term of the face fluxes on distorted cells of a wood and char
# whose axes turn about the azimuth away from the axis; an inner face of
# nonzero area; a moving metric weighted by the radius under the potential
# closure and under the column closure, of one ring and of four, with the
# reaction's strain rates; a prescribed mesh velocity over a solid at rest,
# whose moving faces carry mass and its enthalpy.
const _MERIDIAN_DECKS = (
    "from the axis, a flux map on top, the side convective" =>
        (() -> _meridian(thermal = _heated()), (;)),
    "distorted cells, the material's axes turning away from the axis" => (
        () -> _meridian(
            nr = 5,
            nz = 4,
            transform = _distorted_meridian,
            thermal = _heated(),
            k = _GRAINED,
            orientation = _turning_from_axis,
        ),
        (;),
    ),
    "hollow, both radial faces convective" => (
        () -> _meridian(
            r0 = 0.004,
            thermal = (; _heated()..., left = ConvectiveBC(h = 25.0, T_inf = 900.0)),
        ),
        (;),
    ),
    "potential closure" => (
        () -> _meridian(thermal = _heated()),
        (; use_ale = true, closure = :potential, slip = (:right => 1,)),
    ),
    "column closure, one ring" => (
        () -> _meridian(nr = 1, thermal = _heated()),
        (; use_ale = true, closure = :column),
    ),
    "column closure" =>
        (() -> _meridian(thermal = _heated()), (; use_ale = true, closure = :column)),
    "prescribed velocity" => (
        () -> _meridian(
            inert = true,
            thermal = (
                top = HeatFluxBC(2e4),
                right = ConvectiveBC(h = 15.0, T_inf = 300.0),
            ),
        ),
        (; use_ale = true, correction = PrescribedCorrection(_swirl_meridian)),
    ),
)

# The rows of the planar testset above on a meridian section, where a face's
# area is that of its surface of revolution: per cell the enthalpy rate
# against `Σ_f σ_f F_energy A_f + S_energy + Σ_j S_mass h_j` and each
# component's mass rate against `Σ_f σ_f F_mass A_f + S_mass`, their sums
# against the ledger. The axis faces have no area and carry nothing.
function _meridian_cell_rows(deck, build, options, energy)
    cp = setup(build(); energy_state = energy, options...)
    def, ws = cp.def, cp.ws
    L, topo = def.layout, def.setup.topology
    NC = n_components(L)
    axis = axis_faces(topo)
    hollow = startswith(deck, "hollow")
    @test isempty(axis) == hollow
    for (state, u) in pairs(_planar_states(cp))
        du = zeros(length(u))
        residual!(du, u, def, _T_PLANAR, ws)
        @test all(isfinite, du)
        ds, c = buffers(ws, def, Float64)
        A = ds.geometry.face_area
        flux(f) = c.F_energy[f] * A[f]
        Σrate, Σmass = 0.0, 0.0
        for i = 1:n_cells(L)
            σ(f) = topo.faces[f].cells[1] == i ? -1.0 : 1.0
            faces = topo.cells[i].faces
            formation = sum(c.S_mass[j, i] * ds.h[j, i] for j = 1:NC)
            expected = sum(σ(f) * flux(f) for f in faces) + c.S_energy[i] + formation
            dm = [du[mass_index(L, i, j)] for j = 1:NC]
            rate =
                energy === :enthalpy ? du[energy_index(L, i)] :
                ds.cp_sum[i] * du[energy_index(L, i)] + sum(dm .* ds.h[:, i])
            scale =
                sum(f -> abs(flux(f)), faces) +
                abs(c.S_energy[i]) +
                sum(j -> abs(c.S_mass[j, i] * ds.h[j, i]), 1:NC)
            # The temperature form divides by the heat capacity and the test
            # multiplies back.
            @test abs(rate - expected) <= (energy === :enthalpy ? 1e-12 : 1e-11) * scale
            for j = 1:NC
                terms = [σ(f) * c.F_mass[j, f] * A[f] for f in faces]
                @test abs(dm[j] - (sum(terms) + c.S_mass[j, i])) <=
                      1e-12 * (sum(abs, terms) + abs(c.S_mass[j, i]))
            end
            Σrate += rate
            Σmass += sum(dm)
        end
        # At the negative masses and temperatures the gross is zero, and the
        # bounds ask an exact zero.
        E, outflow = ledger_rates(def, c, ds)
        sources = sum(
            abs(c.S_energy[i]) + sum(j -> abs(c.S_mass[j, i] * ds.h[j, i]), 1:NC) for
            i = 1:n_cells(L)
        )
        @test abs(Σrate - E) <= 1e-12 * (sum(f -> abs(flux(f)), 1:n_faces(topo)) + sources)
        carried = sum(abs(c.F_mass[j, f] * A[f]) for f = 1:n_faces(topo) for j = 1:NC)
        produced = sum(abs(c.S_mass[j, i]) for i = 1:n_cells(L) for j = 1:NC)
        @test abs(Σmass + outflow) <= 1e-12 * (carried + produced)
        # The axis faces are adiabatic and impermeable, per unit area as well.
        for f in axis
            @test A[f] == 0
            @test c.F_energy[f] == 0
            @test all(iszero, view(c.F_mass, :, f))
        end
        hollow && @test all(f -> A[f] > 0, boundary_faces(topo, :left))
        state === :negative && continue
        if startswith(deck, "from the axis")
            # Each heated tag carries a share of the boundary's heat, so a
            # wrong radius weight on either shows.
            total = sum(abs(flux(f)) for f = 1:n_faces(topo) if topo.faces[f].cells[2] == 0)
            for tag in (:top, :right)
                @test sum(f -> abs(flux(f)), boundary_faces(topo, tag)) >= 1e-3 * total
            end
        elseif deck == "prescribed velocity"
            @test maximum(abs, c.F_mass) > 0
        end
    end
end

@testset "the cell rows of a meridian section against their faces and the ledger: $(deck), $(energy) form" for (
        deck,
        (build, options),
    ) in _MERIDIAN_DECKS,
    energy in (:temperature, :enthalpy)

    _meridian_cell_rows(deck, build, options, energy)
end
