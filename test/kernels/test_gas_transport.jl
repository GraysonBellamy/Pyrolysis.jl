using Test
using ForwardDiff
using SparseArrays
using StaticArrays
using Pyrolysis
using Pyrolysis.Materials: DepletionLimiter, R_GAS, gas_component_indices, smooth_floor
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.States: StateLayout, state_length, CONDUCTIVITY_FLOOR
using Pyrolysis.States: component_enthalpy_slopes
using Pyrolysis.Physics: interface_flux
using Pyrolysis.Properties: guarded_harmonic_mean, transport_coefficients, MU_FLOOR
using Pyrolysis.Kernels: GasTransportKernel, contribute!, face_peclet
using Pyrolysis.Kernels: ThermalBoundaryKernel, find_kernel
using Pyrolysis.Kernels:
    FaceFrames,
    Contributions,
    axis_coefficients,
    axis_conductivities,
    transport_rows,
    _face_pore,
    _face_conductivity
using Pyrolysis.Assembly
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian
using Pyrolysis.Integration: setup

# A decomposing slab with a product gas and a background gas: temperature-
# dependent properties, matrix gas-transfer coefficients and, for
# coupled transport, an impermeable virgin solid and a permeable char, so
# the char-free cells near the back carry zero mobility and the face
# porosities differ across the char front.
function _gas_slab(n; model = LumpedTransfer(), darcy::Bool, thermal, mass)
    virgin = SolidComponent(
        :virgin,
        ρ = 600.0,
        c = (1200.0, 2.0),
        k = (0.15, 1e-4),
        λ = 2e-6,
        ρ_intrinsic = 1400.0,
    )
    char = SolidComponent(
        :char,
        ρ = 150.0,
        c = 900.0,
        k = 0.08,
        λ = 1e-5,
        κ = darcy ? 1e-11 : 0.0,
        ρ_intrinsic = 1800.0,
    )
    gas = GaseousComponent(:gas, M = 0.03, c = (1000.0, 0.4), k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1006.0, k = 0.026)
    mat = Material(
        name = :gas_slab,
        gas_transport = model,
        mixing = MaterialMixing(κ = MixingSpec(PARALLEL)),
        components = (virgin, char, gas, air),
        reactions = (
            Reaction(
                :pyro,
                1 => (2, 3);
                A = 5e8,
                E = 1.3e5,
                h = 5e5,
                yields = (0.25, 0.75),
            ),
        ),
        depletion_limiter = DepletionLimiter(threshold = 1.0),
    )
    L = 0.01
    return PyrolysisProblem(
        mesh = stretched_mesh(L, n, 1.15),
        material = mat,
        bc_set = BoundaryConditionSet(thermal = thermal, mass = mass),
        T_initial = z -> 500.0 + 3e4 * z,
        ξ_initial = [
            z -> 600.0 * (1 - 0.6 * max(0.0, z / L - 0.4) / 0.6),
            z -> 150.0 * max(0.0, z / L - 0.4) / 0.6,
            z -> 0.3 + 40.0 * z,
            z -> 0.5 - 20.0 * z,
        ],
        tspan = (0.0, 10.0),
    )
end

# States on and off the physical manifold.
function _states(cp)
    u0 = cp.u0
    layout = cp.def.layout
    hot = copy(u0)
    for i = 1:n_cells(layout)
        hot[energy_index(layout, i)] =
            energy_state(layout) isa TemperatureState ? 700.0 + 20i :
            u0[energy_index(layout, i)] * 3
    end
    perturbed = u0 .* (1 .+ 0.2 .* sin.(1:length(u0)))
    zero_state = zeros(length(u0))
    negative = -abs.(u0)
    # The solids as they are and the gas at trace levels of either sign: the
    # state `negative` zeroes the coefficients a signed pressure acts through.
    trace_gas = copy(u0)
    for i = 1:n_cells(layout), g in gas_component_indices(cp.def.setup.material.components)
        j = mass_index(layout, i, g)
        trace_gas[j] = (isodd(i) ? -1 : 1) * 0.1 * cp.abstol[j]
    end
    return (; u0, hot, perturbed, zero_state, negative, trace_gas)
end


const _models=(
    lumped = LumpedTransfer(),
    dusty = DustyGas(
        tortuosity = 2.0,
        D_ref = 2e-5,
        T_ref = 300.0,
        P_ref = 1e5,
        pore_diameter = 1e-6,
    ),
)
const _exchange=(
    vacuum = AmbientGasBC(GasReservoir(P = 0.0, T = 300.0)),
    atmosphere = AmbientGasBC(
        GasReservoir(P = 1e5, T = 300.0, mole_fractions = (air = 1.0,)),
    ),
    film = AmbientGasBC(
        GasReservoir(P = 1e5, T = 300.0, mole_fractions = (air = 1.0,));
        film = MassTransferFilm(1e-3),
    ),
    hydraulic = ConvectivePressureBC(
        GasReservoir(P = 1e5, T = 300.0, mole_fractions = (air = 1.0,));
        resistance = 1e6,
        flow = :darcy_velocity,
    ),
    gradient = NeumannPressureBC(
        gradient = 0.0,
        T = 300.0,
        mole_fractions = (gas = 0.2, air = 0.8),
    ),
    prescribed = MassFluxBC(
        fluxes = (gas = 1e-4, air = -1e-5),
        inflow_temperature = (air = 300.0,),
    ),
)
@testset "coupled transport Jacobian ($energy, $modelname, $boundary)" for energy in (
        :temperature,
        :enthalpy,
    ),
    modelname in keys(_models),
    boundary in keys(_exchange)

    println("qualifying gas boundary: ", energy, ", ", modelname, ", ", boundary)
    flush(stdout)
    cp=setup(
        _gas_slab(
            6;
            model = _models[modelname],
            darcy = true,
            thermal = (
                top = ConvectiveBC(h = 15.0, T_inf = 300.0, blowing = CouetteFilm()),
                bottom = AdiabaticBC(),
            ),
            mass = (top = _exchange[boundary], bottom = ImpermeableBC()),
        );
        energy_state = energy,
    )
    def, ws, cj=cp.def, cp.ws, cp.jacobian
    du=zero(cp.u0)
    J=jac_prototype(cj)
    for (state, u) in pairs(_states(cp))
        @testset "$state" begin
            residual!(du, u, def, 0.0, ws)
            @test all(isfinite, du)
            Jd=dense_jacobian(def, ws, u, 0.0)
            @test all(isfinite, Jd)
            @test isempty(missing_entries(Jd, cj.pattern))
            jacobian!(J, cj, u, 0.0)
            @test compare_entries(Matrix(J), Jd; rtol = 1e-11).passed
        end
    end
    residual!(du, cp.u0, def, 0.0, ws)
    @test (@allocated residual!(du, cp.u0, def, 0.0, ws))==0
end

# A wood under the dusty-gas law whose pore diameter follows from its
# permeability (no diameter given), on a graded line of eight cells.
function _capillary_line(thermal, mass)
    virgin = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = (0.10, 1e-4),
        ε = 0.9,
        κ = 1e-13,
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        κ = 1e-12,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    material = Material(
        name = :wood,
        components = (virgin, char, gas, air),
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
        gas_transport = DustyGas(
            tortuosity = 2.0,
            D_ref = 2e-5,
            T_ref = 300.0,
            P_ref = 101325.0,
        ),
    )
    return PyrolysisProblem(
        mesh = stretched_mesh(0.01, 8, 1.1),
        material = material,
        bc_set = BoundaryConditionSet(thermal = thermal, mass = mass),
        tspan = (0.0, 1.0),
    )
end

_heated() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)
_air(P = 101325.0, T = 300.0) = GasReservoir(P = P, T = T, mole_fractions = (air = 1.0,))
const _emptied_exchanges = (
    film = (
        thermal = (top = _heated(), bottom = AdiabaticBC()),
        mass = (top = AmbientGasBC(_air()), bottom = ImpermeableBC()),
    ),
    resistance = (
        thermal = (top = _heated(), bottom = AdiabaticBC()),
        mass = (
            top = ConvectivePressureBC(_air(); resistance = 5e7, flow = :mass),
            bottom = NeumannPressureBC(
                gradient = -1e5,
                T = 320.0,
                mole_fractions = (air = 1.0,),
            ),
        ),
    ),
    direct = (
        thermal = (top = _heated(), bottom = ConvectiveBC(h = 5.0, T_inf = 350.0)),
        mass = (
            top = AmbientGasBC(
                GasReservoir(P = 1.1e5, T = 300.0, mole_fractions = (gas = 0.3, air = 0.7));
                film = nothing,
            ),
            bottom = ConvectivePressureBC(
                GasReservoir(P = 9e4, T = 350.0, mole_fractions = (gas = 0.1, air = 0.9));
                resistance = 1e9,
                flow = :darcy_velocity,
                film = MassTransferFilm(0.02),
            ),
        ),
    ),
)

@testset "a dusty-gas line whose exposed cell holds no condensed matter ($energy, $exchange)" for energy in
                                                                                                  (
        :temperature,
        :enthalpy,
    ),
    exchange in keys(_emptied_exchanges)

    conditions = _emptied_exchanges[exchange]
    cp = setup(_capillary_line(conditions.thermal, conditions.mass); energy_state = energy)
    def, ws, cj = cp.def, cp.ws, cp.jacobian
    L = def.layout
    s = def.setup
    V = s.reference.volume
    n = n_cells(L)
    # A reacting profile, then the exposed cell's masses minus a thousandth of
    # it: the face below that cell has one half with no wall coefficient and no
    # mobility beside one that conducts.
    u = copy(cp.u0)
    for i = 1:n
        m = ntuple(
            j ->
                (
                    450.0 * (0.4 + 0.5i / n),
                    20.0 + 60.0i / n,
                    0.3 + 0.2i / n,
                    0.6 - 0.3i / n,
                )[j] * V[i],
            4,
        )
        for j = 1:4
            u[mass_index(L, i, j)] = m[j]
        end
        u[energy_index(L, i)] =
            energy_state_value(energy_state(L), s, 450.0 + 300.0i / n, m, i)
    end
    top = s.topology.faces[only(boundary_faces(s.topology, :top))].cells[1]
    for j = 1:4
        u[mass_index(L, top, j)] *= -1e-3
    end
    du = zero(u)
    residual!(du, u, def, 0.0, ws)
    @test all(isfinite, du)
    Jd = dense_jacobian(def, ws, u, 0.0)
    @test all(isfinite, Jd)
    @test isempty(missing_entries(Jd, cj.pattern))
    J = jacobian!(jac_prototype(cj), cj, u, 0.0)
    @test compare_entries(Matrix(J), Jd; rtol = 1e-11).passed
end
# A two-cell column holding trace gas in one cell: the mass is a tenth of the
# guard's width, so the guarded pressure is three percent of the true one.
function _trace_column(model)
    solid = SolidComponent(:solid, ρ = 1000.0, φ = 0.5, c = 1500.0, k = 0.3, λ = 1e-5)
    gas = GaseousComponent(:gas, M = 0.044, c = 1000.0, k = 0.025)
    material = Material(
        name = :trace,
        components = (solid, gas),
        reactions = (),
        gas_transport = model,
    )
    problem = PyrolysisProblem(
        mesh = uniform_mesh(0.002, 2),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
            mass = (top = ImpermeableBC(), bottom = ImpermeableBC()),
        ),
        T_initial = z -> 300.0,
        ξ_initial = [z -> 1000.0, z -> 0.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(problem; pressure_tolerance = 1.0)
    u = copy(cp.u0)
    u[mass_index(cp.def.layout, 1, 2)] = 0.1 * cp.abstol[mass_index(cp.def.layout, 1, 2)]
    du = zeros(length(u))
    residual!(du, u, cp.def, 0.0, cp.ws)
    ds, c = cp.ws.derived, cp.ws.contributions
    f = only(
        f for f = 1:n_faces(cp.def.setup.topology) if
        cp.def.setup.topology.faces[f].cells[2] != 0
    )
    return (; ds, F = c.F_mass[2, f], V = ds.V[1], m = u[mass_index(cp.def.layout, 1, 2)])
end

@testset "an interior face reads trace gas" begin
    M, T, Δz = 0.044, 300.0, 0.001
    lumped = _trace_column(LumpedTransfer())
    ds = lumped.ds
    exact = lumped.m * R_GAS * T / (M * ds.φ[1] * lumped.V)
    # The lumped law sees the true pressure; the property evaluation keeps
    # the guarded one, which is what the boundary solves read.
    @test abs(lumped.F) ≈ M * ds.K[2, 1] * exact / (R_GAS * T * Δz) rtol = 1e-9
    @test ds.p[2, 1] < 0.05 * exact
    # A single gas under the dusty model takes the same face law, on the
    # guarded pressure: its interface solves are posed on nonnegative ones.
    dusty = _trace_column(_models.dusty)
    @test abs(dusty.F) ≈ M * dusty.ds.K[2, 1] * dusty.ds.p[2, 1] / (R_GAS * T * Δz) rtol =
        1e-9
end

# A sealed, isothermal coupled column with a pressure peak in the middle:
# the gas flows out of the peak both ways and stays in the column.
function _sealed_column()
    L = 0.01
    solid = SolidComponent(
        :solid,
        ρ = 1000.0,
        c = 1500.0,
        k = 0.3,
        κ = 1e-11,
        λ = 0.0,
        ρ_intrinsic = 1500.0,
    )
    gas = GaseousComponent(:gas, M = 0.044, c = 1000.0, k = 0.025)
    return PyrolysisProblem(
        mesh = uniform_mesh(L, 20),
        material = Material(
            name = :sealed_column,
            components = (solid, gas),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
            mass = (top = ImpermeableBC(), bottom = ImpermeableBC()),
        ),
        T_initial = z -> 400.0,
        ξ_initial = [z -> 800.0, z -> 0.1 + 2.0 * exp(-((z / L - 0.5) / 0.1)^2)],
        tspan = (0.0, 1.0),
        output_times = [0.0, 0.5, 1.0],
    )
end

@testset "gas transport: a sealed coupled column keeps its gas and its solid ($energy form)" for energy in
                                                                                                 (
    :temperature,
    :enthalpy,
)
    problem = _sealed_column()
    cp = setup(problem; energy_state = energy)
    layout, topo = cp.def.layout, cp.def.setup.topology
    @test cp.def.setup.gas isa LumpedTransfer
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, 0.0, cp.ws)
    ds, c = buffers(cp.ws, cp.def, Float64)
    # A permeable solid under a steep pressure gradient: the gas flows.
    @test all(>(0), ds.mob)
    @test maximum(ds.P) > 10 * minimum(ds.P)
    @test maximum(abs, c.F_mass) > 0
    # The sealed faces carry nothing, the solid does not move, and what the
    # gas rows lose and gain sums to zero.
    for tag in (:top, :bottom)
        @test all(iszero, c.F_mass[:, only(boundary_faces(topo, tag))])
    end
    @test all(i -> du[mass_index(layout, i, 1)] == 0, 1:n_cells(layout))
    rates = [du[mass_index(layout, i, 2)] for i = 1:n_cells(layout)]
    @test abs(sum(rates)) <= 1e-12 * sum(abs, rates)
    # Over a solve the gas inventory stays where it started.
    sol = Pyrolysis.Integration.solve(
        problem;
        energy_state = energy,
        reltol = 1e-8,
        abstol = 1e-10,
    )
    @test sol.retcode === :Success
    gas = [sum(sol.m[2, :, k]) for k in eachindex(sol.t)]
    @test maximum(abs, gas .- gas[1]) <= 1e-12 * gas[1]
end

# Two sealed isothermal cells at 600 K with unequal gas concentrations, the gas
# in a matrix carrying the transfer law `λ`.
function _sealed_pair(λ)
    solid = SolidComponent(:solid; ρ = 600.0, c = 1000.0, k = 0.1, φ = 0.4, λ = λ)
    gas = GaseousComponent(:gas; M = 0.032, c = 1000.0, k = 0.03)
    return PyrolysisProblem(
        mesh = uniform_mesh(1.0, 2),
        material = Material(name = :sealed_pair, components = (solid, gas), reactions = ()),
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
            mass = (top = ImpermeableBC(), bottom = ImpermeableBC()),
        ),
        T_initial = z -> 600.0,
        ξ_initial = [z -> 600.0, z -> z < 0.5 ? 1.0 : 2.0],
        tspan = (0.0, 1.0),
    )
end

@testset "gas transport: a transfer law zero at sampled temperatures still transports" begin
    rates = map((
        TableProperty((200.0, 300.0, 600.0, 1000.0, 3000.0), (0.0, 0.0, 1e-5, 0.0, 0.0)),
        1e-5,
    )) do λ
        cp = setup(_sealed_pair(λ))
        @test cp.def.setup.gas isa LumpedTransfer
        du = zeros(length(cp.u0))
        residual!(du, cp.u0, cp.def, 0.0, cp.ws)
        [du[mass_index(cp.def.layout, i, 2)] for i = 1:2]
    end
    @test rates[1] ≈ rates[2] rtol = 1e-12
    @test rates[1][1] > 0
    @test setup(_sealed_pair(0.0)).def.setup.gas isa LumpedTransfer
end

# The Carman–Kozeny permeability reads the state mapping's smoothly floored
# porosity, so a trial state whose skeleton overfills its cell keeps the
# positive mobility of the floor, joined C¹ to the physical states.
@testset "Carman–Kozeny permeability at the smooth porosity" begin
    ℓ = 1e-4
    solid =
        SolidComponent(:s, ρ = 500.0, c = 1500.0, k = 0.2, λ = 1e-5, ρ_intrinsic = 1000.0)
    gas = GaseousComponent(:gas, M = 0.03, c = 1100.0, k = 0.05)
    mat = Material(;
        name = :ck,
        components = (solid, gas),
        reactions = (),
        mixing = MaterialMixing(κ = MixingSpec(CARMAN_KOZENY; length_scale = ℓ)),
    )
    T = 400.0
    for ξ in ((500.0, 0.1), (900.0, 0.1))
        φ = 1 - ξ[1] / 1000.0
        @test Pyrolysis.Properties.effective_permeability(ξ, T, mat, φ) ≈
              min(ℓ^2 * φ^3 / (180 * (1 - φ)^2), ℓ^2) rtol = 1e-14
    end
    # Overfilled: the floored porosity keeps a positive permeability.
    κ(s) = Pyrolysis.Properties.effective_permeability(
        (s, oftype(s, 0.1)),
        T,
        mat,
        Pyrolysis.States.smooth_floor(1 - s / 1000.0, 1e-12),
    )
    @test κ(1100.0) > 0
    @test κ(1100.0) == κ(1000.0 * (1 + 1e-9))
    @test ForwardDiff.derivative(κ, 1100.0) == 0
    # Inside the floor's band the permeability still falls with the solid.
    band = 1000.0 * (1 - 1.5e-12)
    @test ForwardDiff.derivative(κ, band) < 0
    @test isfinite(ForwardDiff.derivative(κ, band))
end

# The transport coefficients at dual-number arguments run one compiled copy of
# their body, and at `Float64` arguments the body inlined into the caller: the
# copy returns the body's values and partials in every bit, on a material of
# three components under each transport law and on the fourteen components of
# the Douglas fir, at two widths; a dual argument reaches the copy, and a
# `Float64` call holds the body.
module _DouglasFirDeck
include(joinpath(@__DIR__, "..", "..", "examples", "douglas_fir_deck.jl"))
end

function _three_components(model)
    solid = SolidComponent(
        :solid,
        ρ = 500.0,
        c = (1200.0, 2.0),
        k = (0.15, 1e-4),
        λ = 2e-6,
        κ = 1e-11,
        ρ_intrinsic = 1400.0,
    )
    gas = GaseousComponent(:gas, M = 0.03, c = (1000.0, 0.4), k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1006.0, k = 0.026)
    return Material(
        name = :three_components,
        gas_transport = model,
        mixing = MaterialMixing(κ = MixingSpec(PARALLEL)),
        components = (solid, gas, air),
        reactions = (),
    )
end

# Dual numbers of width `W` at `x`, each with partials of its own.
function _seeded(x::NTuple{N,Float64}, ::Val{W}) where {N,W}
    D = ForwardDiff.Dual{Nothing,Float64,W}
    return ntuple(
        k -> D(x[k], ForwardDiff.Partials(ntuple(s -> sin(3k + s) * x[k], Val(W)))),
        Val(N),
    )
end

# Every value and partial of a result, in order; and its values alone.
_numbers!(out, x::ForwardDiff.Dual) =
    append!(push!(out, ForwardDiff.value(x)), Tuple(ForwardDiff.partials(x)))
_numbers!(out, x::Real) = push!(out, x)
_numbers!(out, x::Union{Tuple,NamedTuple}) =
    (foreach(v -> _numbers!(out, v), values(x)); out)
_numbers(x) = _numbers!(Float64[], x)
_values!(out, x::Real) = push!(out, ForwardDiff.value(x))
_values!(out, x::Union{Tuple,NamedTuple}) = (foreach(v -> _values!(out, v), values(x)); out)
_values(x) = _values!(Float64[], x)

# The body, inlined into this caller.
_body(ξ, T, material, φ) = Pyrolysis.Properties._coefficients(ξ, T, material, φ)

_callee(mi::Core.MethodInstance) = mi.def.name
_callee(x) = _callee(x.def)
# The functions the optimized code of `f` at the argument types `types` calls
# by a statically resolved call.
function _invoked(f, types)
    code = first(only(code_typed(f, types))).code
    return [_callee(s.args[1]) for s in code if Meta.isexpr(s, :invoke)]
end

@testset "transport coefficients at dual numbers: the compiled copy is the body ($name)" for (
    name,
    material,
    state,
) in (
    (
        "three components, lumped transfer",
        _three_components(_models.lumped),
        ((400.0, 0.2, 0.5), 650.0, 0.7),
    ),
    (
        "three components, dusty gas",
        _three_components(_models.dusty),
        ((400.0, 0.2, 0.5), 650.0, 0.7),
    ),
    ("the Douglas fir, fourteen components", nothing, nothing),
)
    if material === nothing
        cp = setup(_DouglasFirDeck.douglas_fir_section(4, 2; grain = true))
        material = along_axis(cp.problem.material, 1)
        ds = cp.ws.derived
        state = (Tuple(ds.ξ⁺[:, 1]), 450.0, ds.φ[1])
    end
    ξ, T, φ = state
    @test length(ξ) == n_components(material)
    # At `Float64` arguments: the body, inlined.
    plain = transport_coefficients(ξ, T, material, φ)
    @test isequal(_numbers(plain), _numbers(_body(ξ, T, material, φ)))
    types = Tuple{typeof(ξ),typeof(T),typeof(material),typeof(φ)}
    @test !(:_dual_coefficients in _invoked(transport_coefficients, types))
    @test !(:_coefficients in _invoked(transport_coefficients, types))
    for W in (3, 19)
        seeded = _seeded((ξ..., T, φ), Val(W))
        ξd, Td, φd = seeded[1:(end-2)], seeded[end-1], seeded[end]
        for (ξa, Ta, φa) in ((ξd, Td, φd), (ξ, Td, φ))
            dual = transport_coefficients(ξa, Ta, material, φa)
            body = _body(ξa, Ta, material, φa)
            @test keys(dual) == keys(plain)
            @test isequal(_numbers(dual), _numbers(body))
            @test isequal(
                _numbers(Pyrolysis.Properties._dual_coefficients(ξa, Ta, material, φa)),
                _numbers(body),
            )
            @test isequal(_values(dual), _numbers(plain))
            types = Tuple{typeof(ξa),typeof(Ta),typeof(material),typeof(φa)}
            @test :_dual_coefficients in _invoked(transport_coefficients, types)
        end
    end
end

# A sealed, adiabatic, unreacting column of cells between `nodes`: a permeable
# solid of conductivity `k` holding the gases `gases` at the cell temperatures
# `T` and partial pressures `p` (one tuple per cell, in gas order).
function _gas_problem(
    T,
    p;
    nodes = 0.01 .* (0:length(T)),
    gases = (GaseousComponent(:gas; M = 0.028, c = 1000.0, k = 0.02),),
    model = LumpedTransfer(),
    k = 0.01,
    tspan = (0.0, 0.1),
)
    solid = SolidComponent(
        :solid;
        ρ = 1000.0,
        ρ_intrinsic = 2000.0,
        c = 1000.0,
        k = k,
        λ = 0.0,
        κ = 1e-13,
    )
    material = Material(
        name = :gas_cells,
        gas_transport = model,
        components = (solid, gases...),
        reactions = (),
    )
    cell(z) = clamp(searchsortedlast(nodes, z), 1, length(T))
    ξ0 = (500.0, ntuple(_ -> 0.0, length(gases))...)
    concentration(g) =
        z ->
            background_gas_concentration(material, 1 + g, ξ0, T[cell(z)]; P = p[cell(z)][g])
    return PyrolysisProblem(
        mesh = line_mesh(collect(nodes)),
        material = material,
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(), bottom = AdiabaticBC()),
            mass = (top = ImpermeableBC(), bottom = ImpermeableBC()),
        ),
        T_initial = z -> T[cell(z)],
        ξ_initial = [z -> 500.0, (concentration(g) for g in eachindex(gases))...],
        tspan = tspan,
    )
end
_gas_cells(T, p; energy, kwargs...) =
    setup(_gas_problem(T, p; kwargs...); energy_state = energy)

# The residual at `u` and the gas transport kernel's own face fluxes there.
function _transport(cp, u = cp.u0)
    def = cp.def
    du = zeros(length(u))
    residual!(du, u, def, 0.0, cp.ws)
    ds, c = buffers(cp.ws, def, Float64)
    fill!(c.F_mass, 0)
    fill!(c.F_energy, 0)
    kernel = find_kernel(GasTransportKernel, def.kernels)
    contribute!(c, kernel, ds, def.setup.topology, def.setup.material, 0.0)
    return du, copy(c.F_mass), copy(c.F_energy)
end

# The partial derivatives of cell `i`'s energy state in its masses and its
# temperature: the enthalpies and heat capacity of the temperature row, or
# those of the extended caloric relation the inventory form stores.
function _caloric_partials(cp, i)
    ds, s = cp.ws.derived, cp.def.setup
    NC = n_components(cp.def.layout)
    m = SVector{NC}(ntuple(j -> ds.m[j, i], NC))
    energy_state(cp.def.layout) isa TemperatureState &&
        return SVector{NC}(ntuple(j -> ds.h[j, i], NC)), ds.cp_sum[i]
    E_m = ForwardDiff.gradient(x -> extended_energy(s.caloric, s.laws, ds.T[i], x, i), m)
    E_T = ForwardDiff.derivative(T -> extended_energy(s.caloric, s.laws, T, m, i), ds.T[i])
    return E_m, E_T
end

# Every cell's temperature rate in the residual `du`.
function _temperature_rates(cp, du)
    layout = cp.def.layout
    NC = n_components(layout)
    return map(1:n_cells(layout)) do i
        energy_state(layout) isa TemperatureState && return du[energy_index(layout, i)]
        E_m, E_T = _caloric_partials(cp, i)
        ṁ = SVector{NC}(ntuple(j -> du[mass_index(layout, i, j)], NC))
        (du[energy_index(layout, i)] - E_m' * ṁ) / E_T
    end
end

# Every cell's temperature rate from the gas transport alone, with the scale of
# its terms: the enthalpy each face carries in less the enthalpy its masses
# held in the cell.
function _gas_rates(cp, F_mass, q)
    topo, g = cp.def.setup.topology, cp.ws.derived.geometry
    rates = map(1:n_cells(topo)) do i
        E_m, C = _caloric_partials(cp, i)
        rate, scale = 0.0, 0.0
        for f in topo.cells[i].faces
            o, nb = topo.faces[f].cells
            nb == 0 && continue
            σ = o == i ? -1.0 : 1.0
            held = sum(F_mass[j, f] * E_m[j] for j in eachindex(E_m))
            rate += σ * g.face_area[f] * (q[f] - held)
            scale += g.face_area[f] * (abs(q[f]) + abs(held))
        end
        (rate / C, scale / C)
    end
    return first.(rates), last.(rates)
end

# The distance-weighted face temperature of the interior face `f`.
function _face_temperature(cp, f)
    ds, topo = cp.ws.derived, cp.def.setup.topology
    o, nb = topo.faces[f].cells
    d_o = center_to_face_distance(ds.geometry, topo, f, o)
    d_n = center_to_face_distance(ds.geometry, topo, f, nb)
    return (d_n * ds.T[o] + d_o * ds.T[nb]) / (d_o + d_n), d_o, d_n
end

const _HOT = ([600.0, 600.0, 300.0], [(3e5,), (2e5,), (1e5,)])
const _COLD = ([300.0, 300.0, 600.0], [(3e5,), (2e5,), (1e5,)])
const _MIRRORED = ([300.0, 600.0, 600.0], [(1e5,), (2e5,), (3e5,)])

# The conductivity a face adds for the net heat-capacity flux `C` of constant
# heat capacities: the least that keeps both cells' couplings nonnegative.
_added(C, d_o, d_n, k_f) = max(0.0, C * d_o - k_f, -C * d_n - k_f)

# The initial state with the gas of the first cell scaled by 1 + s, `k` its row.
_scaled(cp, k, s) = (u = copy(cp.u0); u[k] *= 1 + s; u)

# The interior face of a column of two cells.
_interior_face(cp) = only(
    f for f in eachindex(cp.def.setup.topology.faces) if
    cp.def.setup.topology.faces[f].cells[2] != 0
)

@testset "gas enthalpy at a plateau edge: no extremum ($energy form)" for energy in (
    :temperature,
    :enthalpy,
)
    # At a cell Péclet number of 38 the edge face is upwind: the gas reaches
    # the cell downstream at the plateau's enthalpy, and conduction no longer
    # reaches back across the face, so the plateau keeps its temperature and
    # only the cell downstream changes.
    for ((T, p), downstream) in ((_HOT, 3), (_COLD, 3), (_MIRRORED, 1))
        cp = _gas_cells(T, p; energy)
        du, F_mass, q = _transport(cp)
        ds, topo, g = cp.ws.derived, cp.def.setup.topology, cp.ws.derived.geometry
        rates = _temperature_rates(cp, du)
        scale = last(_gas_rates(cp, F_mass, q))
        for i in eachindex(T)
            T[i] == maximum(T) && @test rates[i] <= 1e-13 * scale[i]
            T[i] == minimum(T) && @test rates[i] >= -1e-13 * scale[i]
        end
        @test abs(rates[2]) <= 1e-13 * scale[2]
        f = only(
            topo.cells[downstream].faces[k] for
            k = 1:2 if topo.faces[topo.cells[downstream].faces[k]].cells[2] != 0
        )
        upstream = 2
        C = last(_caloric_partials(cp, downstream))
        inflow = abs(F_mass[2, f]) * (ds.h[2, upstream] - ds.h[2, downstream])
        @test rates[downstream] ≈ g.face_area[f] * inflow / C rtol = 1e-12
        T == _HOT[1] && @test rates[3] ≈ 2.291912449 atol = 1e-9
    end
    # Under a uniform pressure no gas moves and only conduction remains.
    cp = _gas_cells(_HOT[1], fill((2e5,), 3); energy)
    du, F_mass, q = _transport(cp)
    @test maximum(abs, _gas_rates(cp, F_mass, q)[1]) <= 1e-12
end

@testset "gas enthalpy: the kernel's species fluxes are the mass law's ($energy form)" for energy in
                                                                                           (
    :temperature,
    :enthalpy,
)
    T, p = _HOT
    cp = _gas_cells(T, p; energy)
    du, F_mass, q = _transport(cp)
    ds, topo = cp.ws.derived, cp.def.setup.topology
    kernel = find_kernel(GasTransportKernel, cp.def.kernels)
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        nb == 0 && continue
        d_o = center_to_face_distance(ds.geometry, topo, f, o)
        d_n = center_to_face_distance(ds.geometry, topo, f, nb)
        side(i) = (
            SVector(ds.p[2, i]),
            (K = SVector(ds.K[2, i]), t = ds.molecular_resistance[i], mob = ds.mob[i]),
        )
        (pl, cl), (pr, cr) = side(o), side(nb)
        n = interface_flux(pl, pr, ds.T_trial[o], ds.T_trial[nb], d_o, d_n, cl, cr).n
        @test F_mass[1, f] == 0
        @test F_mass[2, f] == n[1] * kernel.masses[1]
    end
end

@testset "gas enthalpy at a uniform temperature: no transport heating ($energy form)" for energy in
                                                                                          (
    :temperature,
    :enthalpy,
)
    # Two gases whose partial pressures vary from cell to cell of a stretched
    # column, all of them well above the caloric relation's mass scale, so its
    # partial derivatives are the enthalpies and the heat capacity.
    gases = (
        GaseousComponent(:a; M = 0.028, c = (1000.0, 0.3), k = 0.02),
        GaseousComponent(:b; M = 0.044, c = 1200.0, k = 0.02),
    )
    p = [(2e5, 0.5e5), (1e5, 1e5), (0.4e5, 2.5e5)]
    for model in values(_models)
        cp = _gas_cells(
            fill(600.0, 3),
            p;
            energy,
            gases,
            model,
            nodes = [0.0, 0.005, 0.02, 0.03],
        )
        du, F_mass, q = _transport(cp)
        ds, s = cp.ws.derived, cp.def.setup
        if energy === :enthalpy
            for i = 1:3
                m = ntuple(j -> ds.m[j, i], 3)
                @test all(j -> m[j] >= s.caloric.δ[i], 2:3)
                @test regularization(s.caloric, m, i) == 0
            end
        end
        @test count(>(0), abs.(F_mass)) >= 4
        gas, scale = _gas_rates(cp, F_mass, q)
        @test all(abs.(gas) .<= 1e-13 .* scale)
        @test maximum(abs, _temperature_rates(cp, du)) <= 1e-13 * maximum(scale)
    end
end

@testset "gas enthalpy with counterflowing species ($energy form)" for energy in (
    :temperature,
    :enthalpy,
)
    # Two gases of one molar mass at one total pressure trade places across a
    # temperature jump: equal and opposite mass fluxes, so no net mass moves,
    # but their heat capacities differ, so the net heat-capacity flux
    # C = Σⱼ Fⱼ cⱼ moves heat, from the cold cell to the hot one. In a
    # conducting matrix the face carries both gases at the face temperature
    # and the cold cell heats; in a nearly insulating one the face adds the
    # conductivity that keeps both couplings nonnegative, and the cold cell,
    # which C leaves, is no longer reached across the face.
    gases = (
        GaseousComponent(:a; M = 0.028, c = 1000.0, k = 0.02),
        GaseousComponent(:b; M = 0.028, c = 1500.0, k = 0.02),
    )
    for k in (0.01, 1e-4)
        cp = _gas_cells(
            [600.0, 300.0],
            [(1.8e5, 0.2e5), (0.2e5, 1.8e5)];
            energy,
            gases,
            model = _models.dusty,
            k,
        )
        du, F_mass, q = _transport(cp)
        ds, laws = cp.ws.derived, cp.def.setup.laws
        f = _interior_face(cp)
        o, nb = cp.def.setup.topology.faces[f].cells
        Fa, Fb = F_mass[2, f], F_mass[3, f]
        @test Fa > 0 > Fb
        @test abs(Fa + Fb) <= 1e-10 * abs(Fa)
        T_f, d_o, d_n = _face_temperature(cp, f)
        k_f = guarded_harmonic_mean(ds.k[o], ds.k[nb], d_o, d_n)
        D = _added(1000.0 * Fa + 1500.0 * Fb, d_o, d_n, k_f)
        @test (D == 0) == (k == 0.01)
        h = component_enthalpies(laws, T_f)
        @test q[f] ≈ Fa * h[2] + Fb * h[3] + D * (ds.T[o] - ds.T[nb]) / (d_o + d_n) rtol =
            1e-12
        @test abs(q[f]) > 1e-3 * abs(Fa) * h[2]
        rates = _temperature_rates(cp, du)
        scale = last(_gas_rates(cp, F_mass, q))
        @test rates[o] < 0
        if D > 0
            @test abs(rates[nb]) <= 1e-13 * scale[nb]
        else
            @test rates[nb] > 0
        end
    end
end

@testset "gas enthalpy: an exactly zero flux carries exactly nothing ($energy form)" for energy in
                                                                                         (
    :temperature,
    :enthalpy,
)
    # Empty pores across a temperature jump.
    for (gases, p, model) in (
        (
            (GaseousComponent(:gas; M = 0.028, c = 1000.0, k = 0.02),),
            [(0.0,), (0.0,)],
            LumpedTransfer(),
        ),
        (
            (
                GaseousComponent(:a; M = 0.028, c = 1000.0, k = 0.02),
                GaseousComponent(:b; M = 0.044, c = 1500.0, k = 0.02),
            ),
            [(0.0, 0.0), (0.0, 0.0)],
            _models.dusty,
        ),
    )
        cp = _gas_cells([600.0, 300.0], p; energy, gases, model)
        du, F_mass, q = _transport(cp)
        @test all(iszero, F_mass)
        @test all(iszero, q)
    end
end

@testset "gas enthalpy on unequal cells, resolved and upwind ($energy form)" for energy in (
    :temperature,
    :enthalpy,
)
    # Cells of 5, 15 and 10 mm, with the flow both ways. The face carries the
    # enthalpy at the distance-weighted face temperature plus
    # D (T_o − T_n)/(d_o + d_n), D = max(0, F c d_o − k_f, −F c d_n − k_f):
    # nothing more in a conducting matrix (k = 1), the excess of the upstream
    # half cell's heat-capacity flux over conduction in a poorly conducting one.
    for k in (1.0, 0.01),
        (T, p, nodes) in
        ((_HOT..., [0.0, 0.005, 0.02, 0.03]), (_MIRRORED..., [0.0, 0.01, 0.025, 0.03]))

        cp = _gas_cells(T, p; energy, nodes, k)
        du, F_mass, q = _transport(cp)
        ds, topo, laws = cp.ws.derived, cp.def.setup.topology, cp.def.setup.laws
        for f = 1:n_faces(topo)
            o, nb = topo.faces[f].cells
            nb == 0 && continue
            @test all(isfinite, F_mass[:, f])
            @test sign(F_mass[2, f]) == sign(ds.p[2, o] - ds.p[2, nb])
            T_f, d_o, d_n = _face_temperature(cp, f)
            interpolated = sum(F_mass[:, f] .* component_enthalpies(laws, T_f))
            k_f = guarded_harmonic_mean(ds.k[o], ds.k[nb], d_o, d_n)
            D = _added(1000.0 * F_mass[2, f], d_o, d_n, k_f)
            if k == 1.0
                @test D == 0
                @test q[f] == interpolated
            else
                @test D > 0
                @test q[f] ≈ interpolated + D * (ds.T[o] - ds.T[nb]) / (d_o + d_n) rtol =
                    1e-12
            end
        end
        rates = _temperature_rates(cp, du)
        scale = last(_gas_rates(cp, F_mass, q))
        for i in eachindex(T)
            T[i] == maximum(T) && @test rates[i] <= 1e-13 * scale[i]
            T[i] == minimum(T) && @test rates[i] >= -1e-13 * scale[i]
        end
    end
end

# A heat capacity that peaks a hundredfold over 60 μK.
const _PEAKED = TableProperty((600.00030, 600.00033, 600.00036), (1000.0, 100000.0, 1000.0))

@testset "gas enthalpy across the knots of a tabulated heat capacity ($energy form)" for energy in
                                                                                         (
    :temperature,
    :enthalpy,
)
    # Two cells 0.5 mK apart straddle the peak, and the face is upwind: the
    # added conductivity follows the enthalpy secants across the knots, so
    # the hot cell is not heated.
    gases = (GaseousComponent(:gas; M = 0.028, c = _PEAKED, k = 0.02),)
    cp = _gas_cells([600.0005, 600.0], [(3e5,), (1e5,)]; energy, gases)
    du, F_mass, q = _transport(cp)
    ds, topo, laws = cp.ws.derived, cp.def.setup.topology, cp.def.setup.laws
    f = _interior_face(cp)
    o, nb = topo.faces[f].cells
    T_f, d_o, d_n = _face_temperature(cp, f)
    h(T) = component_enthalpies(laws, T)[2]
    a(T) = (d_o + d_n) * F_mass[2, f] * (h(T_f) - h(T)) / (ds.T[nb] - ds.T[o])
    k_f = guarded_harmonic_mean(ds.k[o], ds.k[nb], d_o, d_n)
    D =
        face_peclet(find_kernel(GasTransportKernel, cp.def.kernels), ds, topo, f).diffusion *
        k_f
    @test D ≈ max(0.0, a(ds.T[o]) - k_f, a(ds.T[nb]) - k_f) rtol = 1e-9
    @test D > 0
    rates = _temperature_rates(cp, du)
    scale = last(_gas_rates(cp, F_mass, q))
    @test rates[o] <= 1e-13 * scale[o]
    @test rates[nb] >= -1e-13 * scale[nb]
end

@testset "gas enthalpy: the added conductivity is continuous across the secant limit" begin
    # Temperature differences just under and just over the resolution below
    # which the secants give way to their limit, with the face upwind: for a
    # heat capacity linear in T, and for the peaked table with a knot inside
    # the owner's half interval.
    τ = Pyrolysis.Kernels.SECANT_RESOLUTION
    for (c, T_o) in (((1000.0, 0.4), 600.0), (_PEAKED, 600.00033 + 1.5e-9))
        gases = (GaseousComponent(:gas; M = 0.028, c, k = 0.02),)
        added = map((1 - 1e-3, 1 + 1e-3)) do r
            cp = _gas_cells(
                [T_o, T_o - r * τ * T_o],
                [(3e5,), (1e5,)];
                energy = :temperature,
                gases,
            )
            _transport(cp)
            kernel = find_kernel(GasTransportKernel, cp.def.kernels)
            face_peclet(kernel, cp.ws.derived, cp.def.setup.topology, _interior_face(cp)).diffusion
        end
        @test all(>(0), added)
        @test added[1] ≈ added[2] rtol = 1e-3
    end
end

@testset "gas enthalpy conserves energy across each face ($energy form)" for energy in (
    :temperature,
    :enthalpy,
)
    # Two cells: what one gains the other loses. Three cells: a sealed,
    # adiabatic column holds its total enthalpy.
    for (T, p) in (([600.0, 300.0], [(3e5,), (1e5,)]), _HOT, _COLD)
        cp = _gas_cells(T, p; energy)
        du, F_mass, q = _transport(cp)
        ds, layout = cp.ws.derived, cp.def.layout
        rates = _temperature_rates(cp, du)
        H = map(eachindex(T)) do i
            E_m, C = _caloric_partials(cp, i)
            C * rates[i] + sum(E_m[j] * du[mass_index(layout, i, j)] for j = 1:2)
        end
        scale = sum(abs, cp.ws.derived.geometry.face_area) * maximum(abs, q)
        @test abs(sum(H)) <= 1e-13 * scale
        length(T) == 2 && @test H[1] ≈ -H[2] rtol = 1e-12
    end
end

@testset "gas enthalpy derivatives across a flow reversal and the upwind switch ($energy form)" for energy in
                                                                                                    (
    :temperature,
    :enthalpy,
)
    # The gas of the hot cell, scaled by 1 + s, sets the flow. Dense and
    # colored Jacobians agree with central differences on either side of each
    # switch, and the face's added conductivity is zero on one side of the
    # upwind switch and positive on the other.
    function check(cp, k, s)
        def, ws = cp.def, cp.ws
        state = _scaled(cp, k, s)
        residual(x) = (du = zeros(length(x)); residual!(du, x, def, 0.0, ws); du)
        J = jac_prototype(cp.jacobian)
        Jd = dense_jacobian(def, ws, state, 0.0)
        jacobian!(J, cp.jacobian, state, 0.0)
        @test compare_entries(Matrix(J), Jd; rtol = 1e-11).passed
        h = 1e-7
        up, down = copy(state), copy(state)
        up[k] += h * cp.u0[k]
        down[k] -= h * cp.u0[k]
        fd = (residual(up) - residual(down)) / (2h)
        ad = Jd[:, k] * cp.u0[k]
        @test maximum(abs, ad - fd) <= 1e-6 * maximum(abs, ad)
        return ad
    end
    # A resolved reversal: the carried enthalpy is h(T_f) on both sides, so
    # only the mass law's own upwind switch acts, and each energy row's
    # derivative jumps by its mass rate's jump times h(T_f), less the cell's
    # own enthalpy in the temperature form.
    cp = _gas_cells([600.0, 300.0], [(2e5,), (2e5,)]; energy)
    layout = cp.def.layout
    k = mass_index(layout, 1, 2)
    slopes = map((-1e-3, 1e-3)) do s
        @test sign(_transport(cp, _scaled(cp, k, s))[2][2, _interior_face(cp)]) == sign(s)
        check(cp, k, s)
    end
    _transport(cp)
    ds = cp.ws.derived
    h_f = component_enthalpies(
        cp.def.setup.laws,
        first(_face_temperature(cp, _interior_face(cp))),
    )[2]
    for i = 1:2
        below, above = (slope[mass_index(layout, i, 2)] for slope in slopes)
        jump = (above - below) * h_f
        energy === :temperature &&
            (jump = (above - below) * (h_f - ds.h[2, i]) / ds.cp_sum[i])
        e = energy_index(layout, i)
        @test slopes[2][e] - slopes[1][e] ≈ jump rtol = 0.02
    end
    # The upwind switch: from a pressure ratio of three, where the face is
    # upwind, down to nearly equal pressures, where it is resolved.
    cp = _gas_cells([600.0, 300.0], [(3e5,), (1e5,)]; energy)
    k = mass_index(cp.def.layout, 1, 2)
    kernel = find_kernel(GasTransportKernel, cp.def.kernels)
    f = _interior_face(cp)
    function added(s)
        _transport(cp, _scaled(cp, k, s))
        return face_peclet(kernel, cp.ws.derived, cp.def.setup.topology, f).diffusion
    end
    lo, hi = -0.66, 0.0
    @test added(lo) == 0 && added(hi) > 0
    for _ = 1:50
        mid = (lo + hi) / 2
        added(mid) > 0 ? (hi = mid) : (lo = mid)
    end
    for s in (lo - 2e-3, hi + 2e-3, 0.0)
        @test (added(s) > 0) == (s > lo)
        check(cp, k, s)
    end
end

@testset "gas enthalpy: face Péclet number and added conductivity" begin
    # On the hot plateau the hot/cold face has a cell Péclet number of 38.3,
    # and the face adds max(0, F c d_up/k_f − 1) face conductivities: Pe/2 − 1
    # on equal cells. In a conducting matrix nothing is added.
    for k in (0.01, 1.0), nodes in (0.01 .* (0:3), [0.0, 0.005, 0.02, 0.03])
        cp = _gas_cells(_HOT...; energy = :temperature, nodes, k)
        du, F_mass, q = _transport(cp)
        ds, topo = cp.ws.derived, cp.def.setup.topology
        kernel = find_kernel(GasTransportKernel, cp.def.kernels)
        for f = 1:n_faces(topo)
            o, nb = topo.faces[f].cells
            r = face_peclet(kernel, ds, topo, f)
            if nb == 0
                @test isnan(r.peclet) && isnan(r.diffusion)
                continue
            end
            d_o = center_to_face_distance(ds.geometry, topo, f, o)
            d_n = center_to_face_distance(ds.geometry, topo, f, nb)
            k_f = guarded_harmonic_mean(ds.k[o], ds.k[nb], d_o, d_n)
            C = 1000.0 * F_mass[2, f]
            @test r.peclet ≈ abs(C) * (d_o + d_n) / k_f rtol = 1e-14
            @test r.diffusion ≈ _added(C, d_o, d_n, k_f) / k_f rtol = 1e-12
            k == 1.0 && @test r.diffusion == 0
            if k == 0.01 && nodes isa AbstractRange && Set((o, nb)) == Set((2, 3))
                @test r.peclet ≈ 38.2629 atol = 1e-4
                @test r.diffusion ≈ r.peclet / 2 - 1 rtol = 1e-12
            end
        end
    end
end

@testset "gas enthalpy over a solve: the plateau stays within its extremes ($energy form)" for energy in
                                                                                               (
    :temperature,
    :enthalpy,
)
    # The sealed hot plateau over the second in which its pressures equalize:
    # gas pours from the plateau into the cold cell, and no temperature leaves
    # the initial range by more than the integration tolerance allows.
    for (T, p) in (_HOT, _COLD)
        problem = _gas_problem(T, p; tspan = (0.0, 1.0))
        sol = Pyrolysis.Integration.solve(
            problem;
            energy_state = energy,
            reltol = 1e-8,
            abstol = 1e-10,
            saveat = 0.01,
        )
        @test sol.retcode === :Success
        pressure = sol.gas.pressure
        @test maximum(pressure[:, end]) - minimum(pressure[:, end]) <
              0.1 * (maximum(pressure[:, 1]) - minimum(pressure[:, 1]))
        @test maximum(sol.T) <= 600 + 1e-4
        @test minimum(sol.T) >= 300 - 1e-4
    end
end

@testset "gas enthalpy: warmed residual allocates nothing ($energy form)" for energy in (
    :temperature,
    :enthalpy,
)
    cp = _gas_cells(_HOT...; energy)
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, 0.0, cp.ws)
    @test (@allocated residual!(du, cp.u0, cp.def, 0.0, cp.ws)) == 0
end

# ============================================================================
# Gas transport coefficients along the face normal under the material's frames
# ============================================================================

_axes(v, r) = PerAxis(r[1] * v, r[2] * v, r[3] * v)

# A wood that chars and makes a pyrolysis gas (wood, char, the gas, air in its
# pores) under one of the three transport models: the lumped law with the gas
# transfer coefficient alone, the lumped law with Darcy flow, the dusty-gas law
# whose capillary diameter follows from the permeability. `per_axis` gives the
# conductivity, the gas transfer coefficient and the permeability per material
# axis, with ratios up to 1000 between axes and the two solids' anisotropies
# differing.
function _axis_wood(model; per_axis = true)
    λ, κ, transport = if model === :lumped
        1e-5, 0.0, LumpedTransfer()
    elseif model === :darcy
        1e-6, 1e-13, LumpedTransfer()
    else
        0.0, 1e-13, DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
    end
    kw, kc, λw, κw, λc, κc =
        per_axis ?
        (
            PerAxis((0.20, 2.5e-4), 0.15, 0.12),
            PerAxis(0.12, 0.08, 0.07),
            _axes(λ, (100.0, 1.0, 2.0)),
            _axes(κ, (1e3, 1.0, 3.0)),
            _axes(3λ, (20.0, 1.0, 1.5)),
            _axes(10κ, (30.0, 1.0, 2.0)),
        ) : ((0.10, 1e-4), 0.08, λ, κ, 3λ, 10κ)
    virgin = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = kw,
        ε = 0.9,
        λ = λw,
        κ = κw,
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = kc,
        ε = 0.95,
        λ = λc,
        κ = κc,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    return Material(
        name = :wood,
        components = (virgin, char, gas, air),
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
        gas_transport = transport,
    )
end

# A 2 cm × 1 cm box of 4 × 3 cells of the wood, its start graded along the
# height: the top heated and exchanging with air through the analogy film, the
# other sides adiabatic and impermeable. The per-axis wood under `orientation`,
# the isotropic one without.
function _axis_box(model; orientation = grain_along(1; radial = 2))
    ξ = (s -> 450.0 - 1e4 * s, s -> 15.0 + 1e3 * s, s -> 0.5 + 20s, s -> 0.4)
    return PyrolysisProblem(;
        mesh = box_mesh(
            collect(range(0.0, 0.02; length = 5)),
            collect(range(0.0, 0.01; length = 4)),
        ),
        material = _axis_wood(model; per_axis = orientation !== nothing),
        bc_set = BoundaryConditionSet(
            thermal = (top = _heated(),),
            mass = (top = AmbientGasBC(_air()),),
        ),
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = [x -> f(x[2]) for f in ξ],
        tspan = (0.0, 1.0),
        orientation,
    )
end

# The start of a prepared problem and the start with every unknown moved by up
# to a tenth.
_axis_states(@nospecialize(cp)) =
    (start = copy(cp.u0), perturbed = cp.u0 .* (1 .+ 0.1 .* sin.(1:length(cp.u0))))

# The frame of material axes turned by β about the first direction, then by θ
# about the depth: its columns the axes in the mesh's two directions and the
# depth, `R_z(θ) R_x(β)`.
function _turned_frame(θ, β)
    cθ, sθ, cβ, sβ = cos(θ), sin(θ), cos(β), sin(β)
    return SMatrix{3,3,Float64,9}(cθ, sθ, 0.0, -sθ * cβ, cθ * cβ, sβ, sθ * sβ, -cθ * sβ, cβ)
end

# The weights `(p_a·n)²` of the three axes of that frame at a face whose normal
# is the mesh's direction `k`: the squares of row `k` of the frame.
function _turned_weights(θ, β, k)
    cθ, sθ, cβ, sβ = cos(θ), sin(θ), cos(β), sin(β)
    return k == 1 ? (cθ^2, (sθ * cβ)^2, (sθ * sβ)^2) : (sθ^2, (cθ * cβ)^2, (cθ * sβ)^2)
end

# The gas transport kernel of `cp` reading its coefficients with the frame `Q`
# at every face, its materials along the axes those setup resolved.
function _reframed(@nospecialize(cp), problem, Q)
    kernel = find_kernel(GasTransportKernel, cp.def.kernels)
    s = cp.def.setup
    frame = SMatrix{2,3,Float64,6}(Q[SOneTo(2), :])
    frames = FaceFrames(fill(frame, n_faces(s.topology)), kernel.frames.axes)
    return GasTransportKernel(
        kernel.model,
        s.topology,
        cp.ws.derived.geometry,
        problem.bc_set,
        s.material,
        kernel.laws;
        contact = kernel.contact,
        sealed = kernel.sealed,
        frames,
    )
end

# The coefficients of cell `i` along material axis `a` of `material`, as the
# derived state holds those of a material of one set of laws: the kernel's
# gases' wall coefficients, the molecular resistance and the Darcy mobility over
# the floored viscosity.
function _along(material, a, kernel, ds, i)
    m = along_axis(material, a)
    T = ds.T_trial[i]
    co = transport_coefficients(Tuple(ds.ξ⁺[:, i]), T, m, ds.φ[i])
    return (
        K = [co.K[j] for j in kernel.indices],
        t = co.t,
        mob = co.κ / smooth_floor(m.gas_viscosity(T), MU_FLOOR),
    )
end

_relative(a, b) = b == 0 ? abs(a) : abs(a - b) / abs(b)

# Under a frame turned by θ about the depth, a cell's coefficient `c` at a face
# of normal e₁ is c₁ cos²θ + c₂ sin²θ and at a face of normal e₂
# c₁ sin²θ + c₂ cos²θ; under a frame turned about an in-plane direction as well
# the third axis enters, `Σ_a c_a w_a` with all three weights nonzero. Each wall
# coefficient, the molecular resistance and the mobility, and the conductivity
# floored after the sum, read from the buffer the residual filled and from the
# derived state.
function _along_normal(model)
    worst = 0.0
    @testset "$model" begin
        problem = _axis_box(model)
        material = problem.material
        cp = setup(problem; use_ale = false)
        topo = cp.def.setup.topology
        @test find_kernel(GasTransportKernel, cp.def.kernels).frames isa FaceFrames
        turns = ((0.0, 0.0), (0.3, 0.0), (π / 6, 0.0), (1.0, 0.0), (0.3, 0.7), (1.0, 0.4))
        for (state, u) in pairs(_axis_states(cp))
            _transport(cp, u)
            ds, c = buffers(cp.ws, cp.def, Float64)
            g = ds.geometry
            direction = map(1:n_faces(topo)) do f
                n = g.face_normal[f]
                k = abs(n[1]) > 0.5 ? 1 : 2
                @test n[3-k] == 0
                k
            end
            for (θ, β) in turns
                kernel = _reframed(cp, problem, _turned_frame(θ, β))
                e = 0.0
                for f = 1:n_faces(topo), i in topo.faces[f].cells
                    i == 0 && continue
                    w = _turned_weights(θ, β, direction[f])
                    c₁, c₂, c₃ = ntuple(a -> _along(material, a, kernel, ds, i), 3)
                    k_a = axis_conductivities(kernel.frames, ds, i)
                    K = w[1] .* c₁.K .+ w[2] .* c₂.K .+ w[3] .* c₃.K
                    t = w[1] * c₁.t + w[2] * c₂.t + w[3] * c₃.t
                    mob = w[1] * c₁.mob + w[2] * c₂.mob + w[3] * c₃.mob
                    k = smooth_floor(
                        w[1] * k_a[1] + w[2] * k_a[2] + w[3] * k_a[3],
                        CONDUCTIVITY_FLOOR,
                    )
                    for source in (c, nothing)
                        _, co = _face_pore(kernel.frames, source, kernel, ds, f, i)
                        k_n = _face_conductivity(kernel.frames, source, kernel, ds, f, i)
                        e = max(
                            e,
                            maximum(_relative.(co.K, K)),
                            _relative(co.t, t),
                            _relative(co.mob, mob),
                            _relative(k_n, k),
                        )
                    end
                end
                @test e <= 1e-14
                worst = max(worst, e)
            end
        end
    end
    return worst
end

@testset "a coefficient along the normal is Σ_a c_a (p_a·n)² of the frame at the face" begin
    foreach(_along_normal, (:lumped, :darcy, :dusty))
end

# The buffer's rows after a residual hold, per cell and material axis, the
# coefficients of the material along that axis as setup resolved it, at the
# cell's positive-part concentrations, trial temperature and porosity: the
# gases' wall coefficients, the molecular resistance, the mobility over the
# floored viscosity, the unfloored conductivity.
function _rows(model)
    entries = 0
    @testset "$model" begin
        cp = setup(_axis_box(model); use_ale = false)
        topo = cp.def.setup.topology
        kernel = find_kernel(GasTransportKernel, cp.def.kernels)
        frames = kernel.frames
        NG = length(kernel.indices)
        R = NG + 3
        @test transport_rows(cp.def.kernels) == 3R
        for (state, u) in pairs(_axis_states(cp))
            _transport(cp, u)
            ds, c = buffers(cp.ws, cp.def, Float64)
            @test size(c.axis_transport) == (3R, n_cells(topo))
            for i = 1:n_cells(topo), a = 1:3
                m = frames.axes[a]
                T = ds.T_trial[i]
                co = transport_coefficients(Tuple(ds.ξ⁺[:, i]), T, m, ds.φ[i])
                @test c.axis_transport[(a-1)*R .+ (1:R), i] == [
                    [co.K[j] for j in kernel.indices]
                    co.t
                    co.κ / smooth_floor(m.gas_viscosity(T), MU_FLOOR)
                    axis_conductivities(frames, ds, i)[a]
                ]
                entries += 1
            end
        end
    end
    return entries
end

@testset "the buffer holds each cell's coefficients along the material axes" begin
    foreach(_rows, (:lumped, :darcy, :dusty))
end

# A box of 4 × 3 cells of a wood whose gas transport laws are one along its
# three axes and whose conductivity differs between them, so that the gas
# transport holds the material's frames, under a pore-gas viscosity that is
# zero at 650 K; every side adiabatic and impermeable.
function _viscous_box()
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = PerAxis(0.2, 0.15, 0.12),
        ε = 0.9,
        λ = 1e-6,
        κ = 1e-13,
    )
    material = Material(
        name = :wood,
        components = (
            wood,
            GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
            GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026),
        ),
        gas_transport = LumpedTransfer(),
        gas_viscosity = T -> 1.8e-5 * ((T - 650.0) / 350.0)^2,
    )
    return PyrolysisProblem(;
        mesh = box_mesh(
            collect(range(0.0, 0.02; length = 5)),
            collect(range(0.0, 0.01; length = 4)),
        ),
        material,
        bc_set = BoundaryConditionSet(
            thermal = (top = AdiabaticBC(),),
            mass = (top = ImpermeableBC(),),
        ),
        T_initial = x -> 600.0,
        ξ_initial = [x -> 450.0, x -> 0.5, x -> 0.4],
        tspan = (0.0, 1.0),
        orientation = grain_along(1; radial = 2),
    )
end

# Cells at 650 K (a viscosity of zero), at 650.1 K (inside the floor's band),
# at 600 K and at 700 K: along each axis the mobility is the derived state's,
# floored as it floors it.
function _floored_mobility()
    @testset "a viscosity of zero at 650 K" begin
        cp = setup(_viscous_box(); use_ale = false)
        L = cp.def.layout
        kernel = find_kernel(GasTransportKernel, cp.def.kernels)
        @test kernel.frames isa FaceFrames
        u = copy(cp.u0)
        for i = 1:n_cells(L)
            u[energy_index(L, i)] = (650.0, 650.1, 600.0, 700.0)[mod1(i, 4)]
        end
        _transport(cp, u)
        ds, c = buffers(cp.ws, cp.def, Float64)
        R = length(kernel.indices) + 3
        @test ds.mob[1] ≈ 1e-13 / MU_FLOOR rtol = 1e-14
        @test 1e-13 / (2MU_FLOOR) < ds.mob[2] < 1e-13 / MU_FLOOR
        for i = 1:n_cells(L)
            along = axis_coefficients(kernel.frames, kernel, ds, i)
            for a = 1:3
                @test along[a].mob == ds.mob[i]
                @test c.axis_transport[(a-1)*R+R-1, i] == ds.mob[i]
            end
        end
    end
end

@testset "the mobility along each axis takes the floored viscosity" begin
    _floored_mobility()
end

# A contributions buffer built without the rows of the coefficients along the
# axes is refused by the framed kernel, the message naming the keyword.
function _without_rows(model)
    @testset "$model" begin
        cp = setup(_axis_box(model); use_ale = false)
        L, topo = cp.def.layout, cp.def.setup.topology
        _transport(cp)
        kernel = find_kernel(GasTransportKernel, cp.def.kernels)
        c = Contributions{Float64}(
            n_components(L),
            1,
            n_cells(L),
            n_faces(topo),
            n_nodes(topo),
            2,
        )
        err = try
            contribute!(c, kernel, cp.ws.derived, topo, cp.def.setup.material, 0.0)
            nothing
        catch e
            e
        end
        @test err isa DimensionMismatch
        @test occursin("transport_rows", sprint(showerror, err))
    end
end

@testset "a buffer without the rows along the axes is refused" begin
    foreach(_without_rows, (:lumped, :darcy, :dusty))
end

# `face_peclet` on the 17 interior faces of the box against its definition from
# the face's species fluxes, recomputed into a zeroed buffer by the kernel
# tested: `peclet = (d_o + d_n)|C|/k_f`, `C = Σⱼ Fⱼ cⱼ(T_f)`, and
# `diffusion = max(0, C d_o − k_f, −C d_n − k_f)/k_f` (the gases' heat
# capacities are constant, so the enthalpy secants are the slopes), `k_f` the
# guarded harmonic mean of each side's conductivity along the normal: the
# derived state's for the isotropic wood; under the frame the deck defines (the
# identity) or turned by 0.4 about the depth, `Σ_a k_a w_a` floored, `w_a` in
# closed form.
function _peclet_definition(model, variant)
    worst = 0.0
    @testset "$model, $variant" begin
        problem = _axis_box(
            model;
            orientation = variant === :isotropic ? nothing : grain_along(1; radial = 2),
        )
        cp = setup(problem; use_ale = false)
        topo = cp.def.setup.topology
        θ = variant === :turned ? 0.4 : 0.0
        kernel =
            variant === :turned ? _reframed(cp, problem, _turned_frame(θ, 0.0)) :
            find_kernel(GasTransportKernel, cp.def.kernels)
        @test (kernel.frames isa FaceFrames) == (variant !== :isotropic)
        for (state, u) in pairs(_axis_states(cp))
            _transport(cp, u)
            ds, c = buffers(cp.ws, cp.def, Float64)
            fill!(c.F_mass, 0)
            fill!(c.F_energy, 0)
            contribute!(c, kernel, ds, topo, cp.def.setup.material, 0.0)
            g = ds.geometry
            faces, e = 0, 0.0
            for f = 1:n_faces(topo)
                o, nb = topo.faces[f].cells
                nb == 0 && continue
                d_o = center_to_face_distance(g, topo, f, o)
                d_n = center_to_face_distance(g, topo, f, nb)
                T_f = (d_n * ds.T[o] + d_o * ds.T[nb]) / (d_o + d_n)
                slopes = component_enthalpy_slopes(kernel.laws, T_f)
                C = sum(c.F_mass[j, f] * slopes[j] for j in kernel.indices)
                w = _turned_weights(θ, 0.0, abs(g.face_normal[f][1]) > 0.5 ? 1 : 2)
                along(i) =
                    variant === :isotropic ? ds.k[i] :
                    smooth_floor(
                        sum(w .* axis_conductivities(kernel.frames, ds, i)),
                        CONDUCTIVITY_FLOOR,
                    )
                k_f = guarded_harmonic_mean(along(o), along(nb), d_o, d_n)
                r = face_peclet(kernel, ds, topo, f)
                e = max(
                    e,
                    _relative(r.peclet, (d_o + d_n) * abs(C) / k_f),
                    _relative(r.diffusion, _added(C, d_o, d_n, k_f) / k_f),
                )
                faces += 1
            end
            @test faces == 17
            @test e <= 1e-12
            worst = max(worst, e)
        end
    end
    return worst
end

@testset "face_peclet on a mesh of two dimensions is its definition, with and without frames" begin
    for model in (:lumped, :darcy, :dusty), variant in (:isotropic, :aligned, :turned)
        _peclet_definition(model, variant)
    end
end

# A porous solid holding one gas that moves by Darcy flow alone (no gas
# transfer coefficient), its permeability per material axis: 1e-12 m² along the
# second axis, 1e-15 m² along the third.
_darcy_solid() = Material(
    name = :porous,
    components = (
        SolidComponent(
            :solid;
            ρ_intrinsic = 1500.0,
            ρ = 500.0,
            c = 1500.0,
            k = 0.15,
            ε = 0.9,
            λ = 0.0,
            κ = PerAxis(1e-13, 1e-12, 1e-15),
        ),
        GaseousComponent(:gas, M = 0.029, c = 1000.0, k = 0.026),
    ),
    reactions = (),
    gas_transport = LumpedTransfer(),
)

# The weights `(p₂·n)²`, `(p₃·n)²` of the second and third material axes at a
# face of centre `x` and normal `n`, in extended precision: the rectangle's
# frame puts axis 2 along the first direction and axis 3 along the second; the
# annulus's rings about the origin put axis 2 along `x/|x|` and axis 3 along
# the rings.
_grain_weights(x, n) = (big(n[1])^2, big(n[2])^2)
function _ring_weights(x, n)
    r = big.(x) / sqrt(big(x[1])^2 + big(x[2])^2)
    return ((r[1] * n[1] + r[2] * n[2])^2, (r[1] * n[2] - r[2] * n[1])^2)
end

# On a mesh whose faces are K-orthogonal, an isothermal state at 300 K whose
# pressure squared `P2` is linear in position: each interior face's mass flux
# is the one of the interface law's own two half cells, each carrying its
# molar flux `m (P_o² − P*²)/(2RT d_o)`, `m (P*² − P_n²)/(2RT d_n)` at its mean
# pressure, balanced for `P*²` in extended precision, with the cells' pressures
# `ξ R T/(φ M)`, their centre-to-face distances and the normal mobility
# `m = Σ_a κ_a (p_a·n)²/μ` of the frame the deck defines. Relative to the flux.
function _two_point(name, mesh, orientation, tags, P2, weights)
    worst = 0.0
    @testset "$name" begin
        material = _darcy_solid()
        M, T0, φ0 = 0.029, 300.0, 1 - 500.0 / 1500.0
        problem = PyrolysisProblem(;
            mesh,
            material,
            bc_set = BoundaryConditionSet(
                thermal = NamedTuple{tags}(map(_ -> AdiabaticBC(), tags)),
                mass = NamedTuple{tags}(map(_ -> ImpermeableBC(), tags)),
            ),
            T_initial = x -> T0,
            ξ_initial = [x -> 500.0, x -> sqrt(P2(x)) * M * φ0 / (R_GAS * T0)],
            tspan = (0.0, 1.0),
            orientation,
        )
        cp = setup(problem; use_ale = false)
        _, F, _ = _transport(cp)
        ds, topo = cp.ws.derived, cp.def.setup.topology
        g = ds.geometry
        @test all(==(T0), ds.T_trial)
        μ = big(material.gas_viscosity(T0))
        RT = big(R_GAS) * big(T0)
        P(i) = big(ds.ξ[2, i]) / big(ds.φ[i]) * RT / big(M)
        faces = 0
        for f = 1:n_faces(topo)
            o, nb = topo.faces[f].cells
            nb == 0 && continue
            w = weights(g.face_center[f], g.face_normal[f])
            m = (big(1e-12) * w[1] + big(1e-15) * w[2]) / μ
            d_o = big(center_to_face_distance(g, topo, f, o))
            d_n = big(center_to_face_distance(g, topo, f, nb))
            Ps² = (m / d_o * P(o)^2 + m / d_n * P(nb)^2) / (m / d_o + m / d_n)
            flux = big(M) * m * (P(o)^2 - Ps²) / (2RT * d_o)
            worst = max(worst, Float64(abs(F[2, f] - flux) / abs(flux)))
            faces += 1
        end
        @test faces > 0
        @test worst <= 1e-10
    end
    return worst
end

@testset "the two-point flux of the gas is exact on K-orthogonal faces" begin
    _two_point(
        "a rectangle under the grain",
        box_mesh(
            collect(range(0.0, 0.02; length = 9)),
            collect(range(0.0, 0.01; length = 6)),
        ),
        grain_along(3; radial = 1),
        (:top, :bottom, :left, :right),
        x -> 1e10 * (1 + 40x[1] + 70x[2]),
        _grain_weights,
    )
    _two_point(
        "an annulus of rings about its centre",
        annulus_mesh(collect(range(0.01, 0.02; length = 6)), 24),
        rings_about((0.0, 0.0)),
        (:inner, :outer),
        x -> 1e10 * (1 + 40(x[1] + 0.02) + 70(x[2] + 0.02)),
        _ring_weights,
    )
end
