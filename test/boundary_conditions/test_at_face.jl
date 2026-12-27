"""
Boundary parameters of position and time (`AtFace`): a constant given as
`AtFace` reproduces the constant deck bit for bit; a parameter that varies
along a moving face differentiates through the face position, checked against
dense AD and a central difference that no conversion inside the local solves
can imitate; the residual and the colored Jacobian stay allocation-free; on a
quadrilateral mesh each face of a tag reads its own value; the setup checks
read a reservoir face by face.
"""

using Test
using StaticArrays
using LinearAlgebra
using Pyrolysis
using Pyrolysis.Materials: RADIATIVE_TRANSFER
using Pyrolysis.BoundaryConditions:
    FaceValue, bind_face, primal_face, face_dependent, reads_time
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Assembly: residual!, buffers
using Pyrolysis.ColoredJacobian
using Pyrolysis.Kernels: ThermalBoundaryKernel, find_kernel
using Pyrolysis.Integration: setup

include(joinpath(@__DIR__, "..", "helpers", "containment.jl"))

const _R = 8.314462618
const _P0 = 101325.0

_constant(v) = AtFace((x, t) -> v)

function _charring()
    virgin = SolidComponent(:virgin, ρ = 500.0, c = 1500.0, k = 0.15, ε = 0.9, α = 3000.0)
    char = SolidComponent(:char, ρ = 150.0, c = 1100.0, k = 0.08, ε = 0.95, α = 3000.0)
    rxn = Reaction(:pyrolysis, 1 => 2; A = 1e10, E = 1.5e5, h = -3e5)
    return Material(name = :charring, components = (virgin, char), reactions = (rxn,))
end

function _hydrate()
    return Material(
        name = :hydrate,
        components = (
            SolidComponent(
                :hydrate,
                ρ = 500.0,
                ρ_intrinsic = 2300.0,
                λ = 1e-7,
                c = 1000.0,
                k = 0.3,
                κ = 1e-14,
            ),
            SolidComponent(
                :dry,
                ρ = 425.0,
                ρ_intrinsic = 2600.0,
                λ = 1e-7,
                c = 800.0,
                k = 0.1,
                κ = 1e-13,
            ),
            GaseousComponent(:steam, M = 0.018, c = 2000.0, k = 0.025),
            GaseousComponent(:N2, M = 0.028, c = 1040.0, k = 0.026),
        ),
        reactions = (
            Reaction(
                :dehydrate,
                :hydrate => (:dry, :steam);
                A = 6.17e9,
                E = 9.08e4,
                h = 5.7e5,
                yields = (0.85, 0.15),
            ),
        ),
    )
end

_solid_line(top; n = 8, tspan = (0.0, 20.0)) = PyrolysisProblem(
    mesh = uniform_mesh(0.01, n),
    material = _charring(),
    bc_set = BoundaryConditionSet(thermal = (top = top,)),
    T_initial = z -> 400.0 + 1e4 * z,
    ξ_initial = [z -> 500.0, z -> 0.0],
    tspan = tspan,
)

function _gas_line(top, mass; n = 8, tspan = (0.0, 10.0))
    n2 = _P0 * 0.028 * (1 - 500 / 2300) / (_R * 450.0)
    return PyrolysisProblem(
        mesh = uniform_mesh(0.01, n),
        material = _hydrate(),
        bc_set = BoundaryConditionSet(thermal = (top = top,), mass = (top = mass,)),
        T_initial = z -> 420.0 + 4000.0 * z,
        ξ_initial = [z -> 500.0, z -> 0.0, z -> 0.0, z -> n2],
        tspan = tspan,
    )
end

# The thermal decks: each a constant parameter and its `AtFace` twin (the
# same value), and a varying one.
const _thermal = (
    flux = v -> HeatFluxBC(v),
    convection = v -> ConvectiveBC(h = v, T_inf = 300.0) + HeatFluxBC(2e4),
    ambient = v -> ConvectiveBC(h = 15.0, T_inf = v) + HeatFluxBC(2e4),
    emissivity = v -> RadiativeBC(ε = v, T_inf = 300.0) + HeatFluxBC(3e4),
    surroundings = v -> RadiativeBC(T_inf = v) + HeatFluxBC(3e4),
    view_factor = v -> RadiativeBC(T_inf = 900.0, F = v),
    dirichlet = v -> DirichletThermalBC(v),
    irradiance = v -> RadiativeFluxBC(v) + RadiativeBC(T_inf = 300.0),
    absorptivity = v ->
        RadiativeFluxBC(3e4; absorptivity = v) + RadiativeBC(T_inf = 300.0),
)
const _thermal_values = (
    flux = (2e4, (x, t) -> 2e4 * (1 + 30x) + 100t),
    convection = (15.0, (x, t) -> 15.0 + 500x),
    ambient = (350.0, (x, t) -> 350.0 + 2000x),
    emissivity = (0.8, (x, t) -> 0.8 - 5x),
    surroundings = (600.0, (x, t) -> 600.0 + 3000x),
    view_factor = (0.7, (x, t) -> 0.7 - 10x),
    dirichlet = (520.0, (x, t) -> 520.0 + 2000x),
    irradiance = (3e4, (x, t) -> 3e4 * (1 + 20x)),
    absorptivity = (0.8, (x, t) -> 0.8 - 5x),
)

_reservoir(; P = _P0, T = 300.0, X = (N2 = 1.0,)) =
    GasReservoir(P = P, T = T, mole_fractions = X)
_heat(T) = RadiativeFluxBC(2e4) + ConvectiveBC(h = 10.0, T_inf = T)

# The gas decks: a thermal and a mass condition from one parameter value.
const _gas = (
    pressure = v -> (_heat(300.0), AmbientGasBC(_reservoir(P = v))),
    temperature = v -> (_heat(v), AmbientGasBC(_reservoir(T = v))),
    composition = v -> (_heat(300.0), AmbientGasBC(_reservoir(X = v))),
    conductance = v -> (
        _heat(300.0),
        AmbientGasBC(_reservoir(X = (N2 = 0.9, steam = 0.1)); film = MassTransferFilm(v)),
    ),
    resistance = v -> (
        _heat(300.0),
        ConvectivePressureBC(_reservoir(); resistance = v, flow = :mass),
    ),
    gradient = v -> (
        _heat(300.0),
        NeumannPressureBC(gradient = v, T = 300.0, mole_fractions = (N2 = 1.0,)),
    ),
    neumann_composition = v -> (
        _heat(300.0),
        NeumannPressureBC(gradient = 50.0, T = 300.0, mole_fractions = v),
    ),
    flux = v -> (
        _heat(300.0),
        MassFluxBC(fluxes = (steam = v,), inflow_temperature = (steam = 300.0,)),
    ),
    inflow = v -> (
        _heat(v),
        MassFluxBC(fluxes = (steam = -1e-5,), inflow_temperature = (steam = v,)),
    ),
)
const _gas_values = (
    pressure = (1.2 * _P0, (x, t) -> _P0 * (1.2 + 20x)),
    temperature = (330.0, (x, t) -> 330.0 + 3000x),
    composition = ((N2 = 0.9, steam = 0.1), (x, t) -> (N2 = 0.9 - 5x, steam = 0.1 + 5x)),
    conductance = (0.02, (x, t) -> 0.02 + 2x),
    resistance = (1e3, (x, t) -> 1e3 * (1 + 30x)),
    gradient = (50.0, (x, t) -> 50.0 + 2e4x),
    neumann_composition = (
        (N2 = 0.9, steam = 0.1),
        (x, t) -> (N2 = 0.9 - 5x, steam = 0.1 + 5x),
    ),
    flux = (-1e-5, (x, t) -> -1e-5 * (1 + 30x)),
    inflow = (330.0, (x, t) -> 330.0 + 3000x),
)

_states(cp) =
    (("physical", copy(cp.u0)), ("trial", cp.u0 .* (1 .+ 0.03 .* sin.(1:length(cp.u0)))))

# The residual and the colored Jacobian of `cp` at `u`.
function _rows(cp, u, t = 1.0)
    du = zeros(length(u))
    residual!(du, u, cp.def, t, cp.ws)
    J = jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, t)
    return du, J
end

@testset "binding" begin
    bc = ConvectiveBC(h = AtFace((x, t) -> 10.0 + x), T_inf = 300.0) + HeatFluxBC(1e4)
    @test face_dependent(bc)
    @test !face_dependent(HeatFluxBC(1e4))
    plain = HeatFluxBC(1e4)
    @test bind_face(plain, 0.3, 1.0) === plain
    bound = bind_face(bc, 0.5, 2.0)
    @test bound.bcs[1].h === FaceValue(10.5)
    @test bound.bcs[1].T_inf === 300.0
    @test !face_dependent(bound)
    @test primal_face(plain) === plain
    @test reads_time(HeatFluxBC(AtFace((x, t) -> 1.0)))
    @test !reads_time(HeatFluxBC(1.0))
    @test reads_time(AmbientGasBC(_reservoir(P = AtFace((x, t) -> _P0))))
    # The slots that may otherwise depend on the surface temperature alone.
    @test !reads_time(RadiativeBC(ε = T -> 0.9, T_inf = 300.0))
    @test reads_time(RadiativeBC(ε = AtFace((x, t) -> 0.9), T_inf = 300.0))
    @test !reads_time(AmbientGasBC(_reservoir(); film = MassTransferFilm(T -> 0.01)))
    @test reads_time(
        AmbientGasBC(_reservoir(); film = MassTransferFilm(AtFace((x, t) -> 0.01))),
    )
    @test !reads_time(
        ConvectivePressureBC(_reservoir(); resistance = T -> 1e6, flow = :mass),
    )
    @test reads_time(
        ConvectivePressureBC(
            _reservoir();
            resistance = AtFace((x, t) -> 1e6),
            flow = :mass,
        ),
    )
    @test_throws ArgumentError GasReservoir(P = _P0, T = 300.0, mole_fractions = 1.0)
end

# A callable holding a type, as a blowing rule may.
struct _TypeHolder
    T::DataType
end
(h::_TypeHolder)(x) = h.T(x)

@testset "the walk for AtFace ends on types it meets again" begin
    @test !face_dependent(_TypeHolder(Float64))
    @test !face_dependent((HeatFluxBC(1e4), _TypeHolder(Int)))
    @test face_dependent((HeatFluxBC(AtFace((x, t) -> 1.0)), _TypeHolder(Int)))
end

@testset "a constant given as AtFace equals the constant: $kind, use_ale = $ale" for kind in
                                                                                     keys(
        _thermal,
    ),
    ale in (false, true)

    c, _ = _thermal_values[kind]
    a = setup(_solid_line(_thermal[kind](c)); use_ale = ale)
    b = setup(_solid_line(_thermal[kind](_constant(c))); use_ale = ale)
    @test typeof(a.jacobian.pattern) == typeof(b.jacobian.pattern)
    @test a.jacobian.pattern == b.jacobian.pattern
    @test a.u0 == b.u0 && a.abstol == b.abstol
    for (state, u) in _states(a)
        ra, Ja = _rows(a, u)
        rb, Jb = _rows(b, u)
        @test ra == rb
        @test Ja == Jb
    end
end

@testset "a constant given as AtFace equals the constant: gas $kind, use_ale = $ale" for kind in
                                                                                         keys(
        _gas,
    ),
    ale in (false, true)

    c, _ = _gas_values[kind]
    a = setup(_gas_line(_gas[kind](c)...); use_ale = ale)
    b = setup(_gas_line(_gas[kind](_constant(c))...); use_ale = ale)
    @test a.jacobian.pattern == b.jacobian.pattern
    @test a.u0 == b.u0 && a.abstol == b.abstol
    for (state, u) in _states(a)
        ra, Ja = _rows(a, u)
        rb, Jb = _rows(b, u)
        @test ra == rb
        @test Ja == Jb
    end
end

@testset "solves with constants given as AtFace" begin
    a = solve(_solid_line(_thermal.convection(15.0)); use_ale = true)
    b = solve(_solid_line(_thermal.convection(_constant(15.0))); use_ale = true)
    @test a.retcode === b.retcode === :Success
    @test a.t == b.t && a.T == b.T && a.m == b.m && a.z == b.z
    @test a.extras.surface_heat_flux_net == b.extras.surface_heat_flux_net
    g1 = solve(_gas_line(_gas.pressure(1.2 * _P0)...))
    g2 = solve(_gas_line(_gas.pressure(_constant(1.2 * _P0))...))
    @test g1.retcode === g2.retcode === :Success
    @test g1.T == g2.T && g1.m == g2.m
    @test g1.mass_loss_rate == g2.mass_loss_rate
end

# Along the node positions of a moving line: the colored Jacobian equals the
# dense one, and its product with a direction equals the difference quotient
# of the residual (central, extrapolated from two steps); the part of it the
# varying parameter adds, against the same deck with the parameter at its
# value at the initial face, is nonzero and matches the same quotient of that
# part to 1e-3 of it, the quotient carrying the local surface solves'
# convergence tolerance.
function _position_check(varying, frozen)
    layout = varying.def.layout
    v = zeros(length(varying.u0))
    for nd = 2:n_nodes(varying.def.setup.topology)
        v[position_index(layout, nd, 1)] = 1e-4 * nd
    end
    out = NamedTuple[]
    for (state, u) in _states(varying)
        central(cp, h) = begin
            up, dn = zeros(length(u)), zeros(length(u))
            residual!(up, u .+ h .* v, cp.def, 1.0, cp.ws)
            residual!(dn, u .- h .* v, cp.def, 1.0, cp.ws)
            (up .- dn) ./ (2h)
        end
        fd(cp) = (4 .* central(cp, 5e-4) .- central(cp, 1e-3)) ./ 3
        _, J = _rows(varying, u)
        _, J0 = _rows(frozen, u)
        Jd = dense_jacobian(varying.def, varying.ws, u, 1.0)
        dv = fd(varying)
        added_fd = dv .- fd(frozen)
        added_ad = J * v .- J0 * v
        push!(
            out,
            (;
                state,
                contained = isempty(missing_entries(Jd, varying.jacobian.pattern)),
                colored = compare_entries(Matrix(J), Jd; rtol = 1e-12).passed,
                total = maximum(abs, J * v .- dv) / maximum(abs, dv),
                added = maximum(abs, added_fd),
                added_error = maximum(abs, added_ad .- added_fd) /
                              max(maximum(abs, added_fd), 1e-300),
            ),
        )
    end
    return out
end

@testset "containment along a moving face: $kind" for kind in keys(_thermal)
    c, f = _thermal_values[kind]
    x0 = 0.01
    varying = setup(_solid_line(_thermal[kind](AtFace(f))); use_ale = true)
    frozen = setup(_solid_line(_thermal[kind](AtFace((x, t) -> f(x0, t)))); use_ale = true)
    for r in _position_check(varying, frozen)
        @testset "$(r.state)" begin
            @test r.contained
            @test r.colored
            @test r.total <= 1e-6
            @test r.added > 0
            @test r.added_error <= 1e-3
        end
    end
end

@testset "containment along a moving face: gas $kind" for kind in keys(_gas)
    c, f = _gas_values[kind]
    x0 = 0.01
    varying = setup(_gas_line(_gas[kind](AtFace(f))...); use_ale = true)
    frozen = setup(_gas_line(_gas[kind](AtFace((x, t) -> f(x0, t)))...); use_ale = true)
    for r in _position_check(varying, frozen)
        @testset "$(r.state)" begin
            @test r.contained
            @test r.colored
            @test r.total <= 1e-6
            @test r.added > 0
            @test r.added_error <= 1e-3
        end
    end
end

@testset "radiative transfer with parameters of position" begin
    for ale in (false, true)
        top =
            RadiativeFluxBC(
                AtFace((x, t) -> 4e4 * (1 + 20x));
                absorptivity = AtFace((x, t) -> 0.9 - 2x),
                distribution = Cone(0.35, 1.27),
            ) +
            RadiativeFluxBC(AtFace((x, t) -> 1e4 * (1 + 10x))) +
            RadiativeBC(T_inf = AtFace((x, t) -> 300.0 + 1e3x))
        bottom = RadiativeBC(T_inf = AtFace((x, t) -> 350.0 + 1e3x))
        p = PyrolysisProblem(
            mesh = uniform_mesh(0.01, 8),
            material = _charring(),
            bc_set = BoundaryConditionSet(thermal = (top = top, bottom = bottom)),
            T_initial = z -> 400.0 + 1e4 * z,
            ξ_initial = [z -> 500.0, z -> 0.0],
            tspan = (0.0, 10.0),
        )
        cp = setup(p; use_ale = ale, radiation_model = RADIATIVE_TRANSFER)
        for (state, u) in _states(cp)
            du, J = _rows(cp, u)
            @test all(isfinite, du)
            Jd = dense_jacobian(cp.def, cp.ws, u, 1.0)
            @test isempty(missing_entries(Jd, cp.jacobian.pattern))
            @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
        end
        sol = solve(p; use_ale = ale, radiation_model = RADIATIVE_TRANSFER)
        @test sol.retcode === :Success
    end
end

# One residual and one colored Jacobian after warm-up.
function _allocations(cp)
    u = copy(cp.u0)
    du = similar(u)
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, 1.0, cp.ws)
    jacobian!(J, cp.jacobian, u, 1.0)
    r = @allocated residual!(du, u, cp.def, 1.0, cp.ws)
    j = @allocated jacobian!(J, cp.jacobian, u, 1.0)
    return r, j
end

@testset "allocations: $name, use_ale = $ale, $energy form" for (name, problem) in (
        "solid" =>
            () -> _solid_line(
                ConvectiveBC(
                    h = AtFace((x, t) -> 15.0 + x),
                    T_inf = AtFace((x, t) -> 350.0),
                ) +
                RadiativeBC(ε = AtFace((x, t) -> 0.8), T_inf = 300.0) +
                HeatFluxBC(AtFace((x, t) -> 2e4 + x));
                n = 40,
            ),
        "gas" =>
            () -> _gas_line(
                _heat(AtFace((x, t) -> 300.0 + x)),
                ConvectivePressureBC(
                    _reservoir(
                        P = AtFace((x, t) -> _P0 * (1 + x)),
                        T = AtFace((x, t) -> 300.0 + x),
                        X = AtFace((x, t) -> (N2 = 1.0,)),
                    );
                    resistance = AtFace((x, t) -> 1e3),
                    flow = :mass,
                );
                n = 40,
            ),
    ),
    ale in (false, true),
    energy in (:temperature, :enthalpy)

    r, j = _allocations(setup(problem(); use_ale = ale, energy_state = energy))
    @test r == 0
    @test j == 0
end

# ============================================================================
# A quadrilateral mesh
# ============================================================================

function _wood()
    virgin = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        λ = 0.0,
        ρ = 500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        λ = 0.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(name = :wood, components = (virgin, char, gas), reactions = (rxn,))
end

@testset "a flux map on the faces of a tag: use_ale = $ale" for ale in (false, true)
    q(x) = 5e4 * (1 + 4 * x[1] - 30 * x[1]^2)
    inside(x) = SVector(
        x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
        x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
    )
    p = PyrolysisProblem(
        mesh = box_mesh(
            range(0.0, 0.02; length = 5),
            range(0.0, 0.01; length = 4);
            transform = inside,
        ),
        material = _wood(),
        bc_set = BoundaryConditionSet(
            thermal = (top = HeatFluxBC(AtFace((x, t) -> q(x))),),
        ),
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 1.0),
    )
    cp = setup(
        p;
        use_ale = ale,
        closure = ale ? :potential : nothing,
        slip = ale ? (:left => 1, :right => 1) : (),
    )
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, 0.0, cp.ws)
    ds, c = buffers(cp.ws, cp.def, Float64)
    topo = cp.def.setup.topology
    faces = boundary_faces(topo, :top)
    centers = [ds.geometry.face_center[f] for f in faces]
    @test length(unique(centers)) == length(faces)
    @test [c.F_energy[f] for f in faces] ≈ [-q(x) for x in centers] rtol = 1e-14
    power = sum(q(ds.geometry.face_center[f]) * ds.geometry.face_area[f] for f in faces)
    @test sum(-c.F_energy[f] * ds.geometry.face_area[f] for f in faces) ≈ power rtol = 1e-14
    r, j = _allocations(cp)
    @test r == 0
    @test j == 0
    Jd = dense_jacobian(cp.def, cp.ws, cp.u0, 0.0)
    Jd_free = without_held_columns(Jd, cp, cp.u0, 0.0)
    @test isempty(missing_entries(Jd_free, cp.jacobian.pattern))
end

@testset "setup reads a reservoir face by face" begin
    # A pressure that is negative at the face is refused at the start.
    bad = _gas_line(
        _heat(300.0),
        AmbientGasBC(_reservoir(P = AtFace((x, t) -> _P0 * (1 - 200x)))),
    )
    @test_throws r"reservoir pressure must be finite and nonnegative" validate_problem(bad)
    @test_throws ArgumentError setup(bad)
    # The composition of a reservoir that depends on the face, read per face.
    good = _gas_line(
        _heat(300.0),
        AmbientGasBC(_reservoir(X = AtFace((x, t) -> (N2 = 1 - x, steam = x)))),
    )
    @test validate_problem(good)
    @test setup(good) isa PreparedProblem
end
