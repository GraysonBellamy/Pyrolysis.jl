using Test
using Pyrolysis
using Pyrolysis.Materials: SURFACE_ABSORPTION
using Pyrolysis.States
using Pyrolysis.Assembly
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian
using Pyrolysis.Closures: EquidistributionCorrection, EQUIDISTRIBUTION_TIME, slot_gains!
using Pyrolysis.Integration: setup, DomainCheck

# The colored Jacobian evaluates the residual at one dual-number type in
# buffers built once for it, and allocates nothing per call: the budget is the
# measurement. A per-cell allocation (a boxed element of a heterogeneous
# tuple, an untyped buffer) costs tens to hundreds of KiB at these sizes.
const JACOBIAN_BUDGET = 0
const N_CELLS = 100

function _pmma()
    virgin = SolidComponent(
        :virgin,
        φ = 0.05,
        λ = 1e-5,
        ρ = 1190.0,
        c = 1420.0,
        k = 0.21,
        ε = 0.86,
    )
    gas = GaseousComponent(:MMA, M = 0.100, c = 1500.0, k = 0.02)
    rxn = Reaction(:decomp, 1 => 2, A = 8.5e12, E = 188e3, h = -870e3)
    return Material(name = :PMMA, components = (virgin, gas), reactions = (rxn,))
end

function _wood(; α = 1000.0, κ = 1e-14, law = nothing)
    virgin = SolidComponent(
        :wood,
        ρ = 500.0,
        c = (1500.0, 0.5),
        k = 0.15,
        ε = 0.9,
        α = α,
        κ = κ,
        λ = 1e-5,
        ρ_intrinsic = 1500.0,
    )
    gas = GaseousComponent(:pyrgas, M = 0.06, c = 1800.0, k = 0.03)
    rxn = Reaction(:pyrolysis, 1 => 2, A = 1e10, E = 150e3, h = -300e3)
    return Material(
        name = :wood,
        components = (virgin, gas),
        reactions = (rxn,),
        lateral_shrinkage_law = law,
    )
end

# Several gases and a weighted transport mixing: the components differ in type,
# and the gas path of the kernels and of the domain test must not index them at
# run time.
function _many_gases()
    wood = SolidComponent(
        :wood,
        ρ = 500.0,
        c = (1500.0, 0.5),
        k = 0.15,
        ε = 0.9,
        κ = 1e-14,
        λ = 1e-5,
        ρ_intrinsic = 1500.0,
    )
    char = SolidComponent(
        :char,
        ρ = 150.0,
        c = 1100.0,
        k = T -> 0.08 + 1e-4T,
        ε = 0.95,
        κ = 1e-13,
        λ = 1e-4,
        ρ_intrinsic = 1800.0,
    )
    gases = ntuple(
        j -> GaseousComponent(Symbol(:gas, j), M = 0.02 + 0.02j, c = 1500.0, k = 0.03),
        3,
    )
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3, 4, 5);
        A = 1e10,
        E = 150e3,
        h = 300e3,
        yields = (0.25, 0.25, 0.25, 0.25),
    )
    return Material(
        name = :many_gases,
        components = (wood, char, gases...),
        reactions = (rxn,),
        mixing = MaterialMixing(;
            k = MixingSpec(WEIGHTED, 0.5),
            λ = MixingSpec(WEIGHTED, 0.5),
            κ = MixingSpec(WEIGHTED, 0.5),
        ),
    )
end

# Wood holding water, with its vapour and the pyrolysis gas: the phase change
# beside the pyrolysis, under the CAST spruce isotherm or an activity function,
# whose heat takes a nested derivative.
function _wet(activity)
    wood = SolidComponent(
        :wood,
        ρ = 500.0,
        ρ_intrinsic = 1500.0,
        c = (1500.0, 0.5),
        k = 0.15,
        ε = 0.9,
        κ = 1e-14,
        λ = 1e-5,
    )
    water = LiquidComponent(:water, ρ = 1000.0, c = 4180.0, k = 0.6)
    vapour = GaseousComponent(:vapour, M = 0.018015, c = 1900.0, k = 0.025)
    gas = GaseousComponent(:pyrgas, M = 0.06, c = 1800.0, k = 0.03)
    return Material(
        name = :wet,
        components = (wood, water, vapour, gas),
        reactions = (Reaction(:pyrolysis, 1 => 4, A = 1e10, E = 150e3, h = -300e3),),
        phase_changes = (PhaseChange(:moisture, 2 => 3; activity, sorbents = (1,)),),
    )
end

_wet_column(activity) = PyrolysisProblem(
    mesh = uniform_mesh(0.01, N_CELLS),
    material = _wet(activity),
    bc_set = BoundaryConditionSet(
        thermal = (top = HeatFluxBC(50e3), bottom = AdiabaticBC()),
    ),
    T_initial = z -> 300.0 + 1e4 * z,
    ξ_initial = [z -> 450.0, z -> 45.0, z -> 0.01, z -> 0.0],
    tspan = (0.0, 100.0),
)

_column(mat; top, stretch = nothing) = PyrolysisProblem(
    mesh = stretch === nothing ? uniform_mesh(0.01, N_CELLS) :
           stretched_mesh(0.01, N_CELLS, stretch),
    material = mat,
    bc_set = BoundaryConditionSet(thermal = (top = top, bottom = AdiabaticBC())),
    tspan = (0.0, 100.0),
)

# The configurations of `test/perf/perf_helpers.jl`, a variable cross section,
# inventory fluxes relative to a prescribed mesh velocity, the
# equidistribution correction active at every node of a stretched mesh, with a
# second estimate's shift (set in the testset), and a phase change on a fixed
# and a moving mesh. The wood's
# heat capacity depends on the temperature, so the per-component tuples mix
# constants and functions of it under automatic differentiation.
const _incident = RadiativeFluxBC(50e3)
const _configurations = (
    baseline_eulerian = (
        problem = () -> _column(_pmma(); top = HeatFluxBC(50e3)),
        options = (;),
    ),
    eulerian_surface_absorption = (
        problem = () -> _column(_pmma(); top = _incident),
        options = (radiation_model = SURFACE_ABSORPTION,),
    ),
    baseline_eulerian_darcy = (
        problem = () -> _column(_wood(); top = HeatFluxBC(50e3)),
        options = (;),
    ),
    ale_surface_absorption = (
        problem = () -> _column(_pmma(); top = HeatFluxBC(50e3)),
        options = (use_ale = true,),
    ),
    ale_cross_section = (
        problem = () -> _column(_wood(law = χ -> 1 - 0.2χ); top = HeatFluxBC(50e3)),
        options = (use_ale = true,),
    ),
    relative_fluxes = (
        problem = () -> _column(
            Material(name = :inert, components = _pmma().components, reactions = ());
            top = HeatFluxBC(5e3),
        ),
        options = (use_ale = true, correction = PrescribedCorrection((x, t) -> -1e-3 * x)),
    ),
    many_gases = (
        problem = () -> _column(_many_gases(); top = HeatFluxBC(50e3)),
        options = (use_ale = true,),
    ),
    equidistribution = (
        problem = () -> _column(_pmma(); top = HeatFluxBC(50e3), stretch = 1.01),
        options = (
            use_ale = true,
            correction = EquidistributionCorrection(
                τ = EQUIDISTRIBUTION_TIME,
                activation = (2.0, 0.5),
            ),
        ),
    ),
    phase_change = (problem = () -> _wet_column(CAST_SPRUCE), options = (;)),
    phase_change_moving = (
        problem = () -> _wet_column(
            ActivityFunction((X, T) -> 4X * exp(300 * (1 / 298.15 - 1 / T))),
        ),
        options = (use_ale = true,),
    ),
)

# Allocations of one residual, one colored Jacobian and one domain test after
# warm-up, measured inside a function.
function _allocations(cp)
    u = copy(cp.u0)
    du = similar(u)
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, 1.0, cp.ws)
    jacobian!(J, cp.jacobian, u, 1.0)
    jacobian!(J, cp.jacobian, u, 1.0)
    check = DomainCheck(cp)
    check(u, nothing, 1.0)
    r = @allocated residual!(du, u, cp.def, 1.0, cp.ws)
    j = @allocated jacobian!(J, cp.jacobian, u, 1.0)
    d = @allocated check(u, nothing, 1.0)
    return r, j, d
end

@testset "allocations: $(name), $(energy) form" for name in keys(_configurations),
    energy in (:temperature, :enthalpy)

    config = _configurations[name]
    cp = setup(config.problem(); energy_state = energy, config.options...)
    if name === :equidistribution
        corr = cp.def.closure.correction
        corr.initial_shift .= 0.5 .* corr.initial_gain
        slot_gains!(corr)
    end
    r, j, d = _allocations(cp)
    @test r == 0
    @test j <= JACOBIAN_BUDGET
    @test d == 0
    # The measured state moves the mesh relative to the solid at every
    # interior node.
    name === :equidistribution && @test count(!iszero, cp.ws.derived.c) == N_CELLS - 1
end

@testset "one residual method" begin
    # Every physics option is a type parameter of the definition, not a
    # method of the residual.
    @test length(methods(residual!)) == 1
end

# A wood that exchanges gas through its faces (a pyrolysis gas and air under
# the lumped law), on a graded line of eight cells, under every thermal
# condition alone and combined beside each way gas crosses a face: through the
# analogy film, in direct contact with a reservoir, under a hydraulic
# resistance; the Jacobian of each allocates nothing.
function _exchanging_wood()
    wood = SolidComponent(
        :wood;
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = (0.10, 1e-4),
        ε = 0.9,
        λ = 1e-5,
    )
    char = SolidComponent(
        :char;
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        λ = 3e-5,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(name = :wood, components = (wood, char, gas, air), reactions = (rxn,))
end

_reservoir_air() = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))
_film() = AmbientGasBC(_reservoir_air())
_direct() = AmbientGasBC(
    GasReservoir(P = 1.1e5, T = 300.0, mole_fractions = (gas = 0.3, air = 0.7));
    film = nothing,
)
_resistance() = ConvectivePressureBC(_reservoir_air(); resistance = 5e7, flow = :mass)
_heated() =
    RadiativeFluxBC(5e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)
_side() = ConvectiveBC(h = 10.0, T_inf = 300.0)
_radiative() = RadiativeBC(T_inf = 300.0)

const _exchanging_conditions = (
    ("one tag, convective, radiative and a flux, film", _heated(), _film()),
    ("one tag, convective alone, film", _side(), _film()),
    ("one tag, convective alone, direct", _side(), _direct()),
    ("one tag, radiative alone, direct", _radiative(), _direct()),
    ("one tag, convective and radiative, film", _side() + _radiative(), _film()),
    ("one tag, adiabatic, direct", AdiabaticBC(), _direct()),
    ("one tag, a flux alone, direct", HeatFluxBC(1e4), _direct()),
    ("one tag, held, direct", DirichletThermalBC(700.0), _direct()),
    ("one tag, convective alone, resistance", _side(), _resistance()),
    (
        "one tag, convective with Couette blowing, film",
        ConvectiveBC(h = 10.0, T_inf = 300.0, blowing = CouetteFilm()),
        _film(),
    ),
    (
        "one tag, convective with a coefficient of time, film",
        ConvectiveBC(h = t -> 10.0, T_inf = 300.0),
        _film(),
    ),
    ("one tag, held, film", DirichletThermalBC(700.0), _film()),
)
const _exchanging_pairs = (
    (
        "two tags, convective each, film and direct",
        (_side(), _side()),
        (_film(), _direct()),
    ),
    (
        "two tags, combined each, film",
        (_heated(), _side() + _radiative()),
        (_film(), _film()),
    ),
    ("two tags, three conditions each, film", (_heated(), _heated()), (_film(), _film())),
)

_exchanging_line(thermal, mass) = PyrolysisProblem(
    mesh = stretched_mesh(0.01, 8, 1.1),
    material = _exchanging_wood(),
    bc_set = BoundaryConditionSet(; thermal, mass),
    T_initial = z -> 600.0 + 2e4 * z,
    ξ_initial = [z -> 450.0 - 1e4 * z, z -> 15.0 + 1e3 * z, z -> 0.5 + 20z, z -> 0.4],
    tspan = (0.0, 1.0),
)

# Allocations of one residual and one colored Jacobian after warm-up, measured
# inside a function that takes the prepared problem.
function _exchanging_allocations(cp)
    u = copy(cp.u0)
    du = similar(u)
    J = jac_prototype(cp.jacobian)
    residual!(du, u, cp.def, 0.0, cp.ws)
    jacobian!(J, cp.jacobian, u, 0.0)
    jacobian!(J, cp.jacobian, u, 0.0)
    r = @allocated residual!(du, u, cp.def, 0.0, cp.ws)
    j = @allocated jacobian!(J, cp.jacobian, u, 0.0)
    return r, j
end

@testset "allocations of a line exchanging gas: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    for (name, thermal, mass) in _exchanging_conditions
        @testset "$name" begin
            problem = _exchanging_line(
                (top = thermal, bottom = AdiabaticBC()),
                (top = mass, bottom = ImpermeableBC()),
            )
            cp = setup(problem; use_ale = false, energy_state = energy)
            r, j = _exchanging_allocations(cp)
            @test r == 0
            @test j == 0
        end
    end
    for (name, thermal, mass) in _exchanging_pairs
        @testset "$name" begin
            problem = _exchanging_line(
                (top = thermal[1], bottom = thermal[2]),
                (top = mass[1], bottom = mass[2]),
            )
            cp = setup(problem; use_ale = false, energy_state = energy)
            r, j = _exchanging_allocations(cp)
            @test r == 0
            @test j == 0
        end
    end
end
