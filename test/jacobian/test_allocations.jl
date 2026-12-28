using Test
using Pyrolysis
using Pyrolysis.Materials: SURFACE_ABSORPTION
using Pyrolysis.States
using Pyrolysis.Assembly
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian
using Pyrolysis.Closures: EquidistributionCorrection, EQUIDISTRIBUTION_TIME, slot_gains!
using Pyrolysis.Integration: Integration, setup, DomainCheck, least_corner_fraction
using Pyrolysis.Kernels:
    ConductionKernel,
    ConvectedFrames,
    FaceFrames,
    GasTransportKernel,
    HeldFaces,
    HoopStretch,
    ThermalBoundaryKernel,
    TwoPoint,
    find_kernel,
    transport_rows
using LinearSolve: LinearSolve
using SparseArrays: nnz
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "helpers", "lateral_law.jl"))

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
function _many_gases(; gases::Int = 3)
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
    gas = ntuple(
        j -> GaseousComponent(Symbol(:gas, j), M = 0.02 + 0.02j, c = 1500.0, k = 0.03),
        gases,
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
        components = (wood, char, gas...),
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
# second estimate's shift (set in the testset), a phase change on a fixed and a
# moving mesh, and a material of eleven components, past the tuple lengths whose
# construction from a length Base unrolls. The wood's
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
    eleven_components = (
        problem = () -> _column(_many_gases(; gases = 9); top = HeatFluxBC(50e3)),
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
# warm-up, and of a domain test where a gas lies below zero within its tolerance,
# measured inside a function.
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
    row = mass_index(cp.def.layout, 3, length(cp.def.setup.material.components))
    u[row] = -0.5 * cp.abstol[row]
    refused = check(u, nothing, 1.0)
    g = @allocated check(u, nothing, 1.0)
    return r, j, d, refused ? typemax(g) : g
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
    r, j, d, g = _allocations(cp)
    @test r == 0
    @test j <= JACOBIAN_BUDGET
    @test d == 0
    @test g == 0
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

# Allocations of one residual and one colored Jacobian at the state `u` after
# warm-up, measured inside a function that takes the prepared problem.
function _exchanging_allocations(cp, u = copy(cp.u0))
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

# The wood of the line above on a box of 3 × 4 cells, 2 cm × 1 cm, under the
# same pairs of conditions: a pair on one tag is the top's, a pair on two tags
# the top's and the right side's, every other side adiabatic and impermeable.
# A pressure gradient, an impermeable top and a prescribed species flux, each
# on the top under convection, complete the mass conditions.
_exchanging_box(thermal, mass) = PyrolysisProblem(
    mesh = box_mesh(
        collect(range(0.0, 0.02; length = 4)),
        collect(range(0.0, 0.01; length = 5)),
    ),
    material = _exchanging_wood(),
    bc_set = BoundaryConditionSet(; thermal, mass),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [
        x -> 450.0 - 1e4 * x[2],
        x -> 15.0 + 1e3 * x[2],
        x -> 0.5 + 20x[2],
        x -> 0.4,
    ],
    tspan = (0.0, 1.0),
)

const _box_mass_conditions = (
    (
        "one tag, convective alone, a pressure gradient",
        _side(),
        NeumannPressureBC(gradient = -1e4, T = 300.0, mole_fractions = (air = 1.0,)),
    ),
    ("one tag, convective alone, impermeable", _side(), ImpermeableBC()),
    (
        "one tag, convective alone, a species flux",
        _side(),
        MassFluxBC(fluxes = (gas = 1e-4, air = -1e-5), inflow_temperature = (air = 300.0,)),
    ),
)

function _exchanging_box_allocations(thermal, mass, energy)
    problem = _exchanging_box(thermal, mass)
    cp = setup(problem; use_ale = false, energy_state = energy)
    r, j = _exchanging_allocations(cp)
    @test r == 0
    @test j == 0
end

@testset "allocations of a box exchanging gas: $(energy) form" for energy in
                                                                   (:temperature, :enthalpy)
    for (name, thermal, mass) in (_exchanging_conditions..., _box_mass_conditions...)
        @testset "$name" begin
            _exchanging_box_allocations(
                (top = thermal, bottom = AdiabaticBC()),
                (top = mass, bottom = ImpermeableBC()),
                energy,
            )
        end
    end
    for (name, thermal, mass) in _exchanging_pairs
        @testset "$name" begin
            _exchanging_box_allocations(
                (top = thermal[1], right = thermal[2]),
                (top = mass[1], right = mass[2]),
                energy,
            )
        end
    end
end

# What the colored Jacobian keeps: the pattern, each pass's dual state, the one
# dual residual every pass writes, and the columns each pass reaches with their
# slots. On a box exchanging gas that is about 10 bytes a stored entry of the
# pattern beside the dual vectors, and the pattern the coloring sees is the
# pattern itself. The colored pattern, its values and their places in the
# Jacobian belong to the dense rows of a variable cross section alone. The dual
# vectors are counted once each, an array two passes hold being one array.
function _cache_arrays(cj)
    p = cj.pattern
    own = sizeof(p.colptr) + sizeof(p.rowval) + sizeof(p.nzval)
    own += sum(q -> sizeof(q.columns) + sizeof(q.slots), cj.passes)
    vectors = unique(objectid, [v for q in cj.passes for v in (q.x, q.y)])
    duals = sum(sizeof, vectors)
    return own, duals
end

function _box_cache()
    cp = setup(_exchanging_box((top = _side(),), (top = ImpermeableBC(),)); use_ale = false)
    cj = cp.jacobian
    pattern = jacobian_pattern(cp.def)
    @test isempty(dense_rows(cp.def.layout))
    @test ColoredJacobian._colored_pattern(pattern, Int[]) === pattern
    @test cj.dense === nothing
    @test !any(f -> hasfield(typeof(cj), f), (:colored, :J_colored, :scatter))
    @test length(cj.passes) >= 2
    @test all(q -> q.y === first(cj.passes).y, cj.passes)
    own, duals = _cache_arrays(cj)
    n = size(pattern, 2)
    @test own <= 11 * nnz(pattern)
    @test duals == (length(cj.passes) + 1) * n * sizeof(eltype(cj.passes[1].x))
    @test sum(q -> length(q.columns), cj.passes) == n
end

function _cross_section_cache()
    config = _configurations.ale_cross_section
    cp = setup(config.problem(); config.options...)
    cj = cp.jacobian
    dense = dense_rows(cp.def.layout)
    @test !isempty(dense)
    d = cj.dense
    @test d isa LateralRows
    @test d.colored == ColoredJacobian._colored_pattern(cj.pattern, dense)
    @test nnz(d.J_colored) == nnz(d.colored) == length(d.scatter)
    @test d.J_colored.colptr == d.colored.colptr && d.J_colored.rowval == d.colored.rowval
    @test all(
        k -> cj.pattern.rowval[d.scatter[k]] == d.colored.rowval[k],
        eachindex(d.scatter),
    )
end

@testset "what the colored Jacobian keeps: a box exchanging gas, a variable cross section" begin
    _box_cache()
    _cross_section_cache()
end

# The value `v` along the three material axes in the ratios `r`.
_along(v, r) = PerAxis(r[1] * v, r[2] * v, r[3] * v)

# A wood that chars and makes a pyrolysis gas, with air in its pores, its gas
# moving under the lumped law with its transfer coefficient alone (`:lumped`),
# the lumped law with Darcy flow (`:darcy`) or the dusty-gas law (`:dusty`).
# `conducts_per_axis` gives the wood and the char a conductivity per material
# axis, `moves_per_axis` a permeability and a transfer coefficient per axis,
# up to 1000 times larger along the first than along the second, the two
# solids' ratios differing.
function _gas_wood(model; conducts_per_axis = false, moves_per_axis = false)
    λ, κ, transport = if model === :lumped
        1e-5, 0.0, LumpedTransfer()
    elseif model === :darcy
        1e-6, 1e-13, LumpedTransfer()
    else
        0.0, 1e-13, DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = 101325.0)
    end
    kw, kc =
        conducts_per_axis ?
        (PerAxis((0.20, 2.5e-4), 0.15, 0.12), PerAxis(0.12, 0.08, 0.07)) :
        ((0.10, 1e-4), 0.08)
    λw, κw, λc, κc = if moves_per_axis
        _along(λ, (100.0, 1.0, 2.0)),
        _along(κ, (1e3, 1.0, 3.0)),
        _along(3λ, (20.0, 1.0, 1.5)),
        _along(10κ, (30.0, 1.0, 2.0))
    else
        λ, κ, 3λ, 10κ
    end
    wood = SolidComponent(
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
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(
        name = :wood,
        components = (wood, char, gas, air),
        reactions = (rxn,),
        gas_transport = transport,
    )
end

# `material` (the model's wood) on `mesh` under `orientation`, graded along
# `depth` (the last coordinate), under the thermal and mass conditions given
# by tag.
_moving_gas(
    mesh,
    model,
    thermal,
    mass;
    material = _gas_wood(model),
    orientation = nothing,
    depth = x -> x[end],
) = PyrolysisProblem(;
    mesh,
    material,
    bc_set = BoundaryConditionSet(; thermal, mass),
    T_initial = x -> 600.0 + 2e4 * depth(x),
    ξ_initial = [
        x -> 450.0 - 1e4 * depth(x),
        x -> 15.0 + 1e3 * depth(x),
        x -> 0.5 + 20depth(x),
        x -> 0.4,
    ],
    tspan = (0.0, 1.0),
    orientation,
)

# A 4 cm × 1 cm box of 6 × 4 cells, heated on top, its sides convective; all
# three open, the top to air through the analogy film, the left side to air
# under a hydraulic resistance, the right side in direct contact with a
# reservoir of gas and air; the bottom adiabatic and impermeable. `shear`
# [°] shears its columns, x ↦ x + z tan(shear). `oriented` gives the wood a
# conductivity, a permeability and a transfer coefficient per material axis,
# the grain along x and the radial axis along z; `left` is the left side's mass
# condition and `top` the top's thermal condition.
function _open_box(
    model;
    shear = 0.0,
    oriented = false,
    left = _resistance(),
    top = _heated(),
)
    a = tand(shear)
    mesh = box_mesh(
        collect(range(0.0, 0.04; length = 7)),
        collect(range(0.0, 0.01; length = 5));
        transform = x -> SVector(x[1] + a * x[2], x[2]),
    )
    return _moving_gas(
        mesh,
        model,
        (top = top, bottom = AdiabaticBC(), left = _side(), right = _side()),
        (top = _film(), bottom = ImpermeableBC(), left = left, right = _direct());
        material = _gas_wood(
            model;
            conducts_per_axis = oriented,
            moves_per_axis = oriented,
        ),
        orientation = oriented ? grain_along(1; radial = 2) : nothing,
    )
end

# A meridian section of 4 × 6 cells from the axis, 2 cm in radius and 1 cm
# high: the top heated and open to air through the film, the outer radius
# convective and in direct contact with the reservoir of gas and air, the
# bottom closed. `oriented` gives the wood a conductivity, a permeability and a
# transfer coefficient per material axis, the grain along the axis and the
# rings about it.
_open_meridian(model; oriented = false) = _moving_gas(
    box_mesh(
        collect(range(0.0, 0.02; length = 5)),
        collect(range(0.0, 0.01; length = 7));
        coordinates = Cylindrical(),
    ),
    model,
    (top = _heated(), right = _side(), bottom = AdiabaticBC()),
    (top = _film(), right = _direct(), bottom = ImpermeableBC());
    material = _gas_wood(model; conducts_per_axis = oriented, moves_per_axis = oriented),
    orientation = oriented ? rings_about((0.0, 0.0); grain = 2) : nothing,
)

# A box of 2 × 2 × 3 hexahedra, 2 cm × 2 cm × 1 cm: the top heated and open to
# air through the film, one side convective and open to air under the
# resistance, the bottom closed, the other sides adiabatic and impermeable.
_open_hexahedra(model) = _moving_gas(
    box_mesh(
        collect(range(0.0, 0.02; length = 3)),
        collect(range(0.0, 0.02; length = 3)),
        collect(range(0.0, 0.01; length = 4)),
    ),
    model,
    (top = _heated(), left = _side(), bottom = AdiabaticBC()),
    (top = _film(), left = _resistance(), bottom = ImpermeableBC()),
)

# An annulus between the radii 1 and 2 cm of 2 × 12 cells whose wood has a
# permeability and a transfer coefficient per material axis and one
# conductivity, its rings about the centre (the grain across the section):
# the outer ring heated and open to air through the film, the inner ring
# convective and in direct contact with the reservoir of gas and air; graded
# along the radius from the inner ring.
_open_annulus(model) = _moving_gas(
    annulus_mesh(collect(range(0.01, 0.02; length = 3)), 12),
    model,
    (outer = _heated(), inner = _side()),
    (outer = _film(), inner = _direct());
    material = _gas_wood(model; moves_per_axis = true),
    orientation = rings_about((0.0, 0.0)),
    depth = x -> sqrt(x[1]^2 + x[2]^2) - 0.01,
)

# A reacting state of the prepared problem `cp`: temperatures from 500 to
# 800 K, the wood part charred, the gas and air spread unevenly over the cells.
function _reacting_state(cp)
    L = cp.def.layout
    s = cp.def.setup
    V = s.reference.volume
    n = length(V)
    u = copy(cp.u0)
    for i = 1:n
        T = 500.0 + 300.0 * ((7i) % n) / n
        ξ = (
            450.0 * (0.4 + 0.5 * ((3i) % n) / n),
            20.0 + 60.0i / n,
            0.3 + 0.2 * ((5i) % n) / n,
            0.6 - 0.3i / n,
        )
        m = ntuple(j -> ξ[j] * V[i], 4)
        for j = 1:4
            u[mass_index(L, i, j)] = m[j]
        end
        u[energy_index(L, i)] = energy_state_value(energy_state(L), s, T, m, i)
    end
    return u
end

# The mesh of a deck: fixed, or moved with the solid by the column closure.
const _fixed = (; use_ale = false)
const _on_columns = (; use_ale = true, closure = :column)

const _gas_decks = (
    ("an open-sided box", _open_box, _fixed),
    ("the open-sided box sheared by 0.5°", m -> _open_box(m; shear = 0.5), _fixed),
    ("a meridian section from the axis", _open_meridian, _fixed),
    ("a box of hexahedra", _open_hexahedra, _fixed),
    ("an open-sided box on a moving mesh", _open_box, _on_columns),
    ("a meridian section from the axis on a moving mesh", _open_meridian, _on_columns),
)

function _moving_gas_allocations(build, mesh, model, energy)
    cp = setup(build(model); mesh..., energy_state = energy)
    @test is_moving(cp.def.layout) == mesh.use_ale
    for u in (copy(cp.u0), _reacting_state(cp))
        r, j = _exchanging_allocations(cp, u)
        @test r == 0
        @test j == 0
    end
end

# Gas moving on fixed meshes of two and three dimensions and on meshes of two
# dimensions that move with the solid, at the start and at a reacting state.
@testset "allocations moving gas: $(deck), $(model), $(energy) form" for (
        deck,
        build,
        mesh,
    ) in _gas_decks,
    model in (:lumped, :darcy, :dusty),
    energy in (:temperature, :enthalpy)

    _moving_gas_allocations(build, mesh, model, energy)
end

# Gas moving under the material's frames: the open-sided box whose wood
# conducts and moves its gas per material axis, under the lumped law, and under
# Darcy flow and the dusty-gas law with its left side open to air through the
# film; the same box with its columns sheared by 0.5°, heated on top and with
# its top held at 700 K; and the ring-oriented annulus whose wood moves its gas
# per axis and conducts alike along every axis, under the three models. The
# gas transport and the gas boundaries read each cell's coefficients along the
# face normal from the material along each of its three axes, indexed
# literally: on the box, whose axes hold laws of different types, an index
# known only at run time boxes the material it returns. (Under Darcy flow the
# box's left face reads the grain's permeability, 1e-10 m², at which the
# hydraulic resistance's local root stalls at the start, on a line as well.)
#
# The faces of the box and the annulus lie along the frame's axes, so their
# conduction takes the two-point form, holding the frames where the wood
# conducts per axis and no faces under a prescribed temperature; the sheared
# box's conduction holds the frames, fits each cell's gradient and, its top
# held, holds the top's faces for the fits beside them. The thermal boundary
# reads the frames in the conduction's form.
#
# On a mesh that moves with the solid the decks are the box and a meridian
# section whose grain lies along its axis: the frames are convected with the
# mesh and formed at every state, and the conduction fits each cell's gradient.
# The meridian section's frames take the hoop stretch, and its faces on the axis
# the mirror datum in the fits.
const _two_point_frames = ConductionKernel{
    <:TwoPoint{<:FaceFrames{<:Any,<:Any,<:Any,Nothing}},
    true,
    Nothing,
    Nothing,
}
const _two_point = ConductionKernel{TwoPoint{Nothing},true,Nothing,Nothing}
const _fitted_frames =
    ConductionKernel{<:FaceFrames{<:Any,<:Any,<:Any,Nothing},true,Nothing,Nothing}
const _fitted_held_frames =
    ConductionKernel{<:FaceFrames{<:Any,<:Any,<:Any,<:HeldFaces},true,Nothing,Nothing}
const _fitted_convected_frames = ConductionKernel{
    <:ConvectedFrames{<:Any,<:Any,<:Any,Nothing,Nothing},
    false,
    Nothing,
    Nothing,
}
const _fitted_convected_meridian_frames = ConductionKernel{
    <:ConvectedFrames{<:Any,<:Any,<:Any,Nothing,HoopStretch},
    false,
    Nothing,
    Vector{Bool},
}

const _framed_gas_decks = (
    (
        "the open-sided box, its wood per material axis",
        m -> _open_box(m; oriented = true),
        _fixed,
        _two_point_frames,
        (:lumped,),
    ),
    (
        "the open-sided box, its wood per material axis, its left side through the film",
        m -> _open_box(m; oriented = true, left = _film()),
        _fixed,
        _two_point_frames,
        (:darcy, :dusty),
    ),
    (
        "the open-sided box sheared by 0.5°, its wood per material axis",
        m -> _open_box(m; shear = 0.5, oriented = true),
        _fixed,
        _fitted_frames,
        (:lumped,),
    ),
    (
        "the open-sided box sheared by 0.5°, its wood per material axis, its left side through the film",
        m -> _open_box(m; shear = 0.5, oriented = true, left = _film()),
        _fixed,
        _fitted_frames,
        (:darcy, :dusty),
    ),
    (
        "the open-sided box sheared by 0.5°, its wood per material axis, its top held",
        m ->
            _open_box(m; shear = 0.5, oriented = true, top = DirichletThermalBC(700.0)),
        _fixed,
        _fitted_held_frames,
        (:lumped,),
    ),
    (
        "the open-sided box sheared by 0.5°, its wood per material axis, its top held, its left side through the film",
        m -> _open_box(
            m;
            shear = 0.5,
            oriented = true,
            left = _film(),
            top = DirichletThermalBC(700.0),
        ),
        _fixed,
        _fitted_held_frames,
        (:darcy, :dusty),
    ),
    (
        "a ring-oriented annulus, its gas transport per material axis",
        _open_annulus,
        _fixed,
        _two_point,
        (:lumped, :darcy, :dusty),
    ),
    (
        "the open-sided box on a moving mesh, its wood per material axis",
        m -> _open_box(m; oriented = true),
        _on_columns,
        _fitted_convected_frames,
        (:lumped,),
    ),
    (
        "the open-sided box on a moving mesh, its wood per material axis, its left side through the film",
        m -> _open_box(m; oriented = true, left = _film()),
        _on_columns,
        _fitted_convected_frames,
        (:darcy, :dusty),
    ),
    (
        "a meridian section from the axis on a moving mesh, its wood per material axis",
        m -> _open_meridian(m; oriented = true),
        _on_columns,
        _fitted_convected_meridian_frames,
        (:lumped, :darcy, :dusty),
    ),
)

function _framed_gas_allocations(build, mesh, model, energy, conduction)
    cp = setup(build(model); mesh..., energy_state = energy)
    @test is_moving(cp.def.layout) == mesh.use_ale
    kernels = cp.def.kernels
    @test find_kernel(GasTransportKernel, kernels).frames isa
          (mesh.use_ale ? ConvectedFrames : FaceFrames)
    k = find_kernel(ConductionKernel, kernels)
    @test k isa conduction
    @test find_kernel(ThermalBoundaryKernel, kernels).frames === k.frames
    # Per axis the wall coefficients of the gas and the air, the molecular
    # resistance, the Darcy mobility and the conductivity.
    @test transport_rows(kernels) == 3 * (2 + 3)
    for u in (copy(cp.u0), _reacting_state(cp))
        r, j = _exchanging_allocations(cp, u)
        @test r == 0
        @test j == 0
    end
end

@testset "allocations moving gas under the material's frames: $(deck), $(model), $(energy) form" for (
        deck,
        build,
        mesh,
        conduction,
        models,
    ) in _framed_gas_decks,
    model in models,
    energy in (:temperature, :enthalpy)

    _framed_gas_allocations(build, mesh, model, energy, conduction)
end

# The margins of a moving mesh of two dimensions that a solve reads at every
# accepted step: the smallest corner fraction of its cells, and the least
# thickness, that of its columns where it declares them and of its cells where
# it does not.
_validity_box() =
    box_mesh(collect(range(0.0, 0.02; length = 4)), collect(range(0.0, 0.01; length = 5)))
function _without_columns(mesh)
    topo = mesh.topology
    return cell_mesh(
        mesh.positions,
        [cell.nodes for cell in topo.cells];
        tag = (i, k, s) -> topo.faces[topo.cells[i].faces[2k-1+s]].tag,
    )
end

# Allocations of each margin after warm-up, measured inside a function that takes
# what the margin reads.
function _margin_allocations(u, layout, topo, ends)
    least_corner_fraction(u, layout, topo)
    Integration._least_thickness(u, layout, topo, ends)
    q = @allocated least_corner_fraction(u, layout, topo)
    h = @allocated Integration._least_thickness(u, layout, topo, ends)
    return q, h
end

function _validity_allocations(mesh, Ends, energy)
    problem = PyrolysisProblem(
        mesh = mesh,
        material = Material(
            name = :inert,
            components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2),),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),)),
        T_initial = x -> 500.0,
        ξ_initial = [x -> 800.0],
        tspan = (0.0, 1.0),
    )
    cp = setup(
        problem;
        use_ale = true,
        energy_state = energy,
        correction = PrescribedCorrection((x, t) -> -1e-3 * x),
    )
    topo = cp.def.setup.topology
    ends = only(Integration._column_ends(cp, topo))
    @test ends isa Ends
    q, h = _margin_allocations(copy(cp.u0), cp.def.layout, topo, ends)
    @info "bytes allocated by the validity and thickness margins, $energy form" Ends q h
    @test q == 0
    @test h == 0
end

@testset "the validity and thickness margins allocate nothing: $(name), $(energy) form" for (
        name,
        build,
        Ends,
    ) in (
        ("a box with columns", _validity_box, Integration.ColumnEnds),
        ("a mesh without columns", () -> _without_columns(_validity_box()), Nothing),
    ),
    energy in (:temperature, :enthalpy)

    _validity_allocations(build(), Ends, energy)
end

# A section of 6 × 8 cells under a lateral shrinkage law, 2 cm by 1 cm: the metrics of
# a planar one carry the depth the area gives, those of a meridian section the wedge
# angle, and the Jacobian writes the two rows that read every cell.
function _lateral_law_allocations(coordinates, energy)
    mesh = box_mesh(range(0.0, 0.02; length = 7), range(0.0, 0.01; length = 9); coordinates)
    cp = setup(lateral_section(mesh); use_ale = true, energy_state = energy)
    @test has_chi(cp.def.layout)
    r, j = _exchanging_allocations(cp)
    @test r == 0
    @test j == 0
end

@testset "no allocations under a lateral shrinkage law: $(name), $(energy) form" for (
        name,
        coordinates,
    ) in (
        ("a slab", Planar()),
        ("a meridian section", Cylindrical()),
    ),
    energy in (:temperature, :enthalpy)

    _lateral_law_allocations(coordinates, energy)
end

# The split linear solve of a moving mesh: wood that chars and releases a gas, 20 × 10
# cells heated on top.
function _charring_slab()
    wood = SolidComponent(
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
    charring = Reaction(
        :pyrolysis,
        1 => (2, 3);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return PyrolysisProblem(
        mesh = box_mesh(range(0.0, 0.02; length = 21), range(0.0, 0.01; length = 11)),
        material = Material(
            name = :wood,
            components = (wood, char, gas),
            reactions = (charring,),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = _heated(),)),
        T_initial = x -> 600.0 + 2e4 * x[2],
        ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
        tspan = (0.0, 20.0),
    )
end

# The linear solve of the matrix `J − M/(γΔt)` at the start of `cp`, for a coefficient
# γ = 0.2 and a step of 0.01 s, with the tolerances and the unknowns of the mesh bound as a
# solve binds them.
function _bound_solve(cp, solver)
    L = cp.def.layout
    W = jac_prototype(cp.jacobian)
    jacobian!(W, cp.jacobian, cp.u0, 0.0)
    for i in findall(is_differential(L))
        W[i, i] -= inv(0.2 * 0.01)
    end
    b = sin.(1:size(W, 1))
    cache = LinearSolve.init(LinearSolve.LinearProblem(W, b), solver)
    Integration.bind_tolerances!((; cache = (; linsolve = cache)), cp.abstol)
    Integration._bind!(cache.cacheval.inner, Integration._mesh_unknowns(L))
    return cache
end

# The bytes of a solve of an unchanged matrix, after two solves of it, each with a
# right-hand side of its own.
function _repeated_solve_allocations(cache)
    for k = 2:3
        cache.b = cos.(k .* (1:length(cache.b)))
        LinearSolve.solve!(cache)
    end
    cache.b = cos.(4 .* (1:length(cache.b)))
    return @allocated LinearSolve.solve!(cache)
end

@testset "the split solve allocates nothing on a solve of an unchanged W" begin
    cp = setup(_charring_slab(); use_ale = true, closure = :column)
    # The iteration serves the solves of the first solver, the factors of the whole
    # matrix those of the one that refuses every solution of an iteration; each
    # keeping a copy of the structure of its `W` and sharing it.
    for refuse in (false, true), shared in (false, true)
        cache = _bound_solve(cp, SplitUMFPACK(; refuse, shared))
        @test (cache.cacheval.prototype === cache.A) == shared
        LinearSolve.solve!(cache)
        s = cache.cacheval.inner
        products = s.products
        @test s.whole_serves == refuse
        @test _repeated_solve_allocations(cache) == 0
        @test (s.products > products) == !refuse
        @test s.wholes == refuse
        @test all(isfinite, cache.u)
    end
end
