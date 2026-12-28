"""
Type analysis of the two entry points, run in a fresh
process (`test/runtests.jl`), so no other test file's definitions enter the
analysis.

JET's `@test_call` analyses `residual!` and the colored `jacobian!` at the
concrete types `setup` builds, on a fixed mesh with and without a collimated
heater under radiative transfer, a fixed mesh of two solids whose
conductivity laws differ in type under the Bruggeman rule, a moving mesh with
radiative transfer (an open back, and a cone heater) and lumped wall and Darcy
transport, a moving mesh under the equidistribution correction, a moving mesh
with a phase change, boundary parameters of position on a moving mesh (a gas
boundary with a resistance) and under radiative transfer on a fixed one, and a
planar mesh of quadrilaterals, fixed, moving between slip walls, without and
with the deformation gradient, and moving under a lateral shrinkage law, and
fixed beside a symmetry plane, a meridian section from the axis, fixed and
moving between slip walls at its ends, without and with the deformation
gradient, a fixed annulus of planar quadrilaterals, a fixed planar mesh whose
pore gas moves under the lumped law with Darcy flow and leaves through a film,
and a material that conducts per material axis on four fixed meshes: a box of
hexahedra under a frame with no axis along a coordinate direction, a waved
planar mesh beside a symmetry plane under a frame whose grain leaves the plane,
an annulus whose rings lie about a pith off its centre, and a waved meridian
section from the axis with the grain along the axis, and on two meshes the column
closure moves, its frame convected with the solid: a planar slab with the grain
along it and one side held, and a meridian section from the axis with the grain
along the axis and its bottom held, and a gas-bearing material
under a frame on a fixed planar mesh whose conductivity, permeability and
transfer coefficient per material axis hold laws of different types along its
axes, its gas moving under the lumped law with Darcy flow and under the
dusty-gas law, and the Douglas fir section of `examples/douglas_fir_deck.jl`,
fourteen components with a phase change, its gas transfer coefficient and
permeability per material axis under the grain along the section, open at both
sides, on a fixed mesh and on one that moves with the solid; in both energy forms.
Reports are limited to the package's own modules.
"""

using Test
using StaticArrays: SVector
using Pyrolysis
using Pyrolysis.Materials: RADIATIVE_TRANSFER
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian: jac_prototype, jacobian!
using Pyrolysis.Closures: EquidistributionCorrection
using Pyrolysis.Integration: setup

include(joinpath(@__DIR__, "..", "..", "examples", "douglas_fir_deck.jl"))

function _load_jet()
    try
        @eval using JET
    catch _
        @info "JET is not available; the type analysis is skipped"
        return false
    end
    # JET loads as an inert stub on Julia versions it does not support.
    if !(@eval JET.JET_AVAILABLE)
        @info "JET does not support Julia $(VERSION); the type analysis is skipped"
        return false
    end
    return true
end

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

function _wood()
    virgin = SolidComponent(
        :wood,
        ρ = 500.0,
        c = (1500.0, 0.5),
        k = 0.15,
        ε = 0.9,
        α = 0.5,
        κ = 1e-14,
        λ = 1e-5,
        ρ_intrinsic = 1500.0,
    )
    gas = GaseousComponent(:pyrgas, M = 0.06, c = 1800.0, k = 0.03)
    rxn = Reaction(:pyrolysis, 1 => 2, A = 1e10, E = 150e3, h = -300e3)
    return Material(name = :wood, components = (virgin, gas), reactions = (rxn,))
end

# Wood holding water, with its vapour and the pyrolysis gas: the phase change
# beside the pyrolysis under an activity function, whose heat takes a nested
# derivative.
function _wet()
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
    water = LiquidComponent(:water, ρ = 1000.0, c = 4180.0, k = 0.6)
    vapour = GaseousComponent(:vapour, M = 0.018015, c = 1900.0, k = 0.025)
    gas = GaseousComponent(:pyrgas, M = 0.06, c = 1800.0, k = 0.03)
    return Material(
        name = :wet,
        components = (wood, water, vapour, gas),
        reactions = (Reaction(:pyrolysis, 1 => 4, A = 1e10, E = 150e3, h = -300e3),),
        phase_changes = (
            PhaseChange(:moisture, 2 => 3; activity = CAST_SPRUCE, sorbents = (1,)),
        ),
    )
end

# A char-forming solid whose gas does not move, for a mesh of two dimensions, its
# cross section constant or under the lateral shrinkage `law`.
function _char(; law = nothing)
    wood = SolidComponent(
        :wood,
        ρ = 500.0,
        c = (1500.0, 0.5),
        k = 0.15,
        ε = 0.9,
        λ = 0.0,
        ρ_intrinsic = 1500.0,
    )
    char = SolidComponent(
        :char,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        λ = 0.0,
        ρ_intrinsic = 1800.0,
    )
    gas = GaseousComponent(:pyrgas, M = 0.06, c = 1800.0, k = 0.03)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3),
        A = 1e10,
        E = 150e3,
        h = -300e3,
        yields = (0.25, 0.75),
    )
    return Material(
        name = :char,
        components = (wood, char, gas),
        reactions = (rxn,),
        lateral_shrinkage_law = law,
    )
end

# Two solids whose conductivity laws differ in type, one of temperature and one
# constant, mixed by the Bruggeman rule: a derivative pass hands the rule a dual
# number beside a constant.
function _two_laws()
    wood = SolidComponent(:wood, ρ = 500.0, c = 1500.0, k = (0.20, 2.5e-4), ε = 0.9)
    char = SolidComponent(:char, ρ = 150.0, c = 1100.0, k = 0.10, ε = 0.95)
    return Material(
        name = :two_laws,
        components = (wood, char),
        reactions = (),
        mixing = MaterialMixing(k = BRUGGEMAN),
    )
end

# A 2 cm × 1 cm slab of 4 × 4 quadrilaterals heated on top, of a material whose cross
# section follows the lateral shrinkage `law` where one is given.
_slab(; law = nothing) = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 5)),
    material = _char(; law),
    bc_set = BoundaryConditionSet(
        thermal = (top = RadiativeFluxBC(50e3) + RadiativeBC(T_inf = 300.0),),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0],
    tspan = (0.0, 100.0),
)

# The slab's half beside a symmetry plane at its left side.
_half_slab() = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 5)),
    material = _char(),
    bc_set = BoundaryConditionSet(
        thermal = (top = RadiativeFluxBC(50e3) + RadiativeBC(T_inf = 300.0),),
        symmetry = (:left,),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0],
    tspan = (0.0, 100.0),
)

# A solid cylinder 1 cm in radius and 1 cm high, its meridian section of 4 × 4
# quadrilaterals from the axis, heated on top; `pinned` as `box_mesh`'s.
_cylinder(; pinned = nothing) = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.01; length = 5),
        range(0.0, 0.01; length = 5);
        coordinates = Cylindrical(),
        pinned,
    ),
    material = _char(),
    bc_set = BoundaryConditionSet(
        thermal = (top = RadiativeFluxBC(50e3) + RadiativeBC(T_inf = 300.0),),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0],
    tspan = (0.0, 100.0),
)

# An annulus between the radii 4 and 10 mm of 2 × 8 planar quadrilaterals,
# heated on its outer circle.
_annulus() = PyrolysisProblem(
    mesh = annulus_mesh([0.004, 0.007, 0.01], 8),
    material = _char(),
    bc_set = BoundaryConditionSet(
        thermal = (outer = RadiativeFluxBC(50e3) + RadiativeBC(T_inf = 300.0),),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0],
    tspan = (0.0, 100.0),
)

# A wood conducting (0.20 + 2.5e-4 T, 0.15, 0.13) W/(m·K) along its three axes
# charring to a char conducting (0.10, 0.07, 0.07), the mass kept; no gas.
function _axes_wood()
    wood = SolidComponent(
        :wood,
        ρ = 500.0,
        c = 1500.0,
        k = PerAxis((0.20, 2.5e-4), 0.15, 0.13),
        ε = 0.9,
    )
    char = SolidComponent(
        :char,
        ρ = 150.0,
        c = 1100.0,
        k = PerAxis(0.10, 0.07, 0.07),
        ε = 0.95,
    )
    rxn = Reaction(:pyrolysis, 1 => 2, A = 1e10, E = 150e3, h = -300e3)
    return Material(name = :wood, components = (wood, char), reactions = (rxn,))
end

# A frame turned by 0.7 about x, then by 0.4 about z: no axis along a
# coordinate direction.
function _rotated_frame()
    θ, ϕ = 0.4, 0.7
    about_z = [cos(θ) -sin(θ) 0.0; sin(θ) cos(θ) 0.0; 0.0 0.0 1.0]
    about_x = [1.0 0.0 0.0; 0.0 cos(ϕ) -sin(ϕ); 0.0 sin(ϕ) cos(ϕ)]
    return about_z * about_x
end

# The heated side of the oriented meshes: a flux, re-radiation and convection.
_oriented_heating() =
    RadiativeFluxBC(50e3) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)

# A 2 cm × 2 cm × 1 cm box of 2 × 2 × 3 hexahedra of that wood under the
# rotated frame: heated on top, the bottom held, one side convective.
_oriented_box() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 3),
        range(0.0, 0.02; length = 3),
        range(0.0, 0.01; length = 4),
    ),
    material = _axes_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _oriented_heating(),
            bottom = DirichletThermalBC(600.0),
            left = ConvectiveBC(h = 15.0, T_inf = 300.0),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[3] + 3e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 100.0),
    orientation = _rotated_frame(),
)

# The nodes of a 2 cm × 1 cm rectangle displaced inside it; the sides stay
# straight, x = 0 a line of nodes.
_waved(x) = SVector(
    x[1] + 0.0015sin(π * x[1] / 0.02) * sin(2π * x[2] / 0.01),
    x[2] + 0.0006sin(π * x[2] / 0.01) * sin(2π * x[1] / 0.02),
)

# A uniform frame whose grain leaves the plane of a planar section, in
# (x, z, depth): a quarter turn about the depth puts the grain on z and the
# second axis on −x, a turn of 35° about x then tilts the grain and the third
# axis into the depth. The normal of a symmetry face at x = 0 is the second
# axis, so its mirror datum holds; the in-plane block is diagonal and the
# conductivity along z mixes the grain's with the third axis's.
function _out_of_plane_frame()
    φ = 35π / 180
    return [0.0 -1.0 0.0; cos(φ) 0.0 -sin(φ); sin(φ) 0.0 cos(φ)]
end

# The waved half slab of 5 × 4 quadrilaterals beside a symmetry plane at
# x = 0 under the frame out of the plane: heated on top, the right side
# convective, the bottom held.
_oriented_planar() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 6),
        range(0.0, 0.01; length = 5);
        transform = _waved,
    ),
    material = _axes_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _oriented_heating(),
            right = ConvectiveBC(h = 15.0, T_inf = 300.0),
            bottom = DirichletThermalBC(600.0),
        ),
        symmetry = (:left,),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 100.0),
    orientation = _out_of_plane_frame(),
)

# An annulus between the radii 1 and 2 cm of 4 × 24 planar quadrilaterals,
# its rings about a pith inside the hole off the centre: the outer circle
# heated, the inner held at a temperature that varies around it (a function
# of position, which the held faces differentiate along themselves).
_oriented_annulus() = PyrolysisProblem(
    mesh = annulus_mesh(range(0.01, 0.02; length = 5), 24),
    material = _axes_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            outer = _oriented_heating(),
            inner = DirichletThermalBC(AtFace((x, t) -> 650.0 + 2e3 * (x[1] - x[2]))),
        ),
    ),
    T_initial = x -> 600.0 + 5e3 * (x[1] + x[2]),
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 100.0),
    orientation = rings_about((0.003, -0.002)),
)

# A cylinder 2 cm in radius and 1 cm high, its waved meridian section of 4 × 8
# quadrilaterals from the axis, the grain along the axis: heated on top, the
# outer radius convective, the bottom held.
_oriented_meridian() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 9);
        transform = _waved,
        coordinates = Cylindrical(),
    ),
    material = _axes_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _oriented_heating(),
            right = ConvectiveBC(h = 15.0, T_inf = 300.0),
            bottom = DirichletThermalBC(600.0),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 100.0),
    orientation = grain_along(2; radial = 1),
)

# A 2 cm × 1 cm slab of 4 × 4 quadrilaterals of that wood, the grain along x:
# heated on top and on the right, the left side held at a temperature that varies
# along it.
_oriented_slab() = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 5)),
    material = _axes_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _oriented_heating(),
            right = _oriented_heating(),
            left = DirichletThermalBC(AtFace((x, t) -> 600.0 + 2e4 * x[2])),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 3e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 100.0),
    orientation = grain_along(1; radial = 2),
)

# A cylinder 2 cm in radius and 1 cm high, its meridian section of 4 × 4
# quadrilaterals from the axis, the grain along the axis: heated on top and on
# its side, the bottom held at a temperature that varies along the radius.
_oriented_cylinder() = PyrolysisProblem(
    mesh = box_mesh(
        range(0.0, 0.02; length = 5),
        range(0.0, 0.01; length = 5);
        coordinates = Cylindrical(),
    ),
    material = _axes_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (
            top = _oriented_heating(),
            right = _oriented_heating(),
            bottom = DirichletThermalBC(AtFace((x, t) -> 600.0 + 3e3 * x[1])),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 3e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0],
    tspan = (0.0, 100.0),
    orientation = grain_along(2; radial = 1),
)

# A wood that chars and makes a pyrolysis gas, with air in its pores, its gas
# moving under the lumped law with Darcy flow.
function _gas_wood()
    wood = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = (0.15, 1e-4),
        ε = 0.9,
        λ = 1e-6,
        κ = 1e-13,
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        λ = 3e-6,
        κ = 1e-12,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3),
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.25, 0.75),
    )
    return Material(name = :wood, components = (wood, char, gas, air), reactions = (rxn,))
end

# A 2 cm × 1 cm box of 4 × 3 quadrilaterals of that wood, heated on top and
# open there to air through the analogy film, its other sides adiabatic and
# impermeable.
_gas_box() = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 4)),
    material = _gas_wood(),
    bc_set = BoundaryConditionSet(
        thermal = (top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),),
        mass = (
            top = AmbientGasBC(
                GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,)),
            ),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 3e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5, x -> 0.4],
    tspan = (0.0, 100.0),
)

# `_gas_wood`'s wood and char with a conductivity, a permeability and a
# transfer coefficient per material axis, each a number, a linear law of
# temperature or a function of it on different axes and in the two solids, the
# gas moving under `transport` (the dusty-gas law's capillary diameter
# regularized, as a permeability that varies with temperature needs).
function _oriented_gas_wood(transport)
    λ = 1e-6
    wood = SolidComponent(
        :wood,
        ρ_intrinsic = 1500.0,
        ρ = 500.0,
        c = 1500.0,
        k = PerAxis((0.20, 2.5e-4), T -> 0.15 + 1e-4T, 0.12),
        ε = 0.9,
        λ = PerAxis(T -> 100λ * (1 + T / 1000), λ, (2λ, 1e-3λ)),
        κ = PerAxis(1e-11, (1e-13, 1e-17), T -> 3e-13 * (1 + T / 1000)),
    )
    char = SolidComponent(
        :char,
        ρ_intrinsic = 1800.0,
        ρ = 150.0,
        c = 1100.0,
        k = PerAxis(0.12, (0.08, 1e-5), T -> 0.07),
        ε = 0.95,
        λ = PerAxis(60λ, (3λ, 1e-3λ), T -> 4λ * (1 + T / 1000)),
        κ = PerAxis((1e-10, 1e-14), T -> 1e-12 * (1 + T / 2000), 3e-12),
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    air = GaseousComponent(:air, M = 0.029, c = 1000.0, k = 0.026)
    rxn = Reaction(
        :pyrolysis,
        1 => (2, 3),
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

# `_gas_box` holding that wood, the grain along x and the radial axis along z.
_oriented_gas_box(transport) = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 4)),
    material = _oriented_gas_wood(transport),
    bc_set = BoundaryConditionSet(
        thermal = (top = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0),),
        mass = (
            top = AmbientGasBC(
                GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,)),
            ),
        ),
    ),
    T_initial = x -> 600.0 + 2e4 * x[2] + 3e3 * x[1],
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5, x -> 0.4],
    tspan = (0.0, 100.0),
    orientation = grain_along(1; radial = 2),
)

_column(mat; top, stretch = nothing) = PyrolysisProblem(
    mesh = stretch === nothing ? uniform_mesh(0.01, 8) : stretched_mesh(0.01, 8, stretch),
    material = mat,
    bc_set = BoundaryConditionSet(thermal = (top = top, bottom = AdiabaticBC())),
    tspan = (0.0, 100.0),
)

const _configurations = (
    fixed = (problem = () -> _column(_pmma(); top = HeatFluxBC(50e3)), options = (;)),
    bruggeman_two_laws = (
        problem = () -> PyrolysisProblem(
            mesh = uniform_mesh(0.01, 8),
            material = _two_laws(),
            bc_set = BoundaryConditionSet(
                thermal = (top = HeatFluxBC(50e3), bottom = AdiabaticBC()),
            ),
            T_initial = z -> 600.0,
            ξ_initial = [z -> 450.0, z -> 15.0],
            tspan = (0.0, 100.0),
        ),
        options = (;),
    ),
    moving_radiative_transfer_darcy = (
        problem = () -> PyrolysisProblem(
            mesh = uniform_mesh(0.01, 8),
            material = _wood(),
            bc_set = BoundaryConditionSet(
                thermal = (
                    top = RadiativeFluxBC(50e3) + RadiativeBC(T_inf = 300.0),
                    bottom = RadiativeBC(T_inf = 300.0),
                ),
            ),
            tspan = (0.0, 100.0),
        ),
        options = (use_ale = true, radiation_model = RADIATIVE_TRANSFER),
    ),
    moving_radiative_transfer_cone = (
        problem = () -> PyrolysisProblem(
            mesh = uniform_mesh(0.01, 8),
            material = _wood(),
            bc_set = BoundaryConditionSet(
                thermal = (
                    top = RadiativeFluxBC(4e4; distribution = Cone(0.35, 1.27)) +
                          RadiativeFluxBC(
                              t -> 1e4 * (1 + 0.1t);
                              absorptivity = 0.9,
                              distribution = Collimated(),
                          ) +
                          RadiativeBC(T_inf = 300.0),
                    bottom = AdiabaticBC(),
                ),
            ),
            tspan = (0.0, 100.0),
        ),
        options = (use_ale = true, radiation_model = RADIATIVE_TRANSFER),
    ),
    fixed_radiative_transfer_collimated = (
        problem = () -> _column(
            _pmma();
            top = RadiativeFluxBC(5e4; distribution = Collimated()) +
                  RadiativeBC(T_inf = 300.0),
        ),
        options = (radiation_model = RADIATIVE_TRANSFER,),
    ),
    equidistribution = (
        problem = () -> _column(_pmma(); top = HeatFluxBC(50e3), stretch = 1.01),
        options = (
            use_ale = true,
            correction = EquidistributionCorrection(activation = (0.99, 0.5)),
        ),
    ),
    moving_at_face = (
        problem = () -> PyrolysisProblem(
            mesh = uniform_mesh(0.01, 8),
            material = _wood(),
            bc_set = BoundaryConditionSet(
                thermal = (
                    top = HeatFluxBC(AtFace((x, t) -> 5e4 * (1 + x))) +
                          ConvectiveBC(h = AtFace((x, t) -> 10.0 + x), T_inf = 300.0) +
                          RadiativeBC(T_inf = 300.0),
                ),
                mass = (
                    top = ConvectivePressureBC(
                        GasReservoir(
                            P = AtFace((x, t) -> 101325.0 * (1 + x)),
                            T = 300.0,
                            mole_fractions = (pyrgas = 1.0,),
                        );
                        resistance = AtFace((x, t) -> 1e3),
                        flow = :mass,
                    ),
                ),
            ),
            tspan = (0.0, 100.0),
        ),
        options = (use_ale = true,),
    ),
    fixed_radiative_transfer_at_face = (
        problem = () -> _column(
            _pmma();
            top = RadiativeFluxBC(
                AtFace((x, t) -> 5e4 * (1 + x));
                distribution = Cone(0.35, 1.27),
            ) + RadiativeBC(T_inf = AtFace((x, t) -> 300.0 + x)),
        ),
        options = (radiation_model = RADIATIVE_TRANSFER,),
    ),
    moving_phase_change = (
        problem = () -> PyrolysisProblem(
            mesh = uniform_mesh(0.01, 8),
            material = _wet(),
            bc_set = BoundaryConditionSet(
                thermal = (top = HeatFluxBC(50e3), bottom = AdiabaticBC()),
            ),
            T_initial = z -> 300.0,
            ξ_initial = [z -> 450.0, z -> 45.0, z -> 0.01, z -> 0.0],
            tspan = (0.0, 100.0),
        ),
        options = (use_ale = true,),
    ),
    planar_fixed = (problem = _slab, options = (;)),
    planar_moving = (
        problem = _slab,
        options = (use_ale = true, closure = :potential, slip = (:left => 1, :right => 1)),
    ),
    planar_moving_deformation = (
        problem = _slab,
        options = (
            use_ale = true,
            closure = :potential,
            slip = (:left => 1, :right => 1),
            deformation = true,
        ),
    ),
    planar_lateral = (
        problem = () -> _slab(law = χ -> 1.0 - 0.3 * χ),
        options = (use_ale = true,),
    ),
    planar_symmetry = (problem = _half_slab, options = (;)),
    axisymmetric_fixed = (problem = _cylinder, options = (;)),
    axisymmetric_moving = (
        problem = () -> _cylinder(pinned = ()),
        options = (use_ale = true, closure = :potential, slip = (:bottom => 2, :top => 2)),
    ),
    axisymmetric_moving_deformation = (
        problem = () -> _cylinder(pinned = ()),
        options = (
            use_ale = true,
            closure = :potential,
            slip = (:bottom => 2, :top => 2),
            deformation = true,
        ),
    ),
    annulus_fixed = (problem = _annulus, options = (;)),
    planar_gas = (problem = _gas_box, options = (;)),
    oriented_box = (problem = _oriented_box, options = (;)),
    oriented_planar = (problem = _oriented_planar, options = (;)),
    oriented_annulus = (problem = _oriented_annulus, options = (;)),
    oriented_meridian = (problem = _oriented_meridian, options = (;)),
    oriented_planar_moving = (
        problem = _oriented_slab,
        options = (use_ale = true, closure = :column),
    ),
    oriented_meridian_moving = (
        problem = _oriented_cylinder,
        options = (use_ale = true, closure = :column),
    ),
    oriented_gas = (problem = () -> _oriented_gas_box(LumpedTransfer()), options = (;)),
    oriented_dusty_gas = (
        problem = () -> _oriented_gas_box(
            DustyGas(
                tortuosity = 2.0,
                D_ref = 2e-5,
                T_ref = 300.0,
                P_ref = 101325.0,
                capillary_regularization = 1e-18,
            ),
        ),
        options = (;),
    ),
    douglas_fir_section = (
        problem = () -> douglas_fir_section(4, 2; grain = true, t_end = 1.0),
        options = (use_ale = false, radiation_model = SURFACE_ABSORPTION),
    ),
    douglas_fir_section_moving = (
        problem = () ->
            douglas_fir_section(4, 2; grain = true, fixed = false, t_end = 1.0),
        options = (
            use_ale = true,
            radiation_model = SURFACE_ABSORPTION,
            pressure_tolerance = 10.0,
        ),
    ),
)

if _load_jet()
    include("type_analysis.jl")
else
    @testset "type analysis (skipped)" begin
        @test true
    end
end
