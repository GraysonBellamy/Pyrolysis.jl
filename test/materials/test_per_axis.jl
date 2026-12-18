"""
Component properties with one value per material axis: entries are validated
axis by axis and only `k`, `κ` and `λ` take them; a line declares the axis it
runs along and solves with the material along that axis, bit for bit as the
scalar material of that axis, one per-axis material serving lines along
different axes; a material without per-axis properties is its own; a material
holding one is refused where no axis is declared, on a mesh of two dimensions
where the problem gives no orientation, and when evaluated as it is; under an
orientation on a mesh of two dimensions a material whose conductivity,
permeability and transfer coefficient differ between its axes sets up with its
conduction and gas transport reading the material's frames, the conduction in
its two-point form where the faces lie along the frame's axes.
"""

using Test
using StaticArrays: SVector
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.Materials: per_axis, participates_in_transport, identically_zero
using Pyrolysis.Problem: resolve_axis
using Pyrolysis.Integration: setup
using Pyrolysis.Kernels:
    ConductionKernel, FaceFrames, GasTransportKernel, TwoPoint, find_kernel

_message(f) =
    try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

# The conductivity laws of a wood along and across its grain, and their
# permeabilities and transfer coefficients.
const _K_ALONG = CallableProperty(T -> 0.30 + 2e-4 * (T - 300))
const _K_ACROSS = CallableProperty(T -> 0.12 + 1e-4 * (T - 300))
const _KAPPA = (1e-13, 1e-16, 2e-16)
const _LAMBDA = (1.5e-5, 1.5e-6, 1.2e-6)

function _wood(k, κ, λ; gas_transport = LumpedTransfer())
    wood = SolidComponent(
        :wood,
        ρ = 450.0,
        ρ_intrinsic = 1500.0,
        c = 1500.0,
        k = k,
        κ = κ,
        λ = λ,
    )
    char = SolidComponent(
        :char,
        ρ = 120.0,
        ρ_intrinsic = 1800.0,
        c = 1100.0,
        k = 0.08,
        κ = 1e-12,
        λ = 1e-5,
    )
    gas = GaseousComponent(:gas, M = 0.03, c = 1100.0, k = 0.03)
    return Material(
        name = :wood,
        components = (wood, char, gas),
        reactions = (
            Reaction(
                :pyrolysis,
                :wood => (:char, :gas);
                A = 5e9,
                E = 1.4e5,
                h = 3e5,
                yields = (0.25, 0.75),
            ),
        ),
        gas_transport = gas_transport,
    )
end

_per_axis_wood() =
    _wood(PerAxis(_K_ALONG, _K_ACROSS, _K_ACROSS), PerAxis(_KAPPA...), PerAxis(_LAMBDA...))
_scalar_wood(axis) = _wood(axis == 1 ? _K_ALONG : _K_ACROSS, _KAPPA[axis], _LAMBDA[axis])

const _P0 = 101325.0
_ξgas() = _P0 * 0.03 / (8.314462618 * 300.0) * (1 - 450 / 1500)

function _deck(material, mesh; orientation = nothing)
    return PyrolysisProblem(;
        mesh = mesh,
        material = material,
        orientation,
        bc_set = BoundaryConditionSet(
            thermal = (top = RadiativeFluxBC(4e4) + ConvectiveBC(h = 10.0, T_inf = 300.0),),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = _P0, T = 300.0, mole_fractions = (gas = 1.0,)),
                ),
            ),
        ),
        ξ_initial = [z -> 450.0, z -> 0.0, z -> _ξgas()],
        tspan = (0.0, 60.0),
        output_times = collect(0.0:10.0:60.0),
    )
end

@testset "per-axis entries" begin
    p = PerAxis(0.3, (0.1, 1e-4), T -> 0.12)
    @test p.axes[1] === ConstantProperty(0.3)
    @test p.axes[2] isa LinearProperty
    @test p.axes[3] isa CallableProperty
    @test identically_zero(PerAxis(0.0, 0.0, 0.0))
    @test !identically_zero(PerAxis(0.0, 1e-16, 0.0))
    @test_throws ArgumentError PerAxis(PerAxis(1.0, 1.0, 1.0), 1.0, 1.0)
    @test occursin("evaluated along an axis", _message(() -> p(300.0)))
    @test occursin(
        "thermal conductivity along axis 2",
        _message(
            () -> SolidComponent(:w, ρ = 400.0, c = 1500.0, k = PerAxis(0.3, -0.1, 0.1)),
        ),
    )
    @test occursin(
        "permeability along axis 3",
        _message(
            () -> SolidComponent(
                :w,
                ρ = 400.0,
                c = 1500.0,
                k = 0.1,
                κ = PerAxis(0.0, 0.0, -1.0),
            ),
        ),
    )
    for (what, kw) in (
        (:ρ, (ρ = PerAxis(400.0, 400.0, 400.0), c = 1500.0, k = 0.1)),
        (:c, (ρ = 400.0, c = PerAxis(1.0, 1.0, 1.0), k = 0.1)),
        (:ε, (ρ = 400.0, c = 1500.0, k = 0.1, ε = PerAxis(0.9, 0.9, 0.9))),
    )
        @test occursin("$what takes one value", _message(() -> SolidComponent(:w; kw...)))
    end
    @test occursin(
        "k takes one value",
        _message(
            () -> GaseousComponent(:g, M = 0.03, c = 1000.0, k = PerAxis(1.0, 1.0, 1.0)),
        ),
    )
end

@testset "a material along an axis" begin
    m = _per_axis_wood()
    @test per_axis(m)
    scalar = _scalar_wood(1)
    @test !per_axis(scalar)
    @test along_axis(scalar, 2) === scalar
    for axis = 1:3
        a = along_axis(m, axis)
        @test !per_axis(a)
        w = a.components[1]
        @test w.thermal_conductivity === (axis == 1 ? _K_ALONG : _K_ACROSS)
        @test w.permeability === ConstantProperty(_KAPPA[axis])
        @test w.gas_transfer_coeff === ConstantProperty(_LAMBDA[axis])
        @test a.components[2] === m.components[2]
        @test a.components[3] === m.components[3]
        @test a.reactions === m.reactions
    end
    @test_throws ArgumentError along_axis(m, 4)
    # A material-level utility refuses the material as it is.
    @test occursin(
        "evaluated along an axis",
        _message(
            () -> Pyrolysis.Properties.effective_conductivity((450.0, 0.0, 0.0), 300.0, m),
        ),
    )
    @test Pyrolysis.Properties.effective_conductivity(
        (450.0, 0.0, 0.0),
        300.0,
        along_axis(m, 2),
    ) ≈ _K_ACROSS(300.0)
    # Participation follows the axis: a liquid permeable across only.
    liquid = LiquidComponent(
        :oil,
        ρ = 900.0,
        c = 2000.0,
        k = 0.15,
        κ = PerAxis(0.0, 1e-14, 1e-14),
    )
    @test participates_in_transport(liquid)
    oily = Material(
        name = :oily,
        components = (
            SolidComponent(
                :s,
                ρ = 400.0,
                ρ_intrinsic = 1500.0,
                c = 1500.0,
                k = 0.1,
                λ = 1e-6,
            ),
            liquid,
        ),
        reactions = (),
    )
    @test !participates_in_transport(along_axis(oily, 1).components[2])
    @test participates_in_transport(along_axis(oily, 2).components[2])
end

@testset "one per-axis material on lines along two axes, use_ale = $ale" for ale in
                                                                             (false, true)
    m = _per_axis_wood()
    for axis in (1, 2)
        p = _deck(m, uniform_mesh(0.01, 20; material_axis = axis))
        q = _deck(_scalar_wood(axis), uniform_mesh(0.01, 20))
        @test p.material === m
        a, b = solve(p; use_ale = ale), solve(q; use_ale = ale)
        @test a.retcode === b.retcode === :Success
        @test a.t == b.t
        @test a.T == b.T
        @test a.m == b.m
        @test a.z == b.z
        @test a.problem === p
    end
    # The two axes differ.
    along = solve(_deck(m, uniform_mesh(0.01, 20; material_axis = 1)); use_ale = ale)
    across = solve(_deck(m, uniform_mesh(0.01, 20; material_axis = 2)); use_ale = ale)
    @test maximum(abs, along.T .- across.T) > 1
end

# The dusty-gas law with the pore diameter its capillary model takes from the
# permeability.
const _DUSTY = DustyGas(tortuosity = 2.0, D_ref = 2e-5, T_ref = 300.0, P_ref = _P0)

@testset "a per-axis permeability under the dusty-gas law's capillary diameter, $energy form" for energy in
                                                                                                  (
    :temperature,
    :enthalpy,
)
    m = _wood(
        PerAxis(_K_ALONG, _K_ACROSS, _K_ACROSS),
        PerAxis(_KAPPA...),
        PerAxis(_LAMBDA...);
        gas_transport = _DUSTY,
    )
    for axis in (1, 2)
        a = setup(
            _deck(m, uniform_mesh(0.01, 20; material_axis = axis));
            energy_state = energy,
        )
        scalar = _wood(
            axis == 1 ? _K_ALONG : _K_ACROSS,
            _KAPPA[axis],
            _LAMBDA[axis];
            gas_transport = _DUSTY,
        )
        b = setup(_deck(scalar, uniform_mesh(0.01, 20)); energy_state = energy)
        warm = a.u0 .* (1 .+ 0.2 .* sin.(1:length(a.u0)))
        for u in (a.u0, warm)
            ra, rb = zero(u), zero(u)
            Pyrolysis.Assembly.residual!(ra, u, a.def, 1.0, a.ws)
            Pyrolysis.Assembly.residual!(rb, u, b.def, 1.0, b.ws)
            @test any(!iszero, ra)
            @test ra == rb
        end
    end
    # A law of temperature on one axis may cross κ = 0.
    @test occursin(
        "capillary pore diameter may cross κ=0: specify pore_diameter or " *
        "capillary_regularization",
        _message(
            () -> _wood(
                _K_ALONG,
                PerAxis(1e-13, (1e-16, 1e-19), 2e-16),
                _LAMBDA[1];
                gas_transport = _DUSTY,
            ),
        ),
    )
end

@testset "the line keeps its axis" begin
    mesh = uniform_mesh(0.01, 10; material_axis = 2)
    @test mesh.topology.material_axis == 2
    @test uniform_mesh(0.01, 10).topology.material_axis === nothing
    @test stretched_mesh(0.01, 10, 1.1; material_axis = 3).topology.material_axis == 3
    @test_throws ArgumentError uniform_mesh(0.01, 10; material_axis = 0)
    cp = setup(_deck(_per_axis_wood(), mesh); use_ale = true)
    @test cp.def.setup.topology.material_axis == 2
    @test cp.def.setup.material.components[1].thermal_conductivity === _K_ACROSS
    q = _deck(_scalar_wood(2), uniform_mesh(0.01, 10))
    @test resolve_axis(q) === q
    layered = PyrolysisProblem(
        mesh = mesh,
        material = _per_axis_wood(),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),)),
        regions = (
            a = Region(cells = z -> z < 0.005, ξ_initial = (wood = 450.0, gas = _ξgas())),
            b = Region(cells = z -> z > 0.005, ξ_initial = (wood = 450.0, gas = _ξgas())),
        ),
        interfaces = (joint = Contact(:a, :b; conductance = 100.0),),
        tspan = (0.0, 1.0),
    )
    @test layered.mesh.topology.material_axis == 2
end

# A plank of one solid conducting per material axis on a 2 cm × 1 cm rectangle
# of 2 × 2 cells, under `orientation`, its columns sheared by `shear` degrees.
_quad(orientation; shear = 0.0) = PyrolysisProblem(;
    mesh = box_mesh(
        range(0.0, 0.02; length = 3),
        range(0.0, 0.01; length = 3);
        transform = x -> SVector(x[1] + tand(shear) * x[2], x[2]),
    ),
    material = Material(
        name = :plank,
        components = (
            SolidComponent(:s, ρ = 500.0, c = 1000.0, k = PerAxis(0.3, 0.1, 0.1)),
        ),
        reactions = (),
    ),
    bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),)),
    tspan = (0.0, 1.0),
    orientation,
)

# A line declares the axis its material runs along; on a mesh of two dimensions
# the problem gives the material's orientation, and with one the rectangle sets
# up with the kernels that form each face's tensor from the frames: in the
# two-point form, its faces along the frame's axes, and fitting the gradients
# where its columns are sheared.
function _declared_axis()
    m = _per_axis_wood()
    p = _deck(m, uniform_mesh(0.01, 10))
    @test occursin("component :wood", _message(() -> setup(p)))
    @test occursin("declares no material axis", _message(() -> validate_problem(p)))
    @test occursin("declares no material axis", _message(() -> solve(p)))
    refusal = _message(() -> setup(_quad(nothing)))
    @test occursin(
        "component :s of material plank has a property per material axis",
        refusal,
    )
    @test occursin(
        "on a mesh of more than one dimension the problem gives the material's " *
        "orientation: PyrolysisProblem(...; orientation = ...)",
        refusal,
    )
    cp = setup(_quad(grain_along(1; radial = 2)))
    @test find_kernel(ConductionKernel, cp.def.kernels) isa
          ConductionKernel{<:TwoPoint{<:FaceFrames}}
    sheared = setup(_quad(grain_along(1; radial = 2); shear = 0.5))
    @test find_kernel(ConductionKernel, sheared.def.kernels) isa
          ConductionKernel{<:FaceFrames}
end

@testset "a per-axis material needs a declared axis on a line and an orientation on a mesh of two dimensions" begin
    _declared_axis()
end

# The per-axis wood on a 2 cm × 1 cm box of 4 × 2 cells, its top heated and
# open to the reservoir of its gas: refused without an orientation; with the
# grain along x and the radial axis along z, its conduction (in the two-point
# form, the box's faces along the frame's axes) and its gas transport hold the
# material's frames, which hold the material along each axis, its permeability
# and transfer coefficient there.
function _oriented_gas()
    box = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 3))
    m = _per_axis_wood()
    @test occursin(
        "component :wood of material wood has a property per material axis, and on a " *
        "mesh of more than one dimension the problem gives the material's " *
        "orientation: PyrolysisProblem(...; orientation = ...)",
        _message(() -> setup(_deck(m, box))),
    )
    cp = setup(_deck(m, box; orientation = grain_along(1; radial = 2)))
    conduction = find_kernel(ConductionKernel, cp.def.kernels)
    gas = find_kernel(GasTransportKernel, cp.def.kernels)
    @test conduction isa ConductionKernel{<:TwoPoint{<:FaceFrames}}
    @test typeof(gas).parameters[end] <: FaceFrames
    for axis = 1:3
        wood = gas.frames.axes[axis].components[1]
        @test wood.permeability === ConstantProperty(_KAPPA[axis])
        @test wood.gas_transfer_coeff === ConstantProperty(_LAMBDA[axis])
        @test wood.thermal_conductivity === (axis == 1 ? _K_ALONG : _K_ACROSS)
    end
end

@testset "a material conducting and moving its gas per material axis sets up on a mesh of two dimensions under an orientation" begin
    _oriented_gas()
end
