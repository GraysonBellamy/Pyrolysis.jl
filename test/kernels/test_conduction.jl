# A line's conduction and thermal boundary read the cells' unfloored
# conductivity: a cell with no mass left, which only a trial state has, conducts
# nothing through its faces, and a boundary face of it is insulated.

using Test
using SparseArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Assembly: residual!, buffers
using Pyrolysis.ColoredJacobian
using Pyrolysis.Kernels:
    ThermalBoundaryKernel, find_kernel, conducted_flux, boundary_conductivity
using Pyrolysis.Integration: setup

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

_line(top) = PyrolysisProblem(
    mesh = uniform_mesh(0.01, 10),
    material = _wood(),
    bc_set = BoundaryConditionSet(thermal = (top = top, bottom = AdiabaticBC())),
    T_initial = z -> 600.0 + 2e4 * z,
    ξ_initial = [z -> 450.0, z -> 15.0, z -> 0.5],
    tspan = (0.0, 10.0),
)

const _CONDITIONS = (
    "an applied flux" => HeatFluxBC(2e4),
    "radiation and convection" =>
        RadiativeFluxBC(5e4) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0),
    "a prescribed temperature" => DirichletThermalBC(900.0),
)

# The set-up state with every component mass of the cells `empty` set to
# `s ≤ 0` times its value (zero or negative: no conducting mass), each cell at
# its set-up temperature.
function _emptied(cp, empty, s)
    L, st = cp.def.layout, cp.def.setup
    u = copy(cp.u0)
    for i in empty
        m = ntuple(j -> s * u[mass_index(L, i, j)], n_components(L))
        for j in eachindex(m)
            u[mass_index(L, i, j)] = m[j]
        end
        u[energy_index(L, i)] = energy_state_value(energy_state(L), st, cp.T0[i], m, i)
    end
    return u
end

# The pattern contains the dense Jacobian's nonzeros and the colored Jacobian
# equals it per entry, at a state where the residual is finite.
function _contained(cp, u, t)
    cj = cp.jacobian
    Jd = dense_jacobian(cp.def, cp.ws, u, t)
    @test all(isfinite, Jd)
    @test isempty(missing_entries(Jd, cj.pattern))
    J = jacobian!(jac_prototype(cj), cj, u, t)
    @test all(isfinite, nonzeros(J))
    @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
    return nothing
end

@testset "an empty boundary cell under $name: $(energy) form" for (name, bc) in _CONDITIONS,
    energy in (:temperature, :enthalpy)

    cp = setup(_line(bc); energy_state = energy)
    L, topo = cp.def.layout, cp.def.setup.topology
    n = n_cells(L)
    top = only(boundary_faces(topo, :top))
    thermal = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    t = 0.5
    for s in (0.0, -1.0)
        u = _emptied(cp, (n,), s)
        du = zeros(length(u))
        residual!(du, u, cp.def, t, cp.ws)
        @test all(isfinite, du)
        ds, c = buffers(cp.ws, cp.def, Float64)
        @test ds.k_physical[n] == 0
        @test ds.k_physical[n-1] > 0
        @test boundary_conductivity(thermal, c, ds, topo, top) == 0
        # The face conducts nothing into the cell, and the face below it
        # nothing out of it.
        @test iszero(conducted_flux(thermal, c, ds, topo, top))
        @test iszero(c.F_energy[top])
        @test iszero(c.F_energy[top-1])
        if bc isa DirichletThermalBC
            @test c.T_face[top] == 900.0
        else
            # Insulated: the face temperature is the cell's.
            @test c.T_face[top] == ds.T[n]
        end
        _contained(cp, u, t)
    end
    # The same cell with mass conducts the condition's flux: the guard acts at
    # zero conductivity only.
    du = zeros(length(cp.u0))
    residual!(du, cp.u0, cp.def, t, cp.ws)
    ds, c = buffers(cp.ws, cp.def, Float64)
    @test ds.k_physical[n] > 0
    @test !iszero(c.F_energy[top])
    @test !iszero(c.F_energy[top-1])
end

@testset "no flux through an empty interior cell: $(energy) form" for energy in (
    :temperature,
    :enthalpy,
)
    bc = RadiativeFluxBC(5e4) + RadiativeBC(T_inf = 300.0)
    cp = setup(_line(bc); energy_state = energy, use_ale = true)
    L, topo = cp.def.layout, cp.def.setup.topology
    mid = n_cells(L) ÷ 2
    t = 0.5
    for s in (0.0, -1.0)
        u = _emptied(cp, (mid,), s)
        du = zeros(length(u))
        residual!(du, u, cp.def, t, cp.ws)
        @test all(isfinite, du)
        ds, c = buffers(cp.ws, cp.def, Float64)
        @test ds.k_physical[mid] == 0
        faces = topo.cells[mid].faces
        @test length(faces) == 2
        @test all(f -> iszero(c.F_energy[f]), faces)
        # The neighbours keep conducting through their other faces.
        @test !iszero(c.F_energy[first(faces)-1])
        @test !iszero(c.F_energy[last(faces)+1])
        _contained(cp, u, t)
    end
end
