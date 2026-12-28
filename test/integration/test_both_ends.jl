"""
A line heated at both ends, with tags that are neither `:top` nor `:bottom`:
symmetry about the mid-plane and agreement with the half line with an
adiabatic back; the surface and back series follow the tags `solve` names; a
transfer column entering at the line's first face mirrors one entering at its
last.
"""

using Test
using SparseArrays
using Pyrolysis
using Pyrolysis.Materials: RADIATIVE_TRANSFER
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian
using Pyrolysis.Kernels: RadiativeTransferKernel, find_kernel, entry_face
using Pyrolysis.Integration: setup

const _L, _N, _T_END = 0.02, 40, 200.0

function _charring()
    virgin = SolidComponent(:virgin, ρ = 500.0, c = 1500.0, k = 0.15, ε = 0.9)
    char = SolidComponent(:char, ρ = 150.0, c = 1100.0, k = 0.08, ε = 0.95)
    rxn = Reaction(:pyrolysis, 1 => 2; A = 1e10, E = 1.5e5, h = -3e5)
    return Material(name = :charring, components = (virgin, char), reactions = (rxn,))
end

_heated() =
    RadiativeFluxBC(3e4) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)

_charring_line(mesh, thermal) = PyrolysisProblem(
    mesh = mesh,
    material = _charring(),
    bc_set = BoundaryConditionSet(; thermal),
    T_initial = z -> 300.0,
    ξ_initial = [z -> 500.0, z -> 0.0],
    tspan = (0.0, _T_END),
    output_times = collect(0.0:20.0:_T_END),
)

_nodes(L, N) = collect(range(0.0, L; length = N + 1))
_ends(L, N; first, last) = line_mesh(_nodes(L, N); bottom = first, top = last)

_mirror(A) = A[end:-1:1, :]

@testset "a line heated equally at both ends: symmetry and the half line" begin
    for (reltol, bound) in ((1e-6, 1e-7), (1e-8, 1e-9))
        both = solve(
            _charring_line(
                _ends(_L, _N; first = :rear, last = :front),
                (front = _heated(), rear = _heated()),
            );
            reltol,
            abstol = 1e-8,
            surface = :front,
            back = :rear,
        )
        half = solve(
            _charring_line(uniform_mesh(_L / 2, _N ÷ 2), (top = _heated(),));
            reltol,
            abstol = 1e-8,
        )
        @test both.retcode === :Success && half.retcode === :Success
        @test both.t == half.t
        scale = maximum(both.T)
        @test maximum(abs.(both.T .- _mirror(both.T))) / scale <= 1e-12
        upper = both.T[(_N÷2+1):_N, :]
        @test maximum(abs.(upper .- half.T)) / scale <= bound
        @test both.surface === :front && both.back === :rear
        @test both.surface_T == both.boundary_T[:front]
        @test both.extras.back_temperature == both.boundary_T[:rear]
    end
end

@testset "the surface and back series follow the declared tags" begin
    cold = ConvectiveBC(h = 25.0, T_inf = 300.0)
    renamed = _charring_line(
        _ends(_L, _N; first = :rear, last = :front),
        (front = _heated(), rear = cold),
    )
    plain = _charring_line(line_mesh(_nodes(_L, _N)), (top = _heated(), bottom = cold))
    a = solve(renamed; surface = :front, back = :rear)
    b = solve(plain)
    @test a.retcode === :Success && b.retcode === :Success
    @test (b.surface, b.back) == (:top, :bottom)
    @test a.T == b.T && a.m == b.m
    @test a.surface_T == b.surface_T
    for f in (
        :surface_heat_flux_net,
        :surface_heat_flux_absorbed,
        :surface_heat_flux_reradiation,
        :surface_heat_flux_convection,
        :back_temperature,
        :back_heat_flux,
        :total_mass,
    )
        @test getfield(a.extras, f) == getfield(b.extras, f)
    end
    # Swapping the declarations swaps the series and leaves the solve alone.
    s = solve(renamed; surface = :rear, back = :front)
    @test s.T == a.T
    @test s.surface_T == a.extras.back_temperature
    @test s.extras.back_temperature == a.surface_T
    @test s.extras.back_heat_flux == a.extras.surface_heat_flux_net
    @test s.extras.surface_heat_flux_net != a.extras.surface_heat_flux_net
    # Without :top or :bottom and without a declaration there is no surface.
    none = solve(renamed)
    @test none.surface === nothing && none.back === nothing
    @test all(isnan, none.surface_T) && all(isnan, none.extras.back_temperature)
    @test none.T == a.T
    @test_throws r"surface = :top is not a boundary tag" solve(renamed; surface = :top)
    @test_throws r"back = :side is not a boundary tag" solve(plain; back = :side)
end

# A porous solid that gives off a gas, open to the ambient at both ends.
# A hydrate that dehydrates into a dry solid of bulk density `dry_density`,
# which keeps the volume at 425 kg/m³ and shrinks it above.
function _porous(; dry_density = 425.0)
    solid = SolidComponent(
        :hydrate,
        ρ = 500.0,
        ρ_intrinsic = 2300.0,
        λ = 1e-7,
        c = 1000.0,
        k = 0.3,
        κ = 1e-14,
    )
    dry = SolidComponent(
        :dry,
        ρ = dry_density,
        ρ_intrinsic = 2600.0,
        λ = 1e-7,
        c = 800.0,
        k = 0.1,
        κ = 1e-13,
    )
    steam = GaseousComponent(:steam, M = 0.018, c = 2000.0, k = 0.025)
    nitrogen = GaseousComponent(:N2, M = 0.028, c = 1040.0, k = 0.026)
    rxn = Reaction(
        :dehydrate,
        :hydrate => (:dry, :steam);
        A = 6.17e9,
        E = 9.08e4,
        h = 5.7e5,
        yields = (0.85, 0.15),
    )
    return Material(
        name = :hydrate,
        components = (solid, dry, steam, nitrogen),
        reactions = (rxn,),
    )
end

function _porous_line(mesh, thermal, mass; material = _porous())
    n2 = 101325.0 * 0.028 * (1 - 500.0 / 2300.0) / (8.314462618 * 300.0)
    return PyrolysisProblem(
        mesh = mesh,
        material = material,
        bc_set = BoundaryConditionSet(; thermal, mass),
        T_initial = z -> 300.0,
        ξ_initial = [z -> 500.0, z -> 0.0, z -> 0.0, z -> n2],
        tspan = (0.0, 60.0),
        output_times = collect(0.0:10.0:60.0),
    )
end

@testset "gas leaving through both ends: the outflow the mass-loss rate divides" begin
    ambient =
        AmbientGasBC(GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (N2 = 1.0,)))
    heat =
        RadiativeFluxBC(2e4) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0)
    both = solve(
        _porous_line(
            _ends(0.01, 20; first = :rear, last = :front),
            (front = heat, rear = heat),
            (front = ambient, rear = ambient),
        );
        reltol = 1e-8,
        surface = :front,
        back = :rear,
    )
    half = solve(
        _porous_line(uniform_mesh(0.005, 10), (top = heat,), (top = ambient,));
        reltol = 1e-8,
    )
    @test both.retcode === :Success && half.retcode === :Success
    @test both.t == half.t
    k = length(both.t)
    front, rear = both.boundary_mass_flux[:front][k], both.boundary_mass_flux[:rear][k]
    @test front > 0
    @test abs(front - rear) <= 1e-8 * front
    @test both.mass_loss_rate[k] ≈ front + rear rtol = 1e-12
    @test both.mass_loss_rate[k] ≈ 2 * half.mass_loss_rate[k] rtol = 1e-5
    @test both.extras.MLR_gauge[k] ≈ 2 * half.extras.MLR_gauge[k] rtol = 1e-5
end

# ============================================================================
# Radiative transfer from either end
# ============================================================================

function _absorbing()
    virgin = SolidComponent(:virgin, ρ = 1190.0, c = 1420.0, k = 0.21, ε = 0.86, α = 2000.0)
    residue = SolidComponent(:residue, ρ = 50.0, c = 1000.0, k = 0.1, ε = 0.9, α = 2000.0)
    rxn = Reaction(:d, 1 => 2, A = 8.5e12, E = 188e3, h = 870e3)
    return Material(name = :pmma, components = (virgin, residue), reactions = (rxn,))
end

_cone() =
    RadiativeFluxBC(3e4; distribution = Cone(deg2rad(20), deg2rad(73))) +
    RadiativeFluxBC(5e3) +
    RadiativeBC(T_inf = 300.0)
_open() = RadiativeBC(T_inf = 350.0) + ConvectiveBC(h = 10.0, T_inf = 300.0)

_column(mesh, thermal; T = z -> 300.0 + 1e4 * z) = PyrolysisProblem(
    mesh = mesh,
    material = _absorbing(),
    bc_set = BoundaryConditionSet(; thermal),
    T_initial = T,
    ξ_initial = [z -> 1190.0, z -> 0.0],
    tspan = (0.0, 10.0),
)

@testset "a transfer column does not depend on the names of its tags" begin
    x = collect(range(0.0, 0.005; length = 21))
    a = solve(
        _column(
            line_mesh(x; bottom = :rear, top = :front),
            (front = _cone(), rear = _open()),
        );
        radiation_model = RADIATIVE_TRANSFER,
        surface = :front,
        back = :rear,
    )
    b = solve(
        _column(line_mesh(x), (top = _cone(), bottom = _open()));
        radiation_model = RADIATIVE_TRANSFER,
    )
    @test a.retcode === :Success
    @test a.T == b.T && a.m == b.m
    for f in (:radiation_absorbed, :radiation_emitted, :radiation_back)
        @test getfield(a.extras, f) == getfield(b.extras, f)
    end
end

@testset "a column entering at the first face mirrors one entering at the last: $energy form" for energy in
                                                                                                  (
    :temperature,
    :enthalpy,
)
    L = 0.005
    x = collect(stretched_mesh(L, 12, 1.15).positions)
    x = [p[1] for p in x]
    f(z) = 300.0 + 2e4 * z + 3e6 * z^2
    reversed = setup(
        _column(
            line_mesh(x; bottom = :front, top = :rear),
            (front = _cone(), rear = _open());
            T = f,
        );
        energy_state = energy,
        radiation_model = RADIATIVE_TRANSFER,
    )
    forward = setup(
        _column(
            line_mesh(L .- reverse(x); bottom = :rear, top = :front),
            (front = _cone(), rear = _open());
            T = z -> f(L - z),
        );
        energy_state = energy,
        radiation_model = RADIATIVE_TRANSFER,
    )
    kr = find_kernel(RadiativeTransferKernel, reversed.def.kernels)
    kf = find_kernel(RadiativeTransferKernel, forward.def.kernels)
    @test entry_face(kr) == 1 && entry_face(kf) == 13
    lr, lf = reversed.def.layout, forward.def.layout
    n = n_cells(lr)
    @test radiation_rows(lr) == radiation_rows(lf) > 2
    perturb(u) = u .* (1 .+ 0.05 .* sin.(1:length(u)))
    for (state, ur) in (("initial", copy(reversed.u0)), ("trial", perturb(reversed.u0)))
        # The mirrored state of the forward column.
        uf = copy(forward.u0)
        for i = 1:n, j = 1:2
            uf[mass_index(lf, n + 1 - i, j)] = ur[mass_index(lr, i, j)]
        end
        for i = 1:n
            uf[energy_index(lf, n + 1 - i)] = ur[energy_index(lr, i)]
        end
        R = radiation_rows(lr)
        for face = 1:(n+1), k = 1:R
            uf[radiation_index(lf, n + 2 - face, k)] = ur[radiation_index(lr, face, k)]
        end
        dr, df = zeros(length(ur)), zeros(length(uf))
        residual!(dr, ur, reversed.def, 1.0, reversed.ws)
        residual!(df, uf, forward.def, 1.0, forward.ws)
        mirrored = similar(dr)
        for i = 1:n
            mirrored[energy_index(lr, i)] = df[energy_index(lf, n + 1 - i)]
            for j = 1:2
                mirrored[mass_index(lr, i, j)] = df[mass_index(lf, n + 1 - i, j)]
            end
        end
        for face = 1:(n+1), k = 1:R
            mirrored[radiation_index(lr, face, k)] =
                df[radiation_index(lf, n + 2 - face, k)]
        end
        @testset "$state" begin
            scale = maximum(abs, dr)
            @test maximum(abs.(dr .- mirrored)) <= 1e-10 * scale
            Jd = dense_jacobian(reversed.def, reversed.ws, ur, 1.0)
            @test isempty(missing_entries(Jd, reversed.jacobian.pattern))
            J = jacobian!(jac_prototype(reversed.jacobian), reversed.jacobian, ur, 1.0)
            @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
        end
    end
end

@testset "a moving line whose :top tags its first face" begin
    ambient =
        AmbientGasBC(GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (N2 = 1.0,)))
    heat =
        RadiativeFluxBC(2e4) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0)
    swapped = line_mesh(_nodes(0.01, 12); bottom = :top, top = :bottom)
    shrinking = _porous(dry_density = 600.0)
    sol = solve(
        _porous_line(swapped, (top = heat,), (top = ambient,); material = shrinking);
        use_ale = true,
    )
    @test sol.retcode === :Success
    @test sol.surface === :top
    @test all(isfinite, sol.z)
    @test sol.extras.thickness_history == sol.z[end, :] .- sol.z[1, :]
    @test sol.extras.thickness_history[end] < sol.extras.thickness_history[1]
    @test all(isfinite, sol(sol.t[end]).z)
end
