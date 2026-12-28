"""
Interfaces between regions in the kernels: a finite contact conductance in
series with the two half cells converges at second order to the exact
solution of two slabs in imperfect contact; a sealed interface carries no
gas; perfect, open interfaces leave decks bit for bit as they are; the
Jacobian with a contact or a seal is contained in the pattern at physical
and trial states and allocates nothing; the interfaces the kernels cannot
follow are refused.
"""

using Test
using StaticArrays
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Assembly: residual!, buffers
using Pyrolysis.ColoredJacobian
using Pyrolysis.Kernels: ConductionKernel, GasTransportKernel, find_kernel
using Pyrolysis.Integration: setup
using Pyrolysis.Problem: initial_fields, cell_centers

# ============================================================================
# Two slabs in imperfect contact
# ============================================================================

# Two equal slabs of thickness L, insulated outside, initially at T1 and T2,
# in contact through h: by antisymmetry each is a slab with a Robin condition
# of Biot number 2hL/k, λL tan(λL) = 2hL/k, and
# θ = θ₀ Σ 4 sin(λL)/(2λL + sin 2λL) cos(λ(L − ξ)) exp(−α λ² t).
const _L, _k, _ρ, _c, _h = 0.01, 0.5, 1000.0, 1000.0, 100.0
const _T1, _T2, _T_END = 300.0, 400.0, 20.0

function _robin_roots(Bi, n)
    out = Float64[]
    for m = 0:(n-1)
        a, b = m * π + 1e-12, m * π + π / 2 - 1e-12
        g(x) = x * tan(x) - Bi
        for _ = 1:200
            mid = (a + b) / 2
            g(a) * g(mid) <= 0 ? (b = mid) : (a = mid)
        end
        push!(out, (a + b) / 2)
    end
    return out
end

function _exact(z, t, roots)
    α = _k / (_ρ * _c)
    θ0 = (_T2 - _T1) / 2
    ξ = abs(z - _L)
    s = sum(
        4sin(μ) / (2μ + sin(2μ)) * cos(μ * (1 - ξ / _L)) * exp(-α * (μ / _L)^2 * t) for
        μ in roots
    )
    return (_T1 + _T2) / 2 + sign(z - _L) * θ0 * s
end

_slab() = Material(
    name = :slab,
    components = (SolidComponent(:s, ρ = _ρ, c = _c, k = _k),),
    reactions = (),
)

_two_slabs(N; conductance = _h) = PyrolysisProblem(
    mesh = uniform_mesh(2 * _L, 2N),
    material = _slab(),
    bc_set = BoundaryConditionSet(),
    T_initial = z -> z < _L ? _T1 : _T2,
    regions = (
        cold = Region(cells = z -> z < _L, ξ_initial = (s = _ρ,)),
        hot = Region(cells = z -> z > _L, ξ_initial = (s = _ρ,)),
    ),
    interfaces = (joint = Contact(:cold, :hot; conductance),),
    tspan = (0.0, _T_END),
    output_times = [0.0, _T_END],
)

@testset "two slabs in imperfect contact: second order" begin
    roots = _robin_roots(2 * _h * _L / _k, 400)
    errors = Float64[]
    for N in (10, 20, 40, 80)
        sol = solve(_two_slabs(N); reltol = 1e-11, abstol = 1e-11)
        @test sol.retcode === :Success
        @test sol.t[end] == _T_END
        z = [(i - 0.5) * _L / N for i = 1:2N]
        push!(
            errors,
            maximum(abs(sol.T[i, end] - _exact(z[i], _T_END, roots)) for i = 1:2N),
        )
        # The interface conducts h (T_o − T_n) in series with the half cells.
        cp = setup(_two_slabs(N))
        ds, c = buffers(cp.ws, cp.def, Float64)
        residual!(zeros(length(cp.u0)), sol.raw_solution.u[end], cp.def, _T_END, cp.ws)
        T_o, T_n = sol.T[N, end], sol.T[N+1, end]
        d = _L / (2N)
        @test c.F_energy[N+1] ≈ (T_o - T_n) / (d / _k + d / _k + 1 / _h) rtol = 1e-6
    end
    orders = [log2(errors[i] / errors[i+1]) for i = 1:3]
    @test all(o -> abs(o - 2) <= 0.1, orders)
    @test errors[end] < 2e-3
end

# ============================================================================
# Perfect, open interfaces leave decks as they are
# ============================================================================

const _CASES = let
    m = Module(:contact_cases)
    Core.eval(m, :(include(p) = Base.include($m, p)))
    Base.include(m, joinpath(@__DIR__, "..", "verification", "casedefs.jl"))
    (;
        m,
        cases = Base.invokelatest(
            Base.invokelatest(getglobal, m, :load_verification_cases),
        ),
    )
end

_case_solve(case, problem) = Base.invokelatest(
    Base.invokelatest(getglobal, _CASES.m, :_case_solve),
    case,
    problem;
    case.solve_kwargs...,
)

_rebuilt(p; regions, interfaces) = PyrolysisProblem(
    mesh = p.mesh,
    material = p.material,
    bc_set = p.bc_set,
    T_initial = p.T_initial,
    regions = regions,
    interfaces = interfaces,
    tspan = p.tspan,
    dt_initial = p.dt_initial,
    output_times = p.output_times,
)

@testset "PMMA on Kaowool through regions and a perfect interface" begin
    case = only(filter(c -> c.id == "V-BO-08", _CASES.cases))
    p = Base.invokelatest(case.build, case.ci.n_cells)
    # The PMMA lies above the Kaowool's top, where the initial fields switch.
    _, ξ0 = initial_fields(p)
    centres = cell_centers(p.mesh)
    z_if = maximum(centres[i] for i in axes(ξ0, 2) if ξ0[2, i] > 0)
    ρ_pmma, ρ_kw = maximum(ξ0[1, :]), maximum(ξ0[2, :])
    names = map(c -> c.name, p.material.components)
    regions = (
        pmma = Region(
            cells = z -> z > z_if,
            ξ_initial = NamedTuple{(names[1],)}((ρ_pmma,)),
        ),
        kaowool = Region(
            cells = z -> z <= z_if,
            ξ_initial = NamedTuple{(names[2],)}((ρ_kw,)),
        ),
    )
    @test initial_fields(_rebuilt(p; regions, interfaces = nothing)) == initial_fields(p)
    a = _case_solve(case, p)
    for interfaces in (nothing, (joint = Contact(:pmma, :kaowool),))
        q = _rebuilt(p; regions, interfaces)
        b = _case_solve(case, q)
        @test b.retcode === a.retcode
        @test isequal(b.t, a.t) && isequal(b.T, a.T) && isequal(b.m, a.m)
        @test isequal(b.z, a.z)
        @test b.statistics.accepted == a.statistics.accepted
    end
end

@testset "a char band through regions and perfect interfaces" begin
    L = 0.01
    band(z) = 0.2 * L <= z <= 0.4 * L
    matrixc = SolidComponent(:matrix, ρ = 2000.0, c = 1000.0, k = 1.0, λ = 1e-4)
    fuel = SolidComponent(:fuel, ρ = 2000.0, c = 1000.0, k = 1.0, λ = 1e-4)
    gas = GaseousComponent(:gas, M = 0.05, c = 1000.0, k = 0.02)
    rxn = Reaction(:gasify, 2 => 3; A = 9.3e3, E = 8.0e4, h = 0.0)
    mat = Material(name = :VCPL06, components = (matrixc, fuel, gas), reactions = (rxn,))
    bc_set = BoundaryConditionSet(
        thermal = (
            top = ConvectiveBC(h = 1000.0, T_inf = 900.0),
            bottom = ConvectiveBC(h = 1000.0, T_inf = 300.0),
        ),
        mass = (top = AmbientGasBC(GasReservoir(P = 0.0, T = 900.0)),),
    )
    deck(; kw...) = PyrolysisProblem(;
        mesh = uniform_mesh(L, 80),
        material = mat,
        bc_set,
        T_initial = z -> 300.0,
        tspan = (0.0, 240.0),
        output_times = [240.0],
        kw...,
    )
    plain = deck(ξ_initial = [z -> 400.0, z -> band(z) ? 100.0 : 0.0, z -> 0.0])
    regions = (
        band = Region(cells = band, ξ_initial = (matrix = 400.0, fuel = 100.0)),
        rest = Region(cells = z -> !band(z), ξ_initial = (matrix = 400.0,)),
    )
    a = solve(plain)
    for interfaces in (nothing, (edges = Contact(:band, :rest),))
        b = solve(deck(; regions, interfaces))
        @test b.retcode === a.retcode === :Success
        @test isequal(b.T, a.T) && isequal(b.m, a.m)
    end
end

# ============================================================================
# Containment, seals, allocations, refusals
# ============================================================================

function _porous()
    solid = SolidComponent(
        :solid,
        ρ = 500.0,
        ρ_intrinsic = 2300.0,
        λ = 1e-7,
        c = 1000.0,
        k = 0.3,
        κ = 1e-13,
    )
    dry = SolidComponent(
        :dry,
        ρ = 425.0,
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
        :solid => (:dry, :steam);
        A = 6.17e9,
        E = 9.08e4,
        h = 5.7e5,
        yields = (0.85, 0.15),
    )
    return Material(
        name = :porous,
        components = (solid, dry, steam, nitrogen),
        reactions = (rxn,),
    )
end

function _gas_layers(contact; n = 12, nitrogen = (z -> 0.97, z -> 0.97))
    R = 8.314462618
    n2(T, P) = P * 0.028 * (1 - 500 / 2300) / (R * T)
    return PyrolysisProblem(
        mesh = uniform_mesh(0.01, n),
        material = _porous(),
        bc_set = BoundaryConditionSet(
            thermal = (top = RadiativeFluxBC(2e4) + ConvectiveBC(h = 10.0, T_inf = 300.0),),
            mass = (
                top = AmbientGasBC(
                    GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (N2 = 1.0,)),
                ),
            ),
        ),
        T_initial = z -> 430.0 + 3000z,
        regions = (
            lower = Region(
                cells = z -> z < 0.005,
                ξ_initial = (solid = 500.0, N2 = z -> n2(430.0 + 3000z, 2e5)),
            ),
            upper = Region(
                cells = z -> z > 0.005,
                ξ_initial = (solid = 500.0, N2 = z -> n2(430.0 + 3000z, 101325.0)),
            ),
        ),
        interfaces = (joint = contact,),
        tspan = (0.0, 20.0),
        output_times = collect(0.0:5.0:20.0),
    )
end

@testset "a sealed interface carries no gas" begin
    sealed = solve(_gas_layers(Contact(:lower, :upper; gas = :sealed)); use_ale = true)
    open = solve(_gas_layers(Contact(:lower, :upper)); use_ale = true)
    @test sealed.retcode === open.retcode === :Success
    f = 7
    cp = setup(_gas_layers(Contact(:lower, :upper; gas = :sealed)); use_ale = true)
    kernel = find_kernel(GasTransportKernel, cp.def.kernels)
    @test kernel.sealed[f] && count(kernel.sealed) == 1
    for k in eachindex(sealed.t)
        u = sealed.raw_solution.u[k]
        residual!(zeros(length(u)), u, cp.def, sealed.t[k], cp.ws)
        _, c = buffers(cp.ws, cp.def, Float64)
        @test all(iszero, view(c.F_mass, :, f))
    end
    # The lower layer starts at twice the pressure: sealed, it keeps more of
    # its nitrogen than it does open.
    lower_n2(sol) = sum(sol.m[4, 1:6, end])
    @test lower_n2(sealed) > 1.2 * lower_n2(open)
end

_states(cp) =
    (("physical", copy(cp.u0)), ("trial", cp.u0 .* (1 .+ 0.03 .* sin.(1:length(cp.u0)))))

# One residual and one colored Jacobian after warm-up, measured inside a
# function.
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

@testset "containment and allocations: $name, use_ale = $ale, $energy form" for (
        name,
        contact,
    ) in (
        "finite contact" => Contact(:lower, :upper; conductance = 300.0),
        "seal" => Contact(:lower, :upper; gas = :sealed),
        "both" => Contact(:lower, :upper; conductance = 300.0, gas = :sealed),
    ),
    ale in (false, true),
    energy in (:temperature, :enthalpy)

    cp = setup(_gas_layers(contact); use_ale = ale, energy_state = energy)
    for (state, u) in _states(cp)
        du = zeros(length(u))
        residual!(du, u, cp.def, 1.0, cp.ws)
        @test all(isfinite, du)
        Jd = dense_jacobian(cp.def, cp.ws, u, 1.0)
        @test isempty(missing_entries(Jd, cp.jacobian.pattern))
        J = jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, 1.0)
        @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
    end
    @test _allocations(cp) == (0, 0)
end

@testset "a perfect, open interface takes the line's own path" begin
    cp = setup(_gas_layers(Contact(:lower, :upper)); use_ale = true)
    @test find_kernel(ConductionKernel, cp.def.kernels).contact === nothing
    @test find_kernel(GasTransportKernel, cp.def.kernels).sealed === nothing
end

@testset "interfaces the solve cannot follow are refused" begin
    finite = _gas_layers(Contact(:lower, :upper; conductance = 300.0))
    @test_throws r"deactivation does not support" setup(
        finite;
        use_ale = true,
        deactivation = true,
    )
    @test_throws r"would move over the solid" setup(
        _two_slabs(10);
        use_ale = true,
        correction = PrescribedCorrection((x, t) -> 0.0),
    )
    @test_throws r"lagrangian lacks" setup(
        finite;
        use_ale = true,
        correction = EquidistributionCorrection(),
        lagrangian = Int[],
    )
    cp = setup(finite; use_ale = true, correction = EquidistributionCorrection())
    @test 7 in cp.def.setup.topology.lagrangian
    quad = PyrolysisProblem(
        mesh = box_mesh(range(0.0, 0.02; length = 3), range(0.0, 0.01; length = 3)),
        material = Material(
            name = :solid,
            components = (SolidComponent(:s, ρ = 500.0, c = 1000.0, k = 0.2),),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),)),
        regions = (
            a = Region(cells = x -> x[1] < 0.01, ξ_initial = (s = 500.0,)),
            b = Region(cells = x -> x[1] > 0.01, ξ_initial = (s = 500.0,)),
        ),
        interfaces = (joint = Contact(:a, :b; conductance = 100.0),),
        tspan = (0.0, 1.0),
    )
    @test_throws r"on a line only" setup(quad)
end
