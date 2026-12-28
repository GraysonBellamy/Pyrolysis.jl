"""
Regions that hold some of a material's components: a masked deck equals the
same deck holding every component; a sample on a sealed, non-porous board
sets up and runs on fixed and moving meshes; a component a cell does not hold
keeps exactly zero mass at every state; the Jacobian drops the masked entries
and stays contained in its pattern; a reaction whose reactant a cell does not
hold, and a phase change whose liquid it does not hold, contribute nothing
there; the decks the masks do not support are refused.
"""

using Test
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Assembly: residual!, buffers, VolumetricSources
using Pyrolysis.ColoredJacobian
using Pyrolysis.Kernels:
    ReactionKernel,
    PhaseChangeKernel,
    GasTransportKernel,
    ThermalBoundaryKernel,
    Contributions,
    contribute!,
    reset!,
    find_kernel,
    phase_change_exchange
using Pyrolysis.Integration: setup, integrate
using Pyrolysis.Problem: held_components

const _R = 8.314462618
const _L_BOARD, _L_SAMPLE = 0.01, 0.01
_board_cell(z) = z < _L_BOARD

# A charring sample on a board, one material holding both: virgin, char, the
# pyrolysis gas and the board, porous or not.
function _material(; porous = true, limiter = DepletionLimiter())
    virgin = SolidComponent(
        :virgin,
        ρ = 500.0,
        ρ_intrinsic = 1500.0,
        c = 1500.0,
        k = 0.15,
        ε = 0.9,
        λ = 1e-5,
        κ = 1e-14,
    )
    char = SolidComponent(
        :char,
        ρ = 150.0,
        ρ_intrinsic = 1800.0,
        c = 1100.0,
        k = 0.08,
        ε = 0.95,
        λ = 1e-5,
        κ = 1e-12,
    )
    gas = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
    board =
        porous ?
        SolidComponent(
            :board,
            ρ = 800.0,
            ρ_intrinsic = 1600.0,
            c = 1000.0,
            k = 0.5,
            ε = 0.9,
            λ = 2e-6,
            κ = 1e-13,
        ) : SolidComponent(:board, ρ = 800.0, c = 1000.0, k = 0.5, ε = 0.9, λ = 0.0)
    rxn = Reaction(
        :pyrolysis,
        :virgin => (:char, :gas);
        A = 1e10,
        E = 1.5e5,
        h = -3e5,
        yields = (0.3, 0.7),
    )
    return Material(
        name = :sample_on_board,
        components = (virgin, char, gas, board),
        reactions = (rxn,),
        depletion_limiter = limiter,
    )
end

_mesh() = line_mesh(
    vcat(
        collect(range(0.0, _L_BOARD; length = 11)),
        collect(range(_L_BOARD, _L_BOARD + _L_SAMPLE; length = 21))[2:end],
    ),
)

_bcs() = BoundaryConditionSet(
    thermal = (
        top = RadiativeFluxBC(3e4) +
              RadiativeBC(T_inf = 300.0) +
              ConvectiveBC(h = 10.0, T_inf = 300.0),
    ),
    mass = (
        top = AmbientGasBC(
            GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (gas = 1.0,)),
        ),
    ),
)

# The gas a pore fraction φ holds at ambient pressure and 300 K.
_ambient_gas(φ) = 101325.0 * 0.06 / (_R * 300.0) * φ

# The sample on a porous board, each region holding what can appear in it
# (`masked`) or every component.
function _porous_deck(; masked = true, limiter = DepletionLimiter(), t_end = 120.0)
    sample = masked ? (:virgin, :char, :gas) : :all
    board = masked ? (:board, :gas) : :all
    return PyrolysisProblem(
        mesh = _mesh(),
        material = _material(; limiter),
        bc_set = _bcs(),
        regions = (
            sample = Region(
                cells = z -> !_board_cell(z),
                ξ_initial = (virgin = 500.0, gas = _ambient_gas(2 / 3)),
                components = sample,
            ),
            board = Region(
                cells = _board_cell,
                ξ_initial = (board = 800.0, gas = _ambient_gas(0.5)),
                components = board,
            ),
        ),
        tspan = (0.0, t_end),
        output_times = collect(0.0:10.0:t_end),
    )
end

# The sample on a sealed, non-porous board that holds no gas.
function _sealed_deck(; limiter = DepletionLimiter(), t_end = 120.0)
    return PyrolysisProblem(
        mesh = _mesh(),
        material = _material(; porous = false, limiter),
        bc_set = _bcs(),
        regions = (
            sample = Region(
                cells = z -> !_board_cell(z),
                ξ_initial = (virgin = 500.0, gas = _ambient_gas(2 / 3)),
                components = (:virgin, :char, :gas),
            ),
            board = Region(
                cells = _board_cell,
                ξ_initial = (board = 800.0,),
                components = (:board,),
            ),
        ),
        interfaces = (seal = Contact(:sample, :board; gas = :sealed),),
        tspan = (0.0, t_end),
        output_times = collect(0.0:10.0:t_end),
    )
end

# The state rows of the components the cells do not hold.
function _masked_rows(cp)
    mask = cp.def.setup.mask
    layout = cp.def.layout
    return [
        mass_index(layout, i, j) for
        i = 1:n_cells(layout), j = 1:n_components(layout) if !holds(mask, j, i)
    ]
end

_message(f) =
    try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

@testset "a masked deck equals the deck holding every component, use_ale = $ale" for ale in
                                                                                     (
    false,
    true,
)
    masked = solve(_porous_deck(); use_ale = ale)
    full = solve(_porous_deck(masked = false); use_ale = ale)
    @test masked.retcode === full.retcode === :Success
    @test masked.t == full.t
    @test maximum(abs, masked.T .- full.T) <= 1e-9 * maximum(abs, full.T)
    @test maximum(abs, masked.m .- full.m) <= 1e-9 * maximum(abs, full.m)
    # The sample reacts and its gas reaches the board.
    @test maximum(masked.m[2, 11:end, end]) > 0
    @test masked.m[3, 1, end] != masked.m[3, 1, 1]
end

@testset "a sample on a sealed, non-porous board, use_ale = $ale" for ale in (false, true)
    p = _sealed_deck()
    held = held_components(p)
    @test held[:, 1] == [false, false, false, true]
    @test held[:, end] == [true, true, true, false]
    sol = solve(p; use_ale = ale)
    @test sol.retcode === :Success
    @test all(isfinite, sol.T)
    @test maximum(sol.T[1:10, end]) > 301
    cp = setup(p; use_ale = ale)
    rows = _masked_rows(cp)
    @test length(rows) == 10 * 3 + 20
    @test all(u -> all(iszero, view(u, rows)), sol.raw_solution.u)
    @test all(iszero, sol.m[1:3, 1:10, :])
    @test all(iszero, sol.m[4, 11:end, :])
    # The board's mass is constant, to the rounding of the interpolation that gives an
    # output between two steps.
    board = sol.m[4, 1, :]
    @test all(m -> abs(m - board[1]) <= 4eps(board[1]), board)
    kernel = find_kernel(GasTransportKernel, cp.def.kernels)
    @test findall(kernel.sealed) == collect(2:11)
    boundary = find_kernel(ThermalBoundaryKernel, cp.def.kernels)
    @test findall(boundary.closed) == [1]
end

@testset "the Jacobian drops the masked entries and stays contained" begin
    full = setup(_porous_deck(masked = false))
    for (name, p, ale) in (
        ("porous board", _porous_deck(), false),
        ("porous board", _porous_deck(), true),
        ("sealed board", _sealed_deck(), false),
        ("sealed board", _sealed_deck(), true),
    )
        cp = setup(p; use_ale = ale)
        rows = _masked_rows(cp)
        P = cp.jacobian.pattern
        @test all(r -> P[:, r] == (1:size(P, 1) .== r), rows)
        @test all(r -> P[r, :] == (1:size(P, 2) .== r), rows)
        ale || @test cp.jacobian.n_colors < full.jacobian.n_colors
        mid = solve(p; use_ale = ale, saveat = [60.0]).raw_solution.u[end]
        trial = cp.u0 .* (1 .+ 0.03 .* sin.(1:length(cp.u0)))
        stray = copy(trial)
        stray[rows] .= 1e-3 .* (1:length(rows))
        for (state, u) in (("physical", copy(cp.u0)), ("mid-solve", mid), ("trial", trial))
            du = zeros(length(u))
            residual!(du, u, cp.def, 1.0, cp.ws)
            @test all(isfinite, du)
            @test all(iszero, view(du, rows))
            Jd = dense_jacobian(cp.def, cp.ws, u, 1.0)
            @test isempty(missing_entries(Jd, P))
            J = jacobian!(jac_prototype(cp.jacobian), cp.jacobian, u, 1.0)
            @test compare_entries(Matrix(J), Jd; rtol = 1e-12).passed
        end
        # No row reads a masked mass.
        a, b = zeros(length(trial)), zeros(length(trial))
        residual!(a, trial, cp.def, 1.0, cp.ws)
        residual!(b, stray, cp.def, 1.0, cp.ws)
        @test a == b
    end
end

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

@testset "masks allocate nothing, use_ale = $ale, $energy form" for ale in (false, true),
    energy in (:temperature, :enthalpy)

    @test _allocations(setup(_sealed_deck(); use_ale = ale, energy_state = energy)) ==
          (0, 0)
    @test _allocations(setup(_porous_deck(); use_ale = ale, energy_state = energy)) ==
          (0, 0)
end

@testset "a reaction does not run where its reactant is not held" begin
    p = _sealed_deck(limiter = DepletionLimiter(enabled = false))
    cp = setup(p)
    material = cp.def.setup.material
    kernel = find_kernel(ReactionKernel, cp.def.kernels)
    @test kernel.eligible[1, :] == [falses(10); trues(20)]
    ds, c = buffers(cp.ws, cp.def, Float64)
    derive!(ds, cp.u0, cp.def.layout, cp.def.setup)
    topo = cp.def.setup.topology
    ds.T_trial .= 700.0
    unmasked = ReactionKernel(material, kernel.reference)
    contribute!((reset!(c); c), unmasked, ds, topo, material, 0.0)
    # The disabled limiter reacts at zero reactant.
    @test all(!iszero, c.S_energy[1:10])
    contribute!((reset!(c); c), kernel, ds, topo, material, 0.0)
    @test all(iszero, c.S_energy[1:10])
    @test all(iszero, c.S_mass[:, 1:10])
    @test all(!iszero, c.S_energy[11:end])
    sol = solve(p)
    @test sol.retcode === :Success
    @test all(iszero, sol.m[1:3, 1:10, :])
end

# A wet sample on a dry board that holds no gas; the water's activity law is
# singular at zero moisture, where only the vanishing factor tames it.
function _wet_deck()
    wood = SolidComponent(
        :wood,
        ρ = 400.0,
        ρ_intrinsic = 1500.0,
        c = 1500.0,
        k = 0.12,
        λ = 5e-7,
    )
    water = LiquidComponent(:water, ρ = 1000.0, c = 4180.0, k = 0.6)
    vapour = GaseousComponent(:vapour, M = 0.018015, c = 1900.0, k = 0.025)
    board = SolidComponent(:board, ρ = 800.0, c = 1000.0, k = 0.5, λ = 0.0)
    material = Material(
        name = :wet_on_board,
        components = (wood, water, vapour, board),
        reactions = (),
        phase_changes = (
            PhaseChange(
                :moisture,
                :water => :vapour;
                activity = ActivityFunction((X, T) -> 0.02 / X),
                sorbents = (:wood,),
            ),
        ),
    )
    return PyrolysisProblem(
        mesh = _mesh(),
        material = material,
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),)),
        T_initial = z -> 330.0,
        regions = (
            sample = Region(
                cells = z -> !_board_cell(z),
                ξ_initial = (wood = 400.0, water = 40.0, vapour = 0.02),
                components = (:wood, :water, :vapour),
            ),
            board = Region(
                cells = _board_cell,
                ξ_initial = (board = 800.0,),
                components = (:board,),
            ),
        ),
        interfaces = (seal = Contact(:sample, :board; gas = :sealed),),
        tspan = (0.0, 10.0),
    )
end

@testset "a phase change does not run where its liquid is not held" begin
    cp = setup(_wet_deck())
    material = cp.def.setup.material
    kernel = find_kernel(PhaseChangeKernel, cp.def.kernels)
    @test kernel.eligible[1, :] == [falses(10); trues(20)]
    ds, c = buffers(cp.ws, cp.def, Float64)
    derive!(ds, cp.u0, cp.def.layout, cp.def.setup)
    topo = cp.def.setup.topology
    contribute!((reset!(c); c), PhaseChangeKernel(material), ds, topo, material, 0.0)
    @test all(isnan, c.S_energy[1:10])
    @test all(isnan, phase_change_exchange(material, ds, 1))
    contribute!((reset!(c); c), kernel, ds, topo, material, 0.0)
    @test all(iszero, c.S_energy[1:10])
    @test all(iszero, c.S_mass[:, 1:10])
    @test all(isfinite, c.S_energy)
    @test phase_change_exchange(material, ds, 1, kernel.eligible) === (0.0, 0.0)
    sol = solve(_wet_deck())
    @test sol.retcode === :Success
    @test all(isfinite, sol.T)
    @test all(isfinite, sol.extras.evaporation_rate)
end

@testset "held components are closed" begin
    regions(sample, board; ξ = (virgin = 500.0, gas = 1.0)) = (
        sample = Region(cells = z -> !_board_cell(z), ξ_initial = ξ, components = sample),
        board = Region(
            cells = _board_cell,
            ξ_initial = (board = 800.0,),
            components = board,
        ),
    )
    deck(r; interfaces = (seal = Contact(:sample, :board; gas = :sealed),)) =
        () -> PyrolysisProblem(
            mesh = _mesh(),
            material = _material(porous = false),
            bc_set = _bcs(),
            regions = r,
            interfaces = interfaces,
            tspan = (0.0, 1.0),
        )
    @test occursin(
        "a tuple of component names",
        _message(() -> Region(cells = z -> true, components = :virgin)),
    )
    @test occursin(
        "holds :wood, which is not a component",
        _message(deck(regions((:virgin, :char, :gas, :wood), (:board,)))),
    )
    @test occursin(
        "initial concentration of :gas, which it does not hold",
        _message(deck(regions((:virgin, :char), (:board,)))),
    )
    @test occursin(
        "the reactant of reaction :pyrolysis, but not its product :char",
        _message(deck(regions((:virgin, :gas), (:board,)))),
    )
    @test occursin(
        "declare the interface between them sealed",
        _message(deck(regions((:virgin, :char, :gas), (:board,)); interfaces = nothing)),
    )
    @test occursin(
        "declare the interface between them sealed",
        _message(
            deck(
                regions((:virgin, :char, :gas), (:board,));
                interfaces = (joint = Contact(:sample, :board; conductance = 50.0),),
            ),
        ),
    )
    two_gases = Material(
        name = :two_gases,
        components = (
            SolidComponent(
                :s,
                ρ = 500.0,
                ρ_intrinsic = 1500.0,
                c = 1000.0,
                k = 0.2,
                λ = 1e-6,
            ),
            GaseousComponent(:a, M = 0.028, c = 1000.0, k = 0.03),
            GaseousComponent(:b, M = 0.044, c = 900.0, k = 0.02),
        ),
        reactions = (),
    )
    @test occursin(
        "every gas or none",
        _message(
            () -> PyrolysisProblem(
                mesh = _mesh(),
                material = two_gases,
                bc_set = _bcs(),
                regions = (all = Region(cells = z -> true, components = (:s, :a)),),
                tspan = (0.0, 1.0),
            ),
        ),
    )
    wet = _wet_deck()
    @test occursin(
        "without the other",
        _message(
            () -> PyrolysisProblem(
                mesh = _mesh(),
                material = wet.material,
                bc_set = wet.bc_set,
                regions = (
                    all = Region(
                        cells = z -> true,
                        ξ_initial = (wood = 400.0, vapour = 0.02),
                        components = (:wood, :vapour),
                    ),
                ),
                tspan = (0.0, 1.0),
            ),
        ),
    )
end

@testset "decks the masks do not support are refused" begin
    p = _sealed_deck()
    @test_throws r"regions hold different components, which deactivation does not support" setup(
        _porous_deck();
        use_ale = true,
        deactivation = true,
    )
    layers = PyrolysisProblem(
        mesh = uniform_mesh(0.01, 10),
        material = Material(
            name = :layers,
            components = (
                SolidComponent(:a, ρ = 500.0, c = 1000.0, k = 0.2),
                SolidComponent(:b, ρ = 900.0, c = 800.0, k = 0.4),
            ),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4),)),
        regions = (
            lower = Region(
                cells = z -> z < 0.005,
                ξ_initial = (a = 500.0,),
                components = (:a,),
            ),
            upper = Region(
                cells = z -> z > 0.005,
                ξ_initial = (b = 900.0,),
                components = (:b,),
            ),
        ),
        tspan = (0.0, 1.0),
    )
    @test_throws r"regions hold different components, which a prescribed mesh velocity would move over the solid" setup(
        layers;
        use_ale = true,
        correction = PrescribedCorrection((x, t) -> 0.0),
    )
    @test_throws r"external mass sources" setup(
        p;
        sources = VolumetricSources((x, t) -> (0.0, 0.0, 0.0, 0.0), nothing),
    )
    @test_throws r"lagrangian lacks \[11\]" setup(
        _porous_deck();
        use_ale = true,
        correction = EquidistributionCorrection(),
        lagrangian = Int[],
    )
    cp = setup(_porous_deck(); use_ale = true, correction = EquidistributionCorrection())
    @test 11 in cp.def.setup.topology.lagrangian
    cp = setup(p)
    u0 = copy(cp.u0)
    u0[mass_index(cp.def.layout, 1, 3)] = 1e-9
    @test_throws r"does not hold it" integrate(cp; u0)
end
