using Test
using Pyrolysis

# The Douglas fir section of `examples/douglas_fir_deck.jl` (fourteen components,
# five reactions, the two-way phase change of the bound water), 5 cm wide and
# 12 mm deep on 20 × 10 cells, both sides open to the ambient air, the grain
# along the section: on a fixed mesh over its first minute in the inventory form,
# and on a mesh that moves with the solid over its first second in both forms,
# through `solve`. Along the grain the sides draw air in while they vent, and the
# pore pressure falls below the ambient one under the drying front. What solves or
# sets a section up runs in the full tier only: the pull-request workflow sets
# `PYROLYSIS_TEST_FAST=1`. Each figure beside a check is this deck's.
include(joinpath(@__DIR__, "..", "..", "examples", "douglas_fir_deck.jl"))

using Pyrolysis.Integration:
    Integration,
    setup,
    CORNER_FRACTION_LIMIT,
    DROPPED_CONDUCTANCE_LIMIT,
    ROW_ALTERNATION_LIMIT
using Pyrolysis.Closures: PotentialClosure
using Pyrolysis.Meshes: is_fixed
using Pyrolysis.Materials: n_components
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian: jacobian!, jac_prototype

_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# Allocations of one residual and one colored Jacobian after a first call,
# measured inside a function.
function _allocations(cp)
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

# The section as its long runs set it up: a fixed mesh and a pressure tolerance
# of 10 Pa. Its faces are K-orthogonal, so its pattern is of reach 1, and its
# cells form a lattice: the tiling takes five colors of cells, each with a
# column color for the energy and one for each component. After a first call
# one residual and one colored Jacobian allocate nothing.
function _section_colors_and_allocations(energy)
    problem = douglas_fir_section(20, 10; grain = true)
    cp = setup(problem; use_ale = false, pressure_tolerance = 10.0, energy_state = energy)
    @test cp.jacobian.n_colors == 5 * (n_components(problem.material) + 1)
    @test _allocations(cp) == (0, 0)
end

if !_fast()
    @testset "the Douglas fir section's Jacobian takes five colors a cell and allocates nothing, as does its residual: $(energy) form" for energy in
                                                                                                                                           (
        :temperature,
        :enthalpy,
    )
        _section_colors_and_allocations(energy)
    end

    @testset "the Douglas fir section open at both sides with the grain along it, a minute in the inventory form" begin
        rec = ConservationRecorder()
        sol = solve(
            douglas_fir_section(20, 10; grain = true);
            DOUGLAS_FIR_SOLVE...,
            use_ale = false,
            energy_state = :enthalpy,
            callback = rec,
        )
        @test sol.retcode === :Success                       # 488 accepted, 25 rejected
        @test sol.statistics.domain_rejections == 0
        @test sol.statistics.transport_rejections == 0
        # Every surface solve, at every saved time, converged to its root's
        # tolerance on each tag
        for (tag, b) in sol.gas.boundary
            @test all(<=(2e-12), b.residual)                 # sides 1.97e-12, top 1.55e-12
        end
        audit = conservation_audit(sol, rec)
        @test abs(audit.mass.relative) <= 1e-6               # 4.2e-15
        @test abs(audit.energy.relative) <= 1e-6             # 1.7e-15
        species = gas_species_audit(sol, rec).species
        @test all(s -> abs(s.relative) <= 1e-6, species)     # 2.9e-11 at most
        # The faces' K-orthogonality defect at every saved time, and the share of the
        # conductance along the grain that their two-point flux leaves out: round-off
        @test all(<=(1e-12), sol.gas.orthogonality)          # 1.5e-13 rad
        @test all(<=(1e-12), sol.gas.dropped_conductance)    # 1.6e-14
    end
end

# ============================================================================
# The section built to move with its solid
# ============================================================================

# Two values equal through every field: a structure where its type and each field are
# equal, an array or a table where each entry is, and what has no fields by `isequal`,
# since a mixing rule that takes no length holds `NaN` for it.
_dfm_equal(a, b) = typeof(a) === typeof(b) && _dfm_same(a, b)
_dfm_same(a::AbstractArray, b) = axes(a) == axes(b) && all(map(_dfm_equal, a, b))
_dfm_same(a::AbstractDict, b) =
    keys(a) == keys(b) && all(k -> _dfm_equal(a[k], b[k]), keys(a))
_dfm_same(a, b) =
    fieldcount(typeof(a)) == 0 ? isequal(a, b) :
    all(k -> _dfm_equal(getfield(a, k), getfield(b, k)), 1:fieldcount(typeof(a)))

# The names of the fields in which two structures of one type differ.
_dfm_differing(a, b) = [
    name for
    name in fieldnames(typeof(a)) if !_dfm_equal(getfield(a, name), getfield(b, name))
]

# The section 5 cm wide and 12 mm deep on 20 × 10 equal cells, held at every node.
_dfm_fixed_mesh() = box_mesh(
    collect(range(0.0, 0.05; length = 21)),
    collect(range(0.0, 0.012; length = 11));
    fixed = true,
)

# The mesh of a section that does not ask to move is that fixed mesh in every field, and
# its problem the one that names `fixed = true`. The section built to move differs from it
# in the nodes its mesh holds alone: the 21 of the bottom, where the columns through the
# depth start.
function _dfm_builder(sides, grain)
    unasked = douglas_fir_section(20, 10; sides, grain)
    fixed = douglas_fir_section(20, 10; sides, grain, fixed = true)
    moving = douglas_fir_section(20, 10; sides, grain, fixed = false)
    mesh = _dfm_fixed_mesh()
    @test _dfm_differing(unasked.mesh, mesh) == []
    @test _dfm_differing(unasked.mesh.topology, mesh.topology) == []
    @test _dfm_differing(unasked, fixed) == []
    @test is_fixed(unasked.mesh.topology)
    @test _dfm_differing(moving, fixed) == [:mesh]
    @test moving.mesh.positions == mesh.positions
    @test _dfm_differing(moving.mesh.topology, mesh.topology) == [:pinned]
    topo = moving.mesh.topology
    @test !is_fixed(topo)
    @test topo.columns == 2
    @test topo.pinned == findall(x -> x[2] == 0, moving.mesh.positions)
    @test length(topo.pinned) == 21
    return moving
end

@testset "the Douglas fir section's mesh is fixed unless it is asked to move, and then moves along its depth with its bottom held: grain $(grain)" for grain in
                                                                                                                                                       (
    false,
    true,
)
    open = _dfm_builder(:open, grain)
    sealed = _dfm_builder(:sealed, grain)
    # Sealing the sides changes their conditions and nothing else.
    @test _dfm_differing(sealed, open) == [:bc_set]
    for kind in (:thermal, :mass)
        shut, vented = getfield(sealed.bc_set, kind), getfield(open.bc_set, kind)
        @test keys(shut) == keys(vented)
        @test all(tag -> _dfm_equal(shut[tag], vented[tag]), (:top, :bottom))
        @test !any(tag -> _dfm_equal(shut[tag], vented[tag]), (:left, :right))
    end
end

# The section as its long runs on a moving mesh set it up. No closure is named: the mesh
# declares its columns, so every node keeps to its own, and the nodes of the bottom are at
# rest.
function _dfm_set_up(nx, ny; kwargs...)
    problem = douglas_fir_section(nx, ny; grain = true, fixed = false)
    return setup(problem; use_ale = true, pressure_tolerance = 10.0, kwargs...)
end

# The widest row of the moving mesh's pattern, of reach 2, holds the energies and the
# components of the thirteen cells within two cells of its own and the heights of their
# twenty-four nodes; a node's position across its column is held, and out of the pattern.
# The tiling takes as many colors. After a first call one residual and one colored
# Jacobian allocate nothing.
function _dfm_colors_and_allocations(energy)
    cp = _dfm_set_up(20, 10; energy_state = energy)
    positions = cp.problem.mesh.positions
    @test cp.def.closure isa PotentialClosure{BitVector}
    @test cp.def.closure.free == [k == 2 && x[2] > 0 for x in positions for k = 1:2]
    @test cp.jacobian.n_colors == 13 * (n_components(cp.problem.material) + 1) + 24
    @test _allocations(cp) == (0, 0)
end

# The section over its first second in each energy form under the conservation recorder,
# solved once a form.
const _dfm_FIRST_SECOND = Dict{Symbol,Any}()
_dfm_first_second(energy) = get!(_dfm_FIRST_SECOND, energy) do
    rec = ConservationRecorder()
    sol = solve(
        douglas_fir_section(20, 10; grain = true, fixed = false, t_end = 1.0);
        DOUGLAS_FIR_SOLVE...,
        use_ale = true,
        pressure_tolerance = 10.0,
        energy_state = energy,
        callback = rec,
    )
    (; sol, rec)
end

# The solve reaches its end on the split linear solve alone, no matrix factored whole, and
# at every output time the mesh is within each limit that would end it.
function _dfm_reaches_its_end(energy)
    (; sol) = _dfm_first_second(energy)
    @test sol.retcode === :Success                           # 25 accepted, 0 rejected
    @test sol.outcome === :none
    @test sol.t[end] == 1.0
    @test sol.raw_solution.alg.linsolve isa SplitUMFPACK
    @test sol.statistics.whole_factorizations == 0
    @test sol.statistics.linear_products > 0
    @test size(sol.columns.thickness) == (21, length(sol.t))
    dropped, alternation, corner =
        sol.gas.dropped_conductance, sol.extras.row_alternation, sol.extras.corner_fraction
    @test length(dropped) == length(alternation) == length(corner) == length(sol.t)
    @test all(<(DROPPED_CONDUCTANCE_LIMIT), dropped)
    @test all(<(ROW_ALTERNATION_LIMIT), alternation)
    @test all(>(CORNER_FRACTION_LIMIT), corner)
end

# The recorder's ledgers of the same solve in the inventory form, held to the fixed
# section's bounds: they close to what its linear solves leave of each step. The
# temperature form's defects are the integrator's, as the fixed section's are over the same
# second, and are not asserted: mass 1.1e-5, energy 1.5e-7, a gas up to 3.5e-5. The first
# second makes gas of the first pyrolysis step alone: of the four that follow it makes less
# than 1e-29 kg each, where the solve holds the mass of a gas in a cell to 2e-11 kg or
# more, so their defects are held to the mass that crosses the boundary.
function _dfm_ledgers()
    (; sol, rec) = _dfm_first_second(:enthalpy)
    @test rec.steps == sol.statistics.accepted
    audit = conservation_audit(sol, rec)
    species = gas_species_audit(sol, rec).species
    later = (:DF_gas2, :DF_gas3, :DF_gas4, :DF_gas5)
    # Gas leaves, and heat enters: the ledgers have what to balance.
    @test audit.mass.inflow < 0
    @test audit.energy.inflow > 0
    @test abs(audit.mass.relative) <= 1e-6                   # 3.1e-9
    @test abs(audit.energy.relative) <= 1e-6                 # 1.4e-12
    for (name, s) in pairs(species)
        name in later && continue
        @test s.escape > 0
        @test abs(s.relative) <= 1e-6                        # 3.4e-9 at most
    end
    for name in later
        @test species[name].production < 1e-29
        @test abs(species[name].defect) <= 1e-6 * abs(audit.mass.inflow)
    end
end

# The section at 100 × 50 cells, 0.24 mm deep each, starts under the deck's
# `min_thickness` of 0.5 mm, which on a mesh with columns is the least length of a column,
# 12 mm here: the refusal the solve makes at its start, on what it reads there. Read as
# the thinnest cell's the same bound would refuse it.
function _dfm_thin_cells_start()
    cp = _dfm_set_up(100, 50)
    layout, topo = cp.def.layout, cp.def.setup.topology
    (; min_thickness) = DOUGLAS_FIR_SOLVE
    ends = Integration._column_ends(cp, topo)
    refuse(ends...) =
        Integration._refuse_thin_start(cp.u0, layout, topo, min_thickness, ends...)
    @test Integration.thinnest_cell(cp.u0, layout, topo)[1] < min_thickness
    @test_throws "not more than min_thickness = 0.0005 m" refuse(nothing)
    @test refuse(ends...) === nothing
end

if !_fast()
    @testset "the Douglas fir section moving: its Jacobian takes the widest row's colors and allocates nothing, as does its residual: $(energy) form" for energy in
                                                                                                                                                          (
        :temperature,
        :enthalpy,
    )
        _dfm_colors_and_allocations(energy)
    end

    @testset "the Douglas fir section moving over its first second, open at both sides with the grain along it: $(energy) form" for energy in
                                                                                                                                    (
        :temperature,
        :enthalpy,
    )
        _dfm_reaches_its_end(energy)
    end

    @testset "the Douglas fir section moving keeps its mass, energy and species over its first second, in the inventory form" begin
        _dfm_ledgers()
    end

    @testset "the Douglas fir section moving at 100 × 50 starts under its min_thickness of 0.5 mm" begin
        _dfm_thin_cells_start()
    end
end


# The moving run of `scripts/timing/douglas_fir_section_run.jl`, which the section's
# long runs are made with: its recorder and its observer change no bit of the solve and
# read what the solve and its solution hold, and its assertions fail on a record that
# breaks them. One run of 3 s at 20 × 10 cells and one plain solve of the same deck
# serve every testset but the unit costs', which makes the run once more. In the full
# tier only.
import LinearSolve
using SparseArrays: SparseMatrixCSC, sparse
using LinearAlgebra: norm
using Pyrolysis.Integration: SciMLBase, SplitUMFPACK
using Pyrolysis.Kernels: ThermalBoundaryKernel, find_kernel
using Pyrolysis.States: is_moving

_dfr_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

_dfr_fast() || @eval module _dfr_runner
include(joinpath(@__DIR__, "..", "..", "scripts", "timing", "douglas_fir_section_run.jl"))
end

# The runner's moving run and the lines it prints, and the plain solve, its call the
# deck's own: made once.
const _dfr_RUNS = Ref{Any}(nothing)
function _dfr_runs()
    _dfr_RUNS[] === nothing || return _dfr_RUNS[]
    path = tempname()
    moving = open(path, "w") do io
        redirect_stdout(io) do
            _dfr_runner.moving_run(_dfr_runner.arguments(["20", "10", "3", "10", "--moving"]))
        end
    end
    plain = solve(
        douglas_fir_section(20, 10; grain = true, fixed = false, t_end = 3.0);
        DOUGLAS_FIR_SOLVE...,
        use_ale = true,
        pressure_tolerance = 10.0,
    )
    return _dfr_RUNS[] = (; moving, lines = readlines(path), plain)
end

function _dfr_recorded_is_plain()
    (; moving, plain) = _dfr_runs()
    recorded = moving.sol
    @test reinterpret(UInt64, recorded.raw_solution.u[end]) ==
          reinterpret(UInt64, plain.raw_solution.u[end])
    @test recorded.statistics.accepted == plain.statistics.accepted       # 47
    @test recorded.statistics.rejected == plain.statistics.rejected       # 1
    @test isequal(recorded.t, plain.t)
    @test isequal(recorded.columns, plain.columns)
    @test isequal(recorded.extras.row_tilt, plain.extras.row_tilt)
    @test isequal(recorded.extras.row_alternation, plain.extras.row_alternation)
    @test isequal(recorded.extras.corner_fraction, plain.extras.corner_fraction)
    @test isequal(recorded.gas.dropped_conductance, plain.gas.dropped_conductance)
end

# A linear solver that returns `x` whatever the system, on the split solve's cache with
# `union` for the matrix it factors and `τ` for its rows' tolerances.
struct _dfr_HandSolve <: LinearSolve.AbstractSparseFactorization
    x::Vector{Float64}
    union::SparseMatrixCSC{Float64,Int}
    τ::Vector{Float64}
end
function LinearSolve.init_cacheval(
    alg::_dfr_HandSolve,
    A::SparseMatrixCSC{Float64,Int},
    b,
    u,
    Pl,
    Pr,
    maxiters::Int,
    abstol,
    reltol,
    verbose::Union{Bool,LinearSolve.LinearVerbosity},
    assumptions::LinearSolve.OperatorAssumptions,
)
    c = LinearSolve.init_cacheval(
        SplitUMFPACK(),
        A,
        b,
        u,
        Pl,
        Pr,
        maxiters,
        abstol,
        reltol,
        verbose,
        assumptions,
    )
    c.union, c.tolerance = alg.union, alg.τ
    return c
end
function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::_dfr_HandSolve; kwargs...)
    copyto!(cache.u, alg.x)
    cache.isfresh = false
    return SciMLBase.build_linear_solution(
        alg,
        cache.u,
        nothing,
        cache;
        retcode = SciMLBase.ReturnCode.Success,
    )
end

# `W x₀ = b` with `x₀ = (1, 2, -1)` and `b = (6, -3, -6)`, of norm 9, and the solution
# `x₀ + δ (1, 0, -1)`, whose residual is `δ (4, 1, -8)`: of the size of `δ b`. With the
# rows' scales `ρ = 1/(|Wᵢᵢ| τᵢ) = (1/2, 4, 4)` the right-hand side is `(3, -12, -24)`,
# of norm 27, and the residual `δ (2, 4, -32)`. Every term is a sum of powers of two, so
# both figures are exact but for one root and one quotient.
function _dfr_residuals_by_hand()
    δ = 2.0^-20
    W = sparse([4.0 1.0 0.0; 2.0 -2.0 1.0; 0.0 1.0 8.0])
    b = [6.0, -3.0, -6.0]
    x = [1.0, 2.0, -1.0] + δ * [1.0, 0.0, -1.0]
    τ = [0.5, 0.125, 0.03125]
    # The matrix the solve factors in the place of `W`, without the entry (1, 2)
    union = sparse([4.0 0.0 0.0; 2.0 -2.0 1.0; 0.0 1.0 8.0])

    record = _dfr_runner.RunRecord()
    record.t = 2.5
    solver = _dfr_runner.RecordedSolve(_dfr_HandSolve(x, union, τ), record)
    cache = SciMLBase.init(LinearSolve.LinearProblem(W, b), solver)
    @test SciMLBase.solve!(cache).u == x
    SciMLBase.solve!(cache)
    @test [r.t for r in record.solves] == [2.5, 2.5]
    @test [r.fresh for r in record.solves] == [true, false]
    for r in record.solves
        @test r.plain == δ
        @test r.own == δ * (sqrt(2.0^2 + 4.0^2 + 32.0^2) / 27)
    end
    # Against the union the same solution is off by the entry left out
    @test norm(union * x - b) / norm(b) > 0.2

    # Tolerances of one while none are bound, and over the tolerance alone on a row
    # whose diagonal entry is zero: scales (1/4, 1, 1/8), so a right-hand side
    # (3/2, 1, -3/4) and a residual δ (1, 1, -1)
    hollow = sparse([4.0 1.0 0.0; 2.0 0.0 1.0; 0.0 1.0 8.0])
    c = hollow * [1.0, 2.0, -1.0]
    r = _dfr_runner.relative_residuals(hollow, x, c, Float64[])
    @test c == [6.0, 1.0, -6.0]
    @test r.own == δ * (sqrt(1.0^2 + 1.0^2 + 1.0^2) / sqrt(1.5^2 + 1.0^2 + 0.75^2))
end

function _dfr_one_record_per_step()
    (; moving) = _dfr_runs()
    times = [step.t for step in moving.record.steps]
    @test length(times) == moving.sol.statistics.accepted
    @test issorted(times; lt = <=)
    @test last(times) == last(moving.sol.t) == 3.0
end

function _dfr_observer_is_the_solutions()
    (; moving) = _dfr_runs()
    step, sol = last(moving.record.steps), moving.sol
    tilt = sol.extras.row_tilt[end]
    @test abs(step.tilt - tilt) <= 1e-12 * max(tilt, 1e-3)
    dropped = sol.gas.dropped_conductance[end]
    @test abs(step.dropped - dropped) <= 1e-12 * dropped
    corner = sol.extras.corner_fraction[end]
    @test abs(step.corner - corner) <= 1e-12 * corner
    @test abs(step.alternation - sol.extras.row_alternation[end]) <= 1e-12
end

# A reading of another state, the start, leaves the solve's workspace as its last
# evaluation wrote it: the derived state, the temperatures an inversion of the enthalpy
# starts from and the boundary faces' surface states.
function _dfr_observer_writes_nothing()
    (; moving) = _dfr_runs()
    cp = moving.cp
    states = find_kernel(ThermalBoundaryKernel, cp.def.kernels).states
    fields(s) = [getfield(s, name) for name in fieldnames(typeof(s))]
    held() = (;
        arrays = [copy(a) for a in fields(cp.ws.derived) if a isa Array],
        warm = copy(cp.ws.T_warm),
        normals = copy(cp.ws.derived.geometry.face_normal),
        surface = [fields(s) for s in states],
    )
    before = held()
    step = _dfr_runner.step_reader(cp)((; u = cp.u0, t = 0.0, dt = 0.0))
    @test step.tilt == 0 && step.t == 0
    @test isequal(held(), before)
end

function _dfr_keywords()
    prepared, _ =
        _dfr_runner.keywords(_dfr_runner.arguments(["20", "10", "3", "10", "--moving"]))
    @test get(prepared, :use_ale, nothing) === true
    @test get(prepared, :pressure_tolerance, nothing) === 10.0
    (; moving, lines) = _dfr_runs()
    @test moving.prepared === (;
        abstol = 1e-9,
        reltol = 1e-7,
        radiation_model = SURFACE_ABSORPTION,
        use_ale = true,
        pressure_tolerance = 10.0,
    )
    @test moving.stepping === (; dtmin = 1e-14, min_thickness = 0.5e-3)
    @test "keywords of setup: $(moving.prepared)" in lines
    @test "keywords of integrate: $(moving.stepping)" in lines
    @test is_moving(moving.cp.def.layout)
    @test moving.solver isa SplitUMFPACK
    @test moving.sol.raw_solution.alg.linsolve.inner === moving.solver
    @test "linear solver: SplitUMFPACK" in lines
end

function _dfr_run_meets_its_assertions()
    (; moving, lines) = _dfr_runs()
    @test moving.code == 0
    @test count(contains("] MARK "), lines) == 2                         # 1 s and the end
    @test !any(contains("FAILED"), lines)
    @test contains(last(lines), "] END ") && endswith(last(lines), " checks=PASS")
    @test all(r -> 0 < r.plain < 1e-8, moving.record.solves)             # at most 9.5e-10
end

# Takes the resident peak of the process above `peak_kB` by a block that is touched
# whole, and returns the peak read while the block is held.
function _dfr_raise_peak(peak_kB)
    short_kB = max(peak_kB - _dfr_runner.status_kB("VmRSS"), 0)
    block = ones(UInt8, 1024 * (short_kB + 65536))
    return GC.@preserve block _dfr_runner.status_kB("VmHWM")
end

# The run with the unit costs in its two halves, the solve with the readings made as it
# returns and what is measured and printed after it. Between them the resident peak is
# taken above the solve's, so that a peak read later than the solve's return is another
# figure.
function _dfr_unit_costs()
    (; moving) = _dfr_runs()
    a = _dfr_runner.arguments(["20", "10", "3", "10", "--moving", "--unit-costs"])
    path = tempname()
    run, raised_kB, code = open(path, "w") do io
        redirect_stdout(io) do
            run = _dfr_runner.solve_moving(a)
            raised_kB = _dfr_raise_peak(run.peak_kB)
            return run, raised_kB, _dfr_runner.report_moving(run)
        end
    end
    lines = readlines(path)
    @test code == 0
    @test contains(last(lines), "] END ") && endswith(last(lines), " checks=PASS")

    # The solve is the one without them
    for count in (:accepted, :rejected, :linear_solves, :linear_products)
        @test getfield(run.sol.statistics, count) == getfield(moving.sol.statistics, count)
    end
    for figure in (:plain, :own)
        with, without = [[r[figure] for r in q.record.solves] for q in (run, moving)]
        @test maximum(with) == maximum(without)
    end

    # The peak of the last line is the solve's
    words =
        [split(word, '='; limit = 2) for word in split(last(lines)) if contains(word, '=')]
    ended = Dict(String(key) => String(value) for (key, value) in words)
    @test run.peak_kB < raised_kB
    @test run.peak_kB < _dfr_runner.status_kB("VmHWM")
    @test ended["VmHWM_at_solve_end_kB"] == string(run.peak_kB)

    @test "residual! allocation at the last state: 0 B" in lines
    @test "jacobian! allocation at the last state: 0 B" in lines
    for label in (
        "bytes held in all",
        "setup, compiled",
        "residual!",
        "jacobian!",
        "factorization, the physics' block",
        "analysis and factorization, the mesh's block",
        "product with the union",
    )
        @test count(startswith(label * ": "), lines) == 1
    end
end

# Records of a run of six solves over two intervals, each broken in one place.
function _dfr_unmet_by_hand()
    solves(plain) = [(; plain = p, own = p) for p in plain]
    marks = [
        (; name = "the start", solves = 0, attempts = 0),
        (; name = "the mark 1 s", solves = 3, attempts = 2),
        (; name = "the end", solves = 6, attempts = 4),
    ]
    clean = [3e-10, 0.0, 8e-10, 2e-10, 5e-10, 4e-10]
    unmet = _dfr_runner.unmet
    @test isempty(unmet(solves(clean), marks, 6))

    @test contains(only(unmet(solves([clean[1:5]; 2e-8]), marks, 6)), "is not below 1.0e-8")
    @test contains(only(unmet(solves([clean[1:5]; NaN]), marks, 6)), "1 of 6 linear solves")
    @test contains(only(unmet(solves(clean), marks, 7)), "holds 6 linear solves")

    blind = [clean[1:3]; zeros(3)]
    @test maximum(blind) > 0
    @test contains(only(unmet(solves(blind), marks, 6)), "from the mark 1 s to the end")
    # An interval in which no step was attempted holds no solve to read, and the
    # solver's own figure decides nothing
    still = [marks[1:2]; (; name = "the end", solves = 3, attempts = 2)]
    @test isempty(unmet(solves(clean[1:3]), still, 3))
    @test isempty(
        unmet(
            [(; plain = 1e-9, own = 2e-8)],
            [marks[1], (; name = "the end", solves = 1, attempts = 1)],
            1,
        ),
    )
end

if !_dfr_fast()
    @testset "the runner's moving run of the Douglas fir section is a plain solve in every bit" begin
        _dfr_recorded_is_plain()
    end

    @testset "the runner's recorder reads the residual of the solution returned, against the matrix of the solve" begin
        _dfr_residuals_by_hand()
    end

    @testset "the runner's observer reads every accepted step once, in order of time" begin
        _dfr_one_record_per_step()
    end

    @testset "the runner's observer reads what the solution reports" begin
        _dfr_observer_is_the_solutions()
    end

    @testset "the runner's observer writes nothing the solve reads" begin
        _dfr_observer_writes_nothing()
    end

    @testset "the runner's moving run moves the mesh, at the pressure tolerance given, with the mesh's own linear solver" begin
        _dfr_keywords()
    end

    @testset "the runner's moving run meets its four assertions" begin
        _dfr_run_meets_its_assertions()
    end

    @testset "the runner's unit costs come after its solve and its peak, and change nothing of either" begin
        _dfr_unit_costs()
    end

    @testset "each assertion of the runner's moving run fails on a record that breaks it" begin
        _dfr_unmet_by_hand()
    end
end
