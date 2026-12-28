using Test
using StaticArrays
using LinearAlgebra: diag, norm
using SparseArrays: SparseMatrixCSC
using LinearSolve: LinearSolve
using OrdinaryDiffEq: OrdinaryDiffEq, DiscreteCallback
using Pyrolysis
using Pyrolysis.Meshes
using Pyrolysis.States
using Pyrolysis.Integration: Integration, setup, integrate, default_policy
using Pyrolysis.Integration: SPLIT_PRODUCTS

# The split linear solve on whole solves of moving meshes, each linear solve read by a
# recorder: against the factorization of the whole matrix, with every matrix factored
# whole, in the statistics of a solution, and under a prescribed mesh velocity.

# The full tier runs unless `PYROLYSIS_TEST_FAST=1`.
_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

# ============================================================================
# The recorder
# ============================================================================

# One linear solve: whether its matrix was fresh, the products and the whole
# factorizations it took, and its solution's own residual.
const _Solve =
    @NamedTuple{fresh::Bool, products::Int, whole_factorizations::Int, residual::Float64}

# A linear solver that hands each solve to the split and records it. The cache is the
# split's own, so a solve binds its tolerances and the unknowns of the mesh to it as to
# the split alone.
struct _Recorder <: LinearSolve.AbstractSparseFactorization
    solver::SplitUMFPACK
    solves::Vector{_Solve}
end
_Recorder(solver) = _Recorder(solver, _Solve[])

LinearSolve.init_cacheval(
    alg::_Recorder,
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
) = LinearSolve.init_cacheval(
    alg.solver,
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

function OrdinaryDiffEq.SciMLBase.solve!(
    cache::LinearSolve.LinearCache,
    alg::_Recorder;
    kwargs...,
)
    fresh, b, split = cache.isfresh, copy(cache.b), cache.cacheval.inner
    products, wholes = split.products, split.wholes
    sol = OrdinaryDiffEq.SciMLBase.solve!(cache, alg.solver; kwargs...)
    push!(
        alg.solves,
        (
            fresh = fresh,
            products = split.products - products,
            whole_factorizations = split.wholes - wholes,
            residual = _own_residual(cache.A, cache.u, b, cache.cacheval.tolerance),
        ),
    )
    return sol
end

# The residual of `W x = b` over the right-hand side, each row in units of its diagonal
# times its tolerance `τ`, or of its tolerance where the diagonal is zero: the split
# solve's units, formed from the integrator's `W`.
function _own_residual(W, x, b, τ)
    d = abs.(diag(W))
    ρ = [inv(iszero(d[i]) ? τ[i] : d[i] * τ[i]) for i in eachindex(b)]
    r, scale = norm(ρ .* (W * x .- b)), norm(ρ .* b)
    return iszero(scale) ? r : r / scale
end

_total(recorder, count) = sum(getfield(s, count) for s in recorder.solves)

# ============================================================================
# The problems
# ============================================================================

_nodes(n, ℓ) = range(0.0, ℓ; length = n + 1)

# Wood that chars and releases a gas.
function _wood()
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
    return Material(name = :wood, components = (wood, char, gas), reactions = (charring,))
end

# An incident flux on a side that radiates and convects to surroundings at 300 K.
_heated(flux = 5e4) =
    RadiativeFluxBC(flux) +
    RadiativeBC(T_inf = 300.0) +
    ConvectiveBC(h = 10.0, T_inf = 300.0)

# Wood on `mesh`, adiabatic on every side `thermal` does not name, its temperature rising
# towards the heated side.
_problem(
    mesh,
    tend;
    thermal = (top = _heated(),),
    symmetry = (),
    T_initial = x -> 600.0 + 2e4 * x[end],
) = PyrolysisProblem(
    mesh = mesh,
    material = _wood(),
    bc_set = BoundaryConditionSet(; thermal, symmetry),
    T_initial = T_initial,
    ξ_initial = [x -> 450.0, x -> 15.0, x -> 0.5],
    tspan = (0.0, tend),
)

_slab(nx, nz; options...) = box_mesh(_nodes(nx, 0.02), _nodes(nz, 0.01); options...)

_slab_problem(nx, nz, tend; options...) = _problem(_slab(nx, nz), tend; options...)

# A slab heated on the half of its top beside the plane x = 0.
_half_heated(nx, nz, tend) = _slab_problem(
    nx,
    nz,
    tend;
    thermal = (top = _heated(AtFace((x, t) -> x[1] < 0.01 ? 5e4 : 0.0)),),
)

# A cylinder in its meridian section, its columns along the axis, heated on its top and
# on its outer radius.
_meridian(nr, nz, tend) = _problem(
    _slab(nr, nz; coordinates = Cylindrical()),
    tend;
    thermal = (top = _heated(), right = RadiativeFluxBC(2e4) + RadiativeBC(T_inf = 300.0)),
    T_initial = x -> 600.0 + 2e4 * x[2] + 5e3 * x[1],
)

# A sector of 60° between two symmetry planes, held on its inner circle and heated on its
# outer one: its columns are rays, along no coordinate axis.
_sector(tend) = _problem(
    sector_mesh(0.01 .+ _nodes(4, 0.01), _nodes(4, π / 3); pinned = (:inner,)),
    tend;
    thermal = (outer = _heated(), inner = ConvectiveBC(h = 15.0, T_inf = 300.0)),
    symmetry = (:start, :stop),
    T_initial = x -> 600.0 + 5e3 * (x[1] + x[2]),
)

_hexahedra(tend) =
    _problem(box_mesh(_nodes(2, 0.02), _nodes(2, 0.02), _nodes(3, 0.01)), tend)

# An inert section whose mesh a prescribed velocity stirs, its options with it: the
# velocity vanishes on the sides and carries the inner nodes to and fro by about a tenth
# of a cell.
_stir(x, t) = 2e-3 * sinpi(x[1] / 0.02) * sinpi(x[2] / 0.01) * cospi(2t) * SVector(1.0, 0.5)
_stirred() = PyrolysisProblem(
    mesh = _slab(4, 8),
    material = Material(
        name = :inert,
        components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
    ),
    bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(2e4),)),
    T_initial = x -> 600.0 + 2e4 * x[2],
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 2.0),
)
const _PRESCRIBED = (; use_ale = true, correction = PrescribedCorrection(_stir))
const _COLUMN = (; use_ale = true, closure = :column)

_solved(cp, solver; options...) =
    integrate(cp; integrator_policy = default_policy(solver), options...)

# ============================================================================
# The bounds of a split solve
# ============================================================================

# The rows of each field of a state: each component's masses, the energy, each
# coordinate of the positions, and the multipliers or each coordinate of the node
# velocities.
function _fields(L)
    cells, nodes, axes = 1:n_cells(L), 1:n_nodes(L), 1:dimension(L)
    return [
        ["mass $j" => [mass_index(L, i, j) for i in cells] for j = 1:n_components(L)]
        "energy" => [energy_index(L, i) for i in cells]
        ["position $k" => [position_index(L, n, k) for n in nodes] for k in axes]
        closure_unknowns(L) === :multipliers ?
        ["multipliers" => [multiplier_index(L, i) for i in cells]] :
        ["velocity $k" => [velocity_index(L, n, k) for n in nodes] for k in axes]
        has_deformation(L) ?
        [
            "deformation gradient" =>
                [deformation_index(L, i, a, b) for i in cells for b in axes for a in axes],
        ] : Pair{String,Vector{Int}}[]
    ]
end

# Every field of the state `sol` ends on, within 1e2 · reltol of its largest magnitude in
# `reference`; the largest of the differences over those magnitudes, and its field.
function _same_end_state(cp, sol, reference)
    u, v = sol.raw_solution.u[end], reference.raw_solution.u[end]
    largest = (0.0, "none")
    for (field, rows) in _fields(cp.def.layout)
        difference, scale = maximum(abs, u[rows] .- v[rows]), maximum(abs, v[rows])
        @test difference <= 1e2 * cp.reltol * scale
        largest = max(largest, (difference / max(scale, floatmin()), field))
    end
    return largest
end

# The steps of two solves, each count within the larger of 20 and 3 % of the reference's.
_same_steps(count, reference) = abs(count - reference) <= max(20, 0.03 * reference)

# A solve the split serves whole against the same solve under the factorization of the
# whole matrix: both reach the end, at the same state and in the same steps within the
# bounds above, no solve takes more than its iteration's products and the check's, none
# factors its matrix whole, and every solution's own residual is within 1e-8 of the
# right-hand side.
function _serves(name, cp, split, recorder, whole)
    a, b = split.statistics, whole.statistics
    @test split.retcode === whole.retcode === :Success
    @test split.t[end] == whole.t[end] == cp.problem.tspan[2]
    @test _same_steps(a.accepted, b.accepted)
    @test _same_steps(a.rejected, b.rejected)
    difference = _same_end_state(cp, split, whole)
    products = maximum(s -> s.products, recorder.solves)
    residual = maximum(s -> s.residual, recorder.solves)
    @test products <= SPLIT_PRODUCTS + 1
    @test a.whole_factorizations == 0
    @test residual <= 1e-8
    @test a.linear_solves == length(recorder.solves)
    @test a.linear_products == _total(recorder, :products)
    @info(
        "the split solve against the whole factorization: $name",
        split = (a.accepted, a.rejected),
        whole = (b.accepted, b.rejected),
        difference,
        solves = a.linear_solves,
        products_per_solve = a.linear_products / a.linear_solves,
        largest_products = products,
        whole_factorizations = a.whole_factorizations,
        residual,
    )
end

# ============================================================================
# Against the factorization of the whole matrix
# ============================================================================

# The decks of the full tier.
const _DECKS =
    _fast() ? () :
    (
        ("a slab of 20 × 10 cells", () -> _slab_problem(20, 10, 20.0), _COLUMN),
        ("a slab of 40 × 20 cells", () -> _slab_problem(40, 20, 20.0), _COLUMN),
        ("a slab heated over half its width", () -> _half_heated(40, 20, 20.0), _COLUMN),
        ("a meridian section", () -> _meridian(20, 10, 20.0), _COLUMN),
        ("a sector", () -> _sector(20.0), _COLUMN),
        (
            "a slab between slip walls, the potential closure",
            () -> _slab_problem(4, 8, 20.0),
            (; use_ale = true, closure = :potential, slip = (:left => 1, :right => 1)),
        ),
        ("a box of hexahedra", () -> _hexahedra(20.0), _COLUMN),
        (
            "a slab that carries the deformation gradient",
            () -> _slab_problem(20, 10, 20.0),
            (; _COLUMN..., deformation = true),
        ),
        (
            "a meridian section that carries the deformation gradient",
            () -> _meridian(20, 10, 20.0),
            (; _COLUMN..., deformation = true),
        ),
    )

function _against_the_whole_factorization(deck, problem, options)
    cp = setup(problem; options...)
    recorder = _Recorder(SplitUMFPACK())
    split = _solved(cp, recorder)
    whole = _solved(cp, StructuredUMFPACK())
    _serves(deck, cp, split, recorder, whole)
end

@testset "the split solve against the whole factorization on moving meshes of two and three dimensions: $(deck)" for (
        deck,
        build,
        options,
    ) in _DECKS

    _against_the_whole_factorization(deck, build(), options)
end

# A solver whose check refuses every solution factors each matrix whole at its first
# solve, and the whole factors serve the matrix's other solves.
function _every_matrix_factored_whole()
    cp = setup(_slab_problem(20, 10, 20.0); _COLUMN...)
    split = _solved(cp, _Recorder(SplitUMFPACK()))
    recorder = _Recorder(SplitUMFPACK(; refuse = true))
    refused = _solved(cp, recorder)
    @test split.retcode === refused.retcode === :Success
    @test split.t[end] == refused.t[end] == 20.0
    matrices = count(s -> s.fresh, recorder.solves)
    @test refused.statistics.whole_factorizations == matrices
    residual = maximum(s -> s.residual, recorder.solves)
    @test residual <= 1e-8
    difference = _same_end_state(cp, refused, split)
    a, b = split.statistics, refused.statistics
    @info(
        "every matrix factored whole",
        split = (a.accepted, a.rejected),
        refused = (b.accepted, b.rejected),
        matrices,
        whole_factorizations = b.whole_factorizations,
        difference,
        residual,
    )
end

@testset "a moving deck whose every W takes the whole factorization ends as the same deck solved by the split" begin
    _fast() || _every_matrix_factored_whole()
end

# ============================================================================
# The statistics
# ============================================================================

# Every solve that finds no whole factors iterates: at least one product of the
# iteration and the check's. A solve that finds them takes none.
function _counts_of_the_split(cp)
    served = _Recorder(SplitUMFPACK())
    s = _solved(cp, served).statistics
    @test s.linear_solves == length(served.solves) > 0
    @test s.linear_products == _total(served, :products)
    @test s.whole_factorizations == _total(served, :whole_factorizations) == 0
    @test all(r -> 2 <= r.products <= SPLIT_PRODUCTS + 1, served.solves)
    @test 2 * s.linear_solves <= s.linear_products

    # With every solution refused each matrix is iterated on once, at its first solve.
    refused = _Recorder(SplitUMFPACK(; refuse = true))
    s = _solved(cp, refused).statistics
    @test s.linear_solves == length(refused.solves) > 0
    @test s.linear_products == _total(refused, :products)
    @test s.whole_factorizations == _total(refused, :whole_factorizations)
    @test s.whole_factorizations == count(r -> r.fresh, refused.solves) > 0
    @test all(
        r -> r.fresh ? 2 <= r.products <= SPLIT_PRODUCTS + 1 : iszero(r.products),
        refused.solves,
    )
    @test 2 * s.whole_factorizations <= s.linear_products
end

function _no_counts(cp, policy, solver)
    sol = integrate(cp; integrator_policy = policy)
    @test sol.retcode === :Success
    @test sol.raw_solution.alg.linsolve isa solver
    @test sol.statistics.linear_solves > 0
    @test sol.statistics.linear_products == 0
    @test sol.statistics.whole_factorizations == 0
end

@testset "a solution's statistics count the split solve's products and its whole factorizations, and nothing elsewhere" begin
    slab = setup(_slab_problem(6, 5, 1.0); _COLUMN...)
    _counts_of_the_split(slab)
    _no_counts(slab, default_policy(StructuredUMFPACK()), StructuredUMFPACK)
    line = setup(_problem(uniform_mesh(0.01, 5), 1.0); use_ale = true)
    _no_counts(line, default_policy(), StructuredKLU)
    _no_counts(setup(_slab_problem(6, 5, 1.0)), default_policy(), StructuredUMFPACK)
    _no_counts(setup(_stirred(); _PRESCRIBED...), default_policy(), StructuredUMFPACK)
end

# ============================================================================
# The deformation gradient
# ============================================================================

# A cell's deformation gradient follows its nodes' velocities and nothing of the
# physics reads it: its unknowns are the mesh's, whose rows the split solves exactly at
# every product, so that the gradient follows the node positions to round-off whatever
# the tolerance the iteration stops at.
function _deformation_in_the_mesh_block(problem)
    plain = setup(problem; _COLUMN...).def.layout
    cp = setup(problem; _COLUMN..., deformation = true)
    L = cp.def.layout
    D, cells = dimension(L), 1:n_cells(L)
    mesh = Integration._mesh_unknowns(L)
    carried = [deformation_index(L, i, a, b) for i in cells for b = 1:D for a = 1:D]
    @test all(mesh[carried])
    @test count(mesh) == count(Integration._mesh_unknowns(plain)) + D^2 * n_cells(L)
    @test !any(mesh[[energy_index(L, i) for i in cells]])
    @test !any(mesh[[mass_index(L, i, j) for i in cells for j = 1:n_components(L)]])
    bound = Ref{Any}(nothing)
    reader = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> (bound[] = Integration._structured_cache(integrator.cache));
        save_positions = (false, false),
    )
    sol = integrate(cp; callback = reader)
    @test sol.retcode === :Success
    @test sol.raw_solution.alg.linsolve isa SplitUMFPACK
    @test bound[].inner.mesh == mesh
    @test sol.statistics.whole_factorizations == 0
end

@testset "the split solve holds the cells' deformation gradients with the mesh's unknowns: $(name)" for (
    name,
    problem,
) in (
    ("a slab", _slab_problem(6, 5, 1.0)),
    ("a meridian section", _meridian(6, 5, 1.0)),
)

    _deformation_in_the_mesh_block(problem)
end

# ============================================================================
# Under a prescribed mesh velocity
# ============================================================================

# Under a prescribed mesh velocity the node velocities are unknowns, and the mesh's block
# holds them with the positions.
@testset "a split solve named under a prescribed mesh velocity meets the bounds of a moving deck, the node velocities in the mesh's block" begin
    cp = setup(_stirred(); _PRESCRIBED...)
    whole = integrate(cp)
    @test whole.raw_solution.alg.linsolve isa StructuredUMFPACK
    recorder = _Recorder(SplitUMFPACK())
    bound = Ref{Any}(nothing)
    reader = DiscreteCallback(
        (u, t, integrator) -> true,
        integrator -> (bound[] = Integration._structured_cache(integrator.cache));
        save_positions = (false, false),
    )
    split = _solved(cp, recorder; callback = reader)
    _serves("a section under a prescribed mesh velocity", cp, split, recorder, whole)
    L = cp.def.layout
    mesh = bound[].inner.mesh
    @test mesh == Integration._mesh_unknowns(L)
    @test count(mesh) == 2 * dimension(L) * n_nodes(L)
end
