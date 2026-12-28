# ============================================================================
# The linear solve of the integrator's W
# ============================================================================

const KLU = LinearSolve.KLU
const UMFPACK = SparseArrays.UMFPACK
const LibSuiteSparse = SparseArrays.LibSuiteSparse

# The places of the diagonal entries of `mass`'s nonzero rows in `J`'s stored values.
function _locate_diagonal!(mass::LumpedMass, J::SparseMatrixCSC)
    rows = rowvals(J)
    for i in eachindex(mass.diagonal)
        iszero(mass.diagonal[i]) && continue
        range = nzrange(J, i)
        push!(mass.shifted, range[searchsortedfirst(view(rows, range), i)])
    end
    return mass
end

function OrdinaryDiffEqDifferentiation.jacobian2W!(
    W::SparseMatrixCSC{Float64,Int},
    M::Diagonal{Float64,LumpedMass},
    dtgamma::Number,
    J::SparseMatrixCSC{Float64,Int},
)
    mass = M.diag
    isempty(mass.shifted) && _locate_diagonal!(mass, J)
    values = nonzeros(W)
    copyto!(values, nonzeros(J))
    rows = rowvals(J)
    shift = inv(dtgamma)
    @inbounds for k in mass.shifted
        values[k] -= mass.diagonal[rows[k]] * shift
    end
    return nothing
end

"""
	StructuredKLU(inner = KLUFactorization(check_pattern = false))

KLU for the integrator's `W = J − M/(γΔt)` on the entries of `W` that have
counted at some step of the solve. `W` has the structure of the Jacobian's
prototype, which holds every entry the residual's connectivity allows, most of
which are zero at any one step, and KLU factors a stored zero like any other
entry, so factoring `W` on that structure carries the fill of entries that
never matter.

The cache keeps the union of the prototype's entries that have counted in this
solve, with the diagonal, and copies each fresh `W` into a matrix of that
structure, where the inner KLU refactors it numerically. An entry outside the
union that counts grows it, and the grown structure is factored afresh, pivots
included, on the solve's one ordering: AMD of the prototype's pattern, taken
once, with KLU's block triangular form of each union. The ordering is symmetric
and the union holds the diagonal, so it suits every union, and nothing is ordered
again as the union grows. The union only grows, so its size alone tells the inner
KLU that the structure changed, and the growths stop once every entry that counts
has appeared. `W` holds the prototype's structure, which the integrator hands
`init` as an all-ones `W`, or part of it: for a mass matrix without a method of its
own the integrator forms `W` by a sparse broadcast that stores only the entries
that compute to nonzero. An entry outside the prototype is an error.

Every nonzero counts until `integrate` binds the solve's per-row `abstol` `τ`.
From then on an entry stays out while `|w_ij| τ_j ≤ ε |w_ii| τ_i`, with `ε` the
machine epsilon. To first order such an entry moves unknown `i` by at most
`ε |x_j|/τ_j` of its tolerance; the row's scale cancels and the tolerances carry
the unknowns' units, so the test depends on the units of neither. A growth takes
in every entry above a thousandth of that bar, so that an entry on its way up
does not grow the union at every step.
"""
struct StructuredKLU <: LinearSolve.AbstractSparseFactorization
    inner::KLUFactorization
end

StructuredKLU() = StructuredKLU(KLUFactorization(check_pattern = false))

"""
	StructuredUMFPACK()

UMFPACK, the multifrontal LU of SuiteSparse, for the integrator's `W` on the
entries of `W` that have counted at some step of the solve: the union of
[`StructuredKLU`](@ref), with its tolerance rule, in front of SparseArrays'
UMFPACK. Each grown union is analysed and factored afresh, its columns ordered by
AMD of its own pattern under UMFPACK's symmetric strategy, which orders the rows as
the columns and pivots on the diagonal where it can (the union holds the diagonal);
a `W` within the union is factored numerically on the union's analysis, pivots
chosen afresh. The factors a growth or a factorization supersedes are freed at
once. Each analysis and factorization runs the process's BLAS on one thread and
restores the count it found, so that the factors' last bits do not depend on that
count.
"""
struct StructuredUMFPACK <: LinearSolve.AbstractSparseFactorization end

# The prototype's structure: a copy of the structure of the matrix the solve is
# built on, whose stored values hold those of a `W` that holds part of it, spread
# over it, or, under a split solve that shares it, that matrix itself, the
# integrator's `W`; which of its entries are in the union; the ordering
# of every factorization, zero-based, empty where the factorization orders each
# union itself; each row's diagonal entry in the prototype's stored order (zero if
# not stored); the union's matrix, whose stored entries are the prototype's in the
# union, in the prototype's order; the factorization's own state; the per-row
# tolerances, empty until bound; and the number of times the union grew.
mutable struct StructuredCache{C}
    const prototype::SparseMatrixCSC{Float64,Int}
    const in_union::BitVector
    const order::Vector{Int}
    const diagonal::Vector{Int}
    union::SparseMatrixCSC{Float64,Int}
    const inner::C
    tolerance::Vector{Float64}
    growths::Int
end

# The bar on an entry outside the union, and the lower one a growth takes in at.
const _NEGLIGIBLE = eps(Float64)
const _TAKEN_IN = 1e-3 * _NEGLIGIBLE

# The cache of a union that holds the diagonal of `A`'s structure, with the
# factorization's state and ordering that `factorization(union, prototype)` returns.
# The prototype is a copy of `A`, or `A` itself where `shared`; the union starts
# with zeros.
function _union_cache(factorization, A::SparseMatrixCSC{Float64,Int}, shared::Bool = false)
    prototype = shared ? A : copy(A)
    in_union = falses(nnz(prototype))
    diagonal = zeros(Int, size(prototype, 2))
    rows = rowvals(prototype)
    for col = 1:size(prototype, 2), k in nzrange(prototype, col)
        if rows[k] == col
            in_union[k] = true
            diagonal[col] = k
        end
    end
    union = _union_matrix(prototype, in_union, nonzeros(prototype))
    fill!(nonzeros(union), 0.0)
    inner, order = factorization(union, prototype)
    return StructuredCache(prototype, in_union, order, diagonal, union, inner, Float64[], 0)
end

function LinearSolve.init_cacheval(
    alg::StructuredKLU,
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
    return _union_cache(A) do union, prototype
        # Which stored entries count is the union's to decide: a reduction of the
        # stored zeros inside the inner KLU would change the structure that a size
        # alone stands for, and with no pattern check a W would refactor on another
        # W's structure.
        inner = LinearSolve.init(
            LinearSolve.LinearProblem(union, zeros(length(b))),
            alg.inner;
            assumptions = LinearSolve.OperatorAssumptions(
                true;
                nonstructural_zeros = LinearSolve.NonstructuralZeros.None,
            ),
        )
        return inner, _fill_reducing_order(prototype)
    end
end

# The factorization of the union as it stands, and UMFPACK's control.
mutable struct UMFPACKState
    factor::UMFPACK.UmfpackLU{Float64,Int}
    const control::Vector{Float64}
end

function LinearSolve.init_cacheval(
    alg::StructuredUMFPACK,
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
    return _union_cache(A) do union, prototype
        control = _umfpack_control()
        return UMFPACKState(UMFPACK.UmfpackLU(union; control), control), Int[]
    end
end

# UMFPACK's control of the structured solves: the symmetric strategy, AMD.
function _umfpack_control()
    control = UMFPACK.get_umfpack_control(Float64, Int)
    control[LibSuiteSparse.UMFPACK_STRATEGY+1] = LibSuiteSparse.UMFPACK_STRATEGY_SYMMETRIC
    control[UMFPACK.JL_UMFPACK_ORDERING] = LibSuiteSparse.UMFPACK_ORDERING_AMD
    return control
end

# AMD of the prototype's pattern, zero-based as KLU takes it.
function _fill_reducing_order(prototype::SparseMatrixCSC{Float64,Int})
    n = size(prototype, 2)
    order = Vector{Int}(undef, n)
    status = KLU.amd_l_order(
        n,
        prototype.colptr .- 1,
        rowvals(prototype) .- 1,
        order,
        C_NULL,
        C_NULL,
    )
    status >= 0 || error("StructuredKLU: AMD failed with status $status")
    return order
end

# The matrix on the prototype's entries in the union, holding `values`, the
# prototype's stored values.
function _union_matrix(
    prototype::SparseMatrixCSC,
    in_union::BitVector,
    values::Vector{Float64},
)
    n = size(prototype, 2)
    colptr = Vector{Int}(undef, n + 1)
    rowval = Vector{Int}(undef, count(in_union))
    nzval = Vector{Float64}(undef, length(rowval))
    rows = rowvals(prototype)
    colptr[1] = 1
    m = 0
    @inbounds for col = 1:n
        for k in nzrange(prototype, col)
            if in_union[k]
                m += 1
                rowval[m] = rows[k]
                nzval[m] = values[k]
            end
        end
        colptr[col+1] = m + 1
    end
    return SparseMatrixCSC(size(prototype, 1), n, colptr, rowval, nzval)
end

# Whether the nonzero of `from` at place `k`, in column `col`, stands above `bar`. A
# comparison that fails, on a NaN, counts, and so does any entry of a row with a
# zero diagonal.
@inline function _counts(
    c::StructuredCache,
    from::Vector{Float64},
    k::Int,
    col::Int,
    bar::Float64,
)
    τ = c.tolerance
    isempty(τ) && return true
    @inbounds begin
        i = rowvals(c.prototype)[k]
        d = c.diagonal[i]
        iszero(d) && return true
        return !(abs(from[k]) * τ[col] <= bar * abs(from[d]) * τ[i])
    end
end

# The stored values of `A` on the prototype's structure; `alg` names the solve in
# the errors.
function _prototype_values!(c::StructuredCache, A::SparseMatrixCSC, alg)
    prototype = c.prototype
    same_structure(A, prototype) && return nonzeros(A)
    size(A) == size(prototype) ||
        error("$(nameof(typeof(alg))): W is not the size of the Jacobian's prototype")
    rows, stored, values = rowvals(prototype), rowvals(A), nonzeros(A)
    spread = nonzeros(prototype)
    fill!(spread, 0.0)
    @inbounds for col = 1:size(A, 2)
        k, last = first(nzrange(prototype, col)), prototype.colptr[col+1] - 1
        for j in nzrange(A, col)
            r = stored[j]
            while k <= last && rows[k] < r
                k += 1
            end
            (k > last || rows[k] != r) && error(
                "$(nameof(typeof(alg))): W has an entry outside the Jacobian's prototype",
            )
            spread[k] = values[j]
        end
    end
    return spread
end

# The stored values of `A` under a split solve that shares its structure: `A` is the
# matrix the solve was built on, with the stored entries it had.
function _shared_values(c::StructuredCache, A::SparseMatrixCSC)
    A === c.prototype ||
        error("SplitUMFPACK: W is not the matrix whose structure the solve shares")
    nnz(A) == length(c.in_union) ||
        error("SplitUMFPACK: the stored entries of the W the solve shares have changed")
    return nonzeros(A)
end

# Copy `from`, stored values on the prototype's structure, into the union's matrix,
# whose entries come in the prototype's order; false when an entry outside the
# union counts.
function _load!(c::StructuredCache, from::Vector{Float64})
    vals = nonzeros(c.union)
    in_union, prototype = c.in_union, c.prototype
    m = 0
    @inbounds for col = 1:size(prototype, 2), k in nzrange(prototype, col)
        if in_union[k]
            vals[m+=1] = from[k]
        elseif !iszero(from[k]) && _counts(c, from, k, col, _NEGLIGIBLE)
            return false
        end
    end
    return true
end

# Take the entries of `from` above the lower bar into the union and rebuild its
# matrix with `from`'s values.
function _grow!(c::StructuredCache, from::Vector{Float64})
    in_union, prototype = c.in_union, c.prototype
    @inbounds for col = 1:size(prototype, 2), k in nzrange(prototype, col)
        if !in_union[k] && !iszero(from[k]) && _counts(c, from, k, col, _TAKEN_IN)
            in_union[k] = true
        end
    end
    c.union = _union_matrix(prototype, in_union, from)
    c.growths += 1
    return c
end

# Factor the grown union on the solve's ordering, choosing pivots afresh, and hand
# the factorization to the inner KLU, which refactors it from here on.
function _factor_union!(c::StructuredCache{<:LinearSolve.LinearCache})
    c.inner.A = c.union
    K = KLU.KLUFactorization(c.union)
    KLU.klu_analyze!(K, c.order, c.order)
    KLU.klu_factor!(K; check = false)
    c.inner.cacheval = K
    c.inner.isfresh = false
    return c
end

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::StructuredKLU; kwargs...)
    c = cache.cacheval
    if cache.isfresh
        from = _prototype_values!(c, cache.A, alg)
        if _load!(c, from)
            c.inner.A = c.union
        else
            _grow!(c, from)
            _factor_union!(c)
        end
        cache.isfresh = false
    end
    # A right-hand side that is not finite comes from a stage whose transport
    # solve failed (`evaluate_right_hand_side!`): it has no solution, and the
    # factorization is not asked to explain it.
    if !all(isfinite, cache.b)
        fill!(cache.u, NaN)
        return SciMLBase.build_linear_solution(
            alg,
            cache.u,
            nothing,
            cache;
            retcode = ReturnCode.Infeasible,
        )
    end
    c.inner.b = cache.b
    sol = SciMLBase.solve!(c.inner)
    # A solve KLU fails, on a singular union, is reported as infeasible, as the
    # structured UMFPACK reports a failed solve, whichever code the inner solve
    # gives: on that code the integrator refuses the step. The solution is left not
    # finite, so that no caller takes it for one.
    solved = sol.retcode === ReturnCode.Success
    if solved
        copyto!(cache.u, sol.u)
    else
        fill!(cache.u, NaN)
    end
    return SciMLBase.build_linear_solution(
        alg,
        cache.u,
        nothing,
        cache;
        retcode = solved ? ReturnCode.Success : ReturnCode.Infeasible,
    )
end

# Free a symbolic or numeric object of UMFPACK that is superseded, at once: the
# collector does not count the memory UMFPACK holds, so it would leave the object
# to a later pass. The finalizer frees it and is not run again.
_release!(x::Union{UMFPACK.Symbolic,UMFPACK.Numeric}) = finalize(x)

# Analyse and factor the grown union, choosing pivots afresh, once the factors of
# the union before it are freed.
function _factor_union!(c::StructuredCache{UMFPACKState})
    state = c.inner
    _release!(state.factor.numeric)
    _release!(state.factor.symbolic)
    state.factor = _on_one_blas_thread() do
        lu(c.union; control = state.control, check = false)
    end
    return c
end

# Factor the union's values on its analysis, choosing pivots afresh, once the
# factors they replace are freed.
function _refactor_union!(c::StructuredCache{UMFPACKState})
    F = c.inner.factor
    copyto!(F.nzval, nonzeros(c.union))
    _release!(F.numeric)
    _on_one_blas_thread() do
        UMFPACK.umfpack_numeric!(F; reuse_numeric = false)
    end
    return c
end

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::StructuredUMFPACK; kwargs...)
    c = cache.cacheval
    if cache.isfresh
        from = _prototype_values!(c, cache.A, alg)
        if _load!(c, from)
            _refactor_union!(c)
        else
            _grow!(c, from)
            _factor_union!(c)
        end
        cache.isfresh = false
    end
    # A right-hand side that is not finite comes from a stage whose transport
    # solve failed, and a singular union has no solution: either is infeasible, the
    # code on which the integrator refuses the step, and so is a solution the
    # back-solve returns that is not finite.
    F = c.inner.factor
    solved = all(isfinite, cache.b) && issuccess(F)
    solved && ldiv!(cache.u, F, cache.b)
    solved = solved && all(isfinite, cache.u)
    solved || fill!(cache.u, NaN)
    return SciMLBase.build_linear_solution(
        alg,
        cache.u,
        nothing,
        cache;
        retcode = solved ? ReturnCode.Success : ReturnCode.Infeasible,
    )
end

"""
	SplitUMFPACK()

The linear solve of the integrator's `W` on a mesh that moves, split between the
physics and the mesh. The unknowns of the mesh are its node positions, the
closure's multipliers (or node velocities) and the cells' deformation gradients
where the state carries them; every other unknown is the physics'.
`W` passes the union filter of [`StructuredUMFPACK`](@ref), and of the union two
blocks are factored by UMFPACK: the physics' rows on the physics' columns `W_pp`,
its analysis ordered by the better of AMD and METIS at each growth, and the mesh's
rows on the mesh's columns `W_mm`, by AMD. The mesh's rows on the physics'
columns `W_mp` are kept as a matrix. The physics' rows on the mesh's columns,
which hold half of the whole union's factors on a moving mesh and are weak, are
left out of both.

A solve is GMRES on the union, right-preconditioned by the block triangular solve
`x_p = W_pp⁻¹ b_p`, `x_m = W_mm⁻¹ (b_m − W_mp x_p)`, the rows in units of the
diagonal times the row's tolerance (the unknowns' units cancel in a right-
preconditioned solve), from zero, without restart. The iteration stops where its
estimate of the residual in those units has fallen to `SPLIT_TOLERANCE` of the
right-hand side's, in at most `SPLIT_PRODUCTS` products with the union. The solve
then forms the solution's own residual with one product more and keeps the
solution where that residual, in those units, is within `SPLIT_ACCEPT` of the
right-hand side's: the estimate is the residual in exact arithmetic alone, and
holds neither the round-off of the products and of the sum that forms the
solution nor a basis that has lost its orthogonality. A solve the iteration
serves takes from two to `SPLIT_PRODUCTS + 1` products; a right-hand side of
zeros takes none.

A solve whose iteration has not converged in its products, whose solution the
check refuses, or whose blocks do not factor, factors the whole union, as
[`StructuredUMFPACK`](@ref) does, its ordering the better of AMD and METIS, and
takes its solution, and so do the other solves of the same `W`, without a
product. A singular union and a right-hand side that is not finite return
`Infeasible`, every entry of the solution `NaN`. The products and the matrices
factored whole are counted (`linear_products`, `whole_factorizations` of
[`SolverStatistics`](@ref)).

The unknowns of the mesh are those `bind_mesh_unknowns!` hands the solve.
Unbound, as under a direct `OrdinaryDiffEq` solve, every unknown is the physics'
and `W_pp` is the whole union: a solve whose first product converges takes two,
the iteration's and the check's.

The union filter keeps a copy of the structure of the Jacobian's prototype, an
array of the size of `W`. The filter of the solve that
[`default_linear_solver`](@ref) gives a mesh whose solve splits keeps none: it
reads the structure of the integrator's own `W`, which under the mass matrix of a
state's layout (`mass_matrix`) holds the prototype's stored entries at every
solve.
"""
struct SplitUMFPACK <: LinearSolve.AbstractSparseFactorization
    # Whether the check refuses every solution, so that every `W` a solve
    # iterates on is factored whole: the way a test reaches the whole
    # factorization on a mesh the split serves.
    refuse::Bool
    # Whether the filter reads the structure of the matrix the solve is built on and
    # keeps no copy of it: for a solve handed that one matrix every time, with the
    # stored entries it had, as the integrator hands its `W` under a layout's mass
    # matrix. Another matrix, or that one with another number of stored entries, is
    # an error.
    shared::Bool
    SplitUMFPACK(; refuse::Bool = false, shared::Bool = false) = new(refuse, shared)
end

"""
	SPLIT_PRODUCTS

The most products with `W` a [`SplitUMFPACK`](@ref) solve's iteration takes
before it factors `W` whole: `10`; the check of its solution takes one more.
"""
const SPLIT_PRODUCTS = 10

"""
	SPLIT_TOLERANCE

The estimate of the residual that the iteration of a [`SplitUMFPACK`](@ref) solve
carries, rows in units of the diagonal times the row's tolerance, over the
right-hand side's in those units, at which the iteration stops: `1e-9`. It is the
residual in exact arithmetic alone: the round-off of the products with `W` and
of the sum that forms the solution, and a basis that has lost its orthogonality,
part the two. The residual itself is held by [`SPLIT_ACCEPT`](@ref).
"""
const SPLIT_TOLERANCE = 1e-9

"""
	SPLIT_ACCEPT

The residual of the solution a [`SplitUMFPACK`](@ref) solve's iteration returns,
formed from the solution with one product, in the units of
[`SPLIT_TOLERANCE`](@ref) and over the right-hand side's, above which the solve
factors `W` whole: `1e-8`.
"""
const SPLIT_ACCEPT = 1e-8

# The split solve's state: the mesh's unknowns (flags) and the two blocks' rows in
# increasing order, with each unknown's place in its block; the blocks' matrices as
# UMFPACK holds them, zero-based, and the mesh's rows on the physics' columns;
# whether the blocks are analysed on the union as it stands; the whole union's
# factors for the `W` at hand, once a solve of it has taken them, whether they
# serve, and the empty factors that stand in their place while none do; UMFPACK's
# control; the diagonal and the rows' scales; the iteration's vectors and
# matrices; and the counts.
mutable struct SplitState
    mesh::BitVector
    physics::Vector{Int}
    moving::Vector{Int}
    place::Vector{Int}
    pp::UMFPACK.UmfpackLU{Float64,Int}
    mm::UMFPACK.UmfpackLU{Float64,Int}
    mp::SparseMatrixCSC{Float64,Int}
    analysed::Bool
    whole::UMFPACK.UmfpackLU{Float64,Int}
    whole_serves::Bool
    const idle::UMFPACK.UmfpackLU{Float64,Int}
    const control::Vector{Float64}
    const diagonal::Vector{Float64}
    const scale::Vector{Float64}
    const V::Matrix{Float64}
    const Z::Matrix{Float64}
    const H::Matrix{Float64}
    const g::Vector{Float64}
    const cs::Vector{Float64}
    const sn::Vector{Float64}
    const w::Vector{Float64}
    bp::Vector{Float64}
    xp::Vector{Float64}
    bm::Vector{Float64}
    xm::Vector{Float64}
    products::Int
    wholes::Int
end

# An n × n identity as UMFPACK holds it, not analysed, which no solve takes as
# factored.
function _identity_lu(n::Int, control)
    F = UMFPACK.UmfpackLU(sparse(1.0I, n, n); control = copy(control))
    F.status = LibSuiteSparse.UMFPACK_ERROR_invalid_Numeric_object
    return F
end

function SplitState(n::Int)
    control = _umfpack_control()
    m = SPLIT_PRODUCTS
    state = SplitState(
        falses(n),
        collect(1:n),
        Int[],
        collect(1:n),
        _identity_lu(n, control),
        _identity_lu(0, control),
        spzeros(0, n),
        false,
        _identity_lu(0, control),
        false,
        _identity_lu(0, control),
        control,
        zeros(n),
        ones(n),
        zeros(n, m + 1),
        zeros(n, m),
        zeros(m + 1, m),
        zeros(m + 1),
        zeros(m),
        zeros(m),
        zeros(n),
        zeros(n),
        zeros(n),
        Float64[],
        Float64[],
        0,
        0,
    )
    return state
end

function LinearSolve.init_cacheval(
    alg::SplitUMFPACK,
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
    return _union_cache(A, alg.shared) do union, prototype
        return SplitState(size(prototype, 2)), Int[]
    end
end

# The blocks of the unknowns `mesh` flags, their matrices still to be analysed.
function _bind!(s::SplitState, mesh::BitVector)
    foreach(F -> (_release!(F.numeric); _release!(F.symbolic)), (s.pp, s.mm))
    copyto!(s.mesh, mesh)
    s.physics = findall(!, mesh)
    s.moving = findall(mesh)
    for (j, i) in enumerate(s.physics)
        s.place[i] = j
    end
    for (j, i) in enumerate(s.moving)
        s.place[i] = j
    end
    np, nm = length(s.physics), length(s.moving)
    s.pp = _identity_lu(np, s.control)
    s.mm = _identity_lu(nm, s.control)
    s.mp = spzeros(nm, np)
    s.bp, s.xp, s.bm, s.xm = zeros(np), zeros(np), zeros(nm), zeros(nm)
    s.analysed = false
    return s
end

# The unknowns of the mesh in `layout`: the node positions, the closure's multipliers or
# node velocities, and the cells' deformation gradients where the state carries them.
# The preconditioner solves the rows of these unknowns exactly, so at every product the
# residual in them is a multiple of the right-hand side: a deformation gradient whose
# rate follows its nodes' rates then follows their positions to round-off, whatever the
# tolerance the iteration stops at.
function _mesh_unknowns(layout::StateLayout)
    mesh = falses(state_length(layout))
    is_moving(layout) || return mesh
    velocities = closure_unknowns(layout) === :velocities
    for nd = 1:n_nodes(layout), k = 1:dimension(layout)
        mesh[position_index(layout, nd, k)] = true
        velocities && (mesh[velocity_index(layout, nd, k)] = true)
    end
    if closure_unknowns(layout) === :multipliers
        for i = 1:n_cells(layout)
            mesh[multiplier_index(layout, i)] = true
        end
    end
    if has_deformation(layout)
        D = dimension(layout)
        for i = 1:n_cells(layout), b = 1:D, a = 1:D
            mesh[deformation_index(layout, i, a, b)] = true
        end
    end
    return mesh
end

"""
	bind_mesh_unknowns!(integrator, layout) -> integrator

Hand a [`SplitUMFPACK`](@ref) solve the unknowns of the mesh of `layout`: its node
positions, the closure's multipliers or node velocities, and the cells' deformation
gradients where the state carries them. Any other linear solve is left as it is.
"""
function bind_mesh_unknowns!(integrator, layout::StateLayout)
    c = _structured_cache(integrator.cache)
    c isa StructuredCache{SplitState} && _bind!(c.inner, _mesh_unknowns(layout))
    return integrator
end

# Write the union's blocks into the blocks' matrices, their structure with them
# where `structure`, and the union's diagonal.
function _split!(s::SplitState, union::SparseMatrixCSC{Float64,Int}, structure::Bool)
    mesh, place = s.mesh, s.place
    rows, vals = rowvals(union), nonzeros(union)
    pp, mm, mp = s.pp, s.mm, s.mp
    if structure
        np = nm = nq = 0
        @inbounds for col = 1:size(union, 2), k in nzrange(union, col)
            on_mesh, r = mesh[col], rows[k]
            if !on_mesh
                mesh[r] ? (nq += 1) : (np += 1)
            elseif mesh[r]
                nm += 1
            end
        end
        resize!(pp.rowval, np)
        resize!(pp.nzval, np)
        resize!(mm.rowval, nm)
        resize!(mm.nzval, nm)
        colptr = ones(Int, length(s.physics) + 1)
        colptr[end] = nq + 1
        mp = SparseMatrixCSC(
            length(s.moving),
            length(s.physics),
            colptr,
            Vector{Int}(undef, nq),
            Vector{Float64}(undef, nq),
        )
        s.mp = mp
    end
    fill!(s.diagonal, 0.0)
    np = nm = nq = 0
    @inbounds for col = 1:size(union, 2)
        on_mesh, c = mesh[col], place[col]
        for k in nzrange(union, col)
            r, v = rows[k], vals[k]
            r == col && (s.diagonal[col] = v)
            if !on_mesh
                if mesh[r]
                    nq += 1
                    mp.nzval[nq] = v
                    structure && (mp.rowval[nq] = place[r])
                else
                    np += 1
                    pp.nzval[np] = v
                    structure && (pp.rowval[np] = place[r] - 1)
                end
            elseif mesh[r]
                nm += 1
                mm.nzval[nm] = v
                structure && (mm.rowval[nm] = place[r] - 1)
            end
        end
        if structure
            if on_mesh
                mm.colptr[c+1] = nm
            else
                pp.colptr[c+1] = np
                mp.colptr[c+1] = nq + 1
            end
        end
    end
    return s
end

# Analyse and factor `F`'s matrix afresh, once its former factors are freed: its
# columns ordered by AMD or, where `best`, by the better of AMD and METIS by the
# entries of `L` and `U` the symmetric strategy's analysis counts. UMFPACK's
# estimates of the factors' entries bound any pivot sequence: on the physics block
# of a moving mesh they are loose by an order of magnitude and rank the two
# orderings the wrong way.
function _analyse!(F::UMFPACK.UmfpackLU{Float64,Int}, best::Bool)
    _release!(F.numeric)
    _release!(F.symbolic)
    _on_one_blas_thread() do
        F.control[UMFPACK.JL_UMFPACK_ORDERING] = LibSuiteSparse.UMFPACK_ORDERING_AMD
        UMFPACK.umfpack_symbolic!(F, nothing)
        if best
            amd = F.symbolic
            entries = _estimated_entries(F)
            F.symbolic = UMFPACK.Symbolic{Float64,Int}(C_NULL)
            F.control[UMFPACK.JL_UMFPACK_ORDERING] = LibSuiteSparse.UMFPACK_ORDERING_METIS
            UMFPACK.umfpack_symbolic!(F, nothing)
            if entries <= _estimated_entries(F)
                _release!(F.symbolic)
                F.symbolic = amd
            else
                _release!(amd)
            end
        end
        UMFPACK.umfpack_numeric!(F; reuse_numeric = false)
    end
    return F
end

_estimated_entries(F::UMFPACK.UmfpackLU) = F.info[LibSuiteSparse.UMFPACK_SYMMETRIC_LUNZ+1]

# Factor `F`'s values on its analysis, choosing pivots afresh, once the factors
# they replace are freed.
function _refactor!(F::UMFPACK.UmfpackLU{Float64,Int})
    _release!(F.numeric)
    _on_one_blas_thread() do
        UMFPACK.umfpack_numeric!(F; reuse_numeric = false)
    end
    return F
end

# The rows' scales: one over the diagonal times the row's tolerance, one over the
# tolerance where the diagonal is zero; tolerances of one while unbound.
function _scale_rows!(s::SplitState, τ::Vector{Float64})
    @inbounds for i in eachindex(s.scale)
        σ = isempty(τ) ? 1.0 : τ[i]
        d = abs(s.diagonal[i])
        s.scale[i] = iszero(d) ? inv(σ) : inv(d * σ)
    end
    return s
end

# Free the whole union's factors of the `W` before.
function _release_whole!(s::SplitState)
    s.whole_serves || return s
    _release!(s.whole.numeric)
    _release!(s.whole.symbolic)
    s.whole = s.idle
    s.whole_serves = false
    return s
end

# The block triangular solve: `z_p = W_pp⁻¹ v_p`, `z_m = W_mm⁻¹ (v_m − W_mp z_p)`.
function _precondition!(z::AbstractVector{Float64}, s::SplitState, v::Vector{Float64})
    bp, xp = s.bp, s.xp
    @inbounds for (j, i) in enumerate(s.physics)
        bp[j] = v[i]
    end
    ldiv!(xp, s.pp, bp)
    @inbounds for (j, i) in enumerate(s.physics)
        z[i] = xp[j]
    end
    isempty(s.moving) && return z
    bm, xm = s.bm, s.xm
    @inbounds for (j, i) in enumerate(s.moving)
        bm[j] = v[i]
    end
    mul!(bm, s.mp, xp, -1.0, 1.0)
    ldiv!(xm, s.mm, bm)
    @inbounds for (j, i) in enumerate(s.moving)
        z[i] = xm[j]
    end
    return z
end

# GMRES on the union for `W x = b`, right-preconditioned by the block triangular
# solve, in the rows' scales, from zero; false where it has not converged in
# `SPLIT_PRODUCTS` products, or where its solution's own residual is above
# `SPLIT_ACCEPT` or `refuse` holds.
function _gmres!(x::Vector{Float64}, s::SplitState, union, b::Vector{Float64}, refuse::Bool)
    V, Z, H, g, cs, sn, w, ρ = s.V, s.Z, s.H, s.g, s.cs, s.sn, s.w, s.scale
    n = length(b)
    fill!(x, 0.0)
    β = 0.0
    @inbounds for i = 1:n
        v = ρ[i] * b[i]
        V[i, 1] = v
        β += v * v
    end
    β = sqrt(β)
    iszero(β) && return true
    @inbounds for i = 1:n
        V[i, 1] /= β
    end
    fill!(g, 0.0)
    g[1] = β
    k = 0
    converged = false
    @inbounds while k < SPLIT_PRODUCTS
        k += 1
        for i = 1:n
            w[i] = V[i, k] / ρ[i]
        end
        z = view(Z, :, k)
        _precondition!(z, s, w)
        mul!(w, union, z)
        s.products += 1
        for i = 1:n
            w[i] *= ρ[i]
        end
        for j = 1:k
            h = 0.0
            for i = 1:n
                h += V[i, j] * w[i]
            end
            H[j, k] = h
            for i = 1:n
                w[i] -= h * V[i, j]
            end
        end
        h = 0.0
        for i = 1:n
            h += w[i] * w[i]
        end
        h = sqrt(h)
        H[k+1, k] = h
        if h > 0
            for i = 1:n
                V[i, k+1] = w[i] / h
            end
        end
        for j = 1:(k-1)
            a, c = H[j, k], H[j+1, k]
            H[j, k] = cs[j] * a + sn[j] * c
            H[j+1, k] = -sn[j] * a + cs[j] * c
        end
        r = hypot(H[k, k], h)
        iszero(r) && return false
        cs[k], sn[k] = H[k, k] / r, h / r
        H[k, k], H[k+1, k] = r, 0.0
        g[k+1] = -sn[k] * g[k]
        g[k] = cs[k] * g[k]
        if abs(g[k+1]) <= SPLIT_TOLERANCE * β
            converged = true
            break
        end
    end
    converged || return false
    @inbounds for j = k:-1:1
        y = g[j]
        for l = (j+1):k
            y -= H[j, l] * g[l]
        end
        g[j] = y / H[j, j]
    end
    @inbounds for j = 1:k, i = 1:n
        x[i] += g[j] * Z[i, j]
    end
    mul!(w, union, x)
    s.products += 1
    r = 0.0
    @inbounds for i = 1:n
        r += (ρ[i] * (b[i] - w[i]))^2
    end
    return !refuse && sqrt(r) <= SPLIT_ACCEPT * β
end

function SciMLBase.solve!(cache::LinearSolve.LinearCache, alg::SplitUMFPACK; kwargs...)
    c = cache.cacheval
    s = c.inner
    if cache.isfresh
        from = alg.shared ? _shared_values(c, cache.A) : _prototype_values!(c, cache.A, alg)
        _release_whole!(s)
        grown = !_load!(c, from)
        grown && _grow!(c, from)
        if grown || !s.analysed
            _split!(s, c.union, true)
            _analyse!(s.pp, true)
            isempty(s.moving) || _analyse!(s.mm, false)
            s.analysed = true
        else
            _split!(s, c.union, false)
            _refactor!(s.pp)
            isempty(s.moving) || _refactor!(s.mm)
        end
        _scale_rows!(s, c.tolerance)
        cache.isfresh = false
    end
    # A right-hand side that is not finite comes from a stage whose transport
    # solve failed, and a singular union has no solution: either is infeasible, the
    # code on which the integrator refuses the step, and so is a solution the
    # back-solve returns that is not finite.
    b, x = cache.b, cache.u
    solved = all(isfinite, b)
    if solved && !s.whole_serves
        split = issuccess(s.pp) && (isempty(s.moving) || issuccess(s.mm))
        split && (solved = _gmres!(x, s, c.union, b, alg.refuse))
        if !(split && solved)
            s.whole = _analyse!(UMFPACK.UmfpackLU(c.union; control = copy(s.control)), true)
            s.whole_serves = true
            s.wholes += 1
        end
    end
    if s.whole_serves
        solved = all(isfinite, b) && issuccess(s.whole)
        solved && ldiv!(x, s.whole, b)
    end
    solved = solved && all(isfinite, x)
    solved || fill!(x, NaN)
    return SciMLBase.build_linear_solution(
        alg,
        x,
        nothing,
        cache;
        retcode = solved ? ReturnCode.Success : ReturnCode.Infeasible,
    )
end

# The cache of a structured linear solve in an integrator's cache, its own or its
# nonlinear solver's; `nothing` with any other linear solver.
function _structured_cache(cache)
    hasproperty(cache, :nlsolver) && (cache = cache.nlsolver.cache)
    hasproperty(cache, :linsolve) || return nothing
    c = cache.linsolve.cacheval
    return c isa StructuredCache ? c : nothing
end

"""
	bind_tolerances!(integrator, abstol) -> integrator

Hand a structured linear solve ([`StructuredKLU`](@ref), [`StructuredUMFPACK`](@ref),
[`SplitUMFPACK`](@ref)) the solve's per-row `abstol`, the one array an event's
permutation reaches, so that it can leave negligible entries of `W` out, and so
that a split solve can put its rows in their units. Unbound, as under a direct
`OrdinaryDiffEq` solve, or with a tolerance that is not positive, which gives no
scale, every nonzero counts.
"""
function bind_tolerances!(integrator, abstol::Vector{Float64})
    c = _structured_cache(integrator.cache)
    c !== nothing && all(>(0.0), abstol) && (c.tolerance = abstol)
    return integrator
end

# The products with `W` and the matrices factored whole of a split linear solve;
# none under any other.
function _split_counts(integrator)
    c = _structured_cache(integrator.cache)
    return c isa StructuredCache{SplitState} ? (c.inner.products, c.inner.wholes) : (0, 0)
end

"""
	default_linear_solver(topology[, layout])

The linear solve of a policy that names none, on a mesh of `topology` whose state
has `layout`: [`StructuredKLU`](@ref) on a line; on a mesh of two or three
dimensions [`SplitUMFPACK`](@ref) where it moves and its state holds the closure's
multipliers, sharing the structure of the integrator's `W`, and
[`StructuredUMFPACK`](@ref) otherwise, as without a layout.
"""
default_linear_solver(::MeshTopology{1}) = StructuredKLU()
default_linear_solver(::MeshTopology) = StructuredUMFPACK()
default_linear_solver(topology::MeshTopology, layout::StateLayout) =
    _splits(layout) ? SplitUMFPACK(shared = true) : default_linear_solver(topology)

# Whether a mesh's solve splits: one that moves under the closure's multipliers,
# which a mesh of more dimensions alone holds.
_splits(layout::StateLayout) =
    is_moving(layout) && closure_unknowns(layout) === :multipliers

# The linear solver of a policy that names none: the default of the mesh and of
# its state's unknowns, chosen when the integrator is built.
struct MeshDefaultSolver end

# The policy with the default linear solver of the mesh and its state's `layout`
# in place of the marker; a policy that names its solver, or whose method solves
# no linear system, as it is.
_resolved(policy::IntegratorPolicy, topology::MeshTopology, layout::StateLayout) =
    hasproperty(policy.alg, :linsolve) && policy.alg.linsolve isa MeshDefaultSolver ?
    IntegratorPolicy(
        SciMLBase.remake(policy.alg; linsolve = default_linear_solver(topology, layout)),
        policy.restart,
        policy.observer_flag,
        policy.restart_dt,
    ) : policy
