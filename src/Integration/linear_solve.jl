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

# The prototype's structure; which of its entries are in the union and where
# each lies in the union's matrix (zero outside it); the ordering of every
# factorization, zero-based, empty where the factorization orders each union
# itself; each entry's column and each row's diagonal entry in the prototype's
# stored order (zero if not stored); the stored values of a `W` that holds part of
# the prototype, spread over it; that matrix; the factorization's own state; the
# per-row tolerances, empty until bound; and the number of times the union grew.
mutable struct StructuredCache{C}
    const prototype::SparseMatrixCSC{Float64,Int}
    const in_union::BitVector
    const slot::Vector{Int}
    const order::Vector{Int}
    const column::Vector{Int}
    const diagonal::Vector{Int}
    const spread::Vector{Float64}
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
function _union_cache(factorization, A::SparseMatrixCSC{Float64,Int})
    prototype = copy(A)
    in_union = falses(nnz(prototype))
    column = zeros(Int, nnz(prototype))
    diagonal = zeros(Int, size(prototype, 2))
    rows = rowvals(prototype)
    for col = 1:size(prototype, 2), k in nzrange(prototype, col)
        column[k] = col
        if rows[k] == col
            in_union[k] = true
            diagonal[col] = k
        end
    end
    slot = zeros(Int, nnz(prototype))
    union = _union_matrix!(slot, prototype, in_union, zeros(nnz(prototype)))
    inner, order = factorization(union, prototype)
    return StructuredCache(
        prototype,
        in_union,
        slot,
        order,
        column,
        diagonal,
        zeros(nnz(prototype)),
        union,
        inner,
        Float64[],
        0,
    )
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
        control = UMFPACK.get_umfpack_control(Float64, Int)
        control[LibSuiteSparse.UMFPACK_STRATEGY+1] =
            LibSuiteSparse.UMFPACK_STRATEGY_SYMMETRIC
        control[UMFPACK.JL_UMFPACK_ORDERING] = LibSuiteSparse.UMFPACK_ORDERING_AMD
        return UMFPACKState(UMFPACK.UmfpackLU(union; control), control), Int[]
    end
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
# prototype's stored values, with each entry's place in it written to `slot`.
function _union_matrix!(
    slot::Vector{Int},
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
                slot[k] = m
            else
                slot[k] = 0
            end
        end
        colptr[col+1] = m + 1
    end
    return SparseMatrixCSC(size(prototype, 1), n, colptr, rowval, nzval)
end

# Whether the nonzero of `from` at place `k` stands above `bar`. A comparison that
# fails, on a NaN, counts, and so does any entry of a row with a zero diagonal.
@inline function _counts(c::StructuredCache, from::Vector{Float64}, k::Int, bar::Float64)
    τ = c.tolerance
    isempty(τ) && return true
    @inbounds begin
        i = rowvals(c.prototype)[k]
        d = c.diagonal[i]
        iszero(d) && return true
        return !(abs(from[k]) * τ[c.column[k]] <= bar * abs(from[d]) * τ[i])
    end
end

# The stored values of `A` on the prototype's structure; `alg` names the solve in
# the errors.
function _prototype_values!(c::StructuredCache, A::SparseMatrixCSC, alg)
    prototype = c.prototype
    same_structure(A, prototype) && return nonzeros(A)
    size(A) == size(prototype) ||
        error("$(nameof(typeof(alg))): W is not the size of the Jacobian's prototype")
    rows, stored, values, spread = rowvals(prototype), rowvals(A), nonzeros(A), c.spread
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

# Copy `from`, stored values on the prototype's structure, into the union's matrix;
# false when an entry outside the union counts.
function _load!(c::StructuredCache, from::Vector{Float64})
    vals = nonzeros(c.union)
    slot = c.slot
    @inbounds for k in eachindex(from)
        s = slot[k]
        if s > 0
            vals[s] = from[k]
        elseif !iszero(from[k]) && _counts(c, from, k, _NEGLIGIBLE)
            return false
        end
    end
    return true
end

# Take the entries of `from` above the lower bar into the union and rebuild its
# matrix with `from`'s values.
function _grow!(c::StructuredCache, from::Vector{Float64})
    in_union = c.in_union
    @inbounds for k in eachindex(from)
        if !in_union[k] && !iszero(from[k]) && _counts(c, from, k, _TAKEN_IN)
            in_union[k] = true
        end
    end
    c.union = _union_matrix!(c.slot, c.prototype, in_union, from)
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
    # solve failed (`evaluate_right_hand_side!`): its solution is not finite
    # either, and the factorization is not asked to explain it.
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
    # A solve KLU fails, on a singular union, reaches the integrator as a solution
    # that is not finite: the integrator reads no return code. It is reported as
    # infeasible, as the structured UMFPACK reports a failed solve, whichever code
    # the inner solve gives.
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
    # solve failed, and a singular union has no solution: the integrator sees
    # either by a solution that is not finite, as it sees one the back-solve
    # returns.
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

Hand a structured linear solve ([`StructuredKLU`](@ref), [`StructuredUMFPACK`](@ref))
the solve's per-row `abstol`, the one array an event's permutation reaches, so that
it can leave negligible entries of `W` out. Unbound, as under a direct
`OrdinaryDiffEq` solve, or with a tolerance that is not positive, which gives no
scale, every nonzero counts.
"""
function bind_tolerances!(integrator, abstol::Vector{Float64})
    c = _structured_cache(integrator.cache)
    c !== nothing && all(>(0.0), abstol) && (c.tolerance = abstol)
    return integrator
end

"""
	default_linear_solver(topology)

The linear solve of a policy that names none, on a mesh of `topology`:
[`StructuredKLU`](@ref) on a line, [`StructuredUMFPACK`](@ref) on a mesh of two or
three dimensions.
"""
default_linear_solver(::MeshTopology{1}) = StructuredKLU()
default_linear_solver(::MeshTopology) = StructuredUMFPACK()

# The linear solver of a policy that names none: the mesh's default, chosen when
# the integrator is built.
struct MeshDefaultSolver end

# The policy with the mesh's default linear solver in place of the marker; a policy
# that names its solver, or whose method solves no linear system, as it is.
_resolved(policy::IntegratorPolicy, topology::MeshTopology) =
    hasproperty(policy.alg, :linsolve) && policy.alg.linsolve isa MeshDefaultSolver ?
    IntegratorPolicy(
        SciMLBase.remake(policy.alg; linsolve = default_linear_solver(topology)),
        policy.restart,
        policy.observer_flag,
        policy.restart_dt,
    ) : policy
