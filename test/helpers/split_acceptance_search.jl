# Search for a small `W` on which the iteration of the split linear solve
# (`SplitUMFPACK`) reaches its stop on its own estimate of the residual while the
# residual of the solution it forms stays above the solve's bound, and write it to
# `split_acceptance.jl` beside this file, which `test/integration/test_policies.jl`
# reads. From the repository's root:
#
#     julia --project=test test/helpers/split_acceptance_search.jl
#
# A candidate is `[W_pp W_pm; W_mp W_mm]`, six unknowns of the physics and six of the
# mesh. `W_pp` is a diagonal of powers of two but for the pair `[1 1; 1+δ 1-δ]`, of
# determinant `-2δ`; `W_mm` is a diagonal of powers of two; `W_pm` has rank one and
# leaves `W` well conditioned. The solve's preconditioner, `W` without `W_pm`, is then
# nearly singular where `W` is not: the preconditioned vectors `z` are of the order of
# `1/δ` and cancel in the solution, and the products `W z` and that sum carry a
# round-off of the order of `eps()/δ`, which the estimate does not hold. The two blocks
# factor without round-off, so the iteration does not hang on UMFPACK's version; it
# does on how a product with `W` rounds, for which the changes below stand. The
# columns are in units of `τ`, powers of two.
#
# The first candidate is kept whose `W` has a condition number of at most `CONDITION`
# and that meets, as drawn and under each of `NUDGES` changes of its entries and
# right-hand side by at most one unit in the last place, with one count of products
# throughout:
# - the iteration converges in 4 to 8 products, its estimate at most a tenth of
#   `SPLIT_TOLERANCE`, and at least ten times `SPLIT_TOLERANCE` a product earlier;
# - the residual of its solution is at least ten times `SPLIT_ACCEPT`;
# - the solve factors `W` whole, once, and its solution has a residual of at most a
#   tenth of `SPLIT_ACCEPT` and is LAPACK's to 1e-13.
#
# The generator is `Xoshiro(SEED)`, whose stream may differ between versions of Julia:
# the file written is what the test reads. On Julia 1.13 eight candidates are drawn and
# the eighth is kept: 7 products, an estimate of 1.9e-12, a residual of 1.6e-5.

using LinearAlgebra
using LinearSolve: LinearSolve
using Pyrolysis
using Pyrolysis: Integration
using Random: Xoshiro
using SparseArrays

const SEED = 1
const CANDIDATES = 1000
const NUDGES = 50
const EXPONENT = 34
const CONDITION = 1e3

function candidate(rng)
    δ = 2.0^-EXPONENT
    diagonal() = Matrix(Diagonal(rand(rng, [1.0, 2.0, 4.0], 6)))
    W_pp = diagonal()
    W_pp[1:2, 1:2] = [1 1; 1+δ 1-δ]
    W_pm = rand(rng, -1:1, 6) * rand(rng, -1:1, 6)'
    W_mp = rand(rng, -2:2, 6, 6)
    τ = 2.0 .^ vcat(0, 0, rand(rng, -3:0, 10))
    W = sparse([W_pp W_pm; W_mp diagonal()] ./ τ')
    return (; W, mesh = BitVector(1:12 .> 6), τ, b = Float64.(rand(rng, -9:9, 12)))
end

# What the package's solver does on a candidate: the iteration alone, called on the
# blocks the solve has factored, and the solve.
function figures((; W, mesh, τ, b))
    cache = LinearSolve.init(LinearSolve.LinearProblem(copy(W), copy(b)), SplitUMFPACK())
    Integration.bind_tolerances!((; cache = (; linsolve = cache)), τ)
    s = cache.cacheval.inner
    Integration._bind!(s, mesh)
    sol = LinearSolve.solve!(cache)
    taken = s.products
    ρ = 1 ./ (abs.(diag(W)) .* τ)
    β = norm(ρ .* b)
    residual(x) = norm(ρ .* (b - W * x)) / β
    x = zero(b)
    Integration._gmres!(x, s, cache.cacheval.union, b, false)
    # The iteration forms a solution only where it has converged, and takes one
    # product more to check it.
    converged = !iszero(x)
    products = s.products - taken - converged
    estimate = abs(s.g[products+1]) / β
    exact = Matrix(W) \ b
    return (;
        solved = sol.retcode === LinearSolve.ReturnCode.Success,
        wholes = s.wholes,
        converged,
        products,
        estimate,
        earlier = estimate / abs(s.sn[products]),
        refused = residual(x),
        returned = residual(sol.u),
        from_lapack = norm(sol.u - exact) / norm(exact),
    )
end

meets(f) =
    f.solved &&
    f.wholes == 1 &&
    f.converged &&
    4 <= f.products <= 8 &&
    f.estimate <= Integration.SPLIT_TOLERANCE / 10 &&
    f.earlier >= 10 * Integration.SPLIT_TOLERANCE &&
    f.refused >= 10 * Integration.SPLIT_ACCEPT &&
    f.returned <= Integration.SPLIT_ACCEPT / 10 &&
    f.from_lapack <= 1e-13

# The candidate with each nonzero moved to a neighbouring number, or left.
function nudged(rng, (; W, mesh, τ, b))
    nudge(v) = iszero(v) ? v : rand(rng, [prevfloat, identity, nextfloat])(v)
    moved = copy(W)
    map!(nudge, nonzeros(moved), nonzeros(moved))
    return (; W = moved, mesh, τ, b = map(nudge, b))
end

function search()
    rng = Xoshiro(SEED)
    for drawn = 1:CANDIDATES
        c = candidate(rng)
        cond(Matrix(c.W)) <= CONDITION || continue
        f = figures(c)
        meets(f) || continue
        near = [figures(nudged(rng, c)) for _ = 1:NUDGES]
        all(g -> meets(g) && g.products == f.products, near) && return drawn, c, f, near
    end
    error("no candidate of $CANDIDATES meets the criteria")
end

# An entry of `W` as exact Julia source: an integer, or `1` and `δ` of the pair.
function literal(v)
    isinteger(v) && return string(Int(v))
    v == 1 + 2.0^-EXPONENT && return "1+δ"
    v == 1 - 2.0^-EXPONENT && return "1-δ"
    error("an entry that is neither an integer nor one of the pair's: $v")
end

function write_fixture(path, drawn, (; W, mesh, τ, b))
    rows = [join(literal.(row), " ") for row in eachrow(Matrix(W))]
    open(path, "w") do io
        println(
            io,
            "# Written by split_acceptance_search.jl: candidate $drawn of Xoshiro($SEED).",
        )
        println(io, "using SparseArrays: sparse")
        println(io)
        println(io, "const SPLIT_ACCEPTANCE = let δ = 2.0^-$EXPONENT")
        println(io, "    W = Float64[")
        foreach(row -> println(io, "        ", row), rows)
        println(io, "    ]")
        println(io, "    mesh = BitVector([", join(Int.(mesh), ", "), "])")
        println(io, "    τ = 2.0 .^ [", join(Int.(log2.(τ)), ", "), "]")
        println(io, "    b = Float64[", join(Int.(b), ", "), "]")
        println(io, "    (; W = sparse(W), mesh, τ, b)")
        println(io, "end")
    end
    return path
end

function main()
    drawn, c, f, near = search()
    println("candidate $drawn of Xoshiro($SEED): ", f)
    for name in (:estimate, :earlier, :refused, :returned, :from_lapack)
        println("  $name over the nudged: ", extrema(getproperty.(near, name)))
    end
    path = write_fixture(joinpath(@__DIR__, "split_acceptance.jl"), drawn, c)
    written = include(path)
    all(isequal(getproperty(written, p), getproperty(c, p)) for p in propertynames(c)) ||
        error("the file does not read back as the candidate")
    println("written to ", path)
    return nothing
end

main()
