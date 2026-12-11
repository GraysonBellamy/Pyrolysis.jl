# ============================================================================
# Dense automatic differentiation: the reference Jacobian
# ============================================================================

"""
	dense_jacobian(def, ws, u, t) -> Matrix{Float64}

The residual's Jacobian at `(u, t)` by dense forward-mode automatic
differentiation: the reference every structured Jacobian is checked against.
Every column is differentiated, without the pattern or the coloring, in
batches of the colored Jacobian's width, so both evaluate the residual at one
dual-number type at every mesh size.
"""
function dense_jacobian(
    def::ResidualDefinition,
    ws::ResidualWorkspace,
    u::AbstractVector,
    t,
)
    du = zeros(length(u))
    x = Vector{Float64}(u)
    config = ForwardDiff.JacobianConfig(
        nothing,
        du,
        x,
        ForwardDiff.Chunk{_chunk_width(color_count(def))}(),
        JacobianTag(),
    )
    f! = ResidualFunction(def, ws)
    τ = Float64(t)
    return ForwardDiff.jacobian((y, z) -> f!(y, z, τ), du, x, config, Val(false))
end

"""
	missing_entries(J_ref, pattern) -> Vector{Tuple{Int,Int}}

The structurally nonzero entries of the reference Jacobian `J_ref` (entries
with a nonzero value) that `pattern` does not contain. Empty when the pattern
contains the reference.
"""
function missing_entries(J_ref::AbstractMatrix, pattern::AbstractMatrix{Bool})
    size(J_ref) == size(pattern) || throw(DimensionMismatch("J_ref and pattern"))
    out = Tuple{Int,Int}[]
    for j in axes(J_ref, 2), i in axes(J_ref, 1)
        J_ref[i, j] != 0 && !pattern[i, j] && push!(out, (i, j))
    end
    return out
end

"""
	compare_entries(J, J_ref; rtol = 1e-12, atol = 0.0)
	    -> (passed, max_abs_dev, worst_ratio, worst_index)

Per-entry comparison with a row-magnitude floor: every entry must satisfy
`|J[i,j] − J_ref[i,j]| ≤ atol + rtol · max(|J_ref[i,j]|, maxⱼ |J_ref[i,:]|)`.
Rows of a pyrolysis Jacobian span many orders of magnitude, so a single global
normalization would let a wholly missing small-magnitude block pass; with the
row floor a missing entry cannot hide in its own row.

An entry of either matrix that is not finite fails the comparison: the
`worst_ratio` is then `Inf` and `worst_index` the first such entry, row by row.
"""
function compare_entries(
    J::AbstractMatrix,
    J_ref::AbstractMatrix;
    rtol::Float64 = 1e-12,
    atol::Float64 = 0.0,
)
    size(J) == size(J_ref) || throw(DimensionMismatch("J and J_ref"))
    max_dev = 0.0
    worst_ratio = 0.0
    worst = (1, 1)
    nonfinite = nothing
    for i in axes(J_ref, 1)
        row_max = maximum(abs, view(J_ref, i, :); init = 0.0)
        for j in axes(J_ref, 2)
            nonfinite === nothing &&
                !(isfinite(J[i, j]) && isfinite(J_ref[i, j])) &&
                (nonfinite = (i, j))
            dev = abs(J[i, j] - J_ref[i, j])
            max_dev = max(max_dev, dev)
            bound = atol + rtol * max(abs(J_ref[i, j]), row_max)
            ratio = bound > 0 ? dev / bound : (dev > 0 ? Inf : 0.0)
            if ratio > worst_ratio
                worst_ratio = ratio
                worst = (i, j)
            end
        end
    end
    if nonfinite !== nothing
        worst_ratio = Inf
        worst = nonfinite
    end
    return (
        passed = worst_ratio <= 1,
        max_abs_dev = max_dev,
        worst_ratio,
        worst_index = worst,
    )
end
