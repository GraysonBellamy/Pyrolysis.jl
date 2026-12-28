# ============================================================================
# Colored sparse forward-mode Jacobian
# ============================================================================

"""
	ResidualFunction(def, ws)

The residual as `f!(du, u, t)`, the form the differentiation backend calls.
"""
struct ResidualFunction{D<:ResidualDefinition,W<:ResidualWorkspace}
    def::D
    ws::W
end
(f::ResidualFunction)(du, u, t) = residual!(du, u, f.def, t, f.ws)

"""
	LateralRows

The two dense rows of a variable cross section, assembled after the colored
pass. Every dependence of the area and lateral-rate rows on the state passes
through six column sums `s = (Σ G, Σ M, Σ Ġ, Σ Ṁ, θ_A, A)`
(`Closures.lateral_rows`), so each entry is `Σₖ (∂r/∂sₖ)(∂sₖ/∂u)`: `∂r/∂s`
by forward differentiation of the six-number function, `∂(Σ Ġ)/∂u` and
`∂(Σ Ṁ)/∂u` the column sums of the history rows of the colored Jacobian,
which the colored pass gets exactly, and the rest unit vectors.

`colored` is the pattern the coloring sees, the dense rows reduced to their
diagonal; the colored passes write `J_colored`, of its structure, whose
stored values `scatter` places among the Jacobian's. `slots` lists, per
dense row, its stored columns and their positions in the Jacobian's stored
values; `member` marks each history row (and column) as `G` (1) or `M` (2),
every other row 0; `colsum` holds the two column sums and `du` a residual
buffer.
"""
struct LateralRows{X}
    lateral::X
    colored::SparseMatrixCSC{Bool,Int}
    J_colored::SparseMatrixCSC{Float64,Int}
    scatter::Vector{Int}
    slots::NTuple{2,Vector{Tuple{Int,Int}}}
    member::Vector{Int8}
    colsum::Matrix{Float64}
    du::Vector{Float64}
end

function LateralRows(
    def::ResidualDefinition,
    pattern::SparseMatrixCSC{Bool,Int},
    colored::SparseMatrixCSC{Bool,Int},
)
    layout = def.layout
    scatter = Vector{Int}(undef, nnz(colored))
    for col in axes(colored, 2), k in nzrange(colored, col)
        range = nzrange(pattern, col)
        r = colored.rowval[k]
        scatter[k] = range[searchsortedfirst(view(pattern.rowval, range), r)]
    end
    J_colored = SparseMatrixCSC(
        colored.m,
        colored.n,
        copy(colored.colptr),
        copy(colored.rowval),
        zeros(nnz(colored)),
    )
    rows = (area_index(layout), lateral_rate_index(layout))
    slots = (Tuple{Int,Int}[], Tuple{Int,Int}[])
    for col in axes(pattern, 2), k in nzrange(pattern, col)
        r = pattern.rowval[k]
        r == rows[1] && push!(slots[1], (col, k))
        r == rows[2] && push!(slots[2], (col, k))
    end
    L = state_length(layout)
    member = zeros(Int8, L)
    for i = 1:n_cells(layout), k = 1:2
        member[history_index(layout, i, k)] = k
    end
    return LateralRows(
        def.closure.lateral,
        colored,
        J_colored,
        scatter,
        slots,
        member,
        zeros(2, L),
        zeros(L),
    )
end

"""
	COLORING_ORDERS

The vertex orders the greedy column coloring tries, keeping the one with the
fewest colors. On a moving line the natural order takes one color more than
the largest row degree, the lower bound; the smallest-last and
incidence-degree orders reach it on every line of the test suite. On a lattice
of two or three dimensions the greedy coloring takes more colors than the
tilings of [`ColoredJacobianCache`](@ref).
"""
const COLORING_ORDERS = (NaturalOrder(), LargestFirst(), SmallestLast(), IncidenceDegree())

"""
	MAX_CHUNK

The widest batch of colors one dual-number residual carries. The colors are
split into the fewest batches of at most this width, of equal width, so up
to `MAX_CHUNK` colors cost one pass.
"""
const MAX_CHUNK = 24

# The tag of the dual numbers of the Jacobian: one type at every state, mesh and
# problem of a given batch width. A derivative taken inside the residual nests
# within it.
struct JacobianTag end
ForwardDiff.:≺(::Type{JacobianTag}, ::Type{<:ForwardDiff.Tag}) = true
ForwardDiff.:≺(::Type{<:ForwardDiff.Tag}, ::Type{JacobianTag}) = false

# The batch width for `K` colors.
_chunk_width(K::Int) = cld(K, cld(K, MAX_CHUNK))

# The pattern the coloring sees: the dense rows reduced to their diagonal;
# without dense rows the pattern itself.
_colored_pattern(pattern::SparseMatrixCSC{Bool,Int}, dense::Vector{Int}) =
    isempty(dense) ? pattern : _without_dense(pattern, dense)

function _without_dense(pattern::SparseMatrixCSC{Bool,Int}, dense::Vector{Int})
    colored = copy(pattern)
    for r in dense, c in findall(colored[r, :])
        c == r || (colored[r, c] = false)
    end
    return dropzeros!(colored)
end

# The greedy column coloring in the best of the orders: the colors and their
# count.
function _greedy_colors(colored::SparseMatrixCSC{Bool,Int})
    result = coloring(colored, ColoringProblem(), GreedyColoringAlgorithm(COLORING_ORDERS))
    return column_colors(result), ncolors(result)
end

# The column colors of the pattern `colored` and their count: on a line the
# greedy coloring; on a mesh of more dimensions the tiling of its lattice where
# it is valid and optimal (`_tiled_colors`), else the greedy coloring. The columns of
# the unknowns `held` take no color, 0: the greedy search gives such a column, of its
# diagonal alone, a color others have, in which its partials would add to theirs.
_column_colors(colored, layout, ::MeshTopology{1}, reach, held = nothing) =
    _greedy_colors(colored)
function _column_colors(colored, layout, topology::MeshTopology, reach, held = nothing)
    tiled = _tiled_colors(colored, layout, topology, reach, held)
    tiled === nothing || return tiled
    colors, K = _greedy_colors(colored)
    held === nothing || (colors = [held[i] ? 0 : colors[i] for i in eachindex(colors)])
    return colors, K
end

_column_colors(colored, def::ResidualDefinition) = _column_colors(
    colored,
    def.layout,
    def.setup.topology,
    _pattern_reach(def),
    _held_unknowns(def),
)

"""
	color_count(def) -> Int

The number of colors of the residual's Jacobian outside its dense rows: that
of the coloring [`ColoredJacobianCache`](@ref) uses, the tiling's where it is
kept.
"""
color_count(def::ResidualDefinition) = last(
    _column_colors(_colored_pattern(jacobian_pattern(def), dense_rows(def.layout)), def),
)

"""
	ColoredPass{D}

One dual-number residual of the colored Jacobian: the state `x`, seeded once
with its batch of colors, into which every evaluation writes the values alone;
the residual `y`, one vector every pass of a Jacobian shares, since an
evaluation writes each of its rows and the pass reads its partials before the
next pass evaluates; the columns the batch reaches, in increasing order, and the
slot of each column's color in the batch. The partial of the stored entry of
row `r` in a column of slot `s` is element `(r − 1)(W + 1) + 1 + s` of `y`
read as a flat array of floats.
"""
struct ColoredPass{D}
    x::Vector{D}
    y::Vector{D}
    columns::Vector{Int}
    slots::Vector{Int}
end

# The passes of `K` colors, `W` to a batch: the seeds of column `i` in the slot
# its color takes in its batch, and the batch's columns and their slots; one
# residual for all of them. A column of color 0 is seeded in no pass.
function _colored_passes(colors::Vector{Int}, K::Int, ::Val{W}) where {W}
    D = ForwardDiff.Dual{JacobianTag,Float64,W}
    n = length(colors)
    y = zeros(D, n)
    return map(1:cld(K, W)) do pass
        slot(i) = colors[i] - (pass - 1) * W
        seed(i) = ForwardDiff.Partials(ntuple(s -> Float64(s == slot(i)), Val(W)))
        columns = Vector{Int}(undef, count(i -> 1 <= slot(i) <= W, 1:n))
        m = 0
        for col = 1:n
            1 <= slot(col) <= W && (columns[m+=1] = col)
        end
        slots = Int[slot(col) for col in columns]
        return ColoredPass(D[D(0.0, seed(i)) for i = 1:n], y, columns, slots)
    end
end

"""
	ColoredJacobianCache(def, ws)
	ColoredJacobianCache(def, ws, pattern, colored, colors, K)

The residual's Jacobian by column-colored forward-mode automatic
differentiation on the connectivity pattern of [`jacobian_pattern`](@ref):
the columns are partitioned into `K` colors, one dual-number residual runs per
batch of at most [`MAX_CHUNK`](@ref) colors ([`ColoredPass`](@ref)), and every
stored entry is read from the partial its column's color holds in its row. A
colored pass holds its seeds from construction, so `jacobian!` writes only the
state's values and reuses them at any state and time.

On a mesh of more than one dimension whose cells form a lattice in
their numbering (first index fastest), the cells are colored by a periodic
tiling and each column takes its cell's color times the cell's block width
plus its place in the block, where that coloring is valid and reaches the
largest row of the pattern; on a moving mesh with one multiplier per cell the nodes
take the colors of a tiling of their own, and the multipliers those of cells further
on. Elsewhere, and on every line, SparseMatrixColorings
partitions the columns greedily in the best of [`COLORING_ORDERS`](@ref). The
second form takes the pattern, the pattern the coloring sees and `K` column
colors given.

A node's coordinate that the closure never moves ([`held_positions`](@ref)) takes the
color 0: no pass seeds it, and its one stored entry, its diagonal, is zero.
`unseeded` lists the places of such entries.

The [`dense_rows`](@ref) of a variable cross section are colored by their
diagonal alone, the colored result is scattered into the full pattern, and
[`LateralRows`](@ref) writes them afterwards.

The stored values are written in the pattern's order, so [`jacobian!`](@ref)
takes a `J` of exactly that structure, which [`jac_prototype`](@ref) allocates.
"""
struct ColoredJacobianCache{F,P,D}
    f!::F
    passes::Vector{P}
    pattern::SparseMatrixCSC{Bool,Int}
    dense::D
    n_colors::Int
    unseeded::Vector{Int}
end

function ColoredJacobianCache(def::ResidualDefinition, ws::ResidualWorkspace)
    pattern = jacobian_pattern(def)
    colored = _colored_pattern(pattern, dense_rows(def.layout))
    return ColoredJacobianCache(def, ws, pattern, colored, _column_colors(colored, def)...)
end

function ColoredJacobianCache(
    def::ResidualDefinition,
    ws::ResidualWorkspace,
    pattern::SparseMatrixCSC{Bool,Int},
    colored::SparseMatrixCSC{Bool,Int},
    colors::Vector{Int},
    K::Int,
)
    passes = _colored_passes(colors, K, Val(_chunk_width(K)))
    lateral = isempty(dense_rows(def.layout)) ? nothing : LateralRows(def, pattern, colored)
    unseeded = [k for i in findall(iszero, colors) for k in nzrange(colored, i)]
    return ColoredJacobianCache(
        ResidualFunction(def, ws),
        passes,
        pattern,
        lateral,
        K,
        unseeded,
    )
end

"""
	jac_prototype(cj::ColoredJacobianCache) -> SparseMatrixCSC{Float64,Int}

A zero matrix with exactly the Jacobian's structure.
"""
function jac_prototype(cj::ColoredJacobianCache)
    p = cj.pattern
    return SparseMatrixCSC(p.m, p.n, copy(p.colptr), copy(p.rowval), zeros(nnz(p)))
end

"""
	jacobian!(J, cj, u, t) -> J

Write the Jacobian at `(u, t)` into `J`. A `J` that does not hold exactly the
pattern's structure, or a `u` that is not one of its columns' length, is an error:
the passes write and read through stored places, unchecked.
"""
function jacobian!(
    J::SparseMatrixCSC{Float64,Int},
    cj::ColoredJacobianCache,
    u::AbstractVector,
    t::Real,
)
    same_structure(J, cj.pattern) ||
        error("jacobian!: J does not hold the colored pattern's structure")
    length(u) == size(J, 2) || throw(
        DimensionMismatch("jacobian!: u has $(length(u)) entries, J $(size(J, 2)) columns"),
    )
    _jacobian!(J, cj, cj.dense, u, t)
    return J
end

# The colored passes, each stored value of `J` from the partial of its pass, and zero
# where no pass seeds its column.
function _colored!(J, cj::ColoredJacobianCache, u, t)
    τ = Float64(t)
    for pass in cj.passes
        _write_values!(pass.x, u)
        cj.f!(pass.y, pass.x, τ)
        _read_partials!(J, pass)
    end
    @inbounds for k in cj.unseeded
        J.nzval[k] = 0.0
    end
    return J
end

# A dual number is its value and its partials, in order, so a vector of them is
# a flat array of floats.
@inline function _write_values!(x::Vector{D}, u) where {D}
    p = Ptr{Float64}(pointer(x))
    stride = sizeof(D) ÷ sizeof(Float64)
    GC.@preserve x @inbounds for i in eachindex(x)
        unsafe_store!(p, u[i], stride * (i - 1) + 1)
    end
    return nothing
end

# Each stored value of the pass's columns from its partial, walking each
# column's stored range of `J`.
@inline function _read_partials!(
    J::SparseMatrixCSC{Float64,Int},
    pass::ColoredPass{D},
) where {D}
    y = pass.y
    p = Ptr{Float64}(pointer(y))
    stride = sizeof(D) ÷ sizeof(Float64)
    values, rows, colptr = J.nzval, J.rowval, J.colptr
    columns, slots = pass.columns, pass.slots
    GC.@preserve y @inbounds for m in eachindex(columns)
        col = columns[m]
        offset = 1 + slots[m] - stride
        for k = colptr[col]:(colptr[col+1]-1)
            values[k] = unsafe_load(p, stride * rows[k] + offset)
        end
    end
    return nothing
end

_jacobian!(J, cj::ColoredJacobianCache, ::Nothing, u, t) = _colored!(J, cj, u, t)

function _jacobian!(J, cj::ColoredJacobianCache, dense::LateralRows, u, t)
    Jc = dense.J_colored
    _colored!(Jc, cj, u, t)
    fill!(J.nzval, 0.0)
    @inbounds for k in eachindex(dense.scatter)
        J.nzval[dense.scatter[k]] = Jc.nzval[k]
    end
    _lateral_rows!(J, Jc, dense, cj.f!.def, cj.f!.ws, u, t)
    return J
end

# Write the two dense rows from the column sums of the history rows.
function _lateral_rows!(J, Jc, d::LateralRows, def::ResidualDefinition, ws, u, t)
    layout = def.layout
    residual!(d.du, u, def, t, ws)
    ΣG, ΣM, ΣĠ, ΣṀ = 0.0, 0.0, 0.0, 0.0
    @inbounds for i = 1:n_cells(layout)
        kG, kM = history_index(layout, i, 1), history_index(layout, i, 2)
        layout.mask[kG] || continue
        ΣG += u[kG]
        ΣM += u[kM]
        ΣĠ += d.du[kG]
        ΣṀ += d.du[kM]
    end
    s = SVector(ΣG, ΣM, ΣĠ, ΣṀ, u[lateral_rate_index(layout)], u[area_index(layout)])
    ∂r = ForwardDiff.jacobian(x -> lateral_rows(d.lateral, x), s)
    fill!(d.colsum, 0.0)
    @inbounds for col in axes(Jc, 2), k in nzrange(Jc, col)
        r = Jc.rowval[k]
        side = d.member[r]
        (side == 0 || !layout.mask[r]) && continue
        d.colsum[side, col] += Jc.nzval[k]
    end
    A, θ_A = area_index(layout), lateral_rate_index(layout)
    @inbounds for (row, slots) in enumerate(d.slots), (col, k) in slots
        side = layout.mask[col] ? d.member[col] : Int8(0)
        J.nzval[k] =
            (side == 1 ? ∂r[row, 1] : 0.0) +
            (side == 2 ? ∂r[row, 2] : 0.0) +
            ∂r[row, 3] * d.colsum[1, col] +
            ∂r[row, 4] * d.colsum[2, col] +
            (col == θ_A ? ∂r[row, 5] : 0.0) +
            (col == A ? ∂r[row, 6] : 0.0)
    end
    return J
end

"""
	same_structure(J, pattern) -> Bool

Whether `J` stores exactly the entries of `pattern`.
"""
same_structure(J::SparseMatrixCSC, pattern::SparseMatrixCSC) =
    size(J) == size(pattern) && J.colptr == pattern.colptr && J.rowval == pattern.rowval
