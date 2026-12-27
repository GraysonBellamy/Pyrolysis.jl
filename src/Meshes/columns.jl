# ============================================================================
# The columns of a mesh: the lines of nodes the solid moves along
# ============================================================================

# The largest part, of its length, that the sweep vector of a side between two
# columns may have along the column at one of its nodes.
const _COLUMN_TOLERANCE = 1e-10

# The direction of the column at node `n`.
@inline _column_direction(axis::Int, n::Int, ::Val{D}) where {D} =
    SVector{D,Float64}(ntuple(i -> i == axis, Val(D)))
@inline _column_direction(directions::AbstractVector, n::Int, ::Val{D}) where {D} =
    SVector{D,Float64}(directions[n])

# The axis of the reference cell that the columns cross a cell along, of corners
# `p` and with the column's direction `d` at each: the sides of every other axis
# lie along the columns, so that a motion along them sweeps nothing there, and
# those of this one do not. Zero where no axis or more than one is crossed. The
# sides' own area vectors are read, whatever the coordinate system: a side on the
# axis of a meridian section sweeps nothing in any motion.
function _crossed_axis(p::NTuple{K,SVector}, d::NTuple{K}) where {K}
    D = length(eltype(p))
    crossed = 0
    for k = 1:D
        along = true
        for s = 0:1
            corners = _side_corners(D, k, s)
            sweeps = _face_sweeps(ntuple(q -> p[corners[q]], Val(K ÷ 2)))
            for q in eachindex(sweeps)
                v = d[corners[q]]
                along &=
                    abs(dot(sweeps[q], v)) <= _COLUMN_TOLERANCE * norm(sweeps[q]) * norm(v)
            end
        end
        along && continue
        crossed == 0 || return 0
        crossed = k
    end
    return crossed
end

# The first cell the lines of nodes along `columns` do not cross as straight
# columns, zero where there is none; none on a mesh that declares no columns.
_bent_cell(::Nothing, positions, cells) = 0
function _bent_cell(
    columns::Union{Int,AbstractVector},
    positions::AbstractVector{<:SVector{D}},
    cells,
) where {D}
    for (i, nodes) in enumerate(cells)
        p = map(n -> SVector{D,Float64}(positions[n]), Tuple(nodes))
        d = map(n -> _column_direction(columns, Int(n), Val(D)), Tuple(nodes))
        _crossed_axis(p, d) == 0 && return i
    end
    return 0
end

"""
	node_lines(topology, positions; at_rest = nothing) -> (; lines, tags, cells)

The lines of nodes along the columns a mesh declares and the columns of cells
between them, from the declaration and the nodes' reference `positions`. `lines`
holds one vector of node ids per line, in order along the direction declared at
that end of it whose node id is the lower, or from its other end where of the two
only that end is marked in `at_rest` (one flag per node); `tags` the boundary tags
of the faces that end each line, at its first and its last node; `cells` one vector
of cell ids per column, in the order of the line through its first cell's first
node. Every node lies on one line and every cell in one column. A mesh that declares
no columns is refused.
"""
function node_lines(
    topo::MeshTopology{D},
    positions::AbstractVector{<:SVector{D}};
    at_rest = nothing,
) where {D}
    columns = topo.columns
    columns === nothing && throw(ArgumentError("the mesh declares no columns"))
    beside = [Int[] for _ = 1:n_nodes(topo)]
    stacked = [Int[] for _ = 1:n_cells(topo)]
    end_tag = fill(:interior, n_nodes(topo))
    ends_column = falses(n_cells(topo))
    for (i, cell) in enumerate(topo.cells)
        p = map(n -> SVector{D,Float64}(positions[n]), cell.nodes)
        d = map(n -> _column_direction(columns, n, Val(D)), cell.nodes)
        k = _crossed_axis(p, d)
        k == 0 && throw(ArgumentError(_bent_columns(i)))
        for a in eachindex(cell.nodes)
            (a - 1) >> (k - 1) & 1 == 0 || continue
            m, n = cell.nodes[a], cell.nodes[a+(1<<(k-1))]
            n in beside[m] || (push!(beside[m], n); push!(beside[n], m))
        end
        for f in (cell.faces[2k-1], cell.faces[2k])
            face = topo.faces[f]
            other = face.cells[1] == i ? face.cells[2] : face.cells[1]
            if other == 0
                ends_column[i] = true
                for n in face.nodes
                    end_tag[n] === :interior && (end_tag[n] = face.tag)
                end
            else
                push!(stacked[i], other)
            end
        end
    end
    place = zeros(Int, n_nodes(topo))
    lines = Vector{Int}[]
    for first_node = 1:n_nodes(topo)
        length(beside[first_node]) == 1 && place[first_node] == 0 || continue
        line = _walk(beside, first_node)
        along = positions[line[2]] - positions[line[1]]
        dot(along, _column_direction(columns, line[1], Val(D))) > 0 || reverse!(line)
        at_rest !== nothing && at_rest[line[end]] && !at_rest[line[1]] && reverse!(line)
        place[line] .= eachindex(line)
        push!(lines, line)
    end
    cells = Vector{Int}[]
    taken = falses(n_cells(topo))
    for i = 1:n_cells(topo)
        ends_column[i] && !taken[i] || continue
        column = _walk(stacked, i)
        length(column) > 1 &&
            place[topo.cells[column[1]].nodes[1]] >
            place[topo.cells[column[end]].nodes[1]] &&
            reverse!(column)
        taken[column] .= true
        push!(cells, column)
    end
    return (; lines, tags = [(end_tag[l[1]], end_tag[l[end]]) for l in lines], cells)
end

# The chain of `neighbours` from its end `first`, in order.
function _walk(neighbours::Vector{Vector{Int}}, first::Int)
    chain = [first]
    from, at = 0, first
    while true
        next = findfirst(!=(from), neighbours[at])
        next === nothing && return chain
        from, at = at, neighbours[at][next]
        push!(chain, at)
    end
end

# Why a declaration of columns is refused at cell `i`.
_bent_columns(i) =
    "the mesh's lines of nodes are not straight columns: at cell $i a motion along the " *
    "columns declared would sweep a side that lies between two of them"
