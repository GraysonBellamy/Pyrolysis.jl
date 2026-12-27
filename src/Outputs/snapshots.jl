# ============================================================================
# Snapshots: the states a solve keeps, in memory or in a file
# ============================================================================

# The snapshot file: the format's name, its version, and the byte-order mark
# every reader checks (the file is little-endian whatever the machine).
const SNAPSHOT_MAGIC = b"PYROSNAP"
const SNAPSHOT_VERSION = UInt32(1)
const SNAPSHOT_BOM = UInt32(0x01020304)
# The header's length: the magic, the version, the mark, six Int64 (state
# length, energy form, dimension, cells, nodes, components) and the UInt64
# fingerprint.
const SNAPSHOT_HEADER = length(SNAPSHOT_MAGIC) + 4 + 4 + 6 * 8 + 8

"""
	SnapshotStore

The states a solve on a mesh of more than one dimension kept, at the times of
its `snapshots` schedule, each a state vector and its time. In memory by
default; with `solve`'s `snapshot_file` the states are written to that file as
they are taken, flushed after each, and only their times are kept. Read a
snapshot's fields with [`snapshot`](@ref), their times with
[`snapshot_times`](@ref), and a file with [`open_snapshots`](@ref).

The file holds a header (the format name `PYROSNAP`, version 1, a byte-order
mark, the state length, the energy form, the dimension, the counts of cells,
nodes and components, and a 64-bit FNV-1a fingerprint of the problem's state
layout and reference node positions) and then one record per snapshot, its
time and its state, every number little-endian.
"""
mutable struct SnapshotStore
    times::Vector{Float64}
    states::Vector{Vector{Float64}}
    path::Union{Nothing,String}
    io::Union{Nothing,IOStream}
    length::Int
end

# The 64-bit FNV-1a hash of `bytes`, continuing from `h`.
function _fnv1a(h::UInt64, bytes)
    for b in bytes
        h = (h ⊻ UInt64(b)) * 0x00000100000001b3
    end
    return h
end
_fnv1a(h::UInt64, x::Union{Int64,UInt64,Float64}) = _fnv1a(h, reinterpret(UInt8, [htol(x)]))

# The fingerprint of a state layout and its reference node positions: every
# row's kind and whether it is differential, in order (the blocks and their
# offsets), the positions' bits, and the mesh's coordinate system and
# cross-section measure.
function snapshot_fingerprint(def::ResidualDefinition)
    layout = def.layout
    S = state_length(layout)
    kind = zeros(Int64, S)
    for i = 1:n_cells(layout)
        for j = 1:n_components(layout)
            kind[mass_index(layout, i, j)] = 10 + j
        end
        kind[energy_index(layout, i)] = 2
    end
    if is_moving(layout)
        D = dimension(layout)
        for nd = 1:n_nodes(layout), k = 1:D
            kind[position_index(layout, nd, k)] = 3
            closure_unknowns(layout) === :velocities &&
                (kind[velocity_index(layout, nd, k)] = 4)
        end
        if closure_unknowns(layout) === :multipliers
            for i = 1:n_cells(layout)
                kind[multiplier_index(layout, i)] = 5
            end
        end
    end
    h = 0xcbf29ce484222325
    h = _fnv1a(h, Int64(S))
    differential = is_differential(layout)
    for r = 1:S
        h = _fnv1a(h, kind[r])
        h = _fnv1a(h, Int64(differential[r]))
    end
    for x in def.setup.reference.positions
        h = _fnv1a(h, Float64(x))
    end
    topo = def.setup.topology
    h = _fnv1a(h, codeunits(String(nameof(typeof(topo.coordinates)))))
    h = _fnv1a(h, Float64(topo.cross_section))
    return h
end

# The header's numbers for a definition.
function _snapshot_header(def::ResidualDefinition)
    layout = def.layout
    return (
        Int64(state_length(layout)),
        Int64(energy_state(layout) isa EnthalpyState ? 2 : 1),
        Int64(dimension(layout)),
        Int64(n_cells(layout)),
        Int64(n_nodes(layout)),
        Int64(n_components(layout)),
    )
end

"""
	SnapshotStore(def; file = nothing)

An empty store for the states of the residual definition `def`: in memory,
or written to the path `file`, which must not exist.
"""
function SnapshotStore(
    def::ResidualDefinition;
    file::Union{Nothing,AbstractString} = nothing,
)
    S = state_length(def.layout)
    file === nothing &&
        return SnapshotStore(Float64[], Vector{Float64}[], nothing, nothing, S)
    ispath(file) &&
        throw(ArgumentError("snapshot_file = \"$file\" exists: give a path that does not"))
    io = open(file, "w")
    write(io, SNAPSHOT_MAGIC)
    write(io, htol(SNAPSHOT_VERSION))
    write(io, htol(SNAPSHOT_BOM))
    for x in _snapshot_header(def)
        write(io, htol(x))
    end
    write(io, htol(snapshot_fingerprint(def)))
    flush(io)
    return SnapshotStore(Float64[], Vector{Float64}[], String(file), io, S)
end

# Keep the state `u` at time `t`: in memory, or as a record of the file,
# flushed.
function take_snapshot!(store::SnapshotStore, t::Real, u::AbstractVector)
    length(u) == store.length ||
        throw(DimensionMismatch("a state of length $(length(u)), not $(store.length)"))
    io = store.io
    if io === nothing
        push!(store.states, Vector{Float64}(u))
    else
        write(io, htol(Float64(t)))
        for x in u
            write(io, htol(Float64(x)))
        end
        flush(io)
    end
    push!(store.times, Float64(t))
    return store
end

# Close the store's file, if it writes one.
function close_snapshots!(store::SnapshotStore)
    io = store.io
    io === nothing || close(io)
    store.io = nothing
    return store
end

"""
	snapshot_times(store::SnapshotStore) -> Vector{Float64}

The times of the snapshots `store` holds [s].
"""
snapshot_times(store::SnapshotStore) = store.times

# The state of snapshot `k`, from memory or read from the file.
function _snapshot_state(store::SnapshotStore, k::Integer)
    checkbounds(store.times, k)
    store.path === nothing && return store.states[k]
    u = Vector{Float64}(undef, store.length)
    open(store.path, "r") do io
        seek(io, SNAPSHOT_HEADER + (k - 1) * 8 * (store.length + 1) + 8)
        for r in eachindex(u)
            u[r] = ltoh(read(io, Float64))
        end
    end
    return u
end

"""
	snapshot(store::SnapshotStore, def::ResidualDefinition, k) -> NamedTuple

The fields of snapshot `k` of `store`, through the state mapping of `def`:
`(; t, T, ξ, m, x, cell_centers, active, P, φ, p, cross_section)`, the cell
temperatures [K], the concentrations [kg/m³] and the component masses [kg]
(`NC × n_cells`, for the mesh's cross-section measure on a mesh of two
dimensions), the node positions and the cell centres as `SVector`s [m], which
cells are live, and the pore pressure [Pa], the porosity and the partial
pressures [Pa] (`NC × n_cells`, zero for a condensed component) of the derived
state the residual reads at the kept state. `T`, `ξ`, `P`, `φ` and `p` are
`NaN` in a cell that is not live, and `P`, `φ` and `p` in every cell of a
material without gas. `cross_section` is the mesh's cross-section measure at
the kept state, which under a lateral shrinkage law is the depth the law gives
a planar mesh of quadrilaterals (`extras.cross_section_area_history`).
"""
function snapshot(store::SnapshotStore, def::ResidualDefinition, k::Integer)
    u = _snapshot_state(store, k)
    layout = def.layout
    n = n_cells(layout)
    ws = ResidualWorkspace(def, fill(T_REF, n))
    ds, _ = buffers(ws, def, Float64)
    derive!(ds, u, layout, def.setup)
    T, ξ, m = copy(ds.T), copy(ds.ξ), copy(ds.m)
    P, φ, p = copy(ds.P), copy(ds.φ), copy(ds.p)
    active = copy(ds.active)
    gas = has_gas(def.setup.material)
    for i = 1:n
        if !active[i]
            T[i] = NaN
            ξ[:, i] .= NaN
        end
        if !(active[i] && gas)
            P[i] = NaN
            φ[i] = NaN
            p[:, i] .= NaN
        end
    end
    return (;
        t = store.times[k],
        T,
        ξ,
        m,
        x = copy(ds.geometry.node_position),
        cell_centers = copy(ds.geometry.cell_center),
        active,
        P,
        φ,
        p,
        cross_section = has_chi(layout) ?
                        measure_value(lateral_measure(def.setup.topology, ds.A[])) : ds.A[],
    )
end

"""
	open_snapshots(path, def::ResidualDefinition) -> SnapshotStore

The store a snapshot file at `path` holds, for the problem whose residual
definition is `def` (or a set-up problem, `open_snapshots(path, prepared)`):
a file of another format or version, another byte order, or whose header or
fingerprint does not match the problem is refused. Every whole record is
read; a truncated last record, from a run that ended while writing it, is
dropped with a warning naming the count read.
"""
function open_snapshots(path::AbstractString, def::ResidualDefinition)
    S = state_length(def.layout)
    times = Float64[]
    open(path, "r") do io
        magic = read(io, length(SNAPSHOT_MAGIC))
        magic == SNAPSHOT_MAGIC ||
            throw(ArgumentError("$path is not a snapshot file of this package"))
        version = ltoh(read(io, UInt32))
        version == SNAPSHOT_VERSION || throw(
            ArgumentError(
                "$path is a snapshot file of version $version; this package reads version $SNAPSHOT_VERSION",
            ),
        )
        ltoh(read(io, UInt32)) == SNAPSHOT_BOM ||
            throw(ArgumentError("$path does not have the byte order of a snapshot file"))
        header = ntuple(_ -> ltoh(read(io, Int64)), 6)
        fingerprint = ltoh(read(io, UInt64))
        header == _snapshot_header(def) && fingerprint == snapshot_fingerprint(def) ||
            throw(
                ArgumentError(
                    "$path holds the snapshots of another problem: its header or its " *
                    "fingerprint does not match the state layout and reference positions given",
                ),
            )
        record = 8 * (S + 1)
        body = filesize(path) - SNAPSHOT_HEADER
        whole = body ÷ record
        for k = 1:whole
            seek(io, SNAPSHOT_HEADER + (k - 1) * record)
            push!(times, ltoh(read(io, Float64)))
        end
        body % record == 0 ||
            @warn "open_snapshots(): $path ends in a truncated record, dropped; $whole whole records read"
    end
    return SnapshotStore(times, Vector{Float64}[], String(path), nothing, S)
end
