"""
PyrolysisVTKExt — VTK files of the solution of `Pyrolysis`, through WriteVTK.

Loaded when both `Pyrolysis` and `WriteVTK` are available in the user's
environment. Gives `write_vtk` its method: one unstructured-grid file per
snapshot of a solve on a mesh of two or three dimensions and a ParaView time
index.

# Usage

```julia
using Pyrolysis, WriteVTK
sol = solve(problem)        # a problem on a mesh of two or three dimensions
write_vtk(sol, "out/slab")  # out/slab.pvd and out/slab_<k>.vtu
```
"""
module PyrolysisVTKExt

using Pyrolysis: Pyrolysis, PyrolysisSolution, snapshot, snapshot_times
using Pyrolysis.Materials: gas_component_indices
using Pyrolysis.Meshes: Cell, MeshTopology
using WriteVTK:
    MeshCell,
    VTKCellData,
    VTKCellTypes,
    VTKFieldData,
    paraview_collection,
    vtk_grid,
    vtk_save

# A cell's corners in VTK's order, from their tensor order (first axis
# fastest): a quadrilateral's counter-clockwise; a hexahedron's base
# counter-clockwise about the axis toward its top, then the top's in the same
# order.
const QUAD_CORNERS = (1, 2, 4, 3)
const HEXAHEDRON_CORNERS = (1, 2, 4, 3, 5, 6, 8, 7)

_vtk_cell(c::Cell{2}) = MeshCell(VTKCellTypes.VTK_QUAD, map(a -> c.nodes[a], QUAD_CORNERS))
_vtk_cell(c::Cell{3}) =
    MeshCell(VTKCellTypes.VTK_HEXAHEDRON, map(a -> c.nodes[a], HEXAHEDRON_CORNERS))

# The fields written by default, and every field the writer takes.
const FIELDS = (:T, :ξ, :m)
const ACCEPTED = (:T, :ξ, :m, :P, :φ, :p)

# A component's name in an array name: the name if it is ASCII, its index
# otherwise.
_ascii_name(c, j) = (s = string(c.name); isascii(s) ? s : string(j))

function Pyrolysis.write_vtk(
    sol::PyrolysisSolution,
    path::AbstractString;
    fields = FIELDS,
    kwargs...,
)
    topo = sol.definition.setup.topology
    topo isa MeshTopology{1} && throw(
        ArgumentError(
            "write_vtk writes a mesh of two or three dimensions; a line's fields are " *
            "sol.T and get_profile(sol, field, i)",
        ),
    )
    for f in fields
        f in ACCEPTED || throw(
            ArgumentError("unknown field :$f; write_vtk writes :T, :ξ, :m, :P, :φ and :p"),
        )
    end
    return _write_vtk(sol, topo, String(chopsuffix(path, ".pvd")), fields; kwargs...)
end

function _write_vtk(
    sol::PyrolysisSolution,
    topo::MeshTopology{D},
    base::String,
    fields;
    kwargs...,
) where {D}
    cells = [_vtk_cell(c) for c in topo.cells]
    components = sol.definition.setup.material.components
    names = [_ascii_name(c, j) for (j, c) in enumerate(components)]
    gases = gas_component_indices(components)
    # The mesh's coordinate system by name and its measure at each snapshot, as
    # field data of every file: a meridian section's positions (r, z) are written
    # as (r, z, 0).
    coordinates = string(nameof(typeof(topo.coordinates)))
    times = snapshot_times(sol)
    width = ndigits(length(times))
    pvd = paraview_collection(base)
    for k in eachindex(times)
        s = snapshot(sol, k)
        points = zeros(3, length(s.x))
        for (n, x) in enumerate(s.x), a = 1:D
            points[a, n] = x[a]
        end
        vtk = vtk_grid("$(base)_$(lpad(k, width, '0'))", points, cells; kwargs...)
        vtk["coordinates", VTKFieldData()] = coordinates
        vtk["cross_section", VTKFieldData()] = s.cross_section
        :T in fields && (vtk["T", VTKCellData()] = s.T)
        if :ξ in fields
            for (j, name) in enumerate(names)
                vtk["xi_$name", VTKCellData()] = s.ξ[j, :]
            end
        end
        if :m in fields
            for (j, name) in enumerate(names)
                vtk["m_$name", VTKCellData()] = s.m[j, :]
            end
        end
        :P in fields && (vtk["P", VTKCellData()] = s.P)
        :φ in fields && (vtk["phi", VTKCellData()] = s.φ)
        if :p in fields
            for j in gases
                vtk["p_$(names[j])", VTKCellData()] = s.p[j, :]
            end
        end
        vtk["active", VTKCellData()] = UInt8.(s.active)
        pvd[s.t] = vtk
    end
    return vtk_save(pvd)
end

end # module PyrolysisVTKExt
