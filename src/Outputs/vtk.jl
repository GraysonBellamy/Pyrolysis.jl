# ============================================================================
# The VTK writer, whose method the extension on WriteVTK defines
# ============================================================================

"""
	write_vtk(sol::PyrolysisSolution, path; fields = (:T, :ξ, :m), kwargs...) -> Vector{String}

Write the snapshots of a solution on a mesh of two or three dimensions as VTK
files for ParaView: one unstructured-grid file `<path>_<k>.vtu` per snapshot
`k` at [`snapshot_times`](@ref) (`k` padded with zeros to the width of the
count) and the time index `<path>.pvd` that lists them at their times (a
`path` that ends in `.pvd` names the same files). Returns the paths written,
the index first. Each file holds the snapshot's node positions (on a mesh of
two dimensions with a zero third coordinate), its cells (quadrilaterals or
hexahedra) and, per cell, the fields named in `fields` and the array `active`
(1 for a live cell, 0 for a dead one). The arrays are named in ASCII, one per
component: `T` [K], `xi_<component>` [kg/m³] and `m_<component>` [kg, for
the mesh's cross-section measure on a mesh of two dimensions], a component
whose name is not
ASCII by its index. `T` and `xi_*` are `NaN` in a dead cell. Other keywords
go to WriteVTK's `vtk_grid`: by default the data are compressed and appended
in binary; `append = false, ascii = true` writes them as text. A line is
refused: its fields are `sol.T` and [`get_profile`](@ref).

The method is the extension `PyrolysisVTKExt`'s, loaded with WriteVTK
(`using WriteVTK`); without it the call says which package to load.
"""
write_vtk(sol::PyrolysisSolution, path; kwargs...) = error(
    "load WriteVTK (`using WriteVTK`) to write VTK files; " *
    "write_vtk(sol, path) takes the path as a string",
)
