"""
	Meshes

Face-based mesh description and the mesh constructors.

Faces carry their nodes, their two cells and a boundary tag; cells
carry their faces and their nodes; nodes carry positions, which are
the geometric state. Every metric is computed from the node positions by
[`geometry!`](@ref), the only writer of a [`MeshGeometry`](@ref), so the metric
element type follows the positions and automatic differentiation passes through
the geometry.

The 1D generators build planar, cylindrical and spherical meshes from node
positions over one topology, uniform, stretched or from a node list; the
coordinate system decides how face areas and cell volumes follow from the
positions. Meshes of quadrilaterals (planar sections and
the meridian sections of bodies of revolution) and of hexahedra are built from
their cells' node lists, the faces found by matching node sets; such a mesh may
declare its columns, the lines of nodes the solid moves along
([`node_lines`](@ref)).
"""
module Meshes

using StaticArrays
using LinearAlgebra: det, norm, dot, cross
using ..Materials: smooth_floor
using ..Properties: primal

include("topology.jl")
include("generators.jl")
include("columns.jl")
include("geometry.jl")

export CoordinateSystem, Planar, Cylindrical, Spherical
export geometric_dimension, face_area, shell_volume, outer_position
export Face, Cell, MeshTopology, MeridianTopology, Mesh
export n_cells, n_faces, n_nodes, boundary_faces, boundary_tags, is_fixed, live_face
export interior_faces, interior_tags, retag_interior, axis_faces
export line_mesh, cell_mesh, box_mesh, annulus_mesh, sector_mesh
export uniform_mesh, stretched_mesh
export MeshGeometry, geometry!, cell_distance, center_to_face_distance
export LateralMeasure, lateral_measure, measure_value
export reference_face_centers
export cell_volume_quadrature
export corner_jacobians, invalid_corner, corner_fraction, cell_valid
export cell_extents, cell_corners
export node_lines, RowFaces, row_faces, row_alternation
export cell_velocity_gradient, hoop_stretch

end # module Meshes
